//! The file: one BC texture with its mip chain.
//!
//! ```text
//! "NTCL" u8 version u8 format u8 mips
//! per mip: u32 width, u32 height, u8 shift, u8 bits, u8 s[channels], u8 t,
//!          3 x (u32 length, bytes): predictor image, endpoints, indices
//! ```
//!
//! The mode bit `[E0 > E1]` follows from the endpoints, so it has no stream.

use anyhow::{bail, ensure, Result};
use rayon::prelude::*;

use crate::lossless::blocks::{texels, Format, Level};
use crate::lossless::model::{Endpoint, Indices, PARAMS};
use crate::lossless::predictor::{Image, Variant};
use crate::lossless::rans;

const MAGIC: &[u8] = b"NTCL";
const VERSION: u8 = 1;
const MAX_SIDE: u32 = 1 << 15;
/// Blocks used to fit the scales and the temperature of a level.
const FIT_BLOCKS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Search {
    /// The literal U1 predictor: 8-bit image with one texel per block.
    Spec,
    /// Smallest result over image resolutions and bit depths.
    Tuned,
}

impl Search {
    fn variants(self) -> Vec<Variant> {
        match self {
            Search::Spec => vec![Variant { shift: 0, bits: 8 }],
            Search::Tuned => std::iter::once(Variant { shift: 0, bits: 0 })
                .chain((0..=2).flat_map(|shift| {
                    [3, 4, 5, 6, 8]
                        .into_iter()
                        .map(move |bits| Variant { shift, bits })
                }))
                .collect(),
        }
    }
}

/// Where the bytes of an encode went.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub header_bytes: usize,
    pub model_bytes: usize,
    pub endpoint_bytes: usize,
    pub index_bytes: usize,
    pub blocks: usize,
    /// Texels whose index was a free choice.
    pub free_texels: usize,
    /// Index-stream bits of each mip 0 block.
    pub mip0_index_bits: Vec<f32>,
    /// Predictor picked per mip.
    pub variants: Vec<Variant>,
}

pub struct Encoded {
    pub bytes: Vec<u8>,
    pub stats: Stats,
}

#[derive(Clone, Copy)]
struct Params {
    scale: [u8; 3],
    temperature: u8,
}

/// The predicted texels of block `(bx, by)` and the endpoint means they imply.
fn predict(format: Format, image: &Image, bx: usize, by: usize) -> ([[i64; 3]; 16], [i64; 3]) {
    let guess: [[i64; 3]; 16] =
        std::array::from_fn(|i| image.guess(bx * 4 + i % 4, by * 4 + i / 4));
    let mean = std::array::from_fn(|c| {
        if c >= format.channels() {
            return 0;
        }
        let sum: i64 = guess.iter().map(|g| g[c]).sum();
        // Q6 8-bit steps, summed over 16, to Q16 endpoint steps.
        sum * i64::from(format.endpoint_max(c)) * 64 / (255 * 16)
    });
    (guess, mean)
}

fn cost(freq: u32) -> f64 {
    f64::from(rans::BITS) - f64::from(freq).log2()
}

/// Minimise a unimodal cost over the parameter range: coarse sweep, then the
/// neighbourhood of the best.
fn best_parameter(mut cost: impl FnMut(u8) -> f64) -> u8 {
    let mut best = (f64::INFINITY, 0u8);
    for i in (0..PARAMS).step_by(8) {
        let c = cost(i);
        if c < best.0 {
            best = (c, i);
        }
    }
    let centre = best.1;
    for i in centre.saturating_sub(7)..=(centre + 7).min(PARAMS - 1) {
        let c = cost(i);
        if c < best.0 {
            best = (c, i);
        }
    }
    best.1
}

fn fit(format: Format, image: &Image, level: &Level) -> Params {
    let wide = level.blocks_wide();
    let count = wide * level.blocks_high();
    let stride = count.div_ceil(FIT_BLOCKS).max(1);
    let sample: Vec<_> = (0..count)
        .step_by(stride)
        .map(|b| {
            let block = &level.blocks[b * 8..b * 8 + 8];
            let (guess, mean) = predict(format, image, b % wide, b / wide);
            (block, guess, mean)
        })
        .collect();
    let mut scale = [0u8; 3];
    for (c, s) in scale.iter_mut().enumerate().take(format.channels()) {
        *s = best_parameter(|i| {
            sample
                .iter()
                .map(|(block, _, mean)| {
                    let model = Endpoint::new(format.endpoint_max(c), mean[c], i);
                    let ends = format.endpoints(block);
                    cost(model.symbol(ends[0][c]).1) + cost(model.symbol(ends[1][c]).1)
                })
                .sum()
        });
    }
    let temperature = best_parameter(|t| {
        sample
            .iter()
            .step_by(4)
            .map(|(block, guess, _)| {
                let palette = format.palette(format.endpoints(block));
                (0..16)
                    .map(|i| {
                        let model = Indices::new(format, &palette, guess[i], t);
                        cost(model.symbol(format.index(block, i)).1)
                    })
                    .sum::<f64>()
            })
            .sum()
    });
    Params { scale, temperature }
}

/// One encoded mip section and its share of the statistics.
struct Section {
    bytes: Vec<u8>,
    stats: Stats,
}

fn push_chunk(out: &mut Vec<u8>, chunk: &[u8]) {
    out.extend((chunk.len() as u32).to_le_bytes());
    out.extend(chunk);
}

fn encode_level(format: Format, level: &Level, rgba: &[u8], variant: Variant) -> Section {
    let image = Image::fit(format, variant, rgba, level.width, level.height);
    let params = fit(format, &image, level);
    let wide = level.blocks_wide();
    let mut ends_stream = rans::Encoder::default();
    let mut index_stream = rans::Encoder::default();
    let mut stats = Stats {
        blocks: wide * level.blocks_high(),
        variants: vec![variant],
        ..Stats::default()
    };
    for (b, block) in level.blocks.as_chunks::<8>().0.iter().enumerate() {
        let (guess, mean) = predict(format, &image, b % wide, b / wide);
        let ends = format.endpoints(block);
        for end in ends {
            for c in 0..format.channels() {
                let model = Endpoint::new(format.endpoint_max(c), mean[c], params.scale[c]);
                let (start, freq) = model.symbol(end[c]);
                ends_stream.push(start, freq);
            }
        }
        let palette = format.palette(ends);
        let mut bits = 0.0;
        for (i, &guess) in guess.iter().enumerate() {
            let model = Indices::new(format, &palette, guess, params.temperature);
            let index = format.index(block, i);
            let (start, freq) = model.symbol(index);
            index_stream.push(start, freq);
            stats.free_texels += usize::from(model.is_free(index));
            bits += cost(freq);
        }
        stats.mip0_index_bits.push(bits as f32);
    }

    let image_bytes = image.write();
    let ends = ends_stream.finish();
    let indices = index_stream.finish();
    let mut bytes = Vec::new();
    bytes.extend(level.width.to_le_bytes());
    bytes.extend(level.height.to_le_bytes());
    bytes.extend([variant.shift, variant.bits]);
    bytes.extend(&params.scale[..format.channels()]);
    bytes.push(params.temperature);
    stats.header_bytes = bytes.len() + 3 * 4;
    stats.model_bytes = image_bytes.len();
    stats.endpoint_bytes = ends.len();
    stats.index_bytes = indices.len();
    push_chunk(&mut bytes, &image_bytes);
    push_chunk(&mut bytes, &ends);
    push_chunk(&mut bytes, &indices);
    Section { bytes, stats }
}

/// Encode a mip chain, largest level first.
pub fn encode(format: Format, chain: &[Level], search: Search) -> Result<Encoded> {
    ensure!(!chain.is_empty() && chain.len() <= 16, "mip count");
    let mut bytes = MAGIC.to_vec();
    bytes.extend([VERSION, format as u8, chain.len() as u8]);
    let mut stats = Stats {
        header_bytes: bytes.len(),
        ..Stats::default()
    };
    for (mip, level) in chain.iter().enumerate() {
        ensure!(
            (1..=MAX_SIDE).contains(&level.width) && (1..=MAX_SIDE).contains(&level.height),
            "level size"
        );
        ensure!(
            level.blocks.len() == level.blocks_wide() * level.blocks_high() * 8,
            "block payload"
        );
        let rgba = texels(format, level)?;
        let section = search
            .variants()
            .into_par_iter()
            .map(|variant| encode_level(format, level, &rgba, variant))
            .collect::<Vec<_>>()
            .into_iter()
            .min_by_key(|s| s.bytes.len())
            .expect("at least one variant");
        bytes.extend(section.bytes);
        stats.header_bytes += section.stats.header_bytes;
        stats.model_bytes += section.stats.model_bytes;
        stats.endpoint_bytes += section.stats.endpoint_bytes;
        stats.index_bytes += section.stats.index_bytes;
        stats.blocks += section.stats.blocks;
        stats.free_texels += section.stats.free_texels;
        stats.variants.extend(section.stats.variants);
        if mip == 0 {
            stats.mip0_index_bits = section.stats.mip0_index_bits;
        }
    }
    Ok(Encoded { bytes, stats })
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let Some((head, tail)) = self.0.split_at_checked(len) else {
            bail!("file truncated");
        };
        self.0 = tail;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn chunk(&mut self) -> Result<&'a [u8]> {
        let len = self.u32()? as usize;
        self.take(len)
    }
}

fn decode_level(format: Format, reader: &mut Reader) -> Result<Level> {
    let (width, height) = (reader.u32()?, reader.u32()?);
    ensure!(
        (1..=MAX_SIDE).contains(&width) && (1..=MAX_SIDE).contains(&height),
        "level size"
    );
    let variant = Variant {
        shift: reader.u8()?,
        bits: reader.u8()?,
    };
    let mut params = Params {
        scale: [0; 3],
        temperature: 0,
    };
    for s in params.scale.iter_mut().take(format.channels()) {
        *s = reader.u8()?;
    }
    params.temperature = reader.u8()?;
    ensure!(
        params.scale.iter().all(|&s| s < PARAMS) && params.temperature < PARAMS,
        "bad parameters"
    );
    let image = Image::read(format, variant, width, height, reader.chunk()?)?;
    let mut ends_stream = rans::Decoder::new(reader.chunk()?)?;
    let mut index_stream = rans::Decoder::new(reader.chunk()?)?;

    let mut level = Level {
        width,
        height,
        blocks: Vec::new(),
    };
    let wide = level.blocks_wide();
    level.blocks = vec![0u8; wide * level.blocks_high() * 8];
    for (b, block) in level.blocks.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let (guess, mean) = predict(format, &image, b % wide, b / wide);
        let mut ends = [[0u32; 3]; 2];
        for end in &mut ends {
            for c in 0..format.channels() {
                let model = Endpoint::new(format.endpoint_max(c), mean[c], params.scale[c]);
                end[c] = model.find(ends_stream.slot());
                let (start, freq) = model.symbol(end[c]);
                ends_stream.advance(start, freq)?;
            }
        }
        format.write_endpoints(ends, block);
        let palette = format.palette(ends);
        for (i, &guess) in guess.iter().enumerate() {
            let model = Indices::new(format, &palette, guess, params.temperature);
            let index = model.find(index_stream.slot());
            let (start, freq) = model.symbol(index);
            index_stream.advance(start, freq)?;
            format.write_index(block, i, index);
        }
    }
    ends_stream.finish()?;
    index_stream.finish()?;
    Ok(level)
}

/// Decode a file back to BC blocks. Blocks can differ from the source only in
/// indices that select an identical palette entry.
pub fn decode(bytes: &[u8]) -> Result<(Format, Vec<Level>)> {
    let mut reader = Reader(bytes);
    ensure!(reader.take(4)? == MAGIC, "not an NTCL file");
    ensure!(reader.u8()? == VERSION, "unknown version");
    let format = match reader.u8()? {
        0 => Format::Bc1,
        1 => Format::Bc4,
        other => bail!("unknown format {other}"),
    };
    let mips = reader.u8()?;
    ensure!((1..=16).contains(&mips), "mip count");
    let chain = (0..mips)
        .map(|_| decode_level(format, &mut reader))
        .collect::<Result<Vec<_>>>()?;
    ensure!(reader.0.is_empty(), "trailing bytes");
    Ok((format, chain))
}
