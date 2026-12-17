//! Intel TSNC `.tsnc` bundles: reader, writer and CPU reference decoder.
//!
//! The layout follows `docs/programming_guide/file_format.md` of `intel/tsnc`,
//! version 2: a header, one network chunk and the BC1 latent chunks, all
//! byte-packed. Only fp16 weights are read. `shiftX`/`shiftY` are ignored on
//! read and written as zero, because Intel's own fixture holds garbage there.
//!
//! [`Tsnc::decode_mip`] mirrors Intel's `tsncDecompressMipLevel`: point
//! sampling at texel centres, BC1 with integer truncating thirds, and a blend
//! of two latent mips chosen by `level / mips(latent 0) * (mips(latent) - 1)`.

use std::path::Path;

use half::f16;

use crate::{blocks_for, io_err, Error, Result};

/// Latent textures, three network inputs each.
pub const LATENTS: usize = 4;
/// Network input count: three channels for each of the four latents, 12 in total.
pub const INPUTS: usize = 3 * LATENTS;
/// Largest output count Intel's kernels accept.
pub const MAX_OUTPUTS: usize = 12;
/// Largest hidden width Intel's kernels accept.
pub const MAX_DEPTH: usize = 64;

const MAGIC: &[u8] = b"TSNC";
const VERSION: u8 = 2;
const HEADER_FIXED: usize = 25;
const VALUE_F16: u8 = 1;
/// `TSNC_TEXTURE_FORMAT_BC1` in `tsnc_texture.h`, which is 0. Intel's format document
/// says 1 and their own fixture stores 0, so a reader that accepts one of the two
/// refuses bundles the other producer wrote. Accept both; always write 0, the value
/// every shipped bundle uses.
const FORMAT_BC1: u8 = 0;
const FORMAT_BC1_IN_DOCS: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Activation applied after the first two layers. The file stores it as a one-byte code.
pub enum Activation {
    /// Rectified linear unit, code 0.
    Relu,
    /// `x / (1 + exp(-x))`, code 1.
    Silu,
    /// GELU, code 2, in the approximation form used by [`Activation::apply`].
    Gelu,
}

impl Activation {
    /// File code of this activation: 0 for ReLU, 1 for SiLU, 2 for GELU.
    pub fn code(self) -> u8 {
        match self {
            Activation::Relu => 0,
            Activation::Silu => 1,
            Activation::Gelu => 2,
        }
    }

    /// Apply the activation to `x`.
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Relu => x.max(0.0),
            Activation::Silu => x / (1.0 + (-x).exp()),
            Activation::Gelu => 0.5 * x * (1.0 + x / (0.544_790 + x * x).sqrt()),
        }
    }
}

/// `output = W * input + bias`, `W` stored column-major with padded rows.
#[derive(Clone, Debug)]
pub struct TsncLayer {
    /// Outputs (matrix rows).
    pub width: u32,
    /// Inputs (matrix columns).
    pub height: u32,
    /// fp16 weights, column-major: one column per input, each `row_stride()` values long, padding included.
    pub weights: Vec<f16>,
    /// fp16 bias, one value per output.
    pub bias: Vec<f16>,
}

impl TsncLayer {
    /// Rows physically stored per column.
    pub fn row_stride(&self) -> usize {
        self.weights.len() / self.height as usize
    }

    /// Weight from input `input` to output `output`.
    pub fn weight(&self, output: usize, input: usize) -> f16 {
        self.weights[input * self.row_stride() + output]
    }
}

/// One BC1 latent surface with its stored mip chain.
#[derive(Clone, Debug)]
pub struct TsncLatent {
    /// Mip 0 width in texels.
    pub width: u32,
    /// Mip 0 height in texels.
    pub height: u32,
    /// Number of stored mip levels.
    pub n_mips: u32,
    /// Sampler byte from the file. Kept as read and written back unchanged; the decoder does not use it.
    pub sampler: u8,
    /// BC1 blocks, mip 0 first.
    pub data: Vec<u8>,
}

impl TsncLatent {
    /// `(width, height, blocks)` of one level.
    pub fn mip(&self, level: u32) -> Option<(u32, u32, &[u8])> {
        if level >= self.n_mips {
            return None;
        }
        let mut offset = 0usize;
        for m in 0..level {
            offset += mip_bytes(self.width, self.height, m);
        }
        let len = mip_bytes(self.width, self.height, level);
        Some((
            (self.width >> level).max(1),
            (self.height >> level).max(1),
            &self.data[offset..offset + len],
        ))
    }
}

fn mip_bytes(width: u32, height: u32, level: u32) -> usize {
    let (bw, bh) = blocks_for((width >> level).max(1), (height >> level).max(1));
    bw as usize * bh as usize * 8
}

#[derive(Clone, Debug)]
/// A parsed `.tsnc` bundle: one fp16 network and four BC1 latent textures.
pub struct Tsnc {
    /// Bundle hash field from the header, kept as read.
    pub hash: u64,
    /// Activation applied after the first two layers.
    pub activation: Activation,
    /// The three network layers, in evaluation order.
    pub layers: [TsncLayer; 3],
    /// The four latent textures, in input order.
    pub latents: Vec<TsncLatent>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(len).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or_else(|| bad(format!("truncated at byte {}", self.at)))?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f16s(&mut self, count: usize) -> Result<Vec<f16>> {
        let len = count.checked_mul(2).ok_or_else(|| bad("size overflow"))?;
        Ok(self
            .take(len)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
            .collect())
    }

    /// Chunks must follow each other, so that writing back reproduces them.
    fn expect_offset(&self, offset: u64) -> Result<()> {
        if offset != self.at as u64 {
            return Err(bad(format!(
                "chunk at byte {offset} is not packed after byte {}",
                self.at
            )));
        }
        Ok(())
    }
}

fn bad(message: impl Into<String>) -> Error {
    Error::format("tsnc", message)
}

impl Tsnc {
    /// Read a `.tsnc` file from disk and parse it with [`Tsnc::parse`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| io_err(path, e))?;
        Self::parse(&bytes)
    }

    /// Parse and validate a `.tsnc` byte buffer. Rejects other versions, non-fp16 weights, chunk offsets that are not packed back to back, and trailing bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != MAGIC {
            return Err(bad("bad magic"));
        }
        let version = r.u8()?;
        if version != VERSION {
            return Err(bad(format!("unsupported version {version}")));
        }
        let hash = r.u64()?;
        let network_offset = r.u64()?;
        let n_latents = r.u32()? as usize;
        if n_latents != LATENTS {
            return Err(bad(format!("expected {LATENTS} latents, got {n_latents}")));
        }
        let mut latent_offsets = [0u64; LATENTS];
        for offset in &mut latent_offsets {
            *offset = r.u64()?;
        }

        r.expect_offset(network_offset)?;
        let n_layers = r.u32()?;
        if n_layers != 3 {
            return Err(bad(format!("expected 3 layers, got {n_layers}")));
        }
        let value_type = r.u8()?;
        if value_type != VALUE_F16 {
            return Err(bad(format!("only fp16 weights, got type {value_type}")));
        }
        let activation = match r.u8()? {
            0 => Activation::Relu,
            1 => Activation::Silu,
            2 => Activation::Gelu,
            other => return Err(bad(format!("unknown activation {other}"))),
        };
        let mut layers = Vec::with_capacity(3);
        for _ in 0..3 {
            let (width, height) = (r.u32()?, r.u32()?);
            let (weights, bias) = (r.u32()? as usize, r.u32()? as usize);
            let (w, h) = (width as usize, height as usize);
            if w == 0
                || h == 0
                || w > MAX_DEPTH
                || h > MAX_DEPTH
                || weights % h != 0
                || weights / h < w
                || bias < w
            {
                return Err(bad(format!(
                    "layer {width}x{height} with {weights} weights and {bias} biases"
                )));
            }
            layers.push(TsncLayer {
                width,
                height,
                weights: r.f16s(weights)?,
                bias: r.f16s(bias)?,
            });
        }
        let layers: [TsncLayer; 3] = layers.try_into().expect("three layers");
        if layers[0].height as usize != INPUTS
            || layers[0].width != layers[1].height
            || layers[1].width != layers[2].height
            || layers[2].width as usize > MAX_OUTPUTS
        {
            return Err(bad("layer dimensions do not chain from 12 inputs"));
        }

        let mut latents = Vec::with_capacity(LATENTS);
        for offset in latent_offsets {
            r.expect_offset(offset)?;
            let (width, height, n_mips) = (r.u32()?, r.u32()?, r.u32()?);
            r.take(8)?; // shiftX, shiftY
            let format = r.u8()?;
            let sampler = r.u8()?;
            if format != FORMAT_BC1 && format != FORMAT_BC1_IN_DOCS {
                return Err(bad(format!(
                    "latent format {format} is neither BC1 code {FORMAT_BC1} nor the document's {FORMAT_BC1_IN_DOCS}"
                )));
            }
            let max_side = width.max(height);
            if width == 0 || height == 0 || max_side > 1 << 15 {
                return Err(bad(format!("latent size {width}x{height}")));
            }
            if n_mips == 0 || n_mips > 32 - max_side.leading_zeros() {
                return Err(bad(format!("{n_mips} mips for {width}x{height}")));
            }
            let len = (0..n_mips).map(|m| mip_bytes(width, height, m)).sum();
            latents.push(TsncLatent {
                width,
                height,
                n_mips,
                sampler,
                data: r.take(len)?.to_vec(),
            });
        }
        if r.at != bytes.len() {
            return Err(bad(format!("{} trailing bytes", bytes.len() - r.at)));
        }
        Ok(Self {
            hash,
            activation,
            layers,
            latents,
        })
    }

    /// Serialize to `.tsnc` version 2 bytes. Shifts are written as zero and the format code is 0.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header = HEADER_FIXED + 8 * self.latents.len();
        let network: usize = 6 + self
            .layers
            .iter()
            .map(|l| 16 + 2 * (l.weights.len() + l.bias.len()))
            .sum::<usize>();

        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.extend_from_slice(&self.hash.to_le_bytes());
        out.extend_from_slice(&(header as u64).to_le_bytes());
        out.extend_from_slice(&(self.latents.len() as u32).to_le_bytes());
        let mut offset = (header + network) as u64;
        for latent in &self.latents {
            out.extend_from_slice(&offset.to_le_bytes());
            offset += 22 + latent.data.len() as u64;
        }

        out.extend_from_slice(&3u32.to_le_bytes());
        out.push(VALUE_F16);
        out.push(self.activation.code());
        for l in &self.layers {
            for v in [
                l.width,
                l.height,
                l.weights.len() as u32,
                l.bias.len() as u32,
            ] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in l.weights.iter().chain(&l.bias) {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }

        for latent in &self.latents {
            for v in [latent.width, latent.height, latent.n_mips, 0, 0] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.push(FORMAT_BC1);
            out.push(latent.sampler);
            out.extend_from_slice(&latent.data);
        }
        out
    }

    /// Number of meaningful output values per texel: the width of the last layer.
    pub fn output_channels(&self) -> usize {
        self.layers[2].width as usize
    }

    /// Run the network on one input vector. fp16 weights, f32 accumulation.
    /// Only the first [`Tsnc::output_channels`] values are meaningful.
    pub fn eval(&self, input: &[f32; INPUTS]) -> [f32; MAX_OUTPUTS] {
        let mut a = [0.0f32; MAX_DEPTH];
        let mut b = [0.0f32; MAX_DEPTH];
        let mut c = [0.0f32; MAX_DEPTH];
        let forward = |layer: &TsncLayer, x: &[f32], y: &mut [f32]| {
            for (r, y) in y.iter_mut().enumerate().take(layer.width as usize) {
                let mut acc = f32::from(layer.bias[r]);
                for (c, x) in x.iter().enumerate().take(layer.height as usize) {
                    acc += f32::from(layer.weight(r, c)) * x;
                }
                *y = acc;
            }
        };
        forward(&self.layers[0], input, &mut a);
        a.iter_mut().for_each(|v| *v = self.activation.apply(*v));
        forward(&self.layers[1], &a, &mut b);
        b.iter_mut().for_each(|v| *v = self.activation.apply(*v));
        forward(&self.layers[2], &b, &mut c);
        c[..MAX_OUTPUTS].try_into().expect("12 outputs")
    }

    /// Output size of mip `level`; the outputs are as large as latent 0.
    pub fn mip_size(&self, level: u32) -> Result<(u32, u32)> {
        let base = &self.latents[0];
        if level >= base.n_mips {
            return Err(bad(format!("mip {level} of {}", base.n_mips)));
        }
        Ok(((base.width >> level).max(1), (base.height >> level).max(1)))
    }

    /// Which two mips of `latent` output mip `level` reads, and the blend.
    pub fn latent_mips(&self, latent: usize, level: u32) -> (u32, u32, f32) {
        let count = self.latents[latent].n_mips;
        let mip = level as f32 / self.latents[0].n_mips as f32 * (count - 1) as f32;
        let low = (mip as u32).min(count - 1);
        (low, (low + 1).min(count - 1), mip - low as f32)
    }

    /// Mip of `latent` that a sample of output mip `level` reads at sample
    /// time: the one with the same texel density, clamped to the chain.
    pub fn sample_mip(&self, latent: usize, level: u32) -> u32 {
        let downscale = (self.latents[0].width / self.latents[latent].width).max(1);
        level
            .saturating_sub(downscale.ilog2())
            .min(self.latents[latent].n_mips - 1)
    }

    /// Decode one point sample at `u, v` in `[0, 1]` of output mip `level`,
    /// reading one latent mip each ([`Tsnc::sample_mip`]).
    pub fn decode_sample(&self, u: f32, v: f32, level: u32) -> [f32; MAX_OUTPUTS] {
        let mut input = [0.0f32; INPUTS];
        for (i, latent) in self.latents.iter().enumerate() {
            let mip = latent.mip(self.sample_mip(i, level)).expect("mip in range");
            let texel = sample_point(mip, u, v);
            for c in 0..3 {
                input[i * 3 + c] = f32::from(texel[c]) / 255.0;
            }
        }
        self.eval(&input)
    }

    /// Decode one output mip. Returns `(width, height, texels)` with
    /// [`Tsnc::output_channels`] floats per texel, row by row.
    pub fn decode_mip(&self, level: u32) -> Result<(u32, u32, Vec<f32>)> {
        let (width, height) = self.mip_size(level)?;
        let channels = self.output_channels();
        let planes: Vec<_> = (0..LATENTS)
            .map(|i| {
                let (low, high, blend) = self.latent_mips(i, level);
                let latent = &self.latents[i];
                let low = latent.mip(low).expect("mip in range");
                let high = latent.mip(high).expect("mip in range");
                (low, high, blend)
            })
            .collect();

        let mut out = vec![0.0f32; width as usize * height as usize * channels];
        let row = width as usize * channels;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let rows_per_thread = (height as usize).div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, chunk) in out.chunks_mut(row * rows_per_thread).enumerate() {
                let planes = &planes;
                scope.spawn(move || {
                    for (j, line) in chunk.chunks_mut(row).enumerate() {
                        let y = (t * rows_per_thread + j) as u32;
                        let v = (y as f32 + 0.5) / height as f32;
                        for (x, texel) in line.chunks_mut(channels).enumerate() {
                            let u = (x as f32 + 0.5) / width as f32;
                            let mut input = [0.0f32; INPUTS];
                            for (i, (low, high, blend)) in planes.iter().enumerate() {
                                let a = sample_point(*low, u, v);
                                let b = sample_point(*high, u, v);
                                for c in 0..3 {
                                    let mixed = f32::from(a[c])
                                        + (f32::from(b[c]) - f32::from(a[c])) * blend
                                        + 0.5;
                                    input[i * 3 + c] = f32::from(mixed as u8) / 255.0;
                                }
                            }
                            texel.copy_from_slice(&self.eval(&input)[..channels]);
                        }
                    }
                });
            }
        });
        Ok((width, height, out))
    }
}

/// Nearest texel of a `(width, height, blocks)` level for `u, v` in `[0, 1]`.
pub fn sample_point((width, height, data): (u32, u32, &[u8]), u: f32, v: f32) -> [u8; 3] {
    let x = ((u * width as f32) as u32).min(width - 1);
    let y = ((v * height as f32) as u32).min(height - 1);
    let at = ((y / 4) * width.div_ceil(4) + x / 4) as usize * 8;
    bc1_texel(&data[at..at + 8], (y % 4) * 4 + x % 4)
}

/// Texel `index` (row-major, 0..16) of a BC1 block, with the integer
/// truncating palette of Intel's `tsnc_block.ispc`.
pub fn bc1_texel(block: &[u8], index: u32) -> [u8; 3] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let expand = |c: u16| {
        let (r, g, b) = (
            u32::from(c >> 11),
            u32::from((c >> 5) & 63),
            u32::from(c & 31),
        );
        [
            (r << 3) | (r >> 2),
            (g << 2) | (g >> 4),
            (b << 3) | (b >> 2),
        ]
    };
    let (e0, e1) = (expand(c0), expand(c1));
    let code = (indices >> (2 * index)) & 3;
    std::array::from_fn(|i| {
        let (a, b) = (e0[i], e1[i]);
        (match code {
            0 => a,
            1 => b,
            2 if c0 > c1 => (2 * a + b) / 3,
            2 => (a + b) >> 1,
            _ if c0 > c1 => (a + 2 * b) / 3,
            _ => 0,
        }) as u8
    })
}

/// Output texture `texture` (three channels each) of one decoded texel as
/// RGBA8. Values are clamped; Intel's per-pixel path does not clamp.
pub fn rgba8(texel: &[f32], channels: usize, texture: usize) -> [u8; 4] {
    let at = |c: usize| {
        let i = texture * 3 + c;
        if i < channels {
            (texel[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        } else {
            0
        }
    };
    [at(0), at(1), at(2), 255]
}
