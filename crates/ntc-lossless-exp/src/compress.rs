//! General-purpose compressors on split BC streams, with decode timing.

use std::io::{Read, Write};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use ntc_lossless::Format;

use crate::source::CachedTexture;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compressor {
    Zstd19,
    Xz9e,
    Brotli11,
    BcCrunch,
}

impl Compressor {
    pub fn name(self) -> &'static str {
        match self {
            Compressor::Zstd19 => "zstd -19 split",
            Compressor::Xz9e => "xz -9e split",
            Compressor::Brotli11 => "brotli -q 11 split",
            Compressor::BcCrunch => "bc_crunch",
        }
    }
    pub const GENERAL: [Compressor; 3] =
        [Compressor::Zstd19, Compressor::Xz9e, Compressor::Brotli11];
}

/// Endpoint bytes and index bytes of a texture over its whole mip chain,
/// matching the existing `zstd -19 split` baseline.
pub fn split_streams(t: &CachedTexture) -> (Vec<u8>, Vec<u8>) {
    let split = t.format.endpoint_bytes();
    let blocks: usize = t.levels.iter().map(|l| l.blocks.len() / 8).sum();
    let mut ends = Vec::with_capacity(blocks * split);
    let mut indices = Vec::with_capacity(blocks * (8 - split));
    for level in &t.levels {
        for block in level.blocks.as_chunks::<8>().0 {
            ends.extend_from_slice(&block[..split]);
            indices.extend_from_slice(&block[split..]);
        }
    }
    (ends, indices)
}

pub fn compress(kind: Compressor, data: &[u8]) -> Result<Vec<u8>> {
    match kind {
        Compressor::Zstd19 => Ok(zstd::bulk::compress(data, 19)?),
        Compressor::Xz9e => {
            use xz2::stream::{Check, Stream};
            use xz2::write::XzEncoder;
            // liblzma preset 9 + LZMA_PRESET_EXTREME (0x80000000).
            let stream = Stream::new_easy_encoder(9 | (1 << 31), Check::Crc64)
                .context("xz encoder stream")?;
            let mut enc = XzEncoder::new_stream(Vec::new(), stream);
            enc.write_all(data)?;
            Ok(enc.finish()?)
        }
        Compressor::Brotli11 => {
            let mut out = Vec::new();
            {
                let mut w = brotli::CompressorWriter::new(&mut out, 4096, 11, 22);
                w.write_all(data)?;
            }
            Ok(out)
        }
        Compressor::BcCrunch => bail!("bc_crunch is not a split-stream compressor"),
    }
}

pub fn decompress(kind: Compressor, data: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    match kind {
        Compressor::Zstd19 => Ok(zstd::bulk::decompress(data, raw_len)?),
        Compressor::Xz9e => {
            let mut out = Vec::with_capacity(raw_len);
            xz2::read::XzDecoder::new(data).read_to_end(&mut out)?;
            Ok(out)
        }
        Compressor::Brotli11 => {
            let mut out = Vec::with_capacity(raw_len);
            brotli::Decompressor::new(data, 4096).read_to_end(&mut out)?;
            Ok(out)
        }
        Compressor::BcCrunch => bail!("bc_crunch is not a split-stream compressor"),
    }
}

/// Median of three decode runs after one warm-up.
pub fn decode_seconds(kind: Compressor, compressed: &[u8], raw_len: usize) -> Result<f64> {
    let check = decompress(kind, compressed, raw_len)?;
    if check.len() != raw_len {
        bail!("decode length mismatch");
    }
    let mut samples = [0.0f64; 3];
    for s in &mut samples {
        let t = Instant::now();
        let out = decompress(kind, compressed, raw_len)?;
        let dt = t.elapsed().as_secs_f64();
        if out.len() != raw_len {
            bail!("decode length mismatch");
        }
        *s = dt;
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[1])
}

pub struct CompressedStream {
    pub bytes: usize,
    pub decode_secs: f64,
}

pub fn compress_and_time(kind: Compressor, data: &[u8]) -> Result<CompressedStream> {
    if data.is_empty() {
        return Ok(CompressedStream {
            bytes: 0,
            decode_secs: 0.0,
        });
    }
    let compressed = compress(kind, data)?;
    let secs = decode_seconds(kind, &compressed, data.len())?;
    Ok(CompressedStream {
        bytes: compressed.len(),
        decode_secs: secs,
    })
}

// --- bc_crunch (C99 library, vendored under vendor/bc_crunch) ------------

#[repr(C)]
#[derive(Clone, Copy)]
enum BcFormat {
    Bc1 = 0,
    Bc3 = 1,
    Bc4 = 2,
    Bc5 = 3,
}

extern "C" {
    fn crunch_min_size() -> usize;
    fn bc_crunch(
        cruncher_memory: *mut std::ffi::c_void,
        input: *const std::ffi::c_void,
        width: u32,
        height: u32,
        format: BcFormat,
        output: *mut std::ffi::c_void,
        length: usize,
    ) -> usize;
    fn bc_decrunch(
        input: *const std::ffi::c_void,
        length: usize,
        width: u32,
        height: u32,
        format: BcFormat,
        output: *mut std::ffi::c_void,
    );
}

static CRUNCH_MEM: Mutex<Option<Vec<u64>>> = Mutex::new(None);

/// Compress every mip level as its own BC image. Returns total bytes.
pub fn bc_crunch_compress(t: &CachedTexture) -> Result<Vec<Vec<u8>>> {
    let format = match t.format {
        Format::Bc1 => BcFormat::Bc1,
        Format::Bc4 => BcFormat::Bc4,
    };
    let mut out = Vec::with_capacity(t.levels.len());
    let mut guard = CRUNCH_MEM.lock().unwrap();
    if guard.is_none() {
        let words = (unsafe { crunch_min_size() } + 7).div_ceil(8);
        *guard = Some(vec![0u64; words]);
    }
    let mem = guard.as_mut().unwrap();
    for level in &t.levels {
        let cap = level.blocks.len() * 2 + 64;
        let mut buf = vec![0u8; cap];
        // bc_crunch requires pixel dimensions that are multiples of four;
        // padding to the block grid keeps the block count identical.
        let width = level.blocks_wide() as u32 * 4;
        let height = level.blocks_high() as u32 * 4;
        let n = unsafe {
            bc_crunch(
                mem.as_mut_ptr() as *mut _,
                level.blocks.as_ptr() as *const _,
                width,
                height,
                format,
                buf.as_mut_ptr() as *mut _,
                cap,
            )
        };
        if n == 0 || n > cap {
            bail!("bc_crunch failed on {}x{}", level.width, level.height);
        }
        buf.truncate(n);
        // Verify exact reconstruction.
        let mut restored = vec![0u8; level.blocks.len()];
        unsafe {
            bc_decrunch(
                buf.as_ptr() as *const _,
                buf.len(),
                width,
                height,
                format,
                restored.as_mut_ptr() as *mut _,
            );
        }
        if restored != level.blocks {
            bail!(
                "bc_crunch round-trip mismatch on {}x{}",
                level.width,
                level.height
            );
        }
        out.push(buf);
    }
    Ok(out)
}

pub fn bc_crunch_decode_seconds(t: &CachedTexture, chunks: &[Vec<u8>]) -> Result<f64> {
    let format = match t.format {
        Format::Bc1 => BcFormat::Bc1,
        Format::Bc4 => BcFormat::Bc4,
    };
    let run = || -> Result<f64> {
        let start = Instant::now();
        for (level, chunk) in t.levels.iter().zip(chunks) {
            let mut restored = vec![0u8; level.blocks.len()];
            let width = level.blocks_wide() as u32 * 4;
            let height = level.blocks_high() as u32 * 4;
            unsafe {
                bc_decrunch(
                    chunk.as_ptr() as *const _,
                    chunk.len(),
                    width,
                    height,
                    format,
                    restored.as_mut_ptr() as *mut _,
                );
            }
            if restored != level.blocks {
                bail!("bc_crunch decode mismatch");
            }
        }
        Ok(start.elapsed().as_secs_f64())
    };
    let _ = run()?;
    let mut samples = [0.0f64; 3];
    for s in &mut samples {
        *s = run()?;
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[1])
}
