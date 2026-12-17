//! Latent-space BC1 containers and the reference BC1 decoder/sampler.
//!
//! File layout (little endian), from `load_bc1_to_graphics_buffer` in the
//! upstream sample:
//!
//! ```text
//! u32 blocks_w, u32 blocks_h, u32 mip_count_field, f32 uv_offset_x, f32 uv_offset_y
//! BC1 (DXT1) payload, 8 bytes per 4x4 block, mip 0 first
//! ```
//!
//! `width = blocks_w * 4`, `height = blocks_h * 4` and the sample's real mip
//! count is `max(1, mip_count_field - 2)`. The payload in the shipped files
//! carries more levels than that: for `tex0_0.bc1` the header declares 13,
//! the loader uses 11, and the payload is the complete 13-level chain down to
//! 1x1. The parser therefore derives the present levels by arithmetic
//! (`file_len - 20 == sum(level bytes)`) instead of trusting the field, and
//! keeps the declared count for callers that want to mirror the sample.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::{blocks_for, io_err, read_f32, read_u32, Error, Result};

/// Size in bytes of the `.bc1` header: five 4-byte fields.
pub const HEADER_LEN: u64 = 5 * 4;

#[derive(Clone, Debug)]
/// Location and size of one BC1 mip inside a `.bc1` file.
pub struct MipInfo {
    /// Mip index. Level 0 is the full size.
    pub level: u32,
    /// Mip width in texels.
    pub width: u32,
    /// Mip height in texels.
    pub height: u32,
    /// Mip width in 4x4 blocks.
    pub blocks_w: u32,
    /// Mip height in 4x4 blocks.
    pub blocks_h: u32,
    /// Byte offset of the mip's first block from the start of the file.
    pub offset: u64,
    /// Byte length of the mip's blocks, 8 bytes per block.
    pub len: u64,
}

#[derive(Debug)]
/// A parsed `.bc1` latent plane. Block data is read on demand by [`Bc1File::read_mip`].
pub struct Bc1File {
    path: PathBuf,
    /// Width of the header's block grid, in 4x4 blocks.
    pub blocks_w: u32,
    /// Height of the header's block grid, in 4x4 blocks.
    pub blocks_h: u32,
    /// Mip 0 width in texels, `blocks_w * 4`.
    pub width: u32,
    /// Mip 0 height in texels, `blocks_h * 4`.
    pub height: u32,
    /// Value of the header field; the sample uses `max(1, field - 2)`.
    pub mip_count_field: u32,
    /// Mip count the upstream loader uses, `max(1, field - 2)`.
    pub declared_mip_count: u32,
    /// Levels actually present in the payload (derived from the file size).
    pub levels_present: u32,
    /// Per-plane UV offset from header bytes 12..20. [`crate::latent::LatentMips::sample`] adds it to the sample coordinates.
    pub uv_offset: [f32; 2],
    /// Mip table for the levels present in the payload, mip 0 first.
    pub mips: Vec<MipInfo>,
    /// Total file length in bytes.
    pub file_len: u64,
}

impl Bc1File {
    /// Open a `.bc1` file and build its mip table from the file size. Only the header is read up front.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut file = File::open(path).map_err(|e| io_err(path, e))?;
        let file_len = file.metadata().map_err(|e| io_err(path, e))?.len();
        let mut header = [0u8; HEADER_LEN as usize];
        file.read_exact(&mut header).map_err(|e| io_err(path, e))?;

        let blocks_w = read_u32(&header, 0, "bc1")?;
        let blocks_h = read_u32(&header, 4, "bc1")?;
        let mip_count_field = read_u32(&header, 8, "bc1")?;
        let uv_offset = [read_f32(&header, 12, "bc1")?, read_f32(&header, 16, "bc1")?];
        if blocks_w == 0 || blocks_h == 0 {
            return Err(Error::format("bc1", "zero-sized block grid"));
        }
        if file_len < HEADER_LEN {
            return Err(Error::format("bc1", "file shorter than header"));
        }
        let width = blocks_w
            .checked_mul(4)
            .ok_or_else(|| Error::format("bc1", "width overflow"))?;
        let height = blocks_h
            .checked_mul(4)
            .ok_or_else(|| Error::format("bc1", "height overflow"))?;
        let payload_len = file_len - HEADER_LEN;

        let chain = crate::mip_chain(width, height);
        let mut mips = Vec::new();
        let mut offset = 0u64;
        for (level, (w, h)) in chain.iter().copied().enumerate() {
            let (bw, bh) = blocks_for(w, h);
            let len = u64::from(bw) * u64::from(bh) * 8;
            if offset + len > payload_len {
                break;
            }
            mips.push(MipInfo {
                level: level as u32,
                width: w,
                height: h,
                blocks_w: bw,
                blocks_h: bh,
                offset: HEADER_LEN + offset,
                len,
            });
            offset += len;
        }
        if offset != payload_len {
            return Err(Error::format(
                "bc1",
                format!(
                    "payload does not close: header {HEADER_LEN} + first {} mip levels = {}, file is {}",
                    mips.len(),
                    HEADER_LEN + offset,
                    file_len
                ),
            ));
        }
        if mips.is_empty() {
            return Err(Error::format("bc1", "no complete mip level in payload"));
        }
        let declared_mip_count = mip_count_field.saturating_sub(2).max(1);
        if declared_mip_count > mips.len() as u32 {
            return Err(Error::format(
                "bc1",
                format!(
                    "header declares {declared_mip_count} mips but only {} are present",
                    mips.len()
                ),
            ));
        }
        if uv_offset.iter().any(|v| !v.is_finite()) {
            return Err(Error::format("bc1", "non-finite uv offset"));
        }

        Ok(Self {
            path: path.to_path_buf(),
            blocks_w,
            blocks_h,
            width,
            height,
            mip_count_field,
            declared_mip_count,
            levels_present: mips.len() as u32,
            uv_offset,
            mips,
            file_len,
        })
    }

    /// Path the file was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Mip table entry for `level`. Errors if the payload does not contain that level.
    pub fn mip(&self, level: u32) -> Result<&MipInfo> {
        self.mips.get(level as usize).ok_or_else(|| {
            Error::format(
                "bc1",
                format!(
                    "mip {level} requested, file has {} levels",
                    self.levels_present
                ),
            )
        })
    }

    /// Read one mip level's blocks. The caller pays only for the level asked.
    pub fn read_mip(&self, level: u32) -> Result<Bc1Mip> {
        let info = self.mip(level)?.clone();
        let mut file = File::open(&self.path).map_err(|e| io_err(&self.path, e))?;
        file.seek(SeekFrom::Start(info.offset))
            .map_err(|e| io_err(&self.path, e))?;
        let mut blocks = vec![0u8; info.len as usize];
        file.read_exact(&mut blocks)
            .map_err(|e| io_err(&self.path, e))?;
        Ok(Bc1Mip {
            width: info.width,
            height: info.height,
            blocks_w: info.blocks_w,
            blocks_h: info.blocks_h,
            blocks,
        })
    }
}

/// One decoded-on-demand BC1 mip.
#[derive(Clone, Debug)]
pub struct Bc1Mip {
    /// Mip width in texels.
    pub width: u32,
    /// Mip height in texels.
    pub height: u32,
    /// Mip width in 4x4 blocks.
    pub blocks_w: u32,
    /// Mip height in 4x4 blocks.
    pub blocks_h: u32,
    /// BC1 data, 8 bytes per block, row-major by block.
    pub blocks: Vec<u8>,
}

impl Bc1Mip {
    #[inline]
    /// Raw 8-byte BC1 block at block column `bx`, block row `by`. Panics if out of range.
    pub fn block(&self, bx: u32, by: u32) -> &[u8] {
        let i = (by as usize * self.blocks_w as usize + bx as usize) * 8;
        &self.blocks[i..i + 8]
    }

    /// Decode the 16 texels of a block into linear 0..1 RGB.
    pub fn decode_block(&self, bx: u32, by: u32) -> [[f32; 3]; 16] {
        decode_block(self.block(bx, by))
    }

    /// Clamp-to-edge, bilinear sample in normalized UV space.
    pub fn sample(&self, u: f32, v: f32) -> [f32; 3] {
        let u = if u.is_nan() { 0.0 } else { u.clamp(0.0, 1.0) };
        let v = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = fx - x0;
        let ty = fy - y0;
        let x0 = x0 as i64;
        let y0 = y0 as i64;

        let clamp_x = |x: i64| x.clamp(0, self.width as i64 - 1) as u32;
        let clamp_y = |y: i64| y.clamp(0, self.height as i64 - 1) as u32;
        let c00 = self.texel(clamp_x(x0), clamp_y(y0));
        let c10 = self.texel(clamp_x(x0 + 1), clamp_y(y0));
        let c01 = self.texel(clamp_x(x0), clamp_y(y0 + 1));
        let c11 = self.texel(clamp_x(x0 + 1), clamp_y(y0 + 1));

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let top = c00[c] * (1.0 - tx) + c10[c] * tx;
            let bot = c01[c] * (1.0 - tx) + c11[c] * tx;
            out[c] = top * (1.0 - ty) + bot * ty;
        }
        out
    }

    #[inline]
    /// Decoded linear RGB in 0..1 of texel `(x, y)`, using the same arithmetic as `decode_block`.
    pub fn texel(&self, x: u32, y: u32) -> [f32; 3] {
        let bx = x / 4;
        let by = y / 4;
        let palette = decode_block(self.block(bx, by));
        palette[((y % 4) * 4 + (x % 4)) as usize]
    }
}

/// BC1 RGB palette + indices, decoded with the same float path as the shader.
///
/// Endpoints are expanded by bit replication to 8 bits and divided by 255;
/// the two interpolants are `(2*c0+c1)/3` and `(c0+2*c1)/3` in f32 (or the
/// 3-colour midpoint and opaque black when `c0 <= c1`). Both the CPU reference
/// and the GLSL decoder use exactly this arithmetic, so the two paths see the
/// same latents bit for bit.
pub fn decode_block(block: &[u8]) -> [[f32; 3]; 16] {
    debug_assert_eq!(block.len(), 8);
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);

    let p0 = expand565(c0);
    let p1 = expand565(c1);
    let (p2, p3) = if c0 > c1 {
        (
            [
                (2.0 * p0[0] + p1[0]) / 3.0,
                (2.0 * p0[1] + p1[1]) / 3.0,
                (2.0 * p0[2] + p1[2]) / 3.0,
            ],
            [
                (p0[0] + 2.0 * p1[0]) / 3.0,
                (p0[1] + 2.0 * p1[1]) / 3.0,
                (p0[2] + 2.0 * p1[2]) / 3.0,
            ],
        )
    } else {
        (
            [
                (p0[0] + p1[0]) * 0.5,
                (p0[1] + p1[1]) * 0.5,
                (p0[2] + p1[2]) * 0.5,
            ],
            [0.0, 0.0, 0.0],
        )
    };
    let palette = [p0, p1, p2, p3];
    let mut out = [[0.0f32; 3]; 16];
    for (i, texel) in out.iter_mut().enumerate() {
        let k = ((indices >> (2 * i)) & 3) as usize;
        *texel = palette[k];
    }
    out
}

#[inline]
/// Expand a packed RGB565 colour to RGB in 0..1 by bit replication.
pub fn expand565(c: u16) -> [f32; 3] {
    let r5 = u32::from((c >> 11) & 0x1f);
    let g6 = u32::from((c >> 5) & 0x3f);
    let b5 = u32::from(c & 0x1f);
    let r8 = (r5 << 3) | (r5 >> 2);
    let g8 = (g6 << 2) | (g6 >> 4);
    let b8 = (b5 << 3) | (b5 >> 2);
    [r8 as f32 / 255.0, g8 as f32 / 255.0, b8 as f32 / 255.0]
}
