//! BC6H baseline container (`.bc6`).
//!
//! Header is three u32s: `blocks_w, blocks_h, mip_count_field`. The upstream
//! loader uses `max(1, field - 2)` mips; the payload again holds more levels
//! than declared. For the michel files the header reads `1024, 1024, 12` and
//! the payload is the 12-level chain 4096 down to 2x2 (`22_369_632` bytes);
//! level 13 (1x1) is not present.
//!
//! BC6H decode is only used for the `compare` baseline, so it delegates to
//! `bcn-decode` (MIT/Apache, spec-derived, no unsafe) and returns f32 RGB.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::{blocks_for, io_err, read_u32, Error, Result};

pub const HEADER_LEN: u64 = 3 * 4;

#[derive(Clone, Debug)]
pub struct Bc6MipInfo {
    pub level: u32,
    pub width: u32,
    pub height: u32,
    pub blocks_w: u32,
    pub blocks_h: u32,
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug)]
pub struct Bc6File {
    path: PathBuf,
    pub blocks_w: u32,
    pub blocks_h: u32,
    pub width: u32,
    pub height: u32,
    pub mip_count_field: u32,
    pub declared_mip_count: u32,
    pub levels_present: u32,
    pub mips: Vec<Bc6MipInfo>,
    pub file_len: u64,
}

impl Bc6File {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut file = File::open(path).map_err(|e| io_err(path, e))?;
        let file_len = file.metadata().map_err(|e| io_err(path, e))?.len();
        let mut header = [0u8; HEADER_LEN as usize];
        file.read_exact(&mut header).map_err(|e| io_err(path, e))?;
        let blocks_w = read_u32(&header, 0, "bc6")?;
        let blocks_h = read_u32(&header, 4, "bc6")?;
        let mip_count_field = read_u32(&header, 8, "bc6")?;
        if blocks_w == 0 || blocks_h == 0 {
            return Err(Error::format("bc6", "zero-sized block grid"));
        }
        let width = blocks_w
            .checked_mul(4)
            .ok_or_else(|| Error::format("bc6", "width overflow"))?;
        let height = blocks_h
            .checked_mul(4)
            .ok_or_else(|| Error::format("bc6", "height overflow"))?;
        let payload_len = file_len
            .checked_sub(HEADER_LEN)
            .ok_or_else(|| Error::format("bc6", "file shorter than header"))?;

        let chain = crate::mip_chain(width, height);
        let mut mips = Vec::new();
        let mut offset = 0u64;
        for (level, (w, h)) in chain.iter().copied().enumerate() {
            let (bw, bh) = blocks_for(w, h);
            let len = u64::from(bw) * u64::from(bh) * 16;
            if offset + len > payload_len {
                break;
            }
            mips.push(Bc6MipInfo {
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
                "bc6",
                format!(
                    "payload does not close: header {HEADER_LEN} + first {} levels = {}, file is {}",
                    mips.len(),
                    HEADER_LEN + offset,
                    file_len
                ),
            ));
        }
        if mips.is_empty() {
            return Err(Error::format("bc6", "no complete level in payload"));
        }
        let declared_mip_count = mip_count_field.saturating_sub(2).max(1);
        if declared_mip_count > mips.len() as u32 {
            return Err(Error::format(
                "bc6",
                format!(
                    "header declares {declared_mip_count} mips but only {} are present",
                    mips.len()
                ),
            ));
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
            mips,
            file_len,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn read_level(&self, level: u32) -> Result<Vec<u8>> {
        let info = self.mips.get(level as usize).ok_or_else(|| {
            Error::format(
                "bc6",
                format!("level {level} requested, file has {}", self.levels_present),
            )
        })?;
        let mut file = File::open(&self.path).map_err(|e| io_err(&self.path, e))?;
        file.seek(SeekFrom::Start(info.offset))
            .map_err(|e| io_err(&self.path, e))?;
        let mut data = vec![0u8; info.len as usize];
        file.read_exact(&mut data)
            .map_err(|e| io_err(&self.path, e))?;
        Ok(data)
    }

    /// Read `block_rows` block rows starting at `block_y0`. Used by `compare`
    /// to decode the BC6H baseline in bands.
    pub fn read_block_rows(&self, level: u32, block_y0: u32, block_rows: u32) -> Result<Vec<u8>> {
        let info = self.mips.get(level as usize).ok_or_else(|| {
            Error::format(
                "bc6",
                format!("level {level} requested, file has {}", self.levels_present),
            )
        })?;
        if block_y0 + block_rows > info.blocks_h {
            return Err(Error::format(
                "bc6",
                format!(
                    "block rows {block_y0}..{} exceed {}",
                    block_y0 + block_rows,
                    info.blocks_h
                ),
            ));
        }
        let offset = info.offset + u64::from(block_y0) * u64::from(info.blocks_w) * 16;
        let len = u64::from(block_rows) * u64::from(info.blocks_w) * 16;
        let mut file = File::open(&self.path).map_err(|e| io_err(&self.path, e))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| io_err(&self.path, e))?;
        let mut data = vec![0u8; len as usize];
        file.read_exact(&mut data)
            .map_err(|e| io_err(&self.path, e))?;
        Ok(data)
    }

    /// Decode a band of 4x4 block rows to f32 RGBA, top row first.
    pub fn decode_block_rows_rgba_f32(
        &self,
        level: u32,
        block_y0: u32,
        block_rows: u32,
    ) -> Result<Vec<f32>> {
        let info = self.mips.get(level as usize).ok_or_else(|| {
            Error::format(
                "bc6",
                format!("level {level} requested, file has {}", self.levels_present),
            )
        })?;
        let data = self.read_block_rows(level, block_y0, block_rows)?;
        let width = info.width as usize;
        let height = block_rows as usize * 4;
        let mut out = vec![0.0f32; width * height * 4];
        bcn_decode::decode_rgba_f32(bcn_decode::Format::Bc6hUf16, &data, width, height, &mut out)
            .map_err(|e| Error::format("bc6", format!("decode failed: {e}")))?;
        Ok(out)
    }

    /// Decode a level to tightly packed f32 RGBA. BC6H is unsigned half
    /// float (`DXGI_FORMAT_BC6H_UF16` per the sample's `TextureFormat::BC6_RGB`).
    pub fn decode_level_rgba_f32(&self, level: u32) -> Result<Vec<f32>> {
        let info = self
            .mips
            .get(level as usize)
            .ok_or_else(|| Error::format("bc6", format!("level {level} not present")))?;
        let data = self.read_level(level)?;
        let mut out = vec![0.0f32; info.width as usize * info.height as usize * 4];
        bcn_decode::decode_rgba_f32(
            bcn_decode::Format::Bc6hUf16,
            &data,
            info.width as usize,
            info.height as usize,
            &mut out,
        )
        .map_err(|e| Error::format("bc6", format!("decode failed: {e}")))?;
        Ok(out)
    }
}
