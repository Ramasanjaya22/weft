//! Uncompressed material textures (`.tex_bin`).
//!
//! Upstream `binary_texture::export_binary_texture` writes
//! `[width, height, depth, mip_count, format, type]` as six u32s followed by
//! `pack_vector_bytes`, which stores the byte count as `size_t` (u64 on
//! the 64-bit build that produced the shipped files) and then the raw
//! bytes. `BinaryTexture::data` is a `std::vector<char>`, so the count is
//! bytes, not elements. For `tex0.tex_bin` that reads:
//!
//! `4096, 4096, 1, 13, 9, 2`, payload byte count `89_478_484`, which is
//! `4 * sum(mip texels)` for the 13-level chain.
//!
//! So field 4 is the mip count (13 levels, 4096 down to 1), field 5 is
//! `TextureFormat::R8G8B8A8_UNorm` (enum index 9) and field 6 is
//! `TextureType::Tex2D` (enum index 2). The checked invariants are
//! `32 + payload_bytes == file_len` and
//! `payload_bytes == 4 * sum(mip texels)`: four explicit channels, one
//! byte each.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::{io_err, read_u32, Error, Result};

/// Size in bytes of the `.tex_bin` header: six 4-byte fields and an 8-byte payload byte count.
pub const HEADER_LEN: u64 = 6 * 4 + 8;
/// `format` value of `R8G8B8A8_UNorm`, enum index 9. The only format accepted.
pub const RGBA8: u32 = 9;
/// `texture_type` value of `Tex2D`, enum index 2. The only type accepted.
pub const TEX2D: u32 = 2;

#[derive(Debug)]
/// A parsed `.tex_bin` uncompressed RGBA8 2D texture. Mip data is read on demand.
pub struct TexBin {
    path: PathBuf,
    /// Mip 0 width in texels.
    pub width: u32,
    /// Mip 0 height in texels.
    pub height: u32,
    /// Depth field. Always 1 for an accepted file.
    pub depth: u32,
    /// Number of mip levels, equal to the full chain down to 1x1.
    pub mip_count: u32,
    /// Format field. Always [`RGBA8`] for an accepted file.
    pub format: u32,
    /// Texture type field. Always [`TEX2D`] for an accepted file.
    pub texture_type: u32,
    /// Total texels over all mips, `payload bytes / 4`.
    pub element_count: u64,
    /// Start of each mip in texels, counted from the start of the payload. Mip 0 starts at 0.
    pub mip_offsets: Vec<u64>,
    /// Total file length in bytes.
    pub file_len: u64,
}

impl TexBin {
    /// Open a `.tex_bin` file and check its header, payload length and mip chain.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut file = File::open(path).map_err(|e| io_err(path, e))?;
        let file_len = file.metadata().map_err(|e| io_err(path, e))?.len();
        let mut header = [0u8; HEADER_LEN as usize];
        file.read_exact(&mut header).map_err(|e| io_err(path, e))?;

        let width = read_u32(&header, 0, "tex_bin")?;
        let height = read_u32(&header, 4, "tex_bin")?;
        let depth = read_u32(&header, 8, "tex_bin")?;
        let mip_count = read_u32(&header, 12, "tex_bin")?;
        let format = read_u32(&header, 16, "tex_bin")?;
        let texture_type = read_u32(&header, 20, "tex_bin")?;
        let payload_bytes = u64::from_le_bytes(
            header[24..32]
                .try_into()
                .expect("header is exactly 32 bytes"),
        );
        if payload_bytes % 4 != 0 {
            return Err(Error::format(
                "tex_bin",
                "payload byte count is not a multiple of 4",
            ));
        }
        let element_count = payload_bytes / 4;

        if width == 0 || height == 0 {
            return Err(Error::format("tex_bin", "zero dimension"));
        }
        if depth != 1 {
            return Err(Error::format(
                "tex_bin",
                format!("expected Tex2D depth 1, got {depth}"),
            ));
        }
        if format != RGBA8 {
            return Err(Error::format(
                "tex_bin",
                format!("expected R8G8B8A8_UNorm (9), got format {format}"),
            ));
        }
        if texture_type != TEX2D {
            return Err(Error::format(
                "tex_bin",
                format!("expected Tex2D (2), got type {texture_type}"),
            ));
        }
        let payload_len = file_len
            .checked_sub(HEADER_LEN)
            .ok_or_else(|| Error::format("tex_bin", "file shorter than header"))?;
        let expected_payload = payload_bytes;
        if payload_len != expected_payload {
            return Err(Error::format(
                "tex_bin",
                format!(
                    "payload does not close: file {} - header {HEADER_LEN} = {} but header byte count = {expected_payload}",
                    file_len, payload_len
                ),
            ));
        }

        let chain = crate::mip_chain(width, height);
        if chain.len() as u32 != mip_count {
            return Err(Error::format(
                "tex_bin",
                format!(
                    "mip_count {mip_count} does not match derived chain length {} for {width}x{height}",
                    chain.len()
                ),
            ));
        }
        let mut total = 0u64;
        let mut mip_offsets = Vec::with_capacity(chain.len());
        for (w, h) in &chain {
            mip_offsets.push(total);
            total += u64::from(*w) * u64::from(*h);
        }
        if total != element_count {
            return Err(Error::format(
                "tex_bin",
                format!(
                    "channel invariant failed: sum(mip texels) = {total}, header count = {element_count}"
                ),
            ));
        }

        Ok(Self {
            path: path.to_path_buf(),
            width,
            height,
            depth,
            mip_count,
            format,
            texture_type,
            element_count,
            mip_offsets,
            file_len,
        })
    }

    /// Path the file was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Read a band of rows from a mip, tightly packed RGBA8. Used by
    /// `compare` so the 4096^2 ground truth is never fully resident.
    pub fn read_rows(&self, level: u32, y0: u32, rows: u32) -> Result<Vec<u8>> {
        if level >= self.mip_count {
            return Err(Error::format(
                "tex_bin",
                format!("mip {level} out of range"),
            ));
        }
        let (w, h) = mip_dims(self.width, self.height, level);
        if y0 + rows > h {
            return Err(Error::format(
                "tex_bin",
                format!("rows {y0}..{} exceed mip height {h}", y0 + rows),
            ));
        }
        let offset =
            HEADER_LEN + self.mip_offsets[level as usize] * 4 + u64::from(y0) * u64::from(w) * 4;
        let len = u64::from(rows) * u64::from(w) * 4;
        let mut file = File::open(&self.path).map_err(|e| io_err(&self.path, e))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| io_err(&self.path, e))?;
        let mut data = vec![0u8; len as usize];
        file.read_exact(&mut data)
            .map_err(|e| io_err(&self.path, e))?;
        Ok(data)
    }

    /// Read a whole mip as tightly packed RGBA8.
    pub fn read_mip(&self, level: u32) -> Result<Vec<u8>> {
        if level >= self.mip_count {
            return Err(Error::format(
                "tex_bin",
                format!("mip {level} requested, file has {}", self.mip_count),
            ));
        }
        let (w, h) = mip_dims(self.width, self.height, level);
        let len = u64::from(w) * u64::from(h) * 4;
        let offset = HEADER_LEN + self.mip_offsets[level as usize] * 4;
        let mut file = File::open(&self.path).map_err(|e| io_err(&self.path, e))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| io_err(&self.path, e))?;
        let mut data = vec![0u8; len as usize];
        file.read_exact(&mut data)
            .map_err(|e| io_err(&self.path, e))?;
        Ok(data)
    }
}

/// Width and height of mip `level` for a `width` by `height` base. Each step halves both, clamped to at least 1.
pub fn mip_dims(mut width: u32, mut height: u32, level: u32) -> (u32, u32) {
    for _ in 0..level {
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    (width, height)
}
