//! BC1 and BC4 block fields and their exact (rational) palettes.

use anyhow::{anyhow, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Bc1,
    Bc4,
}

/// One mip level of a BC texture.
#[derive(Clone, Debug)]
pub struct Level {
    pub width: u32,
    pub height: u32,
    pub blocks: Vec<u8>,
}

impl Level {
    pub fn blocks_wide(&self) -> usize {
        self.width.div_ceil(4) as usize
    }

    pub fn blocks_high(&self) -> usize {
        self.height.div_ceil(4) as usize
    }
}

/// Decoded RGBA8 texels of a level: the definition of "lossless" here.
pub fn texels(format: Format, level: &Level) -> Result<Vec<u8>> {
    rgbcx::decode(level.width, level.height, &level.blocks, format.rgbcx())
        .map_err(|e| anyhow!("BC decode: {e}"))
}

/// A palette entry as integers in units of `1 / Format::scale()` of an 8-bit
/// step, plus opacity. Equal entries here decode to equal texels under any
/// interpolation rounding, which makes their indices interchangeable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub color: [i64; 3],
    pub opaque: bool,
}

impl Format {
    pub fn channels(self) -> usize {
        match self {
            Format::Bc1 => 3,
            Format::Bc4 => 1,
        }
    }

    /// Bytes of each 8-byte block that hold the two endpoints.
    pub fn endpoint_bytes(self) -> usize {
        match self {
            Format::Bc1 => 4,
            Format::Bc4 => 2,
        }
    }

    pub fn index_bits(self) -> u32 {
        match self {
            Format::Bc1 => 2,
            Format::Bc4 => 3,
        }
    }

    /// Largest value of each endpoint channel.
    pub fn endpoint_max(self, channel: usize) -> u32 {
        match self {
            Format::Bc1 => [31, 63, 31][channel],
            Format::Bc4 => 255,
        }
    }

    pub fn scale(self) -> i64 {
        match self {
            Format::Bc1 => 6,
            Format::Bc4 => 35,
        }
    }

    pub(crate) fn rgbcx(self) -> rgbcx::Format {
        match self {
            Format::Bc1 => rgbcx::Format::Bc1,
            Format::Bc4 => rgbcx::Format::Bc4,
        }
    }

    /// The two endpoints of a block, per channel (BC4 uses channel 0).
    pub fn endpoints(self, block: &[u8]) -> [[u32; 3]; 2] {
        match self {
            Format::Bc1 => std::array::from_fn(|e| {
                let c = u32::from(u16::from_le_bytes([block[2 * e], block[2 * e + 1]]));
                [c >> 11, (c >> 5) & 63, c & 31]
            }),
            Format::Bc4 => std::array::from_fn(|e| [u32::from(block[e]), 0, 0]),
        }
    }

    pub fn write_endpoints(self, ends: [[u32; 3]; 2], block: &mut [u8]) {
        for (e, v) in ends.iter().enumerate() {
            match self {
                Format::Bc1 => {
                    let c = ((v[0] << 11) | (v[1] << 5) | v[2]) as u16;
                    block[2 * e..2 * e + 2].copy_from_slice(&c.to_le_bytes());
                }
                Format::Bc4 => block[e] = v[0] as u8,
            }
        }
    }

    /// Index of texel `i` (row-major, 0..16).
    pub fn index(self, block: &[u8], i: usize) -> usize {
        let bits = u64::from_le_bytes(block.try_into().expect("8-byte block"));
        let at = self.endpoint_bytes() * 8 + i * self.index_bits() as usize;
        ((bits >> at) & ((1 << self.index_bits()) - 1)) as usize
    }

    pub fn write_index(self, block: &mut [u8], i: usize, index: usize) {
        let at = self.endpoint_bytes() * 8 + i * self.index_bits() as usize;
        let bits = u64::from_le_bytes((&*block).try_into().expect("8-byte block"));
        block.copy_from_slice(&(bits | (index as u64) << at).to_le_bytes());
    }

    /// The palette the decoder reconstructs from the endpoints. Only the first
    /// `1 << index_bits()` entries are meaningful.
    pub fn palette(self, ends: [[u32; 3]; 2]) -> [Entry; 8] {
        let mut out = [Entry {
            color: [0; 3],
            opaque: true,
        }; 8];
        match self {
            Format::Bc1 => {
                let expand = |v: [u32; 3]| {
                    [
                        i64::from((v[0] << 3) | (v[0] >> 2)),
                        i64::from((v[1] << 2) | (v[1] >> 4)),
                        i64::from((v[2] << 3) | (v[2] >> 2)),
                    ]
                };
                let (a, b) = (expand(ends[0]), expand(ends[1]));
                let packed = |v: [u32; 3]| (v[0] << 11) | (v[1] << 5) | v[2];
                let four = packed(ends[0]) > packed(ends[1]);
                for c in 0..3 {
                    out[0].color[c] = 6 * a[c];
                    out[1].color[c] = 6 * b[c];
                    if four {
                        out[2].color[c] = 2 * (2 * a[c] + b[c]);
                        out[3].color[c] = 2 * (a[c] + 2 * b[c]);
                    } else {
                        out[2].color[c] = 3 * (a[c] + b[c]);
                    }
                }
                out[3].opaque = four;
            }
            Format::Bc4 => {
                let (a, b) = (i64::from(ends[0][0]), i64::from(ends[1][0]));
                out[0].color[0] = 35 * a;
                out[1].color[0] = 35 * b;
                if a > b {
                    for i in 0..6 {
                        out[i + 2].color[0] = 5 * ((6 - i as i64) * a + (i as i64 + 1) * b);
                    }
                } else {
                    for i in 0..4 {
                        out[i + 2].color[0] = 7 * ((4 - i as i64) * a + (i as i64 + 1) * b);
                    }
                    out[7].color[0] = 35 * 255;
                }
            }
        }
        out
    }
}
