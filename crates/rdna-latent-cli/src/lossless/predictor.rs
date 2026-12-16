//! U1 predictor: a small stored image, bilinearly upsampled.
//!
//! One image texel covers `1 << shift` blocks per side and holds the mean of
//! the reference texels under it, quantised to `bits` bits. `bits == 0` stores
//! one 8-bit mean for the whole level.

use anyhow::{bail, ensure, Result};

use crate::lossless::blocks::Format;
use crate::lossless::rans;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub shift: u8,
    pub bits: u8,
}

pub struct Image {
    pub variant: Variant,
    channels: usize,
    width: usize,
    height: usize,
    /// Quantised values, `[(y * width + x) * channels + c]`.
    values: Vec<u8>,
}

impl Image {
    fn size(variant: Variant, width: u32, height: u32) -> (usize, usize) {
        if variant.bits == 0 {
            return (1, 1);
        }
        let cell = 4usize << variant.shift;
        (
            (width as usize).div_ceil(cell),
            (height as usize).div_ceil(cell),
        )
    }

    fn depth(&self) -> u32 {
        if self.variant.bits == 0 {
            8
        } else {
            u32::from(self.variant.bits)
        }
    }

    /// Fit to the reference RGBA8 texels of a level.
    pub fn fit(format: Format, variant: Variant, rgba: &[u8], width: u32, height: u32) -> Self {
        let channels = format.channels();
        let (w, h) = Self::size(variant, width, height);
        let mut sum = vec![0u64; w * h * channels];
        let mut count = vec![0u64; w * h];
        let cell = 4usize << variant.shift;
        for y in 0..height as usize {
            for x in 0..width as usize {
                let at = if variant.bits == 0 {
                    0
                } else {
                    (y / cell) * w + x / cell
                };
                count[at] += 1;
                for c in 0..channels {
                    sum[at * channels + c] += u64::from(rgba[(y * width as usize + x) * 4 + c]);
                }
            }
        }
        let mut image = Self {
            variant,
            channels,
            width: w,
            height: h,
            values: Vec::new(),
        };
        let top = (1u64 << image.depth()) - 1;
        image.values = sum
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let n = count[i / channels];
                ((2 * s * top + 255 * n) / (2 * 255 * n)) as u8
            })
            .collect();
        image
    }

    fn texel(&self, x: i64, y: i64, c: usize) -> i64 {
        let x = x.clamp(0, self.width as i64 - 1) as usize;
        let y = y.clamp(0, self.height as i64 - 1) as usize;
        let top = (1i64 << self.depth()) - 1;
        let v = i64::from(self.values[(y * self.width + x) * self.channels + c]);
        (v * 255 * 2 + top) / (2 * top)
    }

    /// Predicted texel `(x, y)` of the level, in 1/64 of an 8-bit step.
    pub fn guess(&self, x: usize, y: usize) -> [i64; 3] {
        let mut out = [0i64; 3];
        let cell = 4i64 << self.variant.shift;
        let span = 2 * cell;
        let (u, v) = (2 * x as i64 + 1 - cell, 2 * y as i64 + 1 - cell);
        let (x0, fx) = (u.div_euclid(span), u.rem_euclid(span));
        let (y0, fy) = (v.div_euclid(span), v.rem_euclid(span));
        for (c, o) in out.iter_mut().enumerate().take(self.channels) {
            let top = self.texel(x0, y0, c) * (span - fx) + self.texel(x0 + 1, y0, c) * fx;
            let low = self.texel(x0, y0 + 1, c) * (span - fx) + self.texel(x0 + 1, y0 + 1, c) * fx;
            *o = (top * (span - fy) + low * fy) * 64 / (span * span);
        }
        out
    }

    /// LOCO-I median prediction from the left, upper and upper-left values.
    fn median(&self, values: &[u8], x: usize, y: usize, c: usize) -> i32 {
        let at = |x: usize, y: usize| i32::from(values[(y * self.width + x) * self.channels + c]);
        match (x, y) {
            (0, 0) => 0,
            (_, 0) => at(x - 1, 0),
            (0, _) => at(0, y - 1),
            _ => {
                let (a, b, d) = (at(x - 1, y), at(x, y - 1), at(x - 1, y - 1));
                if d >= a.max(b) {
                    a.min(b)
                } else if d <= a.min(b) {
                    a.max(b)
                } else {
                    a + b - d
                }
            }
        }
    }

    fn pack(&self) -> Vec<u8> {
        let mut out = vec![0u8; (self.values.len() * self.depth() as usize).div_ceil(8)];
        for (i, &v) in self.values.iter().enumerate() {
            for b in 0..self.depth() as usize {
                let at = i * self.depth() as usize + b;
                out[at / 8] |= ((v >> b) & 1) << (at % 8);
            }
        }
        out
    }

    /// Residuals against the median prediction, coded with their own histogram.
    fn entropy(&self) -> Vec<u8> {
        let mask = (1i32 << self.depth()) - 1;
        let mut residuals = Vec::with_capacity(self.values.len());
        for y in 0..self.height {
            for x in 0..self.width {
                for c in 0..self.channels {
                    let v = i32::from(self.values[(y * self.width + x) * self.channels + c]);
                    residuals.push(((v - self.median(&self.values, x, y, c)) & mask) as usize);
                }
            }
        }
        let symbols = 1usize << self.depth();
        let mut count = vec![0u64; symbols];
        for &r in &residuals {
            count[r] += 1;
        }
        let used = count.iter().filter(|&&n| n > 0).count() as u64;
        let spare = u64::from(rans::TOTAL) - used;
        let total = residuals.len() as u64;
        let mut freq: Vec<u32> = count
            .iter()
            .map(|&n| {
                if n == 0 {
                    0
                } else {
                    1 + (n * spare / total) as u32
                }
            })
            .collect();
        let largest = (0..symbols).max_by_key(|&s| freq[s]).expect("symbols");
        freq[largest] += rans::TOTAL - freq.iter().sum::<u32>();
        let mut starts = vec![0u32; symbols];
        for s in 1..symbols {
            starts[s] = starts[s - 1] + freq[s - 1];
        }
        let mut encoder = rans::Encoder::default();
        for &r in &residuals {
            encoder.push(starts[r], freq[r]);
        }
        // One bit per symbol says whether it has a frequency; 65536 needs the -1.
        let mut out = vec![0u8; symbols.div_ceil(8)];
        for s in 0..symbols {
            if freq[s] > 0 {
                out[s / 8] |= 1 << (s % 8);
            }
        }
        for &f in freq.iter().filter(|&&f| f > 0) {
            out.extend(((f - 1) as u16).to_le_bytes());
        }
        out.extend(encoder.finish());
        out
    }

    /// Tag byte (0 packed, 1 entropy coded) then the smaller of the two.
    pub fn write(&self) -> Vec<u8> {
        let packed = self.pack();
        let coded = self.entropy();
        let (tag, body) = if coded.len() < packed.len() {
            (1, coded)
        } else {
            (0, packed)
        };
        let mut out = vec![tag];
        out.extend(body);
        out
    }

    pub fn read(
        format: Format,
        variant: Variant,
        width: u32,
        height: u32,
        section: &[u8],
    ) -> Result<Self> {
        ensure!(variant.shift <= 2 && variant.bits <= 8, "bad image variant");
        let (w, h) = Self::size(variant, width, height);
        let mut image = Self {
            variant,
            channels: format.channels(),
            width: w,
            height: h,
            values: Vec::new(),
        };
        let len = w * h * image.channels;
        let depth = image.depth() as usize;
        let Some((&tag, body)) = section.split_first() else {
            bail!("empty image section");
        };
        match tag {
            0 => {
                ensure!(body.len() == (len * depth).div_ceil(8), "image size");
                image.values = (0..len)
                    .map(|i| {
                        (0..depth).fold(0u8, |v, b| {
                            let at = i * depth + b;
                            v | ((body[at / 8] >> (at % 8)) & 1) << b
                        })
                    })
                    .collect();
            }
            1 => image.values = image.read_entropy(body, len)?,
            _ => bail!("unknown image tag {tag}"),
        }
        Ok(image)
    }

    fn read_entropy(&self, body: &[u8], len: usize) -> Result<Vec<u8>> {
        let symbols = 1usize << self.depth();
        ensure!(body.len() >= symbols.div_ceil(8), "image table truncated");
        let (present, mut rest) = body.split_at(symbols.div_ceil(8));
        let mut freq = vec![0u32; symbols];
        for s in 0..symbols {
            if present[s / 8] >> (s % 8) & 1 == 1 {
                let Some((f, tail)) = rest.split_first_chunk::<2>() else {
                    bail!("image table truncated");
                };
                freq[s] = u32::from(u16::from_le_bytes(*f)) + 1;
                rest = tail;
            }
        }
        ensure!(freq.iter().sum::<u32>() == rans::TOTAL, "bad image table");
        let mut decoder = rans::Decoder::new(rest)?;
        let mask = (1i32 << self.depth()) - 1;
        let mut values = vec![0u8; len];
        for y in 0..self.height {
            for x in 0..self.width {
                for c in 0..self.channels {
                    let slot = decoder.slot();
                    let (mut start, mut s) = (0, 0);
                    while start + freq[s] <= slot {
                        start += freq[s];
                        s += 1;
                    }
                    decoder.advance(start, freq[s])?;
                    let v = (self.median(&values, x, y, c) + s as i32) & mask;
                    values[(y * self.width + x) * self.channels + c] = v as u8;
                }
            }
        }
        decoder.finish()?;
        Ok(values)
    }
}
