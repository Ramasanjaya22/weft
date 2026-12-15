//! Symbol probabilities, in integers only so encoder and decoder build the
//! same tables on any machine and thread count.

use std::sync::OnceLock;

use crate::lossless::blocks::Format;
use crate::lossless::rans::TOTAL;

/// `log2(e)` in Q16.
const LOG2_E: u128 = 94548;
/// Smallest index frequency, `2^-12` of [`TOTAL`].
const FLOOR: u32 = TOTAL >> 12;

/// `2^(-x)` with `x` in Q16, result in Q30.
fn exp2_neg(x: u64) -> u64 {
    static LUT: OnceLock<Vec<u64>> = OnceLock::new();
    // sqrt and multiply are exactly rounded by IEEE 754, unlike `exp`.
    let lut = LUT.get_or_init(|| {
        let mut step = 0.5f64;
        for _ in 0..12 {
            step = step.sqrt();
        }
        let mut v = f64::from(1u32 << 30);
        (0..4096)
            .map(|_| {
                let out = v.round() as u64;
                v *= step;
                out
            })
            .collect()
    });
    let whole = x >> 16;
    if whole >= 31 {
        0
    } else {
        lut[(x >> 4) as usize & 4095] >> whole
    }
}

/// Logistic CDF of `z` (Q16), in Q30.
fn logistic(z: i64) -> u64 {
    let x = (u128::from(z.unsigned_abs()) * LOG2_E) >> 16;
    let e = exp2_neg(x.min(u128::from(u64::MAX)) as u64);
    let upper = (1u64 << 60) / ((1 << 30) + e);
    if z >= 0 {
        upper
    } else {
        (1 << 30) - upper
    }
}

/// Logistic scale `2^(i/8 - 4)` endpoint steps, in Q16.
fn scale_q16(i: u8) -> i64 {
    const EIGHTHS: [i64; 8] = [65536, 71468, 77936, 84990, 92682, 101070, 110218, 120194];
    (EIGHTHS[usize::from(i % 8)] << (i / 8)) >> 4
}

/// Softmax temperature `2^(i/4 - 4)` squared 8-bit steps, in Q16.
fn temperature_q16(i: u8) -> u128 {
    const QUARTERS: [u128; 4] = [65536, 77936, 92682, 110218];
    (QUARTERS[usize::from(i % 4)] << (i / 4)) >> 4
}

/// Parameter indices run over `0..PARAMS`.
pub const PARAMS: u8 = 128;

/// Discretised logistic over `0..=max` centred on `mean` (Q16 endpoint steps),
/// tails folded into the ends.
pub struct Endpoint {
    max: u32,
    mean: i64,
    scale: i64,
}

impl Endpoint {
    pub fn new(max: u32, mean: i64, scale_index: u8) -> Self {
        Self {
            max,
            mean,
            scale: scale_q16(scale_index),
        }
    }

    /// Cumulative frequency below `v`, strictly increasing over `0..=max + 1`.
    fn cumulative(&self, v: u32) -> u32 {
        if v == 0 {
            return 0;
        }
        if v > self.max {
            return TOTAL;
        }
        let edge = (i64::from(v) << 16) - (1 << 15) - self.mean;
        let z = (edge << 16) / self.scale;
        v + ((logistic(z) * u64::from(TOTAL - self.max - 1)) >> 30) as u32
    }

    /// `(start, freq)` of one value.
    pub fn symbol(&self, v: u32) -> (u32, u32) {
        let start = self.cumulative(v);
        (start, self.cumulative(v + 1) - start)
    }

    /// The value whose range holds `slot`.
    pub fn find(&self, slot: u32) -> u32 {
        let (mut low, mut high) = (0, self.max);
        while low < high {
            let mid = (low + high).div_ceil(2);
            if self.cumulative(mid) <= slot {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        low
    }
}

/// Probabilities of one texel's palette index. Indices that decode to the same
/// texel are merged into one symbol, so a free choice costs nothing.
pub struct Indices {
    /// First palette index with the same texel, per index.
    pub class: [usize; 8],
    /// Frequency of each class, zero on non-representative entries.
    pub freq: [u32; 8],
    size: usize,
}

impl Indices {
    /// `guess` is the predicted texel in 1/64 of an 8-bit step.
    pub fn new(
        format: Format,
        palette: &[crate::lossless::blocks::Entry; 8],
        guess: [i64; 3],
        temperature_index: u8,
    ) -> Self {
        let size = 1usize << format.index_bits();
        let scale = format.scale();
        let mut distance = [0u64; 8];
        for n in 0..size {
            let d: i64 = (0..format.channels())
                .map(|c| {
                    let diff = guess[c] * scale - palette[n].color[c] * 64;
                    diff * diff
                })
                .sum();
            // Squared 8-bit steps in Q16.
            distance[n] = (d as u64 * 16) / (scale * scale) as u64;
        }
        let nearest = (0..size).min_by_key(|&n| distance[n]).expect("palette");
        let t = temperature_q16(temperature_index);
        let mut weight = [0u64; 8];
        for n in 0..size {
            let x = u128::from(distance[n] - distance[nearest]) * LOG2_E / t;
            weight[n] = exp2_neg(x.min(u128::from(u64::MAX)) as u64);
        }
        let sum: u64 = weight.iter().sum();
        let spread = u64::from(TOTAL - FLOOR * size as u32);
        let mut each = [0u32; 8];
        for n in 0..size {
            each[n] = FLOOR + (weight[n] * spread / sum) as u32;
        }
        each[nearest] += TOTAL - each.iter().sum::<u32>();

        let mut class = [0usize; 8];
        let mut freq = [0u32; 8];
        for n in 0..size {
            class[n] = (0..n).find(|&m| palette[m] == palette[n]).unwrap_or(n);
            freq[class[n]] += each[n];
        }
        Self { class, freq, size }
    }

    pub fn symbol(&self, index: usize) -> (u32, u32) {
        let class = self.class[index];
        (self.freq[..class].iter().sum(), self.freq[class])
    }

    /// The representative index whose range holds `slot`.
    pub fn find(&self, slot: u32) -> usize {
        let mut end = 0;
        for (n, &freq) in self.freq[..self.size].iter().enumerate() {
            end += freq;
            if slot < end {
                return n;
            }
        }
        unreachable!("class frequencies sum to TOTAL")
    }

    /// Whether more than one index decodes to this index's texel.
    pub fn is_free(&self, index: usize) -> bool {
        let class = self.class[index];
        self.class[..self.size]
            .iter()
            .filter(|&&c| c == class)
            .count()
            > 1
    }
}
