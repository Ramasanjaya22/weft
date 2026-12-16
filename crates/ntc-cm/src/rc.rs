//! Binary range coder (LZMA style with carry propagation).
//!
//! Probabilities are `p1` in `1..=65535`: the chance that the next bit is one.
//! Encoder and decoder mirror each other exactly; both renormalise when the live
//! range drops below 2^24, so the arithmetic is the same on every machine.

pub const PROB_BITS: u32 = 16;
const TOP: u32 = 1 << 24;

pub struct Encoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
        }
    }

    /// Flush the stable top byte of `low`, propagating its carry.
    fn shift_low(&mut self) {
        let carry = (self.low >> 32) as u8;
        if (self.low as u32) < 0xFF00_0000 || carry != 0 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low << 8) & 0xFFFF_FFFF;
    }

    #[inline]
    pub fn code(&mut self, p1: u32, bit: u8) {
        debug_assert!((1..=65535).contains(&p1));
        // `p1` is P(bit = 1): the one interval sits at the top of the range.
        let bound = (self.range >> PROB_BITS) * (65536 - p1);
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += u64::from(bound);
            self.range -= bound;
        }
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

pub struct Decoder<'a> {
    code: u32,
    range: u32,
    data: &'a [u8],
    at: usize,
    pub overrun: bool,
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            code: 0,
            range: 0xFFFF_FFFF,
            data,
            at: 0,
            overrun: false,
        };
        // The first byte the encoder emits is always zero; it is dropped here.
        for _ in 0..5 {
            let b = d.next();
            d.code = (d.code << 8) | u32::from(b);
        }
        d
    }

    #[inline]
    fn next(&mut self) -> u8 {
        match self.data.get(self.at) {
            Some(&b) => {
                self.at += 1;
                b
            }
            None => {
                self.overrun = true;
                0
            }
        }
    }

    #[inline]
    pub fn decode(&mut self, p1: u32) -> u8 {
        debug_assert!((1..=65535).contains(&p1));
        let bound = (self.range >> PROB_BITS) * (65536 - p1);
        let bit = if self.code < bound {
            self.range = bound;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            1
        };
        while self.range < TOP {
            let b = self.next();
            self.code = (self.code << 8) | u32::from(b);
            self.range <<= 8;
        }
        bit
    }
}

/// One side of a model: the encoder is told the bit, the decoder discovers it.
pub trait Codec {
    fn bit(&mut self, p1: u32, bit: u8) -> u8;
}

impl Codec for Encoder {
    #[inline]
    fn bit(&mut self, p1: u32, bit: u8) -> u8 {
        self.code(p1, bit);
        bit
    }
}

impl Codec for Decoder<'_> {
    #[inline]
    fn bit(&mut self, p1: u32, _bit: u8) -> u8 {
        self.decode(p1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let bits: Vec<u8> = (0..40_000u32)
            .map(|i| ((i.wrapping_mul(2654435761) >> 19) & 1) as u8)
            .collect();
        let mut enc = Encoder::new();
        let mut p = 2048u32;
        for &b in &bits {
            enc.code(p.clamp(32, 65504), b);
            p = if b == 1 { p + 40 } else { p - 40 }.clamp(600, 3500);
        }
        let bytes = enc.finish();
        let mut dec = Decoder::new(&bytes);
        let mut p = 2048u32;
        for (i, &b) in bits.iter().enumerate() {
            let got = dec.decode(p.clamp(32, 65504));
            assert_eq!(got, b, "bit {i}");
            p = if b == 1 { p + 40 } else { p - 40 }.clamp(600, 3500);
        }
        assert!(!dec.overrun);
    }

    #[test]
    fn extreme_probabilities() {
        let mut enc = Encoder::new();
        let bits = [1u8; 300].into_iter().chain([0u8; 300]).collect::<Vec<_>>();
        for &b in &bits {
            enc.code(if b == 1 { 65504 } else { 64 }, b);
        }
        let bytes = enc.finish();
        assert!(
            bytes.len() < 40,
            "biased bits should be cheap, got {}",
            bytes.len()
        );
        let mut dec = Decoder::new(&bytes);
        for &b in &bits {
            assert_eq!(dec.decode(if b == 1 { 65504 } else { 64 }), b);
        }
        assert!(!dec.overrun);
    }
}
