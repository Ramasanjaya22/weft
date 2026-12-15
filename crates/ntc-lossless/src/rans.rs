//! Byte-renormalised rANS with 16-bit probabilities (ryg_rans layout).
//!
//! A symbol is `(start, freq)` inside `0..65536`; `freq` may be 65536, which
//! codes nothing.

use anyhow::{bail, Result};

pub const BITS: u32 = 16;
pub const TOTAL: u32 = 1 << BITS;
const LOW: u32 = 1 << 23;

/// rANS is last-in first-out, so the encoder buffers symbols and codes them
/// backwards on [`Encoder::finish`].
#[derive(Default)]
pub struct Encoder {
    symbols: Vec<(u32, u32)>,
}

impl Encoder {
    pub fn push(&mut self, start: u32, freq: u32) {
        debug_assert!(freq > 0 && start + freq <= TOTAL);
        self.symbols.push((start, freq));
    }

    pub fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut x = LOW;
        for &(start, freq) in self.symbols.iter().rev() {
            let limit = ((LOW >> BITS) << 8) * freq;
            while x >= limit {
                out.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << BITS) + (x % freq) + start;
        }
        out.extend(x.to_be_bytes().iter().rev());
        out.reverse();
        out
    }
}

pub struct Decoder<'a> {
    bytes: &'a [u8],
    at: usize,
    x: u32,
}

impl<'a> Decoder<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self> {
        let Some(head) = bytes.first_chunk::<4>() else {
            bail!("rANS stream shorter than its state");
        };
        Ok(Self {
            bytes,
            at: 4,
            x: u32::from_be_bytes(*head),
        })
    }

    /// Position of the next symbol inside `0..65536`.
    pub fn slot(&self) -> u32 {
        self.x & (TOTAL - 1)
    }

    pub fn advance(&mut self, start: u32, freq: u32) -> Result<()> {
        self.x = freq * (self.x >> BITS) + self.slot() - start;
        while self.x < LOW {
            let Some(&byte) = self.bytes.get(self.at) else {
                bail!("rANS stream truncated");
            };
            self.x = (self.x << 8) | u32::from(byte);
            self.at += 1;
        }
        Ok(())
    }

    /// A complete decode returns to the initial state with no bytes left.
    pub fn finish(self) -> Result<()> {
        if self.x != LOW || self.at != self.bytes.len() {
            bail!("rANS stream did not end cleanly");
        }
        Ok(())
    }
}
