//! Context-mixing codec for lossless BC1/BC4 block compression.
//!
//! See `model` for the mathematics and `docs/LOSSLESS.md` for the measured
//! results. `encode`/`decode` operate on one texture's whole mip chain.

mod mix;
mod model;
mod rc;

pub use model::{decode, encode, encode_with_stats, Params, Stats};

#[cfg(test)]
mod tests {
    use super::*;

    fn level(w: u32, h: u32, seed: u64) -> ntc_lossless::Level {
        let blocks = (w.div_ceil(4) * h.div_ceil(4)) as usize;
        let mut state = seed | 1;
        let mut bytes = Vec::with_capacity(blocks * 8);
        for _ in 0..blocks {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            bytes.extend_from_slice(&state.to_le_bytes());
        }
        ntc_lossless::Level {
            width: w,
            height: h,
            blocks: bytes,
        }
    }

    #[test]
    fn round_trip_random_blocks() {
        let params = Params::default();
        for (fmt, seed) in [
            (ntc_lossless::Format::Bc1, 7u64),
            (ntc_lossless::Format::Bc4, 9),
        ] {
            let levels = vec![
                level(64, 64, seed),
                level(32, 32, seed + 1),
                level(4, 4, seed + 2),
            ];
            let bytes = encode(fmt, 0, &levels, &params);
            assert!(!bytes.is_empty());
            let (got_fmt, _ch, got) = decode(&bytes, &params).expect("decode");
            assert_eq!(got_fmt, fmt);
            assert_eq!(got.len(), levels.len());
            for (a, b) in got.iter().zip(&levels) {
                assert_eq!(a.width, b.width);
                assert_eq!(a.height, b.height);
                assert_eq!(a.blocks, b.blocks, "block bytes differ");
            }
        }
    }

    #[test]
    fn round_trip_smooth_blocks() {
        // Blocks whose endpoints are close, so duplicate palette entries and
        // free index choices actually happen.
        let params = Params::default();
        for fmt in [ntc_lossless::Format::Bc1, ntc_lossless::Format::Bc4] {
            let mut bytes = Vec::new();
            for b in 0..256u32 {
                let v = (b % 17) as u8;
                match fmt {
                    ntc_lossless::Format::Bc1 => {
                        let c0 = (u16::from(v) << 8) | u16::from(v);
                        let c1 = if b % 3 == 0 { c0 } else { c0.wrapping_add(1) };
                        bytes.extend_from_slice(&c0.to_le_bytes());
                        bytes.extend_from_slice(&c1.to_le_bytes());
                        bytes.extend_from_slice(&[v, v, v, v]);
                    }
                    ntc_lossless::Format::Bc4 => {
                        bytes.push(v);
                        bytes.push(if b % 3 == 0 { v } else { v.wrapping_add(1) });
                        bytes.extend_from_slice(&[v, v, v, v, v, v]);
                    }
                }
            }
            let levels = vec![ntc_lossless::Level {
                width: 64,
                height: 64,
                blocks: bytes,
            }];
            let encoded = encode(fmt, 1, &levels, &params);
            let (_, _, got) = decode(&encoded, &params).expect("decode");
            assert_eq!(got[0].blocks, levels[0].blocks);
        }
    }
}
