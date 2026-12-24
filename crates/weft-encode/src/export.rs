//! Trained raw latent values to BC1 blocks, exactly as Intel's training forward pass decodes
//! them (`tsncGetLatentValue`), so the bundle decodes to what the network was trained on.
//!
//! Training forward, per texel and channel:
//!   s  = sigmoid(raw selector),     qs = clamp(floor(s * 4), 0, 3)
//!   e  = sigmoid(raw endpoint),     q  = clamp(floor(e * 2^bits), 0, 2^bits - 1), bits 5/6/5
//!   E  = (q << (8 - bits)) + ((q << (8 - bits)) >> bits)            (8-bit expansion)
//!   value = (E0 * (3 - qs) + E1 * qs) / 3                            (integer division)
//! A BC1 block in four-colour mode (c0 > c1) decodes index 0, 1, 2, 3 to E0, E1,
//! (2 E0 + E1) / 3 and (E0 + 2 E1) / 3, so qs 0, 1, 2, 3 maps to index 0, 2, 3, 1. When c0 < c1
//! the endpoints swap and qs becomes 3 - qs. When c0 == c1 every texel decodes to E0 whatever
//! the selector, and index 0 is used (index 3 would be transparent black in three-colour mode).
//!
//! Intel's own exporter quantizes differently from its trainer (`lrintf(v * 31)` against
//! `floor(v * 32)`), a defect listed in `docs/archive/TSNC-STUDY.md`. This exporter uses the
//! trainer's quantizer.

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

const BITS: [u32; 3] = [5, 6, 5];

fn quantize(v: f32, bits: u32) -> u32 {
    let scale = 1u32 << bits;
    ((v * scale as f32).floor().max(0.0) as u32).min(scale - 1)
}

pub fn selector_code(raw: f32) -> u32 {
    selector_code_drop(raw, 0)
}

/// Endpoint low bits dropped by RDO level: 1 = one bit, 2 = two bits, 0 = none.
pub fn rdo_endpoint_drop(drop: u32) -> u32 {
    match drop {
        0 | 5 => 0,
        3 | 4 => 2,
        _ => 1,
    }
}

/// Selector bits after RDO: levels 2, 3 and 5 keep only 1 bit (E0/E1).
pub fn rdo_selector_bits(drop: u32) -> u32 {
    if matches!(drop, 2 | 3 | 5) {
        1
    } else {
        2
    }
}

/// Selector code after the RDO quantization drop: 1-bit levels keep only E0 or E1.
pub fn selector_code_drop(raw: f32, drop: u32) -> u32 {
    if rdo_selector_bits(drop) == 1 {
        quantize(sigmoid(raw), 1) * 3
    } else {
        quantize(sigmoid(raw), 2)
    }
}

/// `round` picks the nearest code on the dropped grid instead of truncating. Truncation is what the
/// trainer's forward pass uses (so it is the default); rounding removes the half-step downward bias
/// on the exported endpoints without changing how many bits are stored.
fn rgb565_with(raw: [f32; 3], drop: u32, round: bool) -> u16 {
    let ep_drop = rdo_endpoint_drop(drop);
    let q: [u32; 3] = std::array::from_fn(|c| {
        let bits = BITS[c];
        let mut q = quantize(sigmoid(raw[c]), bits);
        let d = ep_drop.min(bits - 1);
        if d > 0 && round {
            let step = 1u32 << d;
            let half = step >> 1;
            let top = ((1u32 << bits) - 1) >> d << d;
            q = (((q + half) >> d) << d).min(top);
        } else {
            q = (q >> d) << d;
        }
        q
    });
    ((q[0] << 11) | (q[1] << 5) | q[2]) as u16
}

/// One BC1 block from two raw endpoints (RGB) and 16 raw selectors (row major, 4x4).
pub fn pack_block(e0: [f32; 3], e1: [f32; 3], selectors: &[f32; 16]) -> [u8; 8] {
    pack_block_drop(e0, e1, selectors, 0)
}

pub fn pack_block_drop(e0: [f32; 3], e1: [f32; 3], selectors: &[f32; 16], drop: u32) -> [u8; 8] {
    pack_block_opts(e0, e1, selectors, drop, false)
}

/// [`pack_block_drop`] with an endpoint quantizer choice: `round` selects the nearest code on the
/// dropped grid instead of truncating toward zero.
pub fn pack_block_opts(
    e0: [f32; 3],
    e1: [f32; 3],
    selectors: &[f32; 16],
    drop: u32,
    round: bool,
) -> [u8; 8] {
    let (mut c0, mut c1) = (rgb565_with(e0, drop, round), rgb565_with(e1, drop, round));
    let swap = c0 < c1;
    if swap {
        std::mem::swap(&mut c0, &mut c1);
    }
    let mut indices = 0u32;
    if c0 != c1 {
        for (t, raw) in selectors.iter().enumerate() {
            let mut qs = selector_code_drop(*raw, drop);
            if swap {
                qs = 3 - qs;
            }
            let index = [0u32, 2, 3, 1][qs as usize];
            indices |= index << (2 * t);
        }
    }
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&indices.to_le_bytes());
    out
}

/// What Intel's training forward pass decodes for one texel, as an 8-bit value per channel.
#[cfg(test)]
pub fn training_texel(e0: [f32; 3], e1: [f32; 3], selector: f32) -> [u8; 3] {
    let qs = selector_code(selector);
    std::array::from_fn(|c| {
        let expand = |raw: f32| {
            let q = quantize(sigmoid(raw), BITS[c]) << (8 - BITS[c]);
            q + (q >> BITS[c])
        };
        (((expand(e0[c]) * (3 - qs) + expand(e1[c]) * qs) / 3) & 0xff) as u8
    })
}

/// Pack every mip of one trained latent. `values` is the latent's gradient-data `value` field,
/// laid out as the GPU indexes it: per mip, at `offsets[m]`, `w*h` selectors then 6 endpoint
/// values per block (`blockIndex = y/4 * (w/4) + x/4`).
pub fn pack_latent(values: &[f32], width: u32, height: u32, mips: u32, offsets: &[u32]) -> Vec<u8> {
    pack_latent_drop(values, width, height, mips, offsets, 0)
}

pub fn pack_latent_drop(
    values: &[f32],
    width: u32,
    height: u32,
    mips: u32,
    offsets: &[u32],
    drop: u32,
) -> Vec<u8> {
    pack_latent_opts(values, width, height, mips, offsets, drop, false)
}

/// [`pack_latent_drop`] with an endpoint quantizer choice; see [`pack_block_opts`].
pub fn pack_latent_opts(
    values: &[f32],
    width: u32,
    height: u32,
    mips: u32,
    offsets: &[u32],
    drop: u32,
    round: bool,
) -> Vec<u8> {
    use rayon::prelude::*;
    // Every BC1 block is 8 bytes and independent; pack rows in parallel into one output buffer
    // so the result is byte-identical to the sequential loop.
    let mut out = Vec::new();
    for m in 0..mips {
        let (w, h) = ((width >> m).max(1), (height >> m).max(1));
        let base = offsets[m as usize] as usize;
        let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
        let start = out.len();
        out.resize(start + (bw * bh * 8) as usize, 0u8);
        out[start..]
            .par_chunks_mut((bw * 8) as usize)
            .enumerate()
            .for_each(|(by, row)| {
                let by = by as u32;
                for bx in 0..bw {
                    let block = (by * (w / 4) + bx) as usize;
                    let at = base + (w * h) as usize + block * 6;
                    let e0 = [values[at], values[at + 1], values[at + 2]];
                    let e1 = [values[at + 3], values[at + 4], values[at + 5]];
                    let mut sel = [0.0f32; 16];
                    for t in 0..16u32 {
                        let (x, y) = ((bx * 4 + t % 4).min(w - 1), (by * 4 + t / 4).min(h - 1));
                        sel[t as usize] = values[base + (y * w + x) as usize];
                    }
                    let block = pack_block_opts(e0, e1, &sel, drop, round);
                    row[bx as usize * 8..bx as usize * 8 + 8].copy_from_slice(&block);
                }
            });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use weft::tsnc::bc1_texel;

    struct Lcg(u64);
    impl Lcg {
        fn raw(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 12.0
        }
    }

    // The behaviour that matters: the decoder this repo ships reads back exactly the texels the
    // trainer saw, for every selector code, both endpoint orders, and equal endpoints.
    #[test]
    fn packed_blocks_decode_to_the_training_texels() {
        let mut rng = Lcg(7);
        for case in 0..20_000 {
            let mut e0 = [rng.raw(), rng.raw(), rng.raw()];
            let e1 = if case % 50 == 0 {
                e0
            } else {
                [rng.raw(), rng.raw(), rng.raw()]
            };
            if case % 7 == 0 {
                e0 = [-20.0, -20.0, -20.0]; // saturated: quantizes to 0
            }
            let sel: [f32; 16] = std::array::from_fn(|_| rng.raw());
            let block = pack_block(e0, e1, &sel);
            for t in 0..16 {
                assert_eq!(
                    bc1_texel(&block, t as u32),
                    training_texel(e0, e1, sel[t]),
                    "case {case} texel {t}"
                );
            }
        }
    }
}
