//! BC1 endpoint/index quantisation, straight through.
//!
//! Endpoints go through RGB565 and the 4-colour mode ordering (`c0 > c1` as
//! packed integers is what makes `decode_block` use the 4-entry palette).
//! The per-texel interpolation weight is quantised to the palette's four
//! levels, `{0, 1/3, 2/3, 1}`, which is the 2-bit index BC1 would store.

use latent_texture::bc1::expand565;

/// Interpolation weight of each of the four palette entries, in the order BC1
/// stores indices: 0 -> c0, 1 -> c1, 2 -> 2/3 c0 + 1/3 c1, 3 -> 1/3 c0 + 2/3 c1.
pub const PALETTE_MIX: [f32; 4] = [0.0, 1.0, 1.0 / 3.0, 2.0 / 3.0];

/// Palette index BC1 keeps for each evenly spaced weight `j / 3`.
pub const MIX_ORDER: [usize; 4] = [0, 2, 3, 1];

pub fn pack565(v: [f32; 3]) -> u16 {
    let q = |x: f32, bits: u32| -> u16 {
        let max = ((1u32 << bits) - 1) as f32;
        (x.clamp(0.0, 1.0) * max).round() as u16
    };
    (q(v[0], 5) << 11) | (q(v[1], 6) << 5) | q(v[2], 5)
}

/// One block's two endpoints after RGB565 and 4-colour ordering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Endpoints {
    pub c0: [f32; 3],
    pub c1: [f32; 3],
    /// The quantiser swapped the endpoints (the net asked for `c0 < c1`).
    pub swapped: bool,
}

/// Quantise a pair of endpoints and enforce `packed(c0) > packed(c1)`.
///
/// When the two endpoints quantise to the same value the 4-colour mode would
/// collapse to 3 colours plus black, so `c0` is nudged one 565 step (0.5 in
/// 5-bit red) above `c1`; the report notes this and the trainer sees it as a
/// clamp.
pub fn quantise_endpoints(e0: [f32; 3], e1: [f32; 3]) -> Endpoints {
    let mut p0 = pack565(e0);
    let mut p1 = pack565(e1);
    let mut swapped = false;
    if p0 < p1 {
        std::mem::swap(&mut p0, &mut p1);
        swapped = true;
    } else if p0 == p1 {
        if p1 < u16::MAX {
            p0 = p1 + 1;
        } else {
            p1 = p0 - 1;
        }
    }
    Endpoints {
        c0: expand565(p0),
        c1: expand565(p1),
        swapped,
    }
}

/// Nearest of the four palette weights; returns `j` in `0..4`.
pub fn quantise_mix(t: f32) -> usize {
    ((t.clamp(0.0, 1.0)) * 3.0).round() as usize
}

/// The decoded value of a channel at palette position `j`.
pub fn palette_value(c0: f32, c1: f32, j: usize) -> f32 {
    c0 + (c1 - c0) * PALETTE_MIX[MIX_ORDER[j]]
}
