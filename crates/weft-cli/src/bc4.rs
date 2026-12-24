//! BC4 block encoders for the normal plane.
//!
//! The `rgbcx` crate's BC4 encoder is a fixed "min/max + integer index map" coder that ignores
//! `Quality`; on normal-map planes it loses 9-25% mean angle against bc7enc_rdo's BC5 encoder,
//! which runs an exhaustive endpoint search around (max, min) in both BC4 modes
//! (`rgbcx::encode_bc4_hq`, search radius 5). This module ports that search (`l2`) and adds an
//! angular variant that searches endpoints for the metric we actually score (angle between the
//! rebuilt normal and the source normal, given the other plane's decoded value).

const CONST_0: [u8; 8] = [1, 0, 0x49, 0x92, 0x24, 0x49, 0x92, 0x24];

/// The eight values a BC4 block can produce for endpoints `(e0, e1)`.
/// Same integer rounding as the GPU decoder and the `rgbcx` crate decoder.
pub(crate) fn values(e0: u8, e1: u8) -> [u8; 8] {
    let mut p = [0u8; 8];
    p[0] = e0;
    p[1] = e1;
    if e0 > e1 {
        for i in 0..6u32 {
            p[i as usize + 2] = (((6 - i) * u32::from(e0) + (i + 1) * u32::from(e1)) / 7) as u8;
        }
    } else {
        for i in 0..4u32 {
            p[i as usize + 2] = (((4 - i) * u32::from(e0) + (i + 1) * u32::from(e1)) / 5) as u8;
        }
        p[7] = 255;
    }
    p
}

fn pack(e0: u8, e1: u8, sels: &[u8; 16]) -> [u8; 8] {
    let mut bits = 0u64;
    for (t, &s) in sels.iter().enumerate() {
        bits |= u64::from(s & 7) << (3 * t);
    }
    let mut out = [0u8; 8];
    out[0] = e0;
    out[1] = e1;
    out[2..].copy_from_slice(&bits.to_le_bytes()[..6]);
    out
}

/// Endpoints in the requested mode: 0 forces the 8-value palette (`e0 > e1`), 1 the 6-value
/// palette (`e0 <= e1`). Returns `None` when the endpoints collapse.
#[inline]
fn mode_endpoints(mode: usize, hi: u8, lo: u8) -> Option<(u8, u8)> {
    let (mut a, mut b) = (hi, lo);
    if a == b {
        return None;
    }
    if mode == 0 {
        if a < b {
            std::mem::swap(&mut a, &mut b);
        }
    } else if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    Some((a, b))
}

/// Port of `rgbcx::encode_bc4_hq`: exhaustive `(hi, lo)` search of radius `rad` around the
/// block's (max, min) in both BC4 modes, minimising squared value error. Deterministic.
pub(crate) fn encode_l2(v: &[u8; 16], rad: i32) -> [u8; 8] {
    let (mut mn, mut mx) = (255u8, 0u8);
    for &x in v {
        mn = mn.min(x);
        mx = mx.max(x);
    }
    if mn == mx {
        if mx == 0 {
            return CONST_0;
        }
        // e0 = mx, e1 = mx - 1 keeps selector 0 == mx.
        return pack(mx, mx - 1, &[0u8; 16]);
    }
    let mut best_err = u32::MAX;
    let mut best = [0u8; 8];
    for mode in 0..2usize {
        for lo_delta in -rad..=rad {
            for hi_delta in -rad..=rad {
                let hi = (i32::from(mx) + hi_delta).clamp(0, 255) as u8;
                let lo = (i32::from(mn) + lo_delta).clamp(0, 255) as u8;
                let Some((e0, e1)) = mode_endpoints(mode, hi, lo) else {
                    continue;
                };
                let p = values(e0, e1);
                let mut err = 0u32;
                let mut sels = [0u8; 16];
                let mut quit = false;
                for t in 0..16 {
                    let v = i32::from(v[t]);
                    let mut be = u32::MAX;
                    let mut bi = 0u8;
                    for (j, &pv) in p.iter().enumerate() {
                        let d = i32::from(pv) - v;
                        let e = (d * d) as u32;
                        if e < be {
                            be = e;
                            bi = j as u8;
                            if e == 0 {
                                break;
                            }
                        }
                    }
                    err += be;
                    if err >= best_err {
                        quit = true;
                        break;
                    }
                    sels[t] = bi;
                }
                if quit {
                    continue;
                }
                if err < best_err {
                    best_err = err;
                    best = pack(e0, e1, &sels);
                }
            }
        }
    }
    best
}

/// Per-texel target for one channel, given the *other* channel's decoded byte and the source
/// normal: the byte value of this channel that makes the rebuilt normal closest to the source
/// (`ideal`) and the squared angular sensitivity around it (`w`), so that
/// `angle^2(dx) ~= w * dx^2` in byte units. `channel` is 0 for x, 1 for y; the two are symmetric
/// (`n = (x, y, z)` with `z = sqrt(1 - x^2 - y^2)`).
pub(crate) fn angular_targets(
    other: &[u8; 16],
    src: &[[f32; 3]; 16],
    channel: usize,
) -> ([f32; 16], [f32; 16]) {
    let mut ideal = [0f32; 16];
    let mut w = [1f32; 16];
    for t in 0..16 {
        let s = src[t];
        let (sc, sz) = (s[channel], s[2]);
        let o = 2.0 * f32::from(other[t]) / 255.0 - 1.0;
        let r2 = (1.0 - o * o).max(0.0);
        let r = r2.sqrt();
        let s2 = (sc * sc + sz * sz).sqrt();
        if sz > 1e-3 && s2 > 1e-6 {
            let vi = (r * sc / s2).clamp(-1.0, 1.0);
            let zi = (r2 - vi * vi).max(0.0).sqrt();
            let sens = if zi > 2e-3 { s2 / zi } else { 15.0 };
            ideal[t] = 255.0 * (vi + 1.0) * 0.5;
            let wb = sens * (2.0 / 255.0);
            w[t] = (wb * wb).min(1e3);
        } else {
            ideal[t] = 255.0 * (sc + 1.0) * 0.5;
            w[t] = 1.0;
        }
    }
    (ideal, w)
}

#[inline]
fn weighted_err(p: &[u8; 8], ideal: &[f32; 16], w: &[f32; 16]) -> (f32, [u8; 16]) {
    let mut sum = 0.0f32;
    let mut sels = [0u8; 16];
    for t in 0..16 {
        let it = ideal[t];
        let wt = w[t];
        let mut be = f32::INFINITY;
        let mut bi = 0u8;
        for (j, &pv) in p.iter().enumerate() {
            let d = f32::from(pv) - it;
            let e = d * d;
            if e < be {
                be = e;
                bi = j as u8;
            }
        }
        sum += wt * be;
        sels[t] = bi;
    }
    (sum, sels)
}

/// Angular-aware endpoint search for one channel: minimise the weighted quadratic above, seeded
/// with `seed` (the L2 result) so it can never do worse than that seed on this cost, and
/// searching `rad` around the (ideal max, ideal min) in both modes.
pub(crate) fn encode_angular(
    ideal: &[f32; 16],
    w: &[f32; 16],
    seed: &[u8; 8],
    rad: i32,
) -> [u8; 8] {
    let mut best = *seed;
    let mut best_err = {
        let p = values(seed[0], seed[1]);
        weighted_err(&p, ideal, w).0
    };
    let (mut imn, mut imx) = (f32::INFINITY, f32::NEG_INFINITY);
    for &t in ideal {
        imn = imn.min(t);
        imx = imx.max(t);
    }
    let hi0 = imx.round().clamp(0.0, 255.0) as i32;
    let lo0 = imn.round().clamp(0.0, 255.0) as i32;
    for mode in 0..2usize {
        for lo_delta in -rad..=rad {
            for hi_delta in -rad..=rad {
                let hi = (hi0 + hi_delta).clamp(0, 255) as u8;
                let lo = (lo0 + lo_delta).clamp(0, 255) as u8;
                let Some((e0, e1)) = mode_endpoints(mode, hi, lo) else {
                    continue;
                };
                let p = values(e0, e1);
                let (err, sels) = weighted_err(&p, ideal, w);
                if err < best_err {
                    best_err = err;
                    best = pack(e0, e1, &sels);
                }
            }
        }
    }
    best
}

/// Encode a whole plane (edge blocks replicate the last row/column) with the L2 search.
pub(crate) fn encode_plane_l2(plane: &[u8], w: usize, h: usize, rad: i32) -> Vec<u8> {
    use rayon::prelude::*;
    let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
    let blocks: Vec<[u8; 8]> = (0..bw * bh)
        .into_par_iter()
        .map(|b| {
            let (bx, by) = (b % bw, b / bw);
            let mut v = [0u8; 16];
            for ty in 0..4 {
                for tx in 0..4 {
                    v[ty * 4 + tx] = plane[(by * 4 + ty).min(h - 1) * w + (bx * 4 + tx).min(w - 1)];
                }
            }
            encode_l2(&v, rad)
        })
        .collect();
    blocks.into_iter().flatten().collect()
}

/// Refine a plane's blocks for angular error: `other` is the other channel's decoded bytes and
/// `lx`/`ly` are the level's source bytes (the angle is measured against the normal rebuilt from
/// them). `seed` is the plane's current BC4 blocks.
pub(crate) fn encode_plane_angular(
    plane: &[u8],
    other: &[u8],
    lx: &[u8],
    ly: &[u8],
    w: usize,
    h: usize,
    rad: i32,
    seed: &[u8],
    channel: usize,
) -> Vec<u8> {
    use rayon::prelude::*;
    let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
    let blocks: Vec<[u8; 8]> = (0..bw * bh)
        .into_par_iter()
        .map(|b| {
            let (bx, by) = (b % bw, b / bw);
            let mut v = [0u8; 16];
            let mut o = [0u8; 16];
            let mut src = [[0f32; 3]; 16];
            for ty in 0..4 {
                for tx in 0..4 {
                    let px = (bx * 4 + tx).min(w - 1);
                    let py = (by * 4 + ty).min(h - 1);
                    let i = py * w + px;
                    let s = px_of(lx[i], ly[i]);
                    v[ty * 4 + tx] = plane[i];
                    o[ty * 4 + tx] = other[i];
                    src[ty * 4 + tx] = s;
                }
            }
            let (ideal, wt) = angular_targets(&o, &src, channel);
            let mut sd = [0u8; 8];
            sd.copy_from_slice(&seed[b * 8..b * 8 + 8]);
            encode_angular(&ideal, &wt, &sd, rad)
        })
        .collect();
    blocks.into_iter().flatten().collect()
}

/// Unit normal rebuilt from x/y bytes (z from sqrt, renormalised).
#[inline]
fn px_of(x: u8, y: u8) -> [f32; 3] {
    let xv = 2.0 * f32::from(x) / 255.0 - 1.0;
    let yv = 2.0 * f32::from(y) / 255.0 - 1.0;
    let z = (1.0 - xv * xv - yv * yv).max(0.0).sqrt();
    let l = (xv * xv + yv * yv + z * z).sqrt().max(1e-8);
    [xv / l, yv / l, z / l]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks(n: usize, seed: u64) -> Vec<[u8; 16]> {
        let mut s = seed | 1;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 33) as u8
        };
        (0..n)
            .map(|_| {
                let lo = rnd();
                std::array::from_fn(|_| lo.wrapping_add(rnd() % 24))
            })
            .collect()
    }

    #[test]
    fn values_match_rgbcx_decoder() {
        // Round-trip through the rgbcx crate decoder: every selector must reproduce `values`.
        for (e0, e1) in [(200u8, 40u8), (40, 200), (255, 0), (0, 255), (7, 6), (1, 0)] {
            let p = values(e0, e1);
            let mut b = [0u8; 8];
            b[0] = e0;
            b[1] = e1;
            let mut bits = 0u64;
            for t in 0..16 {
                bits |= ((t % 8) as u64) << (3 * t);
            }
            b[2..].copy_from_slice(&bits.to_le_bytes()[..6]);
            let dec = rgbcx::decode(4, 4, &b, rgbcx::Format::Bc4).unwrap();
            for t in 0..16 {
                assert_eq!(dec[t * 4], p[t % 8], "e0={e0} e1={e1} t={t}");
            }
        }
    }

    #[test]
    fn l2_search_beats_rgbcx_crate() {
        let blocks = blocks(256, 7);
        let mut win = 0;
        let mut loss = 0;
        for v in &blocks {
            let ours = encode_l2(v, 5);
            let mut img = vec![0u8; 64];
            for t in 0..16 {
                img[t * 4] = v[t];
            }
            let theirs =
                rgbcx::encode(4, 4, &img, rgbcx::Format::Bc4, rgbcx::Quality::Balanced).unwrap();
            let err = |b: &[u8]| -> u32 {
                let dec = rgbcx::decode(4, 4, b, rgbcx::Format::Bc4).unwrap();
                (0..16)
                    .map(|t| (i32::from(dec[t * 4]) - i32::from(v[t])).pow(2) as u32)
                    .sum()
            };
            let (a, c) = (err(&ours), err(&theirs));
            if a < c {
                win += 1;
            } else if a > c {
                loss += 1;
            }
        }
        assert!(win > loss * 4, "win={win} loss={loss}");
    }

    #[test]
    fn angular_targets_are_consistent() {
        // A source normal rebuilt exactly from (x, y) must ask for that channel back, for both.
        for (x, y) in [(180u8, 90u8), (60, 200), (128, 128), (200, 170)] {
            let s = px_of(x, y);
            let (ideal_x, wx) = angular_targets(&[y; 16], &[s; 16], 0);
            assert!(
                (ideal_x[0] - f32::from(x)).abs() < 1.0,
                "x: ideal={} want {x}",
                ideal_x[0]
            );
            assert!(wx[0].is_finite() && wx[0] >= 0.0);
            let (ideal_y, wy) = angular_targets(&[x; 16], &[s; 16], 1);
            assert!(
                (ideal_y[0] - f32::from(y)).abs() < 1.0,
                "y: ideal={} want {y}",
                ideal_y[0]
            );
            assert!(wy[0].is_finite() && wy[0] >= 0.0);
        }
    }
}
