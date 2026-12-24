//! Prototype: direct normal plane (BC5) with an angular-error endpoint search.
//! Not part of the shipped decoder yet; used to iterate on the normal-plane encoder.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use rayon::prelude::*;

use crate::bakeoff::{metrics, to_f32};
use crate::bc4;
use crate::corpus;

#[derive(Args)]
pub struct NormalPlaneArgs {
    #[arg(long, default_value = "data")]
    data: PathBuf,
    #[arg(long, default_value = "brick_wall_09")]
    material: String,
    /// rgbcx | angular
    #[arg(long, default_value = "angular")]
    method: String,
    /// Per-texel angular cost exponent (sum of angle^exp)
    #[arg(long, default_value_t = 4.0)]
    power: f32,
    /// adaptive only: comma list of fractions of blocks upgraded from BC4 3-bit to linear4 (sweep)
    #[arg(long, default_value = "0.1")]
    upgrade_frac: String,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Decode this NP03 file on the GPU and compare every level against the CPU reference
    #[arg(long)]
    verify_gpu: Option<PathBuf>,
    /// Time the GPU decode of every level of this NP03 file (200 dispatches per level)
    #[arg(long)]
    bench_gpu: Option<PathBuf>,
    /// np03 only: BC4 encoder for the plain blocks: `rgbcx` (the crate's fixed min/max coder),
    /// `hq` (exhaustive endpoint search, squared value error) or `angular` (that search on the
    /// angle metric, alternating x/y). Bitstream is identical for all three.
    #[arg(long, default_value = "angular")]
    bc4_encoder: String,
    /// np03 only: endpoint search radius around (max, min) for `--bc4-encoder hq|angular`
    #[arg(long, default_value_t = 8)]
    bc4_radius: i32,
    /// np03 only: alternating angular refinement rounds for `--bc4-encoder angular`
    #[arg(long, default_value_t = 1)]
    bc4_rounds: u32,
    /// np03 only: endpoint search radius for the 4-bit linear upgrade blocks (0 = raw min/max)
    #[arg(long, default_value_t = 2)]
    l4_search: i32,
    /// np03 only: which blocks get the 4-bit upgrade: `worst` (block's worst texel, current),
    /// `sum` (block's summed squared angle) or `gain` (measured sum-squared-angle reduction)
    #[arg(long, default_value = "worst")]
    upgrade_select: String,
    /// np03 only: read the source normal map from this square RGB PNG instead of the corpus manifest, and score mip0 against its unit normals (mean, p99 over every texel); `--upgrade-frac` may be a comma list
    #[arg(long)]
    png: Option<PathBuf>,
    /// with --png: write the decoded mip0 x/y bytes as an RGB PNG (R = x, G = y, B = 0) for BC5-style scoring elsewhere
    #[arg(long)]
    dump_xy: Option<PathBuf>,
}

/// Source normal map PNG -> (x, y, z byte planes, side). Square maps only.
fn load_normal_png(path: &std::path::Path) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, usize)> {
    let mut dec =
        png::Decoder::new(std::fs::File::open(path).with_context(|| path.display().to_string())?);
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut rd = dec.read_info()?;
    let mut buf = vec![0u8; rd.output_buffer_size()];
    let info = rd.next_frame(&mut buf)?;
    anyhow::ensure!(
        info.width == info.height,
        "normal PNG must be square, got {}x{}",
        info.width,
        info.height
    );
    let ch = match info.color_type {
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        t => anyhow::bail!("normal PNG must be RGB/RGBA, got {t:?}"),
    };
    let n = (info.width * info.height) as usize;
    let px = |c: usize| -> Vec<u8> { (0..n).map(|i| buf[i * ch + c]).collect() };
    Ok((px(0), px(1), px(2), info.width as usize))
}

/// Mean and p99 (linear-interpolated percentile, as numpy) of the angle between the source unit
/// normal and the normal rebuilt from decoded x/y bytes (Z from sqrt, renormalised).
fn angular_stats(sx: &[u8], sy: &[u8], sz: &[u8], dx: &[u8], dy: &[u8]) -> (f64, f64) {
    let mut errs: Vec<f32> = (0..sx.len())
        .into_par_iter()
        .map(|i| {
            let s = crate::bakeoff::unit_normal(
                f32::from(sx[i]) / 255.0,
                f32::from(sy[i]) / 255.0,
                f32::from(sz[i]) / 255.0,
            );
            let (xv, yv) = (
                f64::from(dx[i]) / 255.0 * 2.0 - 1.0,
                f64::from(dy[i]) / 255.0 * 2.0 - 1.0,
            );
            let z = (1.0 - xv * xv - yv * yv).max(0.0).sqrt();
            let l = (xv * xv + yv * yv + z * z).sqrt().max(1e-12);
            angle_deg(s, [xv / l, yv / l, z / l]) as f32
        })
        .collect();
    let mean = errs.iter().map(|&e| f64::from(e)).sum::<f64>() / errs.len() as f64;
    errs.sort_by(f32::total_cmp);
    let pos = (errs.len() - 1) as f64 * 0.99;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let p99 = f64::from(errs[lo]) + (f64::from(errs[hi]) - f64::from(errs[lo])) * (pos - lo as f64);
    (mean, p99)
}

fn run_np03_png(args: &NormalPlaneArgs, path: &std::path::Path) -> Result<()> {
    let (x, y, z, d) = load_normal_png(path)?;
    let levels = mip_chain(&x, &y, &z, d);
    let opt = enc_opt(args)?;
    let bc5: usize = levels
        .iter()
        .map(|l| l.w.div_ceil(4) * l.h.div_ceil(4) * 16)
        .sum();
    let fracs = parse_fracs(&args.upgrade_frac)?;
    let t = std::time::Instant::now();
    let encoded = np03_encode_multi(&levels, &fracs, opt)?;
    let secs = t.elapsed().as_secs_f64();
    for (frac, data) in encoded {
        let dec = np03_decode(&data)?;
        let (mean, p99) = angular_stats(&x, &y, &z, &dec[0].x, &dec[0].y);
        println!(
            "np03 png={} side={d} frac={frac:.3} bc4={} rad={} rounds={} l4={} select={} levels={} chain_bytes={} bc5_chain_bytes={} ({:+.2}%) mip0_mean_deg={mean:.4} mip0_p99_deg={p99:.4} encode_s={secs:.1}",
            path.display(), args.bc4_encoder, opt.rad, opt.rounds, opt.l4_search, args.upgrade_select, levels.len(), data.len(), bc5, (data.len() as f64 / bc5 as f64 - 1.0) * 100.0
        );
        if let Some(out) = &args.out {
            let p = if args.upgrade_frac.contains(',') {
                out.with_extension(format!("f{frac}.np"))
            } else {
                out.clone()
            };
            std::fs::write(p, &data)?;
        }
        if let Some(dump) = &args.dump_xy {
            let p = if args.upgrade_frac.contains(',') {
                dump.with_extension(format!("f{frac}.png"))
            } else {
                dump.clone()
            };
            let mut rgb = Vec::with_capacity(d * d * 3);
            for i in 0..d * d {
                rgb.extend_from_slice(&[dec[0].x[i], dec[0].y[i], 0]);
            }
            let mut enc = png::Encoder::new(std::fs::File::create(p)?, d as u32, d as u32);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header()?.write_image_data(&rgb)?;
        }
    }
    Ok(())
}

const NX: usize = 8;
const NY: usize = 9;
const NZ: usize = 10;

fn palette(a: u8, b: u8) -> [f32; 8] {
    let mut p = [0.0f32; 8];
    p[0] = f32::from(a);
    p[1] = f32::from(b);
    if a > b {
        for i in 2..8 {
            p[i] = (f32::from(a) * (8 - i) as f32 + f32::from(b) * (i - 1) as f32) / 7.0;
        }
    } else {
        for i in 2..6 {
            p[i] = (f32::from(a) * (6 - i) as f32 + f32::from(b) * (i - 1) as f32) / 5.0;
        }
        p[6] = 0.0;
        p[7] = 255.0;
    }
    p
}

/// Squared angle (radians^2) between the normal reconstructed from x/y bytes and the source.
fn angle2(px: f32, py: f32, sx: f32, sy: f32, sz: f32, exp: f32) -> f32 {
    let x = 2.0 * px / 255.0 - 1.0;
    let y = 2.0 * py / 255.0 - 1.0;
    let zz = (1.0 - x * x - y * y).max(0.0).sqrt();
    let len = (x * x + y * y + zz * zz).sqrt().max(1e-8);
    let dot = ((x * sx + y * sy + zz * sz) / len).clamp(-1.0, 1.0);
    let a = dot.acos();
    if exp == 2.0 {
        a * a
    } else {
        a.powf(exp)
    }
}

fn pack_indices(indices: &[u8; 16]) -> [u8; 6] {
    let mut bits = 0u64;
    for (t, &i) in indices.iter().enumerate() {
        bits |= u64::from(i & 7) << (3 * t);
    }
    [0, 1, 2, 3, 4, 5].map(|i| ((bits >> (8 * i)) & 0xff) as u8)
}

fn src_normals(x: &[u8; 16], y: &[u8; 16]) -> [(f32, f32, f32); 16] {
    std::array::from_fn(|t| {
        let xv = 2.0 * f32::from(x[t]) / 255.0 - 1.0;
        let yv = 2.0 * f32::from(y[t]) / 255.0 - 1.0;
        let zv = (1.0 - xv * xv - yv * yv).max(0.0).sqrt();
        let l = (xv * xv + yv * yv + zv * zv).sqrt().max(1e-8);
        (xv / l, yv / l, zv / l)
    })
}

/// Pick X indices for endpoints (a,b) with Y values fixed; returns (sum, max, indices).
fn pick_x(
    a: u8,
    b: u8,
    yv: &[f32; 16],
    src: &[(f32, f32, f32); 16],
    exp: f32,
) -> (f32, f32, [u8; 16]) {
    let p = palette(a, b);
    let mut idx = [0u8; 16];
    let (mut sum, mut worst) = (0.0f32, 0.0f32);
    for t in 0..16 {
        let mut best = (f32::INFINITY, 0u8);
        for (i, &xv) in p.iter().enumerate() {
            let d = angle2(xv, yv[t], src[t].0, src[t].1, src[t].2, exp);
            if d < best.0 {
                best = (d, i as u8);
            }
        }
        idx[t] = best.1;
        sum += best.0;
        worst = worst.max(best.0);
    }
    (sum, worst, idx)
}

fn pick_y(
    a: u8,
    b: u8,
    xv: &[f32; 16],
    src: &[(f32, f32, f32); 16],
    exp: f32,
) -> (f32, f32, [u8; 16]) {
    let p = palette(a, b);
    let mut idx = [0u8; 16];
    let (mut sum, mut worst) = (0.0f32, 0.0f32);
    for t in 0..16 {
        let mut best = (f32::INFINITY, 0u8);
        for (i, &yv) in p.iter().enumerate() {
            let d = angle2(xv[t], yv, src[t].0, src[t].1, src[t].2, exp);
            if d < best.0 {
                best = (d, i as u8);
            }
        }
        idx[t] = best.1;
        sum += best.0;
        worst = worst.max(best.0);
    }
    (sum, worst, idx)
}

fn values(a: u8, b: u8, idx: &[u8; 16]) -> [f32; 16] {
    let p = palette(a, b);
    std::array::from_fn(|t| p[idx[t] as usize])
}

fn score(sum: f32, _worst: f32, _power: f32) -> f32 {
    sum
}

fn unpack(b: &[u8; 8]) -> ([u8; 16], u8, u8) {
    let mut bits = 0u64;
    for i in 0..6 {
        bits |= u64::from(b[2 + i]) << (8 * i);
    }
    let mut idx = [0u8; 16];
    for t in 0..16 {
        idx[t] = ((bits >> (3 * t)) & 7) as u8;
    }
    (idx, b[0], b[1])
}

fn block(
    x: [u8; 16],
    y: [u8; 16],
    power: f32,
    seed_x: &[u8; 8],
    seed_y: &[u8; 8],
) -> ([u8; 8], [u8; 8]) {
    let exp = power;
    let src = src_normals(&x, &y);
    let (sx_idx, sxa, sxb) = unpack(seed_x);
    let (sy_idx, sya, syb) = unpack(seed_y);
    let (mut ax, mut bx, mut ay, mut by) = (sxa, sxb, sya, syb);
    let mut ix = sx_idx;
    let mut iy = sy_idx;
    let xv = values(ax, bx, &ix);
    let mut yv = values(ay, by, &iy);
    let (sx, wx, _) = pick_x(ax, bx, &yv, &src, exp);
    let (sy, wy, _) = pick_y(ay, by, &xv, &src, exp);
    let mut best = score(sx + sy, wx.max(wy), power);
    for _round in 0..2 {
        for &step in &[16i32, 8, 4, 2, 1] {
            // Endpoint moves: ax, bx, ay, by in both directions.
            for which in 0..4 {
                for dir in [-1i32, 1] {
                    let delta = dir * step;
                    let (na, nb, ny_a, ny_b) = (ax, bx, ay, by);
                    let mut cand = (ax, bx, ay, by);
                    match which {
                        0 => cand.0 = (i32::from(ax) + delta).clamp(0, 255) as u8,
                        1 => cand.1 = (i32::from(bx) + delta).clamp(0, 255) as u8,
                        2 => cand.2 = (i32::from(ay) + delta).clamp(0, 255) as u8,
                        _ => cand.3 = (i32::from(by) + delta).clamp(0, 255) as u8,
                    }
                    if cand == (na, nb, ny_a, ny_b) {
                        continue;
                    }
                    let (cx, cwx, cix) = if which < 2 {
                        pick_x(cand.0, cand.1, &yv, &src, exp)
                    } else {
                        pick_x(na, nb, &yv, &src, exp)
                    };
                    let cxv = values(cand.0, cand.1, &cix);
                    let (cy, cwy, ciy) = if which >= 2 {
                        pick_y(cand.2, cand.3, &cxv, &src, exp)
                    } else {
                        pick_y(ny_a, ny_b, &cxv, &src, exp)
                    };
                    let c = score(cx + cy, cwx.max(cwy), power);
                    if c < best {
                        best = c;
                        ax = cand.0;
                        bx = cand.1;
                        ay = cand.2;
                        by = cand.3;
                        ix = cix;
                        iy = ciy;
                        yv = values(ay, by, &iy);
                    }
                }
            }
        }
        // Joint index choice for the current endpoints.
        let px = palette(ax, bx);
        let py = palette(ay, by);
        let (mut sum, mut worst) = (0.0f32, 0.0f32);
        for t in 0..16 {
            let mut b = (f32::INFINITY, 0u8, 0u8);
            for (j, &xv_) in px.iter().enumerate() {
                for (k, &yv_) in py.iter().enumerate() {
                    let d = angle2(xv_, yv_, src[t].0, src[t].1, src[t].2, exp);
                    if d < b.0 {
                        b = (d, j as u8, k as u8);
                    }
                }
            }
            ix[t] = b.1;
            iy[t] = b.2;
            sum += b.0;
            worst = worst.max(b.0);
        }
        best = score(sum, worst, power);
        yv = values(ay, by, &iy);
    }
    let mut xb = [0u8; 8];
    let mut yb = [0u8; 8];
    xb[0] = ax;
    xb[1] = bx;
    xb[2..].copy_from_slice(&pack_indices(&ix));
    yb[0] = ay;
    yb[1] = by;
    yb[2..].copy_from_slice(&pack_indices(&iy));
    (xb, yb)
}

/// 4-bit index block: two endpoints (u8) + 16 nibbles = 10 bytes per 4x4 block.
fn encode_linear4(plane: &[u8], w: usize, h: usize) -> Vec<u8> {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut out = Vec::with_capacity(bw * bh * 10);
    for by in 0..bh {
        for bx in 0..bw {
            let mut v = [0u8; 16];
            for ty in 0..4 {
                for tx in 0..4 {
                    v[ty * 4 + tx] = plane[(by * 4 + ty).min(h - 1) * w + (bx * 4 + tx).min(w - 1)];
                }
            }
            let mn = *v.iter().min().unwrap();
            let mx = *v.iter().max().unwrap();
            out.push(mn);
            out.push(mx);
            let mut bits = 0u64;
            for t in 0..16 {
                let mut best = (f32::INFINITY, 0u8);
                for i in 0..16u32 {
                    let val = (u32::from(mn) * (15 - i) + u32::from(mx) * i + 7) / 15;
                    let d = (val as f32 - f32::from(v[t])).abs();
                    if d < best.0 {
                        best = (d, i as u8);
                    }
                }
                bits |= u64::from(best.1) << (4 * t);
            }
            for i in 0..8 {
                out.push(((bits >> (8 * i)) & 0xff) as u8);
            }
        }
    }
    out
}

/// Like `encode_linear4`, but searches the two endpoints within `rad` of (min, max) for the
/// smallest squared value error. Same 10-byte block; the decoder is unchanged.
fn encode_linear4_search(plane: &[u8], w: usize, h: usize, rad: i32) -> Vec<u8> {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut out = Vec::with_capacity(bw * bh * 10);
    for by in 0..bh {
        for bx in 0..bw {
            let mut v = [0u8; 16];
            for ty in 0..4 {
                for tx in 0..4 {
                    v[ty * 4 + tx] = plane[(by * 4 + ty).min(h - 1) * w + (bx * 4 + tx).min(w - 1)];
                }
            }
            let (mn, mx) = (*v.iter().min().unwrap(), *v.iter().max().unwrap());
            let mut best = (u64::MAX, mn, mx, 0u64);
            // Decoder value of index i for endpoints (mn, mx), see `decode_linear4`.
            let val = |mn: u8, mx: u8, i: u32| -> i32 {
                ((u32::from(mn) * (15 - i) + u32::from(mx) * i + 7) / 15) as i32
            };
            // Index nearest to `v`: values are monotone in i, so invert and check the neighbours.
            let nearest = |mn: u8, mx: u8, v: u8| -> (u32, i32) {
                let d = i32::from(mx) - i32::from(mn);
                let i0 = if d == 0 {
                    0
                } else {
                    (((i32::from(v) - i32::from(mn)) * 15 + d / 2) / d).clamp(0, 15) as u32
                };
                let mut best = (u32::MAX, i0 as i32);
                for i in i0.saturating_sub(2)..=(i0 + 2).min(15) {
                    let e = (val(mn, mx, i) - i32::from(v)).unsigned_abs();
                    if e < best.0 {
                        best = (e, i as i32);
                    }
                }
                (best.1 as u32, best.0 as i32)
            };
            let eval = |mn: u8, mx: u8| -> (u64, u64) {
                let mut bits = 0u64;
                let mut err = 0u64;
                for t in 0..16 {
                    let (i, e) = nearest(mn, mx, v[t]);
                    err += (e * e) as u64;
                    bits |= u64::from(i) << (4 * t);
                }
                (err, bits)
            };
            if mn == mx {
                // constant block: one endpoint, index 0 everywhere
                let (_, bits) = eval(mn, mx);
                best = (0, mn, mx, bits);
            } else {
                for d0 in -rad..=rad {
                    for d1 in -rad..=rad {
                        let a = (i32::from(mn) + d0).clamp(0, 255) as u8;
                        let b = (i32::from(mx) + d1).clamp(0, 255) as u8;
                        if a > b {
                            continue;
                        }
                        let (err, bits) = eval(a, b);
                        if err < best.0 {
                            best = (err, a, b, bits);
                        }
                    }
                }
            }
            out.push(best.1);
            out.push(best.2);
            for i in 0..8 {
                out.push(((best.3 >> (8 * i)) & 0xff) as u8);
            }
        }
    }
    out
}

pub(crate) fn decode_linear4(blocks: &[u8], w: usize, h: usize) -> Vec<u8> {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut out = vec![0u8; w * h];
    for by in 0..bh {
        for bx in 0..bw {
            let off = (by * bw + bx) * 10;
            let (mn, mx) = (blocks[off], blocks[off + 1]);
            let mut bits = 0u64;
            for i in 0..8 {
                bits |= u64::from(blocks[off + 2 + i]) << (8 * i);
            }
            for t in 0..16 {
                let idx = ((bits >> (4 * t)) & 15) as u32;
                let val = ((u32::from(mn) * (15 - idx) + u32::from(mx) * idx + 7) / 15) as u8;
                let (px, py) = (bx * 4 + t % 4, by * 4 + t / 4);
                if px < w && py < h {
                    out[py * w + px] = val;
                }
            }
        }
    }
    out
}

fn encode_angular(
    x: &[u8],
    y: &[u8],
    w: usize,
    h: usize,
    power: f32,
    seed_x: &[u8],
    seed_y: &[u8],
) -> (Vec<u8>, Vec<u8>) {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let blocks: Vec<([u8; 8], [u8; 8])> = (0..bw * bh)
        .into_par_iter()
        .map(|b| {
            let (bx, by) = (b % bw, b / bw);
            let (mut sx, mut sy) = ([0u8; 16], [0u8; 16]);
            for ty in 0..4 {
                for tx in 0..4 {
                    let px = (bx * 4 + tx).min(w - 1);
                    let py = (by * 4 + ty).min(h - 1);
                    sx[ty * 4 + tx] = x[py * w + px];
                    sy[ty * 4 + tx] = y[py * w + px];
                }
            }
            let off = b * 8;
            let mut ex = [0u8; 8];
            let mut ey = [0u8; 8];
            ex.copy_from_slice(&seed_x[off..off + 8]);
            ey.copy_from_slice(&seed_y[off..off + 8]);
            block(sx, sy, power, &ex, &ey)
        })
        .collect();
    let mut ox = Vec::with_capacity(blocks.len() * 8);
    let mut oy = Vec::with_capacity(blocks.len() * 8);
    for (a, b) in blocks {
        ox.extend_from_slice(&a);
        oy.extend_from_slice(&b);
    }
    (ox, oy)
}

// ---------------------------------------------------------------------------
// NP03: adaptive normal plane, full mip chain.
//   header : "NP03", w u32, h u32, levels u8
//   level  : mask (ceil(blocks/8) bytes, bit b of byte b/8 = block b upgraded), then blocks in
//            raster order; plain block = BC4 x (8 B) + BC4 y (8 B); upgraded = linear4 x (10 B) +
//            linear4 y (10 B). Offset of block b = 16*b + 4*popcount(mask bits below b).
// ---------------------------------------------------------------------------

struct Level {
    w: usize,
    h: usize,
    x: Vec<u8>,
    y: Vec<u8>,
}

fn quant(v: f64) -> u8 {
    ((v * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Mip chain: level 0 is the source x/y bytes; each next level is a 2x2 box filter of unit
/// normals, renormalised, then quantised back to bytes.
fn mip_chain(x0: &[u8], y0: &[u8], z0: &[u8], d: usize) -> Vec<Level> {
    let mut levels = vec![Level {
        w: d,
        h: d,
        x: x0.to_vec(),
        y: y0.to_vec(),
    }];
    let to_n = |x: u8, y: u8, z: u8| -> [f64; 3] {
        crate::bakeoff::unit_normal(
            f32::from(x) / 255.0,
            f32::from(y) / 255.0,
            f32::from(z) / 255.0,
        )
    };
    let mut cur: Vec<[f64; 3]> = (0..d * d).map(|i| to_n(x0[i], y0[i], z0[i])).collect();
    let (mut w, mut h) = (d, d);
    while w > 1 || h > 1 {
        let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
        let mut next = Vec::with_capacity(nw * nh);
        for yy in 0..nh {
            for xx in 0..nw {
                let mut a = [0.0f64; 3];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let v = cur[(yy * 2 + dy).min(h - 1) * w + (xx * 2 + dx).min(w - 1)];
                    for k in 0..3 {
                        a[k] += v[k];
                    }
                }
                let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-12);
                next.push([a[0] / l, a[1] / l, a[2] / l]);
            }
        }
        levels.push(Level {
            w: nw,
            h: nh,
            x: next.iter().map(|v| quant(v[0])).collect(),
            y: next.iter().map(|v| quant(v[1])).collect(),
        });
        cur = next;
        w = nw;
        h = nh;
    }
    levels
}

fn pad_plane(plane: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
    let (pw, ph) = (w.div_ceil(4) * 4, h.div_ceil(4) * 4);
    let mut img = vec![255u8; pw * ph * 4];
    for yy in 0..ph {
        for xx in 0..pw {
            img[(yy * pw + xx) * 4] = plane[yy.min(h - 1) * w + xx.min(w - 1)];
        }
    }
    (img, pw, ph)
}

fn bc4_plane(plane: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    let (img, pw, ph) = pad_plane(plane, w, h);
    rgbcx::encode_parallel(
        pw as u32,
        ph as u32,
        &img,
        rgbcx::Format::Bc4,
        rgbcx::Quality::Balanced,
    )
    .map_err(|e| anyhow::anyhow!("rgbcx: {e}"))
}

/// Which BC4 encoder the plain (16 B) blocks use. The bitstream is the same for all of them; only
/// the endpoint/selector choice differs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bc4Encoder {
    /// The `rgbcx` crate's fixed min/max coder (pre-study behaviour).
    Rgbcx,
    /// Exhaustive endpoint search on squared value error (a port of `rgbcx::encode_bc4_hq`,
    /// the encoder bc7enc_rdo runs for BC5).
    Hq,
    /// `Hq` seeds refined on the angle metric, alternating x and y.
    Angular,
}

/// Which blocks the `frac` 4-bit upgrade goes to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UpgradeSelect {
    /// Worst per-texel angle of the BC4 decode (the pre-study rule).
    Worst,
    /// Summed squared angle of the BC4 decode (mean-oriented).
    Sum,
    /// Measured sum-squared-angle reduction from the upgrade (rate-distortion oriented).
    Gain,
}

#[derive(Clone, Copy)]
struct EncOpt {
    bc4: Bc4Encoder,
    rad: i32,
    rounds: u32,
    /// Endpoint search radius for the 4-bit linear upgrade blocks (0 = raw min/max).
    l4_search: i32,
    select: UpgradeSelect,
}

fn enc_opt(args: &NormalPlaneArgs) -> Result<EncOpt> {
    let bc4 = match args.bc4_encoder.as_str() {
        "rgbcx" => Bc4Encoder::Rgbcx,
        "hq" => Bc4Encoder::Hq,
        "angular" => Bc4Encoder::Angular,
        other => anyhow::bail!("--bc4-encoder must be rgbcx|hq|angular, got {other}"),
    };
    let select = match args.upgrade_select.as_str() {
        "worst" => UpgradeSelect::Worst,
        "sum" => UpgradeSelect::Sum,
        "gain" => UpgradeSelect::Gain,
        other => anyhow::bail!("--upgrade-select must be worst|sum|gain, got {other}"),
    };
    Ok(EncOpt {
        bc4,
        rad: args.bc4_radius.clamp(0, 32),
        rounds: args.bc4_rounds.clamp(1, 8),
        l4_search: args.l4_search.clamp(0, 32),
        select,
    })
}

fn bc4_decode_padded(b: &[u8], pw: usize, ph: usize) -> Result<Vec<u8>> {
    Ok(rgbcx::decode(pw as u32, ph as u32, b, rgbcx::Format::Bc4)
        .map_err(|e| anyhow::anyhow!("rgbcx decode: {e}"))?
        .chunks(4)
        .map(|c| c[0])
        .collect())
}

/// Decode one NP03 level from `data` (mask + blocks). Returns (x, y, bytes consumed).
fn np03_decode_level(data: &[u8], w: usize, h: usize) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
    let nb = bw * bh;
    let mlen = nb.div_ceil(8);
    anyhow::ensure!(data.len() >= mlen, "NP03 level truncated (mask)");
    let mask = &data[..mlen];
    let up = mask.iter().map(|v| v.count_ones() as usize).sum::<usize>();
    let total = mlen + 16 * nb + 4 * up;
    anyhow::ensure!(data.len() >= total, "NP03 level truncated (blocks)");
    let blocks = &data[mlen..total];
    let (mut b3x, mut b3y) = (vec![0u8; nb * 8], vec![0u8; nb * 8]);
    let (mut l4x, mut l4y) = (vec![0u8; nb * 10], vec![0u8; nb * 10]);
    let mut off = 0;
    for b in 0..nb {
        if mask[b / 8] >> (b % 8) & 1 == 1 {
            l4x[b * 10..b * 10 + 10].copy_from_slice(&blocks[off..off + 10]);
            l4y[b * 10..b * 10 + 10].copy_from_slice(&blocks[off + 10..off + 20]);
            off += 20;
        } else {
            b3x[b * 8..b * 8 + 8].copy_from_slice(&blocks[off..off + 8]);
            b3y[b * 8..b * 8 + 8].copy_from_slice(&blocks[off + 8..off + 16]);
            off += 16;
        }
    }
    let (pw, ph) = (bw * 4, bh * 4);
    let (d3x, d3y) = (
        bc4_decode_padded(&b3x, pw, ph)?,
        bc4_decode_padded(&b3y, pw, ph)?,
    );
    let (d4x, d4y) = (decode_linear4(&l4x, pw, ph), decode_linear4(&l4y, pw, ph));
    let (mut ox, mut oy) = (vec![0u8; w * h], vec![0u8; w * h]);
    for yy in 0..h {
        for xx in 0..w {
            let b = (yy / 4) * bw + xx / 4;
            let i = yy * pw + xx;
            let upg = mask[b / 8] >> (b % 8) & 1 == 1;
            ox[yy * w + xx] = if upg { d4x[i] } else { d3x[i] };
            oy[yy * w + xx] = if upg { d4y[i] } else { d3y[i] };
        }
    }
    Ok((ox, oy, total))
}

fn np03_decode(data: &[u8]) -> Result<Vec<Level>> {
    anyhow::ensure!(
        data.len() >= 13 && &data[0..4] == b"NP03",
        "bad NP03 header"
    );
    let w = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let n = data[12] as usize;
    let (mut off, mut cw, mut ch) = (13usize, w, h);
    let mut out = Vec::new();
    for _ in 0..n {
        let (x, y, used) = np03_decode_level(&data[off..], cw, ch)?;
        out.push(Level { w: cw, h: ch, x, y });
        off += used;
        cw = cw.div_ceil(2);
        ch = ch.div_ceil(2);
    }
    anyhow::ensure!(off == data.len(), "NP03 trailing bytes");
    Ok(out)
}

/// Rebuilt unit normal from x/y bytes (z from sqrt, renormalised).
fn rebuilt(x: u8, y: u8) -> [f64; 3] {
    let (xv, yv) = (
        f64::from(x) / 255.0 * 2.0 - 1.0,
        f64::from(y) / 255.0 * 2.0 - 1.0,
    );
    let z = (1.0 - xv * xv - yv * yv).max(0.0).sqrt();
    let l = (xv * xv + yv * yv + z * z).sqrt().max(1e-12);
    [xv / l, yv / l, z / l]
}

/// Plain 16 B blocks for a level: (x blocks, y blocks, decoded x, decoded y), padded layout.
fn plain_blocks(lv: &Level, opt: EncOpt) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> {
    let (w, h) = (lv.w, lv.h);
    let (pw, ph) = (w.div_ceil(4) * 4, h.div_ceil(4) * 4);
    let decoded = |bx: &[u8], by: &[u8]| -> Result<(Vec<u8>, Vec<u8>)> {
        Ok((
            bc4_decode_padded(bx, pw, ph)?,
            bc4_decode_padded(by, pw, ph)?,
        ))
    };
    match opt.bc4 {
        Bc4Encoder::Rgbcx => {
            let (bx, by) = (bc4_plane(&lv.x, w, h)?, bc4_plane(&lv.y, w, h)?);
            let (dx, dy) = decoded(&bx, &by)?;
            Ok((bx, by, dx, dy))
        }
        Bc4Encoder::Hq => {
            let bx = bc4::encode_plane_l2(&lv.x, w, h, opt.rad);
            let by = bc4::encode_plane_l2(&lv.y, w, h, opt.rad);
            let (dx, dy) = decoded(&bx, &by)?;
            Ok((bx, by, dx, dy))
        }
        _ => {
            // Hq seeds, then one angular pass on x (given decoded y) and one on y (given the
            // refined decoded x). Both passes minimise the same angle objective, so the second
            // pass cannot undo the first.
            let mut bx = bc4::encode_plane_l2(&lv.x, w, h, opt.rad);
            let mut by = bc4::encode_plane_l2(&lv.y, w, h, opt.rad);
            let (mut dx, mut dy) = decoded(&bx, &by)?;
            for _ in 0..opt.rounds {
                let dyc = crop(&dy, pw, w, h);
                bx = bc4::encode_plane_angular(&lv.x, &dyc, &lv.x, &lv.y, w, h, opt.rad, &bx, 0);
                let dx1 = bc4_decode_padded(&bx, pw, ph)?;
                let dxc = crop(&dx1, pw, w, h);
                by = bc4::encode_plane_angular(&lv.y, &dxc, &lv.x, &lv.y, w, h, opt.rad, &by, 1);
                let d = decoded(&bx, &by)?;
                dx = d.0;
                dy = d.1;
            }
            Ok((bx, by, dx, dy))
        }
    }
}

/// Crop a padded `pw`-wide plane to `w` x `h`.
fn crop(padded: &[u8], pw: usize, w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        out.extend_from_slice(&padded[y * pw..y * pw + w]);
    }
    out
}

/// A level encoded every way it can be (plain blocks and the 4-bit upgrade), before the
/// `--upgrade-frac` mask is chosen. Prepared once per level so a frac sweep pays the block
/// search once.
struct Prepared {
    w: usize,
    h: usize,
    b3x: Vec<u8>,
    b3y: Vec<u8>,
    l4x: Vec<u8>,
    l4y: Vec<u8>,
    /// Per block: (worst bc4 angle, sum bc4 angle^2, worst l4 angle, sum l4 angle^2).
    stats: Vec<(f64, f64, f64, f64)>,
}

fn prepare_level(lv: &Level, opt: EncOpt) -> Result<Prepared> {
    let (w, h) = (lv.w, lv.h);
    let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
    let nb = bw * bh;
    let (pw, ph) = (bw * 4, bh * 4);
    let (b3x, b3y, d3x, d3y) = plain_blocks(lv, opt)?;
    let (l4x, l4y) = if opt.l4_search > 0 {
        (
            encode_linear4_search(&lv.x, w, h, opt.l4_search),
            encode_linear4_search(&lv.y, w, h, opt.l4_search),
        )
    } else {
        (encode_linear4(&lv.x, w, h), encode_linear4(&lv.y, w, h))
    };
    let (d4x, d4y) = (decode_linear4(&l4x, pw, ph), decode_linear4(&l4y, pw, ph));
    let stats: Vec<(f64, f64, f64, f64)> = (0..nb)
        .into_par_iter()
        .map(|b| {
            let (bx, by) = (b % bw, b / bw);
            let (mut w3, mut s3, mut w4, mut s4) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for ty in 0..4 {
                for tx in 0..4 {
                    let (sx, sy) = ((bx * 4 + tx).min(w - 1), (by * 4 + ty).min(h - 1));
                    let r = rebuilt(lv.x[sy * w + sx], lv.y[sy * w + sx]);
                    let i = (by * 4 + ty) * pw + bx * 4 + tx;
                    let a = angle_deg(rebuilt(d3x[i], d3y[i]), r);
                    w3 = w3.max(a);
                    s3 += a * a;
                    let a = angle_deg(rebuilt(d4x[i], d4y[i]), r);
                    w4 = w4.max(a);
                    s4 += a * a;
                }
            }
            (w3, s3, w4, s4)
        })
        .collect();
    Ok(Prepared {
        w,
        h,
        b3x,
        b3y,
        l4x,
        l4y,
        stats,
    })
}

/// Emit one level: send the `frac` of blocks chosen by `select` to the 4-bit linear4 upgrade.
/// Fully deterministic.
fn emit_level(p: &Prepared, frac: f64, select: UpgradeSelect) -> Vec<u8> {
    let (bw, bh) = (p.w.div_ceil(4), p.h.div_ceil(4));
    let nb = bw * bh;
    let key = |b: usize| -> f64 {
        let (w3, s3, _, s4) = p.stats[b];
        match select {
            UpgradeSelect::Worst => w3,
            UpgradeSelect::Sum => s3,
            UpgradeSelect::Gain => s3 - s4,
        }
    };
    let mut order: Vec<usize> = (0..nb).collect();
    order.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
    let up = ((nb as f64) * frac).round() as usize;
    let mut mask = vec![0u8; nb.div_ceil(8)];
    for &b in order.iter().take(up) {
        mask[b / 8] |= 1 << (b % 8);
    }
    let mut out = mask.clone();
    for b in 0..nb {
        if mask[b / 8] >> (b % 8) & 1 == 1 {
            out.extend_from_slice(&p.l4x[b * 10..b * 10 + 10]);
            out.extend_from_slice(&p.l4y[b * 10..b * 10 + 10]);
        } else {
            out.extend_from_slice(&p.b3x[b * 8..b * 8 + 8]);
            out.extend_from_slice(&p.b3y[b * 8..b * 8 + 8]);
        }
    }
    out
}

/// Encode a whole chain for every frac in `fracs`; returns (frac, bytes) pairs.
fn np03_encode_multi(levels: &[Level], fracs: &[f64], opt: EncOpt) -> Result<Vec<(f64, Vec<u8>)>> {
    let prepared: Vec<Prepared> = levels
        .iter()
        .map(|lv| prepare_level(lv, opt))
        .collect::<Result<_>>()?;
    Ok(fracs
        .iter()
        .map(|&frac| {
            let mut data = Vec::new();
            data.extend_from_slice(b"NP03");
            data.extend_from_slice(&(levels[0].w as u32).to_le_bytes());
            data.extend_from_slice(&(levels[0].h as u32).to_le_bytes());
            data.push(levels.len() as u8);
            for p in &prepared {
                data.extend(emit_level(p, frac, opt.select));
            }
            (frac, data)
        })
        .collect())
}

fn np03_encode(levels: &[Level], frac: f64, opt: EncOpt) -> Result<Vec<u8>> {
    Ok(np03_encode_multi(levels, &[frac], opt)?.pop().unwrap().1)
}

fn parse_fracs(s: &str) -> Result<Vec<f64>> {
    s.split(',')
        .map(|f| f.trim().parse::<f64>().context("bad --upgrade-frac"))
        .collect()
}

fn run_np03(args: &NormalPlaneArgs, mat: &weft::material::Material, d: usize) -> Result<()> {
    let levels = mip_chain(&mat.planes[NX], &mat.planes[NY], &mat.planes[NZ], d);
    let frac: f64 = args
        .upgrade_frac
        .split(',')
        .next()
        .unwrap()
        .trim()
        .parse()
        .context("bad --upgrade-frac")?;
    let data = np03_encode(&levels, frac, enc_opt(args)?)?;
    let dec = np03_decode(&data)?;
    // BC5 chain reference: 16 bytes per 4x4 block at every level (two BC4 planes).
    let bc5: usize = levels
        .iter()
        .map(|l| l.w.div_ceil(4) * l.h.div_ceil(4) * 16)
        .sum();
    // per-mip p99 against the filtered source level
    for (i, (lv, dl)) in levels.iter().zip(&dec).enumerate() {
        let mut errs: Vec<f64> = (0..lv.w * lv.h)
            .map(|t| {
                let r = |x: u8, y: u8| {
                    let (xv, yv) = (
                        f64::from(x) / 255.0 * 2.0 - 1.0,
                        f64::from(y) / 255.0 * 2.0 - 1.0,
                    );
                    let z = (1.0 - xv * xv - yv * yv).max(0.0).sqrt();
                    let l = (xv * xv + yv * yv + z * z).sqrt().max(1e-12);
                    [xv / l, yv / l, z / l]
                };
                angle_deg(r(lv.x[t], lv.y[t]), r(dl.x[t], dl.y[t]))
            })
            .collect();
        errs.sort_by(f64::total_cmp);
        if i < 4 || i + 1 == levels.len() {
            println!(
                "  mip{i} {}x{} p99(vs level source)={:.2} deg",
                lv.w,
                lv.h,
                errs[((errs.len() - 1) as f64 * 0.99) as usize]
            );
        }
    }
    let mut decoded = to_f32(&mat.planes);
    for i in 0..d * d {
        decoded[NX][i] = f32::from(dec[0].x[i]) / 255.0;
        decoded[NY][i] = f32::from(dec[0].y[i]) / 255.0;
        let x = 2.0 * decoded[NX][i] - 1.0;
        let y = 2.0 * decoded[NY][i] - 1.0;
        decoded[NZ][i] = 0.5 * (1.0 - x * x - y * y).max(0.0).sqrt() + 0.5;
    }
    let m = metrics(&decoded, &to_f32(&mat.planes), d, d);
    println!(
        "{} np03 frac={:.3} levels={} chain_bytes={} bc5_chain_bytes={} ({:+.2}%) mip0 PSNR={:.3} normal_p99={:.2} deg",
        args.material, frac, levels.len(), data.len(), bc5, (data.len() as f64 / bc5 as f64 - 1.0) * 100.0, m.psnr, m.normal_p99
    );
    if let Some(out) = &args.out {
        std::fs::write(out, &data)?;
        println!("wrote {}", out.display());
    }
    Ok(())
}

/// Mean-free helper: per-texel angle (degrees) between two rebuilt normals.
fn angle_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

/// Adaptive mode: BC4 3-bit everywhere, upgrade the worst blocks to linear4 (4-bit indices).
/// Layout cost counted: bitmask (1 bit/block) + 16 B per BC4 block + 20 B per upgraded block.
fn run_adaptive(
    args: &NormalPlaneArgs,
    mat: &weft::material::Material,
    d: usize,
    seed_x: &[u8],
    seed_y: &[u8],
) -> Result<()> {
    let (rx, ry) = (&mat.planes[NX], &mat.planes[NY]);
    let dec = |b: &[u8]| -> Result<Vec<u8>> {
        Ok(rgbcx::decode(d as u32, d as u32, b, rgbcx::Format::Bc4)
            .map_err(|e| anyhow::anyhow!("decode: {e}"))?
            .chunks(4)
            .map(|c| c[0])
            .collect())
    };
    let (b3x, b3y) = (dec(seed_x)?, dec(seed_y)?);
    let (l4x_b, l4y_b) = (encode_linear4(rx, d, d), encode_linear4(ry, d, d));
    let (l4x, l4y) = (decode_linear4(&l4x_b, d, d), decode_linear4(&l4y_b, d, d));
    let reference = to_f32(&mat.planes);
    let rebuild = |dx: &[u8], dy: &[u8]| -> Vec<Vec<f32>> {
        let mut decoded = to_f32(&mat.planes);
        for i in 0..d * d {
            decoded[NX][i] = f32::from(dx[i]) / 255.0;
            decoded[NY][i] = f32::from(dy[i]) / 255.0;
            let x = 2.0 * decoded[NX][i] - 1.0;
            let y = 2.0 * decoded[NY][i] - 1.0;
            decoded[NZ][i] = 0.5 * (1.0 - x * x - y * y).max(0.0).sqrt() + 0.5;
        }
        decoded
    };
    // Per-block worst angular error of the BC4 3-bit decode (the upgrade priority).
    let dec3 = rebuild(&b3x, &b3y);
    let (bw, bh) = (d.div_ceil(4), d.div_ceil(4));
    let nb = bw * bh;
    let score: Vec<f64> = (0..nb)
        .into_par_iter()
        .map(|b| {
            let (bx, by) = (b % bw, b / bw);
            let mut worst = 0.0f64;
            for ty in 0..4 {
                for tx in 0..4 {
                    let (px, py) = ((bx * 4 + tx).min(d - 1), (by * 4 + ty).min(d - 1));
                    let i = py * d + px;
                    let a = crate::bakeoff::unit_normal(dec3[NX][i], dec3[NY][i], dec3[NZ][i]);
                    let r = crate::bakeoff::unit_normal(
                        reference[NX][i],
                        reference[NY][i],
                        reference[NZ][i],
                    );
                    worst = worst.max(angle_deg(a, r));
                }
            }
            worst
        })
        .collect();
    let mut order: Vec<usize> = (0..nb).collect();
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    for frac in args.upgrade_frac.split(',') {
        let frac: f64 = frac.trim().parse().context("bad --upgrade-frac")?;
        let up = ((nb as f64) * frac).round() as usize;
        let mut flag = vec![false; nb];
        for &b in order.iter().take(up) {
            flag[b] = true;
        }
        let (mut fx, mut fy) = (b3x.clone(), b3y.clone());
        for b in 0..nb {
            if !flag[b] {
                continue;
            }
            let (bx, by) = (b % bw, b / bw);
            for ty in 0..4 {
                for tx in 0..4 {
                    let (px, py) = (bx * 4 + tx, by * 4 + ty);
                    if px < d && py < d {
                        fx[py * d + px] = l4x[py * d + px];
                        fy[py * d + px] = l4y[py * d + px];
                    }
                }
            }
        }
        let decoded = rebuild(&fx, &fy);
        let m = metrics(&decoded, &reference, d, d);
        let bytes = (nb * 16 + up * 4 + nb.div_ceil(8)) as u64;
        println!(
            "{} adaptive frac={:.3} upgraded={} mip0 bytes={} PSNR={:.3} normal_p99={:.2} deg",
            args.material, frac, up, bytes, m.psnr, m.normal_p99
        );
    }
    Ok(())
}

/// Write level `level` of an NP03 plane as an RGB normal-map PNG (n * 0.5 + 0.5), cropped to
/// `out_w` x `out_h` when that fits the level.
pub(crate) fn write_plane_png(
    data: &[u8],
    level: usize,
    out_w: u32,
    out_h: u32,
    path: &std::path::Path,
) -> Result<()> {
    let levels = np03_decode(data)?;
    let lv = levels
        .get(level)
        .with_context(|| format!("plane has {} levels, asked for {level}", levels.len()))?;
    let (w, h) = if out_w as usize <= lv.w && out_h as usize <= lv.h {
        (out_w as usize, out_h as usize)
    } else {
        (lv.w, lv.h)
    };
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let i = y * lv.w + x;
            let (nx, ny) = (
                f64::from(lv.x[i]) / 255.0 * 2.0 - 1.0,
                f64::from(lv.y[i]) / 255.0 * 2.0 - 1.0,
            );
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
            for v in [nx / l, ny / l, nz / l] {
                rgb.push(((v * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
            }
        }
    }
    let mut enc = png::Encoder::new(std::fs::File::create(path)?, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&rgb)?;
    Ok(())
}

/// Err unless `data` is a complete, well-formed NP03 file.
pub(crate) fn validate_np03(data: &[u8]) -> Result<()> {
    np03_decode(data).map(|_| ())
}

/// Byte range of every level (mask + blocks) in an NP03 file, with its dimensions.
pub(crate) fn np03_level_ranges(
    data: &[u8],
) -> Result<Vec<(usize, usize, std::ops::Range<usize>)>> {
    let levels = np03_decode(data)?;
    let mut off = 13usize;
    let mut out = Vec::new();
    for lv in &levels {
        let (_, _, used) = np03_decode_level(&data[off..], lv.w, lv.h)?;
        out.push((lv.w, lv.h, off..off + used));
        off += used;
    }
    Ok(out)
}

/// GPU vs CPU check of every level of an NP03 file; fails above the 1e-3 bar.
fn verify_gpu(path: &std::path::Path) -> Result<()> {
    let data = std::fs::read(path)?;
    let cpu = np03_decode(&data)?;
    let gpu = weft_vk::GpuDecoder::new().map_err(|e| anyhow::anyhow!("{e}"))?;
    let (mut off, mut worst) = (13usize, 0.0f64);
    for (i, lv) in cpu.iter().enumerate() {
        let (_, _, used) = np03_decode_level(&data[off..], lv.w, lv.h)?;
        let out = gpu
            .decode_np03_level(&data[off..off + used], lv.w as u32, lv.h as u32)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut max = 0.0f64;
        for t in 0..lv.w * lv.h {
            let n = crate::bakeoff::unit_normal(
                f32::from(lv.x[t]) / 255.0,
                f32::from(lv.y[t]) / 255.0,
                0.5 * (1.0
                    - (2.0 * f32::from(lv.x[t]) / 255.0 - 1.0).powi(2)
                    - (2.0 * f32::from(lv.y[t]) / 255.0 - 1.0).powi(2))
                .max(0.0)
                .sqrt()
                    + 0.5,
            );
            for k in 0..3 {
                max = max.max((n[k] - f64::from(out[3 * t + k])).abs());
            }
        }
        println!(
            "  level {i} {}x{} gpu-vs-cpu max abs = {:.6}",
            lv.w, lv.h, max
        );
        worst = worst.max(max);
        off += used;
    }
    anyhow::ensure!(worst < 1e-3, "GPU/CPU mismatch {worst} >= 1e-3");
    println!(
        "np03 gpu verify OK (worst {worst:.6} < 1e-3, {} levels, {})",
        cpu.len(),
        gpu.gpu_name()
    );
    Ok(())
}

/// GPU time of the NP03 decode per level and for the whole chain.
fn bench_gpu(path: &std::path::Path) -> Result<()> {
    let data = std::fs::read(path)?;
    let cpu = np03_decode(&data)?;
    let gpu = weft_vk::GpuDecoder::new().map_err(|e| anyhow::anyhow!("{e}"))?;
    let (mut off, mut total_us) = (13usize, 0.0f64);
    for (i, lv) in cpu.iter().enumerate() {
        let (_, _, used) = np03_decode_level(&data[off..], lv.w, lv.h)?;
        let job = gpu
            .prepare_np03_level(&data[off..off + used], lv.w as u32, lv.h as u32)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let b = job.bench(200).map_err(|e| anyhow::anyhow!("{e}"))?;
        let us = b
            .gpu_ns
            .map_or(f64::NAN, |n| n as f64 / 1e3 / f64::from(b.iterations));
        println!(
            "  level {i} {}x{} gpu {:.1} us/decode ({:.3} Gtexel/s)",
            lv.w,
            lv.h,
            us,
            (lv.w * lv.h) as f64 / us / 1e3
        );
        total_us += us;
        off += used;
    }
    println!(
        "np03 chain gpu total {total_us:.1} us ({:.3} ms) on {}",
        total_us / 1e3,
        gpu.gpu_name()
    );
    Ok(())
}

pub fn run(args: NormalPlaneArgs) -> Result<()> {
    if let Some(p) = &args.bench_gpu {
        return bench_gpu(p);
    }
    if let Some(p) = &args.verify_gpu {
        return verify_gpu(p);
    }
    if let Some(p) = &args.png {
        anyhow::ensure!(args.method == "np03", "--png needs --method np03");
        return run_np03_png(&args, p);
    }
    let manifest = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/corpus-manifest.tsv"),
    )?;
    let specs = corpus::group_materials(&corpus::parse_manifest(&manifest)?);
    let spec = specs
        .iter()
        .find(|s| s.asset_id == args.material)
        .with_context(|| format!("{} is not in the manifest", args.material))?;
    let (mat, _) = corpus::load_material(spec, &args.data.join("corpus"))?;
    let d = mat.width as usize;
    let (rx, ry) = (&mat.planes[NX], &mat.planes[NY]);
    let mut img_x = vec![0u8; d * d * 4];
    let mut img_y = vec![0u8; d * d * 4];
    for i in 0..d * d {
        img_x[i * 4] = rx[i];
        img_y[i * 4] = ry[i];
    }
    let q = rgbcx::Quality::Balanced;
    let seed_x = rgbcx::encode_parallel(d as u32, d as u32, &img_x, rgbcx::Format::Bc4, q)
        .map_err(|e| anyhow::anyhow!("rgbcx x: {e}"))?;
    let seed_y = rgbcx::encode_parallel(d as u32, d as u32, &img_y, rgbcx::Format::Bc4, q)
        .map_err(|e| anyhow::anyhow!("rgbcx y: {e}"))?;
    if args.method == "np03" {
        return run_np03(&args, &mat, d);
    }
    if args.method == "adaptive" {
        return run_adaptive(&args, &mat, d, &seed_x, &seed_y);
    }
    let (bx, by, dx, dy) = if args.method == "linear4" {
        let bx = encode_linear4(rx, d, d);
        let by = encode_linear4(ry, d, d);
        let dx = decode_linear4(&bx, d, d);
        let dy = decode_linear4(&by, d, d);
        (bx, by, dx, dy)
    } else {
        let (bx, by) = if args.method == "rgbcx" {
            (seed_x, seed_y)
        } else {
            encode_angular(rx, ry, d, d, args.power, &seed_x, &seed_y)
        };
        let dx = rgbcx::decode(d as u32, d as u32, &bx, rgbcx::Format::Bc4)
            .map_err(|e| anyhow::anyhow!("decode x: {e}"))?
            .chunks(4)
            .map(|c| c[0])
            .collect();
        let dy = rgbcx::decode(d as u32, d as u32, &by, rgbcx::Format::Bc4)
            .map_err(|e| anyhow::anyhow!("decode y: {e}"))?
            .chunks(4)
            .map(|c| c[0])
            .collect();
        (bx, by, dx, dy)
    };
    let mut decoded = to_f32(&mat.planes);
    for i in 0..d * d {
        decoded[NX][i] = f32::from(dx[i]) / 255.0;
        decoded[NY][i] = f32::from(dy[i]) / 255.0;
        let x = 2.0 * decoded[NX][i] - 1.0;
        let y = 2.0 * decoded[NY][i] - 1.0;
        decoded[NZ][i] = 0.5 * (1.0 - x * x - y * y).max(0.0).sqrt() + 0.5;
    }
    let reference = to_f32(&mat.planes);
    let m = metrics(&decoded, &reference, d, d);
    let bytes = (bx.len() + by.len()) as u64;
    println!(
        "{} {} mip0 bytes={} PSNR={:.3} normal_p99={:.2} deg",
        args.material, args.method, bytes, m.psnr, m.normal_p99
    );
    if let Some(out) = args.out {
        let mut data = Vec::new();
        data.extend_from_slice(b"NP02");
        data.extend_from_slice(&(d as u32).to_le_bytes());
        data.extend_from_slice(&(d as u32).to_le_bytes());
        data.push(if args.method == "linear4" { 0 } else { 1 });
        data.extend_from_slice(&bx);
        data.extend_from_slice(&by);
        std::fs::write(&out, data)?;
        println!("wrote {}", out.display());
    }
    Ok(())
}

/// Load a prototype normal plane (NP02) into decoded channels 8,9,10; returns file bytes.
pub(crate) fn apply_file(
    path: &std::path::Path,
    d: usize,
    decoded: &mut [Vec<f32>],
) -> Result<u64> {
    apply_bytes(&std::fs::read(path)?, d, decoded)
}

/// Same as [`apply_file`] for plane bytes already in memory (NP02 or NP03); returns their length.
pub(crate) fn apply_bytes(data: &[u8], d: usize, decoded: &mut [Vec<f32>]) -> Result<u64> {
    if data.len() >= 4 && &data[0..4] == b"NP03" {
        let levels = np03_decode(data)?;
        anyhow::ensure!(
            levels[0].w == d && levels[0].h == d,
            "normal plane size mismatch"
        );
        for i in 0..d * d {
            decoded[NX][i] = f32::from(levels[0].x[i]) / 255.0;
            decoded[NY][i] = f32::from(levels[0].y[i]) / 255.0;
            let x = 2.0 * decoded[NX][i] - 1.0;
            let y = 2.0 * decoded[NY][i] - 1.0;
            decoded[NZ][i] = 0.5 * (1.0 - x * x - y * y).max(0.0).sqrt() + 0.5;
        }
        return Ok(data.len() as u64);
    }
    anyhow::ensure!(
        data.len() >= 13 && &data[0..4] == b"NP02",
        "bad normal plane file"
    );
    let w = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    anyhow::ensure!(w == d && h == d, "normal plane {w}x{h} vs material {d}x{d}");
    let method = data[12];
    let blocks = d.div_ceil(4) * d.div_ceil(4);
    let (bx, by, dx, dy) = if method == 0 {
        let nx = blocks * 10;
        anyhow::ensure!(data.len() == 13 + 2 * nx, "bad NP02 linear4 size");
        let bx = &data[13..13 + nx];
        let by = &data[13 + nx..];
        (0, 0, decode_linear4(bx, d, d), decode_linear4(by, d, d))
    } else {
        let nx = blocks * 8;
        anyhow::ensure!(data.len() == 13 + 2 * nx, "bad NP02 bc4 size");
        let bx = &data[13..13 + nx];
        let by = &data[13 + nx..];
        let dx = rgbcx::decode(d as u32, d as u32, bx, rgbcx::Format::Bc4)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let dy = rgbcx::decode(d as u32, d as u32, by, rgbcx::Format::Bc4)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        (
            0,
            0,
            dx.chunks(4).map(|c| c[0]).collect(),
            dy.chunks(4).map(|c| c[0]).collect(),
        )
    };
    let _ = (bx, by);
    for i in 0..d * d {
        decoded[NX][i] = f32::from(dx[i]) / 255.0;
        decoded[NY][i] = f32::from(dy[i]) / 255.0;
        let x = 2.0 * decoded[NX][i] - 1.0;
        let y = 2.0 * decoded[NY][i] - 1.0;
        decoded[NZ][i] = 0.5 * (1.0 - x * x - y * y).max(0.0).sqrt() + 0.5;
    }
    Ok(data.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPT: EncOpt = EncOpt {
        bc4: Bc4Encoder::Angular,
        rad: 5,
        rounds: 1,
        l4_search: 0,
        select: UpgradeSelect::Worst,
    };

    /// Smooth bumpy normal field, 8-bit x/y/z planes.
    fn field(d: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let (mut x, mut y, mut z) = (vec![0u8; d * d], vec![0u8; d * d], vec![0u8; d * d]);
        for j in 0..d {
            for i in 0..d {
                let (u, v) = (i as f64 * 0.37, j as f64 * 0.23);
                let n = [0.4 * u.sin() * v.cos(), 0.35 * (u * 1.7 + v).sin(), 1.0];
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                x[j * d + i] = quant(n[0] / l);
                y[j * d + i] = quant(n[1] / l);
                z[j * d + i] = quant(n[2] / l);
            }
        }
        (x, y, z)
    }

    #[test]
    fn mip_chain_dimensions() {
        let (x, y, z) = field(64);
        let lv = mip_chain(&x, &y, &z, 64);
        let dims: Vec<usize> = lv.iter().map(|l| l.w).collect();
        assert_eq!(dims, vec![64, 32, 16, 8, 4, 2, 1]);
        assert!(lv
            .iter()
            .all(|l| l.x.len() == l.w * l.h && l.y.len() == l.w * l.h));
    }

    #[test]
    fn np03_roundtrip_size_and_determinism() {
        let (x, y, z) = field(64);
        let lv = mip_chain(&x, &y, &z, 64);
        let a = np03_encode(&lv, 0.10, OPT).unwrap();
        let b = np03_encode(&lv, 0.10, OPT).unwrap();
        assert_eq!(a, b, "encode must be deterministic");
        let dec = np03_decode(&a).unwrap();
        assert_eq!(dec.len(), lv.len());
        // size = header + per level mask + 16 B/block + 4 B/upgraded block
        let mut expect = 13;
        for l in &lv {
            let nb = l.w.div_ceil(4) * l.h.div_ceil(4);
            expect += nb.div_ceil(8) + 16 * nb + 4 * ((nb as f64 * 0.10).round() as usize);
        }
        assert_eq!(a.len(), expect);
        for (l, dl) in lv.iter().zip(&dec) {
            assert_eq!((l.w, l.h), (dl.w, dl.h));
        }
    }

    #[test]
    fn np03_frac_extremes_match_components() {
        let (x, y, z) = field(32);
        let lv = mip_chain(&x, &y, &z, 32);
        // frac 0: pure BC4 (with the configured encoder); frac 1: pure linear4 (all upgraded)
        let d0 = np03_decode(&np03_encode(&lv[..1], 0.0, OPT).unwrap()).unwrap();
        let (_, _, dx, _) = plain_blocks(&lv[0], OPT).unwrap();
        assert_eq!(d0[0].x, crop(&dx, 32, 32, 32));
        let d1 = np03_decode(&np03_encode(&lv[..1], 1.0, OPT).unwrap()).unwrap();
        let l4 = decode_linear4(&encode_linear4(&lv[0].x, 32, 32), 32, 32);
        assert_eq!(d1[0].x, l4);
    }

    #[test]
    fn upgrade_never_hurts_worst_block() {
        let (x, y, z) = field(64);
        let lv = mip_chain(&x, &y, &z, 64);
        let worst = |frac: f64| -> f64 {
            let dec = np03_decode(&np03_encode(&lv[..1], frac, OPT).unwrap()).unwrap();
            let rb = |x: u8, y: u8| {
                let (xv, yv) = (
                    f64::from(x) / 255.0 * 2.0 - 1.0,
                    f64::from(y) / 255.0 * 2.0 - 1.0,
                );
                let zz = (1.0 - xv * xv - yv * yv).max(0.0).sqrt();
                let l = (xv * xv + yv * yv + zz * zz).sqrt();
                [xv / l, yv / l, zz / l]
            };
            (0..64 * 64)
                .map(|t| angle_deg(rb(lv[0].x[t], lv[0].y[t]), rb(dec[0].x[t], dec[0].y[t])))
                .fold(0.0, f64::max)
        };
        assert!(worst(0.10) <= worst(0.0) + 1e-9);
        assert!(worst(1.0) <= worst(0.10) + 1e-9);
    }

    /// The fast nearest-index inversion in `encode_linear4_search` must match a brute-force scan,
    /// and the endpoint search must never be worse than the raw (min, max) block.
    #[test]
    fn linear4_search_matches_brute_force() {
        let (w, h) = (32usize, 32usize);
        let mut s = 12345u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 33) as u8
        };
        let plane: Vec<u8> = (0..w * h).map(|_| rnd()).collect();
        let fast = encode_linear4_search(&plane, w, h, 2);
        // Brute force: same search, full 16-value scan per texel.
        let mut slow = Vec::new();
        for by in 0..h / 4 {
            for bx in 0..w / 4 {
                let v: Vec<u8> = (0..16)
                    .map(|t| plane[(by * 4 + t / 4) * w + bx * 4 + t % 4])
                    .collect();
                let mn = *v.iter().min().unwrap();
                let mx = *v.iter().max().unwrap();
                let mut best = (u64::MAX, mn, mx, 0u64);
                for d0 in -2i32..=2 {
                    for d1 in -2i32..=2 {
                        let a = (i32::from(mn) + d0).clamp(0, 255) as u8;
                        let b = (i32::from(mx) + d1).clamp(0, 255) as u8;
                        if a >= b {
                            continue;
                        }
                        let mut bits = 0u64;
                        let mut err = 0u64;
                        for (t, &val) in v.iter().enumerate() {
                            let mut be = (u32::MAX, 0u8);
                            for i in 0..16u32 {
                                let pv =
                                    ((u32::from(a) * (15 - i) + u32::from(b) * i + 7) / 15) as i32;
                                let e = (pv - i32::from(val)).unsigned_abs();
                                if e < be.0 {
                                    be = (e, i as u8);
                                }
                            }
                            err += u64::from(be.0) * u64::from(be.0);
                            bits |= u64::from(be.1) << (4 * t);
                        }
                        if err < best.0 {
                            best = (err, a, b, bits);
                        }
                    }
                }
                slow.push(best.1);
                slow.push(best.2);
                for i in 0..8 {
                    slow.push(((best.3 >> (8 * i)) & 0xff) as u8);
                }
            }
        }
        assert_eq!(fast, slow);
        // ...and never worse than the raw min/max block.
        let raw = encode_linear4(&plane, w, h);
        let l2 = |b: &[u8]| -> u64 {
            let d = decode_linear4(b, w, h);
            (0..w * h)
                .map(|i| {
                    let e = i64::from(d[i]) - i64::from(plane[i]);
                    (e * e) as u64
                })
                .sum()
        };
        assert!(
            l2(&fast) <= l2(&raw),
            "search {} raw {}",
            l2(&fast),
            l2(&raw)
        );
    }
}
