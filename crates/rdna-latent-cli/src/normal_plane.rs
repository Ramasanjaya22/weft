//! Prototype: direct normal plane (BC5) with an angular-error endpoint search.
//! Not part of the shipped decoder yet; used to iterate on the normal-plane encoder.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use rayon::prelude::*;

use crate::bakeoff::{metrics, to_f32};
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
    #[arg(long)]
    out: Option<PathBuf>,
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
    if exp == 2.0 { a * a } else { a.powf(exp) }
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
fn pick_x(a: u8, b: u8, yv: &[f32; 16], src: &[(f32, f32, f32); 16], exp: f32) -> (f32, f32, [u8; 16]) {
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

fn pick_y(a: u8, b: u8, xv: &[f32; 16], src: &[(f32, f32, f32); 16], exp: f32) -> (f32, f32, [u8; 16]) {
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
    for i in 0..6 { bits |= u64::from(b[2 + i]) << (8 * i); }
    let mut idx = [0u8; 16];
    for t in 0..16 { idx[t] = ((bits >> (3 * t)) & 7) as u8; }
    (idx, b[0], b[1])
}

fn block(x: [u8; 16], y: [u8; 16], power: f32, seed_x: &[u8; 8], seed_y: &[u8; 8]) -> ([u8; 8], [u8; 8]) {
    let exp = power;
    let src = src_normals(&x, &y);
    let (xmin, xmax) = (*x.iter().min().unwrap(), *x.iter().max().unwrap());
    let (ymin, ymax) = (*y.iter().min().unwrap(), *y.iter().max().unwrap());
    let (sx_idx, sxa, sxb) = unpack(seed_x);
    let (sy_idx, sya, syb) = unpack(seed_y);
    let (mut ax, mut bx, mut ay, mut by) = (sxa, sxb, sya, syb);
    let _ = (xmax, xmin, ymax, ymin);
    let init = |a: u8, b: u8, vals: &[u8; 16]| -> [u8; 16] {
        let p = palette(a, b);
        std::array::from_fn(|t| {
            p.iter()
                .enumerate()
                .min_by(|(_, u), (_, v)| (f32::from(**u) - f32::from(vals[t])).abs().total_cmp(&(f32::from(**v) - f32::from(vals[t])).abs()))
                .map(|(i, _)| i as u8)
                .unwrap()
        })
    };
    let _ = init;
    let mut ix = sx_idx;
    let mut iy = sy_idx;
    let mut xv = values(ax, bx, &ix);
    let mut yv = values(ay, by, &iy);
    let (mut sx, mut wx, _) = pick_x(ax, bx, &yv, &src, exp);
    let (mut sy, mut wy, _) = pick_y(ay, by, &xv, &src, exp);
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
                    let (cx, cwx, cix) = if which < 2 { pick_x(cand.0, cand.1, &yv, &src, exp) } else { pick_x(na, nb, &yv, &src, exp) };
                    let cxv = values(cand.0, cand.1, &cix);
                    let (cy, cwy, ciy) = if which >= 2 { pick_y(cand.2, cand.3, &cxv, &src, exp) } else { pick_y(ny_a, ny_b, &cxv, &src, exp) };
                    let c = score(cx + cy, cwx.max(cwy), power);
                    if c < best {
                        best = c;
                        ax = cand.0;
                        bx = cand.1;
                        ay = cand.2;
                        by = cand.3;
                        ix = cix;
                        iy = ciy;
                        xv = values(ax, bx, &ix);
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
        xv = values(ax, bx, &ix);
        yv = values(ay, by, &iy);
        let _ = (sx, sy, wx, wy);
        sx = sum;
        sy = 0.0;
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
                    if d < best.0 { best = (d, i as u8); }
                }
                bits |= u64::from(best.1) << (4 * t);
            }
            for i in 0..8 { out.push(((bits >> (8 * i)) & 0xff) as u8); }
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
            for i in 0..8 { bits |= u64::from(blocks[off + 2 + i]) << (8 * i); }
            for t in 0..16 {
                let idx = ((bits >> (4 * t)) & 15) as u32;
                let val = ((u32::from(mn) * (15 - idx) + u32::from(mx) * idx + 7) / 15) as u8;
                let (px, py) = (bx * 4 + t % 4, by * 4 + t / 4);
                if px < w && py < h { out[py * w + px] = val; }
            }
        }
    }
    out
}

fn encode_angular(x: &[u8], y: &[u8], w: usize, h: usize, power: f32, seed_x: &[u8], seed_y: &[u8]) -> (Vec<u8>, Vec<u8>) {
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
            let mut ex = [0u8; 8]; let mut ey = [0u8; 8];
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

pub fn run(args: NormalPlaneArgs) -> Result<()> {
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
            .chunks(4).map(|c| c[0]).collect();
        let dy = rgbcx::decode(d as u32, d as u32, &by, rgbcx::Format::Bc4)
            .map_err(|e| anyhow::anyhow!("decode y: {e}"))?
            .chunks(4).map(|c| c[0]).collect();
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
pub(crate) fn apply_file(path: &std::path::Path, d: usize, decoded: &mut [Vec<f32>]) -> Result<u64> {
    let data = std::fs::read(path)?;
    anyhow::ensure!(data.len() >= 13 && &data[0..4] == b"NP02", "bad normal plane file");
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
        let dx = rgbcx::decode(d as u32, d as u32, bx, rgbcx::Format::Bc4).map_err(|e| anyhow::anyhow!("{e}"))?;
        let dy = rgbcx::decode(d as u32, d as u32, by, rgbcx::Format::Bc4).map_err(|e| anyhow::anyhow!("{e}"))?;
        (0, 0, dx.chunks(4).map(|c| c[0]).collect(), dy.chunks(4).map(|c| c[0]).collect())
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
