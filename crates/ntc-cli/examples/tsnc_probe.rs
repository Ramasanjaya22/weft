//! Throwaway probe: can Intel's TSNC recipe (joint BC1 latents + MLP, trained from random
//! initialisation) beat plain BC1/BC4 on one of our own materials at equal bytes?
//!
//! ```text
//! cargo run --release -p ntc-cli --example tsnc_probe -- --data data --material brick_wall_09
//! ```
//!
//! Recipe: TSNC "High" (12-32-32-13 SiLU, latents at 1,1,1/2,1/2 resolution, 10,000 steps of
//! 512x512 samples, L1, Adam 0.1 latent / 0.01 MLP). CPU only, so the Adam race of the original
//! shader cannot exist here. Other defects from `docs/TSNC-STUDY.md` that this port fixes: the
//! export quantiser is the training one, half-resolution latents are sampled one mip finer in
//! training and decode alike, mip indices never pass the chain, fp16 rounds to nearest, and the
//! decode clamps. One deviation: 13 outputs, over TSNC's cap of 12 (constant channels are exact).

#![allow(clippy::needless_range_loop)]

#[allow(dead_code)]
#[path = "../src/bakeoff.rs"]
mod bakeoff;
#[allow(dead_code)]
#[path = "../src/corpus.rs"]
mod corpus;
#[allow(dead_code)]
#[path = "../src/lossless/mod.rs"]
mod lossless;

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use bakeoff::{commas, encode_planes_chain, metrics, mip_chain_levels, to_f32, upsample_f32};
use ntc_core::material::CHANNEL_COUNT as OUT;
use rayon::prelude::*;

const IN: usize = 12;
const H: usize = 32;
const LANES: usize = 16;
const SCALE: [usize; 4] = [1, 1, 2, 2];
const WINDOW: usize = 512;

type Lane = [f32; LANES];

// ---------------------------------------------------------------- math

#[inline(always)]
fn exp_fast(x: f32) -> f32 {
    let x = x.clamp(-80.0, 80.0) * std::f32::consts::LOG2_E;
    let fl = x.floor();
    let f = x - fl;
    let p = 1.0
        + f * (std::f32::consts::LN_2
            + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_1 + f * 0.001_333_4))));
    p * f32::from_bits(((fl as i32 + 127) << 23) as u32)
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp_fast(-x))
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 * (1.0 / 16_777_216.0)
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (1.0 - self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }
}

// ---------------------------------------------------------------- latents

/// One mip of one latent, block-major. `sel`, `end` are the trained logits.
struct Mip {
    d: usize,
    bw: usize,
    sel: Vec<f32>,
    end: Vec<f32>,
    msel: Vec<f32>,
    vsel: Vec<f32>,
    mend: Vec<f32>,
    vend: Vec<f32>,
    texels: Vec<[f32; 3]>,
    grad: Vec<[f32; 3]>,
}

impl Mip {
    fn new(d: usize, rng: &mut Rng) -> Self {
        let bw = d.div_ceil(4);
        let n = bw * bw;
        Mip {
            d,
            bw,
            sel: (0..n * 16).map(|_| rng.normal()).collect(),
            end: (0..n * 6).map(|_| rng.normal()).collect(),
            msel: vec![0.0; n * 16],
            vsel: vec![0.0; n * 16],
            mend: vec![0.0; n * 6],
            vend: vec![0.0; n * 6],
            texels: vec![[0.0; 3]; n * 16],
            grad: vec![[0.0; 3]; n * 16],
        }
    }
    #[inline(always)]
    fn index(&self, x: usize, y: usize) -> usize {
        ((y / 4) * self.bw + x / 4) * 16 + (y % 4) * 4 + x % 4
    }
}

/// Logit thresholds so that `floor(sigmoid(x) * levels)` is a table search.
struct Quant {
    t5: Vec<f32>,
    t6: Vec<f32>,
    t2: [f32; 3],
}

impl Quant {
    fn new() -> Self {
        let t =
            |n: usize| -> Vec<f32> { (1..n).map(|k| (k as f32 / (n - k) as f32).ln()).collect() };
        Quant {
            t5: t(32),
            t6: t(64),
            t2: [-(3.0f32.ln()), 0.0, 3.0f32.ln()],
        }
    }
    #[inline(always)]
    fn selector(&self, x: f32) -> u32 {
        u32::from(x >= self.t2[0]) + u32::from(x >= self.t2[1]) + u32::from(x >= self.t2[2])
    }
    #[inline(always)]
    fn endpoint(&self, x: f32, channel: usize) -> u32 {
        let table = if channel == 1 { &self.t6 } else { &self.t5 };
        table.partition_point(|&t| x >= t) as u32
    }
}

fn expand(q: u32, channel: usize) -> u32 {
    let bits = if channel == 1 { 6 } else { 5 };
    (q << (8 - bits)) | (q >> (2 * bits - 8))
}

fn decode_mip(m: &mut Mip, q: &Quant) {
    m.texels
        .par_chunks_mut(16)
        .zip(m.sel.par_chunks(16))
        .zip(m.end.par_chunks(6))
        .for_each(|((t, sel), end)| {
            let e: [[u32; 3]; 2] = std::array::from_fn(|i| {
                std::array::from_fn(|c| expand(q.endpoint(end[i * 3 + c], c), c))
            });
            for i in 0..16 {
                let s = q.selector(sel[i]);
                for c in 0..3 {
                    t[i][c] = ((e[0][c] * (3 - s) + e[1][c] * s) / 3) as f32 / 255.0;
                }
            }
        });
}

struct Adam {
    lr: f32,
    c1: f32,
    c2: f32,
}

impl Adam {
    #[inline(always)]
    fn step(&self, p: &mut f32, m: &mut f32, v: &mut f32, g: f32) {
        *m = 0.9 * *m + 0.1 * g;
        *v = 0.999 * *v + 0.001 * g * g;
        *p -= self.lr * (*m * self.c1) / ((*v * self.c2).sqrt() + 1e-8);
    }
}

/// Straight-through block backward (no s(1-s) term, as TSNC) followed by Adam.
fn update_mip(m: &mut Mip, adam: &Adam) {
    m.sel
        .par_chunks_mut(16)
        .zip(m.msel.par_chunks_mut(16))
        .zip(m.vsel.par_chunks_mut(16))
        .zip(m.end.par_chunks_mut(6))
        .zip(m.mend.par_chunks_mut(6))
        .zip(m.vend.par_chunks_mut(6))
        .zip(m.grad.par_chunks_mut(16))
        .for_each(|((((((sel, ms), vs), end), me), ve), grad)| {
            let e: [f32; 6] = std::array::from_fn(|i| sigmoid(end[i]));
            let mut ge = [0.0f32; 6];
            for i in 0..16 {
                let s = sigmoid(sel[i]);
                let mut gs = 0.0;
                for c in 0..3 {
                    let g = grad[i][c];
                    ge[c] += g * (1.0 - s);
                    ge[3 + c] += g * s;
                    gs += g * (e[3 + c] - e[c]);
                }
                adam.step(&mut sel[i], &mut ms[i], &mut vs[i], gs);
                grad[i] = [0.0; 3];
            }
            for i in 0..6 {
                adam.step(&mut end[i], &mut me[i], &mut ve[i], ge[i]);
            }
        });
}

/// Bilinear taps at `uv` on a `d x d` level: texel indices and weights.
#[inline(always)]
fn taps(u: f32, v: f32, d: usize) -> [(usize, usize, f32); 4] {
    let px = (u * d as f32 - 0.5).clamp(0.0, d as f32 - 1.0);
    let py = (v * d as f32 - 0.5).clamp(0.0, d as f32 - 1.0);
    let (x0, y0) = (px as usize, py as usize);
    let (x1, y1) = ((x0 + 1).min(d - 1), (y0 + 1).min(d - 1));
    let (fx, fy) = (px - x0 as f32, py - y0 as f32);
    [
        (x0, y0, (1.0 - fx) * (1.0 - fy)),
        (x1, y0, fx * (1.0 - fy)),
        (x0, y1, (1.0 - fx) * fy),
        (x1, y1, fx * fy),
    ]
}

/// The two mips (and blend) latent `l` is sampled at for output lod `lod`.
#[inline(always)]
fn latent_lods(lod: f32, l: usize, mips: usize) -> (usize, usize, f32) {
    let top = (mips - 1) as f32;
    let lod = (lod - SCALE[l].trailing_zeros() as f32).clamp(0.0, top);
    let l0 = lod as usize;
    (l0, (l0 + 1).min(mips - 1), lod - l0 as f32)
}

// ---------------------------------------------------------------- MLP

#[derive(Clone)]
struct Layer {
    ni: usize,
    no: usize,
    /// `w[i * no + o]`
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Layer {
    fn init(ni: usize, no: usize, relu_normal: bool, rng: &mut Rng) -> Self {
        let mut w: Vec<f32> = (0..ni * no).map(|_| rng.normal()).collect();
        const ROWS: usize = 10_000;
        let mut sum = vec![0.0f64; no];
        let mut sq = vec![0.0f64; no];
        for _ in 0..ROWS {
            let x: Vec<f32> = (0..ni)
                .map(|_| {
                    if relu_normal {
                        rng.normal().max(0.0)
                    } else {
                        rng.uniform()
                    }
                })
                .collect();
            for o in 0..no {
                let y: f32 = (0..ni).map(|i| x[i] * w[i * no + o]).sum();
                sum[o] += f64::from(y);
                sq[o] += f64::from(y) * f64::from(y);
            }
        }
        let mut b = vec![0.0f32; no];
        for o in 0..no {
            let mean = sum[o] / ROWS as f64;
            let std = (sq[o] / ROWS as f64 - mean * mean).sqrt();
            for i in 0..ni {
                w[i * no + o] /= std as f32;
            }
            b[o] = (-mean / std) as f32;
        }
        Layer { ni, no, w, b }
    }

    #[inline(always)]
    fn forward(&self, x: &[Lane], y: &mut [Lane]) {
        for o in 0..self.no {
            y[o] = [self.b[o]; LANES];
        }
        for i in 0..self.ni {
            for o in 0..self.no {
                let w = self.w[i * self.no + o];
                for k in 0..LANES {
                    y[o][k] += w * x[i][k];
                }
            }
        }
    }

    /// Accumulates into `g` (weights then biases) and writes the input gradient.
    #[inline(always)]
    fn backward(&self, x: &[Lane], gy: &[Lane], g: &mut [f32], gx: &mut [Lane]) {
        let (gw, gb) = g.split_at_mut(self.ni * self.no);
        for o in 0..self.no {
            gb[o] += gy[o].iter().sum::<f32>();
        }
        for i in 0..self.ni {
            gx[i] = [0.0; LANES];
            for o in 0..self.no {
                let w = self.w[i * self.no + o];
                let mut acc = [0.0f32; LANES];
                for k in 0..LANES {
                    gx[i][k] += w * gy[o][k];
                    acc[k] = x[i][k] * gy[o][k];
                }
                gw[i * self.no + o] += acc.iter().sum::<f32>();
            }
        }
    }
}

#[derive(Clone)]
struct Net([Layer; 3]);

impl Net {
    fn init(rng: &mut Rng) -> Self {
        Net([
            Layer::init(IN, H, false, rng),
            Layer::init(H, H, true, rng),
            Layer::init(H, OUT, false, rng),
        ])
    }
    fn sizes(&self) -> [usize; 3] {
        std::array::from_fn(|l| self.0[l].w.len() + self.0[l].b.len())
    }
    fn forward(&self, x: &[Lane; IN]) -> [Lane; OUT] {
        let mut a = [[0.0; LANES]; H];
        let mut b = [[0.0; LANES]; H];
        let mut y = [[0.0; LANES]; OUT];
        self.0[0].forward(x, &mut a);
        silu(&mut a);
        self.0[1].forward(&a, &mut b);
        silu(&mut b);
        self.0[2].forward(&b, &mut y);
        y
    }
    /// L1 step for one lane batch: accumulates weight gradients, returns input gradients.
    fn train(
        &self,
        x: &[Lane; IN],
        target: &[Lane; OUT],
        scale: &[f32; OUT],
        g: &mut [Vec<f32>; 3],
    ) -> ([Lane; IN], f32) {
        let mut p0 = [[0.0; LANES]; H];
        let mut p1 = [[0.0; LANES]; H];
        let mut y = [[0.0; LANES]; OUT];
        self.0[0].forward(x, &mut p0);
        let mut a0 = p0;
        silu(&mut a0);
        self.0[1].forward(&a0, &mut p1);
        let mut a1 = p1;
        silu(&mut a1);
        self.0[2].forward(&a1, &mut y);
        let mut loss = 0.0;
        for o in 0..OUT {
            for k in 0..LANES {
                let d = y[o][k] - target[o][k];
                loss += d.abs() * scale[o];
                let sign = f32::from(u8::from(d > 0.0)) - f32::from(u8::from(d < 0.0));
                y[o][k] = sign * scale[o];
            }
        }
        let mut g1 = [[0.0; LANES]; H];
        let mut g0 = [[0.0; LANES]; H];
        let mut gx = [[0.0; LANES]; IN];
        self.0[2].backward(&a1, &y, &mut g[2], &mut g1);
        dsilu(&mut g1, &p1);
        self.0[1].backward(&a0, &g1, &mut g[1], &mut g0);
        dsilu(&mut g0, &p0);
        self.0[0].backward(x, &g0, &mut g[0], &mut gx);
        (gx, loss)
    }
}

#[inline(always)]
fn silu(v: &mut [Lane]) {
    for row in v {
        for x in row {
            *x *= sigmoid(*x);
        }
    }
}

#[inline(always)]
fn dsilu(g: &mut [Lane], pre: &[Lane]) {
    for (row, p) in g.iter_mut().zip(pre) {
        for k in 0..LANES {
            let s = sigmoid(p[k]);
            row[k] *= s + p[k] * s * (1.0 - s);
        }
    }
}

// ---------------------------------------------------------------- targets

struct Targets {
    mips: Vec<(usize, Vec<[f32; OUT]>)>,
    mean: [f32; OUT],
    std: [f32; OUT],
}

fn targets(planes: &[Vec<f32>], d: usize) -> Targets {
    let n = d * d;
    let mean: [f32; OUT] = std::array::from_fn(|c| {
        (planes[c].iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64) as f32
    });
    let std: [f32; OUT] = std::array::from_fn(|c| {
        if planes[c].iter().all(|&v| v == planes[c][0]) {
            return 0.0;
        }
        let m = f64::from(mean[c]);
        let ss: f64 = planes[c].iter().map(|&v| (f64::from(v) - m).powi(2)).sum();
        (ss / (n - 1) as f64).sqrt() as f32
    });
    let base: Vec<[f32; OUT]> = (0..n)
        .map(|i| {
            std::array::from_fn(|c| {
                if std[c] == 0.0 {
                    0.0
                } else {
                    (planes[c][i] - mean[c]) / std[c]
                }
            })
        })
        .collect();
    let mut mips = vec![(d, base)];
    while mips[mips.len() - 1].0 > 1 {
        let (pd, prev) = &mips[mips.len() - 1];
        let (pd, nd) = (*pd, *pd / 2);
        let next = (0..nd * nd)
            .map(|i| {
                let (x, y) = (i % nd * 2, i / nd * 2);
                std::array::from_fn(|c| {
                    0.25 * (prev[y * pd + x][c]
                        + prev[y * pd + x + 1][c]
                        + prev[(y + 1) * pd + x][c]
                        + prev[(y + 1) * pd + x + 1][c])
                })
            })
            .collect();
        mips.push((nd, next));
    }
    Targets { mips, mean, std }
}

impl Targets {
    fn sample(&self, u: f32, v: f32, lod: f32) -> [f32; OUT] {
        let top = self.mips.len() - 1;
        let l0 = (lod as usize).min(top);
        let f = lod - l0 as f32;
        let mut out = [0.0; OUT];
        for (l, wl) in [(l0, 1.0 - f), ((l0 + 1).min(top), f)] {
            let (d, data) = &self.mips[l];
            for (x, y, w) in taps(u, v, *d) {
                let t = &data[y * d + x];
                for c in 0..OUT {
                    out[c] += wl * w * t[c];
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------- training

#[derive(Clone, Copy, Default)]
struct Sample {
    u: f32,
    v: f32,
    lod: f32,
    grad: [f32; IN],
}

fn latent_input(latents: &[Vec<Mip>], u: f32, v: f32, lod: f32) -> [f32; IN] {
    let mut x = [0.0; IN];
    for (l, mips) in latents.iter().enumerate() {
        let (l0, l1, f) = latent_lods(lod, l, mips.len());
        for (lv, wl) in [(l0, 1.0 - f), (l1, f)] {
            if wl == 0.0 {
                continue;
            }
            let m = &mips[lv];
            for (tx, ty, w) in taps(u, v, m.d) {
                let t = m.texels[m.index(tx, ty)];
                for c in 0..3 {
                    x[l * 3 + c] += wl * w * t[c];
                }
            }
        }
    }
    x
}

fn scatter(mips: &mut [Mip], l: usize, samples: &[Sample]) {
    let count = mips.len();
    for s in samples {
        let (l0, l1, f) = latent_lods(s.lod, l, count);
        for (lv, wl) in [(l0, 1.0 - f), (l1, f)] {
            if wl == 0.0 {
                continue;
            }
            let m = &mut mips[lv];
            for (tx, ty, w) in taps(s.u, s.v, m.d) {
                let i = m.index(tx, ty);
                for c in 0..3 {
                    m.grad[i][c] += wl * w * s.grad[l * 3 + c];
                }
            }
        }
    }
}

fn train(t: &Targets, latents: &mut [Vec<Mip>], net: &mut Net, steps: u32, log: u32) {
    let q = Quant::new();
    let top = (t.mips.len() - 1) as f32;
    let sizes = net.sizes();
    let mut m: [Vec<f32>; 3] = std::array::from_fn(|l| vec![0.0; sizes[l]]);
    let mut v = m.clone();
    let (mut lr_mlp, mut lr_latent) = (0.01f32, 0.1f32);
    let mut samples = vec![Sample::default(); WINDOW * WINDOW];
    let started = Instant::now();
    for step in 0..steps {
        lr_mlp = 0.99995 * lr_mlp + 0.00005 * 0.001;
        lr_latent = 0.99995 * lr_latent + 0.00005 * 0.005;
        latents
            .iter_mut()
            .flatten()
            .for_each(|mip| decode_mip(mip, &q));

        let frozen: &[Vec<Mip>] = latents;
        let net_ref: &Net = net;
        // One chunk per window row keeps the gradient sum order, and so the run, deterministic.
        let rows: Vec<([Vec<f32>; 3], f32)> = samples
            .par_chunks_mut(WINDOW)
            .enumerate()
            .map(|(row, chunk)| {
                let mut g: [Vec<f32>; 3] = std::array::from_fn(|l| vec![0.0; sizes[l]]);
                let mut loss = 0.0;
                let mut rng = Rng((u64::from(step) << 32) ^ ((row as u64) << 16) ^ 0x5eed);
                for (b, batch) in chunk.chunks_mut(LANES).enumerate() {
                    let mut x = [[0.0; LANES]; IN];
                    let mut y = [[0.0; LANES]; OUT];
                    for (k, s) in batch.iter_mut().enumerate() {
                        s.u = ((b * LANES + k) as f32 + rng.uniform()) / WINDOW as f32;
                        s.v = (row as f32 + rng.uniform()) / WINDOW as f32;
                        s.lod = rng.uniform().powi(4) * top;
                        let input = latent_input(frozen, s.u, s.v, s.lod);
                        let target = t.sample(s.u, s.v, s.lod);
                        for i in 0..IN {
                            x[i][k] = input[i];
                        }
                        for o in 0..OUT {
                            y[o][k] = target[o];
                        }
                    }
                    let (gx, l) = net_ref.train(&x, &y, &t.std, &mut g);
                    loss += l;
                    for (k, s) in batch.iter_mut().enumerate() {
                        for i in 0..IN {
                            s.grad[i] = gx[i][k];
                        }
                    }
                }
                (g, loss)
            })
            .collect();

        latents
            .par_iter_mut()
            .enumerate()
            .for_each(|(l, mips)| scatter(mips, l, &samples));

        let c1 = 1.0 / (1.0 - 0.9f32.powi(step as i32 + 1));
        let c2 = 1.0 / (1.0 - 0.999f32.powi(step as i32 + 1));
        let adam = Adam { lr: lr_mlp, c1, c2 };
        for l in 0..3 {
            let layer = &mut net.0[l];
            let nw = layer.w.len();
            for i in 0..sizes[l] {
                let g: f32 = rows.iter().map(|r| r.0[l][i]).sum();
                let p = if i < nw {
                    &mut layer.w[i]
                } else {
                    &mut layer.b[i - nw]
                };
                adam.step(p, &mut m[l][i], &mut v[l][i], g);
            }
        }
        let adam = Adam {
            lr: lr_latent,
            c1,
            c2,
        };
        latents
            .iter_mut()
            .flatten()
            .for_each(|mip| update_mip(mip, &adam));

        if step % log == 0 || step + 1 == steps {
            let loss: f32 = rows.iter().map(|r| r.1).sum::<f32>() / (WINDOW * WINDOW * OUT) as f32;
            eprintln!(
                "step {step:>6}  L1 {loss:.5}  {:.1} s",
                started.elapsed().as_secs_f64()
            );
        }
    }
}

// ---------------------------------------------------------------- export and decode

/// The exact BC1 bytes of a mip, quantised as in training.
fn pack_bc1(m: &Mip, q: &Quant) -> Vec<u8> {
    let mut out = Vec::with_capacity(m.bw * m.bw * 8);
    for (sel, end) in m.sel.chunks(16).zip(m.end.chunks(6)) {
        let pack = |e: usize| -> u16 {
            let v: [u32; 3] = std::array::from_fn(|c| q.endpoint(end[e * 3 + c], c));
            ((v[0] << 11) | (v[1] << 5) | v[2]) as u16
        };
        let (mut c0, mut c1) = (pack(0), pack(1));
        let swap = c0 < c1;
        if swap {
            std::mem::swap(&mut c0, &mut c1);
        }
        let mut indices = 0u32;
        if c0 != c1 {
            for i in 0..16 {
                let s = q.selector(sel[i]);
                let s = if swap { 3 - s } else { s };
                indices |= [0u32, 2, 3, 1][s as usize] << (2 * i);
            }
        }
        out.extend_from_slice(&c0.to_le_bytes());
        out.extend_from_slice(&c1.to_le_bytes());
        out.extend_from_slice(&indices.to_le_bytes());
    }
    out
}

/// Integer-thirds BC1 decode (TSNC's decoder) or the repo's f32-thirds decoder.
fn unpack_bc1(m: &mut Mip, bytes: &[u8], integer: bool) {
    for (t, block) in m.texels.chunks_mut(16).zip(bytes.chunks(8)) {
        if !integer {
            t.copy_from_slice(&ntc_core::bc1::decode_block(block));
            continue;
        }
        let c: [u16; 2] =
            std::array::from_fn(|i| u16::from_le_bytes([block[i * 2], block[i * 2 + 1]]));
        let e: [[u32; 3]; 2] = std::array::from_fn(|i| {
            let v = u32::from(c[i]);
            [
                expand(v >> 11, 0),
                expand((v >> 5) & 63, 1),
                expand(v & 31, 2),
            ]
        });
        let indices = u32::from_le_bytes(block[4..8].try_into().expect("4 bytes"));
        for i in 0..16 {
            // Only c0 > c1 or all-zero indices are written, so 4-colour weights apply.
            let s = [0, 3, 1, 2][((indices >> (2 * i)) & 3) as usize];
            for k in 0..3 {
                t[i][k] = ((e[0][k] * (3 - s) + e[1][k] * s) / 3) as f32 / 255.0;
            }
        }
    }
}

/// Fold mean/std into the last layer and round every weight to fp16.
fn export_net(net: &Net, t: &Targets) -> Net {
    let mut out = net.clone();
    let last = &mut out.0[2];
    for o in 0..OUT {
        for i in 0..last.ni {
            last.w[i * OUT + o] *= t.std[o];
        }
        last.b[o] = last.b[o] * t.std[o] + t.mean[o];
    }
    for layer in &mut out.0 {
        for v in layer.w.iter_mut().chain(layer.b.iter_mut()) {
            *v = half::f16::from_f32(*v).to_f32();
        }
    }
    out
}

/// Mip-0 decode to unorm8 planes, then back to [0,1].
fn decode(latents: &[Vec<Mip>], net: &Net, d: usize) -> Vec<Vec<f32>> {
    let rows: Vec<Vec<[f32; OUT]>> = (0..d)
        .into_par_iter()
        .map(|y| {
            let mut row = vec![[0.0; OUT]; d];
            for (b, chunk) in row.chunks_mut(LANES).enumerate() {
                let mut x = [[0.0; LANES]; IN];
                for k in 0..chunk.len() {
                    let u = ((b * LANES + k) as f32 + 0.5) / d as f32;
                    let v = (y as f32 + 0.5) / d as f32;
                    let input = latent_input(latents, u, v, 0.0);
                    for i in 0..IN {
                        x[i][k] = input[i];
                    }
                }
                let out = net.forward(&x);
                for (k, texel) in chunk.iter_mut().enumerate() {
                    for o in 0..OUT {
                        texel[o] = (out[o][k].clamp(0.0, 1.0) * 255.0).round() / 255.0;
                    }
                }
            }
            row
        })
        .collect();
    (0..OUT)
        .map(|c| rows.iter().flatten().map(|t| t[c]).collect())
        .collect()
}

// ---------------------------------------------------------------- BC rows

/// Area-weighted downsample of one unorm8 plane from `s x s` to `d x d`.
fn area_resize(src: &[u8], s: usize, d: usize) -> Vec<u8> {
    let k = s as f64 / d as f64;
    let weights: Vec<Vec<(usize, f64)>> = (0..d)
        .map(|i| {
            let (a, b) = (i as f64 * k, (i + 1) as f64 * k);
            (a as usize..(b.ceil() as usize).min(s))
                .map(|j| (j, (b.min(j as f64 + 1.0) - a.max(j as f64)) / k))
                .collect()
        })
        .collect();
    (0..d * d)
        .map(|i| {
            let mut sum = 0.0;
            for &(y, wy) in &weights[i / d] {
                for &(x, wx) in &weights[i % d] {
                    sum += wy * wx * f64::from(src[y * s + x]);
                }
            }
            sum.round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// Bytes of one 8-byte-per-block chain.
fn chain_bytes(d: usize) -> u64 {
    (0..mip_chain_levels(d as u32, d as u32))
        .map(|l| {
            let b = (d >> l).max(1).div_ceil(4) as u64;
            b * b * 8
        })
        .sum()
}

struct Line {
    name: String,
    bytes: u64,
    psnr: f64,
    p99: f64,
}

fn score(name: String, bytes: u64, decoded: &[Vec<f32>], reference: &[Vec<f32>], d: usize) -> Line {
    let m = metrics(decoded, reference, d, d);
    Line {
        name,
        bytes,
        psnr: m.psnr,
        p99: m.normal_p99,
    }
}

// ---------------------------------------------------------------- main

fn main() -> Result<()> {
    let mut data = PathBuf::from("data");
    let mut material = "brick_wall_09".to_string();
    let mut steps = 10_000u32;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().context("flag needs a value")?;
        match flag.as_str() {
            "--data" => data = value.into(),
            "--material" => material = value,
            "--steps" => steps = value.parse()?,
            other => anyhow::bail!("unknown flag {other}"),
        }
    }

    let manifest = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/corpus-manifest.tsv"),
    )?;
    let specs = corpus::group_materials(&corpus::parse_manifest(&manifest)?);
    let spec = specs
        .iter()
        .find(|s| s.asset_id == material)
        .context("material not in the manifest")?;
    let (mat, _) = corpus::load_material(spec, &data.join("corpus"))?;
    let d = mat.width as usize;
    anyhow::ensure!(
        mat.width == mat.height && d.is_power_of_two(),
        "square power-of-two materials only"
    );
    let reference = to_f32(&mat.planes);
    let constant: Vec<bool> = mat
        .planes
        .iter()
        .map(|p| p.iter().all(|&v| v == p[0]))
        .collect();
    // Base colour is one BC1; every non-constant scalar channel is one BC4.
    let stripped = 1
        + (0..OUT)
            .filter(|&c| !(1..4).contains(&c) && !constant[c])
            .count() as u64;
    eprintln!(
        "{}: {d}x{d}, {} constant channels, {stripped} BC textures without them",
        mat.name,
        constant.iter().filter(|&&c| c).count()
    );

    // TSNC.
    let mut rng = Rng(1);
    let mut latents: Vec<Vec<Mip>> = SCALE
        .iter()
        .map(|&s| {
            let side = d / s;
            (0..mip_chain_levels(side as u32, side as u32))
                .map(|l| Mip::new((side >> l).max(1), &mut rng))
                .collect()
        })
        .collect();
    let mut net = Net::init(&mut rng);
    let t = targets(&reference, d);
    let started = Instant::now();
    train(&t, &mut latents, &mut net, steps, 250);
    let train_seconds = started.elapsed().as_secs_f64();

    let q = Quant::new();
    let exported = export_net(&net, &t);
    let packed: Vec<Vec<Vec<u8>>> = latents
        .iter()
        .map(|mips| mips.iter().map(|m| pack_bc1(m, &q)).collect())
        .collect();
    let latent_bytes: u64 = packed.iter().flatten().map(|b| b.len() as u64).sum();
    let mlp_bytes = 2 * exported.sizes().iter().sum::<usize>() as u64;
    let ntc_bytes = latent_bytes + mlp_bytes;

    let mut lines = Vec::new();
    for (integer, name) in [
        (true, "TSNC High, integer-thirds BC1"),
        (false, "TSNC High, f32-thirds BC1"),
    ] {
        for (mips, bytes) in latents.iter_mut().zip(&packed) {
            for (mip, b) in mips.iter_mut().zip(bytes) {
                unpack_bc1(mip, b, integer);
            }
        }
        let out = decode(&latents, &exported, d);
        lines.push(score(name.into(), ntc_bytes, &out, &reference, d));
    }

    // BC: the bakeoff's encoder. `side` below full resolution is area-downsampled from the
    // source and bilinearly upsampled back before scoring.
    let fits = |side: usize| stripped * chain_bytes(side) <= ntc_bytes;
    let under = (1..=d / 4)
        .rev()
        .map(|k| k * 4)
        .find(|&s| fits(s))
        .context("budget too small")?;
    let over = (under + 4).min(d);
    let mut sides = vec![d, d / 2, over, under, d / 4];
    sides.sort_unstable_by(|a, b| b.cmp(a));
    sides.dedup();
    for side in sides {
        let planes: Vec<Vec<u8>> = if side == d {
            mat.planes.clone()
        } else {
            mat.planes
                .par_iter()
                .map(|p| area_resize(p, d, side))
                .collect()
        };
        let levels = mip_chain_levels(side as u32, side as u32);
        let bc = encode_planes_chain(
            &planes,
            side as u32,
            side as u32,
            levels,
            rgbcx::Quality::Balanced,
        )?;
        let decoded = if side == d {
            to_f32(&bc.decoded)
        } else {
            upsample_f32(&bc.decoded, side as u32, side as u32, d as u32, d as u32)
        };
        let line = score(String::new(), 0, &decoded, &reference, d);
        for (layout, bytes) in [
            ("bakeoff layout", bc.bytes),
            ("constants dropped", stripped * chain_bytes(side)),
        ] {
            lines.push(Line {
                name: format!("BC1/BC4 {side}^2, {layout}"),
                bytes,
                psnr: line.psnr,
                p99: line.p99,
            });
        }
    }

    // Stronger BC layout, reported beside the bar: normal x/y at full resolution (BC5), z
    // rebuilt in the shader, every other stored texture at the largest side that still fits.
    let others = stripped - 3;
    let side = (1..=d / 4)
        .rev()
        .map(|k| k * 4)
        .find(|&s| 2 * chain_bytes(d) + others * chain_bytes(s) <= ntc_bytes);
    if let Some(side) = side {
        let encode = |planes: &[Vec<u8>], s: usize| {
            encode_planes_chain(
                planes,
                s as u32,
                s as u32,
                mip_chain_levels(s as u32, s as u32),
                rgbcx::Quality::Balanced,
            )
        };
        let small: Vec<Vec<u8>> = mat
            .planes
            .par_iter()
            .map(|p| area_resize(p, d, side))
            .collect();
        let bc = encode(&small, side)?;
        let mut out = upsample_f32(&bc.decoded, side as u32, side as u32, d as u32, d as u32);
        let full = to_f32(&encode(&mat.planes, d)?.decoded);
        out[8].clone_from(&full[8]);
        out[9].clone_from(&full[9]);
        for i in 0..d * d {
            let (x, y) = (2.0 * out[8][i] - 1.0, 2.0 * out[9][i] - 1.0);
            out[10][i] = 0.5 * (1.0 - x * x - y * y).max(0.0).sqrt() + 0.5;
        }
        lines.push(score(
            format!("BC5 normal {d}^2 (z rebuilt) + rest {side}^2"),
            2 * chain_bytes(d) + others * chain_bytes(side),
            &out,
            &reference,
            d,
        ));
    }

    println!(
        "material {} | {d}x{d} | {steps} steps | train {train_seconds:.0} s | latents {} B + MLP {} B",
        mat.name,
        commas(latent_bytes),
        commas(mlp_bytes)
    );
    println!("| representation | bytes | PSNR (dB) | normal p99 (deg) |");
    println!("|---|---:|---:|---:|");
    lines.sort_by_key(|a| std::cmp::Reverse(a.bytes));
    for l in lines {
        println!(
            "| {} | {} | {:.3} | {:.2} |",
            l.name,
            commas(l.bytes),
            l.psnr,
            l.p99
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exported BC1 bytes decode to exactly what the trainer saw.
    #[test]
    fn packed_blocks_match_training_decode() {
        let q = Quant::new();
        let mut m = Mip::new(64, &mut Rng(7));
        decode_mip(&mut m, &q);
        let trained = m.texels.clone();
        let bytes = pack_bc1(&m, &q);
        unpack_bc1(&mut m, &bytes, true);
        assert_eq!(trained, m.texels);
    }

    /// Weight and input gradients of the L1 step against finite differences.
    #[test]
    fn mlp_gradients_match_finite_differences() {
        let mut rng = Rng(3);
        let net = Net::init(&mut rng);
        let x: [Lane; IN] = std::array::from_fn(|_| std::array::from_fn(|_| rng.uniform()));
        let target: [Lane; OUT] = std::array::from_fn(|_| [50.0; LANES]);
        let scale = [0.5; OUT];
        let mut g = std::array::from_fn(|l| vec![0.0; net.sizes()[l]]);
        let (gx, _) = net.train(&x, &target, &scale, &mut g);
        let loss = |net: &Net, x: &[Lane; IN]| -> f64 {
            let y = net.forward(x);
            y.iter()
                .zip(&target)
                .flat_map(|(a, b)| a.iter().zip(b))
                .map(|(a, b)| 0.5 * f64::from((a - b).abs()))
                .sum()
        };
        let eps = 1e-2f32;
        let close = |analytic: f32, plus: f64, minus: f64| {
            let numeric = ((plus - minus) / f64::from(2.0 * eps)) as f32;
            assert!(
                (analytic - numeric).abs() < 0.02 * numeric.abs() + 0.05,
                "analytic {analytic} numeric {numeric}"
            );
        };
        for l in 0..3 {
            for i in [0, 7, 33] {
                let mut p = net.clone();
                p.0[l].w[i] += eps;
                let mut m = net.clone();
                m.0[l].w[i] -= eps;
                close(g[l][i], loss(&p, &x), loss(&m, &x));
            }
        }
        for i in [0, 5, 11] {
            let (mut p, mut m) = (x, x);
            p[i][2] += eps;
            m[i][2] -= eps;
            close(gx[i][2], loss(&net, &p), loss(&net, &m));
        }
    }
}
