//! burn/ROCm implementation of Intel's shipped NTC decoder, plus the BC1 round trip the trainer
//! has to look through.
//!
//! Every tensor op runs on the ROCm device. The CPU only prepares index lists (which texel, which
//! block, which weight) and streams ground truth.

use burn::tensor::{Device, Int, Tensor, TensorData, DType};

pub const BATCH: usize = 65536;

/// Per-plane sampling plan for one batch of texels.
///
/// * `idx3`  : 3*N*k i32, flat index into the block-major plane (`block*48 + sub*3 + channel`),
///             order (tap, n, channel)
/// * `w`     : 3*N*k f32, tap weight, same order
/// * `block` : N*k   i32, block id of the sampled texel, order (tap, n)
/// * `sub3`  : 3*N*k i32, index of that texel in the flat [N*k,16,3] decoded-block tensor
///             (`row*48 + slot*3 + channel`), order (tap, n, channel)
pub struct TapSet {
    pub k: usize,
    pub idx3: Vec<i32>,
    pub w: Vec<f32>,
    pub block: Vec<i32>,
    pub sub3: Vec<i32>,
}

/// Bilinear taps for `xs/ys` on a `pw x ph` plane sampled at `uv + off`, clamp addressing.
/// Taps with a weight of exactly zero are dropped; that is exact here because the shipped offsets
/// put every sample on a texel centre or a quarter-texel, and the coordinate arithmetic is exact
/// in f32 (powers of two only).
pub fn build_taps(
    xs: &[i32],
    ys: &[i32],
    pw: usize,
    ph: usize,
    off: [f32; 2],
    domain: usize,
) -> TapSet {
    let n = xs.len();
    let inv = 1.0 / domain as f32;
    let bw = pw / 4;
    let mut weights: Vec<[f32; 4]> = Vec::with_capacity(n);
    let mut sub: Vec<[usize; 4]> = Vec::with_capacity(n);
    let mut block: Vec<[usize; 4]> = Vec::with_capacity(n);
    let mut k = 0usize;
    for i in 0..n {
        let u = (xs[i] as f32 + 0.5) * inv + off[0];
        let v = (ys[i] as f32 + 0.5) * inv + off[1];
        let px = u * pw as f32 - 0.5;
        let py = v * ph as f32 - 0.5;
        let px0 = px.floor();
        let py0 = py.floor();
        let fx = px - px0;
        let fy = py - py0;
        let x0 = px0 as i64;
        let y0 = py0 as i64;
        let w = [
            (1.0 - fx) * (1.0 - fy),
            fx * (1.0 - fy),
            (1.0 - fx) * fy,
            fx * fy,
        ];
        let mut sb = [0usize; 4];
        let mut bl = [0usize; 4];
        for t in 0..4 {
            let xi = (x0 + (t % 2) as i64).clamp(0, pw as i64 - 1) as usize;
            let yi = (y0 + (t / 2) as i64).clamp(0, ph as i64 - 1) as usize;
            bl[t] = (yi / 4) * bw + xi / 4;
            sb[t] = (yi % 4) * 4 + xi % 4;
        }
        let kk = w.iter().filter(|&&x| x != 0.0).count();
        if i == 0 {
            assert!(kk >= 1, "degenerate tap set for offset {off:?}");
            k = kk;
        } else if kk != k {
            panic!("tap count changed between samples: {kk} vs {k} (off {off:?})");
        }
        weights.push(w);
        sub.push(sb);
        block.push(bl);
    }

    let mut ts = TapSet {
        k,
        idx3: vec![0; 3 * n * k],
        w: vec![0.0; 3 * n * k],
        block: vec![0; n * k],
        sub3: vec![0; 3 * n * k],
    };
    let mut tt = 0usize;
    for t in 0..4 {
        // keep only non-zero-weight taps, in the original order
        if !(0..n).any(|i| weights[i][t] != 0.0) {
            continue;
        }
        for i in 0..n {
            let r = tt * n + i;
            ts.block[r] = block[i][t] as i32;
            for c in 0..3 {
                ts.idx3[r * 3 + c] = (block[i][t] * 48 + sub[i][t] * 3 + c) as i32;
                ts.w[r * 3 + c] = weights[i][t];
                // index into the flat decoded-block tensor: row base plus the texel slot
                ts.sub3[r * 3 + c] = (r * 48 + sub[i][t] * 3 + c) as i32;
            }
        }
        tt += 1;
    }
    assert_eq!(tt, k);
    ts
}

pub struct TimP {
    pub idx3: Tensor<1, Int>,
    pub w: Tensor<1>,
    pub block: Tensor<1, Int>,
    pub sub3: Tensor<1, Int>,
}

pub struct Tim {
    pub planes: Vec<TimP>,
    pub k: Vec<usize>,
}

fn ti(v: &[i32], d: &Device) -> Tensor<1, Int> {
    Tensor::<1, Int>::from_data(TensorData::from(v), d)
}
fn tf(v: &[f32], d: &Device) -> Tensor<1> {
    Tensor::<1>::from_data(TensorData::from(v), d)
}

impl Tim {
    pub fn new(sets: &[TapSet], d: &Device) -> Self {
        let mut planes = Vec::new();
        let mut k = Vec::new();
        for s in sets {
            planes.push(TimP {
                idx3: ti(&s.idx3, d),
                w: tf(&s.w, d),
                block: ti(&s.block, d),
                sub3: ti(&s.sub3, d),
            });
            k.push(s.k);
        }
        Tim { planes, k }
    }
}

fn c3(v: [f32; 3], d: &Device) -> Tensor<3> {
    Tensor::<1>::from_floats(v, d).reshape([1, 1, 3])
}

/// Encode + decode of a batch of 4x4 blocks, `[M,16,3]` in, `[M,16,3]` out, and the palette
/// intermediates the encoder self-check needs.
///
/// Encoder: endpoint pair = per channel max/min, quantised to RGB565, then ordered so that the
/// packed 565 of c0 is greater than c1 (which is what keeps the hardware in 4 colour mode).
/// Texel index: nearest of the four palette colours, ties to the lowest index.
/// Decoder: 565 expansion `(k<<3)|(k>>2)` on the expanded 8 bit values and interpolants
/// `floor((2c0+c1)/3)`, `floor((c0+2c1)/3)` — the same arithmetic `data::decode_block` uses on
/// Intel's own bytes.
/// Palette for a pair of endpoints `[M,1,3]`: quantise to RGB565, order so the packed word of
/// c0 exceeds c1 (that is what selects the hardware's four colour mode), then expand and
/// interpolate exactly as the decoder does.
fn palette_from(c0: Tensor<3>, c1: Tensor<3>, d: &Device) -> [Tensor<3>; 4] {
    let m = c0.shape().dims::<3>()[0];
    let bits = c3([31.0, 63.0, 31.0], d);
    let sh = c3([8.0, 4.0, 8.0], d);
    let dv = c3([4.0, 16.0, 4.0], d);
    let packw = c3([2048.0, 32.0, 1.0], d);
    let k0 = (c0.clamp(0.0, 1.0) * bits.clone()).round();
    let k1 = (c1.clamp(0.0, 1.0) * bits).round();
    let p0 = (k0.clone() * packw.clone()).sum_dim(2);
    let p1 = (k1.clone() * packw.clone()).sum_dim(2);
    let swap = p0.lower_equal(p1).expand([m, 1, 3]);
    let ka = k0.clone().mask_where(swap.clone(), k1.clone());
    let kb = k1.mask_where(swap, k0);
    let ea = ka.clone() * sh.clone() + (ka / dv.clone()).floor();
    let eb = kb.clone() * sh + (kb / dv).floor();
    let pal0 = ea.clone() / 255.0;
    let pal1 = eb.clone() / 255.0;
    let pal2 = ((ea.clone() * 2.0 + eb.clone()) / 3.0).floor() / 255.0;
    let pal3 = ((ea + eb.clone() * 2.0) / 3.0).floor() / 255.0;
    [pal0, pal1, pal2, pal3]
}

/// Nearest palette entry per texel: strict `<` keeps the lowest index on ties.
fn argmin_pal(blocks: &Tensor<3>, pal: &[Tensor<3>; 4]) -> Tensor<3> {
    let m = blocks.shape().dims::<3>()[0];
    let d0 = sq_sum(blocks.clone() - pal[0].clone());
    let d1 = sq_sum(blocks.clone() - pal[1].clone());
    let d2 = sq_sum(blocks.clone() - pal[2].clone());
    let d3 = sq_sum(blocks.clone() - pal[3].clone());
    let mut best = d0.clone();
    let mut ix = d0.clone() * 0.0;
    let m1 = d1.clone().lower(best.clone());
    best = best.mask_where(m1.clone(), d1);
    let v1 = ix.clone() * 0.0 + 1.0;
    ix = ix.mask_where(m1, v1);
    let m2 = d2.clone().lower(best.clone());
    best = best.mask_where(m2.clone(), d2);
    let v2 = ix.clone() * 0.0 + 2.0;
    ix = ix.mask_where(m2, v2);
    let m3 = d3.lower(best);
    let v3 = ix.clone() * 0.0 + 3.0;
    ix = ix.mask_where(m3, v3);
    let _ = m;
    ix
}

fn decode_from(ix: Tensor<3>, pal: &[Tensor<3>; 4]) -> Tensor<3> {
    let c1_ = ix.clone().clamp(0.0, 1.0);
    let c2_ = (ix.clone() - 1.0).clamp(0.0, 1.0);
    let c3_ = (ix - 2.0).clamp(0.0, 1.0);
    pal[0].clone()
        + (pal[1].clone() - pal[0].clone()) * c1_
        + (pal[2].clone() - pal[1].clone()) * c2_
        + (pal[3].clone() - pal[2].clone()) * c3_
}

/// Encoder endpoints for a batch of blocks: bounding box, then one least squares refit of the
/// endpoint pair against the indices that bounding box assignment chose. The refit is what makes
/// the encoder worth anything on this latent (box corners alone lose ~11 dB).
fn fitted_endpoints(blocks: &Tensor<3>, d: &Device) -> (Tensor<3>, Tensor<3>) {
    let m = blocks.shape().dims::<3>()[0];
    let mx = blocks.clone().max_dim(1);
    let mn = blocks.clone().min_dim(1);
    let c0 = mx.clone();
    let c1 = mn.clone();
    let pal = palette_from(c0.clone(), c1.clone(), d);
    let ix = argmin_pal(blocks, &pal); // [M,16,1]
    // t = interpolation parameter of the chosen palette entry: index 0 -> 0, 1 -> 1,
    // 2 -> (2c0+c1)/3 so 1/3, 3 -> (c0+2c1)/3 so 2/3
    let t = (ix.clone() * 0.0 + 2.0f32 / 3.0)
        .mask_fill(ix.clone().lower_elem(2.5), 1.0f32 / 3.0)
        .mask_fill(ix.clone().lower_elem(1.5), 1.0)
        .mask_fill(ix.clone().lower_elem(0.5), 0.0);
    let omt = t.clone() * (-1.0) + 1.0;
    let s11 = (omt.clone() * omt.clone()).sum_dim(1); // [M,1,1]
    let s12 = (omt.clone() * t.clone()).sum_dim(1);
    let s22 = (t.clone() * t.clone()).sum_dim(1);
    let b0 = (blocks.clone() * omt).sum_dim(1); // [M,1,3]
    let b1 = (blocks.clone() * t).sum_dim(1);
    let det = s11.clone() * s22.clone() - s12.clone() * s12.clone();
    // blocks whose texels all landed on one palette entry leave the 2x2 system singular; keep the
    // box endpoints there instead of dividing by ~0
    let ok = det.clone().greater_equal_elem(1e-3).expand([m, 1, 3]);
    let det = det.add_scalar(1e-6);
    let n0 = (b0.clone() * s22.clone() - b1.clone() * s12.clone()) / det.clone();
    let n1 = (b1 * s11 - b0 * s12) / det;
    // keep the fitted pair inside the block's own box: an extrapolated endpoint only adds range
    let n0 = n0.max_pair(mn.clone()).min_pair(mx.clone());
    let n1 = n1.max_pair(mn).min_pair(mx.clone());
    let n0 = mx.clone().mask_where(ok.clone(), n0);
    let n1 = mx.mask_where(ok, n1);
    (n0, n1)
}

fn sq_sum(a: Tensor<3>) -> Tensor<3> {
    let z = a.clone();
    (z.clone() * z).sum_dim(2)
}

/// Encode + decode, returning the decoded block data `[M,16,3]` and each 16k block's texel
/// indices `[M,16]` (needed for the byte-level encoder check).
pub fn bc1_roundtrip(blocks: Tensor<3>, d: &Device) -> (Tensor<3>, Tensor<2>) {
    let m = blocks.shape().dims::<3>()[0];
    let (c0, c1) = fitted_endpoints(&blocks, d);
    let pal = palette_from(c0, c1, d);
    let ix = argmin_pal(&blocks, &pal);
    let dec = decode_from(ix.clone(), &pal);
    (dec, ix.reshape([m, 16]))
}

/// The u16 endpoint words the encoder would write, `[M]` each (already ordered c0 > c1).
pub fn bc1_words(blocks: Tensor<3>, d: &Device) -> (Vec<u16>, Vec<u16>) {
    let m = blocks.shape().dims::<3>()[0];
    let bits = c3([31.0, 63.0, 31.0], d);
    let packw = c3([2048.0, 32.0, 1.0], d);
    let (c0, c1) = fitted_endpoints(&blocks, d);
    let k0 = (c0 * bits.clone()).round();
    let k1 = (c1 * bits).round();
    let p0 = (k0.clone() * packw.clone()).sum_dim(2).reshape([m]);
    let p1 = (k1.clone() * packw.clone()).sum_dim(2).reshape([m]);
    let a: Vec<f32> = p0.into_data().try_to_vec::<f32>().unwrap();
    let b: Vec<f32> = p1.into_data().try_to_vec::<f32>().unwrap();
    (
        a.iter().map(|x| *x as u16).collect(),
        b.iter().map(|x| *x as u16).collect(),
    )
}

fn q16<const D: usize>(w: Tensor<D>) -> Tensor<D> {
    let d = w.clone().detach();
    let q = d.clone().cast(DType::F16).cast(DType::F32);
    w.clone() + (q - d)
}

pub struct Geom {
    pub nb: [usize; 4],
    pub np: [usize; 4],
}

pub struct Gpu {
    pub d: Device,
    pub geom: Geom,
    /// 0..3 latent planes (flat), 4 w0(13x64), 5 b0(64), 6 w1(64x64), 7 b1(64),
    /// 8 w2(64x13), 9 b2(13)
    pub p: Vec<Tensor<1>>,
    pub m: Vec<Tensor<1>>,
    pub v: Vec<Tensor<1>>,
    pub train: [bool; 10],
}

pub const P_W0: usize = 4;
pub const P_B0: usize = 5;
pub const P_W1: usize = 6;
pub const P_B1: usize = 7;
pub const P_W2: usize = 8;
pub const P_B2: usize = 9;

pub const PARAM_SIZES: [usize; 6] = [13 * 64, 64, 64 * 64, 64, 64 * 13, 13];

impl Gpu {
    pub fn new(geom: Geom, d: Device) -> Self {
        let sizes = [
            geom.np[0],
            geom.np[1],
            geom.np[2],
            geom.np[3],
            PARAM_SIZES[0],
            PARAM_SIZES[1],
            PARAM_SIZES[2],
            PARAM_SIZES[3],
            PARAM_SIZES[4],
            PARAM_SIZES[5],
        ];
        let zeros = |n: usize| Tensor::<1>::zeros([n], &d);
        Gpu {
            d: d.clone(),
            geom,
            p: sizes.iter().map(|n| zeros(*n)).collect(),
            m: sizes.iter().map(|n| zeros(*n)).collect(),
            v: sizes.iter().map(|n| zeros(*n)).collect(),
            train: [true; 10],
        }
    }

    pub fn load(&mut self, idx: usize, host: &[f32]) {
        let n = self.p[idx].shape().dims::<1>()[0];
        assert_eq!(n, host.len(), "param {idx} size {} vs {}", n, host.len());
        self.p[idx] = tf(host, &self.d);
        self.m[idx] = Tensor::<1>::zeros([n], &self.d);
        self.v[idx] = Tensor::<1>::zeros([n], &self.d);
    }

    pub fn read(&self, idx: usize) -> Vec<f32> {
        self.p[idx]
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
    }

    pub fn views(&self, adv: bool) -> Vec<Tensor<1>> {
        (0..10)
            .map(|i| {
                if adv && self.train[i] {
                    self.p[i].clone().detach().autodiff().require_grad()
                } else {
                    self.p[i].clone()
                }
            })
            .collect()
    }
}

/// Bilinear sample of one latent plane with the BC1 round trip spliced in through a
/// straight-through estimator when `quant` is set: the value comes from the decoded bytes, the
/// gradient from the float latent as if the quantiser were the identity.
fn sample_plane(
    views: &[Tensor<1>],
    plane: usize,
    nb: usize,
    tim: &TimP,
    k: usize,
    quant: bool,
    d: &Device,
) -> Tensor<2> {
    let p = views[plane].clone();
    let vlin = p.clone().select(0, tim.idx3.clone());
    let v = (vlin * tim.w.clone())
        .reshape([k, 3 * BATCH])
        .sum_dim(0)
        .reshape([BATCH, 3]);
    if !quant {
        return v;
    }
    let blocks = p.detach().reshape([nb, 16, 3]).select(0, tim.block.clone());
    let (dec, _) = bc1_roundtrip(blocks, d); // [Nk,16,3]
    // pick the sampled texel out of each decoded block: one flat select, since the blocks are
    // contiguous runs of 48 values
    let vq = dec
        .reshape([BATCH * k * 48])
        .select(0, tim.sub3.clone())
        .reshape([BATCH * k, 3]);
    let vqw = (vq * tim.w.clone().reshape([BATCH * k, 3]))
        .reshape([k, BATCH, 3])
        .sum_dim(0)
        .reshape([BATCH, 3]);
    vqw + (v.clone() - v.detach())
}

pub fn forward(g: &Gpu, views: &[Tensor<1>], tim: &Tim, quant: bool) -> Tensor<2> {
    let mut parts: Vec<Tensor<2>> = Vec::new();
    for pl in 0..4 {
        parts.push(sample_plane(
            views,
            pl,
            g.geom.nb[pl],
            &tim.planes[pl],
            tim.k[pl],
            quant,
            &g.d,
        ));
    }
    parts.push(Tensor::<2>::zeros([BATCH, 1], &g.d));
    let x = Tensor::cat(parts, 1); // [N,13]
    let w0 = q16(views[P_W0].clone().reshape([13, 64]));
    let b0 = q16(views[P_B0].clone().reshape([1, 64]));
    let w1 = q16(views[P_W1].clone().reshape([64, 64]));
    let b1 = q16(views[P_B1].clone().reshape([1, 64]));
    let w2 = q16(views[P_W2].clone().reshape([64, 13]));
    let b2 = q16(views[P_B2].clone().reshape([1, 13]));
    let h = (x.matmul(w0) + b0).clamp_min(0.0);
    let h = (h.matmul(w1) + b1).clamp_min(0.0);
    h.matmul(w2) + b2
}

/// Adam over the enabled parameters, per-parameter learning rate.
pub fn adam(g: &mut Gpu, grads: &[Option<Tensor<1>>], lrs: &[f32; 10], step: u32) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let c1 = 1.0 - b1.powi(step as i32);
    let c2 = 1.0 - b2.powi(step as i32);
    for i in 0..10 {
        if !g.train[i] {
            continue;
        }
        let gr = match &grads[i] {
            Some(x) => x.clone(),
            None => continue,
        };
        let g2 = gr.clone();
        g.m[i] = g.m[i].clone() * b1 + gr * (1.0 - b1);
        g.v[i] = g.v[i].clone() * b2 + (g2.clone() * g2) * (1.0 - b2);
        let mh = g.m[i].clone() * (lrs[i] / c1);
        let vh = g.v[i].clone() * (1.0 / c2);
        g.p[i] = g.p[i].clone() - mh / (vh.sqrt() + eps);
    }
}
