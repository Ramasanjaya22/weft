//! Straight f32 CPU implementation of the shader's decode, used as the parity reference.
//!
//! This is deliberately written from `shader_lib/inference_utils.hlsl` and
//! `GBuffer/Textures/Inference.compute`, not from the GPU code: bilinear sample of each latent
//! plane at `uv + planeOffset` with clamp addressing, lanes 0..11 from the four planes in the
//! shader's order, lane 12 = `compute_lod(...)` (0 for a mip 0 point sample), then
//! 13 -> 64 -> 64 -> 13 with ReLU between the first two layers.

use crate::data::{Mlp, Plane};
use std::thread;

pub struct CpuPlane {
    pub w: usize,
    pub h: usize,
    pub uv: [f32; 2],
    pub rgb: Vec<f32>,
}

impl CpuPlane {
    pub fn from(p: &Plane) -> Self {
        CpuPlane { w: p.w, h: p.h, uv: p.uv, rgb: p.rgb.clone() }
    }
    /// SampleGrad at a mip 0 point sample: uv + offset, linear filter, clamp addressing.
    #[inline]
    pub fn sample(&self, u: f32, v: f32, out: &mut [f32; 3]) {
        let x = u * self.w as f32 - 0.5;
        let y = v * self.h as f32 - 0.5;
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let xi0 = (x0 as i64).clamp(0, self.w as i64 - 1) as usize;
        let xi1 = (x0 as i64 + 1).clamp(0, self.w as i64 - 1) as usize;
        let yi0 = (y0 as i64).clamp(0, self.h as i64 - 1) as usize;
        let yi1 = (y0 as i64 + 1).clamp(0, self.h as i64 - 1) as usize;
        for c in 0..3 {
            let a = self.rgb[(yi0 * self.w + xi0) * 3 + c];
            let b = self.rgb[(yi0 * self.w + xi1) * 3 + c];
            let cc = self.rgb[(yi1 * self.w + xi0) * 3 + c];
            let d = self.rgb[(yi1 * self.w + xi1) * 3 + c];
            out[c] = (a + (b - a) * fx) + ((cc + (d - cc) * fx) - (a + (b - a) * fx)) * fy;
        }
    }
}

pub struct RefMlp {
    pub w: [Vec<f32>; 3],
    pub b: [Vec<f32>; 3],
    pub dims: [(usize, usize); 3],
}

/// Round every weight through fp16, because the shipped runtime uploads the fp16 buffers that
/// `FP32toFP16.compute` produces.
pub fn ref_mlp(m: &Mlp) -> RefMlp {
    let r = |v: &Vec<f32>| -> Vec<f32> {
        v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect()
    };
    RefMlp {
        w: [r(&m.w[0]), r(&m.w[1]), r(&m.w[2])],
        b: [r(&m.b[0]), r(&m.b[1]), r(&m.b[2])],
        dims: m.dims,
    }
}

impl RefMlp {
    #[inline]
    pub fn forward(&self, x: &mut [f32; 13], tmp: &mut [[f32; 64]; 2]) {
        // layer 0: 13 -> 64
        for o in 0..64 {
            let mut acc = self.b[0][o];
            for i in 0..13 {
                acc += x[i] * self.w[0][i * 64 + o];
            }
            tmp[0][o] = if acc > 0.0 { acc } else { 0.0 };
        }
        for o in 0..64 {
            let mut acc = self.b[1][o];
            for i in 0..64 {
                acc += tmp[0][i] * self.w[1][i * 64 + o];
            }
            tmp[1][o] = if acc > 0.0 { acc } else { 0.0 };
        }
        for o in 0..13 {
            let mut acc = self.b[2][o];
            for i in 0..64 {
                acc += tmp[1][i] * self.w[2][i * 13 + o];
            }
            x[o] = acc;
        }
    }
}

pub fn decode_ref(planes: &[CpuPlane; 4], mlp: &RefMlp, xs: &[u32], ys: &[u32]) -> Vec<f32> {
    let n = xs.len();
    let mut out = vec![0.0f32; n * 13];
    let inv = 1.0 / 4096.0f32;
    let mut tmp = [[0.0f32; 64]; 2];
    for i in 0..n {
        let u = (xs[i] as f32 + 0.5) * inv;
        let v = (ys[i] as f32 + 0.5) * inv;
        let mut lanes = [0.0f32; 13];
        let mut s = [0.0f32; 3];
        for p in 0..4 {
            planes[p].sample(u + planes[p].uv[0], v + planes[p].uv[1], &mut s);
            lanes[p * 3] = s[0];
            lanes[p * 3 + 1] = s[1];
            lanes[p * 3 + 2] = s[2];
        }
        lanes[12] = 0.0; // compute_lod == 0 at mip 0 (see report)
        mlp.forward(&mut lanes, &mut tmp);
        out[i * 13..i * 13 + 13].copy_from_slice(&lanes);
    }
    out
}

/// Full mip 0 decode, parallel over rows; returns `[sse; 13]` against the ground truth lanes.
pub fn psnr_sse(
    planes: &[CpuPlane; 4],
    mlp: &RefMlp,
    gt: &crate::data::GtSet,
    threads: usize,
) -> [f64; 13] {
    let w = 4096usize;
    let h = 4096usize;
    let band = (h + threads - 1) / threads;
    let mut res = [0.0f64; 13];
    thread::scope(|sc| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let y0 = t * band;
            let y1 = ((t + 1) * band).min(h);
            let planes = planes;
            let mlp = mlp;
            handles.push(sc.spawn(move || {
                let mut sse = [0.0f64; 13];
                let mut tmp = [[0.0f32; 64]; 2];
                let inv = 1.0 / 4096.0f32;
                let mut s = [0.0f32; 3];
                let mut lanes = [0.0f32; 13];
                let mut g = [0.0f32; 13];
                for y in y0..y1 {
                    for x in 0..w {
                        let u = (x as f32 + 0.5) * inv;
                        let v = (y as f32 + 0.5) * inv;
                        for p in 0..4 {
                            planes[p].sample(u + planes[p].uv[0], v + planes[p].uv[1], &mut s);
                            lanes[p * 3] = s[0];
                            lanes[p * 3 + 1] = s[1];
                            lanes[p * 3 + 2] = s[2];
                        }
                        lanes[12] = 0.0;
                        mlp.forward(&mut lanes, &mut tmp);
                        gt.lanes(x, y, &mut g);
                        for l in 0..13 {
                            let d = (lanes[l] - g[l]) as f64;
                            sse[l] += d * d;
                        }
                    }
                }
                sse
            }));
        }
        for hd in handles {
            let sse = hd.join().unwrap();
            for l in 0..13 {
                res[l] += sse[l];
            }
        }
    });
    res
}
