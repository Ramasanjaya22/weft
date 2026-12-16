//! The 3-hidden-layer MLP: fp32 master weights with an fp16 copy used by every
//! forward and backward pass (straight through), so the reported quality is
//! the fp16-weight quality.

use half::f16;

use crate::grid::{SplitMix64, Weights};

/// Widest layer: 64 hidden, and the endpoint head emits 24 values.
pub const MAX_DIM: usize = 96;
pub const MAX_LAYERS: usize = 4;

pub struct Mlp {
    /// Layer widths, input first, output last.
    pub sizes: Vec<usize>,
    /// `w[l][o * in + i]`, `[out][in]` so a forward pass walks rows.
    pub w: Vec<Vec<f32>>,
    pub b: Vec<Vec<f32>>,
    /// fp16-rounded copies of `w`/`b`.
    pub wq: Vec<Vec<f32>>,
    pub bq: Vec<Vec<f32>>,
    pub mw: Vec<Vec<f32>>,
    pub vw: Vec<Vec<f32>>,
    pub mb: Vec<Vec<f32>>,
    pub vb: Vec<Vec<f32>>,
    /// Per-thread gradients live outside; these are the reduced ones.
    pub gw: Vec<Vec<f32>>,
    pub gb: Vec<Vec<f32>>,
    pub lr: f32,
    pub step: u32,
}

/// Per-texel activations, kept on the stack.
#[derive(Clone)]
pub struct Scratch {
    pub acts: [[f32; MAX_DIM]; MAX_LAYERS + 1],
    pub zs: [[f32; MAX_DIM]; MAX_LAYERS],
    pub delta: [[f32; MAX_DIM]; MAX_LAYERS],
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            acts: [[0.0; MAX_DIM]; MAX_LAYERS + 1],
            zs: [[0.0; MAX_DIM]; MAX_LAYERS],
            delta: [[0.0; MAX_DIM]; MAX_LAYERS],
        }
    }
}

/// Zeroed gradient buffers shaped like the weights.
pub fn zero_grads(m: &Mlp) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    (
        m.w.iter().map(|l| vec![0.0; l.len()]).collect(),
        m.b.iter().map(|l| vec![0.0; l.len()]).collect(),
    )
}

impl Mlp {
    /// `sizes` runs input to output, e.g. `[14, 64, 64, 64, 24]`.
    pub fn new(sizes: Vec<usize>, seed: u64, final_bias: f32) -> Self {
        assert!(sizes.len() <= MAX_LAYERS + 1 && sizes.len() >= 2);
        assert!(sizes.iter().all(|&s| s <= MAX_DIM));
        let mut rng = SplitMix64::new(seed);
        let mut w = Vec::new();
        let mut b = Vec::new();
        for l in 1..sizes.len() {
            let (in_dim, out_dim) = (sizes[l - 1], sizes[l]);
            let is_last = l + 1 == sizes.len();
            let std = if is_last {
                (1.0 / in_dim as f32).sqrt()
            } else {
                (2.0 / in_dim as f32).sqrt()
            };
            let mut wl = vec![0.0f32; in_dim * out_dim];
            for v in wl.iter_mut() {
                // Box-Muller from two uniforms.
                let u1 = rng.next_f32().max(1e-6);
                let u2 = rng.next_f32();
                let g = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                *v = g * std;
            }
            let mut bl = vec![0.0f32; out_dim];
            if is_last {
                bl.iter_mut().for_each(|x| *x = final_bias);
            }
            w.push(wl);
            b.push(bl);
        }
        let mut m = Self {
            sizes,
            wq: w.clone(),
            bq: b.clone(),
            mw: w.iter().map(|l| vec![0.0; l.len()]).collect(),
            vw: w.iter().map(|l| vec![0.0; l.len()]).collect(),
            mb: b.iter().map(|l| vec![0.0; l.len()]).collect(),
            vb: b.iter().map(|l| vec![0.0; l.len()]).collect(),
            gw: w.iter().map(|l| vec![0.0; l.len()]).collect(),
            gb: b.iter().map(|l| vec![0.0; l.len()]).collect(),
            w,
            b,
            lr: 2e-3,
            step: 0,
        };
        m.refresh();
        m
    }

    /// fp16 round trip of every weight and bias.
    pub fn refresh(&mut self) {
        for l in 0..self.w.len() {
            for (q, w) in self.wq[l].iter_mut().zip(&self.w[l]) {
                *q = f16::from_f32(*w).to_f32();
            }
            for (q, b) in self.bq[l].iter_mut().zip(&self.b[l]) {
                *q = f16::from_f32(*b).to_f32();
            }
        }
    }

    /// Override the final layer's bias, e.g. to start the two BC1 endpoints
    /// apart instead of collapsed onto one value.
    pub fn set_final_bias(&mut self, f: impl Fn(usize) -> f32) {
        let last = self.b.len() - 1;
        for o in 0..self.b[last].len() {
            self.b[last][o] = f(o);
        }
        self.refresh();
    }

    pub fn stored_bytes(&self) -> usize {
        (self.w.iter().map(|l| l.len()).sum::<usize>()
            + self.b.iter().map(|l| l.len()).sum::<usize>())
            * 2
    }

    pub fn params(&self) -> usize {
        self.w.iter().map(|l| l.len()).sum::<usize>()
            + self.b.iter().map(|l| l.len()).sum::<usize>()
    }

    /// Forward pass over the fp16 copy. Returns the output slice of `s.acts`.
    pub fn forward<'a>(&'a self, input: &[f32], s: &'a mut Scratch, weights: Weights) -> &'a [f32] {
        let (w, b) = match weights {
            Weights::Master => (&self.w, &self.b),
            Weights::Quantised => (&self.wq, &self.bq),
        };
        let in_dim = self.sizes[0];
        s.acts[0][..in_dim].copy_from_slice(&input[..in_dim]);
        for l in 0..self.w.len() {
            let (ni, no) = (self.sizes[l], self.sizes[l + 1]);
            for o in 0..no {
                let row = &w[l][o * ni..o * ni + ni];
                let mut acc = b[l][o];
                for i in 0..ni {
                    acc += row[i] * s.acts[l][i];
                }
                s.zs[l][o] = acc;
                s.acts[l + 1][o] = if l + 1 == self.w.len() {
                    acc
                } else {
                    acc.max(0.0)
                };
            }
        }
        &s.acts[self.w.len()][..*self.sizes.last().unwrap()]
    }

    /// Backward pass over the fp16 copy, accumulating into thread-local
    /// gradients and writing the input gradient into `din`.
    pub fn backward(
        &self,
        s: &mut Scratch,
        dout: &[f32],
        gw: &mut [Vec<f32>],
        gb: &mut [Vec<f32>],
        din: &mut [f32],
    ) {
        let layers = self.w.len();
        let out_dim = self.sizes[layers];
        s.delta[layers - 1][..out_dim].copy_from_slice(&dout[..out_dim]);
        for l in (0..layers).rev() {
            let (ni, no) = (self.sizes[l], self.sizes[l + 1]);
            for o in 0..no {
                let d = s.delta[l][o];
                let grow = &mut gw[l][o * ni..o * ni + ni];
                let a = &s.acts[l][..ni];
                for i in 0..ni {
                    grow[i] += d * a[i];
                }
                gb[l][o] += d;
            }
            if l == 0 {
                for i in 0..ni {
                    let mut acc = 0.0;
                    for o in 0..no {
                        acc += self.wq[l][o * ni + i] * s.delta[l][o];
                    }
                    din[i] = acc;
                }
            } else {
                let prev_no = ni;
                for i in 0..prev_no {
                    let mut acc = 0.0;
                    for o in 0..no {
                        acc += self.wq[l][o * ni + i] * s.delta[l][o];
                    }
                    s.delta[l - 1][i] = if s.zs[l - 1][i] > 0.0 { acc } else { 0.0 };
                }
            }
        }
    }

    /// Adam over every weight, after the caller has reduced thread gradients
    /// into `gw`/`gb`.
    pub fn adam_step(&mut self) {
        self.step += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let lr = self.lr;
        for l in 0..self.w.len() {
            for i in 0..self.w[l].len() {
                let g = self.gw[l][i];
                self.mw[l][i] = b1 * self.mw[l][i] + (1.0 - b1) * g;
                self.vw[l][i] = b2 * self.vw[l][i] + (1.0 - b2) * g * g;
                let mh = self.mw[l][i] / bc1;
                let vh = self.vw[l][i] / bc2;
                self.w[l][i] -= lr * mh / (vh.sqrt() + eps);
            }
            for i in 0..self.b[l].len() {
                let g = self.gb[l][i];
                self.mb[l][i] = b1 * self.mb[l][i] + (1.0 - b1) * g;
                self.vb[l][i] = b2 * self.vb[l][i] + (1.0 - b2) * g * g;
                let mh = self.mb[l][i] / bc1;
                let vh = self.vb[l][i] / bc2;
                self.b[l][i] -= lr * mh / (vh.sqrt() + eps);
            }
        }
        self.refresh();
    }

    pub fn clear_grads(&mut self) {
        for l in 0..self.gw.len() {
            self.gw[l].fill(0.0);
            self.gb[l].fill(0.0);
        }
    }
}
