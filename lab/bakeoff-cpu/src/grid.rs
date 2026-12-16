//! Multi-resolution bilinear feature grid, quantised to 8 bits per level.
//!
//! One level of size `L` is an `L x L` cell grid of `features` values. A
//! sample at `(u, v)` in `[0, 1]^2` takes the four cells around the point with
//! bilinear weights, clamp-to-edge, `u = 0.5 / L` sitting on the centre of
//! cell 0. With `L` equal to the texture width a sample lands exactly on one
//! cell, which is what the finest level wants.
//!
//! Storage: the trainer keeps `master` in f32. `quant` is that level after the
//! 8-bit round trip with the stored per-level scale, and every forward pass
//! reads `quant`. Gradients flow straight through the quantiser (straight
//! through estimator), so `master` learns as if it were f32.

use std::sync::atomic::{AtomicU32, Ordering};

/// Enough for the 8-level colour grid the task specifies.
pub const MAX_LEVELS: usize = 8;
const MAX_TAPS: usize = 4;

/// `f32` atomic add by compare-and-swap on the bit pattern.
pub fn atomic_add(slot: &AtomicU32, v: f32) {
    let mut old = slot.load(Ordering::Relaxed);
    loop {
        let next = f32::from_bits(old) + v;
        match slot.compare_exchange_weak(old, next.to_bits(), Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => return,
            Err(seen) => old = seen,
        }
    }
}

/// Which copy of the parameters a forward pass reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    /// f32 master values, no 8-bit round trip.
    Master,
    /// The stored 8-bit grid, dequantised.
    Quantised,
}

/// Cell indices and bilinear weights for one sample, per level.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub cells: [[u32; MAX_TAPS]; MAX_LEVELS],
    pub weights: [[f32; MAX_TAPS]; MAX_LEVELS],
}

pub struct FeatureGrid {
    /// Cells across each level, coarse to fine.
    pub sizes: Vec<u32>,
    pub features: usize,
    /// Levels currently contributing; the rest stay at their initial values
    /// so the MLP input width never changes during progressive training.
    pub enabled: usize,
    /// Offset of each level into the flat parameter arrays.
    pub base: Vec<usize>,
    pub master: Vec<f32>,
    pub quant: Vec<f32>,
    /// Stored per-level 8-bit scale.
    pub scale: Vec<f32>,
    pub grad: Vec<AtomicU32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub lr: f32,
}

impl FeatureGrid {
    pub fn new(sizes: Vec<u32>, features: usize, enabled: usize, seed: u64) -> Self {
        let mut base = Vec::with_capacity(sizes.len());
        let mut total = 0;
        for s in &sizes {
            base.push(total);
            total += (*s as usize) * (*s as usize) * features;
        }
        let mut rng = SplitMix64::new(seed);
        // Small uniform init: the grid must not swamp the MLP's first layer.
        let master: Vec<f32> = (0..total).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
        let mut g = Self {
            sizes,
            features,
            enabled: enabled.min(MAX_LEVELS),
            base,
            quant: master.clone(),
            master,
            scale: vec![1.0; 0],
            grad: (0..total).map(|_| AtomicU32::new(0)).collect(),
            m: vec![0.0; total],
            v: vec![0.0; total],
            lr: 1e-2,
        };
        g.scale = vec![1.0; g.sizes.len()];
        g.refresh();
        g
    }

    pub fn params(&self) -> usize {
        self.master.len()
    }

    pub fn input_dim(&self) -> usize {
        self.sizes.len() * self.features
    }

    /// Cells across the finest level.
    pub fn finest(&self) -> u32 {
        *self.sizes.last().unwrap()
    }

    pub fn sample(&self, u: f32, v: f32) -> Sample {
        let mut s = Sample {
            cells: [[0; MAX_TAPS]; MAX_LEVELS],
            weights: [[0.0; MAX_TAPS]; MAX_LEVELS],
        };
        for (l, size) in self.sizes.iter().copied().enumerate() {
            let l_size = size as f32;
            let gx = u * l_size - 0.5;
            let gy = v * l_size - 0.5;
            let xf = gx.floor();
            let yf = gy.floor();
            let fx = gx - xf;
            let fy = gy - yf;
            let x0 = xf as i64;
            let y0 = yf as i64;
            let last = size as i64 - 1;
            let cx0 = x0.clamp(0, last);
            let cx1 = (x0 + 1).clamp(0, last);
            let cy0 = y0.clamp(0, last);
            let cy1 = (y0 + 1).clamp(0, last);
            let (w00, w10, w01, w11) = (
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            );
            let row = |y: i64| (y as u32) * size;
            s.cells[l] = [
                row(cy0) + cx0 as u32,
                row(cy0) + cx1 as u32,
                row(cy1) + cx0 as u32,
                row(cy1) + cx1 as u32,
            ];
            s.weights[l] = [w00, w10, w01, w11];
        }
        s
    }

    /// Write `input_dim` features into `out`.
    pub fn forward(&self, s: &Sample, out: &mut [f32], weights: Weights) {
        let data = match weights {
            Weights::Master => &self.master,
            Weights::Quantised => &self.quant,
        };
        out[..self.input_dim()].fill(0.0);
        for l in 0..self.enabled {
            let base = self.base[l];
            for t in 0..MAX_TAPS {
                let w = s.weights[l][t];
                if w == 0.0 {
                    continue;
                }
                let cell = base + s.cells[l][t] as usize * self.features;
                for f in 0..self.features {
                    out[l * self.features + f] += w * data[cell + f];
                }
            }
        }
    }

    /// Scatter `dout` back into the grid gradient (straight through the
    /// 8-bit quantiser).
    pub fn backward(&self, s: &Sample, dout: &[f32]) {
        for l in 0..self.enabled {
            let base = self.base[l];
            for t in 0..MAX_TAPS {
                let w = s.weights[l][t];
                if w == 0.0 {
                    continue;
                }
                let cell = base + s.cells[l][t] as usize * self.features;
                for f in 0..self.features {
                    let g = dout[l * self.features + f] * w;
                    if g != 0.0 {
                        atomic_add(&self.grad[cell + f], g);
                    }
                }
            }
        }
    }

    /// Recompute each level's 8-bit scale and the dequantised copy.
    pub fn refresh(&mut self) {
        for l in 0..self.sizes.len() {
            let lo = self.base[l];
            let hi = lo + (self.sizes[l] as usize).pow(2) * self.features;
            let max_abs = self.master[lo..hi]
                .iter()
                .fold(0.0f32, |m, &x| m.max(x.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            self.scale[l] = scale;
            let inv = 1.0 / scale;
            for i in lo..hi {
                let q = (self.master[i] * inv).round().clamp(-127.0, 127.0);
                self.quant[i] = q * scale;
            }
        }
    }

    pub fn clear_grad(&self) {
        for g in &self.grad {
            g.store(0, Ordering::Relaxed);
        }
    }

    /// Adam over the cells that received a gradient this step.
    pub fn adam_step(&mut self, step: u32) {
        let b1 = 0.9f32;
        let b2 = 0.99f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let lr = self.lr;
        for i in 0..self.master.len() {
            let g = f32::from_bits(self.grad[i].load(Ordering::Relaxed));
            if g == 0.0 {
                continue;
            }
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            self.master[i] -= lr * mh / (vh.sqrt() + eps);
        }
    }

    /// Bytes of the stored quantised grid: 1 byte per value plus one f32
    /// scale per level.
    pub fn stored_bytes(&self) -> usize {
        let cells: usize = self
            .sizes
            .iter()
            .take(self.enabled)
            .map(|s| (*s as usize) * (*s as usize) * self.features)
            .sum();
        cells + 4 * self.enabled
    }
}

/// Deterministic RNG for init and batch sampling.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn below(&mut self, n: u32) -> u32 {
        (self.next_u64() % n as u64) as u32
    }
}
