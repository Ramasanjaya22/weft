//! The gate model: two feature-grid + MLP networks whose output is a BC1
//! texture set.
//!
//! * The **endpoint** network is evaluated once per 4x4 block and emits two
//!   RGB endpoints for each of the four triplets (24 values). Endpoints go
//!   through RGB565 and 4-colour ordering.
//! * The **colour** network is evaluated per texel and emits the four
//!   interpolation weights, quantised to the palette's four levels.
//!
//! Decoding a texel is then the BC1 palette lookup
//! `c0 + (c1 - c0) * mix` on the ordered endpoints, so the decoded image is
//! exactly what a BC1 block set would produce.
//!
//! [`Fidelity::Fp32`] decodes the same trained model from f32 grids and f32
//! MLP weights; the gate reports both so the storage-quantisation damage is
//! visible.

use rayon::prelude::*;

use crate::bc1sim::{self, MIX_ORDER, PALETTE_MIX};
use crate::channels::{CHANNEL_COUNT, TRIPLETS, TRIPLET_COUNT};
use crate::data::Material;
use crate::grid::{FeatureGrid, Sample, Weights};
use crate::loss;
use crate::mlp::Mlp;
use crate::mlp::Scratch;

pub const ENDPOINT_OUT: usize = TRIPLET_COUNT * 6;
pub const COLOUR_OUT: usize = TRIPLET_COUNT;

/// Which copy of the stored parameters a decode reads. The BC1 output
/// quantisation is the model's output format and is always applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fidelity {
    /// What the gate reports: 8-bit grids and fp16 MLP weights.
    Quantised,
    /// The same trained master values in f32, for the storage-quantisation gap.
    Fp32,
}

impl Fidelity {
    fn weights(self) -> Weights {
        match self {
            Fidelity::Quantised => Weights::Quantised,
            Fidelity::Fp32 => Weights::Master,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub resolution: usize,
    pub hidden: usize,
    pub features: usize,
    pub endpoint_levels: Vec<u32>,
    pub colour_levels: Vec<u32>,
    pub batch_blocks: usize,
    pub steps_per_level: usize,
    pub grid_lr: f32,
    pub mlp_lr: f32,
}

impl Config {
    /// AMD's shipped configuration is 7 endpoint levels 16..1024 and 8 colour
    /// levels 16..2048 over a 4096-wide texture. Scaling by
    /// `resolution / 4096` keeps the same cells-per-texel ratio at any working
    /// resolution, so the storage comparison at a smaller mip stays the same
    /// comparison (finest endpoint level = the 4x4 block grid, finest colour
    /// level = half the texel width).
    pub fn for_resolution(resolution: usize) -> Self {
        Self::scaled(resolution, 1.0)
    }

    /// `grid_scale` multiplies every grid level, for capacity sweeps.
    pub fn scaled(resolution: usize, grid_scale: f32) -> Self {
        let scale = resolution as f32 / 4096.0 * grid_scale;
        let levels = |count: u32, base: u32| -> Vec<u32> {
            (0..count)
                .map(|i| ((base << i) as f32 * scale).round().max(2.0) as u32)
                .collect()
        };
        Self {
            resolution,
            hidden: 64,
            features: 2,
            endpoint_levels: levels(7, 16),
            colour_levels: levels(8, 16),
            batch_blocks: 1024,
            steps_per_level: 800,
            grid_lr: 1e-2,
            mlp_lr: 2e-3,
        }
    }

    /// `steps_per_level` is the unit of the progressive schedule: the k-th
    /// level gets `k` units.
    pub fn total_steps(&self) -> usize {
        let stages = self.colour_levels.len().saturating_sub(3);
        self.steps_per_level * (1..=stages).sum::<usize>().max(1)
    }
}

pub struct Model {
    pub cfg: Config,
    pub endpoint_grid: FeatureGrid,
    pub colour_grid: FeatureGrid,
    pub endpoint_mlp: Mlp,
    pub colour_mlp: Mlp,
    /// Strength of the BC1 output quantisation, `0.0` (continuous) to `1.0`
    /// (what the gate reports). The trainer anneals it to 1; every reported
    /// number is taken at 1.
    pub quant_alpha: f32,
}

/// Reused per-thread buffers. One per block in flight.
pub struct BlockScratch {
    ep_scratch: Scratch,
    col_scratch: Scratch,
    ep_features: Vec<f32>,
    col_features: Vec<f32>,
    ep_din: Vec<f32>,
    col_din: Vec<f32>,
    raw: [f32; ENDPOINT_OUT],
    ep_sample: Option<Sample>,
    col_sample: Option<Sample>,
}

/// Thread-local gradient buffers for the two MLPs.
pub struct LocalGrads {
    pub ep_w: Vec<Vec<f32>>,
    pub ep_b: Vec<Vec<f32>>,
    pub col_w: Vec<Vec<f32>>,
    pub col_b: Vec<Vec<f32>>,
}

/// One block's endpoints as the decoder sees them.
#[derive(Clone, Copy)]
struct BlockEval {
    c0: [[f32; 3]; TRIPLET_COUNT],
    c1: [[f32; 3]; TRIPLET_COUNT],
    swapped: [bool; TRIPLET_COUNT],
}

impl Model {
    pub fn new(cfg: Config, seed: u64) -> Self {
        let endpoint_grid = FeatureGrid::new(cfg.endpoint_levels.clone(), cfg.features, 3, seed);
        let colour_grid =
            FeatureGrid::new(cfg.colour_levels.clone(), cfg.features, 3, seed ^ 0x51ed);
        let mut endpoint_mlp = Mlp::new(
            vec![
                cfg.endpoint_levels.len() * cfg.features,
                cfg.hidden,
                cfg.hidden,
                cfg.hidden,
                ENDPOINT_OUT,
            ],
            seed ^ 0x9e37,
            0.5,
        );
        let mut colour_mlp = Mlp::new(
            vec![
                cfg.colour_levels.len() * cfg.features,
                cfg.hidden,
                cfg.hidden,
                cfg.hidden,
                COLOUR_OUT,
            ],
            seed ^ 0xc0fe,
            0.5,
        );
        // Start the two endpoints of each triplet apart: with both at 0.5 the
        // 565 quantiser collapses them and the gradient to the pair is
        // symmetric for a long time.
        endpoint_mlp.set_final_bias(|o| if o % 6 < 3 { 0.42 } else { 0.58 });
        endpoint_mlp.lr = cfg.mlp_lr;
        colour_mlp.lr = cfg.mlp_lr;
        let mut m = Self {
            endpoint_grid,
            colour_grid,
            endpoint_mlp,
            colour_mlp,
            cfg,
            quant_alpha: 1.0,
        };
        m.endpoint_grid.lr = m.cfg.grid_lr;
        m.colour_grid.lr = m.cfg.grid_lr;
        m.endpoint_grid.refresh();
        m.colour_grid.refresh();
        m
    }

    pub fn scratch(&self) -> BlockScratch {
        BlockScratch {
            ep_scratch: Scratch::default(),
            col_scratch: Scratch::default(),
            ep_features: vec![0.0; self.endpoint_grid.input_dim()],
            col_features: vec![0.0; self.colour_grid.input_dim()],
            ep_din: vec![0.0; self.endpoint_grid.input_dim()],
            col_din: vec![0.0; self.colour_grid.input_dim()],
            raw: [0.0; ENDPOINT_OUT],
            ep_sample: None,
            col_sample: None,
        }
    }

    pub fn local_grads(&self) -> LocalGrads {
        let (ep_w, ep_b) = crate::mlp::zero_grads(&self.endpoint_mlp);
        let (col_w, col_b) = crate::mlp::zero_grads(&self.colour_mlp);
        LocalGrads {
            ep_w,
            ep_b,
            col_w,
            col_b,
        }
    }

    pub fn params(&self) -> usize {
        self.endpoint_grid.params()
            + self.colour_grid.params()
            + self.endpoint_mlp.params()
            + self.colour_mlp.params()
    }

    /// Stored bytes of the quantised model: 8-bit grids with their per-level
    /// scales, and fp16 MLP weights and biases.
    pub fn stored_bytes(&self) -> usize {
        self.endpoint_grid.stored_bytes()
            + self.colour_grid.stored_bytes()
            + self.endpoint_mlp.stored_bytes()
            + self.colour_mlp.stored_bytes()
    }

    fn block_endpoints(
        &self,
        bx: u32,
        by: u32,
        w: u32,
        h: u32,
        s: &mut BlockScratch,
        fid: Fidelity,
    ) -> BlockEval {
        let u = (bx * 4 + 2) as f32 / w as f32;
        let v = (by * 4 + 2) as f32 / h as f32;
        let sample = self.endpoint_grid.sample(u, v);
        self.endpoint_grid
            .forward(&sample, &mut s.ep_features, fid.weights());
        {
            let raw = self
                .endpoint_mlp
                .forward(&s.ep_features, &mut s.ep_scratch, fid.weights());
            s.raw.copy_from_slice(raw);
        }
        s.ep_sample = Some(sample);
        let mut out = BlockEval {
            c0: [[0.0; 3]; TRIPLET_COUNT],
            c1: [[0.0; 3]; TRIPLET_COUNT],
            swapped: [false; TRIPLET_COUNT],
        };
        for t in 0..TRIPLET_COUNT {
            let e0 = [
                s.raw[t * 6].clamp(0.0, 1.0),
                s.raw[t * 6 + 1].clamp(0.0, 1.0),
                s.raw[t * 6 + 2].clamp(0.0, 1.0),
            ];
            let e1 = [
                s.raw[t * 6 + 3].clamp(0.0, 1.0),
                s.raw[t * 6 + 4].clamp(0.0, 1.0),
                s.raw[t * 6 + 5].clamp(0.0, 1.0),
            ];
            let ep = bc1sim::quantise_endpoints(e0, e1);
            let a = self.quant_alpha;
            // Relaxed (alpha < 1) during annealing: blend the ordered raw
            // endpoints with the 565/ordered ones. Straight through either
            // way, so the gradient path is unchanged.
            let (r0, r1) = if ep.swapped { (e1, e0) } else { (e0, e1) };
            for c in 0..3 {
                out.c0[t][c] = r0[c] * (1.0 - a) + ep.c0[c] * a;
                out.c1[t][c] = r1[c] * (1.0 - a) + ep.c1[c] * a;
            }
            out.swapped[t] = ep.swapped;
        }
        out
    }

    /// Raw colour-network output per triplet, clamped into `[0, 1]`.
    fn texel_mix(
        &self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        s: &mut BlockScratch,
        fid: Fidelity,
    ) -> [f32; TRIPLET_COUNT] {
        let u = (x * 2 + 1) as f32 / (w * 2) as f32;
        let v = (y * 2 + 1) as f32 / (h * 2) as f32;
        let sample = self.colour_grid.sample(u, v);
        self.colour_grid
            .forward(&sample, &mut s.col_features, fid.weights());
        let mut out = [0.0f32; TRIPLET_COUNT];
        {
            let raw = self
                .colour_mlp
                .forward(&s.col_features, &mut s.col_scratch, fid.weights());
            for t in 0..TRIPLET_COUNT {
                out[t] = raw[t].clamp(0.0, 1.0);
            }
        }
        s.col_sample = Some(sample);
        out
    }

    /// Interpolation weight for a raw colour-network output.
    fn palette_mix(&self, t: f32) -> f32 {
        let snapped = PALETTE_MIX[MIX_ORDER[bc1sim::quantise_mix(t)]];
        let a = self.quant_alpha;
        t * (1.0 - a) + snapped * a
    }

    /// Full-image decode through the model at the requested fidelity.
    pub fn decode(&self, width: usize, height: usize, fid: Fidelity) -> Vec<f32> {
        let mut out = vec![0.0f32; width * height * CHANNEL_COUNT];
        let w = width as u32;
        let h = height as u32;
        let blocks_h = h.div_ceil(4);
        let row_stride = width * 4 * CHANNEL_COUNT;
        out.par_chunks_mut(row_stride).enumerate().for_each_init(
            || self.scratch(),
            |s, (by, rows)| {
                if by as u32 >= blocks_h {
                    return;
                }
                let bx_count = w.div_ceil(4);
                for bx in 0..bx_count {
                    let ep = self.block_endpoints(bx, by as u32, w, h, s, fid);
                    for ty in 0..4 {
                        let y = by * 4 + ty;
                        if y >= height {
                            break;
                        }
                        for tx in 0..4 {
                            let x = bx as usize * 4 + tx;
                            if x >= width {
                                break;
                            }
                            let mix = self.texel_mix(x as u32, y as u32, w, h, s, fid);
                            let px = &mut rows
                                [ty * width * CHANNEL_COUNT..(ty + 1) * width * CHANNEL_COUNT];
                            for t in 0..TRIPLET_COUNT {
                                let m = self.palette_mix(mix[t]);
                                for c in 0..3 {
                                    px[x * CHANNEL_COUNT + TRIPLETS[t][c]] =
                                        ep.c0[t][c] + (ep.c1[t][c] - ep.c0[t][c]) * m;
                                }
                            }
                        }
                    }
                }
            },
        );
        out
    }

    /// One training block: forward, loss, backward. Returns
    /// `(loss sum, texel count)`.
    pub fn train_block(
        &self,
        bx: u32,
        by: u32,
        mat: &Material,
        g: &mut LocalGrads,
        s: &mut BlockScratch,
    ) -> (f32, u32) {
        let w = mat.width as u32;
        let h = mat.height as u32;
        let ep = self.block_endpoints(bx, by, w, h, s, Fidelity::Quantised);
        let mut dc0 = [[0.0f32; 3]; TRIPLET_COUNT];
        let mut dc1 = [[0.0f32; 3]; TRIPLET_COUNT];
        let mut dt = [0.0f32; TRIPLET_COUNT];
        let mut loss_sum = 0.0f32;
        let mut count = 0u32;
        let mut decoded = [0.0f32; CHANNEL_COUNT];
        let mut grad = [0.0f32; CHANNEL_COUNT];

        for ty in 0..4u32 {
            for tx in 0..4u32 {
                let x = bx * 4 + tx;
                let y = by * 4 + ty;
                let ti = (y * w + x) as usize;
                if mat.held_out[ti] {
                    continue;
                }
                let raw_t = self.texel_mix(x, y, w, h, s, Fidelity::Quantised);
                let mut mix = [0.0f32; TRIPLET_COUNT];
                for t in 0..TRIPLET_COUNT {
                    mix[t] = self.palette_mix(raw_t[t]);
                    for c in 0..3 {
                        let c0 = ep.c0[t][c];
                        let c1 = ep.c1[t][c];
                        decoded[TRIPLETS[t][c]] = c0 + (c1 - c0) * mix[t];
                    }
                }
                let gt = mat.texel(ti);
                let gt_normal = loss::gt_unit_normal(
                    gt[crate::channels::NORMAL_X],
                    gt[crate::channels::NORMAL_Y],
                    mat.normal_z[ti],
                );
                loss_sum += loss::texel_loss_grad(&decoded, gt, gt_normal, &mut grad);
                count += 1;

                for t in 0..TRIPLET_COUNT {
                    for c in 0..3 {
                        let gg = grad[TRIPLETS[t][c]];
                        dc0[t][c] += gg * (1.0 - mix[t]);
                        dc1[t][c] += gg * mix[t];
                        dt[t] += gg * (ep.c1[t][c] - ep.c0[t][c]);
                    }
                }

                // Colour network: straight through the 2-bit index quantiser.
                let mut dout = [0.0f32; COLOUR_OUT];
                for t in 0..TRIPLET_COUNT {
                    dout[t] = if raw_t[t] > 0.0 && raw_t[t] < 1.0 {
                        dt[t]
                    } else {
                        0.0
                    };
                }
                let mut din = std::mem::take(&mut s.col_din);
                self.colour_mlp.backward(
                    &mut s.col_scratch,
                    &dout,
                    &mut g.col_w,
                    &mut g.col_b,
                    &mut din,
                );
                if let Some(sample) = &s.col_sample {
                    self.colour_grid.backward(sample, &din);
                }
                s.col_din = din;
            }
        }

        if count == 0 {
            return (0.0, 0);
        }

        // Endpoint network, one backward for the whole block.
        let mut dout = [0.0f32; ENDPOINT_OUT];
        for t in 0..TRIPLET_COUNT {
            for c in 0..3 {
                let raw0 = s.raw[t * 6 + c];
                let raw1 = s.raw[t * 6 + 3 + c];
                let (ge0, ge1) = if ep.swapped[t] {
                    (dc1[t][c], dc0[t][c])
                } else {
                    (dc0[t][c], dc1[t][c])
                };
                dout[t * 6 + c] = if raw0 > 0.0 && raw0 < 1.0 { ge0 } else { 0.0 };
                dout[t * 6 + 3 + c] = if raw1 > 0.0 && raw1 < 1.0 { ge1 } else { 0.0 };
            }
        }
        let mut din = std::mem::take(&mut s.ep_din);
        self.endpoint_mlp
            .backward(&mut s.ep_scratch, &dout, &mut g.ep_w, &mut g.ep_b, &mut din);
        if let Some(sample) = &s.ep_sample {
            self.endpoint_grid.backward(sample, &din);
        }
        s.ep_din = din;

        (loss_sum, count)
    }

    /// Merge a thread's gradients into the reduced buffers.
    pub fn accumulate(&mut self, g: &LocalGrads) {
        let pairs: [(&mut Vec<Vec<f32>>, &Vec<Vec<f32>>); 4] = [
            (&mut self.endpoint_mlp.gw, &g.ep_w),
            (&mut self.endpoint_mlp.gb, &g.ep_b),
            (&mut self.colour_mlp.gw, &g.col_w),
            (&mut self.colour_mlp.gb, &g.col_b),
        ];
        for (dst, src) in pairs {
            for (d, s) in dst.iter_mut().zip(src) {
                for (x, y) in d.iter_mut().zip(s) {
                    *x += y;
                }
            }
        }
    }

    pub fn zero_reduced_grads(&mut self) {
        self.endpoint_mlp.clear_grads();
        self.colour_mlp.clear_grads();
    }

    pub fn adam_step(&mut self, step: u32) {
        self.endpoint_mlp.adam_step();
        self.colour_mlp.adam_step();
        self.endpoint_grid.adam_step(step);
        self.colour_grid.adam_step(step);
        self.endpoint_grid.clear_grad();
        self.colour_grid.clear_grad();
        self.endpoint_grid.refresh();
        self.colour_grid.refresh();
    }

    pub fn set_lr(&mut self, grid: f32, mlp: f32) {
        self.endpoint_grid.lr = grid;
        self.colour_grid.lr = grid;
        self.endpoint_mlp.lr = mlp;
        self.colour_mlp.lr = mlp;
    }

    /// Enable `levels` of each grid (progressive training).
    pub fn set_levels(&mut self, levels: usize) {
        self.endpoint_grid.enabled = levels.min(self.endpoint_grid.sizes.len());
        self.colour_grid.enabled = levels.min(self.colour_grid.sizes.len());
    }
}
