//! Block-parameter gate: the endpoint and colour networks emit real BC1 and
//! BC4 blocks.
//!
//! This is the second round's objective. The first round (`model.rs`) predicted
//! twelve channels per texel and measured floats; this one predicts block
//! parameters, packs them with a real packer and measures the packed bytes:
//!
//! * **endpoint network** — evaluated once per 4x4 block at the block centre.
//!   It emits the two RGB565 endpoints of the baseColor BC1 block (6 values)
//!   and the two UNORM8 endpoints of the scalar BC4 block (2 values), each
//!   quantised straight through and ordered for the multi-value modes
//!   (`c0 > c1`).
//! * **colour network** — evaluated per texel. It emits the palette position
//!   for that texel in each plane; the selector is the palette entry nearest
//!   that position, straight through, which is the 2-bit BC1 index and the
//!   3-bit BC4 index.
//!
//! Every reported number comes from `pack_bc1`/`pack_bc4` bytes decoded again
//! with a real decoder, never from the floats the network produced.

use rayon::prelude::*;

use crate::channels::{BASE_B, BASE_G, BASE_R, CHANNELS, CHANNEL_COUNT};
use crate::data::Material;
use crate::grid::{FeatureGrid, SplitMix64, Weights};
use crate::mlp::{Mlp, Scratch};

/// BC1 4-colour palette: interpolation weight per BC1 index.
pub const BC1_MIX: [f32; 4] = [0.0, 1.0, 1.0 / 3.0, 2.0 / 3.0];
/// BC1 index for each evenly spaced palette position `k / 3`.
pub const BC1_POS: [u8; 4] = [0, 2, 3, 1];

/// BC4 8-value palette: interpolation weight per BC4 index.
pub const BC4_MIX: [f32; 8] = [
    0.0,
    1.0,
    1.0 / 7.0,
    2.0 / 7.0,
    3.0 / 7.0,
    4.0 / 7.0,
    5.0 / 7.0,
    6.0 / 7.0,
];
/// BC4 index for each evenly spaced palette position `k / 7`.
pub const BC4_POS: [u8; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

/// Color plane: baseColor as one BC1 texture.
pub const BC1_PLANE: [usize; 3] = [BASE_R, BASE_G, BASE_B];
/// Scalar plane: roughness as one BC4 texture.
pub const BC4_PLANE: usize = 10;

pub const ENDPOINT_OUT: usize = 8;
pub const COLOUR_OUT: usize = 2;

#[inline]
pub fn pack565(v: [f32; 3]) -> u16 {
    let q = |x: f32, bits: u32| -> u16 {
        let max = ((1u32 << bits) - 1) as f32;
        (x.clamp(0.0, 1.0) * max).round() as u16
    };
    (q(v[0], 5) << 11) | (q(v[1], 6) << 5) | q(v[2], 5)
}

#[inline]
pub fn expand565(c: u16) -> [f32; 3] {
    latent_texture::bc1::expand565(c)
}

/// One block's endpoints after quantisation and ordering.
#[derive(Clone, Copy, Debug)]
pub struct Endpoints {
    pub c0: [f32; 3],
    pub c1: [f32; 3],
    pub swapped: bool,
}

pub fn order565(e0: [f32; 3], e1: [f32; 3]) -> Endpoints {
    let mut p0 = pack565(e0);
    let mut p1 = pack565(e1);
    let mut swapped = false;
    if p0 < p1 {
        std::mem::swap(&mut p0, &mut p1);
        swapped = true;
    } else if p0 == p1 {
        p0 = (p1 + 1).min(u16::MAX);
    }
    Endpoints {
        c0: expand565(p0),
        c1: expand565(p1),
        swapped,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ScalarEndpoints {
    pub c0: f32,
    pub c1: f32,
    pub swapped: bool,
}

/// UNORM8 endpoints in the 8-value mode order (`c0 > c1`).
pub fn order_unorm8(a0: f32, a1: f32) -> ScalarEndpoints {
    let mut u0 = (a0.clamp(0.0, 1.0) * 255.0).round() as i32;
    let mut u1 = (a1.clamp(0.0, 1.0) * 255.0).round() as i32;
    let mut swapped = false;
    if u0 < u1 {
        std::mem::swap(&mut u0, &mut u1);
        swapped = true;
    } else if u0 == u1 {
        u0 = (u1 + 1).min(255);
    }
    ScalarEndpoints {
        c0: u0 as f32 / 255.0,
        c1: u1 as f32 / 255.0,
        swapped,
    }
}

pub fn pack_bc1(ep: &Endpoints, selectors: &[u8; 16]) -> [u8; 8] {
    let mut block = [0u8; 8];
    block[0..2].copy_from_slice(&pack565(ep.c0).to_le_bytes());
    block[2..4].copy_from_slice(&pack565(ep.c1).to_le_bytes());
    let mut bits = 0u32;
    for (i, s) in selectors.iter().enumerate() {
        bits |= u32::from(*s) << (2 * i);
    }
    block[4..8].copy_from_slice(&bits.to_le_bytes());
    block
}

pub fn pack_bc4(ep: &ScalarEndpoints, selectors: &[u8; 16]) -> [u8; 8] {
    let mut block = [0u8; 8];
    block[0] = (ep.c0 * 255.0).round() as u8;
    block[1] = (ep.c1 * 255.0).round() as u8;
    let mut bits = 0u64;
    for (i, s) in selectors.iter().enumerate() {
        bits |= u64::from(*s) << (3 * i);
    }
    let bytes = bits.to_le_bytes();
    block[2..8].copy_from_slice(&bytes[..6]);
    block
}

pub fn decode_bc1(block: &[u8; 8]) -> [[f32; 3]; 16] {
    latent_texture::bc1::decode_block(block)
}

/// BC4 unsigned, 8-value mode (`c0 > c1`), the mode `pack_bc4` writes.
pub fn decode_bc4(block: &[u8; 8]) -> [f32; 16] {
    let c0 = f32::from(block[0]) / 255.0;
    let c1 = f32::from(block[1]) / 255.0;
    let mut bits = 0u64;
    for i in 0..6 {
        bits |= u64::from(block[2 + i]) << (8 * i);
    }
    let mut out = [0.0f32; 16];
    for (i, v) in out.iter_mut().enumerate() {
        let idx = ((bits >> (3 * i)) & 7) as usize;
        *v = c0 + (c1 - c0) * BC4_MIX[idx];
    }
    out
}

#[derive(Clone, Debug)]
pub struct BlockConfig {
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

impl BlockConfig {
    /// Grid levels scaled from the task's 4096 configuration by
    /// `resolution / 4096 * grid_scale`.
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
            steps_per_level: 300,
            grid_lr: 1e-2,
            mlp_lr: 2e-3,
        }
    }

    pub fn total_steps(&self) -> usize {
        let stages = self.colour_levels.len().saturating_sub(3);
        self.steps_per_level * (1..=stages).sum::<usize>().max(1)
    }
}

pub struct BlockModel {
    pub cfg: BlockConfig,
    pub endpoint_grid: FeatureGrid,
    pub colour_grid: FeatureGrid,
    pub endpoint_mlp: Mlp,
    pub colour_mlp: Mlp,
    pub quant_alpha: f32,
}

pub struct BlockScratch {
    ep_scratch: Scratch,
    col_scratch: Scratch,
    ep_features: Vec<f32>,
    col_features: Vec<f32>,
    ep_din: Vec<f32>,
    col_din: Vec<f32>,
    raw: [f32; ENDPOINT_OUT],
    ep_sample: Option<crate::grid::Sample>,
    col_sample: Option<crate::grid::Sample>,
}

pub struct LocalGrads {
    pub ep_w: Vec<Vec<f32>>,
    pub ep_b: Vec<Vec<f32>>,
    pub col_w: Vec<Vec<f32>>,
    pub col_b: Vec<Vec<f32>>,
}

impl BlockModel {
    pub fn new(cfg: BlockConfig, seed: u64) -> Self {
        let endpoint_grid = FeatureGrid::new(cfg.endpoint_levels.clone(), cfg.features, 3, seed);
        let colour_grid =
            FeatureGrid::new(cfg.colour_levels.clone(), cfg.features, 3, seed ^ 0x51ed);
        let ep_in = cfg.endpoint_levels.len() * cfg.features;
        let col_in = cfg.colour_levels.len() * cfg.features;
        let mut endpoint_mlp = Mlp::new(
            vec![ep_in, cfg.hidden, cfg.hidden, cfg.hidden, ENDPOINT_OUT],
            seed ^ 0x9e37,
            0.5,
        );
        let mut colour_mlp = Mlp::new(
            vec![col_in, cfg.hidden, cfg.hidden, cfg.hidden, COLOUR_OUT],
            seed ^ 0xc0fe,
            0.5,
        );
        // Start the two endpoints apart so the quantiser does not collapse them.
        endpoint_mlp.set_final_bias(|o| match o {
            0..=2 | 6 => 0.42,
            _ => 0.58,
        });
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

    /// Stored bytes: 8-bit grids with a stored scale per level, fp16 MLP
    /// weights and biases.
    pub fn stored_bytes(&self) -> usize {
        self.endpoint_grid.stored_bytes()
            + self.colour_grid.stored_bytes()
            + self.endpoint_mlp.stored_bytes()
            + self.colour_mlp.stored_bytes()
    }

    fn endpoints(
        &self,
        bx: u32,
        by: u32,
        w: u32,
        h: u32,
        s: &mut BlockScratch,
        weights: Weights,
    ) -> (Endpoints, ScalarEndpoints) {
        let u = (bx * 4 + 2) as f32 / w as f32;
        let v = (by * 4 + 2) as f32 / h as f32;
        let sample = self.endpoint_grid.sample(u, v);
        self.endpoint_grid
            .forward(&sample, &mut s.ep_features, weights);
        {
            let raw = self
                .endpoint_mlp
                .forward(&s.ep_features, &mut s.ep_scratch, weights);
            s.raw.copy_from_slice(raw);
        }
        s.ep_sample = Some(sample);
        let e0 = [
            s.raw[0].clamp(0.0, 1.0),
            s.raw[1].clamp(0.0, 1.0),
            s.raw[2].clamp(0.0, 1.0),
        ];
        let e1 = [
            s.raw[3].clamp(0.0, 1.0),
            s.raw[4].clamp(0.0, 1.0),
            s.raw[5].clamp(0.0, 1.0),
        ];
        let q = order565(e0, e1);
        let sc = order_unorm8(s.raw[6], s.raw[7]);
        let a = self.quant_alpha;
        // Relaxed blend during annealing, straight through either way.
        let (r0, r1) = if q.swapped { (e1, e0) } else { (e0, e1) };
        let blended = Endpoints {
            c0: std::array::from_fn(|c| r0[c] * (1.0 - a) + q.c0[c] * a),
            c1: std::array::from_fn(|c| r1[c] * (1.0 - a) + q.c1[c] * a),
            swapped: q.swapped,
        };
        let (s0, s1) = if sc.swapped {
            (s.raw[7].clamp(0.0, 1.0), s.raw[6].clamp(0.0, 1.0))
        } else {
            (s.raw[6].clamp(0.0, 1.0), s.raw[7].clamp(0.0, 1.0))
        };
        let scalar = ScalarEndpoints {
            c0: s0 * (1.0 - a) + sc.c0 * a,
            c1: s1 * (1.0 - a) + sc.c1 * a,
            swapped: sc.swapped,
        };
        (blended, scalar)
    }

    /// Raw colour-network output for one texel: `(bc1 position, bc4 position)`.
    fn positions(
        &self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        s: &mut BlockScratch,
        weights: Weights,
    ) -> (f32, f32) {
        let u = (x * 2 + 1) as f32 / (w * 2) as f32;
        let v = (y * 2 + 1) as f32 / (h * 2) as f32;
        let sample = self.colour_grid.sample(u, v);
        self.colour_grid
            .forward(&sample, &mut s.col_features, weights);
        let out = {
            let raw = self
                .colour_mlp
                .forward(&s.col_features, &mut s.col_scratch, weights);
            (raw[0].clamp(0.0, 1.0), raw[1].clamp(0.0, 1.0))
        };
        s.col_sample = Some(sample);
        out
    }

    /// Nearest evenly spaced palette position for a raw colour-network output.
    fn select_bc1(t: f32) -> usize {
        ((t * 3.0).round() as usize).min(3)
    }

    fn select_bc4(t: f32) -> usize {
        let pos = (t * 7.0).round() as usize;
        pos.min(7)
    }

    /// Pack every block with the real packers. This is the load-time cost of a
    /// block-domain model: the stored grids and MLPs have to produce the blocks
    /// before anything can sample them.
    pub fn encode_blocks(&self, width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
        let w = width as u32;
        let h = height as u32;
        let blocks_w = w.div_ceil(4) as usize;
        let blocks_h = h.div_ceil(4) as usize;
        let rows: Vec<(Vec<u8>, Vec<u8>)> = (0..blocks_h)
            .into_par_iter()
            .map_init(
                || self.scratch(),
                |s, by| {
                    let by = by as u32;
                    let mut bc1 = Vec::with_capacity(blocks_w * 8);
                    let mut bc4 = Vec::with_capacity(blocks_w * 8);
                    for bx in 0..blocks_w as u32 {
                        let (ep, sep) = self.endpoints(bx, by, w, h, s, Weights::Quantised);
                        let mut sel1 = [0u8; 16];
                        let mut sel4 = [0u8; 16];
                        for i in 0..16u32 {
                            let x = bx * 4 + i % 4;
                            let y = by * 4 + i / 4;
                            if x >= w || y >= h {
                                continue;
                            }
                            let (t1, t4) = self.positions(x, y, w, h, s, Weights::Quantised);
                            sel1[i as usize] = BC1_POS[Self::select_bc1(t1)];
                            sel4[i as usize] = BC4_POS[Self::select_bc4(t4)];
                        }
                        bc1.extend_from_slice(&pack_bc1(&ep, &sel1));
                        bc4.extend_from_slice(&pack_bc4(&sep, &sel4));
                    }
                    (bc1, bc4)
                },
            )
            .collect();
        let mut bc1 = Vec::with_capacity(blocks_w * blocks_h * 8);
        let mut bc4 = Vec::with_capacity(blocks_w * blocks_h * 8);
        for (a, b) in rows {
            bc1.extend_from_slice(&a);
            bc4.extend_from_slice(&b);
        }
        (bc1, bc4)
    }

    /// Produce the blocks and decode them again: the quality the gate reports
    /// is measured on these bytes.
    pub fn decode(&self, width: usize, height: usize) -> Decoded {
        let (bc1, bc4) = self.encode_blocks(width, height);
        decode_encoded(&bc1, &bc4, width, height)
    }

    /// One training block.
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
        let (ep, sep) = self.endpoints(bx, by, w, h, s, Weights::Quantised);
        let mut dc0 = [0.0f32; 3];
        let mut dc1 = [0.0f32; 3];
        let mut ds0 = 0.0f32;
        let mut ds1 = 0.0f32;
        let mut dt1 = 0.0f32;
        let mut dt4 = 0.0f32;
        let mut loss = 0.0f32;
        let mut count = 0u32;

        for ty in 0..4u32 {
            for tx in 0..4u32 {
                let x = bx * 4 + tx;
                let y = by * 4 + ty;
                let ti = (y * w + x) as usize;
                if mat.held_out[ti] {
                    continue;
                }
                let (t1, t4) = self.positions(x, y, w, h, s, Weights::Quantised);
                let mix1 = BC1_MIX[BC1_POS[Self::select_bc1(t1)] as usize];
                let pos4 = Self::select_bc4(t4);
                let mix4 = BC4_MIX[BC4_POS[pos4] as usize];
                let gt = mat.texel(ti);
                let mut gb = [0.0f32; 3];
                let mut lb = 0.0f32;
                for c in 0..3 {
                    let v = ep.c0[c] + (ep.c1[c] - ep.c0[c]) * mix1;
                    let d = v - gt[BC1_PLANE[c]];
                    lb += d * d;
                    gb[c] = d / 3.0; // 0.5 weight, 2 for the square, 1/3 channels
                }
                let vs = sep.c0 + (sep.c1 - sep.c0) * mix4;
                let ds = vs - gt[BC4_PLANE];
                let gs = ds; // 0.5 weight, 2 for the square
                loss += 0.5 * lb + 0.5 * ds * ds;
                count += 1;

                for c in 0..3 {
                    dc0[c] += gb[c] * (1.0 - mix1);
                    dc1[c] += gb[c] * mix1;
                    dt1 += gb[c] * (ep.c1[c] - ep.c0[c]);
                }
                ds0 += gs * (1.0 - mix4);
                ds1 += gs * mix4;
                dt4 += gs * (sep.c1 - sep.c0);

                let mut dout = [0.0f32; COLOUR_OUT];
                dout[0] = if t1 > 0.0 && t1 < 1.0 { dt1 } else { 0.0 };
                dout[1] = if t4 > 0.0 && t4 < 1.0 { dt4 } else { 0.0 };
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

        let mut dout = [0.0f32; ENDPOINT_OUT];
        for c in 0..3 {
            let (ge0, ge1) = if ep.swapped {
                (dc1[c], dc0[c])
            } else {
                (dc0[c], dc1[c])
            };
            dout[c] = if s.raw[c] > 0.0 && s.raw[c] < 1.0 {
                ge0
            } else {
                0.0
            };
            dout[3 + c] = if s.raw[3 + c] > 0.0 && s.raw[3 + c] < 1.0 {
                ge1
            } else {
                0.0
            };
        }
        let (se0, se1) = if sep.swapped { (ds1, ds0) } else { (ds0, ds1) };
        dout[6] = if s.raw[6] > 0.0 && s.raw[6] < 1.0 {
            se0
        } else {
            0.0
        };
        dout[7] = if s.raw[7] > 0.0 && s.raw[7] < 1.0 {
            se1
        } else {
            0.0
        };

        let mut din = std::mem::take(&mut s.ep_din);
        self.endpoint_mlp
            .backward(&mut s.ep_scratch, &dout, &mut g.ep_w, &mut g.ep_b, &mut din);
        if let Some(sample) = &s.ep_sample {
            self.endpoint_grid.backward(sample, &din);
        }
        s.ep_din = din;

        (loss, count)
    }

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

    pub fn set_levels(&mut self, levels: usize) {
        self.endpoint_grid.enabled = levels.min(self.endpoint_grid.sizes.len());
        self.colour_grid.enabled = levels.min(self.colour_grid.sizes.len());
    }

    pub fn set_lr(&mut self, grid: f32, mlp: f32) {
        self.endpoint_grid.lr = grid;
        self.colour_grid.lr = grid;
        self.endpoint_mlp.lr = mlp;
        self.colour_mlp.lr = mlp;
    }
}

pub struct Decoded {
    /// baseColor, `[texel * 3 + channel]`.
    pub base: Vec<f32>,
    pub scalar: Vec<f32>,
    pub bc1_bytes: usize,
    pub bc4_bytes: usize,
}

pub fn add_grads(dst: &mut LocalGrads, src: &LocalGrads) {
    let pairs: [(&mut Vec<Vec<f32>>, &Vec<Vec<f32>>); 4] = [
        (&mut dst.ep_w, &src.ep_w),
        (&mut dst.ep_b, &src.ep_b),
        (&mut dst.col_w, &src.col_w),
        (&mut dst.col_b, &src.col_b),
    ];
    for (d, s) in pairs {
        for (x, y) in d.iter_mut().zip(s) {
            for (a, b) in x.iter_mut().zip(y) {
                *a += b;
            }
        }
    }
}

/// Progressive schedule shared with the first round's trainer.
pub fn schedule_level(step: usize, max_levels: usize, steps_per_level: usize) -> usize {
    if max_levels <= 3 {
        return max_levels;
    }
    let stages = max_levels - 3;
    let budget = steps_per_level * (1..=stages).sum::<usize>();
    let scaled = (step.saturating_sub(1)).min(budget.saturating_sub(1));
    let mut acc = 0;
    for k in 1..=stages {
        acc += steps_per_level * k;
        if scaled < acc {
            return 3 + k;
        }
    }
    max_levels
}

/// Train the block model on `mat`, with a progress decode every
/// `eval_every` steps (0 disables).
pub fn train(model: &mut BlockModel, mat: &Material, eval_every: usize) -> f64 {
    use std::time::Instant;
    let start = Instant::now();
    let blocks_w = (mat.width / 4) as u32;
    let blocks_h = (mat.height / 4) as u32;
    let mut rng = SplitMix64::new(0x5eed_1234);
    let total_steps = model.cfg.total_steps();
    let max_levels = model.colour_grid.sizes.len();
    let mut loss_window = 0.0f64;
    let mut texels = 0u64;

    for step in 1..=total_steps {
        let levels = schedule_level(step, max_levels, model.cfg.steps_per_level);
        model.set_levels(levels);
        let progress = step as f32 / total_steps.max(1) as f32;
        let decay = 0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        model.set_lr(model.cfg.grid_lr * decay, model.cfg.mlp_lr * decay);
        model.quant_alpha = (step as f32 / (total_steps as f32 * 0.33).max(1.0)).min(1.0);

        let batch: Vec<(u32, u32)> = (0..model.cfg.batch_blocks)
            .map(|_| (rng.below(blocks_w), rng.below(blocks_h)))
            .collect();
        model.zero_reduced_grads();
        let (grads, loss, n) = batch
            .par_chunks(8)
            .fold(
                || (model.scratch(), model.local_grads(), 0.0f64, 0u64),
                |(mut s, mut g, mut loss, mut n), chunk| {
                    for &(bx, by) in chunk {
                        let (l, k) = model.train_block(bx, by, mat, &mut g, &mut s);
                        loss += f64::from(l);
                        n += u64::from(k);
                    }
                    (s, g, loss, n)
                },
            )
            .map(|(_, g, loss, n)| (g, loss, n))
            .reduce(
                || (model.local_grads(), 0.0, 0),
                |(mut ga, la, na), (gb, lb, nb)| {
                    add_grads(&mut ga, &gb);
                    (ga, la + lb, na + nb)
                },
            );
        model.accumulate(&grads);
        model.adam_step(step as u32);
        loss_window += loss;
        texels += n;

        if step % 200 == 0 || step == 1 {
            let mean = loss_window / texels.max(1) as f64;
            let eval = if eval_every > 0 && step % eval_every == 0 {
                let d = model.decode(mat.width, mat.height);
                let psnr = plane_psnr(&d, mat);
                Some(psnr)
            } else {
                None
            };
            match eval {
                Some((b, s)) => println!(
                    "  step {step:>5}/{total_steps}  levels {levels}  loss {mean:.6}  packed PSNR baseColor {b:.3} dB, scalar {s:.3} dB  {:>6.1}s",
                    start.elapsed().as_secs_f64()
                ),
                None => println!(
                    "  step {step:>5}/{total_steps}  levels {levels}  loss {mean:.6}  {:>6.1}s",
                    start.elapsed().as_secs_f64()
                ),
            }
            loss_window = 0.0;
            texels = 0;
        }
    }
    model.quant_alpha = 1.0;
    let secs = start.elapsed().as_secs_f64();
    println!("  train wall clock {secs:.1}s");
    secs
}

/// Mean per-channel PSNR of the two planes over every texel, for progress
/// logging. The gate table uses [`evaluate_planes`] on the held-out split.
pub fn plane_psnr(d: &Decoded, mat: &Material) -> (f64, f64) {
    let plane = |sse: f64, n: f64| -> f64 {
        let mse = sse / n.max(1.0);
        if mse > 0.0 {
            10.0 * (1.0 / mse).log10()
        } else {
            f64::INFINITY
        }
    };
    let mut ch = [0.0f64; 4];
    for t in 0..mat.texels() {
        ch[0] += f64::from(d.base[t * 3] - mat.channels[t * CHANNEL_COUNT + BC1_PLANE[0]]).powi(2);
        ch[1] +=
            f64::from(d.base[t * 3 + 1] - mat.channels[t * CHANNEL_COUNT + BC1_PLANE[1]]).powi(2);
        ch[2] +=
            f64::from(d.base[t * 3 + 2] - mat.channels[t * CHANNEL_COUNT + BC1_PLANE[2]]).powi(2);
        ch[3] += f64::from(d.scalar[t] - mat.channels[t * CHANNEL_COUNT + BC4_PLANE]).powi(2);
    }
    let mut n = mat.texels() as f64;
    if n <= 0.0 {
        n = 1.0;
    }
    let base = (0..3).map(|c| plane(ch[c], n)).sum::<f64>() / 3.0;
    let scalar = plane(ch[3], n);
    (base, scalar)
}

/// Per-plane metrics on a texel set: PSNR (mean over the plane's channels) and
/// BBGR, plus the byte count.
pub struct PlaneMetrics {
    pub psnr: f64,
    pub bbgr: f64,
}

pub fn evaluate_planes(
    base: &[f32],
    scalar: &[f32],
    mat: &Material,
    held_out_only: bool,
) -> (PlaneMetrics, PlaneMetrics) {
    let w = mat.width;
    let h = mat.height;
    let scope = |t: usize| !held_out_only || mat.held_out[t];
    let mut sse = [0.0f64; 3];
    let mut n = 0u64;
    for t in 0..mat.texels() {
        if !scope(t) {
            continue;
        }
        for c in 0..3 {
            let e = f64::from(base[t * 3 + c] - mat.channels[t * CHANNEL_COUNT + BC1_PLANE[c]]);
            sse[c] += e * e;
        }
        n += 1;
    }
    let base_psnr = sse
        .iter()
        .map(|&s| {
            let mse = s / n.max(1) as f64;
            if mse > 0.0 {
                10.0 * (1.0 / mse).log10()
            } else {
                f64::INFINITY
            }
        })
        .sum::<f64>()
        / 3.0;
    let mut sse_s = 0.0f64;
    for t in 0..mat.texels() {
        if !scope(t) {
            continue;
        }
        let e = f64::from(scalar[t] - mat.channels[t * CHANNEL_COUNT + BC4_PLANE]);
        sse_s += e * e;
    }
    let mse_s = sse_s / n.max(1) as f64;
    let scalar_psnr = if mse_s > 0.0 {
        10.0 * (1.0 / mse_s).log10()
    } else {
        f64::INFINITY
    };

    let base_bbgr = bbgr_plane(
        |t, c| base[t * 3 + c],
        |t, c| mat.channels[t * CHANNEL_COUNT + BC1_PLANE[c]],
        3,
        w,
        h,
        &scope,
    );
    let scalar_bbgr = bbgr_plane(
        |t, _| scalar[t],
        |t, _| mat.channels[t * CHANNEL_COUNT + BC4_PLANE],
        1,
        w,
        h,
        &scope,
    );
    (
        PlaneMetrics {
            psnr: base_psnr,
            bbgr: base_bbgr,
        },
        PlaneMetrics {
            psnr: scalar_psnr,
            bbgr: scalar_bbgr,
        },
    )
}

/// Block-boundary gradient ratio, normalised by the ground truth, averaged over
/// the plane's channels (same definition as `metrics::bbgr`).
fn bbgr_plane(
    get: impl Fn(usize, usize) -> f32,
    gt: impl Fn(usize, usize) -> f32,
    channels: usize,
    w: usize,
    h: usize,
    scope: &impl Fn(usize) -> bool,
) -> f64 {
    let mut total = 0.0;
    let mut counted = 0;
    for c in 0..channels {
        let mut acc = [[0.0f64; 2], [0.0f64; 2]];
        let mut cnt = [[0u64; 2], [0u64; 2]];
        for y in 0..h {
            for x in 0..w {
                let t = y * w + x;
                if !scope(t) {
                    continue;
                }
                if x > 0 {
                    let k = usize::from(x % 4 == 0);
                    acc[0][k] += f64::from((get(t, c) - get(t - 1, c)).abs());
                    acc[1][k] += f64::from((gt(t, c) - gt(t - 1, c)).abs());
                    cnt[0][k] += 1;
                    cnt[1][k] += 1;
                }
                if y > 0 {
                    let k = usize::from(y % 4 == 0);
                    acc[0][k] += f64::from((get(t, c) - get(t - w, c)).abs());
                    acc[1][k] += f64::from((gt(t, c) - gt(t - w, c)).abs());
                    cnt[0][k] += 1;
                    cnt[1][k] += 1;
                }
            }
        }
        let mean = |which: usize, k: usize| -> f64 {
            if cnt[which][k] == 0 {
                0.0
            } else {
                acc[which][k] / cnt[which][k] as f64
            }
        };
        let ratio = |which: usize| -> f64 {
            let inside = mean(which, 1);
            if inside <= 1e-12 {
                1.0
            } else {
                mean(which, 0) / inside
            }
        };
        let gt_ratio = ratio(1);
        if gt_ratio <= 1e-12 {
            continue;
        }
        total += ratio(0) / gt_ratio;
        counted += 1;
    }
    if counted == 0 {
        1.0
    } else {
        total / counted as f64
    }
}

/// Reference encoder: rgbcx BC1 on baseColor and BC4 on the scalar plane.
pub fn rgbcx_encode(mat: &Material) -> (Vec<u8>, Vec<u8>) {
    let texels = mat.texels();
    let mut rgba = vec![0u8; texels * 4];
    for t in 0..texels {
        for c in 0..3 {
            let v = mat.channels[t * CHANNEL_COUNT + BC1_PLANE[c]];
            rgba[t * 4 + c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        rgba[t * 4 + 3] = 255;
    }
    let bc1 = rgbcx::encode(
        mat.width as u32,
        mat.height as u32,
        &rgba,
        rgbcx::Format::Bc1,
        rgbcx::Quality::Balanced,
    )
    .expect("rgbcx BC1 encode");
    let mut grey = vec![0u8; texels * 4];
    for t in 0..texels {
        grey[t * 4] =
            (mat.channels[t * CHANNEL_COUNT + BC4_PLANE].clamp(0.0, 1.0) * 255.0).round() as u8;
        grey[t * 4 + 1] = 0;
        grey[t * 4 + 2] = 0;
        grey[t * 4 + 3] = 255;
    }
    let bc4 = rgbcx::encode(
        mat.width as u32,
        mat.height as u32,
        &grey,
        rgbcx::Format::Bc4,
        rgbcx::Quality::Balanced,
    )
    .expect("rgbcx BC4 encode");
    (bc1, bc4)
}

/// Decode rgbcx's blocks with real decoders into the same plane layout.
pub fn decode_encoded(bc1: &[u8], bc4: &[u8], width: usize, height: usize) -> Decoded {
    let blocks_w = width.div_ceil(4);
    let blocks_h = height.div_ceil(4);
    let mut base = vec![0.0f32; width * height * 3];
    let mut scalar = vec![0.0f32; width * height];
    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            let bi = by * blocks_w + bx;
            let mut block = [0u8; 8];
            block.copy_from_slice(&bc1[bi * 8..bi * 8 + 8]);
            let texels = decode_bc1(&block);
            let mut b4 = [0u8; 8];
            b4.copy_from_slice(&bc4[bi * 8..bi * 8 + 8]);
            let scalars = decode_bc4(&b4);
            for i in 0..16usize {
                let x = bx * 4 + i % 4;
                let y = by * 4 + i / 4;
                if x >= width || y >= height {
                    continue;
                }
                for c in 0..3 {
                    base[(y * width + x) * 3 + c] = texels[i][c];
                }
                scalar[y * width + x] = scalars[i];
            }
        }
    }
    Decoded {
        base,
        scalar,
        bc1_bytes: blocks_w * blocks_h * 8,
        bc4_bytes: blocks_w * blocks_h * 8,
    }
}

/// Channel name of the BC4 plane, for the report.
pub fn bc4_plane_name() -> &'static str {
    CHANNELS[BC4_PLANE].0
}

impl BlockModel {
    /// Diagnostic only: pack with the model's endpoints but the *encoder's*
    /// choice of selector (nearest palette colour to the ground truth). The gap
    /// against the model's own selectors says which half of the block
    /// prediction is costing the quality.
    pub fn encode_blocks_oracle_selectors(&self, mat: &Material) -> (Vec<u8>, Vec<u8>) {
        let w = mat.width as u32;
        let h = mat.height as u32;
        let blocks_w = w.div_ceil(4) as usize;
        let blocks_h = h.div_ceil(4) as usize;
        let rows: Vec<(Vec<u8>, Vec<u8>)> = (0..blocks_h)
            .into_par_iter()
            .map_init(
                || self.scratch(),
                |s, by| {
                    let by = by as u32;
                    let mut bc1 = Vec::with_capacity(blocks_w * 8);
                    let mut bc4 = Vec::with_capacity(blocks_w * 8);
                    for bx in 0..blocks_w as u32 {
                        let (ep, sep) = self.endpoints(bx, by, w, h, s, Weights::Quantised);
                        let mut sel1 = [0u8; 16];
                        let mut sel4 = [0u8; 16];
                        for i in 0..16usize {
                            let x = bx as usize * 4 + i % 4;
                            let y = by as usize * 4 + i / 4;
                            if x >= mat.width || y >= mat.height {
                                continue;
                            }
                            let gt = mat.texel(y * mat.width + x);
                            let mut best = 0usize;
                            let mut best_err = f32::INFINITY;
                            for pos in 0..4usize {
                                let mix = BC1_MIX[BC1_POS[pos] as usize];
                                let mut err = 0.0f32;
                                for c in 0..3 {
                                    let v = ep.c0[c] + (ep.c1[c] - ep.c0[c]) * mix;
                                    let d = v - gt[BC1_PLANE[c]];
                                    err += d * d;
                                }
                                if err < best_err {
                                    best_err = err;
                                    best = pos;
                                }
                            }
                            sel1[i] = BC1_POS[best];
                            let mut best4 = 0usize;
                            let mut best4_err = f32::INFINITY;
                            for pos in 0..8usize {
                                let mix = BC4_MIX[BC4_POS[pos] as usize];
                                let v = sep.c0 + (sep.c1 - sep.c0) * mix;
                                let d = v - gt[BC4_PLANE];
                                if d * d < best4_err {
                                    best4_err = d * d;
                                    best4 = pos;
                                }
                            }
                            sel4[i] = BC4_POS[best4];
                        }
                        bc1.extend_from_slice(&pack_bc1(&ep, &sel1));
                        bc4.extend_from_slice(&pack_bc4(&sep, &sel4));
                    }
                    (bc1, bc4)
                },
            )
            .collect();
        let mut out1 = Vec::with_capacity(blocks_w * blocks_h * 8);
        let mut out4 = Vec::with_capacity(blocks_w * blocks_h * 8);
        for (a, b) in rows {
            out1.extend_from_slice(&a);
            out4.extend_from_slice(&b);
        }
        (out1, out4)
    }
}
