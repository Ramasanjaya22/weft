//! BC1 reference encode and teacher.
//!
//! Two jobs, both diagnostics for the gate:
//!
//! 1. **Format ceiling.** The gate's baseline is BC6H. A plain BC1 encode of the
//!    same twelve channels says how much quality a BC1 output can carry at all:
//!    if the learned model lands near this and the bar is still missed, the
//!    output format is the binding constraint, not the model.
//! 2. **Teacher for the warm start.** The trainer initialises the two networks
//!    by regressing this encode, then trains on the real loss. That is an
//!    initialisation only; every reported number comes from the joint training.
//!
//! Per 4x4 block and triplet: the endpoint line is the principal axis of the
//! block's weighted RGB samples, the endpoints are the extremes along it,
//! quantised to RGB565 and 4-colour ordered, and each texel takes the palette
//! entry that minimises the gate's loss (weighted MSE plus the normal angular
//! term). Decoding goes through `latent_texture::bc1::decode_block`.

use latent_texture::bc1::{decode_block, expand565};

use crate::bc1sim::{pack565, MIX_ORDER, PALETTE_MIX};
use crate::channels::{CHANNEL_COUNT, TRIPLETS};
use crate::data::Material;
use crate::loss::{gt_unit_normal, ANG_WEIGHT, CHANNEL_WEIGHT};

/// One block's teacher values, per triplet.
#[derive(Clone, Copy)]
pub struct BlockTarget {
    pub c0: [[f32; 3]; 4],
    pub c1: [[f32; 3]; 4],
    /// Palette position per texel, 0..4 in `MIX_ORDER` order.
    pub j: [[u8; 16]; 4],
}

pub fn targets(mat: &Material) -> Vec<BlockTarget> {
    let w = mat.width;
    let h = mat.height;
    let mut out = Vec::with_capacity((w / 4) * (h / 4));
    for by in 0..h / 4 {
        for bx in 0..w / 4 {
            out.push(block_target(mat, bx, by));
        }
    }
    out
}

fn block_target(mat: &Material, bx: usize, by: usize) -> BlockTarget {
    let w = mat.width;
    let mut out = BlockTarget {
        c0: [[0.0; 3]; 4],
        c1: [[0.0; 3]; 4],
        j: [[0; 16]; 4],
    };
    for (t, tri) in TRIPLETS.iter().enumerate() {
        let texels: [[f32; 3]; 16] = std::array::from_fn(|i| {
            let x = bx * 4 + i % 4;
            let y = by * 4 + i / 4;
            let px = (y * w + x) * CHANNEL_COUNT;
            [
                mat.channels[px + tri[0]],
                mat.channels[px + tri[1]],
                mat.channels[px + tri[2]],
            ]
        });
        let weights = [
            CHANNEL_WEIGHT[tri[0]],
            CHANNEL_WEIGHT[tri[1]],
            CHANNEL_WEIGHT[tri[2]],
        ];
        // Weighted mean and principal axis (power iteration on the weighted
        // covariance).
        let mut mean = [0.0f32; 3];
        for v in &texels {
            for c in 0..3 {
                mean[c] += v[c];
            }
        }
        for c in 0..3 {
            mean[c] /= texels.len() as f32;
        }
        let mut cov = [[0.0f32; 3]; 3];
        for v in &texels {
            for a in 0..3 {
                for b in 0..3 {
                    cov[a][b] +=
                        (v[a] - mean[a]) * (v[b] - mean[b]) * weights[a].sqrt() * weights[b].sqrt();
                }
            }
        }
        let mut axis = [0.577, 0.577, 0.577];
        for _ in 0..12 {
            let mut next = [0.0f32; 3];
            for a in 0..3 {
                for b in 0..3 {
                    next[a] += cov[a][b] * axis[b];
                }
            }
            let len = (next[0] * next[0] + next[1] * next[1] + next[2] * next[2]).sqrt();
            if len < 1e-9 {
                next = [0.0, 0.0, 1.0];
            } else {
                for c in 0..3 {
                    next[c] /= len;
                }
            }
            axis = next;
        }
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for v in &texels {
            let d = (v[0] - mean[0]) * axis[0]
                + (v[1] - mean[1]) * axis[1]
                + (v[2] - mean[2]) * axis[2];
            lo = lo.min(d);
            hi = hi.max(d);
        }
        let e0 = [
            (mean[0] + axis[0] * lo).clamp(0.0, 1.0),
            (mean[1] + axis[1] * lo).clamp(0.0, 1.0),
            (mean[2] + axis[2] * lo).clamp(0.0, 1.0),
        ];
        let e1 = [
            (mean[0] + axis[0] * hi).clamp(0.0, 1.0),
            (mean[1] + axis[1] * hi).clamp(0.0, 1.0),
            (mean[2] + axis[2] * hi).clamp(0.0, 1.0),
        ];
        let mut p0 = pack565(e0);
        let mut p1 = pack565(e1);
        if p0 < p1 {
            std::mem::swap(&mut p0, &mut p1);
        } else if p0 == p1 {
            p0 = (p1 + 1).min(u16::MAX);
        }
        let c0 = expand565(p0);
        let c1 = expand565(p1);
        out.c0[t] = c0;
        out.c1[t] = c1;

        // Palette entry per texel, chosen against the gate's own loss.
        for i in 0..16 {
            let x = bx * 4 + i % 4;
            let y = by * 4 + i / 4;
            let px = y * w + x;
            let gt = mat.texel(px);
            let gt_n = gt_unit_normal(
                gt[crate::channels::NORMAL_X],
                gt[crate::channels::NORMAL_Y],
                mat.normal_z[px],
            );
            let mut best = 0u8;
            let mut best_loss = f32::INFINITY;
            for (k, &j) in MIX_ORDER.iter().enumerate() {
                let mix = PALETTE_MIX[j];
                let mut loss = 0.0f32;
                for c in 0..3 {
                    let v = c0[c] + (c1[c] - c0[c]) * mix;
                    let d = v - gt[tri[c]];
                    loss += CHANNEL_WEIGHT[tri[c]] * d * d;
                }
                if tri[0] == crate::channels::AO {
                    let nx = c0[1] + (c1[1] - c0[1]) * mix;
                    let ny = c0[2] + (c1[2] - c0[2]) * mix;
                    let (x2, y2) = (2.0 * nx - 1.0, 2.0 * ny - 1.0);
                    let z2 = (1.0 - x2 * x2 - y2 * y2).max(1e-6).sqrt();
                    let cos = (gt_n[0] * x2 + gt_n[1] * y2 + gt_n[2] * z2).clamp(-1.0, 1.0);
                    loss += ANG_WEIGHT * (1.0 - cos) * CHANNEL_COUNT as f32;
                }
                if loss < best_loss {
                    best_loss = loss;
                    best = k as u8;
                }
            }
            out.j[t][i] = best;
        }
    }
    out
}

/// Decode the teacher's own blocks, through the repo's BC1 decoder.
pub fn decode_targets(targets: &[BlockTarget], width: usize, height: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; width * height * CHANNEL_COUNT];
    let blocks_w = width / 4;
    for (index, block) in targets.iter().enumerate() {
        let bx = index % blocks_w;
        let by = index / blocks_w;
        for (t, tri) in TRIPLETS.iter().enumerate() {
            let mut indices = 0u32;
            for i in 0..16 {
                let j = block.j[t][i] as usize;
                // Mix position 0..4 back to the BC1 palette index.
                indices |= (MIX_ORDER[j] as u32) << (2 * i);
            }
            let mut raw = [0u8; 8];
            raw[0..2].copy_from_slice(&pack565(block.c0[t]).to_le_bytes());
            raw[2..4].copy_from_slice(&pack565(block.c1[t]).to_le_bytes());
            raw[4..8].copy_from_slice(&indices.to_le_bytes());
            let texels = decode_block(&raw);
            for i in 0..16 {
                let x = bx * 4 + i % 4;
                let y = by * 4 + i / 4;
                for c in 0..3 {
                    out[(y * width + x) * CHANNEL_COUNT + tri[c]] = texels[i][c];
                }
            }
        }
    }
    out
}

/// Bytes one BC1 copy of the four triplets would take at this resolution.
pub fn stored_bytes(width: usize, height: usize) -> usize {
    width.div_ceil(4) * height.div_ceil(4) * 8 * TRIPLETS.len()
}
