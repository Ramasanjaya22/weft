//! The five gate metrics.
//!
//! Everything is evaluated on decoded `[texel * 12 + channel]` images against
//! the uncompressed material at the same mip, over a chosen texel set (all
//! texels, or only the held-out ones).

use crate::channels::{CHANNELS, CHANNEL_COUNT, MASK_G, MASK_R, NORMAL_X, NORMAL_Y};
use crate::data::Material;

#[derive(Clone, Debug)]
pub struct Metrics {
    pub psnr: [f64; CHANNEL_COUNT],
    pub psnr_mean: f64,
    pub normal_mean_deg: f64,
    pub normal_p99_deg: f64,
    pub mask_iou: f64,
    pub bbgr: f64,
}

impl Metrics {
    pub fn format_lines(&self) -> Vec<String> {
        let mut v = Vec::new();
        v.push(format!(
            "PSNR mean {:.3} dB   normal mean {:.2} deg   p99 {:.2} deg   mask IoU {:.4}   BBGR {:.4}",
            self.psnr_mean, self.normal_mean_deg, self.normal_p99_deg, self.mask_iou, self.bbgr
        ));
        for (i, (name, _, _)) in CHANNELS.iter().enumerate() {
            v.push(format!("    {:<13} {:>8.3} dB", name, self.psnr[i]));
        }
        v
    }
}

pub fn evaluate(decoded: &[f32], material: &Material, held_out_only: bool) -> Metrics {
    evaluate_with_normal_z(decoded, material, &material.normal_z, held_out_only)
}

/// Same as [`evaluate`], with the stored `normal_z` supplied by the caller
/// (the BC6H baseline decodes its own).
pub fn evaluate_with_normal_z(
    decoded: &[f32],
    material: &Material,
    normal_z: &[f32],
    held_out_only: bool,
) -> Metrics {
    let mut sse = [0.0f64; CHANNEL_COUNT];
    let mut counted = 0usize;
    for t in 0..material.texels() {
        if held_out_only && !material.held_out[t] {
            continue;
        }
        counted += 1;
        let gt = material.texel(t);
        let p = &decoded[t * CHANNEL_COUNT..t * CHANNEL_COUNT + CHANNEL_COUNT];
        for c in 0..CHANNEL_COUNT {
            let d = f64::from(p[c] - gt[c]);
            sse[c] += d * d;
        }
    }
    let mut pr_avgs = [0.0f64; CHANNEL_COUNT];
    for c in 0..CHANNEL_COUNT {
        let mse = sse[c] / counted.max(1) as f64;
        pr_avgs[c] = if mse > 0.0 {
            10.0 * (1.0 / mse).log10()
        } else {
            f64::INFINITY
        };
    }
    let psnr_mean = pr_avgs.iter().sum::<f64>() / CHANNEL_COUNT as f64;

    let (normal_mean_deg, normal_p99_deg) =
        angular_errors(decoded, material, normal_z, held_out_only);
    let mask_iou = mask_iou(decoded, material, held_out_only);
    let bbgr = bbgr(decoded, material, held_out_only);

    let mut psnr = [0.0f64; CHANNEL_COUNT];
    psnr.copy_from_slice(&pr_avgs);
    Metrics {
        psnr,
        psnr_mean,
        normal_mean_deg,
        normal_p99_deg,
        mask_iou,
        bbgr,
    }
}

fn normal_vectors(px: f32, py: f32, pz: f32) -> [f32; 3] {
    let x = 2.0 * px - 1.0;
    let y = 2.0 * py - 1.0;
    let z = 2.0 * pz - 1.0;
    let l = (x * x + y * y + z * z).sqrt().max(1e-8);
    [x / l, y / l, z / l]
}

/// The model stores only `normal_x`/`normal_y`; `z` is reconstructed on the
/// unit hemisphere. The baseline is measured through the same reconstruction
/// so the two numbers are comparable.
fn reconstructed_normal(px: f32, py: f32) -> [f32; 3] {
    let x = 2.0 * px - 1.0;
    let y = 2.0 * py - 1.0;
    let z = (1.0 - x * x - y * y).max(0.0).sqrt();
    let l = (x * x + y * y + z * z).sqrt().max(1e-8);
    [x / l, y / l, z / l]
}

fn angular_errors(
    decoded: &[f32],
    material: &Material,
    normal_z: &[f32],
    held_out_only: bool,
) -> (f64, f64) {
    let mut angles = Vec::new();
    for t in 0..material.texels() {
        if held_out_only && !material.held_out[t] {
            continue;
        }
        let gt = material.texel(t);
        let p = &decoded[t * CHANNEL_COUNT..t * CHANNEL_COUNT + CHANNEL_COUNT];
        let g = normal_vectors(gt[NORMAL_X], gt[NORMAL_Y], normal_z[t]);
        let m = reconstructed_normal(p[NORMAL_X], p[NORMAL_Y]);
        let dot = (g[0] * m[0] + g[1] * m[1] + g[2] * m[2]).clamp(-1.0, 1.0);
        angles.push(dot.acos().to_degrees() as f64);
    }
    if angles.is_empty() {
        return (0.0, 0.0);
    }
    let mean = angles.iter().sum::<f64>() / angles.len() as f64;
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p99 = angles[((angles.len() - 1) as f64 * 0.99).round() as usize];
    (mean, p99)
}

fn mask_iou(decoded: &[f32], material: &Material, held_out_only: bool) -> f64 {
    let mut out = 0.0;
    for c in [MASK_R, MASK_G] {
        let (mut inter, mut uni) = (0u64, 0u64);
        for t in 0..material.texels() {
            if held_out_only && !material.held_out[t] {
                continue;
            }
            let g = material.channels[t * CHANNEL_COUNT + c] >= 0.5;
            let p = decoded[t * CHANNEL_COUNT + c] >= 0.5;
            if g && p {
                inter += 1;
            }
            if g || p {
                uni += 1;
            }
        }
        out += if uni == 0 {
            1.0
        } else {
            inter as f64 / uni as f64
        };
    }
    out / 2.0
}

/// Block-boundary gradient ratio, normalised by the ground truth:
/// `(border/inside)_decoded / (border/inside)_gt`, averaged over the 12
/// channels. Values above 1 mean block seams the source does not have.
fn bbgr(decoded: &[f32], material: &Material, held_out_only: bool) -> f64 {
    let w = material.width;
    let h = material.height;
    let scope = |t: usize| !held_out_only || material.held_out[t];
    let mut total = 0.0;
    let mut counted = 0;
    for c in 0..CHANNEL_COUNT {
        let mut acc = [[0.0f64; 2], [0.0f64; 2]]; // [decoded, gt][border, inside]
        let mut cnt = [[0u64; 2], [0u64; 2]];
        for y in 0..h {
            for x in 0..w {
                let t = y * w + x;
                if !scope(t) {
                    continue;
                }
                if x > 0 {
                    let boundary = x % 4 == 0;
                    let k = usize::from(boundary);
                    let e = (decoded[t * CHANNEL_COUNT + c] - decoded[(t - 1) * CHANNEL_COUNT + c])
                        .abs();
                    let g = (material.channels[t * CHANNEL_COUNT + c]
                        - material.channels[(t - 1) * CHANNEL_COUNT + c])
                        .abs();
                    acc[0][k] += f64::from(e);
                    acc[1][k] += f64::from(g);
                    cnt[0][k] += 1;
                    cnt[1][k] += 1;
                }
                if y > 0 {
                    let boundary = y % 4 == 0;
                    let k = usize::from(boundary);
                    let up = t - w;
                    let e =
                        (decoded[t * CHANNEL_COUNT + c] - decoded[up * CHANNEL_COUNT + c]).abs();
                    let g = (material.channels[t * CHANNEL_COUNT + c]
                        - material.channels[up * CHANNEL_COUNT + c])
                        .abs();
                    acc[0][k] += f64::from(e);
                    acc[1][k] += f64::from(g);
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
            let border = mean(which, 0);
            if inside <= 1e-12 {
                1.0
            } else {
                border / inside
            }
        };
        let gt = ratio(1);
        if gt <= 1e-12 {
            continue;
        }
        total += ratio(0) / gt;
        counted += 1;
    }
    if counted == 0 {
        1.0
    } else {
        total / counted as f64
    }
}
