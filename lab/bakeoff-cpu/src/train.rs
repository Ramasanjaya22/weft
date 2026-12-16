//! Training schedule: random 4x4 blocks per step, progressive grid levels,
//! Adam on the grids and on both MLPs.

use std::time::Instant;

use rayon::prelude::*;

use crate::data::Material;
use crate::grid::SplitMix64;
use crate::model::{LocalGrads, Model};

pub struct TrainLog {
    pub step: usize,
    pub levels: usize,
    pub loss: f32,
    pub held_out_psnr: Option<f64>,
    pub secs: f64,
}

fn add_grads(dst: &mut LocalGrads, src: &LocalGrads) {
    for (d, s) in dst.ep_w.iter_mut().zip(&src.ep_w) {
        for (x, y) in d.iter_mut().zip(s) {
            *x += y;
        }
    }
    for (d, s) in dst.ep_b.iter_mut().zip(&src.ep_b) {
        for (x, y) in d.iter_mut().zip(s) {
            *x += y;
        }
    }
    for (d, s) in dst.col_w.iter_mut().zip(&src.col_w) {
        for (x, y) in d.iter_mut().zip(s) {
            *x += y;
        }
    }
    for (d, s) in dst.col_b.iter_mut().zip(&src.col_b) {
        for (x, y) in d.iter_mut().zip(s) {
            *x += y;
        }
    }
}

/// Train `model` on `mat`. `eval_every` decodes the held-out texels for a
/// progress number when non-zero.
/// Progressive level schedule: start at three levels, then spend
/// `steps_per_level * k` steps on the k-th finer level, so the finest grids get
/// the most training.
fn schedule_level(step: usize, max_levels: usize, steps_per_level: usize) -> usize {
    if max_levels <= 3 {
        return max_levels;
    }
    let stages = max_levels - 3; // number of level-ups
    let total_weight: usize = (1..=stages).sum();
    let budget = steps_per_level * total_weight.max(1);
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

pub fn train(model: &mut Model, mat: &Material, eval_every: usize) -> Vec<TrainLog> {
    let start = Instant::now();
    let blocks_w = (mat.width / 4) as u32;
    let blocks_h = (mat.height / 4) as u32;
    let mut rng = SplitMix64::new(0x5eed_1234);
    let total_steps = model.cfg.total_steps();
    debug_assert!(model.cfg.steps_per_level > 0);
    let max_levels = model.colour_grid.sizes.len();
    let mut logs = Vec::new();
    let mut loss_window = 0.0f64;
    let mut loss_texels = 0u64;

    for step in 1..=total_steps {
        let levels = schedule_level(step, max_levels, model.cfg.steps_per_level);
        model.set_levels(levels);
        // Cosine decay with a floor, so the last levels are not still moving.
        let progress = step as f32 / total_steps.max(1) as f32;
        let decay = 0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        model.set_lr(model.cfg.grid_lr * decay, model.cfg.mlp_lr * decay);
        // Anneal the BC1 output quantisation in over the first third, so the
        // endpoints and indices are not asked to snap from step one.
        model.quant_alpha = (step as f32 / (total_steps as f32 * 0.33).max(1.0)).min(1.0);

        let batch: Vec<(u32, u32)> = (0..model.cfg.batch_blocks)
            .map(|_| (rng.below(blocks_w), rng.below(blocks_h)))
            .collect();

        model.zero_reduced_grads();
        let (grads, loss, texels) = batch
            .par_chunks(8)
            .fold(
                || (model.scratch(), model.local_grads(), 0.0f64, 0u64),
                |(mut s, mut g, mut loss, mut texels), chunk| {
                    for &(bx, by) in chunk {
                        let (l, n) = model.train_block(bx, by, mat, &mut g, &mut s);
                        loss += f64::from(l);
                        texels += u64::from(n);
                    }
                    (s, g, loss, texels)
                },
            )
            .map(|(_, g, loss, texels)| (g, loss, texels))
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
        loss_texels += texels;
        let log_due = step % 200 == 0 || step == 1;
        if log_due {
            let mean_loss = (loss_window / loss_texels.max(1) as f64) as f32;
            let held_out_psnr = if eval_every > 0 && step % eval_every == 0 {
                let decoded =
                    model.decode(mat.width, mat.height, crate::model::Fidelity::Quantised);
                let m = crate::metrics::evaluate(&decoded, mat, true);
                Some(m.psnr_mean)
            } else {
                None
            };
            let entry = TrainLog {
                step,
                levels,
                loss: mean_loss,
                held_out_psnr,
                secs: start.elapsed().as_secs_f64(),
            };
            println!(
                "  step {:>5}/{}  levels {}  loss {:.6}{}  {:>6.1}s",
                entry.step,
                total_steps,
                entry.levels,
                entry.loss,
                entry
                    .held_out_psnr
                    .map(|p| format!("  held-out PSNR {p:.3} dB"))
                    .unwrap_or_default(),
                entry.secs
            );
            logs.push(entry);
            loss_window = 0.0;
            loss_texels = 0;
        }
    }
    model.quant_alpha = 1.0;
    println!("  train wall clock {:.1}s", start.elapsed().as_secs_f64());
    logs
}
