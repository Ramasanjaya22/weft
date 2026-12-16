//! How much would predicting normal_z from normal_x and normal_y buy?
//!
//! For each 4x4 BC4 block of normal_z, compare the geometric coding cost of
//! the stored index under (a) a constant guess, (b) the cross-channel guess
//! `z = sqrt(1 - x^2 - y^2)`, and report the prediction error.

use std::path::Path;

use anyhow::{Context, Result};
use ntc_lossless::{texels, Format, Level};

use crate::cm_audit::geo_weight;
use crate::source::MaterialStream;

fn plane(level: &Level) -> Result<Vec<u8>> {
    let rgba = texels(Format::Bc4, level)?;
    Ok((0..rgba.len() / 4).map(|i| rgba[i * 4]).collect())
}

/// `(cost with constant guess, cost with cross guess, mean squared error)`
/// in bits per block and 8-bit steps.
fn costs(level: &Level, x: &[u8], y: &[u8]) -> Result<(f64, f64, f64)> {
    let k = 3usize;
    let n = 1usize << k;
    let bw = level.blocks_wide();
    let bh = level.blocks_high();
    let blocks = level.blocks.as_chunks::<8>().0;
    let mut constant = 0.0;
    let mut cross = 0.0;
    let mut err_sq = 0.0;
    let mut count = 0u64;
    for by in 0..bh {
        for bx in 0..bw {
            let block = &blocks[by * bw + bx];
            let pal = Format::Bc4.palette(Format::Bc4.endpoints(block));
            let pal8: Vec<f64> = (0..n)
                .map(|i| (pal[i].color[0] as f64 * 256.0) / 35.0)
                .collect();
            let mean = pal8.iter().sum::<f64>() / n as f64;
            for t in 0..16 {
                let idx = Format::Bc4.index(block, t);
                let tx = bx * 4 + (t & 3);
                let ty = by * 4 + (t >> 2);
                let at = ty * level.width as usize + tx;
                let px = (f64::from(x[at]) - 127.5) / 127.5;
                let py = (f64::from(y[at]) - 127.5) / 127.5;
                let pz = (1.0 - px * px - py * py).max(0.0).sqrt();
                let guess = (pz * 127.5 + 127.5) * 256.0;
                let mut wc = [1u64; 8];
                let mut wg = [1u64; 8];
                for i in 0..n {
                    let dc = (pal8[i] - mean).powi(2) as u64 >> 16;
                    let dg = (pal8[i] - guess).powi(2) as u64 >> 16;
                    wc[i] = geo_weight(dc.min(1023) as usize);
                    wg[i] = geo_weight(dg.min(1023) as usize);
                }
                let sc: f64 = wc[..n].iter().sum::<u64>() as f64;
                let sg: f64 = wg[..n].iter().sum::<u64>() as f64;
                constant -= (wc[idx] as f64 / sc).log2();
                cross -= (wg[idx] as f64 / sg).log2();
                let e = (pal8[idx] / 256.0) - (guess / 256.0);
                err_sq += e * e;
                count += 1;
            }
        }
    }
    let b = (count as f64 / 16.0).max(1.0);
    Ok((constant / b, cross / b, (err_sq / count as f64).sqrt()))
}

pub fn cmd_cm_normal(args: &[String], cache_dir: &Path) -> Result<()> {
    let only = args
        .windows(2)
        .find(|w| w[0] == "--only")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "tune".into());
    let limit: usize = args
        .windows(2)
        .find(|w| w[0] == "--limit")
        .map(|w| w[1].parse().unwrap_or(3))
        .unwrap_or(3);
    let paths = crate::cache_paths(cache_dir)?;
    let mut seen = 0;
    println!("material\tlevel\tconstant_bits\tcross_bits\trmse");
    for p in &paths {
        let m: MaterialStream = crate::cache::read_cache(p)
            .with_context(|| format!("cache {}", p.display()))?;
        if m.split != only {
            continue;
        }
        let find = |name: &str| m.textures.iter().find(|t| t.channel == name);
        let (Some(nx), Some(ny), Some(nz)) = (find("normal_x"), find("normal_y"), find("normal_z"))
        else {
            continue;
        };
        for (li, level) in nz.levels.iter().enumerate().take(3) {
            let xp = plane(&nx.levels[li])?;
            let yp = plane(&ny.levels[li])?;
            let (constant, cross, rmse) = costs(level, &xp, &yp)?;
            println!(
                "{}\t{}\t{:.1}\t{:.1}\t{:.2}",
                m.name, li, constant, cross, rmse
            );
        }
        seen += 1;
        if seen >= limit {
            break;
        }
    }
    Ok(())
}
