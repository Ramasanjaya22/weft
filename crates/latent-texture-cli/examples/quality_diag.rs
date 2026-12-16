//! Measurement diagnostic: per-channel NTC errors with argmax and latent
//! coverage, and per-texture BC6H quality/statistics. Read-only.

use anyhow::Result;
use latent_texture::bc6::Bc6File;
use latent_texture::latent::LatentSet;
use latent_texture::material::{CHANNELS, CHANNEL_COUNT};
use latent_texture::mlp::Mlp;
use latent_texture::texbin::TexBin;
use latent_texture_vk::{Backend, GpuDecoder};

const W: u32 = 4096;
const H: u32 = 4096;
const BAND: u32 = 128;

#[derive(Default, Clone)]
struct Stat {
    sse: f64,
    max: f32,
    max_at: Option<(u32, u32)>,
    max_ref: f32,
    max_est: f32,
    n: u64,
}

impl Stat {
    fn add(&mut self, x: u32, y: u32, e: f32, reference: f32, estimate: f32) {
        self.sse += f64::from(e) * f64::from(e);
        if e.abs() > self.max {
            self.max = e.abs();
            self.max_at = Some((x, y));
            self.max_ref = reference;
            self.max_est = estimate;
        }
        self.n += 1;
    }
    fn psnr(&self) -> f64 {
        let mse = self.sse / self.n as f64;
        if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (1.0 / mse).log10()
        }
    }
}

fn main() -> Result<()> {
    let dir = latent_texture::data::michel_dir();
    let lat = LatentSet::open(dir.join("bc1_mip"), 0)?;
    let mlp = Mlp::open(dir.join("bc1_mip/mlp_0.bin"))?;
    let gpu = GpuDecoder::new()?;
    let (path, reason) = gpu.chosen(Backend::Auto)?;
    println!("device {} path {path} ({reason})", gpu.info.device_name);
    let tex: [TexBin; 5] = (0..5)
        .map(|i| TexBin::open(dir.join(format!("uncompressed/tex{i}.tex_bin"))))
        .collect::<std::result::Result<Vec<_>, _>>()?
        .try_into()
        .expect("5");
    let bc6: [Bc6File; 5] = (0..5)
        .map(|i| Bc6File::open(dir.join(format!("bc6/tex{i}.bc6"))))
        .collect::<std::result::Result<Vec<_>, _>>()?
        .try_into()
        .expect("5");
    let offsets: [[f32; 2]; 4] = [
        lat.textures[0].uv_offset,
        lat.textures[1].uv_offset,
        lat.textures[2].uv_offset,
        lat.textures[3].uv_offset,
    ];

    let mut all = vec![Stat::default(); CHANNEL_COUNT];
    let mut inside = vec![Stat::default(); CHANNEL_COUNT];
    let mut outside = vec![Stat::default(); CHANNEL_COUNT];
    let mut n_inside = 0u64;
    let mut n_outside = 0u64;
    let mut top_thickness: Vec<(f32, u32, u32, f32, f32)> = Vec::new();
    // per texture (index) per channel (r,g,b) BC6H stats
    let mut bc6_stat = vec![vec![Stat::default(); 3]; 5];
    let mut content_mean = vec![[0.0f64; 3]; 5];
    let mut content_var = vec![[0.0f64; 3]; 5];
    let mut content_grad = vec![[0.0f64; 3]; 5];
    let mut content_n = 0u64;

    let mut y = 0u32;
    while y < H {
        let rows = (H - y).min(BAND);
        let job = gpu.prepare(&lat, &mlp, 0, W, rows, 0, y, W, H, Backend::Auto)?;
        let ntc = job.run()?;
        let mut band_rows: [Vec<u8>; 5] =
            [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for i in 0..5 {
            band_rows[i] = tex[i].read_rows(0, y, rows)?;
        }
        let mut dec: [Vec<f32>; 5] = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for i in 0..5 {
            dec[i] = bc6[i].decode_block_rows_rgba_f32(0, y / 4, rows / 4)?;
        }

        for row in 0..rows {
            for x in 0..W {
                let pix = (row * W + x) as usize;
                let mut est = [0.0f32; CHANNEL_COUNT];
                est.copy_from_slice(&ntc[pix * 16..pix * 16 + CHANNEL_COUNT]);
                let mut reference = [0.0f32; CHANNEL_COUNT];
                for (c, ch) in CHANNELS.iter().enumerate() {
                    let idx = ((row as usize * W as usize + x as usize) * 4) + ch.component;
                    reference[c] = band_rows[ch.texture][idx] as f32 / 255.0;
                }
                let u = (x as f32 + 0.5) / W as f32;
                let v = (y + row) as f32;
                let v = (v + 0.5) / H as f32;
                let covered = offsets
                    .iter()
                    .all(|o| (u + o[0]) <= 1.0 && (v + o[1]) <= 1.0);
                if covered {
                    n_inside += 1;
                } else {
                    n_outside += 1;
                }
                for c in 0..CHANNEL_COUNT {
                    let e = est[c] - reference[c];
                    if c == 12 && e.abs() > 0.5 {
                        top_thickness.push((e.abs(), x, y + row, reference[c], est[c]));
                    }
                    all[c].add(x, y + row, e, reference[c], est[c]);
                    if covered {
                        inside[c].add(x, y + row, e, reference[c], est[c]);
                    } else {
                        outside[c].add(x, y + row, e, reference[c], est[c]);
                    }
                }
                // BC6H per texture, RGB only (no alpha in BC6H).
                for i in 0..5 {
                    for c in 0..3 {
                        let idx = ((row as usize * W as usize + x as usize) * 4) + c;
                        let r = band_rows[i][idx] as f32 / 255.0;
                        let d = dec[i][idx];
                        bc6_stat[i][c].add(x, y + row, d - r, r, d);
                    }
                }
                // Content statistics from the uncompressed data.
                for i in 0..5 {
                    for c in 0..3 {
                        let idx = ((row as usize * W as usize + x as usize) * 4) + c;
                        let val = band_rows[i][idx] as f64 / 255.0;
                        content_mean[i][c] += val;
                        content_var[i][c] += val * val;
                        if x + 1 < W {
                            let idx2 = ((row as usize * W as usize + x as usize + 1) * 4) + c;
                            content_grad[i][c] +=
                                (band_rows[i][idx2] as f64 - band_rows[i][idx] as f64).abs()
                                    / 255.0;
                        }
                    }
                }
                if row + 1 < rows {
                    for i in 0..5 {
                        for c in 0..3 {
                            let idx = ((row as usize * W as usize + x as usize) * 4) + c;
                            let idx2 = (((row as usize + 1) * W as usize + x as usize) * 4) + c;
                            content_grad[i][c] +=
                                (band_rows[i][idx2] as f64 - band_rows[i][idx] as f64).abs()
                                    / 255.0;
                        }
                    }
                }
                if row == 0 && x == 0 {
                    content_n += 1;
                }
            }
        }
        y += rows;
    }

    println!(
        "texels: inside {n_inside}, outside {n_outside}, total {}",
        n_inside + n_outside
    );
    let overall = |stats: &[Stat]| -> f64 {
        let sse: f64 = stats.iter().map(|s| s.sse).sum();
        let n: u64 = stats.iter().map(|s| s.n).sum();
        let mse = sse / n as f64;
        if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (1.0 / mse).log10()
        }
    };
    println!(
        "overall NTC PSNR: all {:.6} dB over {} samples; inside {:.6} dB over {}; outside {:.6} dB over {}",
        overall(&all),
        all[0].n * CHANNEL_COUNT as u64,
        overall(&inside),
        inside[0].n * CHANNEL_COUNT as u64,
        overall(&outside),
        outside[0].n * CHANNEL_COUNT as u64
    );
    println!("\nNTC per channel (whole texture / inside / outside):");
    println!(
        "{:<13} {:>8} {:>9} {:>9} {:>9} {:>8} {:>9}",
        "channel", "all dB", "max", "in dB", "out dB", "max @", "in?"
    );
    for c in 0..CHANNEL_COUNT {
        let at = all[c].max_at.unwrap_or((0, 0));
        let u = (at.0 as f32 + 0.5) / W as f32;
        let v = (at.1 as f32 + 0.5) / H as f32;
        let covered = offsets
            .iter()
            .all(|o| (u + o[0]) <= 1.0 && (v + o[1]) <= 1.0);
        println!(
            "{:<13} {:>8.3} {:>9.6} {:>9.3} {:>9.3} {:>8} {:>9}",
            CHANNELS[c].name,
            all[c].psnr(),
            all[c].max,
            inside[c].psnr(),
            outside[c].psnr(),
            format!("{:.0},{:.0}", at.0, at.1),
            if covered { "inside" } else { "outside" }
        );
    }
    for c in 0..CHANNEL_COUNT {
        if c == 12 {
            println!(
                "thickness max: texel ({}, {}) uv ({:.8}, {:.8}) ref {:.6} est {:.6} err {:.6}",
                all[c].max_at.unwrap().0,
                all[c].max_at.unwrap().1,
                (all[c].max_at.unwrap().0 as f32 + 0.5) / W as f32,
                (all[c].max_at.unwrap().1 as f32 + 0.5) / H as f32,
                all[c].max_ref,
                all[c].max_est,
                all[c].max
            );
        }
    }
    top_thickness.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    top_thickness.truncate(5);
    println!("thickness |err| > 0.5 (top {}):", top_thickness.len());
    for (e, x, y, r, v) in &top_thickness {
        let u = (*x as f32 + 0.5) / W as f32;
        let vv = (*y as f32 + 0.5) / H as f32;
        let covered = offsets
            .iter()
            .all(|o| (u + o[0]) <= 1.0 && (vv + o[1]) <= 1.0);
        println!(
            "  ({x},{y}) uv ({u:.8},{vv:.8}) ref {r:.6} est {v:.6} err {e:.6} {}",
            if covered { "inside" } else { "outside" }
        );
    }

    println!("\nuncompressed per-texture BC6H (RGB only; alpha is not in BC6H):");
    println!(
        "{:<6} {:<2} {:>7} {:>7} {:>7} {:>8} {:>9} {:>8}",
        "tex", "ch", "mean", "std", "grad", "BC6 dB", "BC6 max", "n"
    );
    for i in 0..5 {
        for c in 0..3 {
            let n = (W as u64) * (H as u64);
            let mean = content_mean[i][c] / n as f64;
            let var = (content_var[i][c] / n as f64) - mean * mean;
            let grad = content_grad[i][c] / n as f64;
            println!(
                "{:<6} {:<2} {:>7.4} {:>7.4} {:>7.5} {:>8.3} {:>9.6} {:>8}",
                format!("tex{i}"),
                ["r", "g", "b"][c],
                mean,
                var.max(0.0).sqrt(),
                grad,
                bc6_stat[i][c].psnr(),
                bc6_stat[i][c].max,
                bc6_stat[i][c].n
            );
        }
    }
    let _ = content_n;
    let _ = path;
    Ok(())
}
