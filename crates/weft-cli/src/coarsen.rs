//! `weft sel-coarsen`: rewrite the BC1 latent blocks of a `.weft`/`.tsnc` so that a chosen
//! fraction of blocks uses only endpoint selectors (indices 0/1), which is what the split-stream
//! packer compresses best.
//!
//! This is a **lossy** transform of the latent blocks (the file keeps its layout, only index bits
//! change), so it is a separate command and never part of `pack`. A block is coarsened only when
//! the mean squared RGB error it adds stays under `--max-mse`; blocks that are already
//! endpoint-only, or whose endpoints are equal (`c0 == c1`, decoder ignores the selectors), are
//! left untouched. With `--max-mse 0` the command is a no-op on blocks whose interior selectors
//! are actually used.
//!
//! Coarsening a block means replacing every interior selector (`2`, `3` in four-colour mode) with
//! the nearer of the two endpoints (`0`/`1`), so the index stream of that block only carries one
//! significant bit per texel. `weft pack` then compresses such blocks far better: the `0x55`
//! index pattern is what zstd sees for an endpoint-only block.

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use clap::Args;

use weft::tsnc::bc1_texel;

use crate::pack::{locate_tsnc, plan_segments, Planned, TRANSFORM_BTRANS5};

#[derive(Args)]
pub(crate) struct SelCoarsenArgs {
    /// Input `.weft` container or bare `.tsnc` bundle.
    pub input: PathBuf,
    /// Output path (the file keeps its exact byte layout; only BC1 selector bits change).
    #[arg(short, long)]
    pub out: Option<PathBuf>,
    /// Maximum mean squared RGB error per texel (0..65025) that coarsening one block may add.
    /// 0 keeps only blocks whose interior selectors are already unused.
    #[arg(long, default_value_t = 0.0)]
    pub max_mse: f32,
    /// Also refit the two endpoints of every coarsened block to the block's original decoded
    /// colours (least squares, then the same RGB565 quantizer), which recovers part of the error.
    #[arg(long)]
    pub fit_endpoints: bool,
    /// Print per-latent counts.
    #[arg(long)]
    pub verbose: bool,
}

/// Decoded texel of one 8-byte BC1 block.
fn texels(block: &[u8]) -> [[u8; 3]; 16] {
    std::array::from_fn(|t| bc1_texel(block, t as u32))
}

/// Result of one block decision.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Outcome {
    /// The block was rewritten to endpoint-only selectors.
    pub changed: bool,
    /// Squared RGB error the rewrite adds, summed over the 16 texels.
    pub error: f64,
}

/// Rewrite one block in place when the added error stays under `max_mse` (mean squared RGB error
/// per texel). Blocks that are already endpoint-only, in three-colour mode (`c0 <= c1`, where
/// index 3 means transparent black), or with equal endpoints are left untouched.
pub(crate) fn coarsen_block(block: &mut [u8], max_mse: f32, fit_endpoints: bool) -> Outcome {
    let skip = Outcome::default();
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    if c0 <= c1 {
        return skip;
    }
    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    if indices & 0xAAAA_AAAA == 0 {
        return skip;
    }
    let old = texels(block);
    // `bc1_texel` decodes a *texel*; endpoints are texels 0 and 1 of an all-0 / all-1 block.
    let e0 = texels(&make_block(c0, c1, &[0u32; 16]))[0];
    let e1 = texels(&make_block(c0, c1, &[1u32; 16]))[0];
    let mut codes = [0u32; 16];
    let mut changed = false;
    for t in 0..16 {
        let code = (indices >> (2 * t)) & 3;
        if code < 2 {
            codes[t] = code;
            continue;
        }
        // Interior selector: take the endpoint nearer to the colour this texel decodes to now.
        let d0: i32 = (0..3)
            .map(|c| {
                let d = i32::from(old[t][c]) - i32::from(e0[c]);
                d * d
            })
            .sum();
        let d1: i32 = (0..3)
            .map(|c| {
                let d = i32::from(old[t][c]) - i32::from(e1[c]);
                d * d
            })
            .sum();
        codes[t] = u32::from(d1 < d0);
        changed = true;
    }
    if !changed {
        return skip;
    }
    let keep = make_block(c0, c1, &codes);
    let mut best = (block_error(&old, &keep), keep);
    if fit_endpoints {
        let (f0, f1, fcodes) = refit(c0, c1, &old, &codes);
        let fitted = make_block(f0, f1, &fcodes);
        let err = block_error(&old, &fitted);
        if err < best.0 {
            best = (err, fitted);
        }
    }
    if best.0 / 48.0 > f64::from(max_mse) {
        return skip;
    }
    block.copy_from_slice(&best.1);
    Outcome {
        changed: true,
        error: best.0,
    }
}

fn make_block(c0: u16, c1: u16, codes: &[u32; 16]) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    let mut indices = 0u32;
    for (t, &code) in codes.iter().enumerate() {
        indices |= code << (2 * t);
    }
    out[4..8].copy_from_slice(&indices.to_le_bytes());
    out
}

fn block_error(old: &[[u8; 3]; 16], block: &[u8; 8]) -> f64 {
    let new = texels(block);
    let mut error = 0f64;
    for t in 0..16 {
        for c in 0..3 {
            let d = f64::from(old[t][c]) - f64::from(new[t][c]);
            error += d * d;
        }
    }
    error
}

/// Least-squares refit of the two endpoints for fixed endpoint-only selectors, quantized with the
/// same RGB565 grid the exporter uses for RDO-4 (low two bits of every channel cleared). Returns
/// the endpoints and the codes after any endpoint-order swap.
fn refit(c0: u16, c1: u16, old: &[[u8; 3]; 16], codes: &[u32; 16]) -> (u16, u16, [u32; 16]) {
    let mut sum = [[0f32; 3]; 2];
    let mut count = [0u32; 2];
    for t in 0..16 {
        let g = codes[t] as usize;
        count[g] += 1;
        for c in 0..3 {
            sum[g][c] += f32::from(old[t][c]);
        }
    }
    let mut mean = [[0f32; 3]; 2];
    for g in 0..2 {
        for c in 0..3 {
            mean[g][c] = if count[g] == 0 {
                0.0
            } else {
                sum[g][c] / count[g] as f32
            };
        }
    }
    // A group with no texels cannot be fitted; keep that endpoint at its current colour.
    if count[0] == 0 {
        mean[0] = unpack565(c0);
    }
    if count[1] == 0 {
        mean[1] = unpack565(c1);
    }
    let bits = [5u32, 6, 5];
    let quantize = |v: f32, bits: u32| -> u32 {
        let scale = 1u32 << bits;
        ((v / 255.0 * scale as f32).floor().max(0.0) as u32).min(scale - 1)
    };
    let pack565 = |v: [f32; 3]| -> u16 {
        let q: [u32; 3] = std::array::from_fn(|c| {
            let q = quantize(v[c], bits[c]);
            (q >> 2) << 2
        });
        ((q[0] << 11) | (q[1] << 5) | q[2]) as u16
    };
    let (mut n0, mut n1) = (pack565(mean[0]), pack565(mean[1]));
    let mut out = *codes;
    if n0 < n1 {
        std::mem::swap(&mut n0, &mut n1);
        for code in &mut out {
            *code ^= 1;
        }
    }
    (n0, n1, out)
}

fn unpack565(c: u16) -> [f32; 3] {
    let r = u32::from(c >> 11);
    let g = u32::from((c >> 5) & 63);
    let b = u32::from(c & 31);
    [
        ((r << 3) | (r >> 2)) as f32,
        ((g << 2) | (g >> 4)) as f32,
        ((b << 3) | (b >> 2)) as f32,
    ]
}

pub(crate) struct Stats {
    pub blocks: u64,
    pub coarsened: u64,
    pub mse_sum: f64,
}

fn run_on_segment(data: &mut [u8], args: &SelCoarsenArgs, stats: &mut Stats) -> Result<()> {
    ensure!(
        data.len() % 8 == 0,
        "latent payload is not whole BC1 blocks"
    );
    for block in data.chunks_exact_mut(8) {
        stats.blocks += 1;
        let outcome = coarsen_block(block, args.max_mse, args.fit_endpoints);
        if outcome.changed {
            stats.coarsened += 1;
            stats.mse_sum += outcome.error;
        }
    }
    Ok(())
}

pub(crate) fn run(args: SelCoarsenArgs) -> Result<()> {
    ensure!(
        args.max_mse.is_finite() && args.max_mse >= 0.0,
        "--max-mse must be a finite, non-negative number"
    );
    let out = args
        .out
        .clone()
        .unwrap_or_else(|| args.input.with_extension("coarse.weft"));
    ensure!(
        out != args.input,
        "refusing to overwrite the input in place"
    );
    let input =
        std::fs::read(&args.input).with_context(|| format!("reading {}", args.input.display()))?;
    let planned: Vec<Planned> = plan_segments(&input)
        .with_context(|| format!("{}: not a readable weft/tsnc file", args.input.display()))?;
    let mut out_bytes = input.clone();
    let mut total = Stats {
        blocks: 0,
        coarsened: 0,
        mse_sum: 0.0,
    };
    let mut latent = 0usize;
    for seg in &planned {
        if seg.transform != TRANSFORM_BTRANS5 {
            continue;
        }
        let start = seg.offset as usize;
        let end = start + seg.raw_len as usize;
        let mut stats = Stats {
            blocks: 0,
            coarsened: 0,
            mse_sum: 0.0,
        };
        run_on_segment(&mut out_bytes[start..end], &args, &mut stats)?;
        if args.verbose {
            println!(
                "  latent {latent}: {} blocks, {} coarsened ({:.1}%), added mean MSE {:.2}",
                stats.blocks,
                stats.coarsened,
                100.0 * stats.coarsened as f64 / stats.blocks.max(1) as f64,
                stats.mse_sum / (stats.coarsened.max(1) as f64 * 48.0)
            );
        }
        total.blocks += stats.blocks;
        total.coarsened += stats.coarsened;
        total.mse_sum += stats.mse_sum;
        latent += 1;
    }
    // The rewritten file must still parse exactly like the input: same layout, same lengths.
    let (tsnc_start, tsnc_end) = locate_tsnc(&out_bytes)?;
    let _ = weft::tsnc::Tsnc::parse(&out_bytes[tsnc_start..tsnc_end])
        .context("rewritten file failed to parse as TSNC")?;
    ensure!(
        tsnc_start == locate_tsnc(&input)?.0 && tsnc_end == locate_tsnc(&input)?.1,
        "rewrite changed the TSNC section bounds"
    );
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).ok();
        }
    }
    std::fs::write(&out, &out_bytes).with_context(|| format!("writing {}", out.display()))?;
    println!(
        "coarsened {} of {} blocks ({:.2}%) in {} -> {} ({} bytes, layout unchanged)",
        total.coarsened,
        total.blocks,
        100.0 * total.coarsened as f64 / total.blocks.max(1) as f64,
        args.input.display(),
        out.display(),
        out_bytes.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use weft::tsnc::Tsnc;

    fn block(c0: u16, c1: u16, indices: u32) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0..2].copy_from_slice(&c0.to_le_bytes());
        b[2..4].copy_from_slice(&c1.to_le_bytes());
        b[4..8].copy_from_slice(&indices.to_le_bytes());
        b
    }

    #[test]
    fn endpoint_only_blocks_are_untouched() {
        let mut b = block(0xF800, 0x001F, 0x5555_5555);
        let before = b;
        let o = coarsen_block(&mut b, 1e9, false);
        assert!(!o.changed && o.error == 0.0);
        assert_eq!(b, before);
    }

    #[test]
    fn interior_selectors_are_replaced_or_rejected_by_the_threshold() {
        // c0 = red, c1 = blue: index 2 and 3 are the two interpolation steps between them.
        let base = 0x0000_0000u32 | (2 << 0) | (3 << 2);
        let mut b = block(0xF800, 0x001F, base);
        let mut strict = b;
        let o = coarsen_block(&mut strict, 0.0, false);
        assert!(!o.changed, "threshold 0 keeps the block");
        assert_eq!(strict, b);
        let o = coarsen_block(&mut b, 1e9, false);
        assert!(o.changed && o.error > 0.0);
        let idx = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        assert_eq!(idx & 0xAAAA_AAAA, 0, "no interior selector left");
    }

    #[test]
    fn three_colour_blocks_are_skipped() {
        let mut b = block(0x001F, 0xF800, 0x0000_0002); // c0 < c1
        let before = b;
        let o = coarsen_block(&mut b, 1e9, false);
        assert!(!o.changed && o.error == 0.0);
        assert_eq!(b, before);
    }

    #[test]
    fn equal_endpoints_are_skipped() {
        let mut b = block(0x1234, 0x1234, 0xFFFF_FFFF);
        let before = b;
        let o = coarsen_block(&mut b, 1e9, false);
        assert!(!o.changed && o.error == 0.0);
        assert_eq!(b, before);
    }

    #[test]
    fn coarsening_preserves_decode_of_endpoint_only_texels() {
        // A block whose texels use only 0/1 decodes identically after a no-op pass.
        let b0 = block(0xF800, 0x001F, 0x5555_5555);
        let mut b = b0;
        coarsen_block(&mut b, 1e9, true);
        for t in 0..16 {
            assert_eq!(bc1_texel(&b0, t), bc1_texel(&b, t));
        }
    }

    #[test]
    fn refit_reduces_added_error_on_a_gradient() {
        // Interior selectors on a block whose endpoints leave a big gap: refitting the endpoints
        // to the decoded colours must not increase the total error the block decodes to.
        let codes: [u32; 16] = std::array::from_fn(|t| (t % 4) as u32 & 3);
        let mut indices = 0u32;
        for (t, c) in codes.iter().enumerate() {
            indices |= c << (2 * t);
        }
        let original = block(0xF800, 0x001F, indices);
        let mut plain = original;
        let mut fitted = original;
        coarsen_block(&mut plain, 1e9, false);
        coarsen_block(&mut fitted, 1e9, true);
        let err = |b: &[u8; 8]| -> f64 {
            (0..16)
                .map(|t| {
                    let a = bc1_texel(&original, t);
                    let c = bc1_texel(b, t);
                    (0..3)
                        .map(|i| (f64::from(a[i]) - f64::from(c[i])).powi(2))
                        .sum::<f64>()
                })
                .sum()
        };
        assert!(err(&fitted) <= err(&plain) + 1e-6);
    }

    /// Synthetic `.tsnc`: `12 -> 2 -> 2 -> 6`, four 4x4 latents with one mip each, one block per
    /// latent. Assembled byte by byte from the format document (same layout as the crate's own
    /// `tests/tsnc.rs` fixture builder), so the test does not lean on `Tsnc::to_bytes`.
    fn synthetic(block: [u8; 8]) -> Vec<u8> {
        // fp16 bit patterns for the only values this fixture uses; no `half` dependency here.
        fn f16(v: f32) -> u16 {
            match v {
                0.0 => 0x0000,
                -0.25 => 0xB400,
                0.125 => 0x3000,
                0.25 => 0x3400,
                0.375 => 0x3600,
                0.5 => 0x3800,
                0.625 => 0x3A00,
                0.75 => 0x3E00,
                1.0 => 0x3C00,
                _ => panic!("fixture value {v}"),
            }
        }
        fn layer(out: &mut Vec<u8>, width: u32, height: u32, weights: &[f32], bias: &[f32]) {
            for v in [width, height, weights.len() as u32, bias.len() as u32] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in weights.iter().chain(bias) {
                out.extend_from_slice(&f16(v).to_le_bytes());
            }
        }
        let mut net = Vec::new();
        net.extend_from_slice(&3u32.to_le_bytes());
        net.extend_from_slice(&[1, 0]); // fp16, ReLU
        let mut w0 = vec![0.0f32; 24];
        w0[0] = 1.0;
        w0[2 + 1] = 1.0;
        layer(&mut net, 2, 12, &w0, &[0.0, 0.0]);
        layer(&mut net, 2, 2, &[1.0, 0.0, 0.0, 1.0], &[0.0, 0.0]);
        let mut w2 = vec![0.0f32; 16];
        for r in 0..6 {
            w2[r] = (r + 1) as f32 / 8.0;
        }
        let mut b2 = vec![0.0f32; 8];
        b2[5] = -0.25;
        layer(&mut net, 6, 2, &w2, &b2);

        let header_len = 25 + 8 * 4;
        let mut latent = Vec::new();
        for v in [4u32, 4, 1, 0, 0] {
            latent.extend_from_slice(&v.to_le_bytes());
        }
        latent.extend_from_slice(&[0, 0]); // BC1 format code, sampler
        latent.extend_from_slice(&block);

        let mut file = Vec::new();
        file.extend_from_slice(b"TSNC");
        file.push(2);
        file.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        file.extend_from_slice(&(header_len as u64).to_le_bytes());
        file.extend_from_slice(&4u32.to_le_bytes());
        let first = header_len + net.len();
        for i in 0..4 {
            file.extend_from_slice(&((first + i * latent.len()) as u64).to_le_bytes());
        }
        file.extend_from_slice(&net);
        for _ in 0..4 {
            file.extend_from_slice(&latent);
        }
        file
    }

    #[test]
    fn rewritten_bundle_keeps_its_layout_and_parses() {
        let c0 = 0xF800u16;
        let c1 = 0x001Fu16;
        let bytes = synthetic(block(c0, c1, (2 << 0) | (3 << 2)));
        let _ = Tsnc::parse(&bytes).expect("fixture parses");
        let planned = plan_segments(&bytes).expect("plan");
        let btrans: Vec<_> = planned
            .iter()
            .filter(|p| p.transform == TRANSFORM_BTRANS5)
            .collect();
        assert_eq!(btrans.len(), 4);
        assert_eq!(btrans[0].raw_len, 8);
        let mut out = bytes.clone();
        let args = SelCoarsenArgs {
            input: Path::new("x").into(),
            out: None,
            max_mse: 1e9,
            fit_endpoints: false,
            verbose: false,
        };
        let mut stats = Stats {
            blocks: 0,
            coarsened: 0,
            mse_sum: 0.0,
        };
        for seg in &btrans {
            let start = seg.offset as usize;
            run_on_segment(
                &mut out[start..start + seg.raw_len as usize],
                &args,
                &mut stats,
            )
            .unwrap();
        }
        assert_eq!(stats.blocks, 4);
        assert_eq!(stats.coarsened, 4);
        let parsed = Tsnc::parse(&out).expect("rewritten bundle parses");
        for l in &parsed.latents {
            assert_eq!(l.data.len(), 8);
            let idx = u32::from_le_bytes([l.data[4], l.data[5], l.data[6], l.data[7]]);
            assert_eq!(idx & 0xAAAA_AAAA, 0);
        }
    }
}

#[cfg(test)]
mod known_blocks {
    use super::*;

    /// Regression: a real RDO-4 block from the 4096^2 green_metal_rust latent. The added error is
    /// the sum over its three interior texels of 2420 (= 22^2 + 42^2 + 0), 35.125 mean per texel.
    /// An earlier revision decoded the endpoints through `bc1_texel(block, 0/1)`, which returns
    /// *texels* 0 and 1, and so compared against the wrong colours.
    #[test]
    fn real_block_error_matches_the_texel_sum() {
        let mut b = [0x1c, 0xe2, 0x1c, 0xc0, 0x05, 0x01, 0x01, 0xcf];
        let o = coarsen_block(&mut b, 150.0, false);
        assert!(o.changed);
        assert!(
            (o.error / 48.0 - 35.125).abs() < 1e-6,
            "mean {}",
            o.error / 48.0
        );
    }
}
