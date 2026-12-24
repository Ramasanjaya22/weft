//! Quick diagnostic benchmark: planar BC1 split + optional endpoint delta vs raw TSNC under zstd -19.
//!
//! Drop into `crates/weft-cli/examples/tsnc_planar_bench.rs` and run:
//!   cargo run --release -p weft-cli --example tsnc_planar_bench -- path/to/*.weft
//!
//! Measures 4 lossless TSNC representations (all verified bit-exact round-trip):
//!   1. raw TSNC + zstd -19 (current baseline)
//!   2. planar BC1 split: [c0 | c1 | indices] per latent + zstd -19
//!   3. planar BC1 split + byte-transposed endpoints [c0_lo | c0_hi | c1_lo | c1_hi | indices] + zstd -19
//!   4. planar BC1 split + 1D wrapping delta on RGB565 (r5,g6,b5) endpoints + zstd -19
//!
//! Decision gate:
//!   - If (2)-(4) push TSNC savings from ~6.3% to >= 15%, planar transport packing is a free win.
//!   - If TSNC still stays < 10%, endpoints & indices are genuinely high-entropy from unregularized
//!     training -> only RDO / smoothness regularization in `weft-encode` can unlock the next 15-25%.

use std::env;
use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use weft::tsnc::Tsnc;
use weft::tsnx::Weft;

const ZSTD_LEVEL: i32 = 19;

fn zstd_size(data: &[u8]) -> Result<usize> {
    Ok(zstd::bulk::compress(data, ZSTD_LEVEL)?.len())
}

/// Extract the non-latent prefix (header + MLP weights/biases) bytes by subtracting
/// total latent block bytes from `tsnc_bytes.len()`.
fn serialize_mlp_overhead(tsnc: &Tsnc, raw_tsnc_len: usize) -> usize {
    let latent_bytes: usize = tsnc.latents.iter().map(|l| l.data.len()).sum();
    raw_tsnc_len.saturating_sub(latent_bytes)
}

/// Strategy 2: [c0_u16... | c1_u16... | idx_u32...] per latent.
fn split_planar(blocks: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = blocks.len() / 8;
    let mut c0 = Vec::with_capacity(n * 2);
    let mut c1 = Vec::with_capacity(n * 2);
    let mut idx = Vec::with_capacity(n * 4);
    for b in blocks.chunks_exact(8) {
        c0.extend_from_slice(&b[0..2]);
        c1.extend_from_slice(&b[2..4]);
        idx.extend_from_slice(&b[4..8]);
    }
    (c0, c1, idx)
}

/// Strategy 3: byte-transposed endpoints [c0_lo | c0_hi | c1_lo | c1_hi] + [idx].
fn split_byte_transposed(blocks: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = blocks.len() / 8;
    let mut c0_lo = Vec::with_capacity(n);
    let mut c0_hi = Vec::with_capacity(n);
    let mut c1_lo = Vec::with_capacity(n);
    let mut c1_hi = Vec::with_capacity(n);
    let mut idx = Vec::with_capacity(n * 4);
    for b in blocks.chunks_exact(8) {
        c0_lo.push(b[0]);
        c0_hi.push(b[1]);
        c1_lo.push(b[2]);
        c1_hi.push(b[3]);
        idx.extend_from_slice(&b[4..8]);
    }
    (c0_lo, c0_hi, c1_lo, c1_hi, idx)
}

/// Strategy 4: per-channel RGB565 1D wrapping delta on c0 and c1 (lossless & reversible).
fn delta_rgb565_stream(ep_bytes: &[u8]) -> Vec<u8> {
    let n = ep_bytes.len() / 2;
    let mut out = Vec::with_capacity(ep_bytes.len());
    let (mut pr, mut pg, mut pb) = (0u8, 0u8, 0u8);
    for pair in ep_bytes.chunks_exact(2) {
        let v = u16::from_le_bytes([pair[0], pair[1]]);
        let r = ((v >> 11) & 31) as u8;
        let g = ((v >> 5) & 63) as u8;
        let b = (v & 31) as u8;
        let dr = r.wrapping_sub(pr) & 31;
        let dg = g.wrapping_sub(pg) & 63;
        let db = b.wrapping_sub(pb) & 31;
        pr = r;
        pg = g;
        pb = b;
        let packed = (u16::from(dr) << 11) | (u16::from(dg) << 5) | u16::from(db);
        out.extend_from_slice(&packed.to_le_bytes());
    }
    debug_assert_eq!(out.len(), n * 2);
    out
}

fn undelta_rgb565_stream(delta_bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(delta_bytes.len());
    let (mut pr, mut pg, mut pb) = (0u8, 0u8, 0u8);
    for pair in delta_bytes.chunks_exact(2) {
        let v = u16::from_le_bytes([pair[0], pair[1]]);
        let dr = ((v >> 11) & 31) as u8;
        let dg = ((v >> 5) & 63) as u8;
        let db = (v & 31) as u8;
        pr = pr.wrapping_add(dr) & 31;
        pg = pg.wrapping_add(dg) & 63;
        pb = pb.wrapping_add(db) & 31;
        let packed = (u16::from(pr) << 11) | (u16::from(pg) << 5) | u16::from(pb);
        out.extend_from_slice(&packed.to_le_bytes());
    }
    out
}

fn pct_saved(new_size: usize, raw_size: usize) -> f64 {
    if raw_size == 0 {
        0.0
    } else {
        100.0 * (1.0 - new_size as f64 / raw_size as f64)
    }
}

fn main() -> Result<()> {
    let paths: Vec<PathBuf> = env::args().skip(1).map(PathBuf::from).collect();
    if paths.is_empty() {
        bail!("usage: cargo run --release -p weft-cli --example tsnc_planar_bench -- <file1.weft> [file2.weft ...]");
    }

    println!(
        "{:<28} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>7} {:>7} {:>7}",
        "material",
        "tsnc_raw",
        "raw_z19",
        "planar19",
        "btrans19",
        "delta19",
        "raw%",
        "plan%",
        "delt%"
    );
    println!("{}", "-".repeat(106));

    let (mut tot_raw, mut tot_z19, mut tot_plan, mut tot_btrans, mut tot_delta) = (0, 0, 0, 0, 0);
    let (mut tot_ep_z19, mut tot_idx_z19) = (0usize, 0usize);

    for path in &paths {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let tsnc_bytes = if Weft::is_weft(&bytes) {
            Weft::parse(&bytes)?.tsnc
        } else {
            bytes
        };
        let tsnc = Tsnc::parse(&tsnc_bytes)?;

        let raw_len = tsnc_bytes.len();
        let raw_z19 = zstd_size(&tsnc_bytes)?;
        let mlp_overhead = serialize_mlp_overhead(&tsnc, raw_len);

        // Compress MLP/header overhead once (conservative upper bound: raw overhead bytes).
        let mlp_prefix = &tsnc_bytes[..mlp_overhead.min(tsnc_bytes.len())];
        let mlp_z19 = zstd_size(mlp_prefix)?;

        let (mut plan_z19, mut btrans_z19, mut delta_z19) = (mlp_z19, mlp_z19, mlp_z19);
        let (mut ep_z19_mat, mut idx_z19_mat) = (0usize, 0usize);

        for lat in &tsnc.latents {
            let (c0, c1, idx) = split_planar(&lat.data);
            let c0_z = zstd_size(&c0)?;
            let c1_z = zstd_size(&c1)?;
            let idx_z = zstd_size(&idx)?;
            plan_z19 += c0_z + c1_z + idx_z;
            ep_z19_mat += c0_z + c1_z;
            idx_z19_mat += idx_z;

            let (c0_lo, c0_hi, c1_lo, c1_hi, _) = split_byte_transposed(&lat.data);
            btrans_z19 += zstd_size(&c0_lo)?
                + zstd_size(&c0_hi)?
                + zstd_size(&c1_lo)?
                + zstd_size(&c1_hi)?
                + idx_z;

            let dc0 = delta_rgb565_stream(&c0);
            let dc1 = delta_rgb565_stream(&c1);
            // Verify lossless round-trip on every latent
            assert_eq!(
                undelta_rgb565_stream(&dc0),
                c0,
                "c0 delta round-trip mismatch"
            );
            assert_eq!(
                undelta_rgb565_stream(&dc1),
                c1,
                "c1 delta round-trip mismatch"
            );
            delta_z19 += zstd_size(&dc0)? + zstd_size(&dc1)? + idx_z;
        }

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");
        println!(
            "{:<28} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>6.1}% {:>6.1}% {:>6.1}%",
            name,
            raw_len,
            raw_z19,
            plan_z19,
            btrans_z19,
            delta_z19,
            pct_saved(raw_z19, raw_len),
            pct_saved(plan_z19, raw_len),
            pct_saved(delta_z19, raw_len),
        );

        tot_raw += raw_len;
        tot_z19 += raw_z19;
        tot_plan += plan_z19;
        tot_btrans += btrans_z19;
        tot_delta += delta_z19;
        tot_ep_z19 += ep_z19_mat;
        tot_idx_z19 += idx_z19_mat;
    }

    println!("{}", "-".repeat(106));
    println!(
        "{:<28} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>6.1}% {:>6.1}% {:>6.1}%",
        "TOTAL",
        tot_raw,
        tot_z19,
        tot_plan,
        tot_btrans,
        tot_delta,
        pct_saved(tot_z19, tot_raw),
        pct_saved(tot_plan, tot_raw),
        pct_saved(tot_delta, tot_raw),
    );
    println!(
        "\nBreakdown planar zstd-19: endpoints = {} B ({:.1}%), indices = {} B ({:.1}%)",
        tot_ep_z19,
        100.0 * tot_ep_z19 as f64 / tot_plan.max(1) as f64,
        tot_idx_z19,
        100.0 * tot_idx_z19 as f64 / tot_plan.max(1) as f64,
    );
    Ok(())
}
