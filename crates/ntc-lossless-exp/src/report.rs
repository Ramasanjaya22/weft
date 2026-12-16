//! Composes the final markdown report from the measured TSV/MD stages.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};

use crate::cache::idempotent_output;

fn read(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))
}

struct BenchRow {
    raw: u64,
    compressed: u64,
    bits_per_texel: f64,
    decode_secs: f64,
}

fn parse_bench(text: &str) -> BTreeMap<(String, String), BenchRow> {
    let mut out = BTreeMap::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 7 {
            continue;
        }
        out.insert(
            (f[0].to_string(), f[1].to_string()),
            BenchRow {
                raw: f[2].parse().unwrap_or(0),
                compressed: f[3].parse().unwrap_or(0),
                bits_per_texel: f[4].parse().unwrap_or(0.0),
                decode_secs: f[5].parse().unwrap_or(0.0),
            },
        );
    }
    out
}

fn bench_section(text: &str) -> String {
    let rows = parse_bench(text);
    let mut out = String::from("## General compressors on split BC streams\n\n");
    out.push_str(
        "Each texture's whole mip chain is split into endpoint bytes and index bytes \
         (the existing baseline) and compressed separately. `bc_crunch` compresses each \
         mip as one BC image (its native format), exact round-trip verified. Decode time is \
         the median of three single-thread decodes summed over textures; MB/s is raw BC \
         bytes per second.\n\n",
    );
    out.push_str("| split | compressor | raw bytes | compressed bytes | bits/texel | vs zstd -19 split | decode s | decode MB/s |\n|---|---|---:|---:|---:|---:|---:|---:|\n");
    for ((split, comp), r) in &rows {
        let zstd = rows.get(&(split.clone(), "zstd -19 split".to_string()));
        let vs = zstd
            .map(|z| 100.0 * (r.compressed as f64 / z.compressed.max(1) as f64 - 1.0))
            .unwrap_or(0.0);
        let mbps = if r.decode_secs > 0.0 {
            r.raw as f64 / 1e6 / r.decode_secs
        } else {
            0.0
        };
        out.push_str(&format!(
            "| {split} | {comp} | {} | {} | {:.4} | {:+.2}% | {:.3} | {:.1} |\n",
            r.raw,
            r.compressed,
            r.bits_per_texel,
            vs,
            r.decode_secs,
            mbps
        ));
    }
    out.push('\n');
    // Combined corpus totals for each compressor.
    let mut combined: BTreeMap<String, (u64, u64, u64, f64)> = BTreeMap::new();
    for ((split, comp), r) in &rows {
        if split == "tune" || split == "holdout" {
            let e = combined.entry(comp.clone()).or_default();
            e.0 += r.raw;
            e.1 += r.compressed;
            e.2 += (r.compressed as f64 * 8.0 / r.bits_per_texel.max(1e-9)) as u64;
            e.3 += r.decode_secs;
        }
    }
    if !combined.is_empty() {
        out.push_str("| corpus | compressor | raw bytes | compressed bytes | bits/texel | vs zstd -19 split | decode s | decode MB/s |\n|---|---|---:|---:|---:|---:|---:|---:|\n");
        let zstd = combined.get("zstd -19 split").map(|z| z.1).unwrap_or(1);
        for (comp, (raw, compressed, texels, secs)) in &combined {
            let mbps = if *secs > 0.0 {
                *raw as f64 / 1e6 / *secs
            } else {
                0.0
            };
            out.push_str(&format!(
                "| corpus | {comp} | {raw} | {compressed} | {:.4} | {:+.2}% | {:.3} | {:.1} |\n",
                *compressed as f64 * 8.0 / (*texels).max(1) as f64,
                100.0 * (*compressed as f64 / zstd.max(1) as f64 - 1.0),
                secs,
                mbps
            ));
        }
        out.push('\n');
    }
    out
}

fn transforms_section(text: &str) -> String {
    let mut out = String::from("## Cheap transforms\n\n");
    out.push_str(
        "All transforms are reversible (the prototype verifies the inverse on every \
         texture). The tuned combination is chosen on the tune half only and then reported \
         on tune, holdout and michel. Bytes include 4-byte framing per compressed chunk; \
         the compressor is the best general compressor from the benchmark on the tune half.\n\n",
    );
    out.push_str("| scope | variant | split | compressor | compressed bytes | bits/texel | vs baseline |\n|---|---|---|---|---:|---:|---:|\n");
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 9 {
            continue;
        }
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            f[0], f[1], f[2], f[3], f[4], f[7], f[8]
        ));
    }
    out.push('\n');
    out
}

fn context_section(text: &str) -> String {
    let mut out = String::from("## Neighbour-context rANS prototype\n\n");
    out.push_str(
        "Static per-texture context tables are stored in the stream and counted. \
         Endpoint modes: `value-lefttop16` conditions the value on 4-bit quantised left/top \
         neighbours (16 contexts); `residual-left-act4` and `residual-median-act4` code the \
         residual against a neighbour predictor with 4 activity contexts. Index modes: \
         `neighbor` conditions on the left/top block index at the same texel position; \
         `neighbor+texelpos` also includes the texel position. Every texture is decoded back \
         to the exact original BC blocks before its size is reported; decode time is one \
         timed single-thread decode after the verification decode.\n\n",
    );
    out.push_str("| stage | split | config | header | ep tables | ep stream | idx tables | idx stream | total bytes | raw bytes | bits/texel | decode s | MB/s | verified |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 15 {
            continue;
        }
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[11], f[12], f[13], f[14]
        ));
    }
    out.push('\n');
    out
}

pub fn cmd_report(args: &[String]) -> Result<()> {
    let out_dir = Path::new(
        args.windows(2)
            .find(|w| w[0] == "--out")
            .map(|w| w[1].as_str())
            .unwrap_or("target/lossless-exp/out"),
    );
    let audit_md = read(&out_dir.join("audit.md"))?;
    let audit_tsv = read(&out_dir.join("audit.tsv"))?;
    let bench = read(&out_dir.join("bench.tsv"))?;
    let transforms = read(&out_dir.join("transforms.tsv"))?;
    let context = read(&out_dir.join("context.tsv"))?;
    let zstd_formats = read(&out_dir.join("zstd-formats.tsv"))?;
    let mut fp = String::from("exp-v1:report:");
    for p in [
        "audit.md",
        "audit.tsv",
        "bench.tsv",
        "transforms.tsv",
        "context.tsv",
        "zstd-formats.tsv",
    ] {
        let bytes = std::fs::read(out_dir.join(p))?;
        fp.push_str(&crate::cache::sha256_hex(&bytes));
    }
    let mut md = String::new();
    md.push_str("# Lossless BC experiments\n\n");
    md.push_str(
        "Evaluated on michel (11 textures, 13 mips) and the 36-material corpus \
         (one BC1 + ten BC4 per material, full mip chain, rgbcx 0.1 Balanced). \
         Corpus tune/holdout split is deterministic, balanced by resolution: within each \
         resolution group sorted by material name, alternating starting at tune. \
         Reference stream cache: `target/lossless-exp/streams`.\n\n",
    );
    md.push_str(&audit_md);
    md.push_str(&bench_section(&bench));
    md.push_str(&transforms_section(&transforms));
    md.push_str(&context_section(&context));
    md.push_str(&crate::report_analysis::analysis(
        &audit_tsv,
        &bench,
        &transforms,
        &context,
        &zstd_formats,
    ));
    idempotent_output(&out_dir.join("experiments.md"), &fp, || {
        Ok(md.clone().into_bytes())
    })?;
    eprintln!("report: wrote {}", out_dir.join("experiments.md").display());
    Ok(())
}
