mod audit;
mod cache;
mod cm;
mod cm_audit;
mod cm_normal;
mod compress;
mod context;
mod report;
mod report_analysis;
mod source;
mod transforms;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use cache::{
    cache_name, idempotent_output, inputs_fingerprint, load_or_build, output, write_atomic,
};
use compress::Compressor;
use context::cmd_context;
use source::MaterialStream;
use transforms::{BlockOrder, EndpointDelta, IndexLayout, Transform};

const VERSION: &str = "exp-v1";

fn usage() -> ! {
    eprintln!(
        "usage:\n  lossless-exp dump --data <dir> --manifest <file> --cache <dir> [--only michel|corpus|all]\n  lossless-exp audit --cache <dir> --out <dir>\n  lossless-exp zstd-formats --cache <dir> --out <dir>\n  lossless-exp bench --cache <dir> --out <dir> [--force]\n  lossless-exp transforms --cache <dir> --out <dir> [--force]\n  lossless-exp context --cache <dir> --out <dir> [--force]
  lossless-exp cm --cache <dir> --out <dir> [--round N] [--only split] [--limit N] [--channels a,b] [--opt k=v]...\n  lossless-exp all --data <dir> --manifest <file> --cache <dir> --out <dir> [--force]"
    );
    std::process::exit(2)
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

pub fn cache_paths(cache_dir: &Path) -> Result<Vec<PathBuf>> {
    let index = cache_dir.join("index.txt");
    let text = std::fs::read_to_string(&index)
        .with_context(|| format!("reading {} (run dump first)", index.display()))?;
    let paths: Vec<PathBuf> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| cache_dir.join(l))
        .collect();
    if paths.is_empty() {
        bail!("cache index is empty");
    }
    Ok(paths)
}

fn cmd_dump(args: &[String]) -> Result<()> {
    let data = PathBuf::from(arg(args, "--data").unwrap_or_else(|| "data".into()));
    let manifest = PathBuf::from(
        arg(args, "--manifest").unwrap_or_else(|| "tools/corpus-manifest.tsv".into()),
    );
    let cache_dir =
        PathBuf::from(arg(args, "--cache").unwrap_or_else(|| "target/lossless-exp/streams".into()));
    let only = arg(args, "--only").unwrap_or_else(|| "all".into());
    std::fs::create_dir_all(&cache_dir)?;
    if only == "all" || only == "michel" {
        let path = cache_dir.join("michel.bin");
        let (m, reused) = load_or_build(&path, || source::build_michel(&data))?;
        eprintln!(
            "{} michel ({} textures): {}",
            if reused { "reused" } else { "built" },
            m.textures.len(),
            path.display()
        );
    }
    if only == "all" || only == "corpus" {
        let specs = source::corpus_specs(&manifest)?;
        let splits = source::splits_for(&specs);
        let corpus_root = data.join("corpus");
        for (i, spec) in specs.iter().enumerate() {
            let split = splits[i];
            let file = format!("corpus__{}", cache_name(&spec.name()));
            let path = cache_dir.join(&file);
            let (m, reused) = load_or_build(&path, || {
                source::build_corpus_material(spec, &corpus_root, split)
            })?;
            eprintln!(
                "{} {} ({}, {} textures): {}",
                if reused { "reused" } else { "built" },
                spec.name(),
                m.split,
                m.textures.len(),
                path.display()
            );
        }
    }
    // Derive the index from what is actually on disk so a partial dump keeps
    // the other valid cache files visible.
    let mut names: Vec<String> = std::fs::read_dir(&cache_dir)?
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n == "michel.bin" || (n.starts_with("corpus__") && n.ends_with(".bin")))
        .collect();
    names.sort();
    write_atomic(
        &cache_dir.join("index.txt"),
        format!("{}\n", names.join("\n")).as_bytes(),
    )?;
    Ok(())
}

fn load_all(cache_dir: &Path) -> Result<Vec<MaterialStream>> {
    let paths = cache_paths(cache_dir)?;
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let m = cache::read_cache(&p)
            .with_context(|| format!("cache {} is missing or corrupt; run dump", p.display()))?;
        out.push(m);
    }
    Ok(out)
}

fn cmd_audit(args: &[String]) -> Result<()> {
    let cache_dir =
        PathBuf::from(arg(args, "--cache").unwrap_or_else(|| "target/lossless-exp/streams".into()));
    let out_dir =
        PathBuf::from(arg(args, "--out").unwrap_or_else(|| "target/lossless-exp/out".into()));
    let paths = cache_paths(&cache_dir)?;
    let fp = format!("{}:{}:{}", VERSION, "audit-v2", inputs_fingerprint(&paths));
    let materials = load_all(&cache_dir)?;
    let mut audit = audit::Audit::default();
    for m in &materials {
        audit.add_material(m)?;
    }
    let tsv = audit.to_tsv();
    let md = audit::markdown(&audit);
    let changed1 = idempotent_output(&out_dir.join("audit.tsv"), &fp, || Ok(tsv.into_bytes()))?;
    let changed2 = idempotent_output(&out_dir.join("audit.md"), &fp, || Ok(md.into_bytes()))?;
    eprintln!(
        "audit: {} ({} materials)",
        if changed1 || changed2 {
            "wrote"
        } else {
            "reused"
        },
        materials.len()
    );
    Ok(())
}

#[derive(Default, Clone)]
struct Totals {
    raw_bytes: u64,
    compressed_bytes: u64,
    decode_secs: f64,
    texels: u64,
    chunks: u64,
}

impl Totals {
    fn add(&mut self, raw: u64, compressed: u64, secs: f64, texels: u64) {
        self.raw_bytes += raw;
        self.compressed_bytes += compressed;
        self.decode_secs += secs;
        self.texels += texels;
        self.chunks += 1;
    }
}

fn texels_of(t: &source::CachedTexture) -> u64 {
    t.levels
        .iter()
        .map(|l| u64::from(l.width) * u64::from(l.height))
        .sum()
}

fn bench_texture(t: &source::CachedTexture) -> Result<Vec<(Compressor, Totals)>> {
    let (ends, indices) = compress::split_streams(t);
    let raw = (ends.len() + indices.len()) as u64;
    let texels = texels_of(t);
    let mut rows = Vec::new();
    for kind in Compressor::GENERAL {
        let a = compress::compress_and_time(kind, &ends)?;
        let b = compress::compress_and_time(kind, &indices)?;
        let mut tot = Totals::default();
        tot.add(
            raw,
            (a.bytes + b.bytes) as u64,
            a.decode_secs + b.decode_secs,
            texels,
        );
        rows.push((kind, tot));
    }
    let chunks = compress::bc_crunch_compress(t)?;
    let compressed: u64 = chunks.iter().map(|c| c.len() as u64).sum();
    let secs = compress::bc_crunch_decode_seconds(t, &chunks)?;
    let mut tot = Totals::default();
    tot.add(raw, compressed, secs, texels);
    rows.push((Compressor::BcCrunch, tot));
    Ok(rows)
}

fn bench_materials(
    materials: &[MaterialStream],
) -> Result<BTreeMap<(String, &'static str), Totals>> {
    let mut totals: BTreeMap<(String, &'static str), Totals> = BTreeMap::new();
    for m in materials {
        let rows: Vec<Vec<(Compressor, Totals)>> = m
            .textures
            .par_iter()
            .map(bench_texture)
            .collect::<Result<Vec<_>>>()?;
        for texture_rows in rows {
            for (kind, tot) in texture_rows {
                let entry = totals.entry((m.split.clone(), kind.name())).or_default();
                entry.raw_bytes += tot.raw_bytes;
                entry.compressed_bytes += tot.compressed_bytes;
                entry.decode_secs += tot.decode_secs;
                entry.texels += tot.texels;
                entry.chunks += tot.chunks;
            }
        }
        eprintln!("bench: {} ({})", m.name, m.split);
    }
    Ok(totals)
}

fn bench_tsv(totals: &BTreeMap<(String, &'static str), Totals>) -> String {
    let mut out = String::from(
        "split\tcompressor\traw_bytes\tcompressed_bytes\tbits_per_texel\tdecode_secs\tdecode_MBps\n",
    );
    for ((split, name), t) in totals {
        let mbps = if t.decode_secs > 0.0 {
            t.raw_bytes as f64 / 1e6 / t.decode_secs
        } else {
            0.0
        };
        out.push_str(&format!(
            "{split}\t{name}\t{}\t{}\t{:.4}\t{:.6}\t{:.2}\n",
            t.raw_bytes,
            t.compressed_bytes,
            t.compressed_bytes as f64 * 8.0 / t.texels.max(1) as f64,
            t.decode_secs,
            mbps
        ));
    }
    out
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let cache_dir =
        PathBuf::from(arg(args, "--cache").unwrap_or_else(|| "target/lossless-exp/streams".into()));
    let out_dir =
        PathBuf::from(arg(args, "--out").unwrap_or_else(|| "target/lossless-exp/out".into()));
    let paths = cache_paths(&cache_dir)?;
    let fp = format!("{}:{}:{}", VERSION, "bench", inputs_fingerprint(&paths));
    let out_path = out_dir.join("bench.tsv");
    let force = flag(args, "--force");
    if !force {
        if let (Ok(fp_in), Ok(want)) = (
            std::fs::read_to_string(out_path.with_extension("tsv.input")),
            std::fs::read_to_string(out_path.with_extension("tsv.sha256")),
        ) {
            if fp_in.trim() == fp {
                if let Ok(bytes) = std::fs::read(&out_path) {
                    if cache::sha256_hex(&bytes) == want.trim() {
                        eprintln!("bench: reused");
                        return Ok(());
                    }
                }
            }
        }
    }
    let materials = load_all(&cache_dir)?;
    let totals = bench_materials(&materials)?;
    let tsv = bench_tsv(&totals);
    output(&out_path, &fp, force, || Ok(tsv.clone().into_bytes()))?;
    eprintln!("bench: wrote {}", out_path.display());
    Ok(())
}

fn parse_best_compressor(out_dir: &Path) -> Result<Compressor> {
    let path = out_dir.join("bench.tsv");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading {} (run bench first)", path.display()))?;
    let mut best: Option<(u64, Compressor)> = None;
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 || f[0] != "tune" {
            continue;
        }
        let kind = match f[1] {
            "zstd -19 split" => Compressor::Zstd19,
            "xz -9e split" => Compressor::Xz9e,
            "brotli -q 11 split" => Compressor::Brotli11,
            _ => continue,
        };
        let bytes: u64 = f[3].parse()?;
        if best.as_ref().map(|(b, _)| bytes < *b).unwrap_or(true) {
            best = Some((bytes, kind));
        }
    }
    best.map(|(_, k)| k)
        .context("no general compressor found in bench.tsv")
}

fn compress_chunks(kind: Compressor, chunks: &[Vec<u8>]) -> Result<u64> {
    let mut total = 0u64;
    for chunk in chunks {
        if chunk.is_empty() {
            continue;
        }
        total += compress::compress(kind, chunk)?.len() as u64;
    }
    Ok(total)
}

fn transform_texture_bytes(
    t: &source::CachedTexture,
    cfg: Transform,
    kind: Compressor,
) -> Result<u64> {
    let (ends, indices) = transforms::transform_texture(t, cfg)?;
    let mut bytes = compress_chunks(kind, &ends)?;
    // 4-byte framing per chunk so split bitplanes carry their lengths.
    bytes += 4 * ends.len() as u64;
    bytes += compress_chunks(kind, &indices)?;
    bytes += 4 * indices.len() as u64;
    Ok(bytes)
}

fn eval_transform(
    materials: &[MaterialStream],
    split_filter: Option<&str>,
    cfg: Transform,
    kind: Compressor,
    verify: bool,
) -> Result<(u64, u64, u64)> {
    let mut compressed = 0u64;
    let mut raw = 0u64;
    let mut texels = 0u64;
    for m in materials {
        if let Some(s) = split_filter {
            if m.split != s {
                continue;
            }
        }
        let rows: Vec<(u64, u64, u64)> = m
            .textures
            .par_iter()
            .map(|t| -> Result<(u64, u64, u64)> {
                if verify {
                    transforms::verify_transform(t, cfg)?;
                }
                let bytes = transform_texture_bytes(t, cfg, kind)?;
                let raw: u64 = t.levels.iter().map(|l| l.blocks.len() as u64).sum();
                Ok((bytes, raw, texels_of(t)))
            })
            .collect::<Result<Vec<_>>>()?;
        for (b, r, tx) in rows {
            compressed += b;
            raw += r;
            texels += tx;
        }
    }
    Ok((compressed, raw, texels))
}

fn candidates() -> Vec<(&'static str, Transform)> {
    let base = Transform::BASELINE;
    vec![
        ("baseline", base),
        (
            "endpoint delta left",
            Transform {
                delta: EndpointDelta::Left,
                ..base
            },
        ),
        (
            "endpoint delta top",
            Transform {
                delta: EndpointDelta::Top,
                ..base
            },
        ),
        (
            "endpoint delta median",
            Transform {
                delta: EndpointDelta::Median,
                ..base
            },
        ),
        (
            "block order Morton",
            Transform {
                order: BlockOrder::Morton,
                ..base
            },
        ),
        (
            "index bitplane concat",
            Transform {
                index: IndexLayout::BitPlaneConcat,
                ..base
            },
        ),
        (
            "index bitplane split",
            Transform {
                index: IndexLayout::BitPlaneSplit,
                ..base
            },
        ),
    ]
}

/// Evaluate all single-axis transform candidates on the tune half, sharing
/// unchanged compressed streams so each stream is compressed once.
fn eval_tune_variants(
    materials: &[MaterialStream],
    kind: Compressor,
) -> Result<Vec<(String, Transform, u64, u64, u64)>> {
    use transforms::Transform as Tr;
    let base = Tr::BASELINE;
    let candidates: Vec<(&'static str, Transform)> = vec![
        ("baseline", base),
        (
            "endpoint delta left",
            Tr {
                delta: EndpointDelta::Left,
                ..base
            },
        ),
        (
            "endpoint delta top",
            Tr {
                delta: EndpointDelta::Top,
                ..base
            },
        ),
        (
            "endpoint delta median",
            Tr {
                delta: EndpointDelta::Median,
                ..base
            },
        ),
        (
            "block order Morton",
            Tr {
                order: BlockOrder::Morton,
                ..base
            },
        ),
        (
            "index bitplane concat",
            Tr {
                index: IndexLayout::BitPlaneConcat,
                ..base
            },
        ),
        (
            "index bitplane split",
            Tr {
                index: IndexLayout::BitPlaneSplit,
                ..base
            },
        ),
    ];
    let mut totals: BTreeMap<String, (Transform, u64, u64, u64)> = BTreeMap::new();
    for m in materials {
        if m.split != "tune" {
            continue;
        }
        let rows: Vec<Result<Vec<(String, u64, u64, u64)>>> = m
            .textures
            .par_iter()
            .map(|t| {
                let raw: u64 = t.levels.iter().map(|l| l.blocks.len() as u64).sum();
                let texels = texels_of(t);
                let (base_ends, base_idx) = compress::split_streams(t);
                let base_ends_c = compress::compress(kind, &base_ends)?.len() as u64;
                let base_idx_c = compress::compress(kind, &base_idx)?.len() as u64;
                let mut out = Vec::new();
                out.push((
                    "baseline".to_string(),
                    base_ends_c + base_idx_c + 8,
                    raw,
                    texels,
                ));
                for (label, cfg) in &candidates {
                    if *label == "baseline" {
                        continue;
                    }
                    transforms::verify_transform(t, *cfg)?;
                    let (ends, idx) = transforms::transform_texture(t, *cfg)?;
                    let bytes = match *label {
                        "endpoint delta left" | "endpoint delta top" | "endpoint delta median" => {
                            let e = compress_chunks(kind, &ends)?;
                            e + base_idx_c + 4 * ends.len() as u64 + 4
                        }
                        "block order Morton" => {
                            let e = compress_chunks(kind, &ends)?;
                            let i = compress_chunks(kind, &idx)?;
                            e + i + 4 * ends.len() as u64 + 4 * idx.len() as u64
                        }
                        "index bitplane concat" | "index bitplane split" => {
                            let i = compress_chunks(kind, &idx)?;
                            base_ends_c + i + 4 + 4 * idx.len() as u64
                        }
                        _ => bail!("unknown variant"),
                    };
                    out.push(((*label).to_string(), bytes, raw, texels));
                }
                Ok(out)
            })
            .collect();
        for row in rows {
            for (label, bytes, raw, texels) in row? {
                let cfg = candidates
                    .iter()
                    .find(|(l, _)| *l == label)
                    .map(|(_, c)| *c)
                    .unwrap_or(base);
                let e = totals.entry(label).or_insert((cfg, 0, 0, 0));
                e.1 += bytes;
                e.2 += raw;
                e.3 += texels;
            }
        }
        eprintln!("transforms tune: {}", m.name);
    }
    Ok(totals
        .into_iter()
        .map(|(label, (cfg, bytes, raw, texels))| (label, cfg, bytes, raw, texels))
        .collect())
}

fn cmd_transforms(args: &[String]) -> Result<()> {
    let cache_dir =
        PathBuf::from(arg(args, "--cache").unwrap_or_else(|| "target/lossless-exp/streams".into()));
    let out_dir =
        PathBuf::from(arg(args, "--out").unwrap_or_else(|| "target/lossless-exp/out".into()));
    let paths = cache_paths(&cache_dir)?;
    let fp = format!(
        "{}:{}:{}",
        VERSION,
        "transforms",
        inputs_fingerprint(&paths)
    );
    let out_path = out_dir.join("transforms.tsv");
    let force = flag(args, "--force");
    if !force {
        if let (Ok(fp_in), Ok(want)) = (
            std::fs::read_to_string(out_path.with_extension("tsv.input")),
            std::fs::read_to_string(out_path.with_extension("tsv.sha256")),
        ) {
            if fp_in.trim() == fp {
                if let Ok(bytes) = std::fs::read(&out_path) {
                    if cache::sha256_hex(&bytes) == want.trim() {
                        eprintln!("transforms: reused");
                        return Ok(());
                    }
                }
            }
        }
    }
    let materials = load_all(&cache_dir)?;
    let kind = match arg(args, "--compressor") {
        Some(s) => match s.as_str() {
            "zstd" => Compressor::Zstd19,
            "xz" => Compressor::Xz9e,
            "brotli" => Compressor::Brotli11,
            other => bail!("unknown compressor {other}"),
        },
        None => parse_best_compressor(&out_dir)?,
    };
    eprintln!("transforms: compressor {}", kind.name());

    // Tune single-axis choices on the tune half only.
    let mut chosen_order = BlockOrder::Raster;
    let mut lines = String::from(
        "scope\tvariant\tsplit\tcompressor\tcompressed_bytes\traw_bytes\ttexels\tbits_per_texel\tvs_baseline\n",
    );
    let mut tune_base = None;
    let mut tune_rows: Vec<(String, Transform, u64, u64, u64)> = Vec::new();
    for (label, cfg, compressed, raw, texels) in eval_tune_variants(&materials, kind)? {
        if label == "baseline" {
            tune_base = Some(compressed);
        }
        tune_rows.push((label, cfg, compressed, raw, texels));
    }
    let base = tune_base.unwrap_or(1).max(1);
    for (label, _cfg, compressed, raw, texels) in &tune_rows {
        lines.push_str(&format!(
            "single\tsingle-axis:{label}\ttune\t{}\t{compressed}\t{raw}\t{texels}\t{:.4}\t{:+.2}%\n",
            kind.name(),
            *compressed as f64 * 8.0 / *texels as f64,
            100.0 * (*compressed as f64 / base as f64 - 1.0)
        ));
    }
    let find = |label: &str| tune_rows.iter().find(|(l, _, _, _, _)| l == label);
    // Pick best delta variant on tune, if it beats baseline.
    let mut best_delta = (base, EndpointDelta::None);
    for (label, delta) in [
        ("endpoint delta left", EndpointDelta::Left),
        ("endpoint delta top", EndpointDelta::Top),
        ("endpoint delta median", EndpointDelta::Median),
    ] {
        if let Some((_, _, c, _, _)) = find(label) {
            if *c < best_delta.0 {
                best_delta = (*c, delta);
            }
        }
    }
    let chosen_delta = best_delta.1;
    if let Some((_, _, c, _, _)) = find("block order Morton") {
        if *c < base {
            chosen_order = BlockOrder::Morton;
        }
    }
    let mut best_index = (base, IndexLayout::Packed);
    for (label, layout) in [
        ("index bitplane concat", IndexLayout::BitPlaneConcat),
        ("index bitplane split", IndexLayout::BitPlaneSplit),
    ] {
        if let Some((_, _, c, _, _)) = find(label) {
            if *c < best_index.0 {
                best_index = (*c, layout);
            }
        }
    }
    let chosen_index = best_index.1;
    let mut chosen = Transform {
        delta: chosen_delta,
        order: chosen_order,
        index: chosen_index,
    };
    // Evaluate the combination on the tune half and fall back to the best
    // single-axis choice if combining the axes interacts badly.
    let mut tune_combo: Option<(u64, u64, u64)> = tune_rows
        .iter()
        .find(|(_, cfg, _, _, _)| *cfg == chosen)
        .map(|(_, _, c, r, t)| (*c, *r, *t));
    if tune_combo.is_none() {
        tune_combo = Some(eval_transform(
            &materials,
            Some("tune"),
            chosen,
            kind,
            true,
        )?);
    }
    if let Some((_, best_cfg, best_c, best_r, best_t)) =
        tune_rows.iter().min_by_key(|(_, _, c, _, _)| *c)
    {
        if tune_combo.unwrap().0 > *best_c {
            eprintln!(
                "transforms: combination worse on tune; falling back to {:?}",
                best_cfg
            );
            chosen = *best_cfg;
            tune_combo = Some((*best_c, *best_r, *best_t));
        }
    }
    eprintln!(
        "transforms: tuned choice delta={:?} order={:?} index={:?}",
        chosen.delta, chosen.order, chosen.index
    );
    // Baseline compressed bytes come from the benchmark plus 8 bytes of chunk
    // framing per texture (two chunks per texture).
    let bench_text = std::fs::read_to_string(out_dir.join("bench.tsv"))
        .context("reading bench.tsv (run bench first)")?;
    let mut bench_bytes: BTreeMap<String, u64> = BTreeMap::new();
    for line in bench_text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() >= 4 && f[1] == kind.name() {
            bench_bytes.insert(f[0].to_string(), f[3].parse()?);
        }
    }
    for split in ["tune", "holdout", "michel"] {
        let texels: u64 = materials
            .iter()
            .filter(|m| m.split == split)
            .flat_map(|m| m.textures.iter())
            .map(texels_of)
            .sum();
        let raw: u64 = materials
            .iter()
            .filter(|m| m.split == split)
            .flat_map(|m| m.textures.iter())
            .map(|t| t.levels.iter().map(|l| l.blocks.len() as u64).sum::<u64>())
            .sum();
        let n_tex: u64 = materials
            .iter()
            .filter(|m| m.split == split)
            .map(|m| m.textures.len() as u64)
            .sum();
        let base_c = bench_bytes
            .get(split)
            .copied()
            .context("missing baseline bench row")?
            + 8 * n_tex;
        lines.push_str(&format!(
            "combo\tbaseline\t{split}\t{}\t{base_c}\t{raw}\t{texels}\t{:.4}\t+0.00%\n",
            kind.name(),
            base_c as f64 * 8.0 / texels.max(1) as f64
        ));
        let reused = tune_rows.iter().find(|(_, cfg, _, _, _)| *cfg == chosen);
        let (compressed, raw_c, texels_c) = if split == "tune" {
            if let Some((c, r, t)) = tune_combo {
                (c, r, t)
            } else if let Some((_, _, c, r, t)) = reused {
                (*c, *r, *t)
            } else {
                eval_transform(&materials, Some(split), chosen, kind, true)?
            }
        } else {
            eval_transform(&materials, Some(split), chosen, kind, true)?
        };
        lines.push_str(&format!(
            "combo\tchosen:{}\t{split}\t{}\t{compressed}\t{raw_c}\t{texels_c}\t{:.4}\t{:+.2}%\n",
            chosen.label(),
            kind.name(),
            compressed as f64 * 8.0 / texels_c.max(1) as f64,
            100.0 * (compressed as f64 / base_c.max(1) as f64 - 1.0)
        ));
    }
    output(&out_path, &fp, force, || Ok(lines.clone().into_bytes()))?;
    eprintln!("transforms: wrote {}", out_path.display());
    Ok(())
}

fn cmd_zstd_formats(args: &[String]) -> Result<()> {
    let cache_dir =
        PathBuf::from(arg(args, "--cache").unwrap_or_else(|| "target/lossless-exp/streams".into()));
    let out_dir =
        PathBuf::from(arg(args, "--out").unwrap_or_else(|| "target/lossless-exp/out".into()));
    let paths = cache_paths(&cache_dir)?;
    let fp = format!(
        "{}:{}:{}",
        VERSION,
        "zstd-formats",
        inputs_fingerprint(&paths)
    );
    let materials = load_all(&cache_dir)?;
    let mut totals: BTreeMap<(String, String, String), (u64, u64)> = BTreeMap::new();
    for m in &materials {
        let rows: Vec<Result<Vec<(String, String, String, u64, u64)>>> = m
            .textures
            .par_iter()
            .map(|t| {
                let (ends, indices) = compress::split_streams(t);
                let a = zstd::bulk::compress(&ends, 19)?.len() as u64;
                let b = zstd::bulk::compress(&indices, 19)?.len() as u64;
                let raw = (ends.len() + indices.len()) as u64;
                let fmt = match t.format {
                    ntc_lossless::Format::Bc1 => "bc1",
                    ntc_lossless::Format::Bc4 => "bc4",
                };
                Ok(vec![(
                    m.split.clone(),
                    fmt.to_string(),
                    t.channel.clone(),
                    raw,
                    a + b,
                )])
            })
            .collect();
        for row in rows {
            for (split, fmt, channel, raw, compressed) in row? {
                let e = totals.entry((split, fmt, channel)).or_insert((0, 0));
                e.0 += raw;
                e.1 += compressed;
            }
        }
        eprintln!("zstd-formats: {} ({})", m.name, m.split);
    }
    let mut out = String::from("split\tformat\tchannel\traw_bytes\tzstd_split_bytes\n");
    for ((split, fmt, channel), (raw, compressed)) in totals {
        out.push_str(&format!("{split}\t{fmt}\t{channel}\t{raw}\t{compressed}\n"));
    }
    idempotent_output(&out_dir.join("zstd-formats.tsv"), &fp, || {
        Ok(out.clone().into_bytes())
    })?;
    eprintln!("zstd-formats: wrote");
    Ok(())
}

fn cmd_all(args: &[String]) -> Result<()> {
    cmd_dump(args)?;
    cmd_audit(args)?;
    cmd_zstd_formats(args)?;
    cmd_bench(args)?;
    cmd_transforms(args)?;
    cmd_context(args)?;
    report::cmd_report(args)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("dump") => cmd_dump(&args),
        Some("audit") => cmd_audit(&args),
        Some("zstd-formats") => cmd_zstd_formats(&args),
        Some("bench") => cmd_bench(&args),
        Some("transforms") => cmd_transforms(&args),
        Some("context") => cmd_context(&args),
        Some("cm-normal") => {
            let cache_dir = PathBuf::from(
                arg(&args, "--cache").unwrap_or_else(|| "target/lossless-exp/streams".into()),
            );
            cm_normal::cmd_cm_normal(&args, &cache_dir)
        }
        Some("cm-audit") => {
            let cache_dir = PathBuf::from(
                arg(&args, "--cache").unwrap_or_else(|| "target/lossless-exp/streams".into()),
            );
            let out_dir = PathBuf::from(
                arg(&args, "--out").unwrap_or_else(|| "target/lossless-exp/out".into()),
            );
            cm_audit::cmd_cm_audit(&args, &cache_dir, &out_dir)
        }
        Some("cm") => {
            let cache_dir = PathBuf::from(
                arg(&args, "--cache").unwrap_or_else(|| "target/lossless-exp/streams".into()),
            );
            let out_dir = PathBuf::from(
                arg(&args, "--out").unwrap_or_else(|| "target/lossless-exp/out".into()),
            );
            cm::cmd_cm(&args, &cache_dir, &out_dir)
        }
        Some("report") => report::cmd_report(&args),
        Some("all") => cmd_all(&args),
        _ => usage(),
    }
}
