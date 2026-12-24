//! Context-mixing BC codec: measured bytes and decode cost per split.
//!
//! Every texture is encoded twice (determinism), decoded and compared by
//! SHA-256 of the BC blocks of every mip level. Encoding runs on all threads;
//! decode time is measured afterwards, one texture at a time on one thread.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::cache::write_atomic;
use crate::compress::{compress, split_streams, Compressor};
use crate::source::CachedTexture;
use bc_lossless::{Format, Level};
use context_mixer::Params;

/// Fixed channel ids, shared by the parameter table and the report.
pub fn channel_id(channel: &str) -> u8 {
    match channel {
        "base" => 0,
        "ao" => 1,
        "displacement" => 2,
        "mask_g" => 3,
        "mask_r" => 4,
        "metalness" => 5,
        "normal_x" => 6,
        "normal_y" => 7,
        "normal_z" => 8,
        "roughness" => 9,
        "thickness" => 10,
        _ => 11,
    }
}

#[derive(Clone, Default)]
struct Row {
    textures: u64,
    blocks: u64,
    raw: u64,
    encoded: u64,
    brotli_ends: u64,
    brotli_idx: u64,
    decode_secs: f64,
    stats: context_mixer::Stats,
}

impl Row {
    fn add(&mut self, o: &Row) {
        self.textures += o.textures;
        self.blocks += o.blocks;
        self.raw += o.raw;
        self.encoded += o.encoded;
        self.brotli_ends += o.brotli_ends;
        self.brotli_idx += o.brotli_idx;
        self.decode_secs += o.decode_secs;
        for (a, b) in self.stats.iter_mut().zip(o.stats) {
            *a += b;
        }
    }

    fn brotli(&self) -> u64 {
        self.brotli_ends + self.brotli_idx
    }

    fn vs_brotli(&self) -> f64 {
        (self.encoded as f64 / self.brotli() as f64 - 1.0) * 100.0
    }

    fn mbps(&self) -> f64 {
        self.raw as f64 / 1e6 / self.decode_secs
    }
}

fn digest(levels: &[Level]) -> [u8; 32] {
    let mut h = Sha256::new();
    for l in levels {
        h.update(l.width.to_le_bytes());
        h.update(l.height.to_le_bytes());
        h.update(&l.blocks);
    }
    h.finalize().into()
}

/// Tuning sample: the top-left `1/d x 1/d` of every mip level, in blocks.
fn crop(t: &CachedTexture, d: u32) -> CachedTexture {
    let mut t = t.clone();
    for l in &mut t.levels {
        let full = l.width.div_ceil(4) as usize;
        let (w, h) = (l.width.div_ceil(d).max(1), l.height.div_ceil(d).max(1));
        let (bw, bh) = (w.div_ceil(4) as usize, h.div_ceil(4) as usize);
        l.blocks = (0..bh)
            .flat_map(|y| l.blocks[y * full * 8..(y * full + bw) * 8].to_vec())
            .collect();
        (l.width, l.height) = (w, h);
    }
    t
}

fn encode(t: &CachedTexture, params: &Params) -> Result<(Vec<u8>, Row)> {
    let channel = channel_id(&t.channel);
    let (bytes, stats) = context_mixer::encode_with_stats(t.format, channel, &t.levels, params);
    if context_mixer::encode(t.format, channel, &t.levels, params) != bytes {
        bail!("{}: encode is not deterministic", t.name);
    }
    let (ends, indices) = split_streams(t);
    let raw = (ends.len() + indices.len()) as u64;
    let row = Row {
        textures: 1,
        blocks: raw / 8,
        raw,
        encoded: bytes.len() as u64,
        brotli_ends: compress(Compressor::Brotli11, &ends)?.len() as u64,
        brotli_idx: compress(Compressor::Brotli11, &indices)?.len() as u64,
        decode_secs: 0.0,
        stats,
    };
    Ok((bytes, row))
}

/// Single-threaded timed decode, checked against the reference blocks.
fn decode(t: &CachedTexture, bytes: &[u8], params: &Params) -> Result<f64> {
    let start = Instant::now();
    let (fmt, _, levels) = context_mixer::decode(bytes, params)?;
    let secs = start.elapsed().as_secs_f64();
    if fmt != t.format || digest(&levels) != digest(&t.levels) {
        bail!("{}: decoded blocks differ from reference", t.name);
    }
    Ok(secs)
}

fn opt(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn list<T: std::str::FromStr>(v: &str) -> Result<Vec<T>>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    Ok(v.split(',').map(str::parse).collect::<Result<_, _>>()?)
}

fn parse_params(args: &[String]) -> Result<(Params, String)> {
    let mut p = Params::default();
    let mut label = String::new();
    for w in args.windows(2).filter(|w| w[0] == "--opt") {
        let (k, v) = w[1]
            .split_once('=')
            .with_context(|| format!("--opt wants key=value, got {}", w[1]))?;
        label.push_str(&format!("{k}={v};"));
        match k {
            "ctx_bits" => p.ctx_bits = v.parse()?,
            "lzp_bits" => p.lzp_bits = v.parse()?,
            "mix_gain" => p.mix_gain = v.parse()?,
            "apm_rate" => p.apm_rate = v.parse()?,
            "apm_weight" => p.apm_weight = v.parse()?,
            "coarse_guess" => p.coarse_guess = v.parse()?,
            "limits" => {
                let v = list::<u8>(v)?;
                if v.len() != p.limits.len() {
                    bail!("limits wants {} values", p.limits.len());
                }
                p.limits.copy_from_slice(&v);
            }
            "geo" => {
                let v = list::<u8>(v)?;
                match v.len() {
                    1 => p.geo_shift = [v[0]; 16],
                    16 => p.geo_shift.copy_from_slice(&v),
                    _ => bail!("geo wants 1 or 16 values"),
                }
            }
            other => bail!("unknown --opt {other}"),
        }
    }
    if label.is_empty() {
        label.push_str("defaults");
    }
    Ok((p, label))
}

const HEADER: &str = "round\tlabel\tsplit\tformat\tchannel\ttextures\tblocks\traw_bytes\t\
encoded_bytes\tbrotli_bytes\tbrotli_ends\tbrotli_idx\tvs_brotli\te0_bytes\te1_bytes\t\
idx_bytes\tflag_bytes\tdecode_MBps\n";

fn line(round: &str, label: &str, key: &(String, String, String), r: &Row) -> String {
    let [e0, e1, idx, flags] = r.stats.map(|bits| (bits / 8.0).round() as u64);
    format!(
        "{round}\t{label}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:+.2}%\t{e0}\t{e1}\t{idx}\t{flags}\t{:.2}\n",
        key.0,
        key.1,
        key.2,
        r.textures,
        r.blocks,
        r.raw,
        r.encoded,
        r.brotli(),
        r.brotli_ends,
        r.brotli_idx,
        r.vs_brotli(),
        r.mbps(),
    )
}

/// `cm --round NAME [--only SPLIT] [--channels a,b] [--limit N] [--crop D] [--opt k=v]...
/// [--log FILE]`: full table to `cm-NAME.tsv`, per-split totals to stdout and
/// appended to the log.
pub fn cmd_cm(args: &[String], cache_dir: &Path, out_dir: &Path) -> Result<()> {
    let (params, label) = parse_params(args)?;
    let round = opt(args, "--round").unwrap_or_else(|| "0".into());
    let only = opt(args, "--only").unwrap_or_else(|| "all".into());
    let limit: usize = match opt(args, "--limit") {
        Some(v) => v.parse()?,
        None => usize::MAX,
    };
    let sample: u32 = match opt(args, "--crop") {
        Some(v) => v.parse()?,
        None => 1,
    };
    let label = if sample > 1 {
        format!("crop={sample};{label}")
    } else {
        label
    };
    let channels: Option<Vec<String>> = opt(args, "--channels").map(|v| {
        v.split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    });

    let mut rows: BTreeMap<(String, String, String), Row> = BTreeMap::new();
    let mut materials = 0;
    for p in &crate::cache_paths(cache_dir)? {
        if materials == limit {
            break;
        }
        let m = crate::cache::read_cache(p)
            .with_context(|| format!("cache {} is missing or corrupt", p.display()))?;
        if only != "all" && m.split != only {
            continue;
        }
        materials += 1;
        let textures: Vec<CachedTexture> = m
            .textures
            .iter()
            .filter(|t| channels.as_ref().is_none_or(|l| l.contains(&t.channel)))
            .map(|t| crop(t, sample))
            .collect();
        let encoded = textures
            .par_iter()
            .map(|t| encode(t, &params))
            .collect::<Result<Vec<_>>>()?;
        for (t, (bytes, mut row)) in textures.iter().zip(encoded) {
            row.decode_secs = decode(t, &bytes, &params)?;
            let fmt = match t.format {
                Format::Bc1 => "bc1",
                Format::Bc4 => "bc4",
            };
            rows.entry((m.split.clone(), fmt.into(), t.channel.clone()))
                .or_default()
                .add(&row);
        }
        eprintln!("cm {round}: {} ({}) done", m.name, m.split);
    }
    if materials == 0 {
        bail!("no materials matched --only {only}");
    }

    let mut totals: BTreeMap<(String, String, String), Row> = BTreeMap::new();
    for ((split, fmt, _), row) in &rows {
        for fmt in [fmt.as_str(), "all"] {
            totals
                .entry((split.clone(), fmt.into(), "all".into()))
                .or_default()
                .add(row);
        }
    }

    let mut tsv = String::from(HEADER);
    let mut summary = String::new();
    for (key, row) in &rows {
        tsv.push_str(&line(&round, &label, key, row));
    }
    for (key, row) in &totals {
        summary.push_str(&line(&round, &label, key, row));
    }
    tsv.push_str(&summary);

    std::fs::create_dir_all(out_dir)?;
    write_atomic(&out_dir.join(format!("cm-{round}.tsv")), tsv.as_bytes())?;
    if let Some(log) = opt(args, "--log") {
        let fresh = !Path::new(&log).exists();
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log)
            .with_context(|| format!("open log {log}"))?;
        if fresh {
            f.write_all(HEADER.as_bytes())?;
        }
        f.write_all(summary.as_bytes())?;
    }
    print!("{HEADER}{summary}");
    Ok(())
}
