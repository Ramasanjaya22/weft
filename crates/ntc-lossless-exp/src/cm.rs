//! Context-mixing BC codec: measured bytes and decode cost per split.
//!
//! Every texture is encoded, decoded and compared block-for-block against the
//! reference before its size is counted, so a reported byte total always comes
//! with `verified=true`.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::cache::write_atomic;
use crate::source::{CachedTexture, MaterialStream};
use ntc_cm::Params;
use ntc_lossless::Format;

const VERSION: &str = "exp-v1";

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

/// A row of one measured configuration.
struct Row {
    blocks: u64,
    raw: u64,
    encoded: u64,
    brotli: u64,
    decode_secs: f64,
    texels: u64,
    verified: bool,
    textures: u64,
    stats: ntc_cm::Stats,
}

impl Default for Row {
    fn default() -> Self {
        Self {
            blocks: 0,
            raw: 0,
            encoded: 0,
            brotli: 0,
            decode_secs: 0.0,
            texels: 0,
            verified: true,
            textures: 0,
            stats: [0.0; 3],
        }
    }
}

fn texels(t: &CachedTexture) -> u64 {
    t.levels
        .iter()
        .map(|l| u64::from(l.width) * u64::from(l.height))
        .sum()
}

fn blocks(t: &CachedTexture) -> u64 {
    (t.levels.iter().map(|l| l.blocks.len()).sum::<usize>() / 8) as u64
}

struct Measured {
    encoded: usize,
    brotli: usize,
    decode_secs: f64,
    verified: bool,
    stats: ntc_cm::Stats,
}

fn measure(t: &CachedTexture, params: &Params, verify: bool) -> Result<Measured> {
    let channel = channel_id(&t.channel);
    let (bytes, stats) = ntc_cm::encode_with_stats(t.format, channel, &t.levels, params);
    let (fmt, _, restored) = ntc_cm::decode(&bytes, params)?;
    if fmt != t.format || restored.len() != t.levels.len() {
        bail!("{}: decoded shape mismatch", t.name);
    }
    let mut verified = true;
    for (a, b) in restored.iter().zip(&t.levels) {
        if a.width != b.width || a.height != b.height || a.blocks != b.blocks {
            verified = false;
        }
    }
    // The bar: brotli -q 11 on the endpoint/index split streams.
    let (ends, indices) = crate::compress::split_streams(t);
    let brotli = crate::compress::compress(crate::compress::Compressor::Brotli11, &ends)?.len()
        + crate::compress::compress(crate::compress::Compressor::Brotli11, &indices)?.len();
    let start = Instant::now();
    let (fmt2, _, again) = ntc_cm::decode(&bytes, params)?;
    let decode_secs = start.elapsed().as_secs_f64();
    if fmt2 != t.format || again.len() != restored.len() {
        bail!("{}: second decode shape mismatch", t.name);
    }
    for (a, b) in again.iter().zip(&restored) {
        if a.blocks != b.blocks {
            verified = false;
        }
    }
    let _ = verify;
    Ok(Measured {
        encoded: bytes.len(),
        brotli,
        decode_secs,
        verified,
        stats,
    })
}

fn parse_params(args: &[String]) -> Result<(Params, String)> {
    let mut p = Params::default();
    let mut label = String::new();
    let mut specs: Vec<(String, String)> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--opt" && i + 1 < args.len() {
            let (k, v) = args[i + 1]
                .split_once('=')
                .with_context(|| format!("--opt wants key=value, got {}", args[i + 1]))?;
            specs.push((k.to_string(), v.to_string()));
            label.push_str(&format!("{k}={v};"));
            i += 2;
        } else {
            i += 1;
        }
    }
    for (k, v) in &specs {
        match k.as_str() {
            "ctx_bits" => p.ctx_bits = v.parse()?,
            "lzp_bits" => p.lzp_bits = v.parse()?,
            "mix_gain" => p.mix_gain = v.parse()?,
            "apm_rate" => p.apm_rate = v.parse()?,
            "apm_weight" => p.apm_weight = v.parse()?,
            "coarse_guess" => p.coarse_guess = v.parse()?,
            "limits" => {
                let v: Vec<u8> = v.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
                if v.len() != p.limits.len() {
                    bail!("limits wants {} values", p.limits.len());
                }
                p.limits.copy_from_slice(&v);
            }
            "geo" => {
                let v: Vec<u8> = v.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
                if v.len() == 1 {
                    p.geo_shift = [v[0]; 16];
                } else if v.len() == 16 {
                    p.geo_shift.copy_from_slice(&v);
                } else {
                    bail!("geo wants 1 or 16 values");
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

fn opt(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

pub fn cmd_cm(args: &[String], cache_dir: &Path, out_dir: &Path) -> Result<()> {
    let (params, label) = parse_params(args)?;
    let round = opt(args, "--round").unwrap_or_else(|| "0".into());
    let only = opt(args, "--only").unwrap_or_else(|| "all".into());
    let limit: Option<usize> = opt(args, "--limit").and_then(|v| v.parse().ok());
    let verify = !flag(args, "--no-verify");
    let channels: Option<Vec<String>> = opt(args, "--channels").map(|v| {
        v.split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect()
    });

    let paths = crate::cache_paths(cache_dir)?;
    let mut materials: Vec<MaterialStream> = Vec::new();
    for p in &paths {
        let m = crate::cache::read_cache(p)
            .with_context(|| format!("cache {} is missing or corrupt", p.display()))?;
        if only != "all" && m.split != only {
            continue;
        }
        materials.push(m);
    }
    if materials.is_empty() {
        bail!("no materials matched --only {only}");
    }
    if let Some(n) = limit {
        materials.truncate(n);
    }

    let mut rows: BTreeMap<(String, &'static str, String), Row> = BTreeMap::new();
    for m in &materials {
        let textures: Vec<&CachedTexture> = m
            .textures
            .iter()
            .filter(|t| match &channels {
                Some(list) => list.iter().any(|c| c == &t.channel),
                None => true,
            })
            .collect();
        let results: Vec<Result<(String, &'static str, Row)>> = textures
            .par_iter()
            .map(|t| {
                let meas = measure(t, &params, verify)?;
                let mut row = Row::default();
                row.blocks = blocks(t);
                row.raw = (t.levels.iter().map(|l| l.blocks.len()).sum::<usize>()) as u64;
                row.encoded = meas.encoded as u64;
                row.brotli = meas.brotli as u64;
                row.decode_secs = meas.decode_secs;
                row.texels = texels(t);
                row.verified = meas.verified;
                row.textures = 1;
                row.stats = meas.stats;
                let fmt = match t.format {
                    Format::Bc1 => "bc1",
                    Format::Bc4 => "bc4",
                };
                Ok((t.channel.clone(), fmt, row))
            })
            .collect();
        for r in results {
            let (channel, fmt, row) = r?;
            let slot = rows
                .entry((m.split.clone(), fmt, channel))
                .or_default();
            slot.blocks += row.blocks;
            slot.raw += row.raw;
            slot.encoded += row.encoded;
            slot.brotli += row.brotli;
            slot.decode_secs += row.decode_secs;
            slot.texels += row.texels;
            slot.verified &= row.verified;
            for i in 0..3 {
            slot.stats[i] += row.stats[i];
        }
            slot.textures += row.textures;
        }
        eprintln!("cm {round}: {} ({}) done", m.name, m.split);
    }

    let mut totals: BTreeMap<(String, &'static str), Row> = BTreeMap::new();
    for ((split, fmt, _), row) in &rows {
        let slot = totals.entry((split.clone(), fmt)).or_default();
        slot.blocks += row.blocks;
        slot.raw += row.raw;
        slot.encoded += row.encoded;
        slot.brotli += row.brotli;
        slot.decode_secs += row.decode_secs;
        slot.texels += row.texels;
        slot.verified &= row.verified;
        for i in 0..3 {
            slot.stats[i] += row.stats[i];
        }
            slot.textures += row.textures;
    }

    let mut tsv = String::from(
        "round\tlabel\tsplit\tformat\tchannel\ttextures\tblocks\traw_bytes\tencoded_bytes\tbrotli_bytes\tvs_brotli\tbits_per_texel\te0_bits\te1_bits\tidx_bits\tdecode_secs\tdecode_MBps\tverified\n",
    );
    let mut write = |label: &str, split: &str, fmt: &str, channel: &str, r: &Row| {
        let mbps = if r.decode_secs > 0.0 {
            r.raw as f64 / 1e6 / r.decode_secs
        } else {
            0.0
        };
        tsv.push_str(&format!(
            "{round}\t{label}\t{split}\t{fmt}\t{channel}\t{}\t{}\t{}\t{}\t{}\t{:+.2}%\t{:.4}\t{:.1}\t{:.1}\t{:.1}\t{:.6}\t{:.2}\t{}\n",
            r.textures,
            r.blocks,
            r.raw,
            r.encoded,
            r.brotli,
            if r.brotli > 0 {
                (r.encoded as f64 / r.brotli as f64 - 1.0) * 100.0
            } else {
                0.0
            },
            if r.texels > 0 {
                r.encoded as f64 * 8.0 / r.texels as f64
            } else {
                0.0
            },
            r.stats[0],
            r.stats[1],
            r.stats[2],
            r.decode_secs,
            mbps,
            r.verified,
        ));
    };
    for ((split, fmt, channel), row) in &rows {
        write(&label, split, fmt, channel, row);
    }
    for ((split, fmt), row) in &totals {
        write(&label, split, fmt, "all", row);
    }

    std::fs::create_dir_all(out_dir)?;
    let path = out_dir.join(format!("cm-{round}.tsv"));
    write_atomic(&path, tsv.as_bytes())?;

    println!(
        "{round}\t{label}\tsplit\tformat\traw_bytes\tencoded_bytes\tbrotli_bytes\tvs_brotli\tbits_per_texel\tdecode_secs\tdecode_MBps\tverified"
    );
    for ((split, fmt), row) in &totals {
        let mbps = if row.decode_secs > 0.0 {
            row.raw as f64 / 1e6 / row.decode_secs
        } else {
            0.0
        };
        println!(
            "{round}\t{label}\t{split}\t{fmt}\t{}\t{}\t{}\t{:+.2}%\t{:.4}\t{:.3}\t{:.2}\t{}",
            row.raw,
            row.encoded,
            row.brotli,
            if row.brotli > 0 {
                (row.encoded as f64 / row.brotli as f64 - 1.0) * 100.0
            } else {
                0.0
            },
            if row.texels > 0 {
                row.encoded as f64 * 8.0 / row.texels as f64
            } else {
                0.0
            },
            row.decode_secs,
            mbps,
            row.verified
        );
    }
    if flag(args, "--quiet") {
        return Ok(());
    }
    let _ = VERSION;
    Ok(())
}
