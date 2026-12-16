//! `ntc-lossless encode` writes the files, the reference texel hashes and the
//! size table; `ntc-lossless verify` decodes those files in a fresh process.

mod dataset;
mod sheet;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use ntc_lossless::{decode, encode, texels, Encoded, Format, Level, Search};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use dataset::Texture;

fn hash_lines(name: &str, format: Format, chain: &[Level]) -> Result<String> {
    let mut out = String::new();
    for (mip, level) in chain.iter().enumerate() {
        let digest = Sha256::digest(texels(format, level)?);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        writeln!(
            out,
            "{hex}  {name} mip{mip} {}x{}",
            level.width, level.height
        )?;
    }
    Ok(out)
}

fn zstd19(bytes: &[u8]) -> Result<usize> {
    Ok(zstd::bulk::compress(bytes, 19)?.len())
}

/// Raw bytes, zstd -19 of the blocks, zstd -19 of the endpoint and index
/// streams apart. Each texture is one stream over its whole mip chain.
fn baselines(texture: &Texture) -> Result<[usize; 3]> {
    let raw: Vec<u8> = texture
        .chain
        .iter()
        .flat_map(|l| l.blocks.iter().copied())
        .collect();
    let split = texture.format.endpoint_bytes();
    let ends: Vec<u8> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .flat_map(|b| b[..split].to_vec())
        .collect();
    let indices: Vec<u8> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .flat_map(|b| b[split..].to_vec())
        .collect();
    Ok([raw.len(), zstd19(&raw)?, zstd19(&ends)? + zstd19(&indices)?])
}

fn psnr(texture: &Texture, level: &Level) -> Result<f64> {
    let rgba = texels(texture.format, level)?;
    let channels = texture.format.channels();
    let sum: u64 = texture
        .source
        .chunks_exact(channels)
        .zip(rgba.as_chunks::<4>().0)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
        .sum();
    Ok(10.0 * (255.0f64.powi(2) * texture.source.len() as f64 / sum as f64).log10())
}

struct Encoding {
    texture: Texture,
    decoded: Vec<Level>,
    ours: Encoded,
}

fn encode_set(textures: Vec<Texture>, out: &Path, report: &mut String) -> Result<Vec<Encoding>> {
    writeln!(
        report,
        "\n| texture | texels | raw BC | zstd raw | zstd split | ours spec | ours tuned | \
         tuned endpoints / indices / predictor / header | free texels | PSNR vs source |\n\
         |---|---|---|---|---|---|---|---|---|---|"
    )?;
    let mut results = Vec::new();
    let mut hashes = String::new();
    let mut totals = [0usize; 10];
    for texture in textures {
        let started = Instant::now();
        let [raw, zraw, zsplit] = baselines(&texture)?;
        let spec = encode(texture.format, &texture.chain, Search::Spec)?
            .bytes
            .len();
        let ours = encode(texture.format, &texture.chain, Search::Tuned)?;
        std::fs::write(out.join(format!("{}.ntcl", texture.name)), &ours.bytes)?;
        let (format, decoded) = decode(&ours.bytes)?;
        ensure!(format == texture.format, "format changed");
        let want = hash_lines(&texture.name, format, &texture.chain)?;
        if hash_lines(&texture.name, format, &decoded)? != want {
            bail!(
                "G1 FAILED: {} does not decode to the reference texels",
                texture.name
            );
        }
        hashes.push_str(&want);
        let texel_count: usize = texture
            .chain
            .iter()
            .map(|l| l.width as usize * l.height as usize)
            .sum();
        let s = &ours.stats;
        let row = [
            texel_count,
            raw,
            zraw,
            zsplit,
            spec,
            ours.bytes.len(),
            s.endpoint_bytes,
            s.index_bytes,
            s.model_bytes,
            s.header_bytes,
        ];
        for (t, v) in totals.iter_mut().zip(row) {
            *t += v;
        }
        writeln!(
            report,
            "| {} | {texel_count} | {raw} | {zraw} | {zsplit} | {spec} | {} | {} / {} / {} / {} | {} | {:.2} dB |",
            texture.name,
            ours.bytes.len(),
            s.endpoint_bytes,
            s.index_bytes,
            s.model_bytes,
            s.header_bytes,
            s.free_texels,
            psnr(&texture, &decoded[0])?,
        )?;
        eprintln!(
            "{}: {:.1} s, mip 0 variant {:?}",
            texture.name,
            started.elapsed().as_secs_f64(),
            s.variants[0]
        );
        results.push(Encoding {
            texture,
            decoded,
            ours,
        });
    }
    let [texel_count, raw, zraw, zsplit, spec, tuned, ends, idx, model, header] = totals;
    writeln!(
        report,
        "| total | {texel_count} | {raw} | {zraw} | {zsplit} | {spec} | {tuned} | {ends} / {idx} / {model} / {header} | | |"
    )?;
    writeln!(report, "\n| total | bytes | bits per texel | saved vs raw BC | vs zstd split |\n|---|---|---|---|---|")?;
    for (name, bytes) in [
        ("raw BC", raw),
        ("zstd -19 raw", zraw),
        ("zstd -19 split", zsplit),
        ("ours spec", spec),
        ("ours tuned", tuned),
    ] {
        writeln!(
            report,
            "| {name} | {bytes} | {:.3} | {:.1}% | {:+.1}% |",
            bytes as f64 * 8.0 / texel_count as f64,
            100.0 * (1.0 - bytes as f64 / raw as f64),
            100.0 * (bytes as f64 / zsplit as f64 - 1.0),
        )?;
    }
    let name = results[0]
        .texture
        .name
        .split('-')
        .next()
        .unwrap_or("set")
        .to_string();
    std::fs::write(out.join(format!("{name}-reference.sha256")), hashes)?;
    Ok(results)
}

fn run_encode(data: &Path, refs: Option<&Path>, out: &Path) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let mut report = String::from("rgbcx 0.1 Balanced. Sizes in bytes.\n");
    let michel = encode_set(dataset::michel(data)?, out, &mut report)?;
    let view = |label, names: &[&str]| -> Result<sheet::View> {
        let planes = names
            .iter()
            .map(|n| {
                let r = michel
                    .iter()
                    .find(|r| r.texture.name == format!("michel-{n}"))
                    .with_context(|| format!("no texture {n}"))?;
                Ok((
                    &r.texture,
                    &r.decoded[0],
                    r.ours.stats.mip0_index_bits.as_slice(),
                ))
            })
            .collect::<Result<_>>()?;
        Ok(sheet::View { label, planes })
    };
    let views = [
        view("BASE", &["base"])?,
        view("NORMAL", &["normal_x", "normal_y", "normal_z"])?,
        view("ROUGH", &["roughness"])?,
    ];
    let worst = sheet::write(&out.join("sheet.png"), &views)?;
    writeln!(
        report,
        "\nsheet.png: largest crop difference {worst} of 255"
    )?;
    if let Some(refs) = refs {
        encode_set(dataset::tsnc(refs)?, out, &mut report)?;
    }
    std::fs::write(out.join("report.md"), &report)?;
    println!("{report}");
    Ok(())
}

/// Decode every `.ntcl` in `dir` and print the texel hashes in the order of
/// the reference file; decode times go to stderr.
fn run_verify(dir: &Path, names: &[String]) -> Result<()> {
    let outputs = names
        .par_iter()
        .map(|name| {
            let bytes = std::fs::read(dir.join(format!("{name}.ntcl")))?;
            let mut times = Vec::new();
            let mut result = None;
            for _ in 0..3 {
                let started = Instant::now();
                result = Some(decode(&bytes)?);
                times.push(started.elapsed().as_secs_f64());
            }
            times.sort_by(f64::total_cmp);
            let (format, chain) = result.context("no decode")?;
            let size = format!("{}x{}", chain[0].width, chain[0].height);
            Ok((hash_lines(name, format, &chain)?, times[1], size))
        })
        .collect::<Result<Vec<_>>>()?;
    for (name, (hashes, seconds, size)) in names.iter().zip(&outputs) {
        print!("{hashes}");
        eprintln!(
            "decode {name} {size} full chain: {:.3} s (median of 3, one thread)",
            seconds
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["encode", data, out] => run_encode(Path::new(data), None, Path::new(out)),
        ["encode", data, out, refs] => {
            run_encode(Path::new(data), Some(&PathBuf::from(refs)), Path::new(out))
        }
        ["verify", dir, names @ ..] if !names.is_empty() => run_verify(
            Path::new(dir),
            &names.iter().map(|n| n.to_string()).collect::<Vec<_>>(),
        ),
        _ => bail!("usage: ntc-lossless encode <data> <out> [tsnc-refs] | verify <out> <name>..."),
    }
}
