//! `weft conformance`: small versioned test vector and a checker for independent decoders.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use clap::{Args, Subcommand};
use sha2::{Digest, Sha256};
use weft::tsnc::Tsnc;
use weft_encode::{compress, CompressOptions, Material, Preset};

#[derive(Args)]
pub struct ConformanceArgs {
    #[command(subcommand)]
    cmd: ConformanceCmd,
}

#[derive(Subcommand)]
enum ConformanceCmd {
    /// Train a small deterministic vector and write vector.tsncx + expected.json.
    Gen {
        #[arg(long)]
        out: PathBuf,
    },
    /// Check a folder: CPU reference decode hashes, and with --gpu the GPU decode within 1e-3.
    Check {
        dir: PathBuf,
        #[arg(long)]
        gpu: bool,
    },
}

const VECTOR_SIZE: u32 = 64;
const MIPS: u32 = 4;

fn wave(freq: f32, phase: f32) -> f32 {
    let mut x = (phase).sin() * 0.5 + 0.5;
    x = (x * freq).fract();
    x.clamp(0.0, 1.0)
}

fn sha(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn expected_json(tsnc: &Tsnc) -> Result<String> {
    let mut s = String::from("{\n  \"version\": 1,\n  \"size\": 64,\n  \"mips\": [\n");
    for level in 0..MIPS {
        let (w, h, data) = tsnc.decode_mip(level)?;
        s.push_str(&format!(
            "    {{\"level\": {level}, \"width\": {w}, \"height\": {h}, \"channels\": {}, \"sha256_f32_le\": \"{}\", \"sha256_u8\": \"{}\"}}{}\n",
            tsnc.output_channels(),
            sha(&f32_bytes(&data)),
            sha(&data.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect::<Vec<_>>()),
            if level + 1 == MIPS { "" } else { "," }
        ));
    }
    s.push_str("  ]\n}\n");
    Ok(s)
}

fn gen(out: &Path) -> Result<()> {
    let mut mat = Material::new(VECTOR_SIZE)?;
    let n = (VECTOR_SIZE * VECTOR_SIZE) as usize;
    let names = [
        "base_r",
        "base_g",
        "base_b",
        "normal_x",
        "normal_y",
        "normal_z",
        "ao",
        "roughness",
        "metalness",
    ];
    for (c, name) in names.iter().enumerate() {
        let plane: Vec<f32> = (0..n)
            .map(|i| {
                let x = (i as u32 % VECTOR_SIZE) as f32 / VECTOR_SIZE as f32;
                let y = (i as u32 / VECTOR_SIZE) as f32 / VECTOR_SIZE as f32;
                wave(
                    3.0 + c as f32,
                    x * 6.0 + y * (2.0 + c as f32) + c as f32 * 0.7,
                )
            })
            .collect();
        mat.push((*name).to_string(), plane)?;
    }
    let opts = CompressOptions {
        iterations: Some(60),
        verbose: false,
        prefer_normals: false,
        normal_boost: None,
        rdo_drop: Some(0),
        profile: false,
        rdo_round: false,
    };
    let bundle = compress(&mat, Preset::Preview, &opts)?;
    let tsnc = bundle.tsnc()?;
    std::fs::create_dir_all(out)?;
    let container = weft::tsnx::Weft {
        tsnc: bundle.bytes.clone(),
        plane: None,
        channels: Some(bundle.channels.clone()),
        dims: Some((VECTOR_SIZE, VECTOR_SIZE)),
    };
    std::fs::write(out.join("vector.tsncx"), container.to_bytes())?;
    std::fs::write(out.join("expected.json"), expected_json(&tsnc)?)?;
    std::fs::write(
        out.join("README.md"),
        "# weft conformance vector v1\n\n`vector.tsncx`: deterministic 64x64 preview bundle (9 channels, 4 mips).\n`expected.json`: SHA-256 of the CPU reference decode for mips 0..3 as f32 little-endian and as rounded u8.\nCheck with `weft conformance check conformance --gpu`.\n",
    )?;
    println!(
        "wrote {}/vector.tsncx ({} bytes) and expected.json",
        out.display(),
        container.to_bytes().len()
    );
    Ok(())
}

fn check(dir: &Path, gpu: bool) -> Result<()> {
    let bytes = std::fs::read(dir.join("vector.tsncx"))
        .with_context(|| format!("reading {}/vector.tsncx", dir.display()))?;
    let tsnc_bytes = if weft::tsnx::Weft::is_weft(&bytes) {
        weft::tsnx::Weft::parse(&bytes)?.tsnc
    } else {
        bytes
    };
    let tsnc = Tsnc::parse(&tsnc_bytes)?;
    let expected = std::fs::read_to_string(dir.join("expected.json"))?;
    let mut checked = 0;
    for level in 0..MIPS {
        let (w, h, data) = tsnc.decode_mip(level)?;
        let want = format!("sha256_f32_le\": \"{}\"", sha(&f32_bytes(&data)));
        let want_u8 = format!(
            "sha256_u8\": \"{}\"",
            sha(&data
                .iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
                .collect::<Vec<_>>())
        );
        ensure!(
            expected.contains(&want) || expected.contains(&want_u8),
            "mip {level} mismatch: cpu hash {want} / {want_u8} not in expected.json"
        );
        checked += 1;
        if gpu {
            let dec = weft_vk::GpuDecoder::new().map_err(|e| anyhow::anyhow!("{e}"))?;
            let job =
                weft_vk::tsnc::TsncGpu::new(&dec, &tsnc).map_err(|e| anyhow::anyhow!("{e}"))?;
            let g = job
                .decode_mip(level, weft_vk::tsnc::Accumulator::F32)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let max = g
                .iter()
                .zip(&data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            ensure!(max < 1e-3, "mip {level}: GPU vs CPU max abs {max} >= 1e-3");
            println!("mip {level} {w}x{h}: cpu hash ok, gpu max abs {max:.6}");
        } else {
            println!("mip {level} {w}x{h}: cpu hash ok");
        }
    }
    println!("conformance: OK ({checked} mips, gpu={gpu})");
    Ok(())
}

pub fn run(args: ConformanceArgs) -> Result<()> {
    match args.cmd {
        ConformanceCmd::Gen { out } => gen(&out),
        ConformanceCmd::Check { dir, gpu } => check(&dir, gpu),
    }
}
