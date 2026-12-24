//! `weft dds-cache`: decode every mip of a `.tsncx` on the GPU and write engine-native DDS caches
//! (BC1 for base and arm, BC5 for normals, BC4 for displacement). The neural bundle stays the
//! shippable artifact; the DDS files are the GPU-capacity cache (mip chain included).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Args;
use weft_vk::tsnc::{Accumulator, TsncGpu};
use weft_vk::GpuDecoder;

#[derive(Args)]
pub struct DdsCacheArgs {
    /// Input `.tsncx` (or `.tsnc` with a `.channels` sidecar).
    input: PathBuf,
    /// Output folder for the `.dds` files.
    out_dir: PathBuf,
    /// Output name prefix (default: input file stem).
    #[arg(long)]
    prefix: Option<String>,
    /// Flip the green channel of the normal map (OpenGL source -> DirectX/Unreal convention).
    #[arg(long)]
    flip_normal_y: bool,
    /// Encode base and arm as BC7 with an external bc7enc binary (better quality, 2x bytes).
    #[arg(long)]
    bc7: bool,
    /// Path to the bc7enc executable (bc7enc_rdo); required with --bc7.
    #[arg(long)]
    bc7enc: Option<PathBuf>,
}

const DDSD_CAPS: u32 = 0x1;
const DDSD_HEIGHT: u32 = 0x2;
const DDSD_WIDTH: u32 = 0x4;
const DDSD_PIXELFORMAT: u32 = 0x1000;
const DDSD_MIPMAPCOUNT: u32 = 0x20000;
const DDSD_LINEARSIZE: u32 = 0x80000;
const DDPF_FOURCC: u32 = 0x4;
const DDSCAPS_COMPLEX: u32 = 0x8;
const DDSCAPS_TEXTURE: u32 = 0x1000;
const DDSCAPS_MIPMAP: u32 = 0x400000;
const DXGI_BC1_UNORM: u32 = 71;
const DXGI_BC7_UNORM: u32 = 98;
const DXGI_BC4_UNORM: u32 = 80;
const DXGI_BC5_UNORM: u32 = 83;

fn w32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn dds_header(width: u32, height: u32, mips: u32, dxgi: u32, block_bytes: usize) -> Vec<u8> {
    let mut h = Vec::with_capacity(148);
    h.extend_from_slice(b"DDS ");
    w32(&mut h, 124);
    let mut flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_LINEARSIZE;
    if mips > 1 {
        flags |= DDSD_MIPMAPCOUNT;
    }
    w32(&mut h, flags);
    w32(&mut h, height);
    w32(&mut h, width);
    let top_blocks = width.div_ceil(4) * height.div_ceil(4);
    w32(&mut h, (top_blocks as usize * block_bytes) as u32);
    w32(&mut h, 0); // depth
    w32(&mut h, mips);
    for _ in 0..11 {
        w32(&mut h, 0); // reserved
    }
    // DDS_PIXELFORMAT
    w32(&mut h, 32);
    w32(&mut h, DDPF_FOURCC);
    h.extend_from_slice(b"DX10");
    w32(&mut h, 0);
    w32(&mut h, 0);
    w32(&mut h, 0);
    w32(&mut h, 0);
    w32(&mut h, 0);
    let mut caps = DDSCAPS_TEXTURE;
    if mips > 1 {
        caps |= DDSCAPS_COMPLEX | DDSCAPS_MIPMAP;
    }
    w32(&mut h, caps);
    w32(&mut h, 0); // caps2
    w32(&mut h, 0); // caps3
    w32(&mut h, 0); // caps4
    w32(&mut h, 0); // reserved2
                    // DDS_HEADER_DXT10
    w32(&mut h, dxgi);
    w32(&mut h, 3); // D3D10_RESOURCE_DIMENSION_TEXTURE2D
    w32(&mut h, 0);
    w32(&mut h, 1); // arraySize
    w32(&mut h, 0);
    h
}

fn rgba_from(
    data: &[f32],
    channels: usize,
    w: usize,
    h: usize,
    ids: [Option<usize>; 3],
    defaults: [u8; 3],
    flip_green: bool,
) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    for i in 0..w * h {
        for c in 0..3 {
            let mut b = match ids[c] {
                Some(id) => (data[i * channels + id].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                None => defaults[c],
            };
            if flip_green && c == 1 {
                b = 255 - b;
            }
            out[i * 4 + c] = b;
        }
        out[i * 4 + 3] = 255;
    }
    out
}

/// Pad to at least 4x4, write a PNG, run bc7enc, return the BC7 blocks (16 bytes per 4x4 block).
fn bc7_encode(
    exe: &std::path::Path,
    rgba: &[u8],
    w: u32,
    h: u32,
    tmp_dir: &std::path::Path,
    tag: &str,
) -> Result<Vec<u8>> {
    let (pw, ph) = (w.max(4) as usize, h.max(4) as usize);
    let mut padded = vec![0u8; pw * ph * 4];
    for y in 0..ph {
        for x in 0..pw {
            let sx = x.min(w as usize - 1);
            let sy = y.min(h as usize - 1);
            padded[(y * pw + x) * 4..(y * pw + x) * 4 + 4]
                .copy_from_slice(&rgba[(sy * w as usize + sx) * 4..(sy * w as usize + sx) * 4 + 4]);
        }
    }
    let png_path = tmp_dir.join(format!("{tag}.png"));
    let dds_path = tmp_dir.join(format!("{tag}.dds"));
    let file = std::fs::File::create(&png_path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), pw as u32, ph as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&padded)?;
    let out = std::process::Command::new(exe)
        .current_dir(tmp_dir)
        .arg("-q")
        .arg(&png_path)
        .arg(&dds_path)
        .output()
        .with_context(|| format!("running {}", exe.display()))?;
    anyhow::ensure!(
        out.status.success(),
        "bc7enc failed on {tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let dds = std::fs::read(&dds_path)?;
    let blocks = w.div_ceil(4) as usize * h.div_ceil(4) as usize * 16;
    anyhow::ensure!(
        dds.len() >= 148 + blocks,
        "bc7enc output too small for {tag}: {} bytes",
        dds.len()
    );
    let data = dds[dds.len() - blocks..].to_vec();
    let _ = std::fs::remove_file(&png_path);
    let _ = std::fs::remove_file(&dds_path);
    Ok(data)
}

pub fn run(args: DdsCacheArgs) -> Result<()> {
    let started = Instant::now();
    let loaded = crate::bundle::load(&args.input)?;
    let tsnc = &loaded.tsnc;
    let names = loaded
        .channels
        .clone()
        .context("dds-cache needs channel names (a .tsncx container)")?;
    // `weft import`/`compress` drop constant channels (for example metalness=0 on a
    // dielectric material or AO=1 on a fully lit one). Keep writing the standard
    // engine cache for those bundles, synthesising the conventional constant value
    // for a missing map channel instead of failing the whole bake.
    let mut warned: Vec<String> = Vec::new();
    let mut idx = |n: &str, fallback: &'static str| -> Option<usize> {
        let found = names.iter().position(|x| x == n);
        if found.is_none() && !warned.iter().any(|w| w == n) {
            warned.push(n.to_string());
            eprintln!("dds-cache: channel {n} missing; using constant {fallback}");
        }
        found
    };
    let maps: [(&str, rgbcx::Format, usize, [Option<usize>; 3], [u8; 3]); 4] = [
        (
            "base",
            rgbcx::Format::Bc1,
            8,
            [
                idx("base_r", "black"),
                idx("base_g", "black"),
                idx("base_b", "black"),
            ],
            [0, 0, 0],
        ),
        (
            "normal",
            rgbcx::Format::Bc5,
            16,
            [
                idx("normal_x", "flat 0.5"),
                idx("normal_y", "flat 0.5"),
                idx("normal_y", "flat 0.5"),
            ],
            [128, 128, 128],
        ),
        (
            "arm",
            rgbcx::Format::Bc1,
            8,
            [
                idx("ao", "white"),
                idx("roughness", "0.5"),
                idx("metalness", "0"),
            ],
            [255, 128, 0],
        ),
        (
            "displacement",
            rgbcx::Format::Bc4,
            8,
            [
                idx("displacement", "0"),
                idx("displacement", "0"),
                idx("displacement", "0"),
            ],
            [0, 0, 0],
        ),
    ];
    let dec = GpuDecoder::new().map_err(|e| anyhow::anyhow!("{e}"))?;
    let gpu = TsncGpu::new(&dec, tsnc).map_err(|e| anyhow::anyhow!("{e}"))?;
    let n_mips = tsnc.latents[0].n_mips;
    let ch = tsnc.output_channels();
    std::fs::create_dir_all(&args.out_dir)?;
    let bc7_exe = if args.bc7 {
        Some(
            args.bc7enc
                .clone()
                .context("--bc7 needs --bc7enc <path to bc7enc>")?,
        )
    } else {
        None
    };
    let tmp_dir = std::env::temp_dir().join(format!("weft-bc7-{}", std::process::id()));
    if bc7_exe.is_some() {
        std::fs::create_dir_all(&tmp_dir)?;
    }
    let mut encoded: Vec<Vec<(u32, u32, Vec<u8>)>> = vec![Vec::new(); maps.len()];
    for level in 0..n_mips {
        let (w, h) = tsnc.mip_size(level)?;
        let data = gpu
            .decode_mip(level, Accumulator::F32)
            .map_err(|e| anyhow::anyhow!("gpu decode mip {level}: {e}"))?;
        for (m, (name, fmt, _, ids, defaults)) in maps.iter().enumerate() {
            let flip = args.flip_normal_y && *name == "normal";
            let rgba = rgba_from(&data, ch, w as usize, h as usize, *ids, *defaults, flip);
            let use_bc7 = args.bc7 && (*name == "base" || *name == "arm");
            let blocks = if use_bc7 {
                bc7_encode(
                    bc7_exe.as_ref().unwrap(),
                    &rgba,
                    w,
                    h,
                    &tmp_dir,
                    &format!("{name}_{level}"),
                )?
            } else {
                rgbcx::encode_parallel(w, h, &rgba, *fmt, rgbcx::Quality::Balanced)
                    .map_err(|e| anyhow::anyhow!("{name} mip {level}: {e}"))?
            };
            encoded[m].push((w, h, blocks));
        }
    }
    if bc7_exe.is_some() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
    let prefix = args.prefix.clone().unwrap_or_else(|| {
        args.input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("material")
            .to_string()
    });
    // Unreal/engine import hints next to the DDS files.
    let base_fmt = if args.bc7 { "BC7_UNORM" } else { "BC1_UNORM" };
    let settings = format!(
        "{{\n  \"normal_convention\": \"{}\",\n  \"maps\": {{\n    \"base\": {{\"format\": \"{base_fmt}\", \"srgb\": true}},\n    \"normal\": {{\"format\": \"BC5_UNORM\", \"compression\": \"TC_Normalmap\", \"srgb\": false}},\n    \"arm\": {{\"format\": \"{base_fmt}\", \"compression\": \"TC_Masks\", \"srgb\": false}},\n    \"displacement\": {{\"format\": \"BC4_UNORM\", \"compression\": \"TC_Grayscale\", \"srgb\": false}}\n  }}\n}}\n",
        if args.flip_normal_y { "directx (-Y), Unreal" } else { "opengl (+Y)" }
    );
    std::fs::write(
        args.out_dir.join(format!("{prefix}_settings.json")),
        settings,
    )?;
    let mut total_dds = 0u64;
    let mut total_rgba = 0u64;
    for (m, (name, _, block_bytes, _, _)) in maps.iter().enumerate() {
        let (w0, h0, _) = encoded[m][0];
        let use_bc7 = args.bc7 && (*name == "base" || *name == "arm");
        let dxgi = if use_bc7 {
            DXGI_BC7_UNORM
        } else {
            match *name {
                "normal" => DXGI_BC5_UNORM,
                "displacement" => DXGI_BC4_UNORM,
                _ => DXGI_BC1_UNORM,
            }
        };
        let block_bytes = if use_bc7 { &16usize } else { block_bytes };
        let mut out = dds_header(w0, h0, n_mips, dxgi, *block_bytes);
        let mut rgba_mips = 0u64;
        for (w, h, blocks) in &encoded[m] {
            out.extend_from_slice(blocks);
            rgba_mips += u64::from(*w) * u64::from(*h) * 4;
        }
        let path = args.out_dir.join(format!("{prefix}_{name}.dds"));
        std::fs::write(&path, &out)?;
        std::fs::write(
            path.with_extension("dds.src"),
            format!("{}x{} {} mips\n", w0, h0, n_mips),
        )?;
        println!(
            "{}: {} bytes (BC, {} mips) vs {} bytes RGBA8 mips",
            path.display(),
            out.len(),
            n_mips,
            rgba_mips
        );
        total_dds += out.len() as u64;
        total_rgba += rgba_mips;
    }
    let bundle_bytes = std::fs::metadata(&args.input)?.len();
    println!(
        "dds-cache: {} files, {} bytes BC vs {} bytes RGBA8 mips ({:.1}x smaller), bundle {} bytes, {:.2} s",
        maps.len(),
        total_dds,
        total_rgba,
        total_rgba as f64 / total_dds as f64,
        bundle_bytes,
        started.elapsed().as_secs_f64()
    );
    if total_dds == 0 {
        bail!("no maps written");
    }
    // flush stdout so the line above is not lost when piped
    let _ = std::io::stdout().flush();
    Ok(())
}
