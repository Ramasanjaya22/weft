//! `rdtx dds-cache`: decode every mip of a `.tsncx` on the GPU and write engine-native DDS caches
//! (BC1 for base and arm, BC5 for normals, BC4 for displacement). The neural bundle stays the
//! shippable artifact; the DDS files are the GPU-capacity cache (mip chain included).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Args;
use rdna_latent_vk::tsnc::{Accumulator, TsncGpu};
use rdna_latent_vk::GpuDecoder;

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

fn rgba_from(data: &[f32], channels: usize, w: usize, h: usize, ids: [usize; 3], flip_green: bool) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    for i in 0..w * h {
        for c in 0..3 {
            let v = data[i * channels + ids[c]];
            let mut b = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            if flip_green && c == 1 {
                b = 255 - b;
            }
            out[i * 4 + c] = b;
        }
        out[i * 4 + 3] = 255;
    }
    out
}

pub fn run(args: DdsCacheArgs) -> Result<()> {
    let started = Instant::now();
    let loaded = crate::bundle::load(&args.input)?;
    let tsnc = &loaded.tsnc;
    let names = loaded.channels.clone().context("dds-cache needs channel names (a .tsncx container)")?;
    let idx = |n: &str| -> Result<usize> {
        names.iter().position(|x| x == n).with_context(|| format!("channel {n} not in bundle ({})", names.join(",")))
    };
    let maps: [(&str, rgbcx::Format, usize, [usize; 3]); 4] = [
        ("base", rgbcx::Format::Bc1, 8, [idx("base_r")?, idx("base_g")?, idx("base_b")?]),
        ("normal", rgbcx::Format::Bc5, 16, [idx("normal_x")?, idx("normal_y")?, idx("normal_y")?]),
        ("arm", rgbcx::Format::Bc1, 8, [idx("ao")?, idx("roughness")?, idx("metalness")?]),
        ("displacement", rgbcx::Format::Bc4, 8, [idx("displacement")?, idx("displacement")?, idx("displacement")?]),
    ];
    let dec = GpuDecoder::new().map_err(|e| anyhow::anyhow!("{e}"))?;
    let gpu = TsncGpu::new(&dec, tsnc).map_err(|e| anyhow::anyhow!("{e}"))?;
    let n_mips = tsnc.latents[0].n_mips;
    let ch = tsnc.output_channels();
    let mut encoded: Vec<Vec<(u32, u32, Vec<u8>)>> = vec![Vec::new(); maps.len()];
    for level in 0..n_mips {
        let (w, h) = tsnc.mip_size(level)?;
        let data = gpu.decode_mip(level, Accumulator::F32).map_err(|e| anyhow::anyhow!("gpu decode mip {level}: {e}"))?;
        for (m, (name, fmt, _, ids)) in maps.iter().enumerate() {
            let flip = args.flip_normal_y && *name == "normal";
            let rgba = rgba_from(&data, ch, w as usize, h as usize, *ids, flip);
            let blocks = rgbcx::encode_parallel(w, h, &rgba, *fmt, rgbcx::Quality::Balanced)
                .map_err(|e| anyhow::anyhow!("{name} mip {level}: {e}"))?;
            encoded[m].push((w, h, blocks));
        }
    }
    std::fs::create_dir_all(&args.out_dir)?;
    let prefix = args.prefix.clone().unwrap_or_else(|| {
        args.input.file_stem().and_then(|s| s.to_str()).unwrap_or("material").to_string()
    });
    // Unreal/engine import hints next to the DDS files.
    let settings = format!(
        "{{\n  \"normal_convention\": \"{}\",\n  \"maps\": {{\n    \"base\": {{\"format\": \"BC1_UNORM\", \"srgb\": true}},\n    \"normal\": {{\"format\": \"BC5_UNORM\", \"compression\": \"TC_Normalmap\", \"srgb\": false}},\n    \"arm\": {{\"format\": \"BC1_UNORM\", \"compression\": \"TC_Masks\", \"srgb\": false}},\n    \"displacement\": {{\"format\": \"BC4_UNORM\", \"compression\": \"TC_Grayscale\", \"srgb\": false}}\n  }}\n}}\n",
        if args.flip_normal_y { "directx (-Y), Unreal" } else { "opengl (+Y)" }
    );
    std::fs::write(args.out_dir.join(format!("{prefix}_settings.json")), settings)?;
    let mut total_dds = 0u64;
    let mut total_rgba = 0u64;
    for (m, (name, _, block_bytes, _)) in maps.iter().enumerate() {
        let (w0, h0, _) = encoded[m][0];
        let dxgi = match *name {
            "normal" => DXGI_BC5_UNORM,
            "displacement" => DXGI_BC4_UNORM,
            _ => DXGI_BC1_UNORM,
        };
        let mut out = dds_header(w0, h0, n_mips, dxgi, *block_bytes);
        let mut rgba_mips = 0u64;
        for (w, h, blocks) in &encoded[m] {
            out.extend_from_slice(blocks);
            rgba_mips += u64::from(*w) * u64::from(*h) * 4;
        }
        let path = args.out_dir.join(format!("{prefix}_{name}.dds"));
        std::fs::write(&path, &out)?;
        std::fs::write(path.with_extension("dds.src"), format!("{}x{} {} mips\n", w0, h0, n_mips))?;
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
