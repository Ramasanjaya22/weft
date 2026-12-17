//! `rdtx compress` and `rdtx decompress`: thin CLI over `rdna-latent-encode`.

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use rdna_latent_encode::{compress, decompress, CompressOptions, Material, Preset};

#[derive(Args)]
pub struct CompressArgs {
    /// Poly Haven style folder: <dir>/<dir name>_{diff,nor_gl,arm,disp}_2k.jpg.
    #[arg(long, conflicts_with = "texture")]
    material: Option<PathBuf>,
    /// NAME=IMAGE (PNG or JPEG), repeatable. An RGB image adds NAME_r, NAME_g, NAME_b; a grey
    /// one adds NAME. Name normal maps `normal` so they are trained for tail error.
    #[arg(long = "texture", value_name = "NAME=IMAGE")]
    texture: Vec<String>,
    /// preview, low, medium or high.
    #[arg(long, default_value = "low")]
    preset: Preset,
    /// Override the preset's iteration count (quick tests).
    #[arg(long)]
    iterations: Option<u32>,
    /// Train normal maps for worst-case error (better normal p99, lower PSNR and FLIP).
    #[arg(long)]
    prefer_normals: bool,
    /// Output bundle; NAME.channels is written next to it.
    #[arg(short, long)]
    out: PathBuf,
}

#[derive(Args)]
pub struct DecompressArgs {
    /// The `.tsnc` bundle.
    file: PathBuf,
    /// Mip level to decode (0 = full size).
    #[arg(long, default_value_t = 0)]
    mip: u32,
    /// Output folder: one PNG per group of three outputs.
    #[arg(short, long)]
    out: PathBuf,
}

/// Decode a PNG or JPEG to (width, height, components, 8-bit samples).
fn read_image(path: &Path) -> Result<(u32, u32, usize, Vec<u8>)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.starts_with(b"\x89PNG") {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info()?;
        let mut buf = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf)?;
        buf.truncate(info.buffer_size());
        let comps = info.color_type.samples();
        Ok((info.width, info.height, comps, buf))
    } else {
        let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&bytes));
        let pixels = decoder.decode().map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let info = decoder.info().context("no JPEG frame info")?;
        let n = info.width as usize * info.height as usize;
        Ok((u32::from(info.width), u32::from(info.height), pixels.len() / n, pixels))
    }
}

fn load_textures(specs: &[String]) -> Result<Material> {
    let mut material: Option<Material> = None;
    for spec in specs {
        let (name, file) = spec.split_once('=').context("--texture wants NAME=IMAGE")?;
        let (w, h, comps, px) = read_image(Path::new(file))?;
        ensure!(w == h && w.is_power_of_two(), "{file} is {w}x{h}; square power-of-two only");
        let m = match &mut material {
            Some(m) => m,
            None => material.insert(Material::new(w)?),
        };
        ensure!(m.size() == w, "{file} is {w}x{h}, other textures are {}", m.size());
        let n = (w * h) as usize;
        // Grey (1), grey+alpha (2) and RGB with R = G = B everywhere (a grey map saved as
        // colour, common for displacement JPEGs) are one channel; other RGB is three. Alpha
        // (component 2 of grey+alpha, 4 of RGBA) adds NAME_a; a constant alpha is not stored.
        let grey = comps < 3 || px.chunks(comps).all(|p| p[0] == p[1] && p[1] == p[2]);
        let mut used: Vec<(usize, &str)> = if grey { vec![(0, "")] } else { vec![(0, "_r"), (1, "_g"), (2, "_b")] };
        if comps == 2 || comps == 4 {
            used.push((comps - 1, "_a"));
        }
        for &(c, suffix) in &used {
            let plane = (0..n).map(|i| f32::from(px[i * comps + c]) / 255.0).collect();
            let full = format!("{name}{suffix}");
            if !m.push(full.clone(), plane)? {
                eprintln!("{full}: constant, not stored");
            }
        }
    }
    material.context("give --material DIR or at least one --texture NAME=IMAGE")
}

pub fn run_compress(args: CompressArgs) -> Result<()> {
    let material = match &args.material {
        Some(dir) => Material::from_polyhaven_dir(dir)?,
        None => load_textures(&args.texture)?,
    };
    let names: Vec<&str> = material.channels().iter().map(|c| c.name.as_str()).collect();
    eprintln!("{} {}x{}, {} channels: {}", args.preset, material.size(), material.size(), names.len(), names.join(","));
    let options = CompressOptions { iterations: args.iterations, verbose: true, prefer_normals: args.prefer_normals };
    if let Some(dir) = args.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let bundle = compress(&material, args.preset, &options)?;
    bundle.write(&args.out).with_context(|| format!("writing {}", args.out.display()))?;
    println!(
        "wrote {} ({} bytes, {:.1} s training) and {}",
        args.out.display(),
        bundle.bytes.len(),
        bundle.train_seconds,
        args.out.with_extension("channels").display()
    );
    Ok(())
}

pub fn run_decompress(args: DecompressArgs) -> Result<()> {
    let bytes = std::fs::read(&args.file).with_context(|| format!("reading {}", args.file.display()))?;
    let d = decompress(&bytes, args.mip)?;
    let names: Vec<String> = std::fs::read_to_string(args.file.with_extension("channels"))
        .map(|s| s.trim().split(',').map(str::to_string).collect())
        .unwrap_or_else(|_| (0..d.channels).map(|c| format!("out{c}")).collect());
    std::fs::create_dir_all(&args.out)?;
    let groups = d.channels.div_ceil(3);
    for g in 0..groups {
        let label: Vec<&str> = names.iter().skip(g * 3).take(3).map(String::as_str).collect();
        if label.is_empty() {
            bail!("channel names do not cover output {}", g * 3);
        }
        let path = args.out.join(format!("{}.png", label.join("+")));
        let mut rgb = Vec::with_capacity(d.width as usize * d.height as usize * 3);
        for texel in d.texels.chunks(d.channels) {
            rgb.extend_from_slice(&rdna_latent::tsnc::rgba8(texel, d.channels, g)[..3]);
        }
        let mut enc = png::Encoder::new(std::fs::File::create(&path)?, d.width, d.height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(&rgb)?;
        println!("{}", path.display());
    }
    Ok(())
}
