//! `weft compress` and `weft decompress`: thin CLI over `weft-encode`.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use clap::Args;
use rayon::prelude::*;
use weft_encode::{compress, decompress, Channel, CompressOptions, Material, Preset};

#[derive(Args)]
pub struct CompressArgs {
    /// Poly Haven style folder: <dir>/<dir name>_{diff,nor_gl,arm,disp}_2k.jpg.
    #[arg(long, conflicts_with = "texture")]
    material: Option<PathBuf>,
    /// NAME=IMAGE (PNG or JPEG), repeatable. An RGB image adds NAME_r, NAME_g, NAME_b; a grey
    /// one adds NAME. Name normal maps `normal` so they are trained for tail error.
    #[arg(long = "texture", value_name = "NAME=IMAGE")]
    texture: Vec<String>,
    /// preview, low, medium, high, ultra or wide.
    #[arg(long, default_value = "low")]
    preset: Preset,
    /// Override the preset's iteration count (quick tests).
    #[arg(long)]
    iterations: Option<u32>,
    /// Train normal maps for worst-case error (better normal p99, lower PSNR and FLIP).
    #[arg(long)]
    prefer_normals: bool,
    /// Multiply the normal channels' gradient relative to Intel's scale (1.0 = Intel).
    #[arg(long)]
    normal_boost: Option<f32>,
    /// RDO quantization drop level: 0 = Intel baseline, 1 = endpoint-1bit (safe), 2 = +1-bit selector, 3 = endpoint-2bit+selector, 4 = endpoint-2bit (default), 5 = selector-only.
    #[arg(long, default_value_t = 4)]
    rdo_drop: u32,
    /// Export endpoints with round-to-nearest on the dropped grid instead of truncation.
    #[arg(long)]
    rdo_round: bool,
    /// Experimental: store only normal_x and normal_y; the decoder rebuilds normal_z (BC5-style).
    /// Measured worse on brick_wall_09 (see docs/bible/decisions.md); not recommended.
    #[arg(long)]
    normal_xy: bool,
    /// Drop normal_x, normal_y and normal_z (extended bundle stores a direct normal plane).
    #[arg(long)]
    no_normals: bool,
    /// Output bundle; NAME.channels is written next to it.
    #[arg(short, long)]
    out: PathBuf,
}

#[derive(Args)]
pub struct DecompressArgs {
    /// The `.tsnc` bundle or a `.tsncx` (a plane inside it is written as normal.png).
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
        let pixels = decoder
            .decode()
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let info = decoder.info().context("no JPEG frame info")?;
        let n = info.width as usize * info.height as usize;
        Ok((
            u32::from(info.width),
            u32::from(info.height),
            pixels.len() / n,
            pixels,
        ))
    }
}

fn load_textures(specs: &[String]) -> Result<(Material, (u32, u32))> {
    let mut loaded = Vec::new();
    let mut dims: Option<(u32, u32)> = None;
    for spec in specs {
        let (name, file) = spec.split_once('=').context("--texture wants NAME=IMAGE")?;
        let (w, h, comps, px) = read_image(Path::new(file))?;
        if let Some((dw, dh)) = dims {
            ensure!(
                (w, h) == (dw, dh),
                "{file} is {w}x{h}, other textures are {dw}x{dh}"
            );
        } else {
            dims = Some((w, h));
        }
        loaded.push((name.to_string(), PathBuf::from(file), w, h, comps, px));
    }
    let (w, h) = dims.context("give --material DIR or at least one --texture NAME=IMAGE")?;
    let side = w.max(h).next_power_of_two();
    ensure!(
        side <= 4096,
        "{w}x{h} pads to {side}^2; inputs larger than 4096 are not supported"
    );
    let mut material = Material::new(side)?;
    for (name, file, w, h, comps, px) in loaded {
        let n = (side * side) as usize;
        let grey = comps < 3 || px.chunks(comps).all(|p| p[0] == p[1] && p[1] == p[2]);
        let mut used: Vec<(usize, &str)> = if grey {
            vec![(0, "")]
        } else {
            vec![(0, "_r"), (1, "_g"), (2, "_b")]
        };
        if comps == 2 || comps == 4 {
            used.push((comps - 1, "_a"));
        }
        for &(c, suffix) in &used {
            // Clamp-to-edge pad to the square power-of-two working size; run_decompress crops
            // back to the original width and height from the .dims sidecar.
            let plane = (0..n)
                .map(|i| {
                    let (x, y) = (i % side as usize, i / side as usize);
                    let sx = x.min(w as usize - 1);
                    let sy = y.min(h as usize - 1);
                    f32::from(px[(sy * w as usize + sx) * comps + c]) / 255.0
                })
                .collect();
            let full = format!("{name}{suffix}");
            if !material.push(full.clone(), plane)? {
                eprintln!("{full}: constant, not stored");
            }
        }
        if w != side || h != side {
            eprintln!("{}: padded {w}x{h} to {side}x{side}", file.display());
        }
    }
    Ok((material, (w, h)))
}

pub fn run_compress(args: CompressArgs) -> Result<()> {
    let (mut material, dims) = match &args.material {
        Some(dir) => {
            let m = Material::from_polyhaven_dir(dir)?;
            let s = m.size();
            (m, (s, s))
        }
        None => load_textures(&args.texture)?,
    };
    if args.normal_xy && material.remove("normal_z") {
        eprintln!("normal_z: rebuilt from normal_x/y by the decoder, not stored");
    }
    if args.no_normals {
        for n in ["normal_x", "normal_y", "normal_z"] {
            material.remove(n);
        }
    }
    let names: Vec<&str> = material
        .channels()
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    eprintln!(
        "{} {}x{}, {} channels: {}",
        args.preset,
        material.size(),
        material.size(),
        names.len(),
        names.join(",")
    );
    let options = CompressOptions {
        iterations: args.iterations,
        verbose: true,
        prefer_normals: args.prefer_normals,
        normal_boost: args.normal_boost,
        rdo_drop: Some(args.rdo_drop),
        profile: false,
        rdo_round: args.rdo_round,
    };
    if let Some(dir) = args.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let bundle = compress(&material, args.preset, &options)?;
    bundle
        .write(&args.out)
        .with_context(|| format!("writing {}", args.out.display()))?;
    std::fs::write(
        args.out.with_extension("dims"),
        format!("{} {}\n", dims.0, dims.1),
    )
    .with_context(|| format!("writing {}", args.out.with_extension("dims").display()))?;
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
    let loaded = crate::bundle::load(&args.file)?;
    let d = decompress(&loaded.tsnc_bytes, args.mip)?;
    let names: Vec<String> = loaded
        .channels
        .clone()
        .unwrap_or_else(|| (0..d.channels).map(|c| format!("out{c}")).collect());
    std::fs::create_dir_all(&args.out)?;
    // Crop back to the original size recorded by weft compress in the .dims sidecar.
    let (out_w, out_h) = loaded
        .dims
        .filter(|&(w, h)| w <= d.width && h <= d.height && w > 0 && h > 0)
        .unwrap_or((d.width, d.height));
    if let Some(plane) = &loaded.plane {
        let path = args.out.join("normal.png");
        crate::normal_plane::write_plane_png(plane, args.mip as usize, out_w, out_h, &path)?;
        println!("{}", path.display());
    }
    let groups = d.channels.div_ceil(3);
    for g in 0..groups {
        let label: Vec<&str> = names
            .iter()
            .skip(g * 3)
            .take(3)
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .collect();
        if label.is_empty() {
            continue;
        }
        let path = args.out.join(format!("{}.png", label.join("+")));
        let mut rgb = Vec::with_capacity(out_w as usize * out_h as usize * 3);
        for y in 0..out_h as usize {
            for x in 0..out_w as usize {
                let at = (y * d.width as usize + x) * d.channels;
                rgb.extend_from_slice(
                    &weft::tsnc::rgba8(&d.texels[at..at + d.channels], d.channels, g)[..3],
                );
            }
        }
        let mut enc = png::Encoder::new(std::fs::File::create(&path)?, out_w, out_h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(&rgb)?;
        println!("{}", path.display());
    }
    Ok(())
}

#[derive(Args)]
pub struct ImportArgs {
    /// Material folder with <name>_{diff,nor_gl,arm,disp}_<res>.{jpg,png}; the highest resolution
    /// of each map is used (for example brick_wall_001_diff_4k.jpg).
    #[arg(long)]
    material: PathBuf,
    /// Output container: NAME.tsncx
    #[arg(short, long)]
    out: PathBuf,
    /// preview, low, medium, high, ultra or wide.
    #[arg(long, default_value = "low")]
    preset: Preset,
    /// Override the preset's iteration count.
    #[arg(long)]
    iterations: Option<u32>,
    /// Train normal maps for worst-case error.
    #[arg(long)]
    prefer_normals: bool,
    /// RDO quantization drop level: 0 = Intel baseline, 1 = endpoint-1bit (safe), 2 = +1-bit selector, 3 = endpoint-2bit+selector, 4 = endpoint-2bit (default), 5 = selector-only.
    #[arg(long, default_value_t = 4)]
    rdo_drop: u32,
    /// Export endpoints with round-to-nearest on the dropped grid instead of truncation.
    #[arg(long)]
    rdo_round: bool,
    /// Print per-kernel GPU timings (backward, Adam) and exit without writing the output.
    #[arg(long)]
    profile: bool,
}

fn resolution_rank(name: &str) -> u32 {
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let token = stem.rsplit('_').next().unwrap_or("");
    if let Some(k) = token.strip_suffix('k') {
        return k.parse::<u32>().ok().map(|n| n * 1000).unwrap_or(0);
    }
    token.parse::<u32>().ok().unwrap_or(0)
}

/// `weft import`: one folder of maps (mixed resolutions ok) -> one `.tsncx` container.
pub fn run_import(args: ImportArgs) -> Result<()> {
    let maps: [(&str, [&str; 3]); 4] = [
        ("diff", ["base_r", "base_g", "base_b"]),
        ("nor_gl", ["normal_x", "normal_y", "normal_z"]),
        ("arm", ["ao", "roughness", "metalness"]),
        ("disp", ["displacement", "", ""]),
    ];
    let t0 = std::time::Instant::now();
    let entries: Vec<String> = std::fs::read_dir(&args.material)
        .with_context(|| format!("reading folder {}", args.material.display()))?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    let mut chosen: Vec<Option<(u32, PathBuf)>> = vec![None; maps.len()];
    for (i, (key, _)) in maps.iter().enumerate() {
        let best = entries
            .iter()
            .filter(|f| f.contains(key))
            .map(|f| (resolution_rank(f), args.material.join(f)))
            .max_by_key(|(rank, _)| *rank);
        chosen[i] = best;
    }
    ensure!(
        chosen.iter().any(Option::is_some),
        "no diff/nor_gl/arm/disp maps found in {}",
        args.material.display()
    );
    // Decode every map once, in parallel (the PNG decoder is single-threaded per file).
    let loaded: Vec<Option<(u32, u32, usize, Vec<u8>)>> = chosen
        .par_iter()
        .map(|c| match c {
            Some((_, path)) => read_image(path).map(Some),
            None => Ok(None),
        })
        .collect::<Result<Vec<_>>>()?;
    eprintln!("  [timing] read maps {:.2}s", t0.elapsed().as_secs_f64());
    let (w, h) = loaded
        .iter()
        .flatten()
        .map(|(w, h, _, _)| (*w, *h))
        .next()
        .context("no maps")?;
    ensure!(w == h, "import needs square maps, got {w}x{h}");
    let side = w.next_power_of_two();
    ensure!(
        side <= 4096,
        "maps are {w}x{h}; inputs larger than 4096 are not supported"
    );
    for (i, item) in loaded.iter().enumerate() {
        if let (Some((_, path)), Some((iw, ih, _, _))) = (&chosen[i], item) {
            ensure!(
                (*iw, *ih) == (w, h),
                "{} is {iw}x{ih}, other maps are {w}x{h}",
                path.display()
            );
        }
    }
    let n = (side * side) as usize;
    // Convert every channel plane in parallel; each element depends only on its own pixel, so
    // the values are identical to the sequential loop.
    let jobs: Vec<(usize, String, usize, usize)> = maps
        .iter()
        .enumerate()
        .flat_map(|(i, (_, names))| {
            let comps = loaded[i].as_ref().map(|l| l.2).unwrap_or(1);
            names
                .iter()
                .enumerate()
                .filter(|(_, name)| !name.is_empty())
                .map(move |(c, name)| (i, (*name).to_string(), comps, c))
                .collect::<Vec<_>>()
        })
        .collect();
    let built: Vec<(String, Option<Channel>)> = jobs
        .par_iter()
        .map(|(i, name, comps, c)| {
            let (_, _, _, px) = loaded[*i].as_ref().expect("map was loaded");
            let stride = (*comps).max(1);
            let k = (*c).min(stride - 1);
            let plane: Vec<f32> = (0..n)
                .map(|t| {
                    let (x, y) = (t % side as usize, t / side as usize);
                    let (sx, sy) = (x.min(w as usize - 1), y.min(h as usize - 1));
                    f32::from(px[(sy * w as usize + sx) * stride + k]) / 255.0
                })
                .collect();
            (name.clone(), Channel::new(name.clone(), plane))
        })
        .collect();
    let mut material = Material::new(side)?;
    for (name, channel) in built {
        match channel {
            Some(c) => material.push_channel(c)?,
            None => eprintln!("{name}: constant, not stored"),
        }
    }
    for (i, _) in maps.iter().enumerate() {
        if let Some((_, path)) = &chosen[i] {
            eprintln!(
                "  {}: {}",
                name_map_label(i),
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        }
    }
    eprintln!("  [timing] read+planes {:.2}s", t0.elapsed().as_secs_f64());
    let options = CompressOptions {
        iterations: args.iterations,
        verbose: true,
        prefer_normals: args.prefer_normals,
        normal_boost: None,
        rdo_drop: Some(args.rdo_drop),
        profile: args.profile,
        rdo_round: args.rdo_round,
    };
    let tc = std::time::Instant::now();
    let bundle = compress(&material, args.preset, &options)?;
    eprintln!(
        "  [timing] compress {:.2}s (train {:.2}s)",
        tc.elapsed().as_secs_f64(),
        bundle.train_seconds
    );
    if args.profile {
        return Ok(());
    }
    let container = weft::tsnx::Weft {
        tsnc: bundle.bytes.clone(),
        plane: None,
        channels: Some(bundle.channels.clone()),
        dims: Some((w, h)),
    };
    let bytes = container.to_bytes();
    if let Some(dir) = args.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&args.out, &bytes).with_context(|| format!("writing {}", args.out.display()))?;
    println!(
        "wrote {} ({} bytes = {} bundle + {} container, {:.1} s, {} channels: {})",
        args.out.display(),
        bytes.len(),
        bundle.bytes.len(),
        bytes.len() - bundle.bytes.len(),
        bundle.train_seconds,
        bundle.channels.len(),
        bundle.channels.join(",")
    );
    Ok(())
}

fn name_map_label(i: usize) -> &'static str {
    ["diffuse", "normal (GL)", "arm", "displacement"][i]
}
