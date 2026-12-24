//! `weft tsnc-bench`: decode only the texels a 2560x1440 frame would sample,
//! in one compute dispatch, and report GPU time and resident bytes.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Args;
use weft::tsnc::{rgba8, Tsnc};
use weft_vk::tsnc::{image_bytes, Accumulator, FrameOptions, TextureFormat, TsncGpu};
use weft_vk::GpuDecoder;

#[derive(Args)]
pub struct TsncBenchArgs {
    /// The `.tsnc` bundle (tools/fetch-tsnc.sh fetches Intel's fixture) or a `.tsncx`; a plane inside a `.tsncx` is benchmarked fused automatically.
    #[arg(long, default_value = "data/tsnc/test1.tsnc")]
    file: PathBuf,
    #[arg(long, default_value_t = 2560)]
    width: u32,
    #[arg(long, default_value_t = 1440)]
    height: u32,
    /// Unmeasured dispatches before the timed ones.
    #[arg(long, default_value_t = 30)]
    warmup: u32,
    /// Timed dispatches; the median is reported.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    runs: u32,
    /// Write `plane.png`: GPU decode, CPU reference and 32x difference of the
    /// plane view, one row per output texture, at half size.
    #[arg(long)]
    out: Option<PathBuf>,
    /// An NP03 plane (`weft normal-plane --method np03 --out`) for this material: verify and time
    /// the fused fetch, where the kernel appends a unit normal per pixel in the same dispatch.
    #[arg(long)]
    normal_plane: Option<PathBuf>,
}

/// A textured ground plane seen by a pinhole camera one unit above it,
/// pitched down so that the whole frame hits the plane. One texture tile
/// covers two world units and repeats.
fn plane(width: u32, height: u32, texture: u32, levels: u32) -> Vec<[f32; 4]> {
    let (sin, cos) = 35.0f32.to_radians().sin_cos();
    let half = (30.0f32.to_radians()).tan();
    let hit = |x: f32, y: f32| {
        let sx = (2.0 * x / width as f32 - 1.0) * half * width as f32 / height as f32;
        let sy = (1.0 - 2.0 * y / height as f32) * half;
        let down = sin - sy * cos;
        let t = 1.0 / down;
        [sx * t / 2.0, (cos + sy * sin) * t / 2.0]
    };
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
            let at = hit(x, y);
            let texels = |to: [f32; 2]| {
                ((to[0] - at[0]).powi(2) + (to[1] - at[1]).powi(2)).sqrt() * texture as f32
            };
            let footprint = texels(hit(x + 1.0, y)).max(texels(hit(x, y + 1.0)));
            let level = footprint.log2().clamp(0.0, (levels - 1) as f32).round();
            out.push([at[0].rem_euclid(1.0), at[1].rem_euclid(1.0), level, 0.0]);
        }
    }
    out
}

/// Every pixel samples its own mip-0 texel, one to one.
fn mip0(width: u32, height: u32, texture: u32) -> Vec<[f32; 4]> {
    (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let at = |p: u32| ((p % texture) as f32 + 0.5) / texture as f32;
                [at(x), at(y), 0.0, 0.0]
            })
        })
        .collect()
}

/// Every pixel samples an unrelated mip-0 texel: no cache locality at all.
fn scattered(width: u32, height: u32) -> Vec<[f32; 4]> {
    let mut state = 0x2545_f491u32;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1u32 << 24) as f32
    };
    (0..width * height)
        .map(|_| [unit(), unit(), 0.0, 0.0])
        .collect()
}

fn median(mut ns: Vec<u64>) -> (f64, f64, f64) {
    ns.sort_unstable();
    let ms = |v: u64| v as f64 / 1.0e6;
    (ms(ns[ns.len() / 2]), ms(ns[0]), ms(ns[ns.len() - 1]))
}

fn cpu_frame(tsnc: &Tsnc, samples: &[[f32; 4]]) -> Vec<f32> {
    let channels = tsnc.output_channels();
    let mut out = vec![0.0f32; samples.len() * channels];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = samples.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for (samples, out) in samples.chunks(chunk).zip(out.chunks_mut(chunk * channels)) {
            scope.spawn(move || {
                for (s, texel) in samples.iter().zip(out.chunks_mut(channels)) {
                    texel.copy_from_slice(&tsnc.decode_sample(s[0], s[1], s[2] as u32)[..channels]);
                }
            });
        }
    });
    out
}

/// GPU | CPU | 32x difference, one row per output texture, box-filtered 2x.
fn picture(
    path: &Path,
    width: u32,
    height: u32,
    gpu: &[f32],
    cpu: &[f32],
    channels: usize,
) -> Result<()> {
    let textures = channels / 3;
    let (w, h) = (width as usize / 2, height as usize / 2);
    let (full_w, full_h) = (w * 3, h * textures);
    let mut pixels = vec![0u8; full_w * full_h * 3];
    for texture in 0..textures {
        for y in 0..h {
            for x in 0..w {
                let mut sum = [[0u32; 3]; 3];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let i = ((2 * y + dy) * width as usize + 2 * x + dx) * channels;
                    let a = rgba8(&gpu[i..i + channels], channels, texture);
                    let b = rgba8(&cpu[i..i + channels], channels, texture);
                    for c in 0..3 {
                        sum[0][c] += u32::from(a[c]);
                        sum[1][c] += u32::from(b[c]);
                        sum[2][c] += (u32::from(a[c].abs_diff(b[c])) * 32).min(255);
                    }
                }
                for (panel, rgb) in sum.iter().enumerate() {
                    let at = ((texture * h + y) * full_w + panel * w + x) * 3;
                    for c in 0..3 {
                        pixels[at + c] = ((rgb[c] + 2) / 4) as u8;
                    }
                }
            }
        }
    }
    let file = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
    );
    let mut png = png::Encoder::new(file, full_w as u32, full_h as u32);
    png.set_color(png::ColorType::Rgb);
    png.set_depth(png::BitDepth::Eight);
    png.write_header()?.write_image_data(&pixels)?;
    Ok(())
}

pub fn run(args: TsncBenchArgs) -> Result<()> {
    let loaded = crate::bundle::load(&args.file)
        .with_context(|| format!("opening {} (tools/fetch-tsnc.sh)", args.file.display()))?;
    let plane_data = match &args.normal_plane {
        Some(p) => Some((
            p.display().to_string(),
            std::fs::read(p).with_context(|| format!("reading {}", p.display()))?,
        )),
        None => loaded
            .plane
            .map(|b| (format!("{} (container)", args.file.display()), b)),
    };
    let tsnc = loaded.tsnc;
    let dec = GpuDecoder::new()?;
    let mut gpu = TsncGpu::new(&dec, &tsnc)?;
    let (width, height) = (args.width, args.height);
    let base = &tsnc.latents[0];
    let channels = tsnc.output_channels();
    println!("GPU      : {}", dec.gpu_name());
    println!(
        "bundle   : 12 -> {} -> {} -> {channels}, {:?}, latents {:?}",
        tsnc.layers[0].width,
        tsnc.layers[1].width,
        tsnc.activation,
        tsnc.latents.iter().map(|l| l.width).collect::<Vec<_>>()
    );
    println!(
        "frame    : {width}x{height} = {} samples, {} warm-up + median of {}\n",
        width * height,
        args.warmup,
        args.runs
    );

    let views = [
        ("plane", plane(width, height, base.width, base.n_mips)),
        ("mip0 1:1", mip0(width, height, base.width)),
        ("mip0 random", scattered(width, height)),
    ];
    let variants = [
        ("latent fetch only", Accumulator::F16, false),
        ("decode, f16 acc", Accumulator::F16, true),
        ("decode, f32 acc", Accumulator::F32, true),
    ];
    // Plane-view medians per accumulator, so the accuracy verdict below can price
    // f32 against f16 instead of asserting a cost nobody measured.
    let mut plane_ms: [Option<f64>; 2] = [None, None];
    println!("| view | kernel | GPU ms median | min | max |");
    println!("|---|---|---|---|---|");
    for (view, samples) in &views {
        for (name, acc, network) in variants {
            let options = FrameOptions {
                acc,
                network,
                unorm8: true,
            };
            let run = gpu.run_frame(width, height, samples, options, args.warmup, args.runs)?;
            let (mid, low, high) = median(run.gpu_ns);
            if *view == "plane" && network {
                let slot = if matches!(acc, Accumulator::F16) {
                    0
                } else {
                    1
                };
                plane_ms[slot] = Some(mid);
            }
            println!("| {view} | {name} | {mid:.3} | {low:.3} | {high:.3} |");
        }
    }

    vram(&dec, &gpu)?;

    let cpu = cpu_frame(&tsnc, &views[0].1);
    println!("\nplane view, max |GPU - CPU| over all outputs:");
    let mut shown = Vec::new();
    let mut worst_by: [f32; 2] = [0.0, 0.0];
    for (slot, (name, acc)) in [("f16 acc", Accumulator::F16), ("f32 acc", Accumulator::F32)]
        .into_iter()
        .enumerate()
    {
        let options = FrameOptions {
            acc,
            network: true,
            unorm8: false,
        };
        let run = gpu.run_frame(width, height, &views[0].1, options, 0, 1)?;
        shown = run.output.iter().map(|w| f32::from_bits(*w)).collect();
        let worst = shown
            .iter()
            .zip(&cpu)
            .map(|(a, b): (&f32, &f32)| (a - b).abs())
            .fold(0.0f32, f32::max);
        worst_by[slot] = worst;
        println!("  {name}: {worst:.6}");
    }
    // The shipped bar is 1e-3. f16 accumulation misses it by 5x, so the default is
    // f32 and the price of that default is printed from this run, not quoted.
    let (f16, f32w) = (worst_by[0], worst_by[1]);
    let gain = if f32w > 0.0 {
        f16 / f32w
    } else {
        f32::INFINITY
    };
    match (plane_ms[0], plane_ms[1]) {
        (Some(a), Some(b)) => {
            let cost = b - a;
            let pct = if a > 0.0 { cost / a * 100.0 } else { 0.0 };
            println!(
                "\ndefault: f32 accumulation, {f32w:.6} max abs against the 1e-3 bar.\n\
                 f32 costs {cost:+.3} ms per 2560x1440 plane ({pct:+.1}%) and buys {gain:.0}x smaller error."
            );
        }
        _ => println!("\ndefault: f32 accumulation, {f32w:.6} max abs against the 1e-3 bar ({gain:.0}x better than f16)."),
    }
    if f32w > 1e-3 {
        println!("  WARNING: f32 accumulation is over the 1e-3 bar; treat the kernel as broken.");
    }
    if let Some((label, data)) = plane_data {
        fused(
            &dec,
            &mut gpu,
            &label,
            data,
            &views,
            args.width,
            args.height,
            args.warmup,
            args.runs,
        )?;
    }
    if let Some(dir) = &args.out {
        std::fs::create_dir_all(dir)?;
        let path = dir.join("plane.png");
        picture(&path, width, height, &shown, &cpu, channels)?;
        println!("picture: {} (GPU f32 acc | CPU | diff x32)", path.display());
    }
    Ok(())
}

/// Fused NP03 fetch: bit-identical to the separate passes, and its cost against the base decode.
#[allow(clippy::too_many_arguments)]
fn fused(
    dec: &GpuDecoder,
    gpu: &mut TsncGpu,
    label: &str,
    data: Vec<u8>,
    views: &[(&str, Vec<[f32; 4]>)],
    width: u32,
    height: u32,
    warmup: u32,
    runs: u32,
) -> Result<()> {
    gpu.set_normal_plane(&data)?;
    let channels = gpu.tsnc().output_channels();
    let ranges = crate::normal_plane::np03_level_ranges(&data)?;
    println!(
        "\nfused NP03 plane: {label} ({} bytes, {} levels)",
        data.len(),
        ranges.len()
    );
    let mut worst_tsnc = 0.0f32;
    let mut worst_normal = 0.0f32;
    for level in 0..gpu.tsnc().latents[0].n_mips.min(4) {
        let base = gpu.decode_mip(level, Accumulator::F32)?;
        let fused = gpu.decode_mip_normals(level, Accumulator::F32)?;
        let (w, h, range) = &ranges[level as usize];
        let separate = dec.decode_np03_level(&data[range.clone()], *w as u32, *h as u32)?;
        for p in 0..w * h {
            for c in 0..channels {
                worst_tsnc =
                    worst_tsnc.max((base[p * channels + c] - fused[p * (channels + 3) + c]).abs());
            }
            for k in 0..3 {
                worst_normal = worst_normal
                    .max((separate[p * 3 + k] - fused[p * (channels + 3) + channels + k]).abs());
            }
        }
        println!("  level {level} {w}x{h}: fused vs separate decode, TSNC channels {worst_tsnc:.6}, normals {worst_normal:.6}");
    }
    if worst_tsnc > 0.0 || worst_normal > 1e-6 {
        println!("  WARNING: fused output differs from the separate passes");
    }
    // Packed output: TSNC words equal the base unorm8 words, and the snorm2x16 normal word stays
    // within 1/32767 of the f32 normal.
    let (plane_samples, words8) = (&views[0].1, channels / 3);
    let opt = |unorm8| FrameOptions {
        acc: Accumulator::F32,
        network: true,
        unorm8,
    };
    let base8 = gpu.run_frame(width, height, plane_samples, opt(true), 0, 1)?;
    let fused8 = gpu.run_frame_normals(width, height, plane_samples, opt(true), 0, 1)?;
    let fused32 = gpu.run_frame_normals(width, height, plane_samples, opt(false), 0, 1)?;
    let (mut diff_words, mut worst_pack) = (0usize, 0.0f32);
    for p in 0..(width * height) as usize {
        for w in 0..words8 {
            diff_words +=
                usize::from(base8.output[p * words8 + w] != fused8.output[p * (words8 + 1) + w]);
        }
        let word = fused8.output[p * (words8 + 1) + words8];
        let (nx, ny) = (
            f32::from(word as u16 as i16) / 32767.0,
            f32::from((word >> 16) as u16 as i16) / 32767.0,
        );
        let f = &fused32.output[p * (channels + 3) + channels..p * (channels + 3) + channels + 3];
        worst_pack = worst_pack
            .max((nx - f32::from_bits(f[0])).abs())
            .max((ny - f32::from_bits(f[1])).abs());
    }
    println!("  packed output: {diff_words} TSNC words differ from the base unorm8 decode, normal xy within {worst_pack:.6} of f32 (bar 1/32767 = 0.000031)");
    if diff_words > 0 || worst_pack > 4e-5 {
        println!("  WARNING: packed fused output is off");
    }
    println!("\n| view | kernel | GPU ms median | min | max |");
    println!("|---|---|---|---|---|");
    for (view, samples) in views {
        let options = FrameOptions {
            acc: Accumulator::F32,
            network: true,
            unorm8: true,
        };
        let base = gpu.run_frame(width, height, samples, options, warmup, runs)?;
        let fused = gpu.run_frame_normals(width, height, samples, options, warmup, runs)?;
        let (b, f) = (median(base.gpu_ns), median(fused.gpu_ns));
        println!(
            "| {view} | decode, f32 acc, unorm8 out | {:.3} | {:.3} | {:.3} |",
            b.0, b.1, b.2
        );
        println!(
            "| {view} | decode + NP03 normal, unorm8 out | {:.3} | {:.3} | {:.3} |",
            f.0, f.1, f.2
        );
        println!(
            "| {view} | fused extra, unorm8 | {:+.3} ({:+.1}%) | | |",
            f.0 - b.0,
            (f.0 / b.0 - 1.0) * 100.0
        );
        let options = FrameOptions {
            acc: Accumulator::F32,
            network: true,
            unorm8: false,
        };
        let base = gpu.run_frame(width, height, samples, options, warmup, runs)?;
        let fused = gpu.run_frame_normals(width, height, samples, options, warmup, runs)?;
        let (b, f) = (median(base.gpu_ns), median(fused.gpu_ns));
        println!(
            "| {view} | decode, f32 acc, f32 out | {:.3} | {:.3} | {:.3} |",
            b.0, b.1, b.2
        );
        println!(
            "| {view} | decode + NP03 normal, f32 out | {:.3} | {:.3} | {:.3} |",
            f.0, f.1, f.2
        );
        println!(
            "| {view} | fused extra | {:+.3} ({:+.1}%) | | |",
            f.0 - b.0,
            (f.0 / b.0 - 1.0) * 100.0
        );
    }
    Ok(())
}

/// Resident bytes of the bundle against ordinary textures with the same
/// outputs, sizes as the driver reports them.
fn vram(dec: &GpuDecoder, gpu: &TsncGpu) -> Result<()> {
    let tsnc = gpu.tsnc();
    let base = &tsnc.latents[0];
    let textures = (tsnc.output_channels() / 3) as u64;
    let (latents, net) = gpu.resident_bytes();
    let payload: usize = tsnc.latents.iter().map(|l| l.data.len()).sum();
    let mut as_images = 0;
    for l in &tsnc.latents {
        as_images += image_bytes(dec, TextureFormat::Bc1, l.width, l.height, l.n_mips)?;
    }
    let same = |format| -> Result<u64> {
        Ok(textures * image_bytes(dec, format, base.width, base.height, base.n_mips)?)
    };
    let rows = [
        (
            "TSNC as buffers (measured here): latents + weights",
            latents + net,
        ),
        ("  latent payload", payload as u64),
        ("  weights and biases", net),
        ("TSNC with latents as BC1 images + weights", as_images + net),
        ("BC1 images, same outputs", same(TextureFormat::Bc1)?),
        ("BC7 images, same outputs", same(TextureFormat::Bc7)?),
        ("RGBA8 images, same outputs", same(TextureFormat::Rgba8)?),
    ];
    println!(
        "\n{textures} textures of {}x{} with {} mips:\n\n| representation | bytes | MiB |\n|---|---|---|",
        base.width, base.height, base.n_mips
    );
    for (name, bytes) in rows {
        println!(
            "| {name} | {bytes} | {:.2} |",
            bytes as f64 / f64::from(1 << 20)
        );
    }
    Ok(())
}
