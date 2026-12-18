//! Virtual Texture page-cache demo and benchmark on the GPU.
//!
//! Loads a `.weft` (or `.tsnc`) bundle, exports its four BC1 latents and MLP
//! into the latent-set layout `weft-vk` reads, prepares one reusable
//! `TileSpec::VT_128_B4` (136x136 physical) tile job and streams the visible
//! pages of a moving 1440p camera through an LRU [`PageCache`] backed by
//! `Job::decode_tile`.
//!
//! ```sh
//! cargo run --release -p weft-vk --example vt_page_cache -- \
//!   --bundle /tmp/bench_corpus_4k/metal_plate_02/metal_plate_02.weft \
//!   --cache-mib 16 --cache-mib 32 --cache-mib 64 --cache-mib 128 \
//!   --frames 240 --width 2560 --height 1440 --px-per-texel 1.5 --verify
//! ```
//!
//! Every page is a 136x136 tile of 16 UNORM8 channels (four RGBA8 planes,
//! 295,936 bytes). The cache stores decoded pages; hits cost a lookup, misses
//! dispatch one Vulkan compute tile decode and read the page back.

use std::cell::Cell;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use weft::latent::{decode_tile_cpu, CpuMode, LatentSet};
use weft::tsnc::Tsnc;
use weft::tsnx::Weft;
use weft_vk::{Backend, GpuDecoder, OutputDtype, PageCache, PageKey, TileSpec};

type AnyResult<T> = Result<T, Box<dyn Error>>;

const CHANNELS_OUT: usize = 16;

struct Args {
    bundle: Option<PathBuf>,
    latent_dir: Option<PathBuf>,
    cache_mib: Vec<u64>,
    frames: u32,
    width: u32,
    height: u32,
    px_per_texel: f32,
    backend: Backend,
    json: Option<PathBuf>,
    verify: bool,
}

fn usage() -> &'static str {
    "usage: vt_page_cache [--latent-dir DIR | --bundle FILE.weft] [--cache-mib N]... [--frames 240] \
     [--width 2560] [--height 1440] [--px-per-texel 1.5] [--backend auto|scalar|coopmat] [--json OUT.json] [--verify]\n\
     \n\
     With neither --latent-dir nor --bundle the reference michel set ($WEFT_DATA or ./data) is used.\n\
     --latent-dir points at a directory of tex{0..3}_0.bc1 and mlp_0.bin; --bundle exports those from a\n\
     .weft/.tsnc whose network is the 13->64->64->13 shape the GPU tile shaders implement."
}

fn parse_args() -> AnyResult<Args> {
    let mut args = Args {
        bundle: None,
        latent_dir: None,
        cache_mib: Vec::new(),
        frames: 240,
        width: 2560,
        height: 1440,
        px_per_texel: 1.5,
        backend: Backend::Auto,
        json: None,
        verify: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |what: &str| -> AnyResult<String> {
            it.next().ok_or_else(|| format!("{arg} needs {what}").into())
        };
        match arg.as_str() {
            "--bundle" => args.bundle = Some(PathBuf::from(value("a path")?)),
            "--latent-dir" => args.latent_dir = Some(PathBuf::from(value("a directory")?)),
            "--cache-mib" => {
                let n: u64 = value("MiB")?.parse()?;
                args.cache_mib.push(n);
            }
            "--frames" => args.frames = value("a count")?.parse()?,
            "--width" => args.width = value("pixels")?.parse()?,
            "--height" => args.height = value("pixels")?.parse()?,
            "--px-per-texel" => args.px_per_texel = value("a ratio")?.parse()?,
            "--backend" => args.backend = value("a backend")?.parse()?,
            "--json" => args.json = Some(PathBuf::from(value("a path")?)),
            "--verify" => args.verify = true,
            "--help" | "-h" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{}", usage()).into()),
        }
    }
    if args.bundle.is_some() && args.latent_dir.is_some() {
        return Err("pass either --bundle or --latent-dir, not both".into());
    }
    if args.cache_mib.is_empty() {
        args.cache_mib.push(128);
    }
    if args.frames == 0 || args.width == 0 || args.height == 0 || args.px_per_texel <= 0.0 {
        return Err("frames, width, height and px-per-texel must be positive".into());
    }
    Ok(args)
}

/// Parse a `.weft` container or a plain `.tsnc` into a `Tsnc` bundle.
fn load_tsnc(path: &Path) -> AnyResult<Tsnc> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    if Weft::is_weft(&bytes) {
        let container = Weft::parse(&bytes)?;
        Ok(Tsnc::parse(&container.tsnc)?)
    } else {
        Ok(Tsnc::parse(&bytes)?)
    }
}

/// Write the bundle's latents and MLP in the `tex{0..3}_0.bc1` + `mlp_0.bin`
/// layout `LatentSet::open_with_mlp` reads. Latent BC1 chains are copied byte
/// for byte; fp16 TSNC layer weights are widened to the f32 MLP file.
fn export_latent_set(tsnc: &Tsnc, dir: &Path) -> AnyResult<()> {
    std::fs::create_dir_all(dir)?;
    for (i, latent) in tsnc.latents.iter().enumerate() {
        let (blocks_w, blocks_h) = (latent.width / 4, latent.height / 4);
        if blocks_w * 4 != latent.width || blocks_h * 4 != latent.height {
            return Err(format!("latent {i} {}x{} is not a multiple of 4", latent.width, latent.height).into());
        }
        let mut file = Vec::with_capacity(20 + latent.data.len());
        file.extend_from_slice(&blocks_w.to_le_bytes());
        file.extend_from_slice(&blocks_h.to_le_bytes());
        file.extend_from_slice(&(latent.n_mips + 2).to_le_bytes());
        file.extend_from_slice(&0.0f32.to_le_bytes());
        file.extend_from_slice(&0.0f32.to_le_bytes());
        file.extend_from_slice(&latent.data);
        std::fs::write(dir.join(format!("tex{i}_0.bc1")), &file)?;
    }

    let out_channels = tsnc.output_channels() as u32;
    let mut mlp = Vec::new();
    mlp.extend_from_slice(&3u32.to_le_bytes());
    mlp.extend_from_slice(&out_channels.to_le_bytes());
    mlp.extend_from_slice(&1u32.to_le_bytes());
    for layer in &tsnc.layers {
        let (out_dim, in_dim) = (layer.width, layer.height);
        mlp.extend_from_slice(&out_dim.to_le_bytes());
        mlp.extend_from_slice(&in_dim.to_le_bytes());
        // Input-major `[input][output]`, matching `_MLPWeight[OUT_DIM * l + x]`.
        for input in 0..in_dim as usize {
            for output in 0..out_dim as usize {
                let w = f32::from(layer.weight(output, input));
                mlp.extend_from_slice(&w.to_le_bytes());
            }
        }
        for output in 0..out_dim as usize {
            mlp.extend_from_slice(&f32::from(layer.bias[output]).to_le_bytes());
        }
    }
    std::fs::write(dir.join("mlp_0.bin"), &mlp)?;
    Ok(())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx]
}

fn stats(values: &[f64]) -> (f64, f64, f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let sum: f64 = sorted.iter().sum();
    (
        sum / sorted.len() as f64,
        percentile(&sorted, 0.5),
        percentile(&sorted, 0.95),
        percentile(&sorted, 0.99),
        sorted[sorted.len() - 1],
    )
}

struct Run {
    cache_mib: u64,
    slots: usize,
    frames: u32,
    requests: u64,
    hits: u64,
    misses: u64,
    hit_rate: f64,
    evictions: u64,
    decodes: u64,
    resident_pages: usize,
    resident_bytes: usize,
    atlas_bytes: usize,
    tile_decode_ms: (f64, f64, f64, f64, f64),
    tile_dispatch_ms: (f64, f64, f64, f64, f64),
    tile_readback_ms: (f64, f64, f64, f64, f64),
    total_decode_ms: f64,
    total_dispatch_ms: f64,
    frame_ms: (f64, f64, f64, f64, f64),
    misses_per_frame_max: u64,
    misses_per_frame_avg: f64,
    total_wall_ms: f64,
}

fn main() -> AnyResult<()> {
    let args = parse_args()?;
    let tmp_dir = std::env::temp_dir().join(format!("weft-vt-{}", std::process::id()));
    let mut cleanup_tmp = false;
    let (latent_dir, material_label, bundle_bytes, bundle_tsnc) = if let Some(path) = &args.bundle {
        let tsnc = load_tsnc(path)?;
        if tsnc.activation != weft::tsnc::Activation::Relu {
            return Err(format!(
                "bundle activation is {:?}; the michel-style tile kernel implements ReLU only",
                tsnc.activation
            )
            .into());
        }
        export_latent_set(&tsnc, &tmp_dir)?;
        cleanup_tmp = true;
        let bytes = std::fs::metadata(path)?.len();
        (tmp_dir.clone(), path.display().to_string(), bytes, Some(tsnc))
    } else {
        let dir = args.latent_dir.clone().unwrap_or_else(|| weft::data::michel_dir().join("bc1_mip"));
        if !dir.join("mlp_0.bin").is_file() {
            return Err(format!(
                "{} has no mlp_0.bin; fetch the reference set with tools/fetch-data.sh (or pass --bundle)",
                dir.display()
            )
            .into());
        }
        (dir.clone(), dir.display().to_string(), 0u64, None)
    };
    let (latents, mlp) = LatentSet::open_with_mlp(&latent_dir, 0)?;
    let mips = latents.load_mips(0)?;
    let f16_mlp = mlp.to_f16();
    let (full_w, full_h) = (latents.base_width, latents.base_height);
    let out_channels = mlp.real_channel_count();

    // When a bundle was exported, check the exported MLP against the bundle's
    // own TSNC evaluation on the same 12 latent inputs. This catches a layout
    // or activation mismatch before any GPU work.
    let mut export_diff = 0.0f64;
    if let Some(tsnc) = &bundle_tsnc {
        for i in 0..64 {
            let u = (i as f32 * 0.618_034).fract().clamp(0.001, 0.999);
            let v = (i as f32 * 0.381_966 + 0.25).fract().clamp(0.001, 0.999);
            let input = mips.sample(u, v);
            let mut decoded = [0.0f32; 16];
            mlp.decode_f32(&input, &mut decoded);
            let input12: [f32; 12] = input[..12].try_into().unwrap();
            let expected = tsnc.eval(&input12);
            for c in 0..out_channels.min(12) {
                export_diff = export_diff.max(f64::from((decoded[c] - expected[c]).abs()));
            }
        }
    }
    let compare_channels = out_channels.min(13);

    let gpu = GpuDecoder::new().map_err(|e| format!("no usable Vulkan device: {e}"))?;
    let spec = TileSpec::VT_128_B4;
    let phys = spec.physical_size();
    let page_bytes = phys as usize * phys as usize * CHANNELS_OUT;
    let mut job = gpu.prepare_vt_tile(
        &latents,
        &mlp,
        0,
        full_w,
        full_h,
        spec,
        args.backend,
        OutputDtype::Unorm8,
    )?;

    // Pure kernel time with Vulkan timestamps: `bench` dispatches the same
    // origin repeatedly without any readback. A VT job's origin is moved to a
    // real tile first so the measured work is one tile decode.
    let bench_tile = {
        let gx = full_w.div_ceil(spec.tile_size);
        let gy = full_h.div_ceil(spec.tile_size);
        spec.tile_origin(gx / 2, gy / 2)
    };
    job.set_origin(bench_tile[0], bench_tile[1]);
    let bench = job.bench(200)?;
    let gpu_timestamp_ms = bench
        .gpu_ns
        .map(|ns| ns as f64 / f64::from(bench.iterations) / 1e6);
    let bench_wall_ms = bench.wall_seconds * 1e3 / f64::from(bench.iterations);

    let mut verify_line = None;
    if args.verify {
        let grid_x = full_w.div_ceil(spec.tile_size);
        let grid_y = full_h.div_ceil(spec.tile_size);
        let (tx, ty) = (grid_x / 2, grid_y / 2);
        let [ox, oy] = spec.tile_origin(tx, ty);
        let gpu_page = job.decode_tile(tx, ty, spec)?;
        let cpu = decode_tile_cpu(
            &mips,
            &mlp,
            &f16_mlp,
            full_w,
            full_h,
            ox as u32,
            oy as u32,
            phys,
            phys,
            CpuMode::F16WeightsF32Accum,
        );
        let mut worst = 0i32;
        let mut sum = 0u64;
        let mut count = 0u64;
        for y in 0..phys as usize {
            for x in 0..phys as usize {
                for c in 0..compare_channels {
                    let g = gpu_page[(y * phys as usize + x) * CHANNELS_OUT + c] as i32;
                    let cpu_v = cpu[(y * phys as usize + x) * 13 + c];
                    let expect = (cpu_v.clamp(0.0, 1.0) * 255.0 + 0.5) as i32;
                    worst = worst.max((g - expect).abs());
                    sum += (g - expect).unsigned_abs() as u64;
                    count += 1;
                }
            }
        }
        verify_line = Some(format!(
            "tile ({tx},{ty}) GPU unorm8 vs CPU F16WeightsF32Accum: max abs {worst}/255, mean abs {:.4}/255 over {count} samples",
            sum as f64 / count as f64
        ));
    }

    let grid_x = full_w.div_ceil(spec.tile_size);
    let grid_y = full_h.div_ceil(spec.tile_size);
    let view_w = args.width as f32 / args.px_per_texel;
    let view_h = args.height as f32 / args.px_per_texel;

    let mut runs = Vec::new();
    for &cache_mib in &args.cache_mib {
        let mut cache = PageCache::new(spec, CHANNELS_OUT, 1, cache_mib * 1024 * 1024);
        let mut frame_ms = Vec::with_capacity(args.frames as usize);
        let mut tile_decode_ms = Vec::new();
        let mut tile_dispatch_ms = Vec::new();
        let mut tile_readback_ms = Vec::new();
        let mut misses_per_frame = Vec::with_capacity(args.frames as usize);
        let mut total_decode_ns = 0u64;
        let mut total_dispatch_ns = 0u64;
        let wall_start = Instant::now();
        let mut requests = 0u64;

        for frame in 0..args.frames {
            let phase = frame as f32 / args.frames as f32;
            let tau = std::f32::consts::TAU;
            let cx = (full_w as f32 * 0.5
                + (full_w as f32 * 0.34) * (tau * 0.75 * phase).sin()
                + (full_w as f32 * 0.08) * (tau * 3.0 * phase).sin())
            .clamp(view_w * 0.5, full_w as f32 - view_w * 0.5);
            let cy = (full_h as f32 * 0.5
                + (full_h as f32 * 0.34) * (tau * 1.0 * phase + 1.1).sin())
            .clamp(view_h * 0.5, full_h as f32 - view_h * 0.5);
            let x0 = (cx - view_w * 0.5).div_euclid(spec.tile_size as f32);
            let y0 = (cy - view_h * 0.5).div_euclid(spec.tile_size as f32);
            let x1 = ((cx + view_w * 0.5) / spec.tile_size as f32).ceil();
            let y1 = ((cy + view_h * 0.5) / spec.tile_size as f32).ceil();
            let tx0 = (x0.max(0.0) as u32).min(grid_x - 1);
            let ty0 = (y0.max(0.0) as u32).min(grid_y - 1);
            let tx1 = (x1.max(0.0) as u32).clamp(1, grid_x);
            let ty1 = (y1.max(0.0) as u32).clamp(1, grid_y);

            let frame_start = Instant::now();
            let mut frame_misses = 0u64;
            for ty in ty0..ty1 {
                for tx in tx0..tx1 {
                    let key = PageKey::new(0, tx, ty);
                    let dispatch_ns = Cell::new(0u64);
                    let decode_ns = Cell::new(0u64);
                    let request = cache.request(key, || {
                        // Same two calls as `Job::decode_tile`, timed apart so the
                        // dispatch (submit + fence wait, no readback) and the
                        // staging readback show up separately.
                        let t0 = Instant::now();
                        job.dispatch_tile(tx, ty, spec)?;
                        dispatch_ns.set(t0.elapsed().as_nanos() as u64);
                        let bytes = job.read_raw()?;
                        decode_ns.set(t0.elapsed().as_nanos() as u64);
                        Ok(bytes)
                    })?;
                    requests += 1;
                    if request.is_miss() {
                        frame_misses += 1;
                        let ns = decode_ns.get();
                        let dns = dispatch_ns.get();
                        total_decode_ns += ns;
                        total_dispatch_ns += dns;
                        tile_decode_ms.push(ns as f64 / 1e6);
                        tile_dispatch_ms.push(dns as f64 / 1e6);
                        tile_readback_ms.push((ns.saturating_sub(dns)) as f64 / 1e6);
                    }
                }
            }
            frame_ms.push(frame_start.elapsed().as_secs_f64() * 1e3);
            misses_per_frame.push(frame_misses);
        }
        let total_wall_ms = wall_start.elapsed().as_secs_f64() * 1e3;
        let stats_cache = cache.stats();
        runs.push(Run {
            cache_mib,
            slots: cache.slot_count(),
            frames: args.frames,
            requests,
            hits: stats_cache.hits,
            misses: stats_cache.misses,
            hit_rate: stats_cache.hit_rate(),
            evictions: stats_cache.evictions,
            decodes: stats_cache.decodes,
            resident_pages: cache.resident_pages(),
            resident_bytes: cache.resident_bytes(),
            atlas_bytes: cache.capacity_bytes(),
            tile_decode_ms: stats(&tile_decode_ms),
            tile_dispatch_ms: stats(&tile_dispatch_ms),
            tile_readback_ms: stats(&tile_readback_ms),
            total_decode_ms: total_decode_ns as f64 / 1e6,
            total_dispatch_ms: total_dispatch_ns as f64 / 1e6,
            frame_ms: stats(&frame_ms),
            misses_per_frame_max: misses_per_frame.iter().copied().max().unwrap_or(0),
            misses_per_frame_avg: misses_per_frame.iter().sum::<u64>() as f64 / args.frames as f64,
            total_wall_ms,
        });
    }

    let gpu_resident_bytes = {
        let latent_bytes: u64 = mips.mips.iter().map(|m| m.blocks.len() as u64).sum();
        let weights_bytes = mlp.layers.iter().map(|l| (l.weights.len() + l.bias.len()) as u64 * 2).sum::<u64>();
        latent_bytes + weights_bytes + page_bytes as u64 * 2
    };

    println!("weft VT page-cache demo");
    println!("  gpu                : {}", gpu.gpu_name());
    println!("  kernel             : {} ({})", job.path, job.reason);
    println!(
        "  material           : {} ({} bytes), {full_w}x{full_h}, {out_channels} real outputs, 16 UNORM8 lanes",
        material_label, bundle_bytes
    );
    println!(
        "  tile               : {}x{} logical + {}px border -> {}x{} physical, {page_bytes} bytes/page (4 RGBA8 planes)",
        spec.tile_size, spec.tile_size, spec.border, phys, phys
    );
    println!("  tile grid          : {grid_x}x{grid_y} = {} pages at mip 0", grid_x * grid_y);
    println!(
        "  camera             : {}x{} px, {:.2} px/texel, view {:.0}x{:.0} texels (~{}x{} tiles), {} frames",
        args.width,
        args.height,
        args.px_per_texel,
        view_w,
        view_h,
        (view_w / spec.tile_size as f32).ceil() as u32,
        (view_h / spec.tile_size as f32).ceil() as u32,
        args.frames
    );
    println!(
        "  decode job VRAM    : ~{} bytes (4 latent mips at mip 0 + f16 weights + output + readback page)",
        gpu_resident_bytes
    );
    println!("  TSNC export diff   : {export_diff:.6} max abs over 64 points x {out_channels} channels");
    if let Some(line) = &verify_line {
        println!("  verify             : {line}");
    }
    match gpu_timestamp_ms {
        Some(ms) => println!(
            "  dispatch_tile GPU  : {ms:.4} ms/tile (Vulkan timestamps, {} iterations, no readback); bench wall {bench_wall_ms:.4} ms/tile",
            bench.iterations
        ),
        None => println!(
            "  dispatch_tile GPU  : timestamps unavailable; bench wall {bench_wall_ms:.4} ms/tile (no readback)"
        ),
    }
    let full_mip0_pages = (grid_x * grid_y) as u64 * page_bytes as u64;
    let full_mip0_unpadded = u64::from(full_w) * u64::from(full_h) * CHANNELS_OUT as u64;
    let slice_baseline_vram = 216_185_456u64; // docs/bible/reference/numbers.md n-slice-vram
    println!(
        "  VRAM comparison    : full mip 0 page set {} B (all {} pages, borders included), unpadded 4K 16-ch mip 0 {} B, \
         full 13-mip RGBA8 chain for 4 maps 357,913,936 B (cited n-dds-4k), Godot slice baseline {} B (cited n-slice-vram); \
         a 128 MiB atlas is {} B + ~{} B decode job",
        full_mip0_pages,
        grid_x * grid_y,
        full_mip0_unpadded,
        slice_baseline_vram,
        128 * 1024 * 1024,
        gpu_resident_bytes
    );
    println!();
    println!(
        "| cache MiB | slots | requests | hits | misses | hit rate | evictions | decoded | dispatch ms/tile p50 | readback ms/tile p50 | decode ms/tile mean | decode ms/tile p50 | decode ms/tile p95 | total decode ms | frame ms mean | frame ms p95 | frame ms p99 | max misses/frame | resident MiB |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &runs {
        println!(
            "| {} | {} | {} | {} | {} | {:.2}% | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {:.3} | {:.3} | {:.3} | {} | {:.2} |",
            r.cache_mib,
            r.slots,
            r.requests,
            r.hits,
            r.misses,
            r.hit_rate * 100.0,
            r.evictions,
            r.decodes,
            r.tile_dispatch_ms.1,
            r.tile_readback_ms.1,
            r.tile_decode_ms.0,
            r.tile_decode_ms.1,
            r.tile_decode_ms.2,
            r.total_decode_ms,
            r.frame_ms.0,
            r.frame_ms.2,
            r.frame_ms.3,
            r.misses_per_frame_max,
            r.resident_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    println!();
    for r in &runs {
        println!(
            "cache {} MiB: {:.2}% hit rate, {} decodes ({} evictions), dispatch_tile mean {:.3} ms (p50 {:.3}, p95 {:.3}) / readback mean {:.3} ms / decode_tile mean {:.3} ms (p50 {:.3}, p95 {:.3}, max {:.3}); \
             frame service mean {:.3} ms / p50 {:.3} / p99 {:.3} / max {:.3}, avg {:.2} misses/frame; \
             atlas {} B resident {} B, wall {:.1} ms ({:.1} tiles decoded/s)",
            r.cache_mib,
            r.hit_rate * 100.0,
            r.decodes,
            r.evictions,
            r.tile_dispatch_ms.0,
            r.tile_dispatch_ms.1,
            r.tile_dispatch_ms.2,
            r.tile_readback_ms.0,
            r.tile_decode_ms.0,
            r.tile_decode_ms.1,
            r.tile_decode_ms.2,
            r.tile_decode_ms.4,
            r.frame_ms.0,
            r.frame_ms.1,
            r.frame_ms.3,
            r.frame_ms.4,
            r.misses_per_frame_avg,
            r.atlas_bytes,
            r.resident_bytes,
            r.total_wall_ms,
            if r.total_decode_ms > 0.0 { r.decodes as f64 / (r.total_decode_ms / 1e3) } else { 0.0 }
        );
    }

    if let Some(path) = &args.json {
        let mut json = String::new();
        json.push_str("{\n");
        json.push_str(&format!("  \"gpu\": {},", json_str(gpu.gpu_name())));
        json.push_str(&format!("  \"kernel\": {},", json_str(&job.path.to_string())));
        json.push_str(&format!("  \"material\": {},", json_str(&material_label)));
        json.push_str(&format!("  \"bundle_bytes\": {bundle_bytes},\n"));
        json.push_str(&format!("  \"width\": {full_w}, \"height\": {full_h},\n"));
        json.push_str(&format!("  \"outputs\": {out_channels}, \"channels_out\": {CHANNELS_OUT},\n"));
        json.push_str(&format!(
            "  \"tile\": {{\"logical\": {}, \"border\": {}, \"physical\": {phys}, \"page_bytes\": {page_bytes}}},\n",
            spec.tile_size, spec.border
        ));
        json.push_str(&format!(
            "  \"camera\": {{\"width\": {}, \"height\": {}, \"px_per_texel\": {}, \"frames\": {}, \"view_texels\": [{:.1}, {:.1}]}},\n",
            args.width, args.height, args.px_per_texel, args.frames, view_w, view_h
        ));
        json.push_str(&format!(
            "  \"verify\": {{\"tnsc_export_max_abs\": {export_diff}, \"tile_gpu_vs_cpu\": {}}},\n",
            verify_line.as_ref().map_or("null".to_string(), |s| json_str(s))
        ));
        json.push_str(&format!("  \"decode_job_vram_bytes\": {gpu_resident_bytes},\n"));
        json.push_str(&format!(
            "  \"dispatch_tile_gpu_ms\": {}, \"bench_no_readback_ms\": {bench_wall_ms},\n",
            gpu_timestamp_ms.map_or("null".to_string(), |v| format!("{v:.6}"))
        ));
        json.push_str(&format!(
            "  \"vram\": {{\"full_mip0_pages_bytes\": {full_mip0_pages}, \"full_mip0_unpadded_bytes\": {full_mip0_unpadded}, \"slice_baseline_bytes\": {slice_baseline_vram}}},\n"
        ));
        json.push_str("  \"runs\": [\n");
        for (i, r) in runs.iter().enumerate() {
            json.push_str(&format!(
                "    {{\"cache_mib\": {}, \"slots\": {}, \"frames\": {}, \"requests\": {}, \"hits\": {}, \"misses\": {}, \"hit_rate\": {:.6}, \
                 \"evictions\": {}, \"decodes\": {}, \"resident_pages\": {}, \"resident_bytes\": {}, \"atlas_bytes\": {}, \
                 \"tile_decode_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"tile_dispatch_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"tile_readback_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"total_decode_ms\": {:.3}, \"total_dispatch_ms\": {:.3}, \"frame_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"misses_per_frame_max\": {}, \"misses_per_frame_avg\": {:.3}, \"total_wall_ms\": {:.3}}}{}",
                r.cache_mib,
                r.slots,
                r.frames,
                r.requests,
                r.hits,
                r.misses,
                r.hit_rate,
                r.evictions,
                r.decodes,
                r.resident_pages,
                r.resident_bytes,
                r.atlas_bytes,
                r.tile_decode_ms.0,
                r.tile_decode_ms.1,
                r.tile_decode_ms.2,
                r.tile_decode_ms.3,
                r.tile_decode_ms.4,
                r.tile_dispatch_ms.0,
                r.tile_dispatch_ms.1,
                r.tile_dispatch_ms.2,
                r.tile_dispatch_ms.3,
                r.tile_dispatch_ms.4,
                r.tile_readback_ms.0,
                r.tile_readback_ms.1,
                r.tile_readback_ms.2,
                r.tile_readback_ms.3,
                r.tile_readback_ms.4,
                r.total_decode_ms,
                r.total_dispatch_ms,
                r.frame_ms.0,
                r.frame_ms.1,
                r.frame_ms.2,
                r.frame_ms.3,
                r.frame_ms.4,
                r.misses_per_frame_max,
                r.misses_per_frame_avg,
                r.total_wall_ms,
                if i + 1 == runs.len() { "" } else { "," }
            ));
            json.push('\n');
        }
        json.push_str("  ]\n}\n");
        std::fs::write(path, json)?;
        println!("wrote {}", path.display());
    }

    if cleanup_tmp {
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
    Ok(())
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}
