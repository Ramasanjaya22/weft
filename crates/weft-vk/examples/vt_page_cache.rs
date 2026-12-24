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
//! Two per-frame paths:
//!
//! * default (`--sync`): a miss dispatches one tile decode and reads the page
//!   back to host memory. Simple, and it is the [existing] studycase-2
//!   baseline: `decode_tile` = dispatch + 295,936 B readback.
//! * `--atlas`: misses are decoded straight into a device-local
//!   [`weft_vk::PageAtlas`] slot by one batched submission per frame (dispatch
//!   + `vkCmdCopyBuffer`, no host readback), and `--miss-budget N` caps how many
//!     pages a frame may install. This is the GPU-only path the Godot VT renderer
//!     would use; nothing in the frame loop touches host memory for page data.
//!
//! Every page is a 136x136 tile of 16 UNORM8 channels (four RGBA8 planes,
//! 295,936 bytes).

use std::cell::Cell;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use weft::latent::{decode_tile_cpu, export_latent_set, CpuMode, LatentSet};
use weft::tsnc::Tsnc;
use weft::tsnx::Weft;
use weft_vk::{Backend, GpuDecoder, OutputDtype, PageCache, PageKey, Plan, TileSpec};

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
    /// Decode misses into a device-local atlas with no host readback.
    atlas: bool,
    /// Pages a frame may install in `--atlas` mode (`0` = no cap).
    miss_budget: usize,
    /// `--atlas` without pipelining: wait for this frame's batch instead of
    /// collecting last frame's.
    atlas_sync: bool,
}

fn usage() -> &'static str {
    "usage: vt_page_cache [--latent-dir DIR | --bundle FILE.weft] [--cache-mib N]... [--frames 240] \
     [--width 2560] [--height 1440] [--px-per-texel 1.5] [--backend auto|scalar|coopmat] [--json OUT.json] [--verify] \
     [--atlas] [--miss-budget N] [--sync]\n\
     \n\
     With neither --latent-dir nor --bundle the reference michel set ($WEFT_DATA or ./data) is used.\n\
     --latent-dir points at a directory of tex{0..3}_0.bc1 and mlp_0.bin; --bundle exports those from a\n\
     .weft/.tsnc whose network has a 16- or 64-wide hidden layer (the GPU tile shaders implement\n\
     12->16->16->12 and 13->64->64->13).\n\
     \n\
     --sync (default) decodes each miss with a dispatch plus a host readback of the page.\n\
     --atlas decodes misses into a device-local atlas in one batched submission per frame,\n\
     with no host readback in the frame loop; --miss-budget N caps installs per frame (0 = uncapped).\n\
     Without --atlas-sync the batch is submitted and the previous frame's batch is collected, so a\n\
     page becomes resident one frame after it is planned."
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
        atlas: false,
        miss_budget: 0,
        atlas_sync: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |what: &str| -> AnyResult<String> {
            it.next()
                .ok_or_else(|| format!("{arg} needs {what}").into())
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
            "--atlas" => args.atlas = true,
            "--sync" => args.atlas = false,
            "--atlas-sync" => args.atlas_sync = true,
            "--miss-budget" => args.miss_budget = value("a count")?.parse()?,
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

/// `/tmp/weft-vt-<pid>` with the latent export of a bundle. The directory is
/// removed by `Drop`, so an early `?` return (a shape error, a driver error, a
/// panic while unwinding) cleans it up too; the old code only removed it after
/// the whole benchmark had run.
struct TempLatentDir(PathBuf);

impl TempLatentDir {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("weft-vt-{}", std::process::id())))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempLatentDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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

/// Visible tile rectangle `(tx0, ty0, tx1, ty1)` of frame `frame` on the
/// Lissajous camera path.
#[allow(clippy::too_many_arguments)]
fn visible_tiles(
    frame: u32,
    frames: u32,
    full_w: u32,
    full_h: u32,
    view_w: f32,
    view_h: f32,
    tile: u32,
    grid_x: u32,
    grid_y: u32,
) -> (u32, u32, u32, u32) {
    let phase = frame as f32 / frames as f32;
    let tau = std::f32::consts::TAU;
    let cx = (full_w as f32 * 0.5
        + (full_w as f32 * 0.34) * (tau * 0.75 * phase).sin()
        + (full_w as f32 * 0.08) * (tau * 3.0 * phase).sin())
    .clamp(view_w * 0.5, full_w as f32 - view_w * 0.5);
    let cy = (full_h as f32 * 0.5 + (full_h as f32 * 0.34) * (tau * 1.0 * phase + 1.1).sin())
        .clamp(view_h * 0.5, full_h as f32 - view_h * 0.5);
    let x0 = (cx - view_w * 0.5).div_euclid(tile as f32);
    let y0 = (cy - view_h * 0.5).div_euclid(tile as f32);
    let x1 = ((cx + view_w * 0.5) / tile as f32).ceil();
    let y1 = ((cy + view_h * 0.5) / tile as f32).ceil();
    let tx0 = (x0.max(0.0) as u32).min(grid_x - 1);
    let ty0 = (y0.max(0.0) as u32).min(grid_y - 1);
    let tx1 = (x1.max(0.0) as u32).clamp(1, grid_x);
    let ty1 = (y1.max(0.0) as u32).clamp(1, grid_y);
    (tx0, ty0, tx1, ty1)
}

struct Run {
    cache_mib: u64,
    slots: usize,
    mode: &'static str,
    miss_budget: usize,
    frames: u32,
    requests: u64,
    hits: u64,
    misses: u64,
    hit_rate: f64,
    evictions: u64,
    decodes: u64,
    deferred: u64,
    batches: u64,
    first_clean_frame: Option<u32>,
    resident_pages: usize,
    resident_bytes: usize,
    atlas_bytes: usize,
    tile_decode_ms: (f64, f64, f64, f64, f64),
    tile_dispatch_ms: (f64, f64, f64, f64, f64),
    tile_readback_ms: (f64, f64, f64, f64, f64),
    /// Sum of command-buffer recording time over the run.
    cpu_record_ms: f64,
    /// Sum of `vkQueueSubmit` time over the run.
    cpu_submit_ms: f64,
    /// Sum of fence-wait time over the run (`--sync`: on this frame's decode).
    fence_wait_ms: f64,
    /// Per-frame wall time of the three frame steps: collect the previous
    /// batch, plan the visible pages, submit this frame's batch.
    collect_ms: (f64, f64, f64, f64, f64),
    plan_ms: (f64, f64, f64, f64, f64),
    submit_ms: (f64, f64, f64, f64, f64),
    total_decode_ms: f64,
    total_dispatch_ms: f64,
    frame_ms: (f64, f64, f64, f64, f64),
    frame_gpu_ms: Option<(f64, f64, f64, f64, f64)>,
    frame_ms_series: Vec<f64>,
    frame_gpu_series: Vec<f64>,
    misses_per_frame_max: u64,
    misses_per_frame_avg: f64,
    total_wall_ms: f64,
}

fn main() -> AnyResult<()> {
    let args = parse_args()?;
    let tmp = TempLatentDir::new();
    let (latent_dir, material_label, bundle_bytes, bundle_tsnc) = if let Some(path) = &args.bundle {
        let tsnc = load_tsnc(path)?;
        if tsnc.activation != weft::tsnc::Activation::Relu {
            return Err(format!(
                "bundle activation is {:?}; the tile kernels implement ReLU only",
                tsnc.activation
            )
            .into());
        }
        export_latent_set(&tsnc, tmp.path())?;
        let bytes = std::fs::metadata(path)?.len();
        (
            tmp.path().to_path_buf(),
            path.display().to_string(),
            bytes,
            Some(tsnc),
        )
    } else {
        let dir = args
            .latent_dir
            .clone()
            .unwrap_or_else(|| weft::data::michel_dir().join("bc1_mip"));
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
    let mut atlas_check = None;
    for &cache_mib in &args.cache_mib {
        if args.atlas {
            let run = run_atlas(
                &gpu,
                &mut job,
                spec,
                page_bytes,
                cache_mib,
                &args,
                full_w,
                full_h,
                view_w,
                view_h,
                grid_x,
                grid_y,
                &mut atlas_check,
            )?;
            runs.push(run);
        } else {
            runs.push(run_sync(
                &mut job, spec, cache_mib, &args, full_w, full_h, view_w, view_h, grid_x, grid_y,
            )?);
        }
    }

    let gpu_resident_bytes = {
        let latent_bytes: u64 = mips.mips.iter().map(|m| m.blocks.len() as u64).sum();
        let weights_bytes = mlp
            .layers
            .iter()
            .map(|l| (l.weights.len() + l.bias.len()) as u64 * 2)
            .sum::<u64>();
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
    println!(
        "  tile grid          : {grid_x}x{grid_y} = {} pages at mip 0",
        grid_x * grid_y
    );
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
        "  frame path         : {}",
        if args.atlas {
            format!(
                "GPU-only atlas (device-local, batched per frame, no host readback), miss budget {}, {}",
                if args.miss_budget == 0 {
                    "none".to_string()
                } else {
                    format!("{} pages/frame", args.miss_budget)
                },
                if args.atlas_sync {
                    "same-frame fence wait".to_string()
                } else {
                    "pipelined (collect the previous frame's batch)".to_string()
                }
            )
        } else {
            "synchronous dispatch + host readback per miss (--sync)".to_string()
        }
    );
    println!(
        "  decode job VRAM    : ~{} bytes (4 latent mips at mip 0 + f16 weights + output + readback page)",
        gpu_resident_bytes
    );
    println!(
        "  TSNC export diff   : {export_diff:.6} max abs over 64 points x {out_channels} channels"
    );
    if let Some(line) = &verify_line {
        println!("  verify             : {line}");
    }
    if let Some(line) = &atlas_check {
        println!("  atlas check        : {line}");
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
        "| cache MiB | slots | mode | budget | requests | hits | misses | hit rate | evictions | decoded | deferred | dispatch ms/tile p50 | readback ms/tile p50 | decode ms/tile mean | decode ms/tile p50 | decode ms/tile p95 | total decode ms | frame ms mean | frame ms p95 | frame ms p99 | frame GPU ms mean | frame GPU ms p95 | max misses/frame | first clean frame | resident MiB |"
    );
    println!("|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &runs {
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {:.2}% | {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {:.3} | {:.3} | {:.3} | {} | {} | {} | {} | {:.2} |",
            r.cache_mib,
            r.slots,
            r.mode,
            if r.miss_budget == 0 { "-".to_string() } else { r.miss_budget.to_string() },
            r.requests,
            r.hits,
            r.misses,
            r.hit_rate * 100.0,
            r.evictions,
            r.decodes,
            r.deferred,
            r.tile_dispatch_ms.1,
            r.tile_readback_ms.1,
            r.tile_decode_ms.0,
            r.tile_decode_ms.1,
            r.tile_decode_ms.2,
            r.total_decode_ms,
            r.frame_ms.0,
            r.frame_ms.2,
            r.frame_ms.3,
            r.frame_gpu_ms.map_or("-".to_string(), |g| format!("{:.3}", g.0)),
            r.frame_gpu_ms.map_or("-".to_string(), |g| format!("{:.3}", g.2)),
            r.misses_per_frame_max,
            r.first_clean_frame.map_or("-".to_string(), |f| f.to_string()),
            r.resident_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    println!();
    for r in &runs {
        println!(
            "cache {} MiB [{}]: {:.2}% hit rate, {} decodes ({} evictions), dispatch_tile mean {:.3} ms (p50 {:.3}, p95 {:.3}) / readback mean {:.3} ms / decode_tile mean {:.3} ms (p50 {:.3}, p95 {:.3}, max {:.3}); \
             frame service mean {:.3} ms / p50 {:.3} / p95 {:.3} / p99 {:.3} / max {:.3}, avg {:.2} misses/frame, {} deferred requests, {} batches; \
             CPU per run: record {:.1} ms, submit {:.1} ms, fence wait {:.1} ms; per frame: collect p95 {:.3} / plan p95 {:.3} / submit p95 {:.3} ms; \
             atlas {} B resident {} B, wall {:.1} ms ({:.1} tiles decoded/s)",
            r.cache_mib,
            r.mode,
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
            r.frame_ms.2,
            r.frame_ms.3,
            r.frame_ms.4,
            r.misses_per_frame_avg,
            r.deferred,
            r.batches,
            r.cpu_record_ms,
            r.cpu_submit_ms,
            r.fence_wait_ms,
            r.collect_ms.2,
            r.plan_ms.2,
            r.submit_ms.2,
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
        json.push_str(&format!(
            "  \"kernel\": {},",
            json_str(&job.path.to_string())
        ));
        json.push_str(&format!("  \"material\": {},", json_str(&material_label)));
        json.push_str(&format!("  \"bundle_bytes\": {bundle_bytes},\n"));
        json.push_str(&format!("  \"width\": {full_w}, \"height\": {full_h},\n"));
        json.push_str(&format!(
            "  \"outputs\": {out_channels}, \"channels_out\": {CHANNELS_OUT},\n"
        ));
        json.push_str(&format!(
            "  \"tile\": {{\"logical\": {}, \"border\": {}, \"physical\": {phys}, \"page_bytes\": {page_bytes}}},\n",
            spec.tile_size, spec.border
        ));
        json.push_str(&format!(
            "  \"camera\": {{\"width\": {}, \"height\": {}, \"px_per_texel\": {}, \"frames\": {}, \"view_texels\": [{:.1}, {:.1}]}},\n",
            args.width, args.height, args.px_per_texel, args.frames, view_w, view_h
        ));
        json.push_str(&format!(
            "  \"frame_path\": {}, \"miss_budget\": {},\n",
            json_str(match (args.atlas, args.atlas_sync) {
                (true, false) => "gpu_atlas_pipelined",
                (true, true) => "gpu_atlas_sync_batch",
                (false, _) => "sync_readback",
            }),
            args.miss_budget
        ));
        json.push_str(&format!(
            "  \"verify\": {{\"tnsc_export_max_abs\": {export_diff}, \"tile_gpu_vs_cpu\": {}, \"atlas_vs_dispatch\": {}}},\n",
            verify_line.as_ref().map_or("null".to_string(), |s| json_str(s)),
            atlas_check.as_ref().map_or("null".to_string(), |s| json_str(s))
        ));
        json.push_str(&format!(
            "  \"decode_job_vram_bytes\": {gpu_resident_bytes},\n"
        ));
        json.push_str(&format!(
            "  \"dispatch_tile_gpu_ms\": {}, \"bench_no_readback_ms\": {bench_wall_ms},\n",
            gpu_timestamp_ms.map_or("null".to_string(), |v| format!("{v:.6}"))
        ));
        json.push_str(&format!(
            "  \"vram\": {{\"full_mip0_pages_bytes\": {full_mip0_pages}, \"full_mip0_unpadded_bytes\": {full_mip0_unpadded}, \"slice_baseline_bytes\": {slice_baseline_vram}}},\n"
        ));
        json.push_str("  \"runs\": [\n");
        for (i, r) in runs.iter().enumerate() {
            let series: Vec<String> = r
                .frame_ms_series
                .iter()
                .map(|v| format!("{v:.4}"))
                .collect();
            let gpu_series: Vec<String> = r
                .frame_gpu_series
                .iter()
                .map(|v| format!("{v:.4}"))
                .collect();
            json.push_str(&format!(
                "    {{\"cache_mib\": {}, \"slots\": {}, \"mode\": {}, \"miss_budget\": {}, \"frames\": {}, \"requests\": {}, \"hits\": {}, \"misses\": {}, \"hit_rate\": {:.6}, \
                 \"evictions\": {}, \"decodes\": {}, \"deferred\": {}, \"batches\": {}, \"first_clean_frame\": {}, \"resident_pages\": {}, \"resident_bytes\": {}, \"atlas_bytes\": {}, \
                 \"tile_decode_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"tile_dispatch_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"tile_readback_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"total_decode_ms\": {:.3}, \"total_dispatch_ms\": {:.3}, \"frame_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"frame_gpu_ms\": {}, \
                 \"cpu_record_ms\": {:.3}, \"cpu_submit_ms\": {:.3}, \"fence_wait_ms\": {:.3}, \
                 \"collect_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"plan_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"submit_step_ms\": {{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}, \
                 \"misses_per_frame_max\": {}, \"misses_per_frame_avg\": {:.3}, \"total_wall_ms\": {:.3}, \
                 \"frame_ms_series\": [{}], \"frame_gpu_ms_series\": [{}]}}{}",
                r.cache_mib,
                r.slots,
                json_str(r.mode),
                r.miss_budget,
                r.frames,
                r.requests,
                r.hits,
                r.misses,
                r.hit_rate,
                r.evictions,
                r.decodes,
                r.deferred,
                r.batches,
                r.first_clean_frame.map_or("null".to_string(), |f| f.to_string()),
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
                r.frame_gpu_ms.map_or("null".to_string(), |g| format!(
                    "{{\"mean\": {:.4}, \"p50\": {:.4}, \"p95\": {:.4}, \"p99\": {:.4}, \"max\": {:.4}}}",
                    g.0, g.1, g.2, g.3, g.4
                )),
                r.cpu_record_ms,
                r.cpu_submit_ms,
                r.fence_wait_ms,
                r.collect_ms.0,
                r.collect_ms.1,
                r.collect_ms.2,
                r.collect_ms.3,
                r.collect_ms.4,
                r.plan_ms.0,
                r.plan_ms.1,
                r.plan_ms.2,
                r.plan_ms.3,
                r.plan_ms.4,
                r.submit_ms.0,
                r.submit_ms.1,
                r.submit_ms.2,
                r.submit_ms.3,
                r.submit_ms.4,
                r.misses_per_frame_max,
                r.misses_per_frame_avg,
                r.total_wall_ms,
                series.join(", "),
                gpu_series.join(", "),
                if i + 1 == runs.len() { "" } else { "," }
            ));
            json.push('\n');
        }
        json.push_str("  ]\n}\n");
        std::fs::write(path, json)?;
        println!("wrote {}", path.display());
    }

    Ok(())
}

/// Synchronous path: each miss dispatches one tile and reads the page back to
/// the host atlas. This is the studycase-2 [existing] baseline.
#[allow(clippy::too_many_arguments)]
fn run_sync(
    job: &mut weft_vk::Job<'_>,
    spec: TileSpec,
    cache_mib: u64,
    args: &Args,
    full_w: u32,
    full_h: u32,
    view_w: f32,
    view_h: f32,
    grid_x: u32,
    grid_y: u32,
) -> AnyResult<Run> {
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
    let mut first_clean = None;

    for frame in 0..args.frames {
        let (tx0, ty0, tx1, ty1) = visible_tiles(
            frame,
            args.frames,
            full_w,
            full_h,
            view_w,
            view_h,
            spec.tile_size,
            grid_x,
            grid_y,
        );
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
        if frame_misses == 0 && first_clean.is_none() {
            first_clean = Some(frame);
        }
    }
    let total_wall_ms = wall_start.elapsed().as_secs_f64() * 1e3;
    let stats_cache = cache.stats();
    Ok(Run {
        cache_mib,
        slots: cache.slot_count(),
        mode: "sync",
        miss_budget: 0,
        frames: args.frames,
        requests,
        hits: stats_cache.hits,
        misses: stats_cache.misses,
        hit_rate: stats_cache.hit_rate(),
        evictions: stats_cache.evictions,
        decodes: stats_cache.decodes,
        deferred: 0,
        batches: 0,
        first_clean_frame: first_clean,
        resident_pages: cache.resident_pages(),
        resident_bytes: cache.resident_bytes(),
        atlas_bytes: cache.capacity_bytes(),
        tile_decode_ms: stats(&tile_decode_ms),
        tile_dispatch_ms: stats(&tile_dispatch_ms),
        tile_readback_ms: stats(&tile_readback_ms),
        cpu_record_ms: 0.0,
        cpu_submit_ms: 0.0,
        fence_wait_ms: 0.0,
        collect_ms: (0.0, 0.0, 0.0, 0.0, 0.0),
        plan_ms: (0.0, 0.0, 0.0, 0.0, 0.0),
        submit_ms: (0.0, 0.0, 0.0, 0.0, 0.0),
        total_decode_ms: total_decode_ns as f64 / 1e6,
        total_dispatch_ms: total_dispatch_ns as f64 / 1e6,
        frame_ms: stats(&frame_ms),
        frame_gpu_ms: None,
        frame_ms_series: frame_ms,
        frame_gpu_series: Vec::new(),
        misses_per_frame_max: misses_per_frame.iter().copied().max().unwrap_or(0),
        misses_per_frame_avg: misses_per_frame.iter().sum::<u64>() as f64 / args.frames as f64,
        total_wall_ms,
    })
}

/// GPU-only path: the atlas lives in device memory, each frame decodes up to
/// `--miss-budget` missing pages in one submission, and nothing in the loop
/// reads a page back to the host. Without `--atlas-sync` the batch is collected
/// one frame later, so the fence is already signalled when the frame waits.
#[allow(clippy::too_many_arguments)]
fn run_atlas(
    gpu: &GpuDecoder,
    job: &mut weft_vk::Job<'_>,
    spec: TileSpec,
    page_bytes: usize,
    cache_mib: u64,
    args: &Args,
    full_w: u32,
    full_h: u32,
    view_w: f32,
    view_h: f32,
    grid_x: u32,
    grid_y: u32,
    atlas_check: &mut Option<String>,
) -> AnyResult<Run> {
    let mut cache = PageCache::new_gpu_atlas(spec, CHANNELS_OUT, 1, cache_mib * 1024 * 1024);
    if cache.slot_count() == 0 {
        return Err(format!("{cache_mib} MiB holds no {page_bytes}-byte page").into());
    }
    let atlas = gpu.create_page_atlas(job, cache.slot_count(), page_bytes as u64)?;
    let pipelined = !args.atlas_sync;

    let mut frame_ms = Vec::with_capacity(args.frames as usize);
    let mut frame_gpu_ms = Vec::new();
    let mut batch_wall_ms: Vec<f64> = Vec::new();
    let mut batch_gpu_ms: Vec<f64> = Vec::new();
    let mut tile_decode_ms = Vec::new();
    let mut misses_per_frame = Vec::with_capacity(args.frames as usize);
    let mut cpu_record_ms = 0.0f64;
    let mut cpu_submit_ms = 0.0f64;
    let mut fence_wait_ms = 0.0f64;
    let mut collect_series = Vec::with_capacity(args.frames as usize);
    let mut plan_series = Vec::with_capacity(args.frames as usize);
    let mut submit_series = Vec::with_capacity(args.frames as usize);
    let mut deferred = 0u64;
    let mut batches = 0u64;
    let mut first_clean = None;
    let wall_start = Instant::now();
    let mut requests = 0u64;
    let mut batch: Vec<(u32, u32, usize)> = Vec::new();
    // Submitted batches, collected without blocking at the start of a frame.
    // The queue bounds how far the GPU may lag the CPU before a frame waits.
    let mut in_flight: Vec<(weft_vk::PendingBatch<'_>, Vec<(u32, u32, usize)>)> = Vec::new();
    const MAX_IN_FLIGHT: usize = 3;

    for frame in 0..args.frames {
        let (tx0, ty0, tx1, ty1) = visible_tiles(
            frame,
            args.frames,
            full_w,
            full_h,
            view_w,
            view_h,
            spec.tile_size,
            grid_x,
            grid_y,
        );
        let mut budget = if args.miss_budget == 0 {
            usize::MAX
        } else {
            args.miss_budget
        };
        let frame_start = Instant::now();

        // 1. Collect the batch submitted last frame: its pages are on the GPU
        //    now, so the cache can mark those slots resident.
        let mut gpu_this_frame = 0.0;
        let collect_start = Instant::now();
        // Oldest batch first: one queue means fences signal in order.
        while !in_flight.is_empty() {
            let (mut pending, entries) = in_flight.remove(0);
            let collected = atlas.try_wait(&mut pending)?;
            let times = match collected {
                Some(times) => times,
                None => {
                    // Still on the GPU: keep it and go on with this frame.
                    in_flight.insert(0, (pending, entries));
                    break;
                }
            };
            cpu_record_ms += times.record_ms;
            cpu_submit_ms += times.submit_ms;
            fence_wait_ms += times.wait_ms;
            let gpu = times.gpu_ms.unwrap_or(0.0);
            gpu_this_frame += gpu;
            batch_wall_ms.push(times.wall_ms);
            batch_gpu_ms.push(gpu);
            if !entries.is_empty() {
                let per_tile = gpu / entries.len() as f64;
                for _ in 0..entries.len() {
                    tile_decode_ms.push(per_tile);
                }
                for &(tx, ty, slot) in &entries {
                    cache.commit_gpu(PageKey::new(0, tx, ty), slot)?;
                }
            }
        }

        collect_series.push(collect_start.elapsed().as_secs_f64() * 1e3);

        // 2. Plan this frame's visible pages.
        let plan_start = Instant::now();
        batch.clear();
        let mut frame_misses = 0u64;
        for ty in ty0..ty1 {
            for tx in tx0..tx1 {
                let key = PageKey::new(0, tx, ty);
                requests += 1;
                match cache.plan(key) {
                    Plan::Hit { .. } | Plan::Pending { .. } => {}
                    Plan::Miss {
                        slot: Some(slot), ..
                    } => {
                        frame_misses += 1;
                        if budget > 0 {
                            budget -= 1;
                            batch.push((tx, ty, slot));
                        } else {
                            // No budget left: give the slot back and let the
                            // renderer sample a coarser mip for this page this
                            // frame. The request is retried next frame.
                            cache.abandon(key);
                            deferred += 1;
                        }
                    }
                    Plan::Miss { slot: None, .. } => {
                        // Every slot is reserved by this frame's batch already.
                        cache.abandon(key);
                        deferred += 1;
                    }
                }
            }
        }

        plan_series.push(plan_start.elapsed().as_secs_f64() * 1e3);

        // 3. Submit. Pipelined: keep the handle for the next frame.
        let submit_start = Instant::now();
        if !batch.is_empty() {
            batches += 1;
            let pending = atlas.submit_batch(job, spec, &batch)?;
            let times = pending.submit_times();
            if pipelined {
                in_flight.push((pending, batch.clone()));
                // Bound the lag: if the GPU stays behind, one frame waits.
                if in_flight.len() >= MAX_IN_FLIGHT {
                    let (mut pending, entries) = in_flight.remove(0);
                    let times = atlas.wait(&mut pending)?;
                    cpu_record_ms += times.record_ms;
                    cpu_submit_ms += times.submit_ms;
                    fence_wait_ms += times.wait_ms;
                    let gpu = times.gpu_ms.unwrap_or(0.0);
                    gpu_this_frame += gpu;
                    batch_wall_ms.push(times.wall_ms);
                    batch_gpu_ms.push(gpu);
                    for &(tx, ty, slot) in &entries {
                        cache.commit_gpu(PageKey::new(0, tx, ty), slot)?;
                    }
                }
            } else {
                let mut pending = pending;
                let times = atlas.wait(&mut pending)?;
                cpu_record_ms += times.record_ms;
                cpu_submit_ms += times.submit_ms;
                fence_wait_ms += times.wait_ms;
                let gpu = times.gpu_ms.unwrap_or(0.0);
                gpu_this_frame += gpu;
                batch_wall_ms.push(times.wall_ms);
                batch_gpu_ms.push(gpu);
                let per_tile = gpu / batch.len() as f64;
                for _ in 0..batch.len() {
                    tile_decode_ms.push(per_tile);
                }
                for &(tx, ty, slot) in &batch {
                    cache.commit_gpu(PageKey::new(0, tx, ty), slot)?;
                }
            }
            if pipelined {
                // The submit itself is the frame's CPU cost; its wait lands in
                // the next frame's step 1.
                cpu_record_ms += times.record_ms;
                cpu_submit_ms += times.submit_ms;
            }
        }

        submit_series.push(submit_start.elapsed().as_secs_f64() * 1e3);
        frame_ms.push(frame_start.elapsed().as_secs_f64() * 1e3);
        frame_gpu_ms.push(gpu_this_frame);
        misses_per_frame.push(frame_misses);
        if frame_misses == 0 && first_clean.is_none() && in_flight.is_empty() {
            first_clean = Some(frame);
        }
    }
    // Drain the pipeline so the atlas holds the last batch's pages.
    for (mut pending, entries) in in_flight.drain(..) {
        let times = atlas.wait(&mut pending)?;
        cpu_record_ms += times.record_ms;
        cpu_submit_ms += times.submit_ms;
        fence_wait_ms += times.wait_ms;
        let gpu = times.gpu_ms.unwrap_or(0.0);
        batch_wall_ms.push(times.wall_ms);
        batch_gpu_ms.push(gpu);
        for &(tx, ty, slot) in &entries {
            cache.commit_gpu(PageKey::new(0, tx, ty), slot)?;
        }
    }
    let total_wall_ms = wall_start.elapsed().as_secs_f64() * 1e3;

    // One page back from the atlas, compared against a host decode of the same
    // tile. Outside the frame loop, only with --verify.
    if args.verify {
        if let Some(slot) = (0..cache.slot_count()).find(|&s| cache.key_at(s).is_some()) {
            let key = cache.key_at(slot).expect("found a resident slot");
            let from_atlas = atlas.read_page(slot)?;
            let from_dispatch = job.decode_tile(key.x, key.y, spec)?;
            let diff = from_atlas
                .iter()
                .zip(&from_dispatch)
                .filter(|(a, b)| a != b)
                .count();
            *atlas_check = Some(format!(
                "slot {slot} page ({},{}) read back from the GPU atlas is {} bytes, {} of them differ from a fresh dispatch_tile+readback (0 = identical)",
                key.x,
                key.y,
                from_atlas.len(),
                diff
            ));
        }
    }

    let stats_cache = cache.stats();
    Ok(Run {
        cache_mib,
        slots: cache.slot_count(),
        mode: if pipelined { "atlas+pipe" } else { "atlas" },
        miss_budget: args.miss_budget,
        frames: args.frames,
        requests,
        hits: stats_cache.hits,
        misses: stats_cache.misses,
        hit_rate: stats_cache.hit_rate(),
        evictions: stats_cache.evictions,
        decodes: stats_cache.decodes,
        deferred,
        batches,
        first_clean_frame: first_clean,
        resident_pages: cache.resident_pages(),
        resident_bytes: cache.resident_bytes(),
        atlas_bytes: atlas.total_bytes() as usize,
        tile_decode_ms: stats(&tile_decode_ms),
        tile_dispatch_ms: stats(&batch_wall_ms),
        tile_readback_ms: (0.0, 0.0, 0.0, 0.0, 0.0),
        cpu_record_ms,
        cpu_submit_ms,
        fence_wait_ms,
        collect_ms: stats(&collect_series),
        plan_ms: stats(&plan_series),
        submit_ms: stats(&submit_series),
        total_decode_ms: batch_gpu_ms.iter().sum(),
        total_dispatch_ms: batch_wall_ms.iter().sum(),
        frame_ms: stats(&frame_ms),
        frame_gpu_ms: Some(stats(&frame_gpu_ms)),
        frame_ms_series: frame_ms,
        frame_gpu_series: frame_gpu_ms,
        misses_per_frame_max: misses_per_frame.iter().copied().max().unwrap_or(0),
        misses_per_frame_avg: misses_per_frame.iter().sum::<u64>() as f64 / args.frames as f64,
        total_wall_ms,
    })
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
