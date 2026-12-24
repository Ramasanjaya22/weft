//! `weft` — decode, probe, bench and verify neural-compressed texture sets.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

mod bakeoff;
mod bc4;
mod bundle;
mod coarsen;
mod codec;
mod conformance;
mod container_cmd;
mod corpus;
mod dds;
mod godot;
mod lossless;
mod normal_plane;
mod pack;
mod rd;
mod timing;
mod tsnc_bench;
mod tsnc_quality;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use timing::RunTimes;
use weft::bc6::Bc6File;
use weft::latent::{decode_tile_cpu, CpuMode, LatentSet};
use weft::material::{uncompressed_channels, CHANNELS, CHANNEL_COUNT};
use weft::mlp::{Mlp, MlpF16};
use weft::texbin::TexBin;
use weft_vk::{Backend, DecodePath, GpuDecoder, OutputDtype, PackFormat, PackedJob};

#[derive(Parser)]
#[command(
    name = "weft",
    version,
    about = "weft — neural texture compression (TSNC-compatible base, NP03 normal plane, .weft container) with Vulkan compute."
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print device, extensions and the cooperative-matrix property table.
    Probe,
    /// Print the parsed MLP header/dimensions and a checksum.
    MlpInfo(MlpInfoArgs),
    /// Decode latents + MLP into material channels (PPM/PFM/EXR).
    Decode(DecodeArgs),
    /// Size and quality against the uncompressed and BC6H baselines.
    Compare(CompareArgs),
    /// Decode throughput for scalar and cooperative-matrix paths.
    Bench(BenchArgs),
    /// CPU f32, CPU f16 emulation and GPU cross-checks on a real tile.
    Verify(VerifyArgs),
    /// One table: every representation of the same material, measured here.
    Bakeoff(bakeoff::BakeoffArgs),
    /// Sample-time decode of a `.tsnc` bundle: GPU time and VRAM bytes.
    TsncBench(tsnc_bench::TsncBenchArgs),
    /// PSNR of a `.tsnc` decode against its source textures.
    TsncQuality(tsnc_quality::TsncQualityArgs),
    /// Rate-distortion points of `.tsnc` bundles and BC layouts on a corpus material, and BD-rate
    Rd(rd::RdArgs),
    /// Prototype direct normal plane (BC5, angular-optimised).
    NormalPlane(normal_plane::NormalPlaneArgs),
    /// Pack, inspect and unpack `.weft` containers: one file with a `.tsnc`, its sidecars and an NP03 normal plane.
    Container(container_cmd::ContainerArgs),
    /// Pack a `.weft` or `.tsnc` losslessly into a `.weftp`: split-stream BC1 btrans + zstd, verified on unpack.
    Pack(pack::PackArgs),
    /// Unpack a `.weftp` back to the exact original `.weft` or `.tsnc` bytes (SHA-256 checked).
    Unpack(pack::UnpackArgs),
    /// Lossy RDO of the BC1 latent selectors: coarsen blocks to endpoint-only coding under an error bound.
    SelCoarsen(coarsen::SelCoarsenArgs),
    /// Import a folder of material maps (any resolution) into one `.tsncx` on the GPU.
    Import(codec::ImportArgs),
    /// Write the decoded-network inputs for the Godot slice as one flat `RLGK` cache file.
    GodotExport(godot::GodotExportArgs),
    /// Decode a `.tsncx` to engine-native DDS caches (BC1 base/arm, BC5 normal, BC4 displacement).
    DdsCache(dds::DdsCacheArgs),
    /// Generate or check the versioned conformance test vector.
    Conformance(conformance::ConformanceArgs),
    /// Train a `.tsnc` bundle from material textures on the GPU.
    Compress(codec::CompressArgs),
    /// Decode a `.tsnc` bundle to PNGs (CPU reference decode).
    Decompress(codec::DecompressArgs),
    /// Pinned real-material corpus: BC1/BC4 quality, zstd -19 split and lossless mode.
    Corpus(corpus::CorpusArgs),
}

#[derive(Args, Clone)]
struct Common {
    /// Model set index (typo-free: 0 is the only shipped set).
    #[arg(long, default_value_t = 0)]
    set: u32,
    /// Data root (contains models/michel). Defaults to $WEFT_DATA or ./data.
    #[arg(long)]
    data: Option<PathBuf>,
}

#[derive(ValueEnum, Clone, Copy, Debug, Default)]
enum PathArg {
    #[default]
    Auto,
    Scalar,
    Coopmat,
}

impl From<PathArg> for Backend {
    fn from(v: PathArg) -> Self {
        match v {
            PathArg::Auto => Backend::Auto,
            PathArg::Scalar => Backend::Scalar,
            PathArg::Coopmat => Backend::CoopMat,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, Default)]
enum OutputDtypeArg {
    F32,
    F16,
    #[default]
    Unorm8,
}

impl From<OutputDtypeArg> for OutputDtype {
    fn from(v: OutputDtypeArg) -> Self {
        match v {
            OutputDtypeArg::F32 => OutputDtype::F32,
            OutputDtypeArg::F16 => OutputDtype::F16,
            OutputDtypeArg::Unorm8 => OutputDtype::Unorm8,
        }
    }
}

#[derive(Args)]
struct MlpInfoArgs {
    #[command(flatten)]
    common: Common,
}

#[derive(Args)]
struct DecodeArgs {
    #[command(flatten)]
    common: Common,
    /// Latent mip to sample (0 = full resolution).
    #[arg(long, default_value_t = 0)]
    mip: u32,
    /// Output width; defaults to the latent mip width.
    #[arg(long)]
    width: Option<u32>,
    /// Output height; defaults to the latent mip height.
    #[arg(long)]
    height: Option<u32>,
    /// Output file. `.ppm`, `.pfm` or `.exr` sets the format.
    #[arg(long, short)]
    out: PathBuf,
    /// Override the format (ppm|pfm|exr).
    #[arg(long)]
    format: Option<String>,
    /// Three material channel indices to write, e.g. 1,2,3 for base colour.
    #[arg(long, default_value = "1,2,3")]
    channels: String,
    /// Backend (auto|scalar|coopmat).
    #[arg(long, value_enum, default_value_t = PathArg::Auto)]
    path: PathArg,
    /// Rows decoded per dispatch.
    #[arg(long, default_value_t = 128)]
    band: u32,
    /// GPU output dtype (f32|f16|unorm8). unorm8 is the default: 218 MB of
    /// writes for the 4096^2 set instead of 872 MB as f32.
    #[arg(long, value_enum, default_value_t = OutputDtypeArg::Unorm8)]
    out_dtype: OutputDtypeArg,
    /// Decode RUNS times and print GPU and CPU stage times.
    #[arg(
        long,
        value_name = "RUNS",
        num_args = 0..=1,
        default_missing_value = "5",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    timing: Option<u32>,
}

#[derive(Args)]
struct CompareArgs {
    #[command(flatten)]
    common: Common,
    #[arg(long, default_value_t = 0)]
    mip: u32,
    #[arg(long, value_enum, default_value_t = PathArg::Auto)]
    path: PathArg,
    /// Rows per compare band.
    #[arg(long, default_value_t = 128)]
    band: u32,
    /// Skip the extra BC6H-quality pass (bytes are still reported).
    #[arg(long)]
    no_bc6_quality: bool,
}

#[derive(Args)]
struct BenchArgs {
    #[command(flatten)]
    common: Common,
    #[arg(long, default_value_t = 0)]
    mip: u32,
    #[arg(long, default_value_t = 4096)]
    width: u32,
    #[arg(long, default_value_t = 4096)]
    height: u32,
    #[arg(long, default_value_t = 10)]
    iterations: u32,
    /// auto measures both available paths; scalar/coopmat measure one.
    #[arg(long, value_enum, default_value_t = PathArg::Auto)]
    path: PathArg,
}

#[derive(Args)]
struct VerifyArgs {
    #[command(flatten)]
    common: Common,
    #[arg(long, default_value_t = 0)]
    mip: u32,
    #[arg(long, default_value_t = 2048)]
    x: u32,
    #[arg(long, default_value_t = 2048)]
    y: u32,
    #[arg(long, default_value_t = 128)]
    tile: u32,
    #[arg(long, value_enum, default_value_t = PathArg::Auto)]
    path: PathArg,
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Probe => probe(),
        Cmd::MlpInfo(a) => mlp_info(a),
        Cmd::Decode(a) => decode(a),
        Cmd::Compare(a) => compare(a),
        Cmd::Bench(a) => bench(a),
        Cmd::Verify(a) => verify(a),
        Cmd::Bakeoff(a) => bakeoff::run(a),
        Cmd::TsncBench(args) => tsnc_bench::run(args),
        Cmd::TsncQuality(args) => tsnc_quality::run(args),
        Cmd::Rd(args) => rd::run(args),
        Cmd::NormalPlane(args) => normal_plane::run(args),
        Cmd::Container(args) => container_cmd::run(args),
        Cmd::Pack(args) => pack::run_pack(args),
        Cmd::Unpack(args) => pack::run_unpack(args),
        Cmd::SelCoarsen(args) => coarsen::run(args),
        Cmd::Import(args) => codec::run_import(args),
        Cmd::GodotExport(args) => godot::run(args),
        Cmd::DdsCache(args) => dds::run(args),
        Cmd::Conformance(args) => conformance::run(args),
        Cmd::Compress(args) => codec::run_compress(args),
        Cmd::Decompress(args) => codec::run_decompress(args),
        Cmd::Corpus(args) => corpus::run(args),
    }
}

fn data_root(common: &Common) -> PathBuf {
    common.data.clone().unwrap_or_else(weft::data::data_dir)
}

fn michel_dir(common: &Common) -> PathBuf {
    data_root(common).join("models/michel")
}

fn load_set(common: &Common) -> Result<(LatentSet, Mlp, PathBuf)> {
    let dir = michel_dir(common).join("bc1_mip");
    if !dir.is_dir() {
        bail!(
            "reference data not found at {} (run tools/fetch-data.sh or set --data/$WEFT_DATA)",
            dir.display()
        );
    }
    let mlp_path = dir.join(format!("mlp_{}.bin", common.set));
    let (latents, mlp) = LatentSet::open_with_mlp(&dir, common.set)
        .with_context(|| format!("loading latent set {} from {}", common.set, dir.display()))?;
    Ok((latents, mlp, mlp_path))
}

fn probe() -> Result<()> {
    let info = weft_vk::query().context("querying Vulkan devices")?;
    println!("device        : {}", info.device_name);
    println!("type          : {}", info.device_type);
    println!("api           : {}", info.api_version);
    println!("driver        : {}", info.driver_version);
    println!("queue family  : {}", info.queue_family);
    println!("subgroup size : {}", info.subgroup_size);
    println!("push constants: {} bytes", info.max_push_constants);
    println!("max SSBO range: {} bytes", info.max_storage_buffer_range);
    println!(
        "features      : shaderFloat16={} storageBuffer16BitAccess={} cooperativeMatrix={}",
        info.shader_float16, info.storage_buffer_16_bit, info.coop_feature
    );
    println!("extensions    : {}", info.extensions.len());
    for e in &info.extensions {
        if e.contains("cooperative")
            || e.contains("float16")
            || e.contains("16bit")
            || e.contains("shader_float")
        {
            println!("  * {e}");
        }
    }
    println!();
    println!(
        "cooperative matrix configurations ({}):",
        info.coop_props.len()
    );
    println!(
        "  {:>3} {:>3} {:>3}  {:<10} {:<10} {:<10} {:<10} {:>3} {:<10} {}",
        "M", "N", "K", "A", "B", "C", "Result", "Sat", "Scope", "Stages"
    );
    for p in &info.coop_props {
        println!(
            "  {:>3} {:>3} {:>3}  {:<10?} {:<10?} {:<10?} {:<10?} {:>3} {:<10?} {:?}",
            p.m, p.n, p.k, p.a, p.b, p.c, p.result, p.saturating, p.scope, p.stages
        );
    }
    println!();
    println!("selected      : {:?}", info.selected);
    println!("reason        : {}", info.selected_reason());
    Ok(())
}

fn mlp_info(args: MlpInfoArgs) -> Result<()> {
    let (latents, _mlp, mlp_path) = load_set(&args.common)?;
    let bytes = std::fs::read(&mlp_path)?;
    let raw = Mlp::parse(&bytes)?;
    println!("file          : {}", mlp_path.display());
    println!("size          : {} bytes", bytes.len());
    println!("nbMlp         : {}", raw.header.nb_mlp);
    println!("finalChannel  : {}", raw.header.final_channel_count);
    println!("finalBlockW   : {}", raw.header.final_block_width);
    println!(
        "layer dims    : {} -> {} -> {} -> {}",
        raw.layers[0].in_dim, raw.layers[0].out_dim, raw.layers[1].out_dim, raw.layers[2].out_dim
    );
    println!("raw (w,h)     : {:?}", raw.header.layer_dims);
    println!("checksum      : 0x{:016x}", raw.checksum());
    let mut aligned = raw.clone();
    aligned.align();
    println!(
        "padded dims   : {} -> {} -> {} -> {} (finalChannelCount {})",
        aligned.layers[0].in_dim,
        aligned.layers[0].out_dim,
        aligned.layers[1].out_dim,
        aligned.layers[2].out_dim,
        aligned.final_channel_count()
    );
    println!(
        "padding zero  : rows13..16={} lastCols={} lastBiases={}",
        aligned.layers[0].weights[13 * 64..]
            .iter()
            .all(|v| *v == 0.0),
        aligned.layers[2]
            .weights
            .chunks_exact(16)
            .all(|r| r[13..].iter().all(|v| *v == 0.0)),
        aligned.layers[2].bias[13..].iter().all(|v| *v == 0.0)
    );
    println!(
        "latent set    : 4 textures, base {}x{}, mip0 payload {} B",
        latents.base_width,
        latents.base_height,
        latents.textures[0].mip(0)?.len
    );
    Ok(())
}

fn parse_channels(s: &str) -> Result<[usize; 3]> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        bail!("--channels expects three comma-separated indices");
    }
    let mut out = [0usize; 3];
    for (i, p) in parts.iter().enumerate() {
        let v: usize = p.trim().parse().context("channel index")?;
        if v >= CHANNEL_COUNT {
            bail!("channel {v} out of range (0..{})", CHANNEL_COUNT);
        }
        out[i] = v;
    }
    Ok(out)
}

enum ImageFormat {
    Ppm,
    Pfm,
    Exr,
}

fn image_format(explicit: Option<&str>, path: &Path) -> Result<ImageFormat> {
    let name = explicit
        .map(|s| s.to_string())
        .or_else(|| {
            path.extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
        })
        .unwrap_or_default();
    match name.as_str() {
        "ppm" | "pnm" => Ok(ImageFormat::Ppm),
        "pfm" => Ok(ImageFormat::Pfm),
        "exr" => Ok(ImageFormat::Exr),
        other => bail!("unknown output format '{other}' (ppm|pfm|exr)"),
    }
}

fn decode(args: DecodeArgs) -> Result<()> {
    let (latents, mlp, _) = load_set(&args.common)?;
    let mip = latents.textures[0].mip(args.mip)?;
    let full_w = args.width.unwrap_or(mip.width);
    let full_h = args.height.unwrap_or(mip.height);
    if full_w == 0 || full_h == 0 {
        bail!("zero output size");
    }
    let channels = parse_channels(&args.channels)?;
    let format = image_format(args.format.as_deref(), &args.out)?;
    let band = args.band.max(1).min(full_h);
    // The 32x32 kernel needs block-aligned regions and latent planes no larger
    // than the output. A downscaled decode falls back to the legacy kernel,
    // which only writes f32.
    let new_path_ok =
        full_w % 32 == 0 && full_h % 32 == 0 && mip.width <= full_w && mip.height <= full_h;
    let requested_dtype = OutputDtype::from(args.out_dtype);
    let out_dtype = if requested_dtype != OutputDtype::F32 && !new_path_ok {
        OutputDtype::F32
    } else {
        requested_dtype
    };
    let gpu = GpuDecoder::new().context("creating Vulkan decoder")?;
    let (path, reason) = gpu.chosen(args.path.into())?;
    println!(
        "decode {}x{} mip {} on {} -> {} ({}, out {}, {})",
        full_w,
        full_h,
        args.mip,
        gpu.info.device_name,
        args.out.display(),
        path,
        out_dtype.label(),
        reason
    );

    let (pack, flip_rows) = match format {
        ImageFormat::Ppm => (PackFormat::Unorm8, false),
        // PFM rows are stored bottom-up.
        ImageFormat::Pfm => (PackFormat::F32, true),
        ImageFormat::Exr => (PackFormat::F32, false),
    };
    // Pixel data in the output file's layout; the GPU writes it that way.
    let mut pixels = vec![0u8; full_w as usize * full_h as usize * pack.bytes_per_pixel()];
    let prepare = |y: u32, rows: u32| {
        gpu.prepare_with_output(
            &latents,
            &mlp,
            args.mip,
            full_w,
            rows,
            0,
            y,
            full_w,
            full_h,
            args.path.into(),
            out_dtype,
        )?
        .packed(channels.map(|c| c as u32), pack, flip_rows)
    };
    let mut runs = Vec::new();
    match args.timing {
        None => decode_bands(prepare, full_h, band, flip_rows, &mut pixels, None)?,
        Some(count) => {
            for _ in 0..count {
                let mut times = RunTimes::default();
                let start = Instant::now();
                decode_bands(
                    prepare,
                    full_h,
                    band,
                    flip_rows,
                    &mut pixels,
                    Some(&mut times),
                )?;
                times.total = start.elapsed();
                runs.push(times);
            }
        }
    }

    match format {
        ImageFormat::Ppm => write_ppm(&args.out, full_w, full_h, &pixels)?,
        ImageFormat::Pfm => write_pfm(&args.out, full_w, full_h, &pixels)?,
        ImageFormat::Exr => write_exr(&args.out, full_w, full_h, &pixels)?,
    }
    println!("wrote {}", args.out.display());
    println!(
        "channels: {}",
        channels
            .iter()
            .map(|&c| CHANNELS[c].name)
            .collect::<Vec<_>>()
            .join(", ")
    );
    if !runs.is_empty() {
        let header = timing::Header {
            width: full_w,
            height: full_h,
            band,
            timestamp_valid_bits: gpu.timestamp_valid_bits(),
            timestamp_period_ns: gpu.info.timestamp_period,
        };
        print!("{}", timing::render(&runs, &header));
    }
    Ok(())
}

/// Decode `full_h` rows in bands of `band` rows, one dispatch per band, into
/// `pixels`. With `times`, each band is added to it.
fn decode_bands<'a>(
    prepare: impl Fn(u32, u32) -> weft_vk::Result<PackedJob<'a>>,
    full_h: u32,
    band: u32,
    flip_rows: bool,
    pixels: &mut [u8],
    mut times: Option<&mut RunTimes>,
) -> Result<()> {
    let row_bytes = pixels.len() / full_h as usize;
    let mut y = 0u32;
    let mut job: Option<PackedJob<'a>> = None;
    while y < full_h {
        let rows = (full_h - y).min(band);
        let start = Instant::now();
        // Only a shorter last band needs a second job.
        if job.as_ref().is_none_or(|j| j.rows() != rows) {
            job = Some(prepare(y, rows)?);
        }
        let job = job.as_mut().expect("prepared above");
        job.set_origin_y(y);
        let setup = start.elapsed();
        let top = if flip_rows { full_h - y - rows } else { y } as usize;
        let out = &mut pixels[top * row_bytes..(top + rows as usize) * row_bytes];
        let stages = job.run(out)?;
        if let Some(times) = times.as_deref_mut() {
            times.add_band(setup, &job.kernel(), &stages);
        }
        y += rows;
    }
    Ok(())
}

fn write_netpbm(path: &Path, header: String, pixels: &[u8]) -> Result<()> {
    let write = || -> std::io::Result<()> {
        let mut file = std::fs::File::create(path)?;
        file.write_all(header.as_bytes())?;
        file.write_all(pixels)
    };
    write().with_context(|| format!("writing {}", path.display()))
}

fn write_ppm(path: &Path, w: u32, h: u32, rgb: &[u8]) -> Result<()> {
    write_netpbm(path, format!("P6\n{w} {h}\n255\n"), rgb)
}

/// `rgb` is little-endian f32, rows already bottom-up.
fn write_pfm(path: &Path, w: u32, h: u32, rgb: &[u8]) -> Result<()> {
    write_netpbm(path, format!("PF\n{w} {h}\n-1.0\n"), rgb)
}

fn write_exr(path: &Path, w: u32, h: u32, rgb: &[u8]) -> Result<()> {
    exr::prelude::write_rgba_file(path, w as usize, h as usize, |x, y| {
        let i = (y * w as usize + x) * 12;
        let channel = |c: usize| {
            let at = i + c * 4;
            f32::from_le_bytes([rgb[at], rgb[at + 1], rgb[at + 2], rgb[at + 3]])
        };
        (channel(0), channel(1), channel(2), 1.0f32)
    })
    .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

#[derive(Default)]
struct Quality {
    sse: [f64; CHANNEL_COUNT],
    max: [f32; CHANNEL_COUNT],
    n: u64,
}

impl Quality {
    fn add(&mut self, estimate: [f32; CHANNEL_COUNT], reference: [f32; CHANNEL_COUNT]) {
        for c in 0..CHANNEL_COUNT {
            let e = estimate[c] - reference[c];
            self.sse[c] += f64::from(e) * f64::from(e);
            self.max[c] = self.max[c].max(e.abs());
        }
        self.n += 1;
    }

    fn psnr(&self, c: usize) -> f64 {
        let mse = self.sse[c] / self.n as f64;
        if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (1.0 / mse).log10()
        }
    }

    fn overall(&self) -> (f64, f32) {
        let sse: f64 = self.sse.iter().sum();
        let n = (self.n as usize * CHANNEL_COUNT) as f64;
        let mse = sse / n;
        let psnr = if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (1.0 / mse).log10()
        };
        (psnr, self.max.iter().copied().fold(0.0, f32::max))
    }
}

fn ntc_pixel(band: &[f32], pix: usize) -> [f32; CHANNEL_COUNT] {
    let mut out = [0.0f32; CHANNEL_COUNT];
    out.copy_from_slice(&band[pix * 16..pix * 16 + CHANNEL_COUNT]);
    out
}

enum Ground {
    Uncompressed([TexBin; 5]),
    Bc6([Bc6File; 5]),
}

fn compare(args: CompareArgs) -> Result<()> {
    let (latents, mlp, mlp_path) = load_set(&args.common)?;
    let mip_info = latents.textures[0].mip(args.mip)?;
    let w = mip_info.width;
    let h = mip_info.height;
    let band = (args.band.max(4) / 4 * 4).min(h);
    let dir = michel_dir(&args.common);
    let gpu = GpuDecoder::new().context("creating Vulkan decoder")?;
    let (path, reason) = gpu.chosen(args.path.into())?;

    // Sizes.
    let ntc_bytes: u64 = (0..4).map(|i| latents.textures[i].file_len).sum::<u64>()
        + std::fs::metadata(&mlp_path)?.len();
    let bc6_files: Vec<PathBuf> = (0..5)
        .map(|i| dir.join(format!("bc6/tex{i}.bc6")))
        .collect();
    let bc6_bytes: u64 = bc6_files
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();
    let unc_files: Vec<PathBuf> = (0..5)
        .map(|i| dir.join(format!("uncompressed/tex{i}.tex_bin")))
        .collect();
    let unc_bytes: u64 = unc_files
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();

    println!("device      : {} ({path}: {reason})", gpu.info.device_name);
    println!("set         : michel, {}x{} mip {}", w, h, args.mip);
    println!();
    println!("bytes (whole material set, all mips + mlp):");
    println!("  {:<28} {:>12} {:>8}", "representation", "bytes", "ratio");
    let ratio = |b: u64| {
        if unc_bytes > 0 {
            unc_bytes as f64 / b as f64
        } else {
            f64::NAN
        }
    };
    if unc_bytes > 0 {
        println!(
            "  {:<28} {:>12} {:>8.3}",
            "uncompressed RGBA8", unc_bytes, 1.0
        );
    }
    println!(
        "  {:<28} {:>12} {:>8.3}",
        "BC6H (5 textures)",
        bc6_bytes,
        ratio(bc6_bytes)
    );
    println!(
        "  {:<28} {:>12} {:>8.3}",
        "NTC (4 BC1 + mlp)",
        ntc_bytes,
        ratio(ntc_bytes)
    );
    println!();

    // Ground truth: uncompressed if the layout closes, else decoded BC6H.
    let mut uncompressed_ground = None;
    let mut unc_error = None;
    match unc_files
        .iter()
        .map(TexBin::open)
        .collect::<std::result::Result<Vec<_>, _>>()
    {
        Ok(v) if v.len() == 5 => {
            let arr: [TexBin; 5] = v.try_into().expect("5");
            uncompressed_ground = Some(arr);
        }
        Ok(_) => unc_error = Some("unexpected texture count".to_string()),
        Err(e) => unc_error = Some(e.to_string()),
    }
    let ground = if let Some(g) = uncompressed_ground {
        Ground::Uncompressed(g)
    } else {
        let bc6 = bc6_files
            .iter()
            .map(Bc6File::open)
            .collect::<std::result::Result<Vec<_>, _>>();
        match bc6 {
            Ok(v) if v.len() == 5 => {
                if let Some(e) = &unc_error {
                    println!(
                        "warning: uncompressed parse failed ({e}); falling back to decoded BC6H as the baseline (weaker)"
                    );
                }
                Ground::Bc6(v.try_into().expect("5"))
            }
            _ => bail!("no usable ground truth: uncompressed and BC6H both failed"),
        }
    };
    let weak_baseline = matches!(ground, Ground::Bc6(_));

    let mut ntc_quality = Quality::default();
    let mut bc6_quality = Quality::default();
    let bc6_quality_files: Option<[Bc6File; 5]> = if !weak_baseline && !args.no_bc6_quality {
        let v = bc6_files
            .iter()
            .map(Bc6File::open)
            .collect::<std::result::Result<Vec<_>, _>>();
        match v {
            Ok(v) if v.len() == 5 => Some(v.try_into().expect("5")),
            _ => None,
        }
    } else {
        None
    };

    let mut y = 0u32;
    while y < h {
        let rows = (h - y).min(band);
        let job = gpu.prepare(
            &latents,
            &mlp,
            args.mip,
            w,
            rows,
            0,
            y,
            w,
            h,
            args.path.into(),
        )?;
        let out = job.run()?;
        match &ground {
            Ground::Uncompressed(tex) => {
                let mut band_rows: [Vec<u8>; 5] =
                    [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for i in 0..5 {
                    band_rows[i] = tex[i].read_rows(args.mip, y, rows)?;
                }
                // NTC vs the uncompressed material set.
                for row in 0..rows {
                    for x in 0..w {
                        let pix = (row * w + x) as usize;
                        let est = ntc_pixel(&out, pix);
                        let reference =
                            uncompressed_channels(&band_rows, w as usize, x as usize, row as usize);
                        ntc_quality.add(est, reference);
                    }
                }
                // The BC6H baseline, decoded from its own blocks.
                if let Some(bc6) = &bc6_quality_files {
                    let mut dec: [Vec<f32>; 5] =
                        [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                    for i in 0..5 {
                        dec[i] = bc6[i].decode_block_rows_rgba_f32(args.mip, y / 4, rows / 4)?;
                    }
                    for row in 0..rows {
                        for x in 0..w {
                            let est = bc6_channels(&dec, w as usize, row as usize, x as usize);
                            let reference = uncompressed_channels(
                                &band_rows,
                                w as usize,
                                x as usize,
                                row as usize,
                            );
                            bc6_quality.add(est, reference);
                        }
                    }
                }
            }
            Ground::Bc6(bc6) => {
                let mut dec: [Vec<f32>; 5] =
                    [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for i in 0..5 {
                    dec[i] = bc6[i].decode_block_rows_rgba_f32(args.mip, y / 4, rows / 4)?;
                }
                for row in 0..rows {
                    for x in 0..w {
                        let pix = (row * w + x) as usize;
                        let est = ntc_pixel(&out, pix);
                        let reference = bc6_channels(&dec, w as usize, row as usize, x as usize);
                        ntc_quality.add(est, reference);
                    }
                }
            }
        }
        y += rows;
    }

    let base_label = if weak_baseline {
        "decoded BC6H (weaker baseline: uncompressed unavailable)"
    } else {
        "uncompressed RGBA8"
    };
    let (ntc_psnr, ntc_max) = ntc_quality.overall();
    println!("quality vs {base_label}:");
    println!(
        "  {:<14} {:>9} {:>10}",
        "representation", "PSNR dB", "max abs"
    );
    println!("  {:<14} {:>9.3} {:>10.6}", "NTC", ntc_psnr, ntc_max);
    if !weak_baseline && !args.no_bc6_quality {
        let (p, m) = bc6_quality.overall();
        println!("  {:<14} {:>9.3} {:>10.6}", "BC6H", p, m);
    }
    println!();
    println!(
        "  {:<14} {:>9} {:>9} {:>10}",
        "channel", "NTC dB", "BC6H dB", "NTC max"
    );
    for c in 0..CHANNEL_COUNT {
        let bc6 = if !weak_baseline && !args.no_bc6_quality {
            format!("{:>9.3}", bc6_quality.psnr(c))
        } else {
            format!("{:>9}", "-")
        };
        println!(
            "  {:<14} {:>9.3} {} {:>10.6}",
            CHANNELS[c].name,
            ntc_quality.psnr(c),
            bc6,
            ntc_quality.max[c]
        );
    }
    Ok(())
}

fn bc6_channels(dec: &[Vec<f32>; 5], width: usize, row: usize, x: usize) -> [f32; CHANNEL_COUNT] {
    let mut out = [0.0f32; CHANNEL_COUNT];
    for (i, ch) in CHANNELS.iter().enumerate() {
        let idx = ((row * width + x) * 4) + ch.component;
        out[i] = dec[ch.texture][idx];
    }
    out
}

fn bench(args: BenchArgs) -> Result<()> {
    let (latents, mlp, mlp_path) = load_set(&args.common)?;
    let gpu = GpuDecoder::new().context("creating Vulkan decoder")?;
    let (auto_path, auto_reason) = gpu.chosen(Backend::Auto)?;
    println!("device        : {}", gpu.info.device_name);
    println!("auto selection: {auto_path} ({auto_reason})");
    println!(
        "output        : {}x{} x 16 channels; mip {}",
        args.width, args.height, args.mip
    );
    let latent_bytes: u64 = (0..4)
        .map(|i| {
            latents.textures[i]
                .mip(args.mip)
                .map(|m| m.len)
                .unwrap_or(0)
        })
        .sum::<u64>()
        + std::fs::metadata(&mlp_path)?.len();
    let pixels = f64::from(args.width) * f64::from(args.height);
    // 13->64->64->13 padded to 16/64/64/16: 16*64 + 64*64 + 64*16 MACs.
    let flops = 2.0 * 6144.0 * pixels;

    let rows: Vec<(Backend, OutputDtype)> = match args.path {
        PathArg::Auto => vec![
            (Backend::Scalar, OutputDtype::F32),
            (Backend::CoopMatLegacy, OutputDtype::F32),
            (Backend::CoopMatWide, OutputDtype::F32),
            (Backend::CoopMat, OutputDtype::F32),
            (Backend::CoopMat, OutputDtype::F16),
            (Backend::CoopMat, OutputDtype::Unorm8),
        ],
        PathArg::Scalar => vec![(Backend::Scalar, OutputDtype::F32)],
        PathArg::Coopmat => vec![
            (Backend::CoopMatLegacy, OutputDtype::F32),
            (Backend::CoopMatWide, OutputDtype::F32),
            (Backend::CoopMat, OutputDtype::F32),
            (Backend::CoopMat, OutputDtype::F16),
            (Backend::CoopMat, OutputDtype::Unorm8),
        ],
    };

    println!();
    println!(
        "  {:<11} {:<7} {:>9} {:>9} {:>9} {:>9} {:>10}",
        "path", "out", "gpu ms", "wall ms", "TFLOP/s", "1080p ms", "latent MiB/s"
    );
    let mut coop32_f32 = None;
    let mut coop32_wide_f32 = None;
    let mut coop16_f32 = None;
    let mut scalar_f32 = None;
    for (backend, dtype) in rows {
        match gpu.prepare_with_output(
            &latents,
            &mlp,
            args.mip,
            args.width,
            args.height,
            0,
            0,
            args.width,
            args.height,
            backend,
            dtype,
        ) {
            Ok(job) => {
                let label = job.path.to_string();
                let b = job.bench(args.iterations)?;
                let ms = match b.gpu_ns {
                    Some(ns) => ns as f64 / 1e6 / f64::from(args.iterations),
                    None => b.wall_seconds * 1000.0 / f64::from(args.iterations),
                };
                let wall_ms = b.wall_seconds * 1000.0 / f64::from(args.iterations);
                let frame_ms = ms * (1920.0 * 1080.0) / pixels;
                let tflops = flops / 1e12 / (ms / 1000.0);
                let latent_s = latent_bytes as f64 / (ms / 1000.0) / 1048576.0;
                println!(
                    "  {:<11} {:<7} {:>9.3} {:>9.3} {:>9.2} {:>9.3} {:>10.1}",
                    label,
                    dtype.label(),
                    ms,
                    wall_ms,
                    tflops,
                    frame_ms,
                    latent_s
                );
                if dtype == OutputDtype::F32 {
                    match backend {
                        Backend::CoopMat => coop32_f32 = Some(ms),
                        Backend::CoopMatWide => coop32_wide_f32 = Some(ms),
                        Backend::CoopMatLegacy => coop16_f32 = Some(ms),
                        Backend::Scalar => scalar_f32 = Some(ms),
                        Backend::Auto => {}
                    }
                }
            }
            Err(e) => println!(
                "  {:<11} {:<7} unavailable: {e}",
                format!("{backend:?}").to_lowercase(),
                dtype.label()
            ),
        }
    }
    if let (Some(c), Some(s)) = (coop32_f32, scalar_f32) {
        if c > 0.0 {
            println!();
            println!("coopmat32 speedup over scalar: {:.2}x", s / c);
        }
    }
    if let (Some(new), Some(old)) = (coop32_f32, coop16_f32) {
        if new > 0.0 {
            println!("coopmat32 speedup over coopmat16: {:.2}x", old / new);
        }
    }
    if let (Some(new), Some(wide)) = (coop32_f32, coop32_wide_f32) {
        if new > 0.0 {
            println!("coopmat32 speedup over wide: {:.2}x", wide / new);
        }
    }
    Ok(())
}

fn verify(args: VerifyArgs) -> Result<()> {
    let (latents, mlp, _) = load_set(&args.common)?;
    let f16_mlp = mlp.to_f16();
    let gpu = GpuDecoder::new().context("creating Vulkan decoder")?;
    let m0 = latents.textures[0].mip(args.mip)?;
    let tile = args.tile.max(1);
    if args.x + tile > m0.width || args.y + tile > m0.height {
        bail!(
            "tile {}x{} at ({},{}) exceeds {}x{}",
            tile,
            tile,
            args.x,
            args.y,
            m0.width,
            m0.height
        );
    }

    let mut cases = vec![("requested", args.mip, args.x, args.y, tile)];
    // A tile that straddles the 32x32 workgroup border in both axes.
    let sx = (m0.width / 2).saturating_sub(16);
    let sy = (m0.height / 2).saturating_sub(16);
    let st = tile.min(64).min(m0.width - sx).min(m0.height - sy);
    if st > 0 {
        cases.push(("32x32 border straddle", args.mip, sx, sy, st));
    }
    // A tile at a different mip, when one exists.
    let alt = if args.mip == 0 { 2 } else { 0 };
    if let Ok(mi) = latents.textures[0].mip(alt) {
        let t = tile.min(64).min(mi.width).min(mi.height);
        if t > 0 {
            let ax = (mi.width / 2).saturating_sub(t / 2);
            let ay = (mi.height / 2).saturating_sub(t / 2);
            cases.push((if alt == 0 { "mip 0" } else { "other mip" }, alt, ax, ay, t));
        }
    }

    let mut failures = Vec::new();
    for (tag, mip, x, y, t) in cases {
        println!("\n[{tag}]");
        failures.extend(verify_tile(&gpu, &latents, &mlp, &f16_mlp, mip, x, y, t)?);
    }
    println!();
    if failures.is_empty() {
        println!("PASS: all GPU/CPU comparisons under 1e-3 in the material domain");
        Ok(())
    } else {
        bail!("FAIL: {}", failures.join("; "));
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_tile(
    gpu: &GpuDecoder,
    latents: &LatentSet,
    mlp: &Mlp,
    f16_mlp: &MlpF16,
    mip: u32,
    x0: u32,
    y0: u32,
    tile: u32,
) -> Result<Vec<String>> {
    let mip_info = latents.textures[0].mip(mip)?;
    let (full_w, full_h) = (mip_info.width, mip_info.height);
    let mips = latents.load_mips(mip)?;
    let cpu = |mode| {
        decode_tile_cpu(
            &mips, mlp, f16_mlp, full_w, full_h, x0, y0, tile, tile, mode,
        )
    };
    let cpu_f32 = cpu(CpuMode::F32);
    let cpu_wire = cpu(CpuMode::F16WeightsF32Accum);
    let cpu_f16 = cpu(CpuMode::F16Accum);
    println!(
        "CPU tile {}x{} at ({},{}) mip {}; full {}x{}",
        tile, tile, x0, y0, mip, full_w, full_h
    );
    let (e_wire, per_wire) = max_abs(&cpu_f32, &cpu_wire, CHANNEL_COUNT);
    let (e_f16, per_f16) = max_abs(&cpu_f32, &cpu_f16, CHANNEL_COUNT);
    println!(
        "CPU f32 vs f16-weights/f32-accum : max {:.6} {:?}",
        e_wire,
        fmt_per(&per_wire)
    );
    println!(
        "CPU f32 vs f16-accum             : max {:.6} {:?}",
        e_f16,
        fmt_per(&per_f16)
    );

    let mut gpu_scalar: Option<Vec<f32>> = None;
    let mut gpu_coop: Option<Vec<f32>> = None;
    for backend in [Backend::Scalar, Backend::CoopMat, Backend::Auto] {
        match gpu.prepare(
            latents, mlp, mip, tile, tile, x0, y0, full_w, full_h, backend,
        ) {
            Ok(job) => {
                let out = job.run()?;
                match job.path {
                    DecodePath::Scalar => {
                        if gpu_scalar.is_none() {
                            gpu_scalar = Some(gpu16_to_13(&out, (tile * tile) as usize));
                        }
                    }
                    DecodePath::CoopMat => {
                        if gpu_coop.is_none() {
                            gpu_coop = Some(gpu16_to_13(&out, (tile * tile) as usize));
                        }
                    }
                    DecodePath::CoopMatLegacy | DecodePath::CoopMatWide => {}
                }
            }
            Err(e) => println!("{backend:?}: unavailable: {e}"),
        }
    }

    let mut failures = Vec::new();
    if let Some(s) = &gpu_scalar {
        let (e, per) = max_abs(&cpu_f32, s, CHANNEL_COUNT);
        println!(
            "GPU scalar vs CPU f32           : max {:.6} {:?}",
            e,
            fmt_per(&per)
        );
        if e >= 1e-3 {
            failures.push(format!("GPU scalar vs CPU f32 = {e:.6}"));
        }
        let (e, _) = max_abs(&cpu_wire, s, CHANNEL_COUNT);
        println!("GPU scalar vs CPU wire          : max {:.6}", e);
    }
    if let Some(c) = &gpu_coop {
        let (e, per) = max_abs(&cpu_f32, c, CHANNEL_COUNT);
        println!(
            "GPU coopmat vs CPU f32          : max {:.6} {:?}",
            e,
            fmt_per(&per)
        );
        if e >= 1e-3 {
            failures.push(format!("GPU coopmat vs CPU f32 = {e:.6}"));
        }
        let (e, _) = max_abs(&cpu_wire, c, CHANNEL_COUNT);
        println!("GPU coopmat vs CPU wire         : max {:.6}", e);
    }
    if let (Some(s), Some(c)) = (&gpu_scalar, &gpu_coop) {
        let (e, _) = max_abs(s, c, CHANNEL_COUNT);
        println!("GPU coopmat vs GPU scalar       : max {:.6}", e);
        if e >= 1e-3 {
            failures.push(format!("GPU coopmat vs GPU scalar = {e:.6}"));
        }
    }
    Ok(failures)
}

fn gpu16_to_13(out: &[f32], pixels: usize) -> Vec<f32> {
    let mut result = vec![0.0f32; pixels * CHANNEL_COUNT];
    for i in 0..pixels {
        result[i * CHANNEL_COUNT..(i + 1) * CHANNEL_COUNT]
            .copy_from_slice(&out[i * 16..i * 16 + CHANNEL_COUNT]);
    }
    result
}

fn max_abs(a: &[f32], b: &[f32], stride: usize) -> (f32, [f32; CHANNEL_COUNT]) {
    let mut worst = 0.0f32;
    let mut per = [0.0f32; CHANNEL_COUNT];
    let n = a.len() / stride;
    for i in 0..n {
        for c in 0..CHANNEL_COUNT {
            let e = (a[i * stride + c] - b[i * stride + c]).abs();
            worst = worst.max(e);
            per[c] = per[c].max(e);
        }
    }
    (worst, per)
}

fn fmt_per(v: &[f32; CHANNEL_COUNT]) -> String {
    v.iter()
        .map(|x| format!("{x:.4}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timing_arg(extra: &[&str]) -> Result<Option<u32>, clap::Error> {
        let argv = ["ntc", "decode", "--out", "a.ppm"].iter().chain(extra);
        match Cli::try_parse_from(argv)?.cmd {
            Cmd::Decode(a) => Ok(a.timing),
            _ => unreachable!("decode was requested"),
        }
    }

    #[test]
    fn decode_timing_flag_parsing() {
        assert_eq!(timing_arg(&[]).unwrap(), None);
        assert_eq!(timing_arg(&["--timing"]).unwrap(), Some(5));
        assert_eq!(timing_arg(&["--timing", "3"]).unwrap(), Some(3));
        assert!(timing_arg(&["--timing", "0"]).is_err());
    }
}
