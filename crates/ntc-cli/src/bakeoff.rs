//! `ntc bakeoff` — every representation of the michel material, measured in
//! one process, printed as one table.
//!
//! Bytes cover the whole material set (full mip chain). Quality is measured at
//! mip 0, 4096x4096, after the representation has actually been decoded:
//! rgbcx packs the BC1/BC4 blocks, the Vulkan decoder runs the NTC path.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Args, ValueEnum};
use ntc_core::data::data_dir;
use ntc_core::latent::LatentSet;
use ntc_core::material::{CHANNELS, CHANNEL_COUNT};
use ntc_core::mlp::Mlp;
use ntc_core::texbin::{mip_dims, TexBin};
use ntc_vk::{Backend, GpuDecoder, OutputDtype};
use rgbcx::{decode, encode_parallel, Format, Quality};

#[derive(Args)]
pub struct BakeoffArgs {
    /// Model set index (0 is the only shipped set).
    #[arg(long, default_value_t = 0)]
    set: u32,
    /// Data root (contains models/michel). Defaults to $NTC_DATA or ./data.
    #[arg(long)]
    data: Option<PathBuf>,
    /// Dispatches per NTC decode timing run.
    #[arg(long, default_value_t = 20)]
    iterations: u32,
    /// rgbcx search effort for the BC1/BC4 reference.
    #[arg(long, value_enum, default_value_t = BcQualityArg::Balanced)]
    quality: BcQualityArg,
    /// Print the generated docs/BENCH.md body instead of the console table.
    #[arg(long)]
    markdown: bool,
}

#[derive(ValueEnum, Clone, Copy, Debug, Default)]
enum BcQualityArg {
    Fast,
    #[default]
    Balanced,
    High,
}

impl From<BcQualityArg> for Quality {
    fn from(v: BcQualityArg) -> Self {
        match v {
            BcQualityArg::Fast => Quality::Fast,
            BcQualityArg::Balanced => Quality::Balanced,
            BcQualityArg::High => Quality::High,
        }
    }
}

impl BcQualityArg {
    fn label(self) -> &'static str {
        match self {
            BcQualityArg::Fast => "Fast",
            BcQualityArg::Balanced => "Balanced",
            BcQualityArg::High => "High",
        }
    }
}

/// Channels packed by the BC1/BC4 reference: one BC1 for base colour and one
/// BC4 for every remaining scalar (including all three normal components).
const BC1_CHANNELS: [usize; 3] = [1, 2, 3];
const BC4_CHANNELS: [usize; 10] = [0, 4, 5, 6, 7, 8, 9, 10, 11, 12];

struct Row {
    name: String,
    bytes: String,
    ratio: String,
    psnr: String,
    normal_p99: String,
    bbgr: String,
    encode_ms: String,
    decode_ms: String,
    vram: String,
    shader: String,
}

pub fn run(args: BakeoffArgs) -> Result<()> {
    let root = args.data.clone().unwrap_or_else(data_dir);
    let michel = root.join("models/michel");
    let unc_dir = michel.join("uncompressed");
    let bc1_dir = michel.join("bc1_mip");
    if !unc_dir.is_dir() || !bc1_dir.is_dir() {
        bail!(
            "reference data not found under {} (run tools/fetch-data.sh or set --data/$NTC_DATA)",
            michel.display()
        );
    }

    let unc: [TexBin; 5] = (0..5)
        .map(|i| TexBin::open(unc_dir.join(format!("tex{i}.tex_bin"))))
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("opening uncompressed set in {}", unc_dir.display()))?
        .try_into()
        .expect("five textures");
    let uncompressed_bytes: u64 = unc.iter().map(|t| t.element_count * 4).sum();

    let gpu = GpuDecoder::new().context("creating Vulkan decoder")?;
    let (path, reason) = gpu.chosen(Backend::Auto)?;
    let latents = LatentSet::open(&bc1_dir, args.set)
        .with_context(|| format!("loading latent set {} from {}", args.set, bc1_dir.display()))?;
    let mlp_path = bc1_dir.join(format!("mlp_{}.bin", args.set));
    let mlp = Mlp::open(&mlp_path).with_context(|| format!("loading {}", mlp_path.display()))?;
    let ntc_bytes: u64 = latents.textures.iter().map(|t| t.file_len).sum::<u64>()
        + std::fs::metadata(&mlp_path)?.len();

    let w = latents.base_width;
    let h = latents.base_height;
    let mip_levels = unc[0].mip_count;

    // Reference planes at mip 0, kept in f32 for the shared metrics.
    let ref_u8 = reference_planes(&unc, 0)?;
    let ref_f32: Vec<Vec<f32>> = ref_u8
        .iter()
        .map(|p| p.iter().map(|&v| f32::from(v) / 255.0).collect())
        .collect();

    // Row 1: uncompressed. It is the reference, so its error is zero.
    let uncompressed_row = Row {
        name: "uncompressed RGBA8".to_string(),
        bytes: commas(uncompressed_bytes),
        ratio: "1.000".to_string(),
        psnr: "inf".to_string(),
        normal_p99: "0.00".to_string(),
        bbgr: "1.0000".to_string(),
        encode_ms: "0".to_string(),
        decode_ms: "0".to_string(),
        vram: format!("{} (RGBA8)", commas(uncompressed_bytes)),
        shader: "no".to_string(),
    };

    // Row 2: BC1+BC4 via rgbcx. Encode the full chain, then measure quality on
    // the mip-0 blocks after decoding them back.
    let bc = encode_bc(&unc, &ref_u8, args.quality.into())?;
    let bc_dec_f32: Vec<Vec<f32>> = bc
        .decoded
        .iter()
        .map(|p| p.iter().map(|&v| f32::from(v) / 255.0).collect())
        .collect();
    let bc_metrics = metrics(&bc_dec_f32, &ref_f32, w as usize, h as usize);
    let bc_row = Row {
        name: format!("BC1+BC4 (rgbcx {})", args.quality.label()),
        bytes: commas(bc.bytes),
        ratio: format!("{:.3}", uncompressed_bytes as f64 / bc.bytes as f64),
        psnr: format!("{:.3}", bc_metrics.psnr),
        normal_p99: format!("{:.2}", bc_metrics.normal_p99),
        bbgr: format!("{:.4}", bc_metrics.bbgr),
        encode_ms: format!("{:.1}", bc.encode_seconds * 1000.0),
        decode_ms: "0 (TMU)".to_string(),
        vram: format!("{} (blocks)", commas(bc.bytes)),
        shader: "no".to_string(),
    };
    drop(bc_dec_f32);
    drop(bc);

    // Row 3: Intel NTC. Decode time is the existing GPU bench; quality is the
    // same material comparison `ntc compare` performs, on the same GPU output.
    let decode_ms = bench_ntc(&gpu, &latents, &mlp, w, h, args.iterations)?;
    let ntc_planes = decode_ntc(&gpu, &latents, &mlp, w, h)?;
    let ntc_metrics = metrics(&ntc_planes, &ref_f32, w as usize, h as usize);
    let ntc_row = Row {
        name: "Intel NTC (4 BC1 + MLP)".to_string(),
        bytes: commas(ntc_bytes),
        ratio: format!("{:.3}", uncompressed_bytes as f64 / ntc_bytes as f64),
        psnr: format!("{:.3}", ntc_metrics.psnr),
        normal_p99: format!("{:.2}", ntc_metrics.normal_p99),
        bbgr: format!("{:.4}", ntc_metrics.bbgr),
        encode_ms: "n/a (shipped)".to_string(),
        decode_ms: format!("{decode_ms:.3}"),
        vram: format!("{} (latents + MLP)", commas(ntc_bytes)),
        shader: "yes".to_string(),
    };
    drop(ntc_planes);

    // Row 4: the block-domain model. Deliberately visible as a gap.
    let not_built = "not built".to_string();
    let block_row = Row {
        name: "block-domain model".to_string(),
        bytes: not_built.clone(),
        ratio: not_built.clone(),
        psnr: not_built.clone(),
        normal_p99: not_built.clone(),
        bbgr: not_built.clone(),
        encode_ms: not_built.clone(),
        decode_ms: not_built.clone(),
        vram: not_built.clone(),
        shader: not_built,
    };

    let rows = [uncompressed_row, bc_row, ntc_row, block_row];

    let machine = format!(
        "{} | Vulkan {} | driver {} | subgroup {} | {} threads",
        gpu.info.device_name,
        gpu.info.api_version,
        gpu.info.driver_version,
        gpu.info.subgroup_size,
        threads()
    );
    let method = format!(
        "michel, {w}x{h}, {CHANNEL_COUNT} channels | bytes: whole set, full mip chain ({mip_levels} levels) | \
         quality: mip 0 after decode | BC: rgbcx {} | NTC decode: {path} f32, {} iters x 3, GPU timestamps",
        args.quality.label(),
        args.iterations
    );

    if args.markdown {
        print_markdown(
            &machine,
            &method,
            &rows,
            &reason,
            uncompressed_bytes,
            ntc_bytes,
            &mlp_path.file_name().unwrap().to_string_lossy(),
        );
    } else {
        println!("device        : {}", gpu.info.device_name);
        println!("api           : Vulkan {}", gpu.info.api_version);
        println!("driver        : {}", gpu.info.driver_version);
        println!("subgroup      : {}", gpu.info.subgroup_size);
        println!("threads       : {}", threads());
        println!("material      : michel, {w}x{h}, {CHANNEL_COUNT} channels");
        println!(
            "mip policy    : bytes over the full chain ({mip_levels} levels), quality at mip 0"
        );
        println!("BC encoder    : rgbcx 0.1, {}", args.quality.label());
        println!(
            "NTC decode    : {path} ({reason}), {} iters x 3, GPU timestamps",
            args.iterations
        );
        println!();
        print!("{}", table(&rows));
        println!();
        println!(
            "bytes: uncompressed = five .tex_bin payloads; BC1+BC4 = rgbcx block payload; NTC = \
             four .bc1 files + mlp_{}.bin",
            args.set
        );
        println!(
            "quality: PSNR over all 13 channels; normal p99 = angle between decoded and reference \
             normalTS; BBGR = block-boundary gradient ratio (1.0 = no seams)"
        );
        println!(
            "VRAM after transcode = packed bytes for every built row (no representation expands \
             at load); BC1+BC4 sample through texture units, so decode is 0"
        );
    }
    Ok(())
}

/// The markdown body that becomes `docs/BENCH.md`; every value is printed from
/// the measurements above, so the committed file is command output.
fn print_markdown(
    machine: &str,
    method: &str,
    rows: &[Row; 4],
    reason: &str,
    uncompressed_bytes: u64,
    ntc_bytes: u64,
    mlp_name: &str,
) {
    println!("# Bake-off: the same material, every representation");
    println!();
    println!("Command: `cargo run --release -p ntc-cli -- bakeoff --markdown`");
    println!();
    println!("Machine: {machine}");
    println!();
    println!("Method: {method}");
    println!();
    println!("NTC path: {reason}");
    println!();
    println!(
        "| representation | bytes | ratio vs uncompressed | PSNR (dB) | normal p99 (deg) | BBGR | encode (ms) | decode (ms) | VRAM after transcode (bytes) | custom shader |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|");
    for r in rows {
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            r.name,
            r.bytes,
            r.ratio,
            r.psnr,
            r.normal_p99,
            r.bbgr,
            r.encode_ms,
            r.decode_ms,
            r.vram,
            r.shader
        );
    }
    println!();
    println!("Notes:");
    println!();
    println!(
        "- Bytes cover the whole material set, full mip chain. Uncompressed is the sum of the five \
         `.tex_bin` payloads; BC1+BC4 is the rgbcx block payload; NTC is the four `.bc1` files plus \
         `{mlp_name}`. Quality is measured at mip 0, 4096x4096."
    );
    println!(
        "- BC1+BC4 packs base colour as one BC1 (`base_r`, `base_g`, `base_b`) and the other ten \
         channels as BC4 (`ao`, `displacement`, `mask_r`, `mask_g`, `metalness`, `normal_x`, \
         `normal_y`, `normal_z`, `roughness`, `thickness`). Quality is measured after decoding the \
         packed blocks."
    );
    println!(
        "- Encode time is the median of three rgbcx runs over all thirteen channels and every mip, using \
         parallel block encode; the packed output is identical across runs. NTC is a shipped offline \
         training artifact; its encode is not reproduced in this process, so the cell is `n/a` rather \
         than an estimate."
    );
    println!(
        "- Decode time for NTC is the existing GPU bench (`ntc bench`): median of three runs of the \
         requested iterations, Vulkan timestamp queries, f32 output. BC1+BC4 sample through the \
         texture units, so there is no compute decode pass and its decode cell is zero."
    );
    println!(
        "- VRAM after transcode is the packed footprint the GPU keeps: none of the built rows \
         expands at load. NTC samples its BC1 latents and MLP directly and therefore needs a custom \
         shader; transcoding NTC to plain BC1+BC4 instead would occupy the BC row's bytes and need \
         no custom shader."
    );
    println!(
        "- PSNR is `10*log10(1/MSE)` over all thirteen channels in [0,1]; normal p99 is the 99th \
         percentile angle between decoded and reference normalTS; BBGR is the block-boundary \
         gradient ratio normalised by the reference (1.0 = no seams)."
    );
    println!(
        "- Block-domain model is not built. The row stays in the table so the gap is visible, not \
         hidden."
    );
    println!();
    println!(
        "Totals for this run: uncompressed {} bytes, NTC {} bytes.",
        commas(uncompressed_bytes),
        commas(ntc_bytes)
    );
}

fn table(rows: &[Row; 4]) -> String {
    let headers = [
        "representation",
        "bytes",
        "ratio",
        "PSNR",
        "n.p99",
        "BBGR",
        "enc ms",
        "dec ms",
        "VRAM",
        "shader",
    ];
    let cells: Vec<[&str; 10]> = rows
        .iter()
        .map(|r| {
            [
                r.name.as_str(),
                r.bytes.as_str(),
                r.ratio.as_str(),
                r.psnr.as_str(),
                r.normal_p99.as_str(),
                r.bbgr.as_str(),
                r.encode_ms.as_str(),
                r.decode_ms.as_str(),
                r.vram.as_str(),
                r.shader.as_str(),
            ]
        })
        .collect();
    let mut widths = [0usize; 10];
    for (i, h) in headers.iter().enumerate() {
        widths[i] = h.len();
    }
    for row in &cells {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.len());
        }
    }
    let mut s = String::new();
    let line = |row: &[&str], s: &mut String| {
        s.push_str("  ");
        for (i, cell) in row.iter().enumerate() {
            if i == 0 || i == 9 {
                s.push_str(&format!("{:<w$}", cell, w = widths[i]));
            } else {
                s.push_str(&format!("{:>w$}", cell, w = widths[i]));
            }
            if i + 1 != row.len() {
                s.push(' ');
            }
        }
        s.push('\n');
    };
    line(&headers, &mut s);
    for row in &cells {
        line(row, &mut s);
    }
    s
}

fn commas(v: u64) -> String {
    let s = v.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Extract the thirteen material channels from the five RGBA8 mips.
fn reference_planes(files: &[TexBin; 5], level: u32) -> Result<Vec<Vec<u8>>> {
    let (w, h) = mip_dims(files[0].width, files[0].height, level);
    let mips: Vec<Vec<u8>> = (0..5)
        .map(|i| files[i].read_mip(level))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let n = w as usize * h as usize;
    let mut planes = vec![vec![0u8; n]; CHANNEL_COUNT];
    for (c, ch) in CHANNELS.iter().enumerate() {
        let src = &mips[ch.texture];
        let dst = &mut planes[c];
        for (i, d) in dst.iter_mut().enumerate() {
            *d = src[i * 4 + ch.component];
        }
    }
    Ok(planes)
}

struct BcRow {
    bytes: u64,
    encode_seconds: f64,
    /// Mip-0 channels after decoding the packed blocks.
    decoded: Vec<Vec<u8>>,
}

fn encode_bc(files: &[TexBin; 5], base: &[Vec<u8>], quality: Quality) -> Result<BcRow> {
    // Median of three full encodes keeps the wall time honest on a shared
    // machine; the packed output (and therefore every quality number) is
    // identical across runs.
    let mut samples = Vec::with_capacity(3);
    let mut first: Option<BcRow> = None;
    for _ in 0..3 {
        let row = encode_bc_once(files, base, quality)?;
        samples.push(row.encode_seconds);
        if first.is_none() {
            first = Some(row);
        }
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut row = first.expect("three runs");
    row.encode_seconds = samples[1];
    Ok(row)
}

fn encode_bc_once(files: &[TexBin; 5], base: &[Vec<u8>], quality: Quality) -> Result<BcRow> {
    let (w0, h0) = (files[0].width, files[0].height);
    let mut bytes = 0u64;
    let mut encode_seconds = 0.0;
    let mut decoded: Option<Vec<Vec<u8>>> = None;

    for level in 0..files[0].mip_count {
        let (w, h) = mip_dims(w0, h0, level);
        let n = w as usize * h as usize;
        let owned;
        let planes = if level == 0 {
            base
        } else {
            owned = reference_planes(files, level)?;
            &owned
        };

        // BC1: base colour as RGB.
        let mut rgba = vec![0u8; n * 4];
        for i in 0..n {
            rgba[i * 4] = planes[BC1_CHANNELS[0]][i];
            rgba[i * 4 + 1] = planes[BC1_CHANNELS[1]][i];
            rgba[i * 4 + 2] = planes[BC1_CHANNELS[2]][i];
            rgba[i * 4 + 3] = 255;
        }
        let t = Instant::now();
        let blocks = encode_parallel(w, h, &rgba, Format::Bc1, quality)
            .map_err(|e| anyhow::anyhow!("rgbcx BC1 {w}x{h}: {e}"))?;
        encode_seconds += t.elapsed().as_secs_f64();
        bytes += blocks.len() as u64;
        if level == 0 {
            let dec = decode(w, h, &blocks, Format::Bc1)
                .map_err(|e| anyhow::anyhow!("rgbcx BC1 decode: {e}"))?;
            let mut out = vec![vec![0u8; n]; CHANNEL_COUNT];
            for (k, &c) in BC1_CHANNELS.iter().enumerate() {
                for (i, d) in out[c].iter_mut().enumerate() {
                    *d = dec[i * 4 + k];
                }
            }
            decoded = Some(out);
        }

        // BC4: every scalar channel, including the three normal components.
        for &c in &BC4_CHANNELS {
            let mut rgba = vec![0u8; n * 4];
            for i in 0..n {
                rgba[i * 4] = planes[c][i];
                rgba[i * 4 + 3] = 255;
            }
            let t = Instant::now();
            let blocks = encode_parallel(w, h, &rgba, Format::Bc4, quality)
                .map_err(|e| anyhow::anyhow!("rgbcx BC4 {w}x{h}: {e}"))?;
            encode_seconds += t.elapsed().as_secs_f64();
            bytes += blocks.len() as u64;
            if level == 0 {
                let dec = decode(w, h, &blocks, Format::Bc4)
                    .map_err(|e| anyhow::anyhow!("rgbcx BC4 decode: {e}"))?;
                let out = decoded.as_mut().expect("BC1 ran first");
                for (i, d) in out[c].iter_mut().enumerate() {
                    *d = dec[i * 4];
                }
            }
        }
    }

    Ok(BcRow {
        bytes,
        encode_seconds,
        decoded: decoded.expect("mip 0 exists"),
    })
}

/// Median of three GPU-timestamp runs of the existing bench job.
fn bench_ntc(
    gpu: &GpuDecoder,
    latents: &LatentSet,
    mlp: &Mlp,
    w: u32,
    h: u32,
    iterations: u32,
) -> Result<f64> {
    let job = gpu.prepare_with_output(
        latents,
        mlp,
        0,
        w,
        h,
        0,
        0,
        w,
        h,
        Backend::Auto,
        OutputDtype::F32,
    )?;
    // The bench command reaches this kernel after three other paths have
    // already run; do the same clock warm-up so a cold GPU is not timed.
    job.bench(64)?;
    let mut samples = Vec::with_capacity(3);
    for _ in 0..3 {
        let b = job.bench(iterations)?;
        let ms = match b.gpu_ns {
            Some(ns) => ns as f64 / 1e6 / f64::from(iterations),
            None => b.wall_seconds * 1000.0 / f64::from(iterations),
        };
        samples.push(ms);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(samples[1])
}

/// Decode the NTC material through the GPU in row bands, keeping the thirteen
/// f32 channels for the shared metrics.
fn decode_ntc(
    gpu: &GpuDecoder,
    latents: &LatentSet,
    mlp: &Mlp,
    w: u32,
    h: u32,
) -> Result<Vec<Vec<f32>>> {
    let n = w as usize * h as usize;
    let mut planes: Vec<Vec<f32>> = (0..CHANNEL_COUNT).map(|_| vec![0.0f32; n]).collect();
    let band = 128u32;
    let mut y = 0u32;
    while y < h {
        let rows = (h - y).min(band);
        let job = gpu.prepare(latents, mlp, 0, w, rows, 0, y, w, h, Backend::Auto)?;
        let out = job.run()?;
        for row in 0..rows as usize {
            for x in 0..w as usize {
                let pix = row * w as usize + x;
                let dst = (y as usize + row) * w as usize + x;
                for c in 0..CHANNEL_COUNT {
                    planes[c][dst] = out[pix * 16 + c];
                }
            }
        }
        y += rows;
    }
    Ok(planes)
}

struct Metrics {
    psnr: f64,
    normal_p99: f64,
    bbgr: f64,
}

fn metrics(decoded: &[Vec<f32>], reference: &[Vec<f32>], w: usize, h: usize) -> Metrics {
    let n = w * h;
    let mut sse = 0.0f64;
    for (d, r) in decoded.iter().zip(reference) {
        for i in 0..n {
            let e = f64::from(d[i] - r[i]);
            sse += e * e;
        }
    }
    let mse = sse / (n * CHANNEL_COUNT) as f64;
    let psnr = if mse <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    };
    Metrics {
        psnr,
        normal_p99: normal_p99(decoded, reference, n),
        bbgr: bbgr(decoded, reference, w, h),
    }
}

const NORMAL_X: usize = 8;
const NORMAL_Y: usize = 9;
const NORMAL_Z: usize = 10;

fn unit_normal(x: f32, y: f32, z: f32) -> [f64; 3] {
    let v = [
        2.0 * f64::from(x) - 1.0,
        2.0 * f64::from(y) - 1.0,
        2.0 * f64::from(z) - 1.0,
    ];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn normal_p99(decoded: &[Vec<f32>], reference: &[Vec<f32>], n: usize) -> f64 {
    let mut angles = Vec::with_capacity(n);
    for i in 0..n {
        let a = unit_normal(
            decoded[NORMAL_X][i],
            decoded[NORMAL_Y][i],
            decoded[NORMAL_Z][i],
        );
        let b = unit_normal(
            reference[NORMAL_X][i],
            reference[NORMAL_Y][i],
            reference[NORMAL_Z][i],
        );
        let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
        angles.push(dot.acos().to_degrees());
    }
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap());
    angles[((n - 1) as f64 * 0.99).round() as usize]
}

/// Block-boundary gradient ratio, normalised by the reference; the same
/// definition as `ntc_train::metrics`.
fn bbgr(decoded: &[Vec<f32>], reference: &[Vec<f32>], w: usize, h: usize) -> f64 {
    let mut total = 0.0;
    let mut counted = 0;
    for c in 0..CHANNEL_COUNT {
        let mut acc = [[0.0f64; 2], [0.0f64; 2]];
        let mut cnt = [[0u64; 2], [0u64; 2]];
        for y in 0..h {
            for x in 0..w {
                let t = y * w + x;
                if x > 0 {
                    let k = usize::from(x % 4 == 0);
                    acc[0][k] += f64::from((decoded[c][t] - decoded[c][t - 1]).abs());
                    acc[1][k] += f64::from((reference[c][t] - reference[c][t - 1]).abs());
                    cnt[0][k] += 1;
                    cnt[1][k] += 1;
                }
                if y > 0 {
                    let k = usize::from(y % 4 == 0);
                    let up = t - w;
                    acc[0][k] += f64::from((decoded[c][t] - decoded[c][up]).abs());
                    acc[1][k] += f64::from((reference[c][t] - reference[c][up]).abs());
                    cnt[0][k] += 1;
                    cnt[1][k] += 1;
                }
            }
        }
        let mean = |which: usize, k: usize| {
            if cnt[which][k] == 0 {
                0.0
            } else {
                acc[which][k] / cnt[which][k] as f64
            }
        };
        let ratio = |which: usize| {
            let inside = mean(which, 1);
            if inside <= 1e-12 {
                1.0
            } else {
                mean(which, 0) / inside
            }
        };
        let gt = ratio(1);
        if gt <= 1e-12 {
            continue;
        }
        total += ratio(0) / gt;
        counted += 1;
    }
    if counted == 0 {
        1.0
    } else {
        total / counted as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planes(w: usize, h: usize) -> Vec<Vec<f32>> {
        (0..CHANNEL_COUNT)
            .map(|c| {
                (0..w * h)
                    .map(|i| ((i * 37 + c * 101) % 251) as f32 / 250.0)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn identity_metrics_are_perfect() {
        let p = planes(8, 8);
        let m = metrics(&p, &p, 8, 8);
        assert!(m.psnr.is_infinite());
        assert!(m.normal_p99 < 1e-4, "{}", m.normal_p99);
        assert!((m.bbgr - 1.0).abs() < 1e-12);
    }

    #[test]
    fn commas_group_thousands() {
        assert_eq!(commas(0), "0");
        assert_eq!(commas(999), "999");
        assert_eq!(commas(1000), "1,000");
        assert_eq!(commas(123033064), "123,033,064");
    }
}
