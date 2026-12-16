//! `bakeoff-cpu gate` — the CPU kill gate for the feature-grid NTC model.

use std::path::PathBuf;

use bakeoff_cpu::baseline::{self, Baseline};
use bakeoff_cpu::blockgate::{self, BlockConfig, BlockModel};
use bakeoff_cpu::channels::{assert_matches_core, BASE_B, BASE_G, BASE_R, CHANNEL_COUNT};
use bakeoff_cpu::{bcref, data, metrics, model, train};

fn print_usage() {
    println!(
        "usage: bakeoff-cpu [blockgate|gate] [--mip N] [--steps-per-level N] [--batch-blocks N]\n\
         \t[--hidden N] [--grid-scale X] [--eval-every N] [--seed N]\n\
         \n\
         \tblockgate  BC1/BC4 block parameters, measured on packed bytes (default)\n\
         \tgate       first round: twelve channels per texel, measured on floats"
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Command {
    /// First round: twelve channels per texel, measured on floats.
    SharedHead,
    /// Second round: BC1/BC4 block parameters, measured on packed bytes.
    Block,
}

struct Args {
    command: Command,
    mip: u32,
    steps_per_level: usize,
    batch_blocks: usize,
    eval_every: usize,
    seed: u64,
    grid_scale: f32,
    hidden: usize,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut a = Args {
            command: Command::Block,
            mip: 2,
            steps_per_level: 800,
            batch_blocks: 1024,
            eval_every: 1600,
            seed: 1234,
            grid_scale: 1.0,
            hidden: 64,
        };
        let mut it = std::env::args().skip(1);
        match it.next().as_deref() {
            Some("blockgate") | None => a.command = Command::Block,
            Some("gate") => a.command = Command::SharedHead,
            Some("--help") | Some("-h") => {
                print_usage();
                std::process::exit(0);
            }
            Some(other) => {
                return Err(format!(
                    "unknown command `{other}` (expected `blockgate` or `gate`)"
                ))
            }
        }
        while let Some(flag) = it.next() {
            let mut value = || {
                it.next()
                    .ok_or_else(|| format!("`{flag}` needs a value"))
                    .and_then(|v| v.parse::<u64>().map_err(|e| format!("`{flag}`: {e}")))
            };
            match flag.as_str() {
                "--mip" => a.mip = value()? as u32,
                "--steps-per-level" => a.steps_per_level = value()? as usize,
                "--batch-blocks" => a.batch_blocks = value()? as usize,
                "--eval-every" => a.eval_every = value()? as usize,
                "--seed" => a.seed = value()?,
                "--hidden" => a.hidden = value()? as usize,
                "--grid-scale" => {
                    a.grid_scale = it
                        .next()
                        .ok_or("`--grid-scale` needs a value")?
                        .parse::<f32>()
                        .map_err(|e| format!("`--grid-scale`: {e}"))?;
                }
                "--help" | "-h" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown flag `{other}`")),
            }
        }
        Ok(a)
    }
}

fn main() {
    // Exit code stays 0 for a kill too: a kill is a valid outcome of this unit.
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<bool, Box<dyn std::error::Error>> {
    let args = Args::parse()?;
    assert_matches_core();
    if args.command == Command::Block {
        return block_gate(args);
    }
    let michel: PathBuf = latent_texture::data::michel_dir();
    if !latent_texture::data::uncompressed_available() || !latent_texture::data::bc6_available() {
        return Err(format!(
            "michel data missing under {} (run tools/fetch-data.sh, or set NTC_DATA)",
            michel.display()
        )
        .into());
    }

    let material = data::load(&michel, args.mip)?;
    let resolution = material.width;
    let held_out = material.held_out.iter().filter(|&&h| h).count();
    println!("bakeoff-cpu gate — CPU kill gate for the feature-grid NTC model");
    println!("threads     : {} (rayon)", rayon::current_num_threads());
    println!(
        "material    : michel, mip {} ({}x{}), 12 channels",
        args.mip, material.width, material.height
    );
    println!(
        "held out    : {held_out} of {} texels (1/8, deterministic splitmix64 hash)",
        material.texels()
    );

    let mut cfg = model::Config::scaled(resolution, args.grid_scale);
    cfg.steps_per_level = args.steps_per_level;
    cfg.batch_blocks = args.batch_blocks;
    cfg.hidden = args.hidden;
    println!(
        "endpoint net: grid levels {:?} ({} features/level), MLP {}x3 -> {}",
        cfg.endpoint_levels,
        cfg.features,
        cfg.hidden,
        model::ENDPOINT_OUT
    );
    println!(
        "colour net  : grid levels {:?} ({} features/level), MLP {}x3 -> {}",
        cfg.colour_levels,
        cfg.features,
        cfg.hidden,
        model::COLOUR_OUT
    );
    println!(
        "schedule    : {} blocks/step, {} steps/level unit, {} levels, {} steps",
        cfg.batch_blocks,
        cfg.steps_per_level,
        cfg.colour_levels.len(),
        cfg.total_steps()
    );
    println!();

    // ---- baselines, before any training, all produced by this repo
    let bc6: Baseline = baseline_and_print(&michel, args.mip, &material)?;

    // ---- teacher: a BC1 encode of the same channels, used both as the format
    // ceiling diagnostic and as the warm-start target.
    let teacher = bcref::targets(&material);
    let reference = bcref::decode_targets(&teacher, material.width, material.height);
    let ref_metrics = metrics::evaluate(&reference, &material, true);

    // ---- train
    let mut m = model::Model::new(cfg, args.seed);
    println!("model       : {} params", m.params());
    println!();
    train::train(&mut m, &material, args.eval_every);

    // ---- evaluate the quantised model
    println!();
    println!(
        "decoding the quantised model at {}x{} ...",
        resolution, resolution
    );
    let decoded = m.decode(material.width, material.height, model::Fidelity::Quantised);
    let held = metrics::evaluate(&decoded, &material, true);
    let all = metrics::evaluate(&decoded, &material, false);
    let fp32 = m.decode(material.width, material.height, model::Fidelity::Fp32);
    let fp32_held = metrics::evaluate(&fp32, &material, true);

    // ---- report
    println!();
    println!("gate table (held-out texels, quantised model vs uncompressed):");
    println!(
        "  {:<32} {:>12} {:>12} {:>14}",
        "metric", "model", "BC6H", "bar"
    );
    let fmt = |v: f64, suffix: &str| format!("{v:.4}{suffix}");
    let mut pass = true;
    let mut failures = Vec::new();

    let psnr_bar = bc6.metrics.psnr_mean - 1.0;
    let ok = held.psnr_mean >= psnr_bar;
    pass &= ok;
    if !ok {
        failures.push(format!(
            "mean PSNR {:.3} dB is below the bar {:.3} dB (BC6H {:.3} - 1)",
            held.psnr_mean, psnr_bar, bc6.metrics.psnr_mean
        ));
    }
    println!(
        "  {:<32} {:>12} {:>12} {:>14}",
        "mean PSNR (dB)",
        fmt(held.psnr_mean, ""),
        fmt(bc6.metrics.psnr_mean, ""),
        format!(">={psnr_bar:.3}")
    );
    println!(
        "  {:<32} {:>12} {:>12} {:>14}",
        "  (all texels, for reference)",
        fmt(all.psnr_mean, ""),
        "-",
        "-"
    );

    let p99_bar = bc6.metrics.normal_p99_deg + 0.5;
    let ok = held.normal_p99_deg <= p99_bar;
    pass &= ok;
    if !ok {
        failures.push(format!(
            "normal p99 {:.2} deg is above the bar {:.2} deg (BC6H {:.2} + 0.5)",
            held.normal_p99_deg, p99_bar, bc6.metrics.normal_p99_deg
        ));
    }
    println!(
        "  {:<32} {:>12} {:>12} {:>14}",
        "normal mean (deg)",
        fmt(held.normal_mean_deg, ""),
        fmt(bc6.metrics.normal_mean_deg, ""),
        "-"
    );
    println!(
        "  {:<32} {:>12} {:>12} {:>14}",
        "normal p99 (deg)",
        fmt(held.normal_p99_deg, ""),
        fmt(bc6.metrics.normal_p99_deg, ""),
        format!("<={p99_bar:.2}")
    );

    let ok = held.mask_iou >= 0.97;
    pass &= ok;
    if !ok {
        failures.push(format!("mask IoU {:.4} is below 0.97", held.mask_iou));
    }
    println!(
        "  {:<32} {:>12} {:>12} {:>14}",
        "mask IoU @0.5",
        fmt(held.mask_iou, ""),
        fmt(bc6.metrics.mask_iou, ""),
        ">=0.9700"
    );

    let ok = held.bbgr <= 1.08;
    pass &= ok;
    if !ok {
        failures.push(format!("BBGR {:.4} is above 1.08", held.bbgr));
    }
    println!(
        "  {:<32} {:>12} {:>12} {:>14}",
        "BBGR",
        fmt(held.bbgr, ""),
        fmt(bc6.metrics.bbgr, ""),
        "<=1.0800"
    );

    let model_bytes = m.stored_bytes();
    let ratio = model_bytes as f64 / bc6.bytes_at_mip as f64;
    let ok = ratio <= 0.30;
    pass &= ok;
    if !ok {
        failures.push(format!(
            "stored bytes {model_bytes} are {:.1}% of the mip-{} BC6H payload {} (bar 30%)",
            ratio * 100.0,
            args.mip,
            bc6.bytes_at_mip
        ));
    }
    println!(
        "  {:<32} {:>12} {:>12} {:>14}",
        "stored bytes (8-bit, fp16 MLP)", model_bytes, bc6.bytes_at_mip, "<=30%"
    );
    println!(
        "  {:<32} {:>12} {:>12} {:>14}",
        "  bytes vs whole BC6H set",
        fmt(model_bytes as f64 / bc6.bytes_full as f64 * 100.0, "%"),
        "-",
        "-"
    );

    println!();
    println!("per-channel PSNR (held out):");
    println!("  {:<13} {:>10} {:>10}", "channel", "model", "BC6H");
    for (i, (name, _, _)) in bakeoff_cpu::channels::CHANNELS.iter().enumerate() {
        println!(
            "  {:<13} {:>10.3} {:>10.3}",
            name, held.psnr[i], bc6.metrics.psnr[i]
        );
    }

    println!();
    println!("diagnostics (not gate criteria):");
    println!(
        "  same trained weights in f32 with no BC quantisation: mean PSNR {:.3} dB, normal p99 {:.2} deg, mask {:.4}, BBGR {:.4}",
        fp32_held.psnr_mean, fp32_held.normal_p99_deg, fp32_held.mask_iou, fp32_held.bbgr
    );
    println!(
        "  BC1 reference encode of the same 12 channels: mean PSNR {:.3} dB, normal p99 {:.2} deg, mask {:.4}, BBGR {:.4}, {} bytes",
        ref_metrics.psnr_mean,
        ref_metrics.normal_p99_deg,
        ref_metrics.mask_iou,
        ref_metrics.bbgr,
        bcref::stored_bytes(material.width, material.height)
    );
    println!(
        "  model vs that BC1 reference: {:.3} dB",
        held.psnr_mean - ref_metrics.psnr_mean
    );

    println!();
    if pass {
        println!("VERDICT: PASS");
    } else {
        println!("VERDICT: KILL");
        for f in &failures {
            println!("  failed: {f}");
        }
    }
    Ok(pass)
}

fn baseline_and_print(
    dir: &std::path::Path,
    mip: u32,
    material: &data::Material,
) -> Result<Baseline, Box<dyn std::error::Error>> {
    let bc6 = baseline::load(dir, mip, material)?;
    println!(
        "baseline    : BC6H (shipped .bc6 payload) at mip {}: mean PSNR {:.3} dB, normal p99 {:.2} deg, mask IoU {:.4}, BBGR {:.4}",
        mip, bc6.metrics.psnr_mean, bc6.metrics.normal_p99_deg, bc6.metrics.mask_iou, bc6.metrics.bbgr
    );
    println!(
        "              {} bytes at mip {}, {} bytes for the whole set",
        bc6.bytes_at_mip, mip, bc6.bytes_full
    );
    Ok(bc6)
}

/// The second round: block-parameter networks scored against rgbcx.
fn block_gate(args: Args) -> Result<bool, Box<dyn std::error::Error>> {
    let michel: PathBuf = latent_texture::data::michel_dir();
    if !latent_texture::data::uncompressed_available() {
        return Err(format!(
            "michel data missing under {} (run tools/fetch-data.sh, or set NTC_DATA)",
            michel.display()
        )
        .into());
    }
    let material = data::load(&michel, args.mip)?;
    let held_out = material.held_out.iter().filter(|&&h| h).count();
    let mut cfg = BlockConfig::scaled(material.width, args.grid_scale);
    cfg.steps_per_level = args.steps_per_level;
    cfg.batch_blocks = args.batch_blocks;
    cfg.hidden = args.hidden;

    println!("bakeoff-cpu blockgate — BC1/BC4 block parameters, measured on packed bytes");
    println!("threads     : {} (rayon)", rayon::current_num_threads());
    println!(
        "material    : michel, mip {} ({}x{}), planes: baseColor as BC1, {} as BC4",
        args.mip,
        material.width,
        material.height,
        blockgate::bc4_plane_name()
    );
    println!(
        "held out    : {held_out} of {} texels (1/8, deterministic splitmix64 hash)",
        material.texels()
    );
    println!(
        "endpoint net: grid levels {:?} ({} features/level), MLP {}x3 -> {} (2 RGB565 + 2 UNORM8 endpoints)",
        cfg.endpoint_levels, cfg.features, cfg.hidden, blockgate::ENDPOINT_OUT
    );
    println!(
        "colour net  : grid levels {:?} ({} features/level), MLP {}x3 -> {} palette positions per texel",
        cfg.colour_levels, cfg.features, cfg.hidden, blockgate::COLOUR_OUT
    );
    println!(
        "schedule    : {} blocks/step, {} steps/level unit, {} steps",
        cfg.batch_blocks,
        cfg.steps_per_level,
        cfg.total_steps()
    );
    println!();

    // ---- reference: rgbcx and texpresso on the same planes, same block rate
    let mut rgba = vec![0u8; material.texels() * 4];
    for t in 0..material.texels() {
        for c in 0..3 {
            let v = material.channels[t * CHANNEL_COUNT + [BASE_R, BASE_G, BASE_B][c]];
            rgba[t * 4 + c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        rgba[t * 4 + 3] = 255;
    }
    let t0 = std::time::Instant::now();
    let (ref_bc1, ref_bc4) = blockgate::rgbcx_encode(&material);
    let ref_encode = t0.elapsed().as_secs_f64();
    let texpresso_bc1 = {
        let t0 = std::time::Instant::now();
        let mut out =
            vec![0u8; texpresso::Format::Bc1.compressed_size(material.width, material.height)];
        texpresso::Format::Bc1.compress(
            &rgba,
            material.width,
            material.height,
            texpresso::Params::default(),
            &mut out,
        );
        (out, t0.elapsed().as_secs_f64())
    };
    let t0 = std::time::Instant::now();
    let ref_decoded =
        blockgate::decode_encoded(&ref_bc1, &ref_bc4, material.width, material.height);
    let ref_decode = t0.elapsed().as_secs_f64();
    let (ref_base, ref_scalar) =
        blockgate::evaluate_planes(&ref_decoded.base, &ref_decoded.scalar, &material, true);
    let ref_bytes = ref_bc1.len() + ref_bc4.len();
    println!(
        "rgbcx       : BC1 {} bytes + BC4 {} bytes at mip {} (Quality::Balanced)",
        ref_bc1.len(),
        ref_bc4.len(),
        args.mip
    );
    println!();

    // ---- model
    let mut m = BlockModel::new(cfg, args.seed);
    println!("model       : {} params", m.params());
    println!("training (this is the one-off encode cost of the model):");
    let train_secs = blockgate::train(&mut m, &material, args.eval_every);

    println!();
    println!("transcoding (load-time: grids + MLPs -> packed blocks):");
    let t0 = std::time::Instant::now();
    let (model_bc1, model_bc4) = m.encode_blocks(material.width, material.height);
    let transcode = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let model_decoded =
        blockgate::decode_encoded(&model_bc1, &model_bc4, material.width, material.height);
    let model_decode = t0.elapsed().as_secs_f64();
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("single-thread pool");
    let t0 = std::time::Instant::now();
    single.install(|| m.encode_blocks(material.width, material.height));
    let transcode_single = t0.elapsed().as_secs_f64();
    let (model_base, model_scalar) =
        blockgate::evaluate_planes(&model_decoded.base, &model_decoded.scalar, &material, true);

    let model_bytes = m.stored_bytes();
    let payload = (model_bc1.len() + model_bc4.len()) as f64;
    // The task's parenthetical: 30% of the full 111.85 MB set, scaled to this mip.
    let full_set_allowance = 0.30 * 111_848_220.0 / 16.0;
    let strict_allowance = 0.30 * payload;

    println!();
    println!(
        "gate table (held-out texels, mip {}, packed bytes):",
        args.mip
    );
    println!(
        "  {:<26} {:>14} {:>14} {:>16}",
        "number", "model", "rgbcx", "condition"
    );
    let ok_psnr = model_base.psnr >= ref_base.psnr - 1.0;
    let ok_scalar = model_scalar.psnr >= ref_scalar.psnr;
    println!(
        "  {:<26} {:>14} {:>14} {:>16}",
        "baseColor PSNR (dB)",
        format!("{:.3}", model_base.psnr),
        format!("{:.3}", ref_base.psnr),
        if ok_psnr { "within 1 dB" } else { "MISSED" }
    );
    println!(
        "  {:<26} {:>14} {:>14} {:>16}",
        "scalar PSNR (dB)",
        format!("{:.3}", model_scalar.psnr),
        format!("{:.3}", ref_scalar.psnr),
        if ok_scalar { "not worse" } else { "MISSED" }
    );
    println!(
        "  {:<26} {:>14} {:>14}",
        "baseColor BBGR",
        format!("{:.4}", model_base.bbgr),
        format!("{:.4}", ref_base.bbgr)
    );
    println!(
        "  {:<26} {:>14} {:>14}",
        "scalar BBGR",
        format!("{:.4}", model_scalar.bbgr),
        format!("{:.4}", ref_scalar.bbgr)
    );
    println!(
        "  {:<26} {:>14} {:>14} {:>16}",
        "stored bytes",
        model_bytes,
        ref_bytes,
        format!("<= {:.0}", strict_allowance)
    );
    println!(
        "  {:<26} {:>14} {:>14} {:>16}",
        "  vs same-mip payload",
        format!("{:.1}%", model_bytes as f64 / payload * 100.0),
        "100.0%",
        if (model_bytes as f64) <= strict_allowance {
            "pass"
        } else {
            "MISSED"
        }
    );
    println!(
        "  {:<26} {:>14} {:>14} {:>16}",
        "  vs 30% of full set",
        format!("{:.1}%", model_bytes as f64 / full_set_allowance * 100.0),
        "-",
        if (model_bytes as f64) <= full_set_allowance {
            "pass"
        } else {
            "MISSED"
        }
    );
    println!(
        "  {:<26} {:>14} {:>14}",
        "encode time (s)",
        format!("{train_secs:.2}"),
        format!("{ref_encode:.3}")
    );
    println!(
        "  {:<26} {:>14} {:>14}",
        "  texpresso BC1 (s)",
        "-",
        format!("{:.3}", texpresso_bc1.1)
    );
    println!(
        "  {:<26} {:>14} {:>14}",
        "transcode time (s)",
        format!("{transcode:.3}"),
        format!("{ref_decode:.3}")
    );
    println!(
        "  {:<26} {:>14} {:>14}",
        "  single-thread (s)",
        format!("{transcode_single:.3}"),
        format!("{ref_decode:.3}")
    );
    println!(
        "  {:<26} {:>14} {:>14}",
        "  decode blocks -> texels (s)",
        format!("{model_decode:.3}"),
        format!("{ref_decode:.3}")
    );

    // Diagnostic: same endpoints, encoder-chosen selectors.
    let (or1, or4) = m.encode_blocks_oracle_selectors(&material);
    let or_decoded = blockgate::decode_encoded(&or1, &or4, material.width, material.height);
    let (or_base, or_scalar) =
        blockgate::evaluate_planes(&or_decoded.base, &or_decoded.scalar, &material, true);
    println!();
    println!("diagnostic (not gate criteria):");
    println!(
        "  model endpoints + encoder-chosen selectors: baseColor {:.3} dB, scalar {:.3} dB",
        or_base.psnr, or_scalar.psnr
    );
    println!(
        "  model\'s own selectors cost {:.3} dB on baseColor and {:.3} dB on the scalar",
        or_base.psnr - model_base.psnr,
        or_scalar.psnr - model_scalar.psnr
    );
    println!();

    let ok_bytes = (model_bytes as f64) <= strict_allowance;
    let quality_dead = model_base.psnr < 32.0 || model_scalar.psnr < 32.0;
    let pass = ok_psnr && ok_scalar && ok_bytes && !quality_dead;
    if quality_dead {
        println!(
            "VERDICT: DEAD — packed quality under 32 dB (baseColor {:.3}, scalar {:.3}).",
            model_base.psnr, model_scalar.psnr
        );
    } else if pass {
        println!("VERDICT: PASS");
    } else {
        println!("VERDICT: KILL");
        if !ok_psnr {
            println!(
                "  failed: baseColor PSNR {:.3} dB is more than 1 dB under rgbcx {:.3}",
                model_base.psnr, ref_base.psnr
            );
        }
        if !ok_scalar {
            println!(
                "  failed: scalar PSNR {:.3} dB is worse than rgbcx BC4 {:.3}",
                model_scalar.psnr, ref_scalar.psnr
            );
        }
        if !ok_bytes {
            println!(
                "  failed: {} stored bytes exceed 30% of the same-mip BC1+BC4 payload ({:.0})",
                model_bytes, strict_allowance
            );
        }
    }
    Ok(pass)
}
