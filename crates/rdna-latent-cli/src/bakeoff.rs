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
use rdna_latent::data::data_dir;
use rdna_latent::latent::LatentSet;
use rdna_latent::material::{CHANNELS, CHANNEL_COUNT};
use rdna_latent::mlp::Mlp;
use rdna_latent::texbin::{mip_dims, TexBin};
use rdna_latent_vk::{Backend, GpuDecoder, OutputDtype};
use rgbcx::{decode, encode_parallel, Format, Quality};

#[derive(Args)]
pub struct BakeoffArgs {
    /// Model set index (0 is the only shipped set).
    #[arg(long, default_value_t = 0)]
    set: u32,
    /// Data root (contains models/michel). Defaults to $RDNA_LATENT_DATA or ./data.
    #[arg(long)]
    data: Option<PathBuf>,
    /// Dispatches per latent-set decode timing run.
    #[arg(long, default_value_t = 20)]
    iterations: u32,
    /// rgbcx search effort for the BC1/BC4 reference.
    #[arg(long, value_enum, default_value_t = BcQualityArg::Balanced)]
    quality: BcQualityArg,
    /// Print the generated docs/BENCH.md body instead of the console table.
    #[arg(long)]
    markdown: bool,
    /// Print the rate-distortion rows as CSV instead of the console table.
    #[arg(long)]
    csv: bool,
    /// Fine-tuned MLP for the second latent-set row. Defaults to the checked-in
    /// `data/michel/bc1_mip/mlp_{set}_finetuned.bin`.
    #[arg(long)]
    finetuned_mlp: Option<PathBuf>,
}

#[derive(ValueEnum, Clone, Copy, Debug, Default)]
pub(crate) enum BcQualityArg {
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
    pub(crate) fn label(self) -> &'static str {
        match self {
            BcQualityArg::Fast => "Fast",
            BcQualityArg::Balanced => "Balanced",
            BcQualityArg::High => "High",
        }
    }
}

/// Channels packed by the BC1/BC4 reference: one BC1 for base colour and one
/// BC4 for every remaining scalar (including all three normal components).
pub(crate) const BC1_CHANNELS: [usize; 3] = [1, 2, 3];
pub(crate) const BC4_CHANNELS: [usize; 10] = [0, 4, 5, 6, 7, 8, 9, 10, 11, 12];

/// One measured byte point. `built` is false only for the block-domain model,
/// which has no artifact yet; every other field is a measurement from this run.
struct Row {
    name: String,
    built: bool,
    bytes: u64,
    psnr: f64,
    normal_p99: f64,
    bbgr: f64,
    /// `None` for a shipped artifact whose encode is not reproduced here.
    encode_ms: Option<f64>,
    /// Suffix after `n/a`, e.g. `(shipped)`.
    encode_note: &'static str,
    /// `None` when there is no compute decode pass.
    decode_ms: Option<f64>,
    /// Suffix after the decode time, e.g. `(TMU)`.
    decode_note: &'static str,
    vram: Option<(u64, &'static str)>,
    shader: bool,
}

impl Row {
    fn not_built(name: &str) -> Self {
        Self {
            name: name.to_string(),
            built: false,
            bytes: 0,
            psnr: 0.0,
            normal_p99: 0.0,
            bbgr: 0.0,
            encode_ms: None,
            encode_note: "",
            decode_ms: None,
            decode_note: "",
            vram: None,
            shader: false,
        }
    }

    fn ratio(&self, uncompressed_bytes: u64) -> f64 {
        uncompressed_bytes as f64 / self.bytes as f64
    }

    /// Text-table cells in header order: representation, bytes, ratio, PSNR,
    /// normal p99, BBGR, encode, decode, VRAM, shader.
    fn cells(&self, uncompressed_bytes: u64) -> [String; 10] {
        if !self.built {
            let nb = "not built".to_string();
            return [
                self.name.clone(),
                nb.clone(),
                nb.clone(),
                nb.clone(),
                nb.clone(),
                nb.clone(),
                nb.clone(),
                nb.clone(),
                nb.clone(),
                nb,
            ];
        }
        let encode = match self.encode_ms {
            Some(ms) => format!("{ms:.1}"),
            None if self.encode_note.is_empty() => "n/a".to_string(),
            None => format!("n/a {}", self.encode_note),
        };
        let decode = match self.decode_ms {
            Some(ms) => format!("{ms:.3}{}", self.decode_note),
            None => "n/a".to_string(),
        };
        let vram = match self.vram {
            Some((bytes, note)) => format!("{} ({note})", commas(bytes)),
            None => "n/a".to_string(),
        };
        [
            self.name.clone(),
            commas(self.bytes),
            format!("{:.3}", self.ratio(uncompressed_bytes)),
            format!("{:.3}", self.psnr),
            format!("{:.2}", self.normal_p99),
            format!("{:.4}", self.bbgr),
            encode,
            decode,
            vram,
            if self.shader { "yes" } else { "no" }.to_string(),
        ]
    }
}

/// Where the fine-tuned weights live: the checked-in copy first, so a clean
/// checkout with fetched latents always has the row, then beside the shipped
/// latents in the data root.
fn finetuned_mlp_path(
    explicit: &Option<PathBuf>,
    root: &std::path::Path,
    bc1_dir: &std::path::Path,
    set: u32,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.clone());
    }
    let name = format!("mlp_{set}_finetuned.bin");
    [
        bc1_dir.join(&name),
        root.join("michel/bc1_mip").join(&name),
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/michel/bc1_mip")
            .join(&name),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

pub fn run(args: BakeoffArgs) -> Result<()> {
    let root = args.data.clone().unwrap_or_else(data_dir);
    let michel = root.join("models/michel");
    let unc_dir = michel.join("uncompressed");
    let bc1_dir = michel.join("bc1_mip");
    if !unc_dir.is_dir() || !bc1_dir.is_dir() {
        bail!(
            "reference data not found under {} (run tools/fetch-data.sh or set --data/$RDNA_LATENT_DATA)",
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
    let ref_f32 = to_f32(&ref_u8);
    let quality = args.quality.into();
    let mut rows: Vec<Row> = Vec::with_capacity(7);

    // Row 1: uncompressed. It is the reference, so its error is zero.
    rows.push(Row {
        name: "uncompressed RGBA8".to_string(),
        built: true,
        bytes: uncompressed_bytes,
        psnr: f64::INFINITY,
        normal_p99: 0.0,
        bbgr: 1.0,
        encode_ms: Some(0.0),
        encode_note: "",
        decode_ms: Some(0.0),
        decode_note: "",
        vram: Some((uncompressed_bytes, "RGBA8")),
        shader: false,
    });

    // BC1+BC4 byte point 1/1, full chain: the existing baseline. Encode the
    // full chain, then measure quality on the mip-0 blocks after decoding them.
    let bc = encode_bc(&unc, &ref_u8, quality)?;
    let bc_metrics = metrics(&to_f32(&bc.decoded), &ref_f32, w as usize, h as usize);
    rows.push(bc_row("BC1+BC4 1/1 full chain", &bc, bc_metrics));
    drop(bc);

    // BC1+BC4 byte point 1/2 and 1/4: box-downsample the full-resolution
    // source, encode that resolution's own full mip chain, then bilinearly
    // upsample the decoded mip 0 back to full resolution for the metrics.
    let (half_u8, hw, hh) = downsample_planes(&ref_u8, w, h);
    let half = encode_planes_median(&half_u8, hw, hh, mip_chain_levels(hw, hh), quality)?;
    let half_metrics = metrics(
        &upsample_f32(&half.decoded, hw, hh, w, h),
        &ref_f32,
        w as usize,
        h as usize,
    );
    rows.push(bc_row("BC1+BC4 1/2 full chain", &half, half_metrics));
    drop(half);

    let (quarter_u8, qw, qh) = downsample_planes(&half_u8, hw, hh);
    let quarter = encode_planes_median(&quarter_u8, qw, qh, mip_chain_levels(qw, qh), quality)?;
    let quarter_metrics = metrics(
        &upsample_f32(&quarter.decoded, qw, qh, w, h),
        &ref_f32,
        w as usize,
        h as usize,
    );
    rows.push(bc_row("BC1+BC4 1/4 full chain", &quarter, quarter_metrics));
    drop(quarter);
    drop(half_u8);
    drop(quarter_u8);

    // BC1+BC4 byte point 1/1, mip 0 only: same mip-0 blocks as the full chain,
    // no lower levels. Quality at mip 0 is therefore identical; only bytes move.
    let mip0 = encode_planes_median(&ref_u8, w, h, 1, quality)?;
    let mip0_metrics = metrics(&to_f32(&mip0.decoded), &ref_f32, w as usize, h as usize);
    rows.push(bc_row("BC1+BC4 1/1 mip 0 only", &mip0, mip0_metrics));
    drop(mip0);

    // Intel NTC at its shipped point. The fine-tuned MLP from
    // prototypes/finetune-probe has no weight artifact in the repository, so
    // there is no second NTC row to measure; the notes say so.
    let decode_ms = bench_ntc(&gpu, &latents, &mlp, w, h, args.iterations)?;
    let ntc_planes = decode_ntc(&gpu, &latents, &mlp, w, h)?;
    let ntc_metrics = metrics(&ntc_planes, &ref_f32, w as usize, h as usize);
    rows.push(Row {
        name: "Intel NTC shipped".to_string(),
        built: true,
        bytes: ntc_bytes,
        psnr: ntc_metrics.psnr,
        normal_p99: ntc_metrics.normal_p99,
        bbgr: ntc_metrics.bbgr,
        encode_ms: None,
        encode_note: "(shipped)",
        decode_ms: Some(decode_ms),
        decode_note: "",
        vram: Some((ntc_bytes, "latents + MLP")),
        shader: true,
    });
    let ntc_lane = mean_lane_psnr(&ntc_planes, &ref_f32, w as usize * h as usize);
    drop(ntc_planes);

    // Fine-tuned NTC row: same latents, same shader, MLP continued-trained on
    // this machine. The latent planes are frozen during that training, so the
    // stored bytes equal the shipped row's by construction; the check below
    // proves it on disk rather than trusting the statement.
    let ft_path = finetuned_mlp_path(&args.finetuned_mlp, &root, &bc1_dir, args.set)
        .context("fine-tuned weights not found; regenerate with tools/finetune-mlp.sh")?;
    let mlp_ft = Mlp::open(&ft_path).with_context(|| format!("loading {}", ft_path.display()))?;
    let ft_bytes = latents.textures.iter().map(|t| t.file_len).sum::<u64>()
        + std::fs::metadata(&ft_path)?.len();
    if ft_bytes != ntc_bytes {
        bail!(
            "fine-tuned row stores {ft_bytes} bytes against the shipped row's {ntc_bytes} \
             ({}). The latent planes must not change; regenerate with tools/finetune-mlp.sh",
            ft_path.display()
        );
    }
    let ft_decode_ms = bench_ntc(&gpu, &latents, &mlp_ft, w, h, args.iterations)?;
    let ft_planes = decode_ntc(&gpu, &latents, &mlp_ft, w, h)?;
    let ft_metrics = metrics(&ft_planes, &ref_f32, w as usize, h as usize);
    let ft_lane = mean_lane_psnr(&ft_planes, &ref_f32, w as usize * h as usize);
    let pooled_margin = ft_metrics.psnr - ntc_metrics.psnr;
    let lane_margin = ft_lane - ntc_lane;
    // The bar the artifact was accepted against: the probe documents +1.11 dB
    // held out, so anything under +1.0 dB mean-of-lanes means stale weights.
    if pooled_margin <= 0.0 || lane_margin < 1.0 {
        bail!(
            "fine-tuned row misses its documented margin: {pooled_margin:+.3} dB pooled, \
             {lane_margin:+.3} dB mean-of-lanes (bar +1.0 dB). The artifact is stale or \
             trained wrong; regenerate with tools/finetune-mlp.sh"
        );
    }
    rows.push(Row {
        name: "Intel NTC, fine-tuned here".to_string(),
        built: true,
        bytes: ft_bytes,
        psnr: ft_metrics.psnr,
        normal_p99: ft_metrics.normal_p99,
        bbgr: ft_metrics.bbgr,
        encode_ms: None,
        encode_note: "(offline fine-tune)",
        decode_ms: Some(ft_decode_ms),
        decode_note: "",
        vram: Some((ft_bytes, "latents + MLP")),
        shader: true,
    });
    eprintln!(
        "fine-tuned row: {} bytes (identical to shipped), PSNR {:.3} vs {:.3} dB \
         (margin {pooled_margin:+.3} dB pooled, {lane_margin:+.3} dB mean-of-lanes)",
        commas(ft_bytes),
        ft_metrics.psnr,
        ntc_metrics.psnr
    );

    // The block-domain model. Deliberately visible as a gap.
    rows.push(Row::not_built("block-domain model"));

    // One table, sorted by bytes; the unbuilt row stays last.
    rows.sort_by_key(|r| if r.built { r.bytes } else { u64::MAX });

    let machine = format!(
        "{} | Vulkan {} | driver {} | subgroup {} | {} threads",
        gpu.info.device_name,
        gpu.info.api_version,
        gpu.info.driver_version,
        gpu.info.subgroup_size,
        threads()
    );
    let method = format!(
        "michel, {w}x{h}, {CHANNEL_COUNT} channels | byte points: full mip chain ({mip_levels} \
         levels) at 1/1, 1/2 and 1/4 resolution, plus 1/1 with the mip chain dropped | quality: \
         decoded mip 0 against the full-resolution `tex_bin`; 1/2 and 1/4 points bilinearly \
         upsampled to {w}x{h} first | BC: rgbcx {} | NTC decode: {path} f32, {} iters x 3, GPU \
         timestamps",
        args.quality.label(),
        args.iterations
    );
    let answer = answer_paragraph(&rows, ntc_bytes);

    if args.csv {
        print_csv(&rows, uncompressed_bytes);
    } else if args.markdown {
        print_markdown(
            &machine,
            &method,
            &rows,
            &reason,
            uncompressed_bytes,
            ntc_bytes,
            &mlp_path.file_name().unwrap().to_string_lossy(),
            &answer,
        );
    } else {
        println!("device        : {}", gpu.info.device_name);
        println!("api           : Vulkan {}", gpu.info.api_version);
        println!("driver        : {}", gpu.info.driver_version);
        println!("subgroup      : {}", gpu.info.subgroup_size);
        println!("threads       : {}", threads());
        println!("material      : michel, {w}x{h}, {CHANNEL_COUNT} channels");
        println!(
            "byte points   : full mip chain at 1/1, 1/2, 1/4 resolution + 1/1 mip 0 only; \
             quality at mip 0 against the full-resolution reference, halved points upsampled \
             to {w}x{h}"
        );
        println!("BC encoder    : rgbcx 0.1, {}", args.quality.label());
        println!(
            "NTC decode    : {path} ({reason}), {} iters x 3, GPU timestamps",
            args.iterations
        );
        println!();
        print!("{}", table(&rows, uncompressed_bytes));
        println!();
        println!("{answer}");
        println!();
        println!(
            "bytes: uncompressed = five .tex_bin payloads; BC1+BC4 = rgbcx block payload per byte \
             point; NTC = four .bc1 files + mlp_{}.bin",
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
    rows: &[Row],
    reason: &str,
    uncompressed_bytes: u64,
    ntc_bytes: u64,
    mlp_name: &str,
    answer: &str,
) {
    println!("# Bake-off: the same material at matched bytes");
    println!();
    println!("Command: `cargo run --release -p rdna-latent-cli -- bakeoff --markdown`");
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
        let c = r.cells(uncompressed_bytes);
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9]
        );
    }
    println!();
    println!("RD answer: {answer}");
    println!();
    println!("Notes:");
    println!();
    println!(
        "- Table sorted by bytes. Uncompressed is the sum of the five `.tex_bin` payloads. BC1+BC4 \
         is the rgbcx block payload for each byte point: `1/1 full chain` encodes every level, \
         `1/2` and `1/4` are 2x2 box-downsampled from the full-resolution source and carry their \
         own full mip chain, `1/1 mip 0 only` encodes the full-resolution base level and drops the \
         chain. NTC is the four `.bc1` files plus `{mlp_name}`."
    );
    println!(
        "- Quality is always against the full-resolution `tex_bin` reference at mip 0. The `1/2` \
         and `1/4` rows are bilinearly upsampled to full resolution before metrics, so they are \
         scored on what a renderer sampling that asset at full size actually receives. The mip-drop \
         row keeps full-resolution mip-0 quality and loses only the filtered levels."
    );
    println!(
        "- BC1+BC4 packs base colour as one BC1 (`base_r`, `base_g`, `base_b`) and the other ten \
         channels as BC4 (`ao`, `displacement`, `mask_r`, `mask_g`, `metalness`, `normal_x`, \
         `normal_y`, `normal_z`, `roughness`, `thickness`). Quality is measured after decoding the \
         packed blocks."
    );
    println!(
        "- Encode time is the median of three rgbcx runs over all thirteen channels and every mip of \
         that byte point, using parallel block encode; the packed output is identical across runs. \
         NTC is a shipped offline training artifact; its encode is not reproduced in this process, \
         so the cell is `n/a` rather than an estimate. Timing cells are from the run that wrote \
         this file and move between runs; bytes and quality columns do not."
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
        "- No fine-tuned NTC row: `prototypes/finetune-probe` reports a held-out PSNR gain at \
         identical bytes but the repository tracks no fine-tuned MLP weight file, so the weights are \
         not reachable from this command and NTC appears only at its shipped point."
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

/// Answer the only question that matters: the closest BC1+BC4 byte point above
/// NTC's shipped size, compared on PSNR and normal p99. Numbers are read from
/// the measured rows, never estimated.
fn answer_paragraph(rows: &[Row], ntc_bytes: u64) -> String {
    let Some(ntc) = rows.iter().find(|r| r.name.starts_with("Intel NTC")) else {
        return "No NTC row was measured.".to_string();
    };
    let candidate = rows
        .iter()
        .filter(|r| r.built && r.name.starts_with("BC1+BC4") && r.bytes > ntc_bytes)
        .min_by_key(|r| r.bytes);
    let Some(c) = candidate else {
        return format!(
            "No BC1+BC4 byte point lands above NTC's {} bytes.",
            commas(ntc_bytes)
        );
    };
    let psnr_verdict = if c.psnr > ntc.psnr {
        "beats"
    } else {
        "does not beat"
    };
    let p99_verdict = if c.normal_p99 < ntc.normal_p99 {
        "beats"
    } else {
        "does not beat"
    };
    format!(
        "At the byte point closest above NTC's {} bytes ({} at {} bytes), BC1+BC4 {psnr_verdict} \
         NTC on PSNR: {:.3} dB against NTC's {:.3} dB, and {p99_verdict} NTC on normal p99: {:.2} \
         deg against NTC's {:.2} deg.",
        commas(ntc_bytes),
        c.name,
        commas(c.bytes),
        c.psnr,
        ntc.psnr,
        c.normal_p99,
        ntc.normal_p99
    )
}

/// CSV rows for plotting: one header line, then one line per measured row.
/// Unbuilt rows carry empty numeric fields.
fn print_csv(rows: &[Row], uncompressed_bytes: u64) {
    println!("name,bytes,ratio,psnr_db,normal_p99_deg,bbgr,encode_ms,decode_ms,vram_bytes,shader");
    for r in rows {
        if !r.built {
            println!("{},,,,,,,,,", r.name);
            continue;
        }
        println!(
            "{},{},{:.6},{:.3},{:.2},{:.4},{},{},{},{}",
            r.name,
            r.bytes,
            r.ratio(uncompressed_bytes),
            r.psnr,
            r.normal_p99,
            r.bbgr,
            r.encode_ms.map(|v| format!("{v:.1}")).unwrap_or_default(),
            r.decode_ms.map(|v| format!("{v:.3}")).unwrap_or_default(),
            r.vram.map(|(b, _)| b).unwrap_or(0),
            if r.shader { "yes" } else { "no" }
        );
    }
}

fn table(rows: &[Row], uncompressed_bytes: u64) -> String {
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
    let cells: Vec<[String; 10]> = rows.iter().map(|r| r.cells(uncompressed_bytes)).collect();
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
    let line = |row: &[String], s: &mut String| {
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
    let header_cells: [String; 10] = headers.map(String::from);
    line(&header_cells, &mut s);
    for row in &cells {
        line(row, &mut s);
    }
    s
}

pub(crate) fn commas(v: u64) -> String {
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

/// Assemble a measured BC1+BC4 row from its blocks and decoded-mip-0 metrics.
fn bc_row(name: &str, bc: &BcRow, m: Metrics) -> Row {
    Row {
        name: name.to_string(),
        built: true,
        bytes: bc.bytes,
        psnr: m.psnr,
        normal_p99: m.normal_p99,
        bbgr: m.bbgr,
        encode_ms: Some(bc.encode_seconds * 1000.0),
        encode_note: "",
        decode_ms: Some(0.0),
        decode_note: " (TMU)",
        vram: Some((bc.bytes, "blocks")),
        shader: false,
    }
}

pub(crate) fn to_f32(planes: &[Vec<u8>]) -> Vec<Vec<f32>> {
    planes
        .iter()
        .map(|p| p.iter().map(|&v| f32::from(v) / 255.0).collect())
        .collect()
}

/// Number of levels in the full chain down to 1x1 for a `w`x`h` base.
pub(crate) fn mip_chain_levels(w: u32, h: u32) -> u32 {
    let max = w.max(h).max(1);
    32 - max.leading_zeros()
}

/// 2x2 box downsample of every channel plane; odd edges are ignored, which
/// never happens on the power-of-two source here.
pub(crate) fn downsample_planes(planes: &[Vec<u8>], w: u32, h: u32) -> (Vec<Vec<u8>>, u32, u32) {
    let dw = (w / 2).max(1);
    let dh = (h / 2).max(1);
    let mut out = vec![vec![0u8; (dw * dh) as usize]; planes.len()];
    for (c, src) in planes.iter().enumerate() {
        for y in 0..dh as usize {
            for x in 0..dw as usize {
                let mut sum = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sy = (y * 2 + dy).min(h as usize - 1);
                        let sx = (x * 2 + dx).min(w as usize - 1);
                        sum += u32::from(src[sy * w as usize + sx]);
                    }
                }
                out[c][y * dw as usize + x] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (out, dw, dh)
}

/// Bilinear upsample of decoded u8 planes to the reference resolution, in
/// [0,1] f32. This is the resampling a renderer does when it samples a
/// lower-resolution asset at full size.
pub(crate) fn upsample_f32(planes: &[Vec<u8>], sw: u32, sh: u32, w: u32, h: u32) -> Vec<Vec<f32>> {
    let n = w as usize * h as usize;
    let mut out = vec![vec![0.0f32; n]; planes.len()];
    if sw == 0 || sh == 0 || w == 0 || h == 0 {
        return out;
    }
    let sx = f64::from(sw) / f64::from(w);
    let sy = f64::from(sh) / f64::from(h);
    for (c, src) in planes.iter().enumerate() {
        for y in 0..h as usize {
            let fy = ((y as f64 + 0.5) * sy - 0.5).clamp(0.0, f64::from(sh) - 1.0);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh as usize - 1);
            let wy = fy - y0 as f64;
            for x in 0..w as usize {
                let fx = ((x as f64 + 0.5) * sx - 0.5).clamp(0.0, f64::from(sw) - 1.0);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw as usize - 1);
                let wx = fx - x0 as f64;
                let at = |xx: usize, yy: usize| f64::from(src[yy * sw as usize + xx]) / 255.0;
                let top = at(x0, y0) * (1.0 - wx) + at(x1, y0) * wx;
                let bottom = at(x0, y1) * (1.0 - wx) + at(x1, y1) * wx;
                out[c][y * w as usize + x] = (top * (1.0 - wy) + bottom * wy) as f32;
            }
        }
    }
    out
}

pub(crate) fn threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Extract the thirteen material channels from the five RGBA8 mips.
pub(crate) fn reference_planes(files: &[TexBin; 5], level: u32) -> Result<Vec<Vec<u8>>> {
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

pub(crate) struct BcRow {
    pub(crate) bytes: u64,
    pub(crate) encode_seconds: f64,
    /// Mip-0 channels after decoding the packed blocks.
    pub(crate) decoded: Vec<Vec<u8>>,
    /// Per-texture block chains across every encoded mip, base colour first
    /// (BC1) then the ten BC4 channels in `BC4_CHANNELS` order.
    pub(crate) textures: Vec<EncodedTexture>,
}

pub(crate) struct EncodedTexture {
    pub(crate) format: Format,
    pub(crate) levels: Vec<EncodedLevel>,
}

pub(crate) struct EncodedLevel {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) blocks: Vec<u8>,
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
        textures: Vec::new(),
    })
}

/// Median of three rgbcx encodes of a plane set, same policy as the 1/1 chain.
pub(crate) fn encode_planes_median(
    base: &[Vec<u8>],
    w: u32,
    h: u32,
    levels: u32,
    quality: Quality,
) -> Result<BcRow> {
    let mut samples = Vec::with_capacity(3);
    let mut first: Option<BcRow> = None;
    for _ in 0..3 {
        let row = encode_planes_chain(base, w, h, levels, quality)?;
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

/// Encode a plane set from `w`x`h` down through `levels` mip levels, each
/// lower level produced by a 2x2 box downsample of the one above. Bytes cover
/// every level; `decoded` is the mip-0 BC1+BC4 decode.
pub(crate) fn encode_planes_chain(
    base: &[Vec<u8>],
    w0: u32,
    h0: u32,
    levels: u32,
    quality: Quality,
) -> Result<BcRow> {
    let mut planes = base.to_vec();
    let (mut w, mut h) = (w0, h0);
    let mut bytes = 0u64;
    let mut encode_seconds = 0.0;
    let mut decoded: Option<Vec<Vec<u8>>> = None;
    let mut textures: Vec<EncodedTexture> = Vec::with_capacity(1 + BC4_CHANNELS.len());
    textures.push(EncodedTexture {
        format: Format::Bc1,
        levels: Vec::with_capacity(levels as usize),
    });
    for _ in &BC4_CHANNELS {
        textures.push(EncodedTexture {
            format: Format::Bc4,
            levels: Vec::with_capacity(levels as usize),
        });
    }

    for level in 0..levels {
        let n = w as usize * h as usize;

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

        textures[0].levels.push(EncodedLevel {
            width: w,
            height: h,
            blocks,
        });

        // BC4: every scalar channel, including the three normal components.
        for (channel_slot, &c) in BC4_CHANNELS.iter().enumerate() {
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
            textures[1 + channel_slot].levels.push(EncodedLevel {
                width: w,
                height: h,
                blocks,
            });
        }

        if level + 1 < levels {
            let (next, nw, nh) = downsample_planes(&planes, w, h);
            planes = next;
            w = nw;
            h = nh;
        }
    }

    Ok(BcRow {
        bytes,
        encode_seconds,
        decoded: decoded.expect("at least one level"),
        textures,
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

pub(crate) struct Metrics {
    pub(crate) psnr: f64,
    pub(crate) normal_p99: f64,
    pub(crate) bbgr: f64,
}

/// Mean of the per-channel PSNRs. Differs from `metrics.psnr`, which pools the
/// error over all channels and is therefore dominated by the worst one.
pub(crate) fn mean_lane_psnr(decoded: &[Vec<f32>], reference: &[Vec<f32>], n: usize) -> f64 {
    let mut sum = 0.0f64;
    for (d, r) in decoded.iter().zip(reference) {
        let mut sse = 0.0f64;
        for i in 0..n {
            let e = f64::from(d[i] - r[i]);
            sse += e * e;
        }
        let mse = sse / n as f64;
        sum += if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (1.0 / mse).log10()
        };
    }
    sum / CHANNEL_COUNT as f64
}

pub(crate) fn metrics(decoded: &[Vec<f32>], reference: &[Vec<f32>], w: usize, h: usize) -> Metrics {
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

pub(crate) fn unit_normal(x: f32, y: f32, z: f32) -> [f64; 3] {
    let v = [
        2.0 * f64::from(x) - 1.0,
        2.0 * f64::from(y) - 1.0,
        2.0 * f64::from(z) - 1.0,
    ];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / l, v[1] / l, v[2] / l]
}

pub(crate) fn normal_p99(decoded: &[Vec<f32>], reference: &[Vec<f32>], n: usize) -> f64 {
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
/// definition as `bakeoff_cpu::metrics`.
pub(crate) fn bbgr(decoded: &[Vec<f32>], reference: &[Vec<f32>], w: usize, h: usize) -> f64 {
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

    #[test]
    fn downsample_averages_2x2() {
        let src = vec![vec![0u8, 10, 20, 30, 40, 50, 60, 70]];
        let (out, w, h) = downsample_planes(&src, 4, 2);
        assert_eq!((w, h), (2, 1));
        assert_eq!(out[0], vec![25, 45]);
    }

    #[test]
    fn upsample_constant_survives() {
        let src = vec![vec![128u8; 4]];
        let up = upsample_f32(&src, 2, 2, 8, 8);
        assert!(up[0].iter().all(|&v| (v - 128.0 / 255.0).abs() < 1e-6));
    }

    #[test]
    fn mip_chain_levels_reach_one() {
        assert_eq!(mip_chain_levels(4096, 4096), 13);
        assert_eq!(mip_chain_levels(2048, 2048), 12);
        assert_eq!(mip_chain_levels(1024, 1024), 11);
        assert_eq!(mip_chain_levels(1, 1), 1);
    }

    fn built(name: &str, bytes: u64, psnr: f64, p99: f64) -> Row {
        Row {
            name: name.to_string(),
            built: true,
            bytes,
            psnr,
            normal_p99: p99,
            bbgr: 0.9,
            encode_ms: Some(1.0),
            encode_note: "",
            decode_ms: Some(0.0),
            decode_note: "",
            vram: Some((bytes, "blocks")),
            shader: false,
        }
    }

    #[test]
    fn answer_picks_the_closest_bc_point_above_ntc() {
        let mut ntc = built("Intel NTC shipped", 100, 33.0, 21.0);
        ntc.encode_ms = None;
        let rows = vec![
            built("BC1+BC4 1/4 full chain", 50, 30.0, 30.0),
            built("BC1+BC4 1/2 full chain", 120, 36.0, 10.0),
            built("BC1+BC4 1/1 mip 0 only", 200, 42.0, 5.0),
            ntc,
        ];
        let answer = answer_paragraph(&rows, 100);
        assert!(answer.contains("BC1+BC4 1/2 full chain"), "{answer}");
        assert!(answer.contains("36.000 dB"), "{answer}");
        assert!(answer.contains("33.000 dB"), "{answer}");
        assert!(answer.contains("beats NTC on PSNR"), "{answer}");
        assert!(answer.contains("beats NTC on normal p99"), "{answer}");
    }

    #[test]
    fn unbuilt_row_formats_as_not_built() {
        let row = Row::not_built("block-domain model");
        let cells = row.cells(1000);
        assert_eq!(cells[0], "block-domain model");
        assert!(cells[1..].iter().all(|c| c == "not built"));
    }
}
