//! `ntc corpus` — the pinned real-material benchmark corpus.
//!
//! Reads `tools/corpus-manifest.tsv`, loads every material from the gitignored
//! data dir, encodes the 13-channel layout to BC1+BC4 with the same rgbcx
//! settings and metrics as `ntc bakeoff`, and reports quality, raw BC bytes,
//! `zstd -19` split-stream bytes and lossless-mode (NTCL) bytes.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Args;
use rdna_latent::data::data_dir;
use rdna_latent::material::{Material, CHANNEL_COUNT};
use rgbcx::Format;

use crate::bakeoff::{
    commas, encode_planes_chain, metrics, mip_chain_levels, to_f32, BcQualityArg, BcRow,
    EncodedTexture,
};
use crate::lossless;

#[derive(Args)]
pub struct CorpusArgs {
    /// Manifest path (defaults to tools/corpus-manifest.tsv in the repo).
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Data root (contains corpus/). Defaults to $RDNA_LATENT_DATA or ./data.
    #[arg(long)]
    data: Option<PathBuf>,
    /// rgbcx search effort for the BC1/BC4 encode.
    #[arg(long, value_enum, default_value_t = BcQualityArg::Balanced)]
    quality: BcQualityArg,
    /// Print the generated docs/CORPUS.md markdown instead of the console table.
    #[arg(long)]
    markdown: bool,
    /// Write the generated markdown report to this file (implies --markdown).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Only run materials whose source:asset contains this substring.
    #[arg(long)]
    filter: Option<String>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct ManifestRow {
    source: String,
    asset_id: String,
    category: String,
    resolution: String,
    map: String,
    url: String,
    checksum: String,
    bytes: u64,
    dest: String,
}

const MANIFEST_HEADER: &str =
    "source\tasset_id\tcategory\tresolution\tmap\turl\tchecksum\tbytes\tdest";

pub(crate) fn parse_manifest(text: &str) -> Result<Vec<ManifestRow>> {
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header = lines.next().context("empty corpus manifest")?;
    if header != MANIFEST_HEADER {
        bail!("unexpected manifest header: expected {MANIFEST_HEADER:?}, got {header:?}");
    }
    let mut rows = Vec::new();
    for (n, line) in lines.enumerate() {
        let line_no = n + 2;
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 9 {
            bail!(
                "manifest line {line_no}: expected 9 tab-separated columns, got {}",
                fields.len()
            );
        }
        let bytes: u64 = fields[7].parse().with_context(|| {
            format!(
                "manifest line {line_no}: invalid byte count {:?}",
                fields[7]
            )
        })?;
        let checksum = fields[6];
        if !(checksum.starts_with("md5:") || checksum.starts_with("sha256:")) {
            bail!("manifest line {line_no}: checksum must start with md5: or sha256:");
        }
        if !(fields[0] == "polyhaven" || fields[0] == "ambientcg") {
            bail!("manifest line {line_no}: unknown source {:?}", fields[0]);
        }
        if fields[5].is_empty() || fields[8].is_empty() {
            bail!("manifest line {line_no}: URL and destination are required");
        }
        rows.push(ManifestRow {
            source: fields[0].to_string(),
            asset_id: fields[1].to_string(),
            category: fields[2].to_string(),
            resolution: fields[3].to_string(),
            map: fields[4].to_string(),
            url: fields[5].to_string(),
            checksum: checksum.to_string(),
            bytes,
            dest: fields[8].to_string(),
        });
    }
    if rows.is_empty() {
        bail!("corpus manifest has no rows");
    }
    Ok(rows)
}

pub(crate) struct MaterialSpec {
    source: String,
    pub(crate) asset_id: String,
    category: String,
    resolution: String,
    rows: Vec<ManifestRow>,
}

pub(crate) fn group_materials(rows: &[ManifestRow]) -> Vec<MaterialSpec> {
    let mut order: Vec<(String, String, String)> = Vec::new();
    let mut grouped: BTreeMap<(String, String, String), Vec<ManifestRow>> = BTreeMap::new();
    for row in rows {
        let key = (
            row.source.clone(),
            row.asset_id.clone(),
            row.resolution.clone(),
        );
        if !grouped.contains_key(&key) {
            order.push(key.clone());
        }
        grouped.entry(key).or_default().push(row.clone());
    }
    order
        .into_iter()
        .map(|key| {
            let rows = grouped.remove(&key).expect("grouped above");
            MaterialSpec {
                source: key.0,
                asset_id: key.1,
                category: rows[0].category.clone(),
                resolution: key.2,
                rows,
            }
        })
        .collect()
}

struct Image {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

fn decode_image(path: &Path) -> Result<Image> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" => decode_jpeg(&bytes),
        "png" => decode_png(&bytes),
        other => bail!(
            "unsupported image extension '{other}' in {}",
            path.display()
        ),
    }
}

fn decode_jpeg(bytes: &[u8]) -> Result<Image> {
    let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(bytes));
    let pixels = decoder
        .decode()
        .map_err(|e| anyhow::anyhow!("JPEG decode failed: {e}"))?;
    let info = decoder.info().context("JPEG has no frame info")?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    let texels = width as usize * height as usize;
    let channels = pixels.len() / texels.max(1);
    let rgb = match channels {
        1 => pixels.iter().flat_map(|&g| [g, g, g]).collect(),
        3 => pixels,
        4 => pixels
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        n => bail!("unsupported JPEG decoded channel count {n}"),
    };
    if rgb.len() != width as usize * height as usize * 3 {
        bail!(
            "JPEG decoded to {} bytes, expected {}x{} RGB",
            rgb.len(),
            width,
            height
        );
    }
    Ok(Image { width, height, rgb })
}

fn decode_png(bytes: &[u8]) -> Result<Image> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().context("PNG header")?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).context("PNG frame")?;
    let width = info.width;
    let height = info.height;
    let data = &buf[..info.buffer_size()];
    let rgb: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => data.to_vec(),
        png::ColorType::Rgba => data
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        png::ColorType::Grayscale => data.iter().flat_map(|&g| [g, g, g]).collect(),
        png::ColorType::GrayscaleAlpha => data
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0]])
            .collect(),
        png::ColorType::Indexed => bail!("PNG palette was not expanded"),
    };
    if rgb.len() != width as usize * height as usize * 3 {
        bail!(
            "PNG decoded to {} bytes, expected {}x{} RGB",
            rgb.len(),
            width,
            height
        );
    }
    Ok(Image { width, height, rgb })
}

fn check_dims(mat: &Material, img: &Image, map: &str) -> Result<()> {
    if img.width != mat.width || img.height != mat.height {
        bail!(
            "{}: map {map} is {}x{}, expected {}x{}",
            mat.name,
            img.width,
            img.height,
            mat.width,
            mat.height
        );
    }
    Ok(())
}

fn apply_rgb(mat: &mut Material, img: &Image, names: [&str; 3], map: &str) -> Result<()> {
    check_dims(mat, img, map)?;
    for (component, name) in names.iter().enumerate() {
        let idx = Material::channel_index(name)
            .with_context(|| format!("unknown material channel {name}"))?;
        let plane = &mut mat.planes[idx];
        for (dst, px) in plane.iter_mut().zip(img.rgb.chunks_exact(3)) {
            *dst = px[component];
        }
    }
    Ok(())
}

fn apply_scalar(mat: &mut Material, img: &Image, name: &str, map: &str) -> Result<()> {
    check_dims(mat, img, map)?;
    let idx = Material::channel_index(name)
        .with_context(|| format!("unknown material channel {name}"))?;
    let plane = &mut mat.planes[idx];
    for (dst, px) in plane.iter_mut().zip(img.rgb.chunks_exact(3)) {
        *dst = px[0];
    }
    Ok(())
}

fn expected_side(resolution: &str) -> Option<u32> {
    match resolution {
        "2k" => Some(2048),
        "4k" => Some(4096),
        _ => None,
    }
}

pub(crate) fn load_material(spec: &MaterialSpec, corpus_root: &Path) -> Result<(Material, usize)> {
    let name = format!("{}:{}", spec.source, spec.asset_id);
    match spec.source.as_str() {
        "polyhaven" => {
            let mut maps: BTreeMap<String, Image> = BTreeMap::new();
            for row in &spec.rows {
                let path = corpus_root.join(&row.dest);
                if !path.is_file() {
                    bail!(
                        "missing corpus data for {} map {}: {} (run tools/fetch-bench-data.sh)",
                        name,
                        row.map,
                        path.display()
                    );
                }
                let img = decode_image(&path)
                    .with_context(|| format!("decoding {} ({})", path.display(), row.map))?;
                maps.insert(row.map.clone(), img);
            }
            let dims = maps
                .values()
                .next()
                .with_context(|| format!("no maps listed for {name}"))?;
            let (w, h) = (dims.width, dims.height);
            let mut mat = Material::with_defaults(&name, w, h);
            if let Some(img) = maps.get("Diffuse") {
                apply_rgb(&mut mat, img, ["base_r", "base_g", "base_b"], "Diffuse")?;
            }
            if let Some(img) = maps.get("nor_gl") {
                apply_rgb(
                    &mut mat,
                    img,
                    ["normal_x", "normal_y", "normal_z"],
                    "nor_gl",
                )?;
            }
            if let Some(img) = maps.get("arm") {
                apply_rgb(&mut mat, img, ["ao", "roughness", "metalness"], "arm")?;
            }
            if let Some(img) = maps.get("Rough") {
                apply_scalar(&mut mat, img, "roughness", "Rough")?;
            }
            if let Some(img) = maps.get("AO") {
                apply_scalar(&mut mat, img, "ao", "AO")?;
            }
            if let Some(img) = maps.get("Metal") {
                apply_scalar(&mut mat, img, "metalness", "Metal")?;
            }
            if let Some(img) = maps.get("Displacement") {
                apply_scalar(&mut mat, img, "displacement", "Displacement")?;
            }
            if let Some(img) = maps.get("Mask") {
                apply_rgb(&mut mat, img, ["mask_r", "mask_g", "thickness"], "Mask")?;
            }
            validate_material(spec, &mat)?;
            let maps = maps.len();
            Ok((mat, maps))
        }
        "ambientcg" => {
            let row = spec
                .rows
                .iter()
                .find(|r| r.map == "zip")
                .with_context(|| format!("no archive row for {name}"))?;
            let dir = corpus_root.join(&row.dest);
            if !dir.is_dir() {
                bail!(
                    "missing corpus data for {}: {} (run tools/fetch-bench-data.sh)",
                    name,
                    dir.display()
                );
            }
            let prefix = format!(
                "{}_{}-JPG_",
                spec.asset_id,
                spec.resolution.to_ascii_uppercase()
            );
            let mut files: BTreeMap<String, PathBuf> = BTreeMap::new();
            for entry in
                std::fs::read_dir(&dir).with_context(|| format!("reading {}", dir.display()))?
            {
                let entry = entry?;
                let file_name = entry.file_name();
                let file_name = file_name.to_string_lossy();
                if let Some(rest) = file_name.strip_prefix(&prefix) {
                    if let Some(map) = rest.strip_suffix(".jpg") {
                        files.insert(map.to_string(), entry.path());
                    }
                }
            }
            let color_path = files.get("Color").with_context(|| {
                format!(
                    "missing Color map in {} (expected {}Color.jpg; run tools/fetch-bench-data.sh)",
                    dir.display(),
                    prefix
                )
            })?;
            let color = decode_image(color_path)
                .with_context(|| format!("decoding {}", color_path.display()))?;
            let (w, h) = (color.width, color.height);
            let mut mat = Material::with_defaults(&name, w, h);
            apply_rgb(&mut mat, &color, ["base_r", "base_g", "base_b"], "Color")?;
            if let Some(path) = files.get("NormalGL") {
                let img =
                    decode_image(path).with_context(|| format!("decoding {}", path.display()))?;
                apply_rgb(
                    &mut mat,
                    &img,
                    ["normal_x", "normal_y", "normal_z"],
                    "NormalGL",
                )?;
            }
            if let Some(path) = files.get("Roughness") {
                let img =
                    decode_image(path).with_context(|| format!("decoding {}", path.display()))?;
                apply_scalar(&mut mat, &img, "roughness", "Roughness")?;
            }
            if let Some(path) = files.get("AmbientOcclusion") {
                let img =
                    decode_image(path).with_context(|| format!("decoding {}", path.display()))?;
                apply_scalar(&mut mat, &img, "ao", "AmbientOcclusion")?;
            }
            if let Some(path) = files.get("Displacement") {
                let img =
                    decode_image(path).with_context(|| format!("decoding {}", path.display()))?;
                apply_scalar(&mut mat, &img, "displacement", "Displacement")?;
            }
            if let Some(path) = files.get("Metalness") {
                let img =
                    decode_image(path).with_context(|| format!("decoding {}", path.display()))?;
                apply_scalar(&mut mat, &img, "metalness", "Metalness")?;
            }
            validate_material(spec, &mat)?;
            let maps = files
                .keys()
                .filter(|k| {
                    matches!(
                        k.as_str(),
                        "Color"
                            | "NormalGL"
                            | "Roughness"
                            | "AmbientOcclusion"
                            | "Displacement"
                            | "Metalness"
                    )
                })
                .count();
            Ok((mat, maps))
        }
        other => bail!("unknown corpus source {other:?}"),
    }
}

fn validate_material(spec: &MaterialSpec, mat: &Material) -> Result<()> {
    if let Some(side) = expected_side(&spec.resolution) {
        if mat.width.max(mat.height) != side {
            bail!(
                "{}: manifest says {} but maps are {}x{}",
                mat.name,
                spec.resolution,
                mat.width,
                mat.height
            );
        }
    }
    if mat.planes.len() != CHANNEL_COUNT {
        bail!("{}: expected {CHANNEL_COUNT} channel planes", mat.name);
    }
    Ok(())
}

/// `zstd -19` over the endpoint and index streams of every BC texture, kept
/// apart. One stream per texture across its full mip chain, matching the
/// `zstd -19 split` baseline in `docs/LOSSLESS.md`.
fn zstd19_split_bytes(textures: &[EncodedTexture]) -> Result<u64> {
    use rayon::prelude::*;
    let sizes: Vec<u64> = textures
        .par_iter()
        .map(|texture| -> Result<u64> {
            let mut all = Vec::new();
            for level in &texture.levels {
                all.extend_from_slice(&level.blocks);
            }
            let split = if texture.format == Format::Bc1 { 4 } else { 2 };
            let blocks = all.len() / 8;
            let mut endpoints = Vec::with_capacity(blocks * split);
            let mut indices = Vec::with_capacity(blocks * (8 - split));
            for block in all.chunks_exact(8) {
                endpoints.extend_from_slice(&block[..split]);
                indices.extend_from_slice(&block[split..]);
            }
            let ends = zstd::bulk::compress(&endpoints, 19)
                .context("zstd -19 endpoint stream")?
                .len() as u64;
            let idx = zstd::bulk::compress(&indices, 19)
                .context("zstd -19 index stream")?
                .len() as u64;
            Ok(ends + idx)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(sizes.into_iter().sum())
}

fn lossless_mode_bytes(row: &BcRow) -> Result<u64> {
    lossless::encoded_size(&row.textures)
}

struct MaterialResult {
    name: String,
    category: String,
    resolution: String,
    maps: usize,
    raw_bc_bytes: u64,
    psnr: f64,
    normal_p99: f64,
    bbgr: f64,
    zstd_split_bytes: u64,
    lossless_bytes: u64,
}

impl MaterialResult {
    fn saved_vs_raw(&self) -> f64 {
        100.0 * (1.0 - self.lossless_bytes as f64 / self.raw_bc_bytes as f64)
    }
    fn saved_vs_zstd(&self) -> f64 {
        100.0 * (1.0 - self.lossless_bytes as f64 / self.zstd_split_bytes as f64)
    }
}

fn default_manifest_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/corpus-manifest.tsv")
}

fn machine_line() -> String {
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("model name"))
                .and_then(|line| line.split_once(':'))
                .map(|(_, v)| v.trim().to_string())
        })
        .unwrap_or_else(|| "unknown CPU".to_string());
    let kernel = std::process::Command::new("uname")
        .arg("-srm")
        .output()
        .ok()
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown kernel".to_string());
    format!("{cpu} | {} threads | {kernel}", crate::bakeoff::threads())
}

fn git_commit() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn date_line() -> String {
    std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%d %H:%M UTC"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

pub fn run(args: CorpusArgs) -> Result<()> {
    let manifest_path = args.manifest.clone().unwrap_or_else(default_manifest_path);
    let text = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("reading manifest {}", manifest_path.display()))?;
    let rows = parse_manifest(&text)?;
    let mut specs = group_materials(&rows);
    if let Some(filter) = &args.filter {
        specs.retain(|s| format!("{}:{}", s.source, s.asset_id).contains(filter));
        if specs.is_empty() {
            bail!("no corpus material matches filter {filter:?}");
        }
    }
    let data_root = args.data.clone().unwrap_or_else(data_dir);
    let corpus_root = data_root.join("corpus");

    // Fail before any expensive work if the corpus is not fetched.
    if !corpus_root.is_dir() {
        bail!(
            "corpus data directory not found at {} (run tools/fetch-bench-data.sh)",
            corpus_root.display()
        );
    }
    for spec in &specs {
        let first = spec
            .rows
            .first()
            .with_context(|| format!("no rows for {}", spec.asset_id))?;
        let path = corpus_root.join(&first.dest);
        if !path.exists() {
            bail!(
                "missing corpus data for {}: {} (run tools/fetch-bench-data.sh)",
                spec.asset_id,
                path.display()
            );
        }
    }

    let quality = rgbcx::Quality::from(args.quality);
    let mut results = Vec::with_capacity(specs.len());
    for spec in &specs {
        let started = Instant::now();
        let (material, maps) = load_material(spec, &corpus_root)?;
        let levels = mip_chain_levels(material.width, material.height);
        let t0 = Instant::now();
        let bc = encode_planes_chain(
            &material.planes,
            material.width,
            material.height,
            levels,
            quality,
        )
        .with_context(|| format!("BC encode of {}", material.name))?;
        let t_bc = t0.elapsed().as_secs_f64();
        let reference = to_f32(&material.planes);
        let decoded = to_f32(&bc.decoded);
        let t1 = Instant::now();
        let m = metrics(
            &decoded,
            &reference,
            material.width as usize,
            material.height as usize,
        );
        let t_metrics = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let zstd_split_bytes = zstd19_split_bytes(&bc.textures)
            .with_context(|| format!("zstd -19 split of {}", material.name))?;
        let t_zstd = t2.elapsed().as_secs_f64();
        let t3 = Instant::now();
        let lossless_bytes = lossless_mode_bytes(&bc)
            .with_context(|| format!("lossless-mode encode of {}", material.name))?;
        let t_lossless = t3.elapsed().as_secs_f64();
        eprintln!(
            "  {:34} {:>9} raw BC  {:>7.3} dB  {:>5.2} deg  {:>6.4} BBGR  ({:.1}s: bc {:.1} metrics {:.1} zstd {:.1} lossless {:.1})",
            material.name,
            commas(bc.bytes),
            m.psnr,
            m.normal_p99,
            m.bbgr,
            started.elapsed().as_secs_f64(),
            t_bc,
            t_metrics,
            t_zstd,
            t_lossless
        );
        results.push(MaterialResult {
            name: material.name,
            category: spec.category.clone(),
            resolution: spec.resolution.clone(),
            maps,
            raw_bc_bytes: bc.bytes,
            psnr: m.psnr,
            normal_p99: m.normal_p99,
            bbgr: m.bbgr,
            zstd_split_bytes,
            lossless_bytes,
        });
    }

    let report = if args.markdown || args.out.is_some() {
        markdown_report(&results, &manifest_path, &args)
    } else {
        console_report(&results, &args)
    };
    if let Some(out) = &args.out {
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(out, &report).with_context(|| format!("writing {}", out.display()))?;
        eprintln!("wrote {}", out.display());
    } else {
        print!("{report}");
    }
    Ok(())
}

fn console_report(results: &[MaterialResult], args: &CorpusArgs) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "corpus: {} materials | rgbcx {} | raw BC + zstd -19 split + lossless mode\n",
        results.len(),
        args.quality.label()
    ));
    out.push_str(&format!(
        "{:<34} {:<10} {:>4} {:>10} {:>8} {:>6} {:>7} {:>11} {:>11} {:>8} {:>8}\n",
        "material",
        "category",
        "res",
        "raw BC",
        "PSNR",
        "n.p99",
        "BBGR",
        "zstd-19 spl",
        "lossless",
        "vs raw",
        "vs zstd"
    ));
    for r in results {
        out.push_str(&format!(
            "{:<34} {:<10} {:>4} {:>10} {:>8.3} {:>6.2} {:>7.4} {:>11} {:>11} {:>7.1}% {:>7.1}%\n",
            r.name,
            r.category,
            r.resolution,
            commas(r.raw_bc_bytes),
            r.psnr,
            r.normal_p99,
            r.bbgr,
            commas(r.zstd_split_bytes),
            commas(r.lossless_bytes),
            r.saved_vs_raw(),
            r.saved_vs_zstd()
        ));
    }
    let agg = Aggregate::from(results);
    out.push_str(&format!(
        "corpus totals: raw BC {} B | zstd -19 split {} B | lossless {} B | saved vs raw {:.1}% | vs zstd split {:.1}%\n",
        commas(agg.raw_bc_bytes),
        commas(agg.zstd_split_bytes),
        commas(agg.lossless_bytes),
        agg.saved_vs_raw(),
        agg.saved_vs_zstd()
    ));
    out.push_str(&format!(
        "mean quality: PSNR {:.3} dB | normal p99 {:.2} deg | BBGR {:.4}\n",
        agg.mean_psnr, agg.mean_normal_p99, agg.mean_bbgr
    ));
    out
}

struct Aggregate {
    raw_bc_bytes: u64,
    zstd_split_bytes: u64,
    lossless_bytes: u64,
    mean_psnr: f64,
    mean_normal_p99: f64,
    mean_bbgr: f64,
}

impl Aggregate {
    fn from(results: &[MaterialResult]) -> Self {
        let n = results.len() as f64;
        Self {
            raw_bc_bytes: results.iter().map(|r| r.raw_bc_bytes).sum(),
            zstd_split_bytes: results.iter().map(|r| r.zstd_split_bytes).sum(),
            lossless_bytes: results.iter().map(|r| r.lossless_bytes).sum(),
            mean_psnr: results.iter().map(|r| r.psnr).sum::<f64>() / n,
            mean_normal_p99: results.iter().map(|r| r.normal_p99).sum::<f64>() / n,
            mean_bbgr: results.iter().map(|r| r.bbgr).sum::<f64>() / n,
        }
    }
    fn saved_vs_raw(&self) -> f64 {
        100.0 * (1.0 - self.lossless_bytes as f64 / self.raw_bc_bytes as f64)
    }
    fn saved_vs_zstd(&self) -> f64 {
        100.0 * (1.0 - self.lossless_bytes as f64 / self.zstd_split_bytes as f64)
    }
}

fn markdown_report(results: &[MaterialResult], manifest_path: &Path, args: &CorpusArgs) -> String {
    let mut out = String::new();
    let command = if args.out.is_some() {
        "cargo run --release -p rdna-latent-cli -- corpus --markdown --out docs/CORPUS.md".to_string()
    } else {
        "cargo run --release -p rdna-latent-cli -- corpus --markdown".to_string()
    };
    out.push_str("# Benchmark corpus: real PBR materials\n\n");
    out.push_str(&format!("Command: `{command}`\n\n"));
    out.push_str(&format!("Commit: `{}`\n\n", git_commit()));
    out.push_str(&format!("Machine: {}\n\n", machine_line()));
    out.push_str(&format!("Date: {}\n\n", date_line()));
    out.push_str(&format!(
        "Manifest: `{}` | {} materials | rgbcx {} | 2K JPG/PNG, four 4K materials | \
         channels: 13 (missing maps use neutral defaults) | BC: one BC1 (base colour) + ten \
         BC4 (other channels), full mip chain, quality at mip 0 against the source maps | \
         lossless mode: NTCL U1 spec, one stream per BC texture | zstd -19 split: endpoints \
         and indices compressed apart per texture\n\n",
        manifest_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy(),
        results.len(),
        args.quality.label(),
    ));
    out.push_str(
        "| material | category | res | maps | raw BC bytes | PSNR (dB) | normal p99 (deg) | BBGR | zstd -19 split | lossless mode | vs raw BC | vs zstd split |\n",
    );
    out.push_str("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in results {
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.3} | {:.2} | {:.4} | {} | {} | {:+.1}% | {:+.1}% |\n",
            r.name,
            r.category,
            r.resolution,
            r.maps,
            commas(r.raw_bc_bytes),
            r.psnr,
            r.normal_p99,
            r.bbgr,
            commas(r.zstd_split_bytes),
            commas(r.lossless_bytes),
            r.saved_vs_raw(),
            r.saved_vs_zstd()
        ));
    }
    let agg = Aggregate::from(results);
    out.push_str(&format!(
        "| **corpus** | {} materials | | | **{}** | **{:.3}** (mean) | **{:.2}** (mean) | **{:.4}** (mean) | **{}** | **{}** | **{:+.1}%** | **{:+.1}%** |\n\n",
        results.len(),
        commas(agg.raw_bc_bytes),
        agg.mean_psnr,
        agg.mean_normal_p99,
        agg.mean_bbgr,
        commas(agg.zstd_split_bytes),
        commas(agg.lossless_bytes),
        agg.saved_vs_raw(),
        agg.saved_vs_zstd(),
    ));
    out.push_str("Notes:\n\n");
    out.push_str(
        "- Raw BC is the rgbcx block payload for all eleven BC textures over the full mip chain \
         (base colour as BC1, the other ten material channels as BC4). Quality is measured after \
         decoding mip 0 and comparing against the source maps; PSNR pools all 13 channels in \
         [0,1], normal p99 is the 99th-percentile normalTS angle, BBGR is the block-boundary \
         gradient ratio (1.0 = no seams).\n",
    );
    out.push_str(
        "- Missing maps use the neutral defaults in `rdna_latent::material::CHANNEL_DEFAULTS`: \
         roughness 1.0, flat normal (0.5, 0.5, 1.0), AO 1.0, metalness/displacement/mask/thickness \
         0, base colour mid grey. ambientCG materials without AO or metalness exercise these \
         defaults.\n",
    );
    out.push_str(
        "- zstd -19 split compresses each texture's endpoint bytes and index bytes separately \
         (BC1 4+4, BC4 2+6) over its whole mip chain. Lossless mode is the NTCL U1 spec encoder \
         from the lossless-mode work: it rebuilds the exact BC texels and stores predictor \
         probabilities plus residuals. Savings are `(1 - lossless / baseline)`.\n",
    );
    out.push_str(
        "- Source assets, authors, licenses and URLs are in `docs/data-sources.md`; pinned URLs, \
         checksums and sizes are in `tools/corpus-manifest.tsv`; `tools/fetch-bench-data.sh` \
         downloads and verifies them into the gitignored `data/corpus`.\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_manifest_parses_and_has_diverse_materials() {
        let text = include_str!("../../../tools/corpus-manifest.tsv");
        let rows = parse_manifest(text).unwrap();
        assert!(rows.len() >= 25, "only {} manifest rows", rows.len());
        assert!(rows
            .iter()
            .all(|r| !r.url.is_empty() && !r.checksum.is_empty() && r.bytes > 0));
        let specs = group_materials(&rows);
        assert!(specs.len() >= 25, "only {} materials", specs.len());
        assert!(
            specs.len() <= 40,
            "{} materials exceeds the 25-40 range",
            specs.len()
        );
        let mut sources = std::collections::BTreeSet::new();
        let mut categories = std::collections::BTreeSet::new();
        let mut resolutions = std::collections::BTreeSet::new();
        for spec in &specs {
            sources.insert(spec.source.as_str());
            categories.insert(spec.category.as_str());
            resolutions.insert(spec.resolution.as_str());
            assert!(!spec.asset_id.is_empty());
        }
        assert!(sources.contains("polyhaven"), "no Poly Haven assets");
        assert!(sources.contains("ambientcg"), "no ambientCG assets");
        assert!(resolutions.contains("2k"), "no 2K assets");
        assert!(resolutions.contains("4k"), "no 4K assets");
        for wanted in [
            "brick", "concrete", "wood", "metal", "fabric", "rock", "ground", "tile", "plaster",
            "organic", "painted", "rust",
        ] {
            assert!(categories.contains(wanted), "category {wanted} missing");
        }
    }

    #[test]
    fn manifest_rejects_bad_rows() {
        assert!(parse_manifest("").is_err());
        assert!(parse_manifest("source\tasset_id\n").is_err());
        let bad = format!(
            "{MANIFEST_HEADER}\npolyhaven\tx\tbrick\t2k\tDiffuse\thttps://x\tsha1:abc\t1\td\n"
        );
        assert!(parse_manifest(&bad).is_err());
        let bad = format!("{MANIFEST_HEADER}\npolyhaven\tx\tbrick\t2k\tDiffuse\thttps://x\tmd5:abc\tnotanumber\td\n");
        assert!(parse_manifest(&bad).is_err());
    }

    #[test]
    fn benchmark_fails_clearly_when_data_is_missing() {
        let manifest = parse_manifest(include_str!("../../../tools/corpus-manifest.tsv")).unwrap();
        let specs = group_materials(&manifest);
        let missing =
            std::env::temp_dir().join(format!("ntc-corpus-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&missing);
        let err = load_material(&specs[0], &missing).unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("missing corpus data")
                && message.contains("tools/fetch-bench-data.sh"),
            "unclear error: {message}"
        );
    }

    #[test]
    fn run_fails_clearly_when_data_dir_is_missing() {
        let missing =
            std::env::temp_dir().join(format!("ntc-corpus-missing-run-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&missing);
        let err = run(CorpusArgs {
            manifest: None,
            data: Some(missing),
            quality: BcQualityArg::default(),
            markdown: false,
            out: None,
            filter: None,
        })
        .unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("corpus data directory not found")
                && message.contains("tools/fetch-bench-data.sh"),
            "unclear error: {message}"
        );
    }

    #[test]
    fn aggregate_savings_use_the_totals() {
        let rows = vec![
            MaterialResult {
                name: "polyhaven:a".into(),
                category: "brick".into(),
                resolution: "2k".into(),
                maps: 4,
                raw_bc_bytes: 100,
                psnr: 30.0,
                normal_p99: 10.0,
                bbgr: 0.9,
                zstd_split_bytes: 80,
                lossless_bytes: 60,
            },
            MaterialResult {
                name: "ambientcg:b".into(),
                category: "wood".into(),
                resolution: "2k".into(),
                maps: 1,
                raw_bc_bytes: 300,
                psnr: 40.0,
                normal_p99: 20.0,
                bbgr: 1.0,
                zstd_split_bytes: 200,
                lossless_bytes: 180,
            },
        ];
        let agg = Aggregate::from(&rows);
        assert_eq!(agg.raw_bc_bytes, 400);
        assert_eq!(agg.lossless_bytes, 240);
        assert!((agg.saved_vs_raw() - 40.0).abs() < 1e-9);
        assert!((agg.saved_vs_zstd() - 14.285714).abs() < 1e-5);
        assert!((agg.mean_psnr - 35.0).abs() < 1e-9);
    }
}
