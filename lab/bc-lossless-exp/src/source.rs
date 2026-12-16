//! Builds the reference BC block streams for michel and the 36-material corpus.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use latent_texture::material::{Material, CHANNEL_COUNT};
use latent_texture::texbin::{mip_dims, TexBin};
use bc_lossless::{Format, Level};
use rgbcx::{Format as RgbcxFormat, Quality};

#[derive(Clone, Debug)]
pub struct CachedTexture {
    pub name: String,
    pub channel: String,
    pub format: Format,
    pub levels: Vec<Level>,
}

#[derive(Clone, Debug)]
pub struct MaterialStream {
    pub name: String,
    pub set: String,
    pub split: String,
    pub textures: Vec<CachedTexture>,
}

fn compress(format: Format, width: u32, height: u32, planes: &[u8]) -> Result<Level> {
    let n = width as usize * height as usize;
    let (rgbcx, channels) = match format {
        Format::Bc1 => (RgbcxFormat::Bc1, 3),
        Format::Bc4 => (RgbcxFormat::Bc4, 1),
    };
    let mut rgba = vec![0u8; n * 4];
    for i in 0..n {
        rgba[i * 4..i * 4 + channels].copy_from_slice(&planes[i * channels..][..channels]);
        rgba[i * 4 + 3] = 255;
    }
    let blocks = rgbcx::encode_parallel(width, height, &rgba, rgbcx, Quality::Balanced)
        .map_err(|e| anyhow!("rgbcx {width}x{height}: {e}"))?;
    Ok(Level {
        width,
        height,
        blocks,
    })
}

/// michel: one BC1 base colour and one BC4 for every other material channel.
pub fn build_michel(data: &Path) -> Result<MaterialStream> {
    let files = (0..5)
        .map(|i| {
            let path = data.join(format!("models/michel/uncompressed/tex{i}.tex_bin"));
            TexBin::open(&path).with_context(|| format!("opening {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut groups: Vec<(String, Format, Vec<usize>)> =
        vec![("base".into(), Format::Bc1, vec![1, 2, 3])];
    for (c, channel) in latent_texture::material::CHANNELS.iter().enumerate() {
        if !(1..=3).contains(&c) {
            groups.push((channel.name.into(), Format::Bc4, vec![c]));
        }
    }
    let mut textures: Vec<CachedTexture> = groups
        .iter()
        .map(|(name, format, _)| CachedTexture {
            name: format!("michel-{name}"),
            channel: name.clone(),
            format: *format,
            levels: Vec::new(),
        })
        .collect();
    for level in 0..files[0].mip_count {
        let (w, h) = mip_dims(files[0].width, files[0].height, level);
        let mips = files
            .iter()
            .map(|f| f.read_mip(level))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for (texture, (_, format, channels)) in textures.iter_mut().zip(&groups) {
            let planes: Vec<u8> = (0..w as usize * h as usize)
                .flat_map(|i| {
                    channels
                        .iter()
                        .map(|&c| {
                            mips[latent_texture::material::CHANNELS[c].texture]
                                [i * 4 + latent_texture::material::CHANNELS[c].component]
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            texture.chain_push(compress(*format, w, h, &planes)?);
        }
    }
    Ok(MaterialStream {
        name: "michel".into(),
        set: "michel".into(),
        split: "michel".into(),
        textures,
    })
}

impl CachedTexture {
    fn chain_push(&mut self, level: Level) {
        self.levels.push(level);
    }
}

// --- corpus loading (same maps and defaults as `ntc corpus`) -------------

#[derive(Clone, Debug)]
struct ManifestRow {
    source: String,
    asset_id: String,
    category: String,
    resolution: String,
    map: String,
    dest: String,
}

const MANIFEST_HEADER: &str =
    "source\tasset_id\tcategory\tresolution\tmap\turl\tchecksum\tbytes\tdest";

fn parse_manifest(text: &str) -> Result<Vec<ManifestRow>> {
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header = lines.next().context("empty corpus manifest")?;
    if header != MANIFEST_HEADER {
        bail!("unexpected manifest header");
    }
    let mut rows = Vec::new();
    for (n, line) in lines.enumerate() {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 9 {
            bail!("manifest line {}: expected 9 columns", n + 2);
        }
        rows.push(ManifestRow {
            source: fields[0].to_string(),
            asset_id: fields[1].to_string(),
            category: fields[2].to_string(),
            resolution: fields[3].to_string(),
            map: fields[4].to_string(),
            dest: fields[8].to_string(),
        });
    }
    if rows.is_empty() {
        bail!("corpus manifest has no rows");
    }
    Ok(rows)
}

pub struct MaterialSpec {
    source: String,
    asset_id: String,
    category: String,
    resolution: String,
    rows: Vec<ManifestRow>,
}

impl MaterialSpec {
    pub fn name(&self) -> String {
        format!("{}:{}", self.source, self.asset_id)
    }
}

fn group_materials(rows: &[ManifestRow]) -> Vec<MaterialSpec> {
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
        other => bail!("unsupported image extension '{other}'"),
    }
}

fn decode_jpeg(bytes: &[u8]) -> Result<Image> {
    let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(bytes));
    let pixels = decoder
        .decode()
        .map_err(|e| anyhow!("JPEG decode failed: {e}"))?;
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
        n => bail!("unsupported JPEG channel count {n}"),
    };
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

fn load_material(spec: &MaterialSpec, corpus_root: &Path) -> Result<Material> {
    let name = spec.name();
    match spec.source.as_str() {
        "polyhaven" => {
            let mut maps: BTreeMap<String, Image> = BTreeMap::new();
            for row in &spec.rows {
                let path = corpus_root.join(&row.dest);
                if !path.is_file() {
                    bail!(
                        "missing corpus data for {} map {}: {}",
                        name,
                        row.map,
                        path.display()
                    );
                }
                let img = decode_image(&path)
                    .with_context(|| format!("decoding {} ({})", path.display(), row.map))?;
                maps.insert(row.map.clone(), img);
            }
            let dims = maps.values().next().context("no maps")?;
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
            if let Some(side) = expected_side(&spec.resolution) {
                if mat.width.max(mat.height) != side {
                    bail!(
                        "{}: expected {side}px, got {}x{}",
                        name,
                        mat.width,
                        mat.height
                    );
                }
            }
            Ok(mat)
        }
        "ambientcg" => {
            let row = spec
                .rows
                .iter()
                .find(|r| r.map == "zip")
                .context("no archive row")?;
            let dir = corpus_root.join(&row.dest);
            if !dir.is_dir() {
                bail!("missing corpus data for {}: {}", name, dir.display());
            }
            let prefix = format!(
                "{}_{}-JPG_",
                spec.asset_id,
                spec.resolution.to_ascii_uppercase()
            );
            let mut files: BTreeMap<String, PathBuf> = BTreeMap::new();
            for entry in std::fs::read_dir(&dir)? {
                let entry = entry?;
                let file_name = entry.file_name();
                let file_name = file_name.to_string_lossy();
                if let Some(rest) = file_name.strip_prefix(&prefix) {
                    if let Some(map) = rest.strip_suffix(".jpg") {
                        files.insert(map.to_string(), entry.path());
                    }
                }
            }
            let color_path = files.get("Color").context("missing Color map")?;
            let color = decode_image(color_path)?;
            let (w, h) = (color.width, color.height);
            let mut mat = Material::with_defaults(&name, w, h);
            apply_rgb(&mut mat, &color, ["base_r", "base_g", "base_b"], "Color")?;
            if let Some(path) = files.get("NormalGL") {
                let img = decode_image(path)?;
                apply_rgb(
                    &mut mat,
                    &img,
                    ["normal_x", "normal_y", "normal_z"],
                    "NormalGL",
                )?;
            }
            if let Some(path) = files.get("Roughness") {
                let img = decode_image(path)?;
                apply_scalar(&mut mat, &img, "roughness", "Roughness")?;
            }
            if let Some(path) = files.get("AmbientOcclusion") {
                let img = decode_image(path)?;
                apply_scalar(&mut mat, &img, "ao", "AmbientOcclusion")?;
            }
            if let Some(path) = files.get("Displacement") {
                let img = decode_image(path)?;
                apply_scalar(&mut mat, &img, "displacement", "Displacement")?;
            }
            if let Some(path) = files.get("Metalness") {
                let img = decode_image(path)?;
                apply_scalar(&mut mat, &img, "metalness", "Metalness")?;
            }
            if let Some(side) = expected_side(&spec.resolution) {
                if mat.width.max(mat.height) != side {
                    bail!(
                        "{}: expected {side}px, got {}x{}",
                        name,
                        mat.width,
                        mat.height
                    );
                }
            }
            Ok(mat)
        }
        other => bail!("unknown corpus source {other:?}"),
    }
}

fn downsample_planes(planes: &[Vec<u8>], w: u32, h: u32) -> (Vec<Vec<u8>>, u32, u32) {
    let (dw, dh) = ((w / 2).max(1), (h / 2).max(1));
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

/// Same layout as `ntc corpus`: one BC1 (base colour) and one BC4 per
/// remaining channel, full mip chain.
fn encode_material(material: &Material) -> Result<Vec<CachedTexture>> {
    const BC1_CHANNELS: [usize; 3] = [1, 2, 3];
    const BC4_CHANNELS: [usize; 10] = [0, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let mut textures: Vec<CachedTexture> = vec![CachedTexture {
        name: format!("{}/base", material.name),
        channel: "base".into(),
        format: Format::Bc1,
        levels: Vec::new(),
    }];
    for &c in &BC4_CHANNELS {
        textures.push(CachedTexture {
            name: format!("{}/{}", material.name, latent_texture::material::CHANNELS[c].name),
            channel: latent_texture::material::CHANNELS[c].name.into(),
            format: Format::Bc4,
            levels: Vec::new(),
        });
    }
    let mut planes = material.planes.clone();
    let (mut w, mut h) = (material.width, material.height);
    let levels = 32 - w.max(h).max(1).leading_zeros();
    for _ in 0..levels {
        let n = w as usize * h as usize;
        let mut rgba = vec![0u8; n * 4];
        for i in 0..n {
            rgba[i * 4] = planes[BC1_CHANNELS[0]][i];
            rgba[i * 4 + 1] = planes[BC1_CHANNELS[1]][i];
            rgba[i * 4 + 2] = planes[BC1_CHANNELS[2]][i];
            rgba[i * 4 + 3] = 255;
        }
        let blocks = rgbcx::encode_parallel(w, h, &rgba, RgbcxFormat::Bc1, Quality::Balanced)
            .map_err(|e| anyhow!("rgbcx BC1 {w}x{h}: {e}"))?;
        textures[0].levels.push(Level {
            width: w,
            height: h,
            blocks,
        });
        for (slot, &c) in BC4_CHANNELS.iter().enumerate() {
            let mut rgba = vec![0u8; n * 4];
            for i in 0..n {
                rgba[i * 4] = planes[c][i];
                rgba[i * 4 + 3] = 255;
            }
            let blocks = rgbcx::encode_parallel(w, h, &rgba, RgbcxFormat::Bc4, Quality::Balanced)
                .map_err(|e| anyhow!("rgbcx BC4 {w}x{h}: {e}"))?;
            textures[1 + slot].levels.push(Level {
                width: w,
                height: h,
                blocks,
            });
        }
        if w.max(h) > 1 {
            let (next, nw, nh) = downsample_planes(&planes, w, h);
            planes = next;
            w = nw;
            h = nh;
        }
    }
    Ok(textures)
}

/// All corpus materials, sorted by name. Alternating materials are tune and
/// holdout, so both halves cover every source and resolution.
pub fn corpus_specs(manifest: &Path) -> Result<Vec<MaterialSpec>> {
    let text = std::fs::read_to_string(manifest)
        .with_context(|| format!("reading manifest {}", manifest.display()))?;
    let rows = parse_manifest(&text)?;
    let mut specs = group_materials(&rows);
    specs.sort_by_key(|s| s.name());
    Ok(specs)
}

pub fn build_corpus_material(
    spec: &MaterialSpec,
    corpus_root: &Path,
    split: &str,
) -> Result<MaterialStream> {
    let material = load_material(spec, corpus_root)?;
    if material.planes.len() != CHANNEL_COUNT {
        bail!("expected {CHANNEL_COUNT} channel planes");
    }
    let textures = encode_material(&material)?;
    Ok(MaterialStream {
        name: spec.name(),
        set: "corpus".into(),
        split: split.into(),
        textures,
    })
}

/// Deterministic tune/holdout split balanced by resolution: within each
/// resolution group, sorted by material name, alternating starting at tune.
pub fn splits_for(specs: &[MaterialSpec]) -> Vec<&'static str> {
    let mut out = vec!["tune"; specs.len()];
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, s) in specs.iter().enumerate() {
        groups.entry(s.resolution.clone()).or_default().push(i);
    }
    for (_, mut indices) in groups {
        indices.sort_by_key(|&i| specs[i].name());
        for (k, &i) in indices.iter().enumerate() {
            out[i] = if k % 2 == 0 { "tune" } else { "holdout" };
        }
    }
    out
}
