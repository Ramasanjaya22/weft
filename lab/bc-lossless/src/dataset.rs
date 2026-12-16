//! The two source sets and their reference BC encode: rgbcx 0.1, `Balanced`,
//! the encoder and setting `ntc bakeoff` uses.

use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use latent_texture::material::CHANNELS;
use latent_texture::texbin::{mip_dims, TexBin};
use bc_lossless::{Format, Level};

pub struct Texture {
    pub name: String,
    pub format: Format,
    pub chain: Vec<Level>,
    /// Source channels of mip 0, `channels` per texel.
    pub source: Vec<u8>,
}

fn compress(format: Format, width: u32, height: u32, planes: &[u8]) -> Result<Level> {
    let n = width as usize * height as usize;
    let (rgbcx, channels) = match format {
        Format::Bc1 => (rgbcx::Format::Bc1, 3),
        Format::Bc4 => (rgbcx::Format::Bc4, 1),
    };
    let mut rgba = vec![0u8; n * 4];
    for i in 0..n {
        rgba[i * 4..i * 4 + channels].copy_from_slice(&planes[i * channels..][..channels]);
        rgba[i * 4 + 3] = 255;
    }
    let blocks = rgbcx::encode_parallel(width, height, &rgba, rgbcx, rgbcx::Quality::Balanced)
        .map_err(|e| anyhow!("rgbcx {width}x{height}: {e}"))?;
    Ok(Level {
        width,
        height,
        blocks,
    })
}

/// Base colour as one BC1 and every other material channel as BC4, the layout
/// `ntc bakeoff` measures.
pub fn michel(dir: &Path) -> Result<Vec<Texture>> {
    let files = (0..5)
        .map(|i| {
            let path = dir.join(format!("models/michel/uncompressed/tex{i}.tex_bin"));
            TexBin::open(&path).with_context(|| format!("opening {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut groups: Vec<(String, Format, Vec<usize>)> =
        vec![("base".into(), Format::Bc1, vec![1, 2, 3])];
    for (c, channel) in CHANNELS.iter().enumerate() {
        if !(1..=3).contains(&c) {
            groups.push((channel.name.into(), Format::Bc4, vec![c]));
        }
    }
    let mut out: Vec<Texture> = groups
        .iter()
        .map(|(name, format, _)| Texture {
            name: format!("michel-{name}"),
            format: *format,
            chain: Vec::new(),
            source: Vec::new(),
        })
        .collect();
    for level in 0..files[0].mip_count {
        let (w, h) = mip_dims(files[0].width, files[0].height, level);
        let mips = files
            .iter()
            .map(|f| f.read_mip(level))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for (texture, (_, format, channels)) in out.iter_mut().zip(&groups) {
            let planes: Vec<u8> = (0..w as usize * h as usize)
                .flat_map(|i| {
                    channels
                        .iter()
                        .map(|&c| mips[CHANNELS[c].texture][i * 4 + CHANNELS[c].component])
                        .collect::<Vec<_>>()
                })
                .collect();
            texture.chain.push(compress(*format, w, h, &planes)?);
            if level == 0 {
                texture.source = planes;
            }
        }
    }
    Ok(out)
}

/// Uncompressed 24 or 32 bit BMP as RGB8, top row first. Same rules as the
/// loader of `ntc tsnc-quality` (PR #17).
fn read_bmp(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let u32_at = |at: usize| -> Result<u32> {
        let b = bytes.get(at..at + 4).context("truncated BMP header")?;
        Ok(u32::from_le_bytes(b.try_into()?))
    };
    if !bytes.starts_with(b"BM") {
        bail!("{} is not a BMP", path.display());
    }
    let offset = u32_at(10)? as usize;
    let width = u32_at(18)?;
    let signed_height = u32_at(22)? as i32;
    let height = signed_height.unsigned_abs();
    let bits = u32_at(28)? & 0xffff;
    // 3 is BI_BITFIELDS, which for 32 bpp keeps the BGRA order written here.
    ensure!(
        matches!(bits, 24 | 32) && matches!(u32_at(30)?, 0 | 3),
        "unsupported BMP {}",
        path.display()
    );
    ensure!(
        (1..=1 << 15).contains(&width) && (1..=1 << 15).contains(&height),
        "BMP size {width}x{height}"
    );
    let texel = bits as usize / 8;
    let stride = (width as usize * texel).next_multiple_of(4);
    let data = bytes
        .get(offset..offset + stride * height as usize)
        .context("truncated BMP pixels")?;
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for y in 0..height as usize {
        let row = if signed_height > 0 {
            height as usize - 1 - y
        } else {
            y
        };
        for bgr in data[row * stride..][..width as usize * texel].chunks_exact(texel) {
            rgb.extend([bgr[2], bgr[1], bgr[0]]);
        }
    }
    Ok((width, height, rgb))
}

/// 2x2 box filter with rounding.
fn halve(width: u32, height: u32, rgb: &[u8]) -> (u32, u32, Vec<u8>) {
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    let mut out = Vec::with_capacity(w as usize * h as usize * 3);
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let sum: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .map(|&(dx, dy)| {
                        let sx = (x * 2 + dx).min(width - 1);
                        let sy = (y * 2 + dy).min(height - 1);
                        u32::from(rgb[(sy * width + sx) as usize * 3 + c])
                    })
                    .sum();
                out.push(((sum + 2) / 4) as u8);
            }
        }
    }
    (w, h, out)
}

/// The three source textures of Intel's `test1.tsnc`, as BC1 full chains.
pub fn tsnc(dir: &Path) -> Result<Vec<Texture>> {
    ["diff", "norm", "arm"]
        .iter()
        .map(|name| {
            let (mut w, mut h, mut rgb) =
                read_bmp(&dir.join(format!("default_mat_0_ref_{name}.bmp")))?;
            let source = rgb.clone();
            let mut chain = vec![compress(Format::Bc1, w, h, &rgb)?];
            while (w, h) != (1, 1) {
                (w, h, rgb) = halve(w, h, &rgb);
                chain.push(compress(Format::Bc1, w, h, &rgb)?);
            }
            Ok(Texture {
                name: format!("tsnc-{name}"),
                format: Format::Bc1,
                chain,
                source,
            })
        })
        .collect()
}
