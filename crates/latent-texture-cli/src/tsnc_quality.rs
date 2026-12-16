//! `ntc tsnc-quality`: PSNR of a `.tsnc` decode against its source textures,
//! with BC1 of the same sources for scale. CPU only, mip 0.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use latent_texture::tsnc::{bc1_texel, rgba8, Tsnc, TsncLatent, INPUTS};
use rgbcx::{decode, encode_parallel, Format, Quality};

#[derive(Args)]
pub struct TsncQualityArgs {
    #[arg(long, default_value = "data/tsnc/test1.tsnc")]
    file: PathBuf,
    /// Source BMP of each output texture, in output order.
    #[arg(long = "reference", required = true)]
    references: Vec<PathBuf>,
}

/// RGB8 rows, top row first.
struct Image {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

/// Uncompressed 24 or 32 bit BMP.
fn parse_bmp(bytes: &[u8]) -> Result<Image> {
    let u32_at = |at: usize| -> Result<u32> {
        let b = bytes.get(at..at + 4).context("truncated BMP header")?;
        Ok(u32::from_le_bytes(b.try_into()?))
    };
    if !bytes.starts_with(b"BM") {
        bail!("not a BMP");
    }
    let offset = u32_at(10)? as usize;
    let width = u32_at(18)?;
    let signed_height = u32_at(22)? as i32;
    let height = signed_height.unsigned_abs();
    let bits = u32_at(28)? & 0xffff;
    let compression = u32_at(30)?;
    if !matches!(bits, 24 | 32) || compression != 0 {
        bail!("unsupported BMP: {bits} bpp, compression {compression}");
    }
    if width == 0 || height == 0 || width > 1 << 15 || height > 1 << 15 {
        bail!("BMP size {width}x{height}");
    }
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
    Ok(Image { width, height, rgb })
}

/// Bilinear, wrapping, on the 8-bit BC1 texels of one latent level.
fn sample_bilinear(latent: &TsncLatent, u: f32, v: f32) -> [f32; 3] {
    let (w, h, data) = latent.mip(0).expect("mip 0");
    let (x, y) = (u * w as f32 - 0.5, v * h as f32 - 0.5);
    let (tx, ty) = (x - x.floor(), y - y.floor());
    let texel = |x: i64, y: i64| {
        let x = x.rem_euclid(i64::from(w)) as u32;
        let y = y.rem_euclid(i64::from(h)) as u32;
        let at = ((y / 4) * w.div_ceil(4) + x / 4) as usize * 8;
        bc1_texel(&data[at..at + 8], (y % 4) * 4 + x % 4)
    };
    let (x, y) = (x.floor() as i64, y.floor() as i64);
    let (a, b) = (texel(x, y), texel(x + 1, y));
    let (c, d) = (texel(x, y + 1), texel(x + 1, y + 1));
    std::array::from_fn(|i| {
        let top = f32::from(a[i]) + (f32::from(b[i]) - f32::from(a[i])) * tx;
        let bottom = f32::from(c[i]) + (f32::from(d[i]) - f32::from(c[i])) * tx;
        (top + (bottom - top) * ty) / 255.0
    })
}

fn decode_bilinear(tsnc: &Tsnc, width: u32, height: u32) -> Vec<f32> {
    let channels = tsnc.output_channels();
    let row = width as usize * channels;
    let mut out = vec![0.0f32; row * height as usize];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let rows = (height as usize).div_ceil(threads);
    std::thread::scope(|scope| {
        for (t, chunk) in out.chunks_mut(row * rows).enumerate() {
            scope.spawn(move || {
                for (j, line) in chunk.chunks_mut(row).enumerate() {
                    let v = ((t * rows + j) as f32 + 0.5) / height as f32;
                    for (x, texel) in line.chunks_mut(channels).enumerate() {
                        let u = (x as f32 + 0.5) / width as f32;
                        let mut input = [0.0f32; INPUTS];
                        for (i, latent) in tsnc.latents.iter().enumerate() {
                            input[i * 3..i * 3 + 3].copy_from_slice(&sample_bilinear(latent, u, v));
                        }
                        texel.copy_from_slice(&tsnc.eval(&input)[..channels]);
                    }
                }
            });
        }
    });
    out
}

fn psnr(reference: &[u8], decoded: impl Iterator<Item = u8>) -> f64 {
    let sum: u64 = reference
        .iter()
        .zip(decoded)
        .map(|(&a, b)| u64::from(a.abs_diff(b)).pow(2))
        .sum();
    10.0 * (255.0f64.powi(2) * reference.len() as f64 / sum as f64).log10()
}

fn decoded_texture(out: &[f32], channels: usize, texture: usize) -> impl Iterator<Item = u8> + '_ {
    out.chunks_exact(channels).flat_map(move |texel| {
        let [r, g, b, _] = rgba8(texel, channels, texture);
        [r, g, b]
    })
}

fn bc1_psnr(image: &Image) -> Result<f64> {
    let rgba: Vec<u8> = image
        .rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[r, g, b]| [r, g, b, 255])
        .collect();
    let (w, h) = (image.width, image.height);
    let blocks = encode_parallel(w, h, &rgba, Format::Bc1, Quality::default())
        .map_err(|e| anyhow!("rgbcx BC1: {e}"))?;
    let back = decode(w, h, &blocks, Format::Bc1).map_err(|e| anyhow!("rgbcx BC1 decode: {e}"))?;
    Ok(psnr(
        &image.rgb,
        back.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[r, g, b, _]| [r, g, b]),
    ))
}

pub fn run(args: TsncQualityArgs) -> Result<()> {
    let tsnc =
        Tsnc::open(&args.file).with_context(|| format!("opening {}", args.file.display()))?;
    let channels = tsnc.output_channels();
    if args.references.len() != channels / 3 {
        bail!("the bundle has {} output textures", channels / 3);
    }
    let (width, height) = tsnc.mip_size(0)?;
    let load = |path: &Path| -> Result<Image> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let image = parse_bmp(&bytes).with_context(|| format!("parsing {}", path.display()))?;
        if (image.width, image.height) != (width, height) {
            bail!("{} is not {width}x{height}", path.display());
        }
        Ok(image)
    };
    let (_, _, point) = tsnc.decode_mip(0)?;
    let bilinear = decode_bilinear(&tsnc, width, height);

    println!("| source | TSNC, point latents | TSNC, bilinear latents | BC1 |");
    println!("|---|---|---|---|");
    for (texture, path) in args.references.iter().enumerate() {
        let image = load(path)?;
        println!(
            "| {} | {:.2} dB | {:.2} dB | {:.2} dB |",
            path.file_name().unwrap_or_default().to_string_lossy(),
            psnr(&image.rgb, decoded_texture(&point, channels, texture)),
            psnr(&image.rgb, decoded_texture(&bilinear, channels, texture)),
            bc1_psnr(&image)?,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_bottom_up_bgr_bmp_with_row_padding() {
        let mut bmp = vec![0u8; 54];
        bmp[..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&1u32.to_le_bytes());
        bmp[22..26].copy_from_slice(&2u32.to_le_bytes());
        bmp[28] = 24;
        // Bottom row first, each row padded to 4 bytes.
        bmp.extend([3, 2, 1, 0, 6, 5, 4, 0]);
        let image = parse_bmp(&bmp).unwrap();
        assert_eq!((image.width, image.height), (1, 2));
        assert_eq!(image.rgb, [4, 5, 6, 1, 2, 3]);
        assert!(parse_bmp(&bmp[..60]).is_err());
    }
}
