//! ntc-rs used as a library, through the public API of `ntc-core` and `ntc-vk`.
//!
//! Decodes mip 0 and mip 2 of the michel set to RGBA8 in memory, times the
//! calls, checks PSNR against `ntc compare` and writes one crop per mip
//! (decoded left, reference right). Any mismatch exits non-zero.
//!
//! ```sh
//! cargo build --release -p ntc-cli
//! cargo run --release -p ntc-vk --example library_demo
//! ```

use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use ntc_core::data::{data_dir, michel_dir};
use ntc_core::material::{uncompressed_channels, CHANNEL_COUNT};
use ntc_core::{LatentSet, Mlp, TexBin};
use ntc_vk::{Backend, DecodePath, GpuDecoder, Job, OutputDtype};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Channels the decoder writes per pixel; the material uses the first 13.
const OUT: usize = 16;
/// Rows per dispatch. A multiple of 32, which the tile kernel requires.
const BAND: u32 = 128;
const RUNS: usize = 5;
const CROP: u32 = 512;

struct Set {
    latents: LatentSet,
    mlp: Mlp,
}

/// Four RGBA8 images; material channel `c` is component `c % 4` of image `c / 4`.
struct Rgba8 {
    width: u32,
    height: u32,
    images: [Vec<u8>; 4],
}

impl Rgba8 {
    fn channel(&self, pixel: usize, c: usize) -> u8 {
        self.images[c / 4][pixel * 4 + c % 4]
    }
}

struct Timing {
    total_ms: f64,
    prepare_ms: f64,
}

/// Run `mip` band by band and hand each band's f32 output to `sink`.
/// Returns the size and the time spent in `prepare`.
fn for_each_band(
    gpu: &GpuDecoder,
    set: &Set,
    mip: u32,
    dtype: OutputDtype,
    mut sink: impl FnMut(u32, u32, &[f32]) -> Result<()>,
) -> Result<(u32, u32, f64)> {
    let info = set.latents.textures[0].mip(mip)?;
    let (w, h) = (info.width, info.height);
    let mut job: Option<Job> = None;
    let mut prepare_ms = 0.0;
    let mut y = 0;
    while y < h {
        let rows = (h - y).min(BAND);
        if job.as_ref().is_none_or(|j| j.region_h != rows) {
            let start = Instant::now();
            job = Some(gpu.prepare_with_output(
                &set.latents,
                &set.mlp,
                mip,
                w,
                rows,
                0,
                y,
                w,
                h,
                Backend::Auto,
                dtype,
            )?);
            prepare_ms += start.elapsed().as_secs_f64() * 1e3;
        }
        let job = job.as_mut().expect("prepared above");
        job.set_origin_y(y);
        sink(y, rows, &job.run()?)?;
        y += rows;
    }
    Ok((w, h, prepare_ms))
}

/// The call a game would make: one mip of the material as RGBA8.
fn decode(gpu: &GpuDecoder, set: &Set, mip: u32) -> Result<(Rgba8, Timing)> {
    let start = Instant::now();
    // Only the 32x32 kernel writes unorm8.
    let dtype = match gpu.chosen(Backend::Auto)?.0 {
        DecodePath::CoopMat => OutputDtype::Unorm8,
        _ => OutputDtype::F32,
    };
    let info = set.latents.textures[0].mip(mip)?;
    let bytes = info.width as usize * info.height as usize * 4;
    let mut images: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::with_capacity(bytes));
    let (width, height, prepare_ms) = for_each_band(gpu, set, mip, dtype, |_, _, band| {
        for pixel in band.chunks_exact(OUT) {
            for (image, rgba) in images.iter_mut().zip(pixel.chunks_exact(4)) {
                image.extend(rgba.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8));
            }
        }
        Ok(())
    })?;
    let timing = Timing {
        total_ms: start.elapsed().as_secs_f64() * 1e3,
        prepare_ms,
    };
    let out = Rgba8 {
        width,
        height,
        images,
    };
    Ok((out, timing))
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn psnr(sse: f64, samples: u64) -> f64 {
    10.0 * (samples as f64 / sse).log10()
}

/// PSNR over all 13 channels of the f32 decode, which is what `ntc compare`
/// reports, and of the RGBA8 images.
fn quality(
    gpu: &GpuDecoder,
    set: &Set,
    reference: &[TexBin; 5],
    mip: u32,
    rgba8: &Rgba8,
) -> Result<(f64, f64)> {
    let width = rgba8.width as usize;
    let (mut sse_f32, mut sse_u8, mut samples) = (0.0f64, 0.0f64, 0u64);
    for_each_band(gpu, set, mip, OutputDtype::F32, |y, rows, band| {
        let mut textures: [Vec<u8>; 5] = Default::default();
        for (texture, file) in textures.iter_mut().zip(reference) {
            *texture = file.read_rows(mip, y, rows)?;
        }
        for (i, pixel) in band.chunks_exact(OUT).enumerate() {
            let truth = uncompressed_channels(&textures, width, i % width, i / width);
            let at = y as usize * width + i;
            for c in 0..CHANNEL_COUNT {
                let e = f64::from(pixel[c] - truth[c]);
                sse_f32 += e * e;
                let e = f64::from(f32::from(rgba8.channel(at, c)) / 255.0 - truth[c]);
                sse_u8 += e * e;
            }
        }
        samples += (band.len() / OUT * CHANNEL_COUNT) as u64;
        Ok(())
    })?;
    Ok((psnr(sse_f32, samples), psnr(sse_u8, samples)))
}

/// The overall NTC PSNR that `ntc compare` prints for `mip`.
fn cli_psnr(ntc: &Path, mip: u32) -> Result<f64> {
    let output = Command::new(ntc)
        .args(["compare", "--no-bc6-quality", "--mip", &mip.to_string()])
        .arg("--data")
        .arg(data_dir())
        .output()
        .map_err(|e| format!("running {}: {e}", ntc.display()))?;
    if !output.status.success() {
        return Err(format!(
            "ntc compare failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    let text = String::from_utf8(output.stdout)?;
    let quality = text
        .split_once("quality vs uncompressed RGBA8:")
        .ok_or("ntc compare did not use the uncompressed reference")?
        .1;
    let value = quality
        .lines()
        .find_map(|l| l.trim_start().strip_prefix("NTC "))
        .and_then(|l| l.split_whitespace().next())
        .ok_or("no NTC row in ntc compare output")?;
    Ok(value.parse()?)
}

/// Base colour (channels 1..=3) from the centre of the image, decoded left and
/// reference right.
fn write_crop(path: &Path, rgba8: &Rgba8, reference: &[TexBin; 5], mip: u32) -> Result<()> {
    let (w, h) = (rgba8.width, rgba8.height);
    let (cw, ch) = (CROP.min(w), CROP.min(h));
    let (x0, y0) = ((w - cw) / 2, (h - ch) / 2);
    let mut textures: [Vec<u8>; 5] = Default::default();
    for (texture, file) in textures.iter_mut().zip(reference) {
        *texture = file.read_rows(mip, y0, ch)?;
    }
    let mut ppm = format!("P6\n{} {ch}\n255\n", cw * 2).into_bytes();
    for y in 0..ch {
        for x in x0..x0 + cw {
            let at = ((y0 + y) * w + x) as usize;
            ppm.extend((1..4).map(|c| rgba8.channel(at, c)));
        }
        for x in x0..x0 + cw {
            let truth = uncompressed_channels(&textures, w as usize, x as usize, y as usize);
            ppm.extend((1..4).map(|c| (truth[c] * 255.0 + 0.5) as u8));
        }
    }
    std::fs::write(path, ppm)?;
    Ok(())
}

/// `$NTC_BIN`, else the `ntc` built in the same profile as this example.
fn ntc_binary() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("NTC_BIN") {
        return Ok(path.into());
    }
    let exe = std::env::current_exe()?;
    let profile = exe.parent().and_then(Path::parent).ok_or("no target dir")?;
    Ok(profile.join("ntc"))
}

fn main() -> Result<()> {
    let out_dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "target/library_demo".into()),
    );
    std::fs::create_dir_all(&out_dir)?;
    let ntc = ntc_binary()?;

    let dir = michel_dir();
    let set = Set {
        latents: LatentSet::open(dir.join("bc1_mip"), 0)?,
        mlp: Mlp::open(dir.join("bc1_mip/mlp_0.bin"))?,
    };
    let mut reference = Vec::new();
    for i in 0..5 {
        reference.push(TexBin::open(
            dir.join(format!("uncompressed/tex{i}.tex_bin")),
        )?);
    }
    let reference: [TexBin; 5] = reference.try_into().map_err(|_| "five textures")?;

    let gpu = GpuDecoder::new()?;
    println!(
        "device: {} ({})",
        gpu.gpu_name(),
        gpu.chosen(Backend::Auto)?.0
    );

    let mut failures = Vec::new();
    for mip in [0, 2] {
        decode(&gpu, &set, mip)?; // warm-up
        let mut runs = Vec::new();
        let mut last = None;
        for _ in 0..RUNS {
            drop(last.take());
            let (image, timing) = decode(&gpu, &set, mip)?;
            runs.push(timing);
            last = Some(image);
        }
        let image = last.ok_or("no runs")?;
        println!(
            "mip {mip}: {}x{}, decode median {:.1} ms over {RUNS} runs (prepare {:.1} ms)",
            image.width,
            image.height,
            median(runs.iter().map(|r| r.total_ms).collect()),
            median(runs.iter().map(|r| r.prepare_ms).collect()),
        );

        let (ours, rgba8) = quality(&gpu, &set, &reference, mip, &image)?;
        let cli = cli_psnr(&ntc, mip)?;
        println!("mip {mip}: PSNR {ours:.3} dB, ntc compare {cli:.3} dB, RGBA8 {rgba8:.3} dB");
        for (what, value) in [("f32", ours), ("RGBA8", rgba8)] {
            // Written so that a NaN fails.
            if !((value - cli).abs() <= 0.01) {
                failures.push(format!(
                    "mip {mip}: {what} PSNR {value:.3} != ntc compare {cli:.3}"
                ));
            }
        }

        let crop = out_dir.join(format!("mip{mip}_basecolor.ppm"));
        write_crop(&crop, &image, &reference, mip)?;
        println!("mip {mip}: wrote {}", crop.display());
    }

    if failures.is_empty() {
        println!("PASS");
        Ok(())
    } else {
        Err(failures.join("; ").into())
    }
}
