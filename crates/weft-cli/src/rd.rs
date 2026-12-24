//! `weft rd`: rate-distortion points of `.tsnc` bundles and of BC layouts on one corpus
//! material, and the BD-rate between the curves.
//!
//! Every point is scored the same way the bakeoff scores BC: mip 0 against the uncompressed
//! source, all 13 channels in [0, 1], PSNR over all of them, normal p99 in degrees. A bundle is
//! decoded on the CPU by this crate's own reader, so a bundle written by any encoder is judged by
//! code that did not write it.
//!
//! BC rows follow the earlier probe (`docs/archive/TSNC-STUDY.md`): constant channels are not
//! stored, base colour is one BC1, every other channel one BC4, all with full mip chains. Below
//! full resolution the source is area-downsampled, encoded, and bilinearly upsampled back.

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use clap::Args;
use rayon::prelude::*;
use weft::material::{Material, CHANNELS, CHANNEL_COUNT};
use weft::tsnc::{bc1_texel, Tsnc, TsncLatent, INPUTS};

use crate::bakeoff::{
    commas, encode_planes_chain, metrics, mip_chain_levels, to_f32, upsample_f32,
};
use crate::corpus;

#[derive(Args)]
pub struct RdArgs {
    /// Data directory holding `corpus/` (see tools/fetch-bench-data.sh).
    #[arg(long, default_value = "data")]
    data: PathBuf,
    /// Corpus asset id.
    #[arg(long, default_value = "brick_wall_09")]
    material: String,
    /// A bundle to score, as NAME=PATH. Repeat for every point of the curve.
    #[arg(long = "tsnc")]
    bundles: Vec<String>,
    /// Material channel of each bundle output, in output order, comma separated. Channels the
    /// bundle does not carry must be constant in the source and are taken from it.
    #[arg(long)]
    channels: Option<String>,
    /// BC1/BC4 sides to encode.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "2048,1824,1624,1448,1288,1024,724,512"
    )]
    bc_sides: Vec<usize>,
    /// BC5 layout points as NORMAL:REST sides: normal x/y in BC5 at NORMAL (z rebuilt in the
    /// shader), every other stored channel at REST. Varying both gives a curve on normal p99
    /// too, where full-size normals alone would give one flat value.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "2048:1024,2048:724,2048:512,2048:256,1936:512,1936:256,1824:512,1824:256,1624:512,1624:256,1448:724,1448:512,1024:512,1024:364,724:364"
    )]
    bc5: Vec<String>,
    /// Also score every point with NVIDIA's FLIP on a lit render (albedo times a raking light
    /// on the decoded normals) against the same render of the source, and give its BD-rate.
    #[arg(long)]
    flip: bool,
    /// Write the lit render of the source and of every TSNC and BC5-layout point as PNGs here.
    #[arg(long)]
    render: Option<PathBuf>,
    /// Experimental: score TSNC bundles with normal_z rebuilt from normal_x/y (BC5-style) after
    /// decode. Also allows a bundle whose channel map omits normal_z.
    #[arg(long)]
    normal_xy: bool,
    /// Prototype extended bundle: a direct normal plane (NP02) replaces the decoded normals and
    /// its bytes are added to every TSNC point.
    #[arg(long)]
    normal_plane: Option<PathBuf>,
}

fn save_render(dir: &std::path::Path, name: &str, planes: &[Vec<f32>], d: usize) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let safe: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut enc = png::Encoder::new(
        std::fs::File::create(dir.join(format!("{safe}.png")))?,
        d as u32,
        d as u32,
    );
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?
        .write_image_data(&lit_render(planes, d * d))?;
    Ok(())
}

struct Point {
    curve: String,
    name: String,
    bytes: u64,
    psnr: f64,
    p99: f64,
    flip: f64,
}

/// Albedo (channels 1..4) times a raking Lambert light on the normal (channels 8..11), as sRGB8.
fn lit_render(planes: &[Vec<f32>], n: usize) -> Vec<u8> {
    let l = {
        let v = [0.8f32, 0.3, 0.45];
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / len, v[1] / len, v[2] / len]
    };
    let mut out = Vec::with_capacity(n * 3);
    for i in 0..n {
        let nv = [
            2.0 * planes[8][i] - 1.0,
            2.0 * planes[9][i] - 1.0,
            2.0 * planes[10][i] - 1.0,
        ];
        let len = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2])
            .sqrt()
            .max(1e-6);
        let ndl = ((nv[0] * l[0] + nv[1] * l[1] + nv[2] * l[2]) / len).max(0.0);
        for c in 1..4 {
            out.push(((planes[c][i] * (0.1 + 0.9 * ndl)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
    }
    out
}

fn flip_mean(reference: &nv_flip::FlipImageRgb8, planes: &[Vec<f32>], d: usize) -> f64 {
    let test = nv_flip::FlipImageRgb8::with_data(d as u32, d as u32, &lit_render(planes, d * d));
    let err = nv_flip::flip(reference.clone(), test, nv_flip::DEFAULT_PIXELS_PER_DEGREE);
    f64::from(nv_flip::FlipPool::from_image(&err).mean())
}

pub fn run(args: RdArgs) -> Result<()> {
    let manifest = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/corpus-manifest.tsv"),
    )?;
    let specs = corpus::group_materials(&corpus::parse_manifest(&manifest)?);
    let spec = specs
        .iter()
        .find(|s| s.asset_id == args.material)
        .with_context(|| format!("{} is not in the manifest", args.material))?;
    let (mat, _) = corpus::load_material(spec, &args.data.join("corpus"))?;
    let d = mat.width as usize;
    ensure!(
        mat.width == mat.height && d.is_power_of_two(),
        "square power-of-two materials only"
    );
    let reference = to_f32(&mat.planes);
    let constant: Vec<bool> = mat
        .planes
        .iter()
        .map(|p| p.iter().all(|&v| v == p[0]))
        .collect();
    eprintln!(
        "{}: {d}x{d}, constant channels: {}",
        mat.name,
        (0..CHANNEL_COUNT)
            .filter(|&c| constant[c])
            .map(|c| CHANNELS[c].name)
            .collect::<Vec<_>>()
            .join(", ")
    );

    let mut points = Vec::new();
    let flip_ref = args.flip.then(|| {
        nv_flip::FlipImageRgb8::with_data(d as u32, d as u32, &lit_render(&reference, d * d))
    });
    if let Some(dir) = &args.render {
        save_render(dir, "source", &reference, d)?;
    }
    let flip_of = |planes: &[Vec<f32>]| {
        flip_ref
            .as_ref()
            .map_or(f64::NAN, |r| flip_mean(r, planes, d))
    };

    if !args.bundles.is_empty() {
        // --channels, else the channel list inside the first .tsncx or next to the first .tsnc.
        let first_names = match &args.channels {
            Some(c) => c.clone(),
            None => {
                let path = args.bundles[0].split_once('=').map_or("", |(_, p)| p);
                crate::bundle::load(std::path::Path::new(path))
                    .ok()
                    .and_then(|l| l.channels)
                    .map(|c| c.join(","))
                    .context("--channels is required with --tsnc (none in the .tsncx or next to the .tsnc)")?
            }
        };
        let names = first_names.as_str();
        let any_plane = args.normal_plane.is_some()
            || args.bundles.iter().any(|b| {
                b.split_once('=').is_some_and(|(_, p)| {
                    crate::bundle::load(std::path::Path::new(p)).is_ok_and(|l| l.plane.is_some())
                })
            });
        let map: Vec<usize> = names
            .split(',')
            .map(|n| {
                Material::channel_index(n.trim()).with_context(|| format!("unknown channel {n}"))
            })
            .collect::<Result<_>>()?;
        for (c, name) in CHANNELS.iter().enumerate() {
            ensure!(
                map.contains(&c)
                    || constant[c]
                    || (args.normal_xy && c == 10)
                    || (any_plane && (8..=10).contains(&c)),
                "channel {} is not constant in the source and no bundle output carries it",
                name.name
            );
        }
        for spec in &args.bundles {
            let (name, path) = spec.split_once('=').context("--tsnc wants NAME=PATH")?;
            let loaded = crate::bundle::load(std::path::Path::new(path))
                .with_context(|| format!("parsing {path}"))?;
            let mut bytes = loaded.file_bytes;
            let container_plane = loaded.plane;
            let tsnc = loaded.tsnc;
            ensure!(
                tsnc.output_channels() >= map.len(),
                "{path} has {} outputs",
                tsnc.output_channels()
            );
            ensure!(
                tsnc.latents[0].width as usize == d,
                "{path}: latent 0 is not {d} wide"
            );
            let mut decoded = decode_bundle(&tsnc, &map, &reference, d);
            if args.normal_xy && map.contains(&8) && map.contains(&9) {
                for i in 0..d * d {
                    let x = 2.0 * decoded[8][i] - 1.0;
                    let y = 2.0 * decoded[9][i] - 1.0;
                    decoded[10][i] = 0.5 * (1.0 - x * x - y * y).max(0.0).sqrt() + 0.5;
                }
            }
            let mut extra_bytes = 0u64;
            if let Some(np) = &args.normal_plane {
                extra_bytes = crate::normal_plane::apply_file(np, d, &mut decoded)?;
            } else if let Some(plane) = &container_plane {
                // The plane is inside the .tsncx, so its bytes are already in the file size.
                crate::normal_plane::apply_bytes(plane, d, &mut decoded)?;
            }
            let m = metrics(&decoded, &reference, d, d);
            if std::env::var("RD_PER_CHANNEL").is_ok() {
                eprintln!("-- per-channel PSNR, {name} --");
                let n = d * d;
                for c in 0..CHANNEL_COUNT {
                    let mut sse = 0.0f64;
                    for i in 0..n {
                        let e = f64::from(decoded[c][i] - reference[c][i]);
                        sse += e * e;
                    }
                    let mse = sse / n as f64;
                    let psnr = if mse <= 0.0 {
                        f64::INFINITY
                    } else {
                        10.0 * (1.0 / mse).log10()
                    };
                    eprintln!("  {:<12} {:>9.3} dB", CHANNELS[c].name, psnr);
                }
            }
            // NAME of the form GROUP-POINT puts the bundle on its own curve "TSNC GROUP", so two
            // recipes can be scored against the same BC curves in one run.
            let curve = name
                .split_once('-')
                .map_or("TSNC".to_string(), |(g, _)| format!("TSNC {g}"));
            let flip = flip_of(&decoded);
            if let Some(dir) = &args.render {
                save_render(dir, name, &decoded, d)?;
            }
            bytes += extra_bytes;
            points.push(Point {
                curve,
                name: name.into(),
                bytes,
                psnr: m.psnr,
                p99: m.normal_p99,
                flip,
            });
        }
    }

    // Base colour is one BC1; every non-constant scalar channel is one BC4.
    let stripped = 1
        + (0..CHANNEL_COUNT)
            .filter(|&c| !(1..4).contains(&c) && !constant[c])
            .count() as u64;
    for &side in &args.bc_sides {
        let decoded = bc_decoded(&mat, d, side)?;
        let m = metrics(&decoded, &reference, d, d);
        points.push(Point {
            curve: "BC1/BC4".into(),
            name: format!("{side}^2"),
            bytes: stripped * chain_bytes(side),
            psnr: m.psnr,
            p99: m.normal_p99,
            flip: flip_of(&decoded),
        });
    }
    let others = stripped - 3;
    let mut cache: std::collections::HashMap<usize, Vec<Vec<f32>>> = Default::default();
    for point in &args.bc5 {
        let (n, r) = point
            .split_once(':')
            .with_context(|| format!("--bc5 wants NORMAL:REST, got {point}"))?;
        let (n, r): (usize, usize) = (n.parse()?, r.parse()?);
        for side in [n, r] {
            if let std::collections::hash_map::Entry::Vacant(e) = cache.entry(side) {
                e.insert(bc_decoded(&mat, d, side)?);
            }
        }
        let mut out = cache[&r].clone();
        out[8].clone_from(&cache[&n][8]);
        out[9].clone_from(&cache[&n][9]);
        for i in 0..d * d {
            let (x, y) = (2.0 * out[8][i] - 1.0, 2.0 * out[9][i] - 1.0);
            out[10][i] = 0.5 * (1.0 - x * x - y * y).max(0.0).sqrt() + 0.5;
        }
        let m = metrics(&out, &reference, d, d);
        if let Some(dir) = &args.render {
            save_render(dir, &format!("bc5-n{n}-r{r}"), &out, d)?;
        }
        points.push(Point {
            curve: "BC5 layout".into(),
            name: format!("normal {n}^2 + rest {r}^2"),
            bytes: 2 * chain_bytes(n) + others * chain_bytes(r),
            psnr: m.psnr,
            p99: m.normal_p99,
            flip: flip_of(&out),
        });
    }

    println!("material {} | {d}x{d} | mip 0, 13 channels", mat.name);
    println!();
    println!("| curve | point | bytes | PSNR (dB) | normal p99 (deg) | FLIP lit (mean) |");
    println!("|---|---|---:|---:|---:|---:|");
    for p in &points {
        let flip = if p.flip.is_nan() {
            "-".to_string()
        } else {
            format!("{:.4}", p.flip)
        };
        println!(
            "| {} | {} | {} | {:.3} | {:.2} | {flip} |",
            p.curve,
            p.name,
            commas(p.bytes),
            p.psnr,
            p.p99
        );
    }
    println!();
    let curve = |name: &str, quality: fn(&Point) -> f64| -> Vec<(f64, f64)> {
        points
            .iter()
            .filter(|p| p.curve == name)
            .map(|p| (p.bytes as f64, quality(p)))
            .collect()
    };
    let mut tests: Vec<String> = points
        .iter()
        .filter(|p| p.curve.starts_with("TSNC"))
        .map(|p| p.curve.clone())
        .collect();
    tests.sort();
    tests.dedup();
    let mut metrics_list: Vec<(&str, fn(&Point) -> f64)> = vec![
        ("PSNR", |p: &Point| p.psnr),
        ("normal p99", |p: &Point| -p.p99),
    ];
    if args.flip {
        metrics_list.push(("FLIP", |p: &Point| -p.flip));
    }
    for test in &tests {
        for anchor in ["BC1/BC4", "BC5 layout"] {
            for (metric, quality) in &metrics_list {
                let (a, t) = (curve(anchor, *quality), curve(test, *quality));
                if a.is_empty() || t.is_empty() {
                    continue;
                }
                println!(
                    "BD-rate of {test} against {anchor}, equal {metric}: {}",
                    describe(&a, &t)
                );
            }
        }
    }
    Ok(())
}

fn describe(anchor: &[(f64, f64)], test: &[(f64, f64)]) -> String {
    let (a, a_drop) = frontier(anchor);
    let (t, t_drop) = frontier(test);
    let mut s = match bd_rate(&a, &t) {
        Some(b) => {
            let poly = if a.len() >= 4 && t.len() >= 4 {
                bd_rate_poly(&a, &t)
                    .map(|p| format!("; cubic (VCEG-M33) {p:+.1}%"))
                    .unwrap_or_default()
            } else {
                "; cubic (VCEG-M33) needs 4 points per curve".into()
            };
            format!(
                "{:+.1}% (piecewise cubic over quality {:.3}..{:.3}{poly})",
                b.percent, b.low, b.high
            )
        }
        None => {
            let span = |c: &[(f64, f64)]| {
                c.iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                        (lo.min(p.1), hi.max(p.1))
                    })
            };
            let ((alo, ahi), (tlo, thi)) = (span(&a), span(&t));
            if tlo > ahi {
                format!("none: every test point ({tlo:.3}..{thi:.3}) is above the anchor's best ({ahi:.3})")
            } else if thi < alo {
                format!("none: every test point ({tlo:.3}..{thi:.3}) is below the anchor's worst ({alo:.3})")
            } else {
                "no overlapping quality range".into()
            }
        }
    };
    if a_drop + t_drop > 0 {
        s += &format!(", {} dominated point(s) dropped", a_drop + t_drop);
    }
    s
}

/// Decode a bundle at mip 0 the way it was trained: bilinear latents (texel centres at +0.5,
/// clamped at the edges), the MLP on the 12 sampled values, then unorm8 storage.
fn decode_bundle(tsnc: &Tsnc, map: &[usize], reference: &[Vec<f32>], d: usize) -> Vec<Vec<f32>> {
    let mut planes = reference.to_vec(); // constant channels stay as the source holds them
    let outputs: Vec<Vec<f32>> = (0..d)
        .into_par_iter()
        .map(|y| {
            let mut row = vec![0.0f32; d * map.len()];
            for x in 0..d {
                let (u, v) = ((x as f32 + 0.5) / d as f32, (y as f32 + 0.5) / d as f32);
                let mut input = [0.0f32; INPUTS];
                for (i, latent) in tsnc.latents.iter().enumerate() {
                    input[i * 3..i * 3 + 3].copy_from_slice(&bilinear(latent, u, v));
                }
                let out = tsnc.eval(&input);
                for (k, _) in map.iter().enumerate() {
                    row[x * map.len() + k] = (out[k].clamp(0.0, 1.0) * 255.0).round() / 255.0;
                }
            }
            row
        })
        .collect();
    for (k, &c) in map.iter().enumerate() {
        for (y, row) in outputs.iter().enumerate() {
            for x in 0..d {
                planes[c][y * d + x] = row[x * map.len() + k];
            }
        }
    }
    planes
}

fn bilinear(latent: &TsncLatent, u: f32, v: f32) -> [f32; 3] {
    let (w, h, data) = latent.mip(0).expect("mip 0");
    let (x, y) = (u * w as f32 - 0.5, v * h as f32 - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (tx, ty) = ((x - x0).clamp(0.0, 1.0), (y - y0).clamp(0.0, 1.0));
    let texel = |x: f32, y: f32| {
        let x = (x.max(0.0) as u32).min(w - 1);
        let y = (y.max(0.0) as u32).min(h - 1);
        let at = ((y / 4) * w.div_ceil(4) + x / 4) as usize * 8;
        bc1_texel(&data[at..at + 8], (y % 4) * 4 + x % 4)
    };
    let (a, b) = (texel(x0, y0), texel(x0 + 1.0, y0));
    let (c, e) = (texel(x0, y0 + 1.0), texel(x0 + 1.0, y0 + 1.0));
    std::array::from_fn(|i| {
        let top = f32::from(a[i]) + (f32::from(b[i]) - f32::from(a[i])) * tx;
        let bottom = f32::from(c[i]) + (f32::from(e[i]) - f32::from(c[i])) * tx;
        (top + (bottom - top) * ty) / 255.0
    })
}

/// The bakeoff's BC encoder at `side`, decoded back to `d x d` floats.
fn bc_decoded(mat: &Material, d: usize, side: usize) -> Result<Vec<Vec<f32>>> {
    ensure!(
        side == d || (side > 0 && side < d && side % 4 == 0),
        "BC side {side} must be a multiple of 4 up to {d}"
    );
    let planes: Vec<Vec<u8>> = if side == d {
        mat.planes.clone()
    } else {
        mat.planes
            .par_iter()
            .map(|p| area_resize(p, d, side))
            .collect()
    };
    let bc = encode_planes_chain(
        &planes,
        side as u32,
        side as u32,
        mip_chain_levels(side as u32, side as u32),
        rgbcx::Quality::Balanced,
    )?;
    Ok(if side == d {
        to_f32(&bc.decoded)
    } else {
        upsample_f32(&bc.decoded, side as u32, side as u32, d as u32, d as u32)
    })
}

/// Area-weighted downsample of one unorm8 plane from `s x s` to `d x d`.
fn area_resize(src: &[u8], s: usize, d: usize) -> Vec<u8> {
    let k = s as f64 / d as f64;
    let weights: Vec<Vec<(usize, f64)>> = (0..d)
        .map(|i| {
            let (a, b) = (i as f64 * k, (i + 1) as f64 * k);
            (a as usize..(b.ceil() as usize).min(s))
                .map(|j| (j, (b.min(j as f64 + 1.0) - a.max(j as f64)) / k))
                .collect()
        })
        .collect();
    (0..d * d)
        .map(|i| {
            let mut sum = 0.0;
            for &(y, wy) in &weights[i / d] {
                for &(x, wx) in &weights[i % d] {
                    sum += wy * wx * f64::from(src[y * s + x]);
                }
            }
            sum.round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// Bytes of one 8-byte-per-block chain.
fn chain_bytes(d: usize) -> u64 {
    (0..mip_chain_levels(d as u32, d as u32))
        .map(|l| {
            let b = (d >> l).max(1).div_ceil(4) as u64;
            b * b * 8
        })
        .sum()
}

// ------------------------------------------------------------------------------------ BD-rate

/// Keep the points no other point beats on both rate and quality, sorted by rate. A point at
/// the same rate as a better one (Intel's PREVIEW against LOW) is not on the curve.
fn frontier(points: &[(f64, f64)]) -> (Vec<(f64, f64)>, usize) {
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.total_cmp(&a.1)));
    let mut kept: Vec<(f64, f64)> = Vec::new();
    for p in sorted {
        if kept.last().is_none_or(|q| p.1 > q.1) {
            kept.push(p);
        }
    }
    let dropped = points.len() - kept.len();
    (kept, dropped)
}

pub(crate) struct BdRate {
    pub(crate) percent: f64,
    pub(crate) low: f64,
    pub(crate) high: f64,
}

/// Average rate difference at equal quality, in percent; negative means `test` needs fewer
/// bytes. log10(rate) is interpolated as a function of quality with a monotone piecewise cubic
/// (Fritsch-Carlson), which works from two points per curve, and integrated over the quality
/// range both curves cover.
pub(crate) fn bd_rate(anchor: &[(f64, f64)], test: &[(f64, f64)]) -> Option<BdRate> {
    let curve = |pts: &[(f64, f64)]| -> Option<(Vec<f64>, Vec<f64>)> {
        let mut by_q: Vec<(f64, f64)> = pts.iter().map(|&(r, q)| (q, r.log10())).collect();
        by_q.sort_by(|a, b| a.0.total_cmp(&b.0));
        by_q.dedup_by(|a, b| a.0 == b.0);
        (by_q.len() >= 2).then(|| by_q.into_iter().unzip())
    };
    let (qa, ra) = curve(anchor)?;
    let (qt, rt) = curve(test)?;
    let low = qa[0].max(qt[0]);
    let high = qa[qa.len() - 1].min(qt[qt.len() - 1]);
    if high <= low {
        return None;
    }
    const STEPS: usize = 2000;
    let h = (high - low) / STEPS as f64;
    let mut diff = 0.0;
    for i in 0..=STEPS {
        let q = low + i as f64 * h;
        let w = if i == 0 || i == STEPS { 0.5 } else { 1.0 };
        diff += w * (pchip(&qt, &rt, q) - pchip(&qa, &ra, q));
    }
    let avg = diff * h / (high - low);
    Some(BdRate {
        percent: (10f64.powf(avg) - 1.0) * 100.0,
        low,
        high,
    })
}

/// Bjontegaard's original: a cubic polynomial in quality fitted by least squares to log10(rate),
/// integrated analytically over the common range. Needs four points per curve.
pub(crate) fn bd_rate_poly(anchor: &[(f64, f64)], test: &[(f64, f64)]) -> Option<f64> {
    let fit = |pts: &[(f64, f64)]| -> Option<[f64; 4]> {
        if pts.len() < 4 {
            return None;
        }
        // Normal equations for y = c0 + c1 q + c2 q^2 + c3 q^3.
        let mut a = [[0.0f64; 5]; 4];
        for &(r, q) in pts {
            let y = r.log10();
            let p = [1.0, q, q * q, q * q * q];
            for i in 0..4 {
                for j in 0..4 {
                    a[i][j] += p[i] * p[j];
                }
                a[i][4] += p[i] * y;
            }
        }
        for col in 0..4 {
            let piv = (col..4).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
            a.swap(col, piv);
            if a[col][col].abs() < 1e-300 {
                return None;
            }
            for row in 0..4 {
                if row != col {
                    let f = a[row][col] / a[col][col];
                    for k in col..5 {
                        a[row][k] -= f * a[col][k];
                    }
                }
            }
        }
        Some(std::array::from_fn(|i| a[i][4] / a[i][i]))
    };
    let (ca, ct) = (fit(anchor)?, fit(test)?);
    let span = |pts: &[(f64, f64)]| {
        let qs = pts.iter().map(|p| p.1);
        (
            qs.clone().fold(f64::INFINITY, f64::min),
            qs.fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let ((la, ha), (lt, ht)) = (span(anchor), span(test));
    let (low, high) = (la.max(lt), ha.min(ht));
    if high <= low {
        return None;
    }
    let integral = |c: &[f64; 4], q: f64| {
        c[0] * q + c[1] * q * q / 2.0 + c[2] * q.powi(3) / 3.0 + c[3] * q.powi(4) / 4.0
    };
    let avg = ((integral(&ct, high) - integral(&ct, low))
        - (integral(&ca, high) - integral(&ca, low)))
        / (high - low);
    Some((10f64.powf(avg) - 1.0) * 100.0)
}

/// Monotone piecewise cubic Hermite interpolation (Fritsch and Carlson, 1980), clamped to the
/// end points outside the data.
fn pchip(x: &[f64], y: &[f64], at: f64) -> f64 {
    let n = x.len();
    if at <= x[0] {
        return y[0];
    }
    if at >= x[n - 1] {
        return y[n - 1];
    }
    let h: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let delta: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
    let mut m = vec![0.0; n];
    m[0] = delta[0];
    m[n - 1] = delta[n - 2];
    for i in 1..n - 1 {
        if delta[i - 1] * delta[i] > 0.0 {
            let (w1, w2) = (2.0 * h[i] + h[i - 1], h[i] + 2.0 * h[i - 1]);
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
        }
    }
    let i = (0..n - 1).find(|&i| at < x[i + 1]).unwrap_or(n - 2);
    let t = (at - x[i]) / h[i];
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * y[i]
        + (t3 - 2.0 * t2 + t) * h[i] * m[i]
        + (-2.0 * t3 + 3.0 * t2) * y[i + 1]
        + (t3 - t2) * h[i] * m[i + 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(scale: f64) -> Vec<(f64, f64)> {
        [1.0e6, 2.0e6, 4.0e6, 8.0e6]
            .iter()
            .enumerate()
            .map(|(i, r)| (r * scale, 30.0 + 2.5 * i as f64))
            .collect()
    }

    #[test]
    fn identical_curves_give_zero() {
        assert!(bd_rate(&curve(1.0), &curve(1.0)).unwrap().percent.abs() < 1e-9);
        assert!(bd_rate_poly(&curve(1.0), &curve(1.0)).unwrap().abs() < 1e-6);
    }

    #[test]
    fn half_the_bytes_at_every_quality_is_minus_fifty_percent() {
        let b = bd_rate(&curve(1.0), &curve(0.5)).unwrap();
        assert!((b.percent + 50.0).abs() < 1e-6, "{}", b.percent);
        let p = bd_rate_poly(&curve(1.0), &curve(0.5)).unwrap();
        assert!((p + 50.0).abs() < 1e-6, "{p}");
    }

    #[test]
    fn disjoint_quality_ranges_have_no_bd_rate() {
        let high: Vec<_> = curve(1.0).iter().map(|&(r, q)| (r, q + 100.0)).collect();
        assert!(bd_rate(&curve(1.0), &high).is_none());
    }

    #[test]
    fn frontier_drops_a_point_beaten_at_the_same_rate() {
        let (kept, dropped) = frontier(&[(3.5e6, 30.0), (3.5e6, 33.0), (6.0e6, 35.0)]);
        assert_eq!(dropped, 1);
        assert_eq!(kept, vec![(3.5e6, 33.0), (6.0e6, 35.0)]);
    }

    #[test]
    fn pchip_passes_through_its_points_and_stays_monotone() {
        let (x, y) = ([0.0, 1.0, 2.0, 3.0], [0.0, 0.1, 2.0, 2.1]);
        for i in 0..4 {
            assert!((pchip(&x, &y, x[i]) - y[i]).abs() < 1e-12);
        }
        let mut last = f64::NEG_INFINITY;
        for k in 0..=300 {
            let v = pchip(&x, &y, k as f64 / 100.0);
            assert!(v >= last - 1e-12);
            last = v;
        }
    }
}
