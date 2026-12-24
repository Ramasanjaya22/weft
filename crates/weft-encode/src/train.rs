//! Route A encoder: Intel's training kernels on this GPU, driven by this host, one preset at a
//! time, written out as a `.tsnc` that this repo's own reader decodes.
//!
//! Host recipe from `tsnc_compress_private.cpp` (Intel, MIT), line numbers there:
//! - presets 225-268: depth, iterations, activation, learning rates, latent downscale
//! - per iteration 1794-1840: decay both learning rates toward a floor, `backward`, Adam on the
//!   three MLP layers, Adam on the four latents; Adam step index = iteration
//! - latents 1018-1135, 2076-2092: latent l is `source / downscale[l]` with the source chain
//!   minus log2(downscale) mips; every value starts normal-random, then `init_latent` per mip
//! - backward constants 1378-1408: window 512, `lodMax` = longest latent chain's mip count,
//!   loss scale = inverse colour transform
//! Deviations, each deliberate: Adam moments in the paper's form and a waterfall gradient store
//! (both measured in this lab); per-channel colour transform = 1/std, as the earlier probe did
//! (Intel's `imageTransformAndMean` was not read); MLP init approximates `fillWeightBiasBuffer`;
//! export uses the trainer's quantizer and round-to-nearest fp16 (two defects of Intel's
//! exporter, `docs/archive/TSNC-STUDY.md`).

use std::path::Path;

use ash::vk;
use half::f16;
use weft::tsnc::{Activation, Tsnc, TsncLatent, TsncLayer};

use crate::export::pack_latent_opts;
use crate::gpu::{Bind, Buffer, Gpu};
use crate::{le_words, GRADIENT_STRIDE};

pub struct Preset {
    pub name: &'static str,
    pub depth: u32,
    pub activation: Activation,
    iterations: u32,
    downscale: [u32; 4],
}

impl Preset {
    /// Iterations in Intel's recipe for this preset.
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
}

pub const PRESETS: [Preset; 6] = [
    Preset {
        name: "PREVIEW",
        depth: 16,
        activation: Activation::Relu,
        iterations: 100,
        downscale: [1, 2, 4, 8],
    },
    Preset {
        name: "LOW",
        depth: 16,
        activation: Activation::Relu,
        iterations: 10_000,
        downscale: [1, 2, 4, 8],
    },
    Preset {
        name: "MEDIUM",
        depth: 32,
        activation: Activation::Silu,
        iterations: 10_000,
        downscale: [1, 1, 2, 4],
    },
    Preset {
        name: "HIGH",
        depth: 32,
        activation: Activation::Silu,
        iterations: 10_000,
        downscale: [1, 1, 2, 2],
    },
    Preset {
        name: "ULTRA",
        depth: 32,
        activation: Activation::Silu,
        iterations: 10_000,
        downscale: [1, 1, 1, 1],
    },
    Preset {
        name: "WIDE",
        depth: 64,
        activation: Activation::Silu,
        iterations: 10_000,
        downscale: [1, 1, 2, 2],
    },
];

const WINDOW: u32 = 512;
const LR_LATENT: f32 = 0.1;
const LR_MLP: f32 = 0.01;
const INPUTS: u32 = 12;
const CHUNK: u32 = 5;
const SLOT: u64 = 256;

/// Intel's host RNG (`nextRandom64`, SplitMix64) and its uniform and normal draws.
struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

/// One material channel as a square float plane in [0, 1], row-major.
#[derive(Clone)]
pub struct Channel {
    /// Channel name, for example `base_r` or `normal_x`. Names starting with `normal_` are
    /// trained for tail error (normal p99) rather than average error; see `train`.
    pub name: String,
    pub(crate) plane: Vec<f32>,
    pub(crate) mean: f32,
    pub(crate) std: f32,
}

impl Channel {
    /// Wrap a plane. Returns `None` for a constant plane: TSNC stores only channels that vary,
    /// and a constant channel is restored from its value by the caller.
    pub fn new(name: impl Into<String>, plane: Vec<f32>) -> Option<Self> {
        let n = plane.len().max(1) as f64;
        let mean = plane.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
        let var = plane
            .iter()
            .map(|v| (f64::from(*v) - mean).powi(2))
            .sum::<f64>()
            / n;
        (var > 0.0).then(|| Channel {
            name: name.into(),
            plane,
            mean: mean as f32,
            std: var.sqrt() as f32,
        })
    }

    /// Mean of the plane.
    pub fn mean(&self) -> f32 {
        self.mean
    }

    /// Population standard deviation of the plane.
    pub fn std(&self) -> f32 {
        self.std
    }
}

/// The material's maps as float planes in [0, 1], keeping only channels that vary.
pub fn load(dir: &Path, asset: &str) -> anyhow::Result<(u32, Vec<Channel>)> {
    let maps: [(&str, [&'static str; 3]); 4] = [
        ("diff", ["base_r", "base_g", "base_b"]),
        ("nor_gl", ["normal_x", "normal_y", "normal_z"]),
        ("arm", ["ao", "roughness", "metalness"]),
        ("disp", ["displacement", "", ""]),
    ];
    let mut size = 0u32;
    let mut channels = Vec::new();
    for (map, names) in maps {
        let path = dir.join(format!("{asset}_{map}_2k.jpg"));
        let bytes = std::fs::read(&path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&bytes));
        let pixels = decoder
            .decode()
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let info = decoder
            .info()
            .ok_or_else(|| anyhow::anyhow!("no frame info"))?;
        let (w, h) = (u32::from(info.width), u32::from(info.height));
        anyhow::ensure!(
            w == h && w.is_power_of_two(),
            "{} is {w}x{h}",
            path.display()
        );
        anyhow::ensure!(size == 0 || size == w, "maps differ in size");
        size = w;
        let n = (w * h) as usize;
        let stride = pixels.len() / n;
        for (c, name) in names.iter().enumerate() {
            if name.is_empty() {
                continue;
            }
            let k = c.min(stride - 1);
            let plane: Vec<f32> = (0..n)
                .map(|i| f32::from(pixels[i * stride + k]) / 255.0)
                .collect();
            if let Some(channel) = Channel::new(*name, plane) {
                channels.push(channel);
            }
        }
    }
    anyhow::ensure!(
        channels.len() <= 12,
        "{} channels, TSNC carries at most 12",
        channels.len()
    );
    Ok((size, channels))
}

/// Normalized targets packed three channels per RGBA32F texture, with a 2x2 box mip chain.
/// Textures and rows are filled in parallel; every element is independent so the bytes are
/// identical to the sequential version.
fn targets(size: u32, channels: &[Channel]) -> Vec<Vec<(u32, u32, Vec<f32>)>> {
    use rayon::prelude::*;
    let textures = channels.len().div_ceil(3);
    (0..textures)
        .into_par_iter()
        .map(|t| {
            let n = (size * size) as usize;
            let w = size as usize;
            let mut level: Vec<f32> = vec![0.0; n * 4];
            level
                .par_chunks_mut(w * 4)
                .enumerate()
                .for_each(|(y, row)| {
                    let i0 = y * w;
                    for x in 0..w {
                        let i = i0 + x;
                        for c in 0..3 {
                            if let Some(ch) = channels.get(t * 3 + c) {
                                row[x * 4 + c] = (ch.plane[i] - ch.mean) / ch.std;
                            }
                        }
                        row[x * 4 + 3] = 1.0;
                    }
                });
            let mut chain = vec![(size, size, level)];
            while chain.last().unwrap().0 > 1 {
                let (w, _, prev) = chain.last().unwrap();
                let (w, half) = (*w as usize, (*w / 2) as usize);
                let mut next = vec![0.0f32; half * half * 4];
                next.par_chunks_mut(half * 4)
                    .enumerate()
                    .for_each(|(y, row)| {
                        for x in 0..half {
                            for c in 0..4 {
                                let at = |xx: usize, yy: usize| prev[(yy * w + xx) * 4 + c];
                                row[x * 4 + c] = 0.25
                                    * (at(2 * x, 2 * y)
                                        + at(2 * x + 1, 2 * y)
                                        + at(2 * x, 2 * y + 1)
                                        + at(2 * x + 1, 2 * y + 1));
                            }
                        }
                    });
                chain.push((half as u32, half as u32, next));
            }
            chain
        })
        .collect()
}

struct Latent {
    width: u32,
    mips: u32,
    offsets: Vec<u32>,
    elements: usize,
    data: Buffer,
    dims: Buffer,
    offs: Buffer,
}

fn blocks(w: u32, h: u32) -> u32 {
    (w.div_ceil(4) * h.div_ceil(4)).max(1)
}

/// `fillWeightBiasBuffer`, approximated: normal weights, then each output column scaled to unit
/// variance and centred over 10,000 sample inputs (uniform for the latent layer, rectified
/// normal for hidden layers); biases make the mean zero.
fn init_layer(rng: &mut SplitMix, inputs: usize, outputs: usize, first: bool) -> Vec<f32> {
    let mut w: Vec<f32> = (0..inputs * outputs).map(|_| rng.normal()).collect();
    let rows: Vec<Vec<f32>> = (0..10_000)
        .map(|_| {
            (0..inputs)
                .map(|_| {
                    if first {
                        rng.uniform() as f32
                    } else {
                        rng.normal().max(0.0)
                    }
                })
                .collect()
        })
        .collect();
    let mut bias = vec![0.0f32; outputs];
    for o in 0..outputs {
        let z: Vec<f64> = rows
            .iter()
            .map(|x| {
                (0..inputs)
                    .map(|i| f64::from(w[i * outputs + o] * x[i]))
                    .sum()
            })
            .collect();
        let mean = z.iter().sum::<f64>() / z.len() as f64;
        let std = (z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / z.len() as f64)
            .sqrt()
            .max(1e-6);
        for i in 0..inputs {
            w[i * outputs + o] /= std as f32;
        }
        bias[o] = (-mean / std) as f32;
    }
    w.extend(bias);
    w
}

/// The `value` field of the first `count` elements. One bulk copy out of the mapped buffer:
/// element-wise reads of mappable VRAM cost minutes for a 2048^2 latent.
fn values(buf: &Buffer, count: usize) -> Vec<f32> {
    use rayon::prelude::*;
    buf.bytes()[..count * GRADIENT_STRIDE]
        .par_chunks_exact(GRADIENT_STRIDE)
        .map(|e| f32::from_le_bytes([e[0], e[1], e[2], e[3]]))
        .collect()
}

/// The `value` field of a contiguous 4-byte-per-element staging buffer.
fn values_compact(buf: &Buffer, count: usize) -> Vec<f32> {
    use rayon::prelude::*;
    buf.bytes()[..count * 4]
        .par_chunks_exact(4)
        .map(|e| f32::from_le_bytes([e[0], e[1], e[2], e[3]]))
        .collect()
}

/// Compact one latent's gradient buffer into host (system) memory with a GPU pass, so the
/// exporter reads 4 bytes per element from RAM instead of the 16-byte stride from VRAM BAR.
unsafe fn compact_latent(
    gpu: &Gpu,
    compact: &crate::gpu::Kernel,
    src: &Buffer,
    elements: usize,
) -> anyhow::Result<Buffer> {
    let dst = gpu.staging_buffer(elements * 4, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    let mut ubo = gpu.buffer(16, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    ubo.bytes_mut()[..4].copy_from_slice(&(elements as u32).to_le_bytes());
    let set = gpu.set(
        compact,
        &[
            (0, Bind::Uniform(&ubo)),
            (1, Bind::Storage(src)),
            (2, Bind::Storage(&dst)),
        ],
    )?;
    let workgroups = (elements as u64).div_ceil(64);
    let gx = workgroups.min(65_535) as u32;
    let gy = workgroups.div_ceil(gx as u64) as u32;
    gpu.record(|r| r.dispatch(compact, set, &[], (gx, gy, 1)))?;
    Ok(dst)
}

pub struct Shaders<'a> {
    pub init_latent: &'a [u32],
    pub adam: &'a [u32],
    pub backward: &'a [u32],
}

/// Measurement knobs. `subgroup` forces wave32 or wave64 on `backward`; `profile` times every
/// iteration with GPU timestamps (backward, then the seven Adams), drops the first chunk as
/// warm-up, prints the medians and skips the export.
#[derive(Default)]
pub struct Options {
    pub subgroup: Option<u32>,
    pub profile: bool,
    /// Print setup and per-1000-iteration progress to stderr.
    pub verbose: bool,
    /// Use Intel's loss scale on every channel, normals included (the pre-fix recipe), for
    /// A/B measurements in the lab.
    pub intel_loss_scale: bool,
    /// L2 loss on `normal_*` outputs instead of Intel's L1 (needs kernels built with
    /// lab/dxc-oracle/shim/loss-mask.sh; the mask travels in the cbuffer padding word).
    pub normal_l2: bool,
    /// Multiply the gradient of normal_* channels (relative to Intel's scale); None = 1.0.
    pub normal_boost: Option<f32>,
    /// Experimental RDO quantization drop level (0 = off). Carried in the unused
    /// latentTextureConstants padding word to the RDO backward kernel.
    pub rdo_drop: u32,
    /// Pick the nearest endpoint code on the dropped grid instead of truncating (export only).
    pub rdo_round: bool,
}

/// What `train` produced: the `.tsnc` bytes (absent in profile mode) and timings.
pub struct Trained {
    pub bytes: Option<Vec<u8>>,
    pub setup_seconds: f64,
    pub train_seconds: f64,
}

pub unsafe fn train(
    preset: &Preset,
    iterations: Option<u32>,
    size: u32,
    channels: &[Channel],
    shaders: Shaders,
    label: &str,
    options: Options,
) -> anyhow::Result<Trained> {
    let iterations = iterations.unwrap_or(preset.iterations);
    let gpu = Gpu::new()?;
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let started = std::time::Instant::now();
    if options.verbose {
        eprintln!(
            "{}: {label} on {}, {iterations} iterations",
            preset.name, gpu.name
        );
    }

    let mut rng = SplitMix(0x1234_5678_9ABC_DEF0);
    let source_mips = size.ilog2() + 1;

    // Latents: random values, then init_latent per mip.
    let mut latents = Vec::new();
    for &d in &preset.downscale {
        let width = (size / d).max(1);
        let mips = if source_mips > d.ilog2() {
            source_mips - d.ilog2()
        } else {
            source_mips
        };
        let mut offsets = Vec::new();
        let mut total = 0u32;
        let mut dims_words = Vec::new();
        for m in 0..mips {
            let w = (width >> m).max(1);
            offsets.push(total * 22);
            total += blocks(w, w);
            dims_words.extend([w, w]);
        }
        let elements = total as usize * 22;
        let mut data = gpu.buffer(elements * GRADIENT_STRIDE, storage)?;
        {
            let bytes = data.bytes_mut();
            for i in 0..elements {
                bytes[i * GRADIENT_STRIDE..i * GRADIENT_STRIDE + 4]
                    .copy_from_slice(&rng.normal().to_le_bytes());
            }
        }
        let mut dims = gpu.buffer(dims_words.len() * 4, storage)?;
        dims.bytes_mut().copy_from_slice(&le_words(&dims_words));
        let mut offs = gpu.buffer(offsets.len() * 4, storage)?;
        offs.bytes_mut().copy_from_slice(&le_words(&offsets));
        latents.push(Latent {
            width,
            mips,
            offsets,
            elements,
            data,
            dims,
            offs,
        });
    }
    let init = gpu.kernel(
        shaders.init_latent,
        "init_latent",
        &[
            (0, vk::DescriptorType::UNIFORM_BUFFER),
            (10, vk::DescriptorType::STORAGE_BUFFER),
            (11, vk::DescriptorType::STORAGE_BUFFER),
            (20, vk::DescriptorType::STORAGE_BUFFER),
        ],
        64,
    )?;
    for l in &latents {
        for m in 0..l.mips {
            let w = (l.width >> m).max(1);
            let (bw, bh) = (w.div_ceil(4), w.div_ceil(4));
            let mut ubo = gpu.buffer(32, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
            ubo.bytes_mut()
                .copy_from_slice(&le_words(&[bw, bh, 1, m, l.mips, 0, 0, 0]));
            let set = gpu.set(
                &init,
                &[
                    (0, Bind::Uniform(&ubo)),
                    (10, Bind::Storage(&l.dims)),
                    (11, Bind::Storage(&l.offs)),
                    (20, Bind::Storage(&l.data)),
                ],
            )?;
            gpu.record(|r| r.dispatch(&init, set, &[], (bw.div_ceil(32), bh.div_ceil(32), 1)))?;
        }
    }

    // MLP: 12 -> depth -> depth -> 3 * textures.
    let depth = preset.depth as usize;
    let outputs = channels.len().div_ceil(3) * 3;
    let shapes = [(INPUTS as usize, depth), (depth, depth), (depth, outputs)];
    let mut layers = Vec::new();
    for (k, (i, o)) in shapes.iter().enumerate() {
        let w = init_layer(&mut rng, *i, *o, k == 0);
        let mut b = gpu.buffer(w.len() * GRADIENT_STRIDE, storage)?;
        for (n, v) in w.iter().enumerate() {
            b.bytes_mut()[n * GRADIENT_STRIDE..n * GRADIENT_STRIDE + 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        layers.push((b, w.len()));
    }

    // Backward: targets, random state, constants.
    let target_levels = targets(size, channels);
    let mut target_views = Vec::new();
    for t in &target_levels {
        target_views.push(gpu.image_rgba32f(t)?);
    }
    let sampler = gpu.sampler(vk::SamplerAddressMode::REPEAT)?;
    let mut random = gpu.buffer((WINDOW * WINDOW) as usize * 4, storage)?;
    let seeds: Vec<u32> = (0..WINDOW * WINDOW).map(|_| rng.next() as u32).collect();
    random.bytes_mut().copy_from_slice(&le_words(&seeds));
    let lod_max = latents.iter().map(|l| l.mips).max().unwrap_or(1) as f32;
    let mut cb = le_words(&[WINDOW, WINDOW]);
    cb.extend_from_slice(&lod_max.to_le_bytes());
    // `backwardPadding` carries the per-output loss mask: bit set = L2, clear = Intel's L1.
    let l2_mask = if options.normal_l2 {
        channels
            .iter()
            .enumerate()
            .filter(|(_, c)| c.name.starts_with("normal_"))
            .fold(0u32, |m, (i, _)| m | 1 << i)
    } else {
        0
    };
    cb.extend_from_slice(&l2_mask.to_le_bytes());
    let rdo_bits = options.rdo_drop;
    for l in &latents {
        cb.extend_from_slice(&le_words(&[l.mips, 0, 0, rdo_bits]));
    }
    let mut scales = [0.0f32; 12];
    // Loss scale undoes the per-channel standardisation applied to targets above (ch.std),
    // matching Intel's own backward constants and `inverseColorTransform` (confirmed against
    // tsnc_compress_private.cpp upstream). For channels scored by pooled PSNR this is fine,
    // but normal_x/y/z are scored by p99 (a tail metric, not an average), and their naturally
    // low std (brick 0.03-0.07, metal 0.01-0.02, both measured) makes this rescale crush
    // their gradient on the rare high-frequency pixels that drive p99 -- PSNR stays high
    // because the bulk of a normal map is near-flat. Measured: disabling the rescale
    // everywhere fixed metal's p99 (20.03 -> 5.62 deg) but made brick's slightly worse
    // (16.25 -> 16.92), matching NVIDIA's NTC paper finding that specialised per-texture-type
    // losses did not help them universally either. This keeps std for every channel scored
    // by PSNR, and uses the standardisation's own equal-gradient scale (1.0) only for the
    // channels actually scored by a tail metric: brick p99 16.25 -> 12.46 deg, metal 20.03 ->
    // 3.75 deg, both at a pooled-PSNR cost (brick -1.2 dB, metal -3.4 dB). On four held-out
    // materials it still lost normal p99 to the BC5 layout and lost FLIP to Intel's scale, so
    // it is opt-in (`intel_loss_scale = false`), see docs/bible/decisions.md.
    for (c, ch) in channels.iter().enumerate() {
        let is_tail_scored = ch.name.starts_with("normal_");
        scales[c] = if is_tail_scored {
            match (options.normal_boost, options.intel_loss_scale) {
                (Some(k), _) => ch.std * k,
                (None, false) => 1.0,
                (None, true) => ch.std,
            }
        } else {
            ch.std
        };
    }
    for s in scales {
        cb.extend_from_slice(&s.to_le_bytes());
    }
    let mut backward_ubo = gpu.buffer(128, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    backward_ubo.bytes_mut().copy_from_slice(&cb);

    let mut kinds = vec![
        (0, vk::DescriptorType::UNIFORM_BUFFER),
        (30, vk::DescriptorType::STORAGE_BUFFER),
    ];
    let mut binds = vec![
        (0, Bind::Uniform(&backward_ubo)),
        (30, Bind::Storage(&random)),
    ];
    for (i, l) in latents.iter().enumerate() {
        let i = i as u32;
        kinds.extend([
            (10 + 2 * i, vk::DescriptorType::STORAGE_BUFFER),
            (11 + 2 * i, vk::DescriptorType::STORAGE_BUFFER),
            (31 + i, vk::DescriptorType::STORAGE_BUFFER),
        ]);
        binds.extend([
            (10 + 2 * i, Bind::Storage(&l.dims)),
            (11 + 2 * i, Bind::Storage(&l.offs)),
            (31 + i, Bind::Storage(&l.data)),
        ]);
    }
    for (i, (b, _)) in layers.iter().enumerate() {
        kinds.push((35 + i as u32, vk::DescriptorType::STORAGE_BUFFER));
        binds.push((35 + i as u32, Bind::Storage(b)));
    }
    for (t, view) in target_views.iter().enumerate() {
        kinds.push((18 + t as u32, vk::DescriptorType::SAMPLED_IMAGE));
        binds.push((18 + t as u32, Bind::SampledImage(*view)));
    }
    kinds.push((40, vk::DescriptorType::SAMPLER));
    binds.push((40, Bind::Sampler(sampler)));
    let backward = gpu.kernel_with(shaders.backward, "backward", &kinds, 1, options.subgroup)?;
    let backward_set = gpu.set(&backward, &binds)?;

    // Adam: one set per parameter buffer, constants from a ring read at dynamic offsets.
    let targets_adam: Vec<(&Buffer, usize, bool)> = layers
        .iter()
        .map(|(b, n)| (b, *n, false))
        .chain(latents.iter().map(|l| (&l.data, l.elements, true)))
        .collect();
    let per_iteration = targets_adam.len();
    let mut ring = gpu.buffer(
        CHUNK as usize * per_iteration * SLOT as usize,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?;
    let adam = gpu.kernel(
        shaders.adam,
        "adam",
        &[
            (0, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC),
            (20, vk::DescriptorType::STORAGE_BUFFER),
        ],
        per_iteration as u32,
    )?;
    let mut adam_sets = Vec::new();
    for (b, _, _) in &targets_adam {
        adam_sets.push(gpu.set(
            &adam,
            &[(0, Bind::UniformDynamic(&ring, 64)), (20, Bind::Storage(b))],
        )?);
    }
    // Intel's dispatch shapes: MLP layers 1677-1714, latents 1731-1756.
    let shapes_adam: Vec<(u32, u32)> = targets_adam
        .iter()
        .map(|(_, n, latent)| {
            let groups = n.div_ceil(4) as u32;
            // The Adam kernel is numthreads(32, 32) and derives its element index from
            // dispatchThreadId.x + dx * dispatchThreadId.y. dx must be the thread id width of the
            // dispatch (a multiple of 32), otherwise thread x >= dx aliases the next row and two
            // threads update the same optimizer element (a data race, and the source of the
            // encoder's run-to-run nondeterminism).
            let dx = if *latent {
                ((groups as f64).sqrt() as u32).max(1).div_ceil(32) * 32
            } else {
                32
            };
            (dx, groups.div_ceil(dx).max(1))
        })
        .collect();

    let (mut lr_mlp, mut lr_latent) = (LR_MLP, LR_LATENT);
    let queries = gpu.timestamp_pool(CHUNK * 3)?;
    let (mut backward_ms, mut adam_ms) = (Vec::new(), Vec::new());
    let setup = started.elapsed().as_secs_f64();
    if options.verbose {
        eprintln!("  [timing] setup {setup:.2}s");
    }
    let loop_start = std::time::Instant::now();
    let mut index = 0u32;
    while index < iterations {
        let count = CHUNK.min(iterations - index);
        {
            let bytes = ring.bytes_mut();
            for k in 0..count {
                let step = index + k;
                // 1815-1816: decay toward a floor, before this iteration's update.
                lr_mlp = 0.99995 * lr_mlp + (1.0 - 0.99995) * 0.001;
                lr_latent = 0.99995 * lr_latent + (1.0 - 0.99995) * 0.005;
                let t = step as f32 + 1.0;
                let ib = |b: f32| 1.0 / (1.0 - b.powf(t)).max(1.0e-12);
                for (j, ((_, n, latent), (dx, dy))) in
                    targets_adam.iter().zip(&shapes_adam).enumerate()
                {
                    let lr = if *latent { lr_latent } else { lr_mlp };
                    let mut c = le_words(&[*n as u32, *dx, *dy, 1]);
                    for f in [lr, 0.9, 0.999, ib(0.9), ib(0.999)] {
                        c.extend_from_slice(&f.to_le_bytes());
                    }
                    c.extend_from_slice(&step.to_le_bytes());
                    let at = ((k as usize * per_iteration) + j) * SLOT as usize;
                    bytes[at..at + 40].copy_from_slice(&c);
                }
            }
        }
        gpu.record(|r| {
            if options.profile {
                r.reset_queries(queries, CHUNK * 3);
            }
            for k in 0..count {
                if options.profile {
                    r.timestamp(queries, 3 * k);
                }
                r.dispatch(&backward, backward_set, &[], (WINDOW / 16, WINDOW / 16, 1));
                r.barrier();
                if options.profile {
                    r.timestamp(queries, 3 * k + 1);
                }
                for (j, ((dx, dy), set)) in shapes_adam.iter().zip(&adam_sets).enumerate() {
                    let offset = ((k as usize * per_iteration) + j) as u32 * SLOT as u32;
                    r.dispatch(
                        &adam,
                        *set,
                        &[offset],
                        (dx.div_ceil(32).max(1), dy.div_ceil(32).max(1), 1),
                    );
                }
                r.barrier();
                if options.profile {
                    r.timestamp(queries, 3 * k + 2);
                }
            }
        })?;
        if options.profile && index > 0 {
            let t = gpu.timestamps(queries, count * 3)?;
            for k in 0..count as usize {
                backward_ms.push((t[3 * k + 1] - t[3 * k]) as f64 * gpu.timestamp_ns * 1e-6);
                adam_ms.push((t[3 * k + 2] - t[3 * k + 1]) as f64 * gpu.timestamp_ns * 1e-6);
            }
        }
        index += count;
        if options.verbose && (index.is_multiple_of(1000) || index == iterations) {
            eprintln!(
                "  {index:>6}/{iterations}  {:.1} s  lr_mlp {lr_mlp:.5} lr_latent {lr_latent:.5}",
                loop_start.elapsed().as_secs_f64()
            );
        }
    }
    let train_seconds = loop_start.elapsed().as_secs_f64();
    if options.profile {
        let stats = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
            (at(0.5), at(0.1), at(0.9))
        };
        let (b, b10, b90) = stats(&mut backward_ms);
        let (a, a10, a90) = stats(&mut adam_ms);
        println!(
            "profile\t{}\twave {}\tbackward {b:.3} ms ({b10:.3}..{b90:.3})\tadam {a:.3} ms ({a10:.3}..{a90:.3})\tn {}",
            preset.name,
            options.subgroup.map_or("default".to_string(), |s| s.to_string()),
            backward_ms.len()
        );
        return Ok(Trained {
            bytes: None,
            setup_seconds: setup,
            train_seconds,
        });
    }

    // Export.
    let export_start = std::time::Instant::now();
    let mut exported = Vec::new();
    for (k, ((b, n), (i, o))) in layers.iter().zip(shapes).enumerate() {
        let v = values(b, *n);
        // The last layer keeps the kernel's output count, a multiple of three, as Intel's bundles
        // do (test1.tsnc: 9) and as TSNC decoders expect; outputs past the material's channels
        // are written as zero weights and bias, so they decode to 0 and change nothing else.
        let real = o;
        let used = |output: usize| k != 2 || output < channels.len();
        let mut weights = Vec::with_capacity(i * real);
        for input in 0..i {
            for output in 0..real {
                let mut w = if used(output) {
                    v[input * o + output]
                } else {
                    0.0
                };
                if k == 2 && used(output) {
                    w *= channels[output].std;
                }
                weights.push(f16::from_f32(w));
            }
        }
        let bias = (0..real)
            .map(|output| {
                if !used(output) {
                    return f16::ZERO;
                }
                let b = v[i * o + output];
                f16::from_f32(if k == 2 {
                    b * channels[output].std + channels[output].mean
                } else {
                    b
                })
            })
            .collect();
        exported.push(TsncLayer {
            width: real as u32,
            height: i as u32,
            weights,
            bias,
        });
    }
    let compact_code = crate::words(crate::COMPACT_VALUES);
    let compact = gpu.kernel(
        &compact_code,
        "main",
        &[
            (0, vk::DescriptorType::UNIFORM_BUFFER),
            (1, vk::DescriptorType::STORAGE_BUFFER),
            (2, vk::DescriptorType::STORAGE_BUFFER),
        ],
        latents.len() as u32,
    )?;
    let mut tsnc_latents = Vec::new();
    for l in &latents {
        let staged = compact_latent(&gpu, &compact, &l.data, l.elements)?;
        let vals = values_compact(&staged, l.elements);
        tsnc_latents.push(TsncLatent {
            width: l.width,
            height: l.width,
            n_mips: l.mips,
            sampler: 0,
            data: pack_latent_opts(
                &vals,
                l.width,
                l.width,
                l.mips,
                &l.offsets,
                options.rdo_drop,
                options.rdo_round,
            ),
        });
    }
    let tsnc = Tsnc {
        hash: 0,
        activation: preset.activation,
        layers: exported
            .try_into()
            .map_err(|_| anyhow::anyhow!("three layers"))?,
        latents: tsnc_latents,
    };
    let bytes = tsnc.to_bytes();
    Tsnc::parse(&bytes)?; // the repo's reader must accept what was written
    if options.verbose {
        eprintln!(
            "  [timing] export {:.2}s",
            export_start.elapsed().as_secs_f64()
        );
    }
    Ok(Trained {
        bytes: Some(bytes),
        setup_seconds: setup,
        train_seconds,
    })
}
