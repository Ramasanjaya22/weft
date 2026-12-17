//! Compress material channels into a TSNC bundle on the GPU, and decompress it.
//!
//! The trainer runs Intel's own TSNC training kernels (MIT, compiled from their HLSL with dxc
//! and committed here as SPIR-V, so no shader toolchain is needed) on a Vulkan compute queue.
//! It picks a compute-only queue at low global priority, so the desktop stays responsive.
//!
//! ```no_run
//! use rdna_latent_encode::{compress, decompress, CompressOptions, Material, Preset};
//!
//! # fn main() -> rdna_latent_encode::Result<()> {
//! let mut material = Material::new(4)?;
//! material.push("base_r", vec![0.1, 0.9, 0.4, 0.6, 0.2, 0.8, 0.5, 0.3, 0.7, 0.1, 0.9, 0.4, 0.6, 0.2, 0.8, 0.5])?;
//! // ... at least four varying channels in total, at most twelve ...
//! let bundle = compress(&material, Preset::Low, &CompressOptions::default())?;
//! bundle.write("material.tsnc")?;
//! let decoded = decompress(&bundle.bytes, 0)?;
//! assert_eq!(decoded.channels, bundle.channels.len());
//! # Ok(()) }
//! ```
//!
//! Quality against BC layouts on six CC0 materials is in the repository's
//! `docs/bible/decisions.md`. The default is Intel's recipe; `CompressOptions::prefer_normals`
//! trades pooled PSNR for better worst-case normals.
#![warn(missing_docs)]

#[doc(hidden)]
#[allow(missing_docs)]
pub mod export;
#[doc(hidden)]
#[allow(missing_docs)]
pub mod gpu;
#[doc(hidden)]
#[allow(missing_docs)]
pub mod train;

use std::path::Path;

pub use anyhow::{Error, Result};
pub use rdna_latent::tsnc::Tsnc;
pub use train::Channel;

/// `TsncGradientData` stride in bytes: value, gradient, two Adam moments.
#[doc(hidden)]
pub const GRADIENT_STRIDE: usize = 16;

/// Little-endian bytes of a `u32` slice.
#[doc(hidden)]
pub fn le_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

const INIT_LATENT: &[u8] = include_bytes!("../spirv/dxc_init_latent_dispatch.spv");
const ADAM: &[u8] = include_bytes!("../spirv/dxc_adam_paper_dispatch.spv");
const BACKWARD: [(&str, &[u8]); 6] = [
    ("d16_o6_relu", include_bytes!("../spirv/train_backward_d16_o6_relu.spv")),
    ("d16_o9_relu", include_bytes!("../spirv/train_backward_d16_o9_relu.spv")),
    ("d16_o12_relu", include_bytes!("../spirv/train_backward_d16_o12_relu.spv")),
    ("d32_o6_silu", include_bytes!("../spirv/train_backward_d32_o6_silu.spv")),
    ("d32_o9_silu", include_bytes!("../spirv/train_backward_d32_o9_silu.spv")),
    ("d32_o12_silu", include_bytes!("../spirv/train_backward_d32_o12_silu.spv")),
];

/// Intel's four compression presets. Larger presets keep more latent resolution and a wider
/// network, so they are bigger on disk and take longer to train.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Preset {
    /// 100 iterations, for a quick look. Same size as `Low`.
    Preview,
    /// 10,000 iterations, 16-wide ReLU network, latents at 1/1, 1/2, 1/4, 1/8.
    Low,
    /// 10,000 iterations, 32-wide SiLU network, latents at 1/1, 1/1, 1/2, 1/4.
    Medium,
    /// 10,000 iterations, 32-wide SiLU network, latents at 1/1, 1/1, 1/2, 1/2.
    High,
}

impl Preset {
    /// All presets, smallest first.
    pub const ALL: [Preset; 4] = [Preset::Preview, Preset::Low, Preset::Medium, Preset::High];

    /// Upper-case name, as Intel's API spells it.
    pub fn name(self) -> &'static str {
        self.spec().name
    }

    fn spec(self) -> &'static train::Preset {
        &train::PRESETS[self as usize]
    }
}

impl std::fmt::Display for Preset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for Preset {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Preset::ALL
            .into_iter()
            .find(|p| p.name().eq_ignore_ascii_case(s))
            .ok_or_else(|| anyhow::anyhow!("unknown preset {s} (preview|low|medium|high)"))
    }
}

/// A set of square, power-of-two material channels to compress together.
pub struct Material {
    size: u32,
    channels: Vec<Channel>,
}

impl Material {
    /// An empty material of `size` x `size` texels. `size` must be a power of two.
    pub fn new(size: u32) -> Result<Self> {
        anyhow::ensure!(size.is_power_of_two(), "size {size} is not a power of two");
        Ok(Material { size, channels: Vec::new() })
    }

    /// Add one channel: `plane` is row-major, `size * size` values in [0, 1]. Returns `false`
    /// and stores nothing when the plane is constant (TSNC carries only varying channels).
    pub fn push(&mut self, name: impl Into<String>, plane: Vec<f32>) -> Result<bool> {
        let name = name.into();
        let n = self.size as usize * self.size as usize;
        anyhow::ensure!(plane.len() == n, "{name}: {} values, expected {n}", plane.len());
        anyhow::ensure!(self.channels.len() < 12, "TSNC carries at most 12 channels");
        Ok(match Channel::new(name, plane) {
            Some(c) => {
                self.channels.push(c);
                true
            }
            None => false,
        })
    }

    /// Load a Poly Haven style folder `<dir>/<asset>_{diff,nor_gl,arm,disp}_2k.jpg`, where
    /// `<asset>` is the folder name. Constant channels are dropped.
    pub fn from_polyhaven_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let asset = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let (size, channels) = train::load(dir, asset)?;
        Ok(Material { size, channels })
    }

    /// Side length in texels.
    pub fn size(&self) -> u32 {
        self.size
    }

    /// The stored (varying) channels, in bundle output order.
    pub fn channels(&self) -> &[Channel] {
        &self.channels
    }
}

/// Settings for [`compress`].
#[derive(Clone, Debug, Default)]
pub struct CompressOptions {
    /// Override the preset's iteration count, for quick tests. `None` keeps Intel's recipe.
    pub iterations: Option<u32>,
    /// Print progress to stderr.
    pub verbose: bool,
    /// Train `normal_*` channels for their worst-case error instead of Intel's per-channel loss
    /// scale. Measured on six materials: normal p99 improves on every one, but pooled PSNR and
    /// FLIP on a lit render get worse, so it is off by default.
    pub prefer_normals: bool,
}

/// A trained bundle.
pub struct Compressed {
    /// The `.tsnc` file contents.
    pub bytes: Vec<u8>,
    /// Channel name of each bundle output, in order. Not stored in `.tsnc` itself.
    pub channels: Vec<String>,
    /// GPU training wall time in seconds.
    pub train_seconds: f64,
}

impl Compressed {
    /// Parse the bytes back into a [`Tsnc`].
    pub fn tsnc(&self) -> Result<Tsnc> {
        Ok(Tsnc::parse(&self.bytes)?)
    }

    /// Write `path` (the bundle) and `path` with extension `channels` (comma-separated names).
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let sidecar = path.with_extension("channels");
        std::fs::write(path, &self.bytes).map_err(|e| anyhow::anyhow!("writing {}: {e}", path.display()))?;
        std::fs::write(&sidecar, self.channels.join(",")).map_err(|e| anyhow::anyhow!("writing {}: {e}", sidecar.display()))?;
        Ok(())
    }
}

/// Train a TSNC bundle for `material` on the first Vulkan device with a compute queue.
///
/// Needs 4 to 12 varying channels. Training takes seconds for [`Preset::Preview`] and a few
/// minutes for the others on an RX 9060 XT. Each call creates and releases its own device.
pub fn compress(material: &Material, preset: Preset, options: &CompressOptions) -> Result<Compressed> {
    let n = material.channels.len();
    anyhow::ensure!((4..=12).contains(&n), "{n} varying channels; the encoder needs 4 to 12");
    let spec = preset.spec();
    let outputs = n.div_ceil(3) * 3;
    let act = if spec.activation == rdna_latent::tsnc::Activation::Silu { "silu" } else { "relu" };
    let key = format!("d{}_o{outputs}_{act}", spec.depth);
    let backward = BACKWARD
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, b)| words(b))
        .ok_or_else(|| anyhow::anyhow!("no backward kernel for {key}"))?;
    let (init, adam) = (words(INIT_LATENT), words(ADAM));
    let trained = unsafe {
        train::train(
            spec,
            options.iterations,
            material.size,
            &material.channels,
            train::Shaders { init_latent: &init, adam: &adam, backward: &backward },
            preset.name(),
            train::Options { subgroup: Some(32), profile: false, verbose: options.verbose, intel_loss_scale: !options.prefer_normals, normal_l2: false },
        )?
    };
    Ok(Compressed {
        bytes: trained.bytes.ok_or_else(|| anyhow::anyhow!("trainer returned no bundle"))?,
        channels: material.channels.iter().map(|c| c.name.clone()).collect(),
        train_seconds: trained.train_seconds,
    })
}

/// One decoded mip level.
pub struct Decompressed {
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Values per texel (the bundle's output count).
    pub channels: usize,
    /// Row-major texels, `channels` values each, in the bundle's output order.
    pub texels: Vec<f32>,
}

/// Decode mip `mip` of a `.tsnc` bundle on the CPU (the bit-exact reference). For GPU decode
/// at sample time, use `rdna-latent-vk`.
pub fn decompress(bytes: &[u8], mip: u32) -> Result<Decompressed> {
    let tsnc = Tsnc::parse(bytes)?;
    let channels = tsnc.output_channels();
    let (width, height, texels) = tsnc.decode_mip(mip)?;
    Ok(Decompressed { width, height, channels, texels })
}
