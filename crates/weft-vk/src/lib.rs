//! Vulkan compute backends for NTC decode.
//!
//! `weft-vk` owns no format knowledge: `weft` parses the containers and
//! produces the four latent mips plus the MLP. This crate uploads them and
//! runs one of six compute pipelines (scalar, pack, coopmat16, coopmat32, coopmat32-h16 and
//! coopmat32-wide):
//!
//! * [`DecodePath::Scalar`] — fp16 operands, f32 accumulator, one invocation
//!   per output pixel, manual BC1 decode.
//! * [`DecodePath::CoopMatLegacy`] — `VK_KHR_cooperative_matrix` with fp16 A/B
//!   and f32 C/D, 16x16x16 tiles, one subgroup per 16 pixels, weights read
//!   from the global buffer. Kept as the benchmark baseline.
//! * [`DecodePath::CoopMat`] — the same cooperative-matrix arithmetic over
//!   32x32 output tiles (1024 pixels per workgroup), with the fp16 weights and
//!   the decoded BC1 window staged once in shared memory.
//!
//! All paths decode BC1 in the shader with the same integer/float rules as
//! `weft::bc1`, so the GPU and CPU see identical latents.

pub mod gpu;
pub mod info;
mod np03;
mod pack;
pub mod tsnc;
pub mod vt;

pub use gpu::{
    BatchTimes, Bench, GpuDecoder, Job, OutputDtype, PageAtlas, PendingBatch, StageTimes, TileSpec,
};
pub use info::{query, CoopProp, GpuInfo};
pub use np03::Np03Level;
pub use pack::{PackFormat, PackedJob};
pub use vt::{PageCache, PageCacheStats, PageKey, Plan, Request};

/// Backend request. `Auto` prefers cooperative matrices when the driver
/// advertises a usable fp16 16x16x16 -> f32 configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Scalar,
    CoopMat,
    /// Legacy 16-pixel cooperative-matrix kernel. Benchmark baseline only;
    /// the CLI never exposes it.
    CoopMatLegacy,
    /// 32x32 tile kernel with the previous f32-texel LDS budget. Benchmark
    /// baseline only; the CLI never exposes it.
    CoopMatWide,
}

impl std::str::FromStr for Backend {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "scalar" => Ok(Self::Scalar),
            "coopmat" | "coop" => Ok(Self::CoopMat),
            other => Err(format!("unknown path '{other}' (auto|scalar|coopmat)")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodePath {
    Scalar,
    CoopMat,
    CoopMatLegacy,
    CoopMatWide,
}

impl std::fmt::Display for DecodePath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodePath::Scalar => f.write_str("scalar"),
            DecodePath::CoopMat => f.write_str("coopmat32"),
            DecodePath::CoopMatLegacy => f.write_str("coopmat16"),
            DecodePath::CoopMatWide => f.write_str("coopmat32-wide"),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("vulkan error: {0}")]
    Vk(#[from] ash::vk::Result),
    #[error("{0}")]
    Message(String),
    #[error(transparent)]
    Core(#[from] weft::Error),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
