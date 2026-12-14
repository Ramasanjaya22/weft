//! Vulkan compute backends for NTC decode.
//!
//! `ntc-vk` owns no format knowledge: `ntc-core` parses the containers and
//! produces the four latent mips plus the MLP. This crate uploads them and
//! runs one of two compute pipelines:
//!
//! * [`DecodePath::Scalar`] — fp16 operands, f32 accumulator, one invocation
//!   per output pixel, manual BC1 decode.
//! * [`DecodePath::CoopMat`] — `VK_KHR_cooperative_matrix` with fp16 A/B and
//!   f32 C/D, 16x16x16 tiles, one subgroup per 16 pixels.
//!
//! Both paths decode BC1 in the shader with the same integer/float rules as
//! `ntc_core::bc1`, so the GPU and CPU see identical latents.

pub mod gpu;
pub mod info;

pub use gpu::{Bench, GpuDecoder, Job};
pub use info::{query, CoopProp, GpuInfo};

/// Backend request. `Auto` prefers cooperative matrices when the driver
/// advertises a usable fp16 16x16x16 -> f32 configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Scalar,
    CoopMat,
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
}

impl std::fmt::Display for DecodePath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodePath::Scalar => f.write_str("scalar"),
            DecodePath::CoopMat => f.write_str("coopmat"),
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
    Core(#[from] ntc_core::Error),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
