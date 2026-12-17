#![warn(missing_docs)]
//! CPU side of the NTC codec: container parsers, BC1/BC6H block decode, latent
//! sampling and the reference MLP decoder.
//!
//! The formats are the ones written by Intel's archived
//! `GameTechDev/TextureSetNeuralCompressionSample` (MIT). No GPU code lives
//! here and the crate contains no `unsafe`.
//!
//! # Example
//!
//! Open a `.tsnc` bundle and decode its first output mip on the CPU:
//!
//! ```no_run
//! use rdna_latent::tsnc::Tsnc;
//!
//! # fn main() -> rdna_latent::Result<()> {
//! let bundle = Tsnc::open("set.tsnc")?;
//! let (width, height, texels) = bundle.decode_mip(0)?;
//! let channels = bundle.output_channels();
//! // `texels` holds `channels` f32 values per texel, row by row.
//! assert_eq!(texels.len(), width as usize * height as usize * channels);
//! # Ok(())
//! # }
//! ```

pub mod bc1;
pub mod bc6;
pub mod data;
pub mod latent;
pub mod material;
pub mod mlp;
pub mod texbin;
pub mod tsnc;
pub mod tsnx;

pub use bc1::{Bc1File, Bc1Mip};
pub use bc6::Bc6File;
pub use latent::LatentSet;
pub use mlp::{Layer, Mlp, MlpF16};
pub use texbin::TexBin;

/// Errors shared by the parsers.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io error at {path}: {source}")]
    /// Failure to read a file. Carries the path and the underlying I/O error.
    Io {
        /// File that failed to read.
        path: std::path::PathBuf,
        #[source]
        /// The underlying I/O error.
        source: std::io::Error,
    },
    #[error("malformed {kind}: {message}")]
    /// A file whose contents do not match the expected format.
    Format {
        /// Container the error came from, for example `bc1` or `tsnc`.
        kind: &'static str,
        /// What was wrong with the contents.
        message: String,
    },
}

impl Error {
    /// Build an [`Error::Format`] for container `kind` with a message.
    pub fn format(kind: &'static str, message: impl Into<String>) -> Self {
        Error::Format {
            kind,
            message: message.into(),
        }
    }
}

/// Result alias with [`Error`] as the default error type.
pub type Result<T, E = Error> = std::result::Result<T, E>;

pub(crate) fn io_err(path: &std::path::Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

pub(crate) fn read_u32(bytes: &[u8], at: usize, kind: &'static str) -> Result<u32> {
    let s = bytes
        .get(at..at + 4)
        .ok_or_else(|| Error::format(kind, format!("truncated u32 at byte {at}")))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(crate) fn read_f32(bytes: &[u8], at: usize, kind: &'static str) -> Result<f32> {
    let v = read_u32(bytes, at, kind)?;
    Ok(f32::from_bits(v))
}

/// Number of 4x4 block rows/columns for a mip of the given pixel size.
pub(crate) fn blocks_for(width: u32, height: u32) -> (u32, u32) {
    (width.div_ceil(4), height.div_ceil(4))
}

/// Iterate a full mip chain from `(width, height)` down to 1x1.
pub(crate) fn mip_chain(mut width: u32, mut height: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    loop {
        out.push((width, height));
        if width == 1 && height == 1 {
            break;
        }
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    out
}
