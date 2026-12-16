//! Lossless coding of BC1/BC4 textures: a small predictor gives symbol
//! probabilities, rANS stores what the predictor did not know. See
//! `docs/LOSSLESS.md`.

mod blocks;
mod codec;
mod model;
mod predictor;
mod rans;

pub use blocks::{texels, Format, Level};
pub use codec::{decode, encode, Encoded, Search, Stats};
pub use predictor::Variant;
