//! Lossless-mode (NTCL) encoder for BC1/BC4 texture chains.
//!
//! The U1 predictor sets symbol probabilities and rANS stores the exact block
//! fields; see `docs/LOSSLESS.md` in the lossless-mode work. Kept local to
//! `latent-texture-cli` so the corpus benchmark can report lossless-mode bytes without
//! changing the codec path. The corpus uses the literal U1 spec variant
//! (8-bit predictor image, one texel per block); the per-mip tuned search is
//! the same format but ~4x slower for a few percent smaller files.
#![allow(dead_code)]

mod blocks;
mod codec;
mod model;
mod predictor;
mod rans;

use anyhow::bail;
use rayon::prelude::*;
use rgbcx::Format as RgbcxFormat;

use crate::bakeoff::EncodedTexture;

pub(crate) use blocks::{Format, Level};
pub(crate) use codec::{encode, Search};

/// Sum of the NTCL U1 spec sizes for every BC texture of one material.
pub(crate) fn encoded_size(textures: &[EncodedTexture]) -> anyhow::Result<u64> {
    let sizes: Vec<u64> = textures
        .par_iter()
        .map(|texture| -> anyhow::Result<u64> {
            let format = match texture.format {
                RgbcxFormat::Bc1 => Format::Bc1,
                RgbcxFormat::Bc4 => Format::Bc4,
                other => bail!("lossless mode does not support {other:?}"),
            };
            let chain: Vec<Level> = texture
                .levels
                .iter()
                .map(|level| Level {
                    width: level.width,
                    height: level.height,
                    blocks: level.blocks.clone(),
                })
                .collect();
            let encoded = encode(format, &chain, Search::Spec)?;
            Ok(encoded.bytes.len() as u64)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(sizes.into_iter().sum())
}
