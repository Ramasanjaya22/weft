//! The BC6H baseline, produced by this repo: the shipped `.bc6` payload at the
//! working mip, decoded by `latent-texture`, mapped to the same twelve channels.

use std::path::Path;

use latent_texture::bc6::Bc6File;

use crate::channels::{CHANNELS, CHANNEL_COUNT, NORMAL_Z_SOURCE};
use crate::data::Material;
use crate::metrics::{self, Metrics};

pub struct Baseline {
    pub metrics: Metrics,
    /// Bytes of the BC6H payload covering the working mip, five textures.
    pub bytes_at_mip: usize,
    /// Bytes of the whole shipped BC6H set, all mips.
    pub bytes_full: u64,
}

pub fn load(dir: &Path, mip: u32, mat: &Material) -> Result<Baseline, latent_texture::Error> {
    let mut decoded = vec![0.0f32; mat.texels() * CHANNEL_COUNT];
    let mut normal_z = vec![0.0f32; mat.texels()];
    let mut bytes_at_mip = 0usize;
    let mut bytes_full = 0u64;
    for tex in 0..5 {
        let file = Bc6File::open(dir.join(format!("bc6/tex{tex}.bc6")))?;
        bytes_full += file.file_len;
        bytes_at_mip += file
            .mips
            .get(mip as usize)
            .map(|m| m.len as usize)
            .unwrap_or(0);
        let rgba = file.decode_level_rgba_f32(mip)?;
        for (c, (_, t, comp)) in CHANNELS.iter().enumerate() {
            if *t != tex {
                continue;
            }
            for px in 0..mat.texels() {
                decoded[px * CHANNEL_COUNT + c] = rgba[px * 4 + comp];
            }
        }
        if tex == NORMAL_Z_SOURCE.0 {
            for px in 0..mat.texels() {
                normal_z[px] = rgba[px * 4 + NORMAL_Z_SOURCE.1];
            }
        }
    }
    let m = metrics::evaluate_with_normal_z(&decoded, mat, &normal_z, true);
    Ok(Baseline {
        metrics: m,
        bytes_at_mip,
        bytes_full,
    })
}
