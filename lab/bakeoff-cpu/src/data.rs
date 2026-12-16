//! Loading the michel material into the 12-channel set, with the fixed
//! held-out split.

use std::path::Path;

use latent_texture::texbin::TexBin;

use crate::channels::{CHANNELS, CHANNEL_COUNT, NORMAL_Z_SOURCE};

/// One mip of the material, texel-major: `[texel * 12 + channel]`, values in
/// `[0, 1]` straight from the RGBA8 source.
pub struct Material {
    pub width: usize,
    pub height: usize,
    pub mip: u32,
    pub channels: Vec<f32>,
    /// Stored `normal_z`, kept apart from the 12 trained channels.
    pub normal_z: Vec<f32>,
    pub held_out: Vec<bool>,
}

impl Material {
    pub fn texels(&self) -> usize {
        self.width * self.height
    }

    #[inline]
    pub fn texel(&self, i: usize) -> &[f32] {
        &self.channels[i * CHANNEL_COUNT..i * CHANNEL_COUNT + CHANNEL_COUNT]
    }
}

/// Deterministic held-out hash: splitmix64 of the texel index, one texel in
/// eight held out. Fixed seed so every run holds out the same texels.
pub const HOLDOUT_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

pub fn held_out_mask(width: usize, height: usize) -> Vec<bool> {
    (0..width * height)
        .map(|i| {
            let mut z = (i as u64).wrapping_add(HOLDOUT_SEED);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            z % 8 == 0
        })
        .collect()
}

/// Load the uncompressed set at `mip` from `<michel>/uncompressed`.
pub fn load(michel_dir: &Path, mip: u32) -> Result<Material, latent_texture::Error> {
    let dir = michel_dir.join("uncompressed");
    let mut files = Vec::with_capacity(5);
    for i in 0..5 {
        files.push(TexBin::open(dir.join(format!("tex{i}.tex_bin")))?);
    }
    let mut mips = Vec::with_capacity(5);
    for f in &files {
        mips.push(f.read_mip(mip)?);
    }
    let width = files[0].width as usize >> mip;
    let height = files[0].height as usize >> mip;
    let texels = width * height;
    let mut channels = vec![0.0f32; texels * CHANNEL_COUNT];
    let mut normal_z = vec![0.0f32; texels];
    let nz = NORMAL_Z_SOURCE;
    for y in 0..height {
        for x in 0..width {
            let t = y * width + x;
            let src = |tex: usize, comp: usize| -> f32 { mips[tex][t * 4 + comp] as f32 / 255.0 };
            for (c, (_, tex, comp)) in CHANNELS.iter().enumerate() {
                channels[t * CHANNEL_COUNT + c] = src(*tex, *comp);
            }
            normal_z[t] = src(nz.0, nz.1);
        }
    }
    let held_out = held_out_mask(width, height);
    Ok(Material {
        width,
        height,
        mip,
        channels,
        normal_z,
        held_out,
    })
}
