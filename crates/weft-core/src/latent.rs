//! Latent set: four BC1 mips + per-texture UV offsets, sampled the way
//! `sample_latent_space_bc1` does (bilinear, clamp-to-edge), then fed to the
//! MLP.

use std::path::Path;

use half::f16;

use crate::bc1::{Bc1File, Bc1Mip};
use crate::material::CHANNEL_COUNT;
use crate::mlp::{Mlp, MlpF16, Scratch, PAD};
use crate::Result;

#[derive(Debug)]
/// Four BC1 latent planes of one texture set, plus the base resolution.
pub struct LatentSet {
    /// The `tex0` to `tex3` latent planes, in network input order. Each contributes three MLP inputs.
    pub textures: [Bc1File; 4],
    /// Width of mip 0 of `textures[0]`, in texels.
    pub base_width: u32,
    /// Height of mip 0 of `textures[0]`, in texels.
    pub base_height: u32,
}

impl LatentSet {
    /// Open `tex0_{set}.bc1` to `tex3_{set}.bc1` from `dir`. The MLP is not opened; see [`LatentSet::open_with_mlp`].
    pub fn open(dir: impl AsRef<Path>, set: u32) -> Result<Self> {
        let dir = dir.as_ref();
        let textures = [
            Bc1File::open(dir.join(format!("tex0_{set}.bc1")))?,
            Bc1File::open(dir.join(format!("tex1_{set}.bc1")))?,
            Bc1File::open(dir.join(format!("tex2_{set}.bc1")))?,
            Bc1File::open(dir.join(format!("tex3_{set}.bc1")))?,
        ];
        let base_width = textures[0].width;
        let base_height = textures[0].height;
        Ok(Self {
            textures,
            base_width,
            base_height,
        })
    }

    /// Open the four `tex{0..4}_{set}.bc1` latent planes alongside their MLP,
    /// `mlp_{set}.bin`, in the same directory. This is the naming convention
    /// Intel's sample writes and the one every shipped fixture in this repo
    /// follows; callers that already know a different layout can still use
    /// [`LatentSet::open`] and [`Mlp::open`] separately.
    pub fn open_with_mlp(dir: impl AsRef<Path>, set: u32) -> Result<(Self, Mlp)> {
        let dir = dir.as_ref();
        let latents = Self::open(dir, set)?;
        let mlp = Mlp::open(dir.join(format!("mlp_{set}.bin")))?;
        Ok((latents, mlp))
    }

    /// Load the requested mip from all four textures, plus the LOD lane the
    /// shader would compute. Returns `None` if any texture lacks the level.
    pub fn load_mips(&self, mip: u32) -> Result<LatentMips> {
        let mips = [
            self.textures[0].read_mip(mip)?,
            self.textures[1].read_mip(mip)?,
            self.textures[2].read_mip(mip)?,
            self.textures[3].read_mip(mip)?,
        ];
        let lod = self.lod_value(mip);
        let offsets = [
            self.textures[0].uv_offset,
            self.textures[1].uv_offset,
            self.textures[2].uv_offset,
            self.textures[3].uv_offset,
        ];
        Ok(LatentMips { mips, offsets, lod })
    }

    /// `compute_lod` for a constant mip: `mip / log2(base width)`, clamped.
    pub fn lod_value(&self, mip: u32) -> f32 {
        let denom = (self.base_width as f32).log2();
        if denom <= 0.0 {
            0.0
        } else {
            (mip as f32 / denom).clamp(0.0, 1.0)
        }
    }
}

/// Write a bundle's latent planes and MLP into the `tex{0..3}_0.bc1` +
/// `mlp_0.bin` layout [`LatentSet::open_with_mlp`] reads (set 0). The BC1
/// chains are copied byte for byte; fp16 TSNC layer weights are widened to the
/// f32 MLP file, input-major as `mlp_0.bin` stores them.
///
/// This is the on-disk bridge between a `.weft`/`.tsnc` bundle and the GPU
/// tile path, which takes a latent directory. It writes one MLP file (2,772 B
/// for a 12->16->16->12 network) plus the four latent files; nothing else.
pub fn export_latent_set(tsnc: &crate::tsnc::Tsnc, dir: impl AsRef<Path>) -> Result<()> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir).map_err(|e| crate::io_err(dir, e))?;
    for (i, latent) in tsnc.latents.iter().enumerate() {
        let (blocks_w, blocks_h) = (latent.width / 4, latent.height / 4);
        if blocks_w * 4 != latent.width || blocks_h * 4 != latent.height {
            return Err(crate::Error::format(
                "weft-latent-set",
                format!(
                    "latent {i} {}x{} is not a multiple of 4",
                    latent.width, latent.height
                ),
            ));
        }
        let mut file = Vec::with_capacity(20 + latent.data.len());
        file.extend_from_slice(&blocks_w.to_le_bytes());
        file.extend_from_slice(&blocks_h.to_le_bytes());
        file.extend_from_slice(&(latent.n_mips + 2).to_le_bytes());
        file.extend_from_slice(&0.0f32.to_le_bytes());
        file.extend_from_slice(&0.0f32.to_le_bytes());
        file.extend_from_slice(&latent.data);
        let path = dir.join(format!("tex{i}_0.bc1"));
        std::fs::write(&path, &file).map_err(|e| crate::io_err(&path, e))?;
    }

    let out_channels = tsnc.output_channels() as u32;
    let mut mlp = Vec::new();
    mlp.extend_from_slice(&3u32.to_le_bytes());
    mlp.extend_from_slice(&out_channels.to_le_bytes());
    mlp.extend_from_slice(&1u32.to_le_bytes());
    for layer in &tsnc.layers {
        let (out_dim, in_dim) = (layer.width, layer.height);
        mlp.extend_from_slice(&out_dim.to_le_bytes());
        mlp.extend_from_slice(&in_dim.to_le_bytes());
        // Input-major `[input][output]`, matching `_MLPWeight[OUT_DIM * l + x]`.
        for input in 0..in_dim as usize {
            for output in 0..out_dim as usize {
                let w = f32::from(layer.weight(output, input));
                mlp.extend_from_slice(&w.to_le_bytes());
            }
        }
        for output in 0..out_dim as usize {
            mlp.extend_from_slice(&f32::from(layer.bias[output]).to_le_bytes());
        }
    }
    let path = dir.join("mlp_0.bin");
    std::fs::write(&path, &mlp).map_err(|e| crate::io_err(&path, e))?;
    Ok(())
}

/// Four BC1 mips of one level, with their UV offsets and LOD value, ready to sample.
pub struct LatentMips {
    /// One BC1 mip per latent plane, as read by [`LatentSet::load_mips`].
    pub mips: [Bc1Mip; 4],
    /// Per-texture UV offsets from the `.bc1` headers.
    pub offsets: [[f32; 2]; 4],
    /// LOD value written to output lane 12 by [`LatentMips::sample`], in [0, 1].
    pub lod: f32,
}

impl LatentMips {
    /// 12 latents, LOD lane at 12, zero padding at 13..16.
    #[inline]
    pub fn sample(&self, u: f32, v: f32) -> [f32; PAD] {
        let mut out = [0.0f32; PAD];
        for (k, mip) in self.mips.iter().enumerate() {
            let c = mip.sample(u + self.offsets[k][0], v + self.offsets[k][1]);
            out[k * 3] = c[0];
            out[k * 3 + 1] = c[1];
            out[k * 3 + 2] = c[2];
        }
        out[12] = self.lod;
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Accumulation mode and weight precision of the CPU MLP decode, see [`decode_tile_cpu`].
pub enum CpuMode {
    /// f32 file weights, f32 accumulator.
    F32,
    /// f16-rounded weights, f32 accumulator. Matches the GPU's arithmetic.
    F16WeightsF32Accum,
    /// f16-rounded weights, f16 accumulator. Matches the upstream shader.
    F16Accum,
}

/// CPU decode of a rectangular tile at `mip`. `out_w`/`out_h` define the UV
/// space (normally the base resolution), `tile` is the pixel rectangle.
/// Returns tightly packed `CHANNEL_COUNT` f32 channels.
#[allow(clippy::too_many_arguments)]
pub fn decode_tile_cpu(
    latents: &LatentMips,
    mlp: &Mlp,
    f16_mlp: &MlpF16,
    out_w: u32,
    out_h: u32,
    tile_x: u32,
    tile_y: u32,
    tile_w: u32,
    tile_h: u32,
    mode: CpuMode,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tile_w as usize * tile_h as usize * CHANNEL_COUNT];
    let mut scratch = Scratch::new(mlp);
    let mut decoded = [0.0f32; PAD];
    let mut input16 = [f16::ZERO; PAD];
    for y in 0..tile_h {
        for x in 0..tile_w {
            let px = tile_x + x;
            let py = tile_y + y;
            let u = (px as f32 + 0.5) / out_w as f32;
            let v = (py as f32 + 0.5) / out_h as f32;
            let input = latents.sample(u, v);
            let dst = ((y * tile_w + x) * CHANNEL_COUNT as u32) as usize;
            match mode {
                CpuMode::F32 => {
                    mlp.decode_f32_into(&input, &mut decoded, &mut scratch);
                }
                CpuMode::F16WeightsF32Accum => {
                    for i in 0..PAD {
                        input16[i] = f16::from_f32(input[i]);
                    }
                    f16_mlp.decode_f32_accum(&input16, &mut decoded);
                }
                CpuMode::F16Accum => {
                    for i in 0..PAD {
                        input16[i] = f16::from_f32(input[i]);
                    }
                    f16_mlp.decode_f16_accum(&input16, &mut decoded);
                }
            }
            out[dst..dst + CHANNEL_COUNT].copy_from_slice(&decoded[..CHANNEL_COUNT]);
        }
    }
    out
}
