//! Material channel mapping.
//!
//! The five uncompressed textures are RGBA8. The MLP emits 13 channels in the
//! order the GPU material pass consumes (`AO_OFFSET` 0, `DIFFUSE_OFFSET` 1,
//! `DISPLACEMENT_OFFSET` 4, `MASK_OFFSET` 5, `METALNESS_OFFSET` 7,
//! `NORMAL_OFFSET` 8, `ROUGHNESS_OFFSET` 11, `THICKNESS_OFFSET` 12) and the
//! source mapping is the one recorded in the task:
//!
//! ```text
//! ao          = d2.x        baseColor = d3.yz, d4.x   displacement = d1.x
//! normalTS    = d2.yz, d3.x metalness = d1.y          roughness    = d1.z
//! thickness   = d0.x        mask      = d0.yz
//! ```
//!
//! with `d0..d4` the five RGBA textures. Expressed as `(texture, component)`
//! pairs in MLP output order this is exactly the table below. The
//! `compare` command uses the same table to build the ground-truth vector.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// One MLP output channel: its name, material group, and where it comes from in the five source textures.
pub struct ChannelInfo {
    /// Channel name, for example `roughness`.
    pub name: &'static str,
    /// Material group the channel belongs to, for example `baseColor`.
    pub group: &'static str,
    /// Source texture index, 0 to 4 (`d0` to `d4`).
    pub texture: usize,
    /// RGBA component of that texture: 0 is R, 1 is G, 2 is B.
    pub component: usize,
}

/// The 13 material channels, in MLP output order.
pub const CHANNELS: [ChannelInfo; 13] = [
    ChannelInfo {
        name: "ao",
        group: "ao",
        texture: 2,
        component: 0,
    },
    ChannelInfo {
        name: "base_r",
        group: "baseColor",
        texture: 3,
        component: 1,
    },
    ChannelInfo {
        name: "base_g",
        group: "baseColor",
        texture: 3,
        component: 2,
    },
    ChannelInfo {
        name: "base_b",
        group: "baseColor",
        texture: 4,
        component: 0,
    },
    ChannelInfo {
        name: "displacement",
        group: "displacement",
        texture: 1,
        component: 0,
    },
    ChannelInfo {
        name: "mask_r",
        group: "mask",
        texture: 0,
        component: 1,
    },
    ChannelInfo {
        name: "mask_g",
        group: "mask",
        texture: 0,
        component: 2,
    },
    ChannelInfo {
        name: "metalness",
        group: "metalness",
        texture: 1,
        component: 1,
    },
    ChannelInfo {
        name: "normal_x",
        group: "normalTS",
        texture: 2,
        component: 1,
    },
    ChannelInfo {
        name: "normal_y",
        group: "normalTS",
        texture: 2,
        component: 2,
    },
    ChannelInfo {
        name: "normal_z",
        group: "normalTS",
        texture: 3,
        component: 0,
    },
    ChannelInfo {
        name: "roughness",
        group: "roughness",
        texture: 1,
        component: 2,
    },
    ChannelInfo {
        name: "thickness",
        group: "thickness",
        texture: 0,
        component: 0,
    },
];

/// Number of material channels, 13.
pub const CHANNEL_COUNT: usize = CHANNELS.len();

/// Build the ground-truth 13-channel vector for one pixel of the five RGBA8
/// mip images (each `width * height * 4` bytes).
pub fn uncompressed_channels(
    textures: &[Vec<u8>; 5],
    width: usize,
    x: usize,
    y: usize,
) -> [f32; CHANNEL_COUNT] {
    let mut out = [0.0f32; CHANNEL_COUNT];
    for (i, ch) in CHANNELS.iter().enumerate() {
        let idx = (y * width + x) * 4 + ch.component;
        out[i] = textures[ch.texture][idx] as f32 / 255.0;
    }
    out
}

/// Neutral byte value used when a source material has no map for a channel.
///
/// `roughness` defaults to 1.0 (255) and the tangent-space normal to flat
/// `(0.5, 0.5, 1.0)` = `(128, 128, 255)`. AO defaults to 1.0, metalness,
/// displacement, mask and thickness to 0, and base colour to mid grey.
pub const CHANNEL_DEFAULTS: [u8; CHANNEL_COUNT] = [
    255, // ao
    128, // base_r
    128, // base_g
    128, // base_b
    0,   // displacement
    0,   // mask_r
    0,   // mask_g
    0,   // metalness
    128, // normal_x
    128, // normal_y
    255, // normal_z
    255, // roughness
    0,   // thickness
];

/// A material in the codec's 13-channel layout (`CHANNELS` order).
///
/// Each plane is `width * height` bytes in `[0, 255]`. Missing maps start at
/// [`CHANNEL_DEFAULTS`], so a source that only provides base colour and normal
/// still has a complete material. [`Material::to_textures`] packs the same
/// planes back into the five RGBA8 textures the existing pipeline consumes.
#[derive(Clone, Debug)]
pub struct Material {
    /// Material name.
    pub name: String,
    /// Plane width in texels.
    pub width: u32,
    /// Plane height in texels.
    pub height: u32,
    /// One `width * height` byte plane per channel, in [`CHANNELS`] order. Values are in 0..=255.
    pub planes: Vec<Vec<u8>>,
}

impl Material {
    /// A complete material filled with the per-channel defaults.
    pub fn with_defaults(name: impl Into<String>, width: u32, height: u32) -> Self {
        let n = width as usize * height as usize;
        let planes = CHANNEL_DEFAULTS.iter().map(|&v| vec![v; n]).collect();
        Self {
            name: name.into(),
            width,
            height,
            planes,
        }
    }

    /// Wrap existing planes, checking the count and plane sizes.
    pub fn from_planes(
        name: impl Into<String>,
        width: u32,
        height: u32,
        planes: Vec<Vec<u8>>,
    ) -> crate::Result<Self> {
        if planes.len() != CHANNEL_COUNT {
            return Err(crate::Error::format(
                "material",
                format!(
                    "expected {CHANNEL_COUNT} channel planes, got {}",
                    planes.len()
                ),
            ));
        }
        let n = width as usize * height as usize;
        for (i, plane) in planes.iter().enumerate() {
            if plane.len() != n {
                return Err(crate::Error::format(
                    "material",
                    format!(
                        "channel {} ({}): expected {n} bytes, got {}",
                        CHANNELS[i].name,
                        i,
                        plane.len()
                    ),
                ));
            }
        }
        Ok(Self {
            name: name.into(),
            width,
            height,
            planes,
        })
    }

    /// Index into [`CHANNELS`] of the channel called `name`, or `None` if there is none.
    pub fn channel_index(name: &str) -> Option<usize> {
        CHANNELS.iter().position(|c| c.name == name)
    }

    /// Plane of the channel called `name`, or `None` if there is none.
    pub fn plane(&self, name: &str) -> Option<&[u8]> {
        Self::channel_index(name).map(|i| self.planes[i].as_slice())
    }

    /// Mutable plane of the channel called `name`, or `None` if there is none.
    pub fn plane_mut(&mut self, name: &str) -> Option<&mut [u8]> {
        Self::channel_index(name).map(|i| self.planes[i].as_mut_slice())
    }

    /// Pack the 13 planes into the five RGBA8 textures of the existing
    /// pipeline, using the `(texture, component)` table in [`CHANNELS`].
    pub fn to_textures(&self) -> [Vec<u8>; 5] {
        let n = self.width as usize * self.height as usize;
        let mut out: [Vec<u8>; 5] = std::array::from_fn(|_| vec![0u8; n * 4]);
        for (c, ch) in CHANNELS.iter().enumerate() {
            let dst = &mut out[ch.texture];
            for (i, &v) in self.planes[c].iter().enumerate() {
                dst[i * 4 + ch.component] = v;
            }
        }
        // Alpha is unused by the mapping; keep it opaque like the source sets.
        for tex in &mut out {
            for px in tex.chunks_exact_mut(4) {
                px[3] = 255;
            }
        }
        out
    }
}

#[cfg(test)]
mod material_tests {
    use super::*;

    #[test]
    fn defaults_match_the_documented_neutral_values() {
        let m = Material::with_defaults("empty", 2, 2);
        assert_eq!(m.plane("roughness").unwrap(), &[255, 255, 255, 255]);
        assert_eq!(m.plane("normal_x").unwrap(), &[128, 128, 128, 128]);
        assert_eq!(m.plane("normal_y").unwrap(), &[128, 128, 128, 128]);
        assert_eq!(m.plane("normal_z").unwrap(), &[255, 255, 255, 255]);
        assert_eq!(m.plane("ao").unwrap(), &[255, 255, 255, 255]);
        assert_eq!(m.plane("metalness").unwrap(), &[0, 0, 0, 0]);
        assert_eq!(m.plane("displacement").unwrap(), &[0, 0, 0, 0]);
        assert_eq!(m.plane("mask_r").unwrap(), &[0, 0, 0, 0]);
        assert_eq!(m.plane("thickness").unwrap(), &[0, 0, 0, 0]);
    }

    #[test]
    fn packing_matches_the_existing_texture_layout() {
        let mut m = Material::with_defaults("pack", 3, 2);
        for (c, plane) in m.planes.iter_mut().enumerate() {
            for (i, v) in plane.iter_mut().enumerate() {
                *v = ((c * 31 + i * 17) % 256) as u8;
            }
        }
        let textures = m.to_textures();
        for y in 0..2 {
            for x in 0..3 {
                let got = uncompressed_channels(&textures, 3, x, y);
                let i = y * 3 + x;
                for c in 0..CHANNEL_COUNT {
                    assert!(
                        (got[c] - f32::from(m.planes[c][i]) / 255.0).abs() < 1e-6,
                        "channel {} at ({x},{y})",
                        CHANNELS[c].name
                    );
                }
            }
        }
    }

    #[test]
    fn from_planes_rejects_wrong_shapes() {
        let m = Material::with_defaults("ok", 2, 2);
        assert!(Material::from_planes("bad", 2, 2, vec![vec![0; 4]; 12]).is_err());
        let mut planes = m.planes.clone();
        planes[0].pop();
        assert!(Material::from_planes("bad", 2, 2, planes).is_err());
    }
}
