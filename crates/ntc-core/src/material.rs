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
pub struct ChannelInfo {
    pub name: &'static str,
    pub group: &'static str,
    pub texture: usize,
    pub component: usize,
}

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
