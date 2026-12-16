//! The 12 material channels the gate trains on, and the four RGB triplets
//! they are packed into for BC1 output.
//!
//! Channel order is the one `latent_texture::material::CHANNELS` uses, minus
//! `normal_z`: the normal is carried as a 2-vector (`x`, `y`) and `z` is
//! reconstructed as `sqrt(1 - x^2 - y^2)` for the angular metric, exactly as
//! the task asks. That leaves 12 channels for 12 outputs.
//!
//! The four triplets are the source textures' own groupings, so channels that
//! share a texture share BC1 endpoints:
//!
//! ```text
//! T0 = (thickness, mask_r, mask_g)      T1 = (displacement, metalness, roughness)
//! T2 = (ao, normal_x, normal_y)         T3 = (base_r, base_g, base_b)
//! ```

use latent_texture::material::{CHANNELS as SOURCE, CHANNEL_COUNT as SOURCE_COUNT};

/// `(name, source texture, source component)` per output channel.
pub const CHANNELS: [(&str, usize, usize); 12] = [
    ("ao", 2, 0),
    ("base_r", 3, 1),
    ("base_g", 3, 2),
    ("base_b", 4, 0),
    ("displacement", 1, 0),
    ("mask_r", 0, 1),
    ("mask_g", 0, 2),
    ("metalness", 1, 1),
    ("normal_x", 2, 1),
    ("normal_y", 2, 2),
    ("roughness", 1, 2),
    ("thickness", 0, 0),
];

pub const CHANNEL_COUNT: usize = CHANNELS.len();

/// Source `(texture, component)` of the stored normal `z`, used only to build
/// the ground-truth normal for the angular metric.
pub const NORMAL_Z_SOURCE: (usize, usize) = (3, 0);
pub const AO: usize = 0;
pub const BASE_R: usize = 1;
pub const BASE_G: usize = 2;
pub const BASE_B: usize = 3;
pub const MASK_R: usize = 5;
pub const MASK_G: usize = 6;
pub const NORMAL_X: usize = 8;
pub const NORMAL_Y: usize = 9;

/// Four RGB triplets, each `[r, g, b]` in channel order. A BC1 texture holds
/// one of these, so the model produces 4 x 2 endpoints and 4 interpolation
/// weights.
pub const TRIPLETS: [[usize; 3]; 4] = [[11, 5, 6], [4, 7, 10], [0, 8, 9], [1, 2, 3]];

pub const TRIPLET_COUNT: usize = TRIPLETS.len();

const _: () = {
    let mut t = 0;
    while t < TRIPLET_COUNT {
        assert!(TRIPLETS[t][0] < CHANNEL_COUNT);
        assert!(TRIPLETS[t][1] < CHANNEL_COUNT);
        assert!(TRIPLETS[t][2] < CHANNEL_COUNT);
        t += 1;
    }
};

/// The task's table, applied to the channel set above: every channel appears
/// in exactly one triplet.
pub fn assert_channel_partition() {
    let mut seen = [false; CHANNEL_COUNT];
    for t in TRIPLETS {
        for c in t {
            assert!(!seen[c], "channel {c} is in two triplets");
            seen[c] = true;
        }
    }
    assert!(seen.iter().all(|&s| s), "a channel has no triplet");
}

/// Cross-check our table against `latent-texture`'s material mapping so the two
/// cannot drift apart.
pub fn assert_matches_core() {
    for (i, (name, tex, comp)) in CHANNELS.iter().enumerate() {
        let src = SOURCE
            .iter()
            .find(|c| c.name == *name)
            .unwrap_or_else(|| panic!("channel {i} `{name}` missing from latent-texture"));
        assert_eq!(
            (src.texture, src.component),
            (*tex, *comp),
            "channel {name}"
        );
    }
    assert_eq!(
        CHANNEL_COUNT + 1,
        SOURCE_COUNT,
        "normal_z is the omitted one"
    );
    assert!(SOURCE.iter().any(|c| c.name == "normal_z"));
    assert_channel_partition();
}
