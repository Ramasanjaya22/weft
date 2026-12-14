//! The training loss, with the per-channel weights stated here.
//!
//! * Colour channels are weighted by luminance sensitivity: the Rec.709
//!   coefficients `(0.2126, 0.7152, 0.0722)` scaled by 3 so the mean weight is
//!   one, giving `(0.638, 2.146, 0.217)`.
//! * The normal is a 2-vector (`x`, `y`) with an angular term,
//!   `ANG_WEIGHT * (1 - cos)`, added to the two channel terms.
//! * Everything else is unweighted.
//!
//! The loss is the mean over the 12 channels plus the angular term. No
//! perceptual metric is used in the loss; those live in evaluation only.

use crate::channels::{BASE_B, BASE_G, BASE_R, CHANNEL_COUNT, NORMAL_X, NORMAL_Y};

pub const CHANNEL_WEIGHT: [f32; CHANNEL_COUNT] = [
    1.0,            // ao
    (0.2126 * 3.0), // base_r
    (0.7152 * 3.0), // base_g
    (0.0722 * 3.0), // base_b
    1.0,            // displacement
    1.0,            // mask_r
    1.0,            // mask_g
    1.0,            // metalness
    1.0,            // normal_x
    1.0,            // normal_y
    1.0,            // roughness
    1.0,            // thickness
];

const _: () = {
    assert!(CHANNEL_WEIGHT[BASE_R] > 0.0);
    assert!(CHANNEL_WEIGHT[BASE_G] > CHANNEL_WEIGHT[BASE_R]);
    assert!(CHANNEL_WEIGHT[BASE_B] < CHANNEL_WEIGHT[BASE_R]);
};

/// Weight of the normal angular term.
pub const ANG_WEIGHT: f32 = 0.05;

/// Loss and its gradient for one texel. `gt_normal` is the unit ground-truth
/// normal built from the stored 3-vector.
pub fn texel_loss_grad(
    decoded: &[f32; CHANNEL_COUNT],
    gt: &[f32],
    gt_normal: [f32; 3],
    grad: &mut [f32; CHANNEL_COUNT],
) -> f32 {
    let mut loss = 0.0;
    for c in 0..CHANNEL_COUNT {
        let d = decoded[c] - gt[c];
        loss += CHANNEL_WEIGHT[c] * d * d;
        grad[c] = 2.0 * CHANNEL_WEIGHT[c] * d / CHANNEL_COUNT as f32;
    }
    loss /= CHANNEL_COUNT as f32;

    let x = 2.0 * decoded[NORMAL_X] - 1.0;
    let y = 2.0 * decoded[NORMAL_Y] - 1.0;
    let z = (1.0 - x * x - y * y).max(1e-6).sqrt();
    let cos = (gt_normal[0] * x + gt_normal[1] * y + gt_normal[2] * z).clamp(-1.0, 1.0);
    loss += ANG_WEIGHT * (1.0 - cos);

    // d(1-cos)/dx = -(g_x + g_z * dz/dx) with dz/dx = -x/z.
    let dz_dx = -x / z;
    let dz_dy = -y / z;
    let ddx = -(gt_normal[0] + gt_normal[2] * dz_dx);
    let ddy = -(gt_normal[1] + gt_normal[2] * dz_dy);
    grad[NORMAL_X] += 2.0 * ANG_WEIGHT * ddx;
    grad[NORMAL_Y] += 2.0 * ANG_WEIGHT * ddy;

    loss
}

/// Unit normal from the stored 8-bit channels, the way the metric reads it.
pub fn gt_unit_normal(nx: f32, ny: f32, nz: f32) -> [f32; 3] {
    let x = 2.0 * nx - 1.0;
    let y = 2.0 * ny - 1.0;
    let z = 2.0 * nz - 1.0;
    let l = (x * x + y * y + z * z).sqrt().max(1e-8);
    [x / l, y / l, z / l]
}
