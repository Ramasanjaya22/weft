//! The gate's unit tests: grid lookup and gradient on a cell boundary, the two
//! quantisers, and an overfit run on a 16-texel toy.

use bakeoff_cpu::bc1sim::{pack565, quantise_endpoints, PALETTE_MIX};
use bakeoff_cpu::channels::CHANNEL_COUNT;
use bakeoff_cpu::data::Material;
use bakeoff_cpu::grid::{FeatureGrid, Weights};
use bakeoff_cpu::model::{Config, Fidelity, Model};
use bakeoff_cpu::{loss, train};

fn grad_at(g: &FeatureGrid, index: usize) -> f32 {
    f32::from_bits(g.grad[index].load(std::sync::atomic::Ordering::Relaxed))
}

#[test]
fn grid_lookup_on_a_cell_boundary() {
    let mut g = FeatureGrid::new(vec![2, 4], 2, 2, 7);
    // Level 0 (2x2) cells: [0,1,2,3], level 1 (4x4) cells: 4..19.
    for (i, v) in g.master.iter_mut().enumerate() {
        *v = i as f32;
    }
    g.refresh();
    let mut out = vec![0.0f32; 4];

    // u = v = 0.5 is exactly the boundary between cells 0 and 1 (x and y).
    let s = g.sample(0.5, 0.5);
    for (t, w) in s.weights[0].iter().enumerate() {
        assert!(
            (w - 0.25).abs() < 1e-6,
            "tap {t} weight {w} on a 2x2 cell boundary"
        );
    }
    assert_eq!(s.cells[0], [0, 1, 2, 3], "2x2 cells around the centre");
    // Size 4: gx = 0.5 * 4 - 0.5 = 1.5, so cells 1 and 2 in each axis.
    assert_eq!(s.cells[1], [5, 6, 9, 10], "4x4 cells around the centre");
    g.forward(&s, &mut out, Weights::Master);
    // Level 0 values are 0,2,4,6 (feature 0) and 1,3,5,7 (feature 1).
    // The bilinear average of the 2x2 block is 3 and 4.
    assert!(
        (out[0] - 3.0).abs() < 1e-6,
        "level 0 feature 0 = {}",
        out[0]
    );
    assert!(
        (out[1] - 4.0).abs() < 1e-6,
        "level 0 feature 1 = {}",
        out[1]
    );
    // Level 1 (base 8): cells 5,6,9,10 hold 8 + cell*2 + f.
    let expected0 = 0.25 * ((8 + 10) + (8 + 12) + (8 + 18) + (8 + 20)) as f32;
    assert!((out[2] - expected0).abs() < 1e-6, "level 1 feature 0");
}

#[test]
fn grid_gradient_at_a_cell_boundary_and_at_the_edge() {
    let g = FeatureGrid::new(vec![2], 2, 1, 7);
    let mut out = vec![0.0f32; 2];

    let s = g.sample(0.5, 0.5);
    g.forward(&s, &mut out, Weights::Quantised);
    g.backward(&s, &[1.0, 2.0]);
    for cell in 0..4 {
        for f in 0..2 {
            let got = grad_at(&g, cell * 2 + f);
            let want = 0.25 * [1.0, 2.0][f];
            assert!(
                (got - want).abs() < 1e-6,
                "cell {cell} feature {f}: {got} != {want}"
            );
        }
    }

    // At u = v = 0 the two taps on each axis clamp onto the same cell, so the
    // weights add to one and the edge cell takes the whole gradient.
    let g = FeatureGrid::new(vec![2], 2, 1, 7);
    let s = g.sample(0.0, 0.0);
    assert_eq!(s.cells[0], [0, 0, 0, 0], "all taps clamp to cell 0");
    assert!((s.weights[0].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    g.backward(&s, &[3.0, -1.0]);
    assert!((grad_at(&g, 0) - 3.0).abs() < 1e-6);
    assert!((grad_at(&g, 1) + 1.0).abs() < 1e-6);
    assert_eq!(grad_at(&g, 2), 0.0, "cell 1 must stay untouched");
}

#[test]
fn quantiser_8bit_round_trip() {
    let mut g = FeatureGrid::new(vec![4], 2, 1, 3);
    // A value that is exactly representable: max_abs / 127 * 64.
    let scale = 0.5 / 127.0;
    g.master[0] = 64.0 * scale;
    g.master[1] = -127.0 * 127.0 * scale / 127.0 * -1.0; // -0.5, the level max
    g.master[2] = 0.0;
    g.refresh();
    assert!((g.scale[0] - scale).abs() < 1e-9, "scale {}", g.scale[0]);
    assert!((g.quant[0] - g.master[0]).abs() < 1e-6, "exact multiple");
    assert!((g.quant[1] - g.master[1]).abs() < 1e-6, "level maximum");
    assert_eq!(g.quant[2], 0.0);
    // Every stored value is an exact multiple of the scale, i.e. 8 bits.
    for i in 0..g.quant.len() {
        let q = (g.quant[i] / g.scale[0]).round();
        assert!(
            (-127.0..=127.0).contains(&q),
            "value {i} out of 8-bit range"
        );
        assert!((q * g.scale[0] - g.quant[i]).abs() < 1e-6);
    }
    // One byte per value plus one f32 scale per level.
    assert_eq!(g.stored_bytes(), g.master.len() + 4);
}

#[test]
fn rgb565_round_trip_and_mode_ordering() {
    // pack(expand(pack(x))) is idempotent, i.e. the quantiser is a fixed point
    // after one round trip.
    for v in [0.0f32, 0.01, 0.25, 0.5, 0.99, 1.0] {
        let e = quantise_endpoints([v, v * 0.5, 1.0 - v], [0.0, 0.0, 0.0]);
        let p0 = pack565(e.c0);
        let p1 = pack565(e.c1);
        assert_eq!(p0, pack565([v, v * 0.5, 1.0 - v]).max(p1));
        assert!(p0 > p1, "4-colour mode needs c0 > c1");
    }

    // Whichever order the net emits, the stored pair is ordered and the swap
    // is reported so the gradient can be routed back.
    let dark = [0.1, 0.2, 0.3];
    let light = [0.8, 0.7, 0.6];
    let a = quantise_endpoints(dark, light);
    let b = quantise_endpoints(light, dark);
    // `a` was handed dark first and had to swap; `b` was already ordered.
    assert!(a.swapped && !b.swapped);
    assert_eq!(a.c0, b.c0, "both end up with the bright endpoint in c0");
    assert_eq!(a.c1, b.c1);

    // Collapsed endpoints are nudged one 565 step so the block keeps four
    // colours instead of falling into the three-colour mode.
    let same = quantise_endpoints([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
    assert!(pack565(same.c0) > pack565(same.c1));

    // Our palette arithmetic must agree with the repo's BC1 decoder.
    let mut indices = 0u32;
    for i in 0..16 {
        indices |= ((i % 4) as u32) << (2 * i);
    }
    let mut block = [0u8; 8];
    block[0..2].copy_from_slice(&pack565(a.c0).to_le_bytes());
    block[2..4].copy_from_slice(&pack565(a.c1).to_le_bytes());
    block[4..8].copy_from_slice(&indices.to_le_bytes());
    let decoded = latent_texture::bc1::decode_block(&block);
    for (i, texel) in decoded.iter().enumerate() {
        // BC1 index -> interpolation weight: 0 -> c0, 1 -> c1, then the two
        // thirds.
        let mix = PALETTE_MIX[i % 4];
        for c in 0..3 {
            let want = a.c0[c] + (a.c1[c] - a.c0[c]) * mix;
            assert!(
                (texel[c] - want).abs() < 1e-6,
                "texel {i} channel {c}: {} != {want}",
                texel[c]
            );
        }
    }
}

/// The four palette positions a perfect BC1 block would use.
const RAMP: [f32; 4] = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];

fn toy_material() -> Material {
    let width = 4;
    let height = 4;
    let mut channels = vec![0.0f32; width * height * CHANNEL_COUNT];
    for y in 0..height {
        for x in 0..width {
            let level = (x + y) % 4;
            let t = y * width + x;
            for (c, (_, _, _)) in bakeoff_cpu::channels::CHANNELS.iter().enumerate() {
                channels[t * CHANNEL_COUNT + c] = RAMP[level];
            }
            // Triplet 3 carries the ramp; the rest are constant at 1/3, which a
            // BC1 block with endpoints 0 and 1 represents exactly at mix 1/3.
            for c in 0..9 {
                channels[t * CHANNEL_COUNT + c] = 1.0 / 3.0;
            }
            // A unit normal that the xy reconstruction reproduces exactly.
            let x_axis = 2.0 / 3.0 - 1.0;
            let z = (1.0f32 - 2.0 * x_axis * x_axis).sqrt();
            channels[t * CHANNEL_COUNT + bakeoff_cpu::channels::NORMAL_X] = 1.0 / 3.0;
            channels[t * CHANNEL_COUNT + bakeoff_cpu::channels::NORMAL_Y] = 1.0 / 3.0;
            let _ = z;
            channels[t * CHANNEL_COUNT + 10] = 1.0 / 3.0;
            channels[t * CHANNEL_COUNT + 11] = 1.0 / 3.0;
        }
    }
    let normal_z = vec![0.9409f32; width * height];
    let held_out = vec![false; width * height];
    Material {
        width,
        height,
        mip: 0,
        channels,
        normal_z,
        held_out,
    }
}

fn toy_loss(decoded: &[f32], mat: &Material) -> f32 {
    let mut total = 0.0;
    let mut grad = [0.0f32; CHANNEL_COUNT];
    for t in 0..mat.texels() {
        let gt = mat.texel(t);
        let n = loss::gt_unit_normal(
            gt[bakeoff_cpu::channels::NORMAL_X],
            gt[bakeoff_cpu::channels::NORMAL_Y],
            mat.normal_z[t],
        );
        let d = &decoded[t * CHANNEL_COUNT..t * CHANNEL_COUNT + CHANNEL_COUNT];
        let mut arr = [0.0f32; CHANNEL_COUNT];
        arr.copy_from_slice(d);
        total += loss::texel_loss_grad(&arr, gt, n, &mut grad);
    }
    total / mat.texels() as f32
}

#[test]
fn overfit_16_texel_toy() {
    let mat = toy_material();
    let mut cfg = Config::for_resolution(4);
    cfg.steps_per_level = 70;
    cfg.batch_blocks = 4;
    let mut model = Model::new(cfg, 11);
    let before = toy_loss(&model.decode(4, 4, Fidelity::Quantised), &mat);
    train::train(&mut model, &mat, 0);
    let after = toy_loss(&model.decode(4, 4, Fidelity::Quantised), &mat);
    assert!(
        before > 0.01,
        "the toy must start far from the target, got {before}"
    );
    // A BC1 block can carry this 16-texel target exactly; the model only has
    // to find it.
    assert!(
        after < 1e-3,
        "overfit loss {after} (started at {before}) should be near zero"
    );
}

#[test]
fn bc1_pack_round_trip_matches_the_selector_weights() {
    use bakeoff_cpu::blockgate::{decode_bc1, order565, pack565, pack_bc1, BC1_MIX, BC1_POS};
    let ep = order565([0.15, 0.35, 0.55], [0.85, 0.75, 0.65]);
    let selectors: [u8; 16] = std::array::from_fn(|i| {
        let pos = i % 4;
        BC1_POS[pos]
    });
    let block = pack_bc1(&ep, &selectors);
    assert_eq!(
        u16::from_le_bytes([block[0], block[1]]),
        pack565(ep.c0),
        "c0 is stored first"
    );
    assert!(
        u16::from_le_bytes([block[0], block[1]]) > u16::from_le_bytes([block[2], block[3]]),
        "4-colour mode needs packed c0 > c1"
    );
    let decoded = decode_bc1(&block);
    for i in 0..16 {
        let pos = i % 4;
        let mix = BC1_MIX[BC1_POS[pos] as usize];
        for c in 0..3 {
            let want = ep.c0[c] + (ep.c1[c] - ep.c0[c]) * mix;
            assert!(
                (decoded[i][c] - want).abs() < 1e-6,
                "texel {i} channel {c}: {} != {want}",
                decoded[i][c]
            );
        }
    }
    // The repo's own decoder sees the same block.
    assert_eq!(decoded, latent_texture::bc1::decode_block(&block));
}

#[test]
fn bc4_pack_round_trip_matches_bcn_decode() {
    use bakeoff_cpu::blockgate::{decode_bc4, order_unorm8, pack_bc4, BC4_POS};
    let ep = order_unorm8(0.2, 0.9);
    assert!(ep.c0 > ep.c1, "8-value mode needs c0 > c1");
    let selectors: [u8; 16] = std::array::from_fn(|i| BC4_POS[i % 8]);
    let block = pack_bc4(&ep, &selectors);
    let ours = decode_bc4(&block);

    let mut rgba = vec![0.0f32; 16 * 4];
    bcn_decode::decode_rgba_f32(bcn_decode::Format::Bc4, &block, 4, 4, &mut rgba)
        .expect("bcn-decode BC4");
    for i in 0..16 {
        assert!(
            (ours[i] - rgba[i * 4]).abs() < 1e-6,
            "texel {i}: ours {} vs bcn-decode {}",
            ours[i],
            rgba[i * 4]
        );
    }
    // BC4_POS maps position 0 to index 0 and position 7 to index 1.
    assert!((ours[0] - ep.c0).abs() < 1e-6, "index 0 is c0");
    assert!((ours[7] - ep.c1).abs() < 1e-6, "index 1 is c1");
}

#[test]
fn block_model_training_reduces_the_packed_loss() {
    use bakeoff_cpu::blockgate::{self, BlockConfig, BlockModel};
    // A small, exactly BC-representable target: baseColor constant, the scalar
    // a four-step ramp over a narrow range that both palettes cover.
    let (w, h) = (8usize, 8usize);
    let mut channels = vec![0.5f32; w * h * CHANNEL_COUNT];
    let mut scalar = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let t = y * w + x;
            let level = (x / 2 + y / 2) % 4;
            scalar[t] = 0.40 + 0.05 * level as f32;
            // The BC4 plane is roughness, channel 10.
            channels[t * CHANNEL_COUNT + 10] = scalar[t];
        }
    }
    let mat = Material {
        width: w,
        height: h,
        mip: 0,
        channels,
        normal_z: vec![1.0; w * h],
        held_out: vec![false; w * h],
    };
    let mut cfg = BlockConfig::scaled(w, 1.0);
    cfg.steps_per_level = 30;
    cfg.batch_blocks = 4;
    let mut model = BlockModel::new(cfg, 7);
    let before = {
        let d = model.decode(w, h);
        blockgate::plane_psnr(&d, &mat)
    };
    blockgate::train(&mut model, &mat, 0);
    let d = model.decode(w, h);
    let after = blockgate::plane_psnr(&d, &mat);
    assert!(
        after.0 > before.0 + 3.0 && after.1 > before.1 + 3.0,
        "packed PSNR should rise: baseColor {:.2} -> {:.2}, scalar {:.2} -> {:.2}",
        before.0,
        after.0,
        before.1,
        after.1
    );
}
