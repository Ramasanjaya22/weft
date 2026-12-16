//! Independent BC6H validation.
//!
//! The real-data comparison uses `bcn_decode`. That is a third-party decoder,
//! so this test builds a BC6H block with a hand-computable result instead of
//! trusting it self-consistently:
//!
//! Mode 15 (DFS Table 121) is a one-subset, transformed mode with 16-bit
//! endpoints and 4-bit deltas. With the delta set to zero and every index set
//! to zero, both endpoints are equal and every one of the 16 texels must be
//! the unquantized endpoint, i.e. `finish(E0) = (E0 * 31) >> 6` as a half
//! float. The bit layout used below is DFS Table 124: mode in bits 0..4,
//! R0/G0/B0 low 10 bits at 5/15/25, R0/G0/B0 high 6 bits at 39/49/59, the
//! three 4-bit deltas at 35/45/55, and the indices from bit 65.
//!
//! Any channel swap, wrong unquantization, wrong finish scale, or an
//! all-black fallback fails this test loudly.

use half::f16;

/// Build a mode-15 UF16 block with E0 = `rgb`, E1 deltas = 0, all indices 0.
fn mode15_constant(rgb: [u16; 3]) -> [u8; 16] {
    let mut v: u128 = 15; // mode 15 in the low five bits
    for (ch, &e) in rgb.iter().enumerate() {
        let low = u128::from(e & 0x03ff);
        v |= low << (5 + ch * 10);
        // The six high bits are stored most-significant first at 39/49/59..44/54/64.
        for k in 0..6 {
            let bit = u128::from((e >> (15 - k)) & 1);
            v |= bit << (39 + ch * 10 + k);
        }
    }
    v.to_le_bytes()
}

fn expected(e0: u16) -> f32 {
    // UF16, 16-bit endpoint: unquantize is the identity, the 16 texels all
    // interpolate to E0, and finish scales by 31/64 into a half bit pattern.
    let bits = ((u32::from(e0) * 31) >> 6) as u16;
    f16::from_bits(bits).to_f32()
}

#[test]
fn bc6h_mode15_constant_block() {
    let cases = [
        [0x8000u16, 0x0000, 0xffff],
        [0x0000, 0x0000, 0x0000],
        [0x8000, 0x8000, 0x8000],
        [0x7fff, 0x0001, 0x4000],
    ];
    for e0 in cases {
        let block = mode15_constant(e0);
        let texels = bcn_decode::bc6h::decode_block_f32(&block, false);
        // The block's parsed endpoints must be exactly the requested ones;
        // this catches a broken builder before the decode assertion.
        let info = bcn_decode::bc6h::parse_block(&block, false).expect("mode 15 must parse");
        assert_eq!(info.mode, 15, "builder wrote the wrong mode");
        assert_eq!(
            info.endpoints[0],
            [i32::from(e0[0]), i32::from(e0[1]), i32::from(e0[2])],
            "builder endpoints mismatch"
        );
        assert_eq!(
            info.endpoints[1], info.endpoints[0],
            "zero delta must keep the second endpoint equal"
        );

        let want = [expected(e0[0]), expected(e0[1]), expected(e0[2])];
        for (i, texel) in texels.iter().enumerate() {
            for c in 0..3 {
                assert_eq!(
                    texel[c], want[c],
                    "E0 = {e0:?}: texel {i} channel {c} decoded {} expected {}",
                    texel[c], want[c]
                );
            }
            assert_eq!(texel[3], 1.0, "alpha must be opaque");
        }
    }
}

#[test]
fn bc6h_constant_colour_has_known_half_bits() {
    // Explicit constants, independent of the `expected` helper:
    // E0 = 0x8000 -> (0x8000*31)>>6 = 0x3E00 = 1.5
    // E0 = 0x0000 -> 0
    // E0 = 0xFFFF -> (0xFFFF*31)>>6 = 0x7BFF = 65504
    let block = mode15_constant([0x8000, 0x0000, 0xffff]);
    let texels = bcn_decode::bc6h::decode_block_f32(&block, false);
    for texel in texels {
        assert_eq!(texel, [1.5, 0.0, 65504.0, 1.0]);
    }
}

#[test]
fn bc6h_real_tex4_green_blue_are_constant_zero() {
    // The uncompressed tex4 has green and blue constant zero while red is
    // non-zero. If the BC6H decoder swapped channels, green/blue would pick up
    // the red data. This is a real-file check on top of the synthetic blocks.
    let path = latent_texture::data::michel_dir().join("bc6/tex4.bc6");
    if !path.is_file() {
        eprintln!(
            "skipping: {} missing (run tools/fetch-data.sh)",
            path.display()
        );
        return;
    }
    let file = latent_texture::bc6::Bc6File::open(&path).unwrap();
    let band = file.decode_block_rows_rgba_f32(0, 0, 32).unwrap();
    let mut nonzero_g = 0usize;
    let mut nonzero_b = 0usize;
    let mut nonzero_r = 0usize;
    for px in band.chunks_exact(4) {
        if px[0] != 0.0 {
            nonzero_r += 1;
        }
        if px[1] != 0.0 {
            nonzero_g += 1;
        }
        if px[2] != 0.0 {
            nonzero_b += 1;
        }
    }
    assert!(nonzero_r > 0, "tex4 red should be non-zero somewhere");
    assert_eq!(nonzero_g, 0, "tex4 green must decode to constant zero");
    assert_eq!(nonzero_b, 0, "tex4 blue must decode to constant zero");
}
