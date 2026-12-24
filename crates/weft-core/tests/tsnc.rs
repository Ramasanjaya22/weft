//! `.tsnc` reader, writer and CPU reference decoder.
//!
//! The synthetic bundle is assembled byte by byte from the file format
//! document, so the parser is not tested against its own writer. The fixture
//! test needs `data/tsnc/test1.tsnc` (tools/fetch-tsnc.sh).

use half::f16;
use weft::data::tsnc_fixture;
use weft::tsnc::{Activation, Tsnc};

/// Offset of `shiftX` inside a latent chunk, and the length of both shifts.
const SHIFT_AT: usize = 12;

/// RGB565 red in the low endpoint, blue in the high one, in 4-colour mode
/// (`c0 > c1`) with every texel on the 2/3 `c0` + 1/3 `c1` entry.
fn block(c0: u16, c1: u16) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[..2].copy_from_slice(&c0.to_le_bytes());
    b[2..4].copy_from_slice(&c1.to_le_bytes());
    b[4..].copy_from_slice(&0xaaaa_aaaau32.to_le_bytes());
    b
}

fn layer(out: &mut Vec<u8>, width: u32, height: u32, weights: &[f32], bias: &[f32]) {
    for v in [width, height, weights.len() as u32, bias.len() as u32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in weights.iter().chain(bias) {
        out.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
    }
}

/// `12 -> 2 -> 2 -> 6`, four 4x4 latents with one mip each.
fn synthetic(shift: u32) -> Vec<u8> {
    synthetic_with_code(shift, 0)
}

fn synthetic_with_code(shift: u32, format_code: u8) -> Vec<u8> {
    let mut net = Vec::new();
    net.extend_from_slice(&3u32.to_le_bytes());
    net.extend_from_slice(&[1, 0]); // fp16, ReLU
                                    // Layer 0: output 0 = input 0, output 1 = input 1 (column-major).
    let mut w0 = vec![0.0f32; 24];
    w0[0] = 1.0;
    w0[2 + 1] = 1.0;
    layer(&mut net, 2, 12, &w0, &[0.0, 0.0]);
    layer(&mut net, 2, 2, &[1.0, 0.0, 0.0, 1.0], &[0.0, 0.0]);
    // Layer 2, rows padded to 8: output r = (r + 1) * h0 + bias.
    let mut w2 = vec![0.0f32; 16];
    for r in 0..6 {
        w2[r] = (r + 1) as f32 / 8.0;
    }
    let mut b2 = vec![0.0f32; 8];
    b2[5] = -0.25;
    layer(&mut net, 6, 2, &w2, &b2);

    let header_len = 25 + 8 * 4;
    let mut latent = Vec::new();
    for v in [4u32, 4, 1, shift, shift] {
        latent.extend_from_slice(&v.to_le_bytes());
    }
    latent.extend_from_slice(&[format_code, 0]); // BC1 format code, sampler
    latent.extend_from_slice(&block(0xf800, 0x001f));

    let mut file = Vec::new();
    file.extend_from_slice(b"TSNC");
    file.push(2);
    file.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    file.extend_from_slice(&(header_len as u64).to_le_bytes());
    file.extend_from_slice(&4u32.to_le_bytes());
    let first = header_len + net.len();
    for i in 0..4 {
        file.extend_from_slice(&((first + i * latent.len()) as u64).to_le_bytes());
    }
    file.extend_from_slice(&net);
    for _ in 0..4 {
        file.extend_from_slice(&latent);
    }
    file
}

#[test]
fn parses_the_documented_layout() {
    let t = Tsnc::parse(&synthetic(0)).unwrap();
    assert_eq!(t.hash, 0x1122_3344_5566_7788);
    assert_eq!(t.activation, Activation::Relu);
    assert_eq!(t.layers[0].width, 2);
    assert_eq!(t.layers[0].height, 12);
    assert_eq!(t.output_channels(), 6);
    assert_eq!(t.latents.len(), 4);
    assert_eq!(t.latents[0].width, 4);
    assert_eq!(t.latents[0].mip(0).unwrap().2.len(), 8);
}

#[test]
fn writes_back_identical_except_the_shift_fields() {
    let written = Tsnc::parse(&synthetic(0xdead_beef)).unwrap().to_bytes();
    assert_eq!(written, synthetic(0));
}

#[test]
fn accepts_both_bc1_format_codes_and_rejects_others() {
    // Intel's header says 0, their format document says 1, and their own fixture
    // stores 0. A reader that takes only one of the two rejects the other producer.
    let shipped = Tsnc::parse(&synthetic_with_code(0, 0)).unwrap();
    let documented = Tsnc::parse(&synthetic_with_code(0, 1)).unwrap();
    assert_eq!(shipped.latents[0].data, documented.latents[0].data);
    // The writer normalises to 0, the value every shipped bundle uses.
    assert_eq!(documented.to_bytes(), synthetic_with_code(0, 0));
    for code in [2u8, 3, 255] {
        assert!(
            Tsnc::parse(&synthetic_with_code(0, code)).is_err(),
            "code {code} parsed"
        );
    }
}

#[test]
fn rejects_truncated_and_trailing_bytes() {
    let good = synthetic(0);
    for len in [0, 3, 24, 60, good.len() - 1] {
        assert!(Tsnc::parse(&good[..len]).is_err(), "length {len}");
    }
    let mut long = good;
    long.push(0);
    assert!(Tsnc::parse(&long).is_err());
}

#[test]
fn decodes_with_truncating_bc1_and_column_major_weights() {
    let t = Tsnc::parse(&synthetic(0)).unwrap();
    let (w, h, out) = t.decode_mip(0).unwrap();
    assert_eq!((w, h, out.len()), (4, 4, 4 * 4 * 6));
    // Red = (2*255 + 0)/3 = 170, green = 0: h0 = [170/255, 0].
    let x = 170.0f32 / 255.0;
    for r in 0..6 {
        let expected = (r + 1) as f32 / 8.0 * x + if r == 5 { -0.25 } else { 0.0 };
        assert!(
            (out[r] - expected).abs() < 1.0e-3,
            "channel {r}: {} != {expected}",
            out[r]
        );
    }
}

#[test]
fn fixture_round_trips_and_has_the_documented_shape() {
    let Ok(bytes) = std::fs::read(tsnc_fixture()) else {
        weft::data::skip_test("fixture missing (run tools/fetch-tsnc.sh)");
        return;
    };
    assert_eq!(bytes.len(), 27_963_545);
    let t = Tsnc::parse(&bytes).unwrap();
    assert_eq!(t.activation, Activation::Relu);
    let dims: Vec<_> = t.layers.iter().map(|l| (l.height, l.width)).collect();
    assert_eq!(dims, [(12, 16), (16, 16), (16, 9)]);
    let sizes: Vec<_> = t.latents.iter().map(|l| (l.width, l.height)).collect();
    assert_eq!(
        sizes,
        [(4096, 4096), (4096, 4096), (2048, 2048), (2048, 2048)]
    );

    // The only bytes allowed to differ are each latent's shiftX/shiftY.
    let written = t.to_bytes();
    assert_eq!(written.len(), bytes.len());
    let mut allowed = Vec::new();
    for i in 0..4 {
        let at = 25 + 8 * i;
        let chunk = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize;
        allowed.push(chunk + SHIFT_AT..chunk + SHIFT_AT + 8);
    }
    let stray = (0..bytes.len())
        .filter(|i| bytes[*i] != written[*i] && !allowed.iter().any(|r| r.contains(i)))
        .count();
    assert_eq!(stray, 0);
}

#[test]
fn packs_one_output_texture_to_clamped_rgba8() {
    let values = [0.0, 0.5, 1.5, -1.0, 0.25, 1.0];
    assert_eq!(weft::tsnc::rgba8(&values, 6, 1), [0, 64, 255, 255]);
    assert_eq!(weft::tsnc::rgba8(&values, 6, 0), [0, 128, 255, 255]);
}

/// Without a ground truth for the fixture, the range is the check: a wrong
/// weight order or input order sends most outputs far outside `[0, 1]`.
#[test]
fn fixture_decodes_into_the_unit_range() {
    let Ok(t) = Tsnc::open(tsnc_fixture()) else {
        weft::data::skip_test("fixture missing (run tools/fetch-tsnc.sh)");
        return;
    };
    let (w, h, out) = t.decode_mip(3).unwrap();
    assert_eq!((w, h, out.len()), (512, 512, 512 * 512 * 9));
    let near = out.iter().filter(|v| (-0.1..=1.1).contains(*v)).count();
    let share = near as f64 / out.len() as f64;
    let mean = out.iter().map(|&v| f64::from(v)).sum::<f64>() / out.len() as f64;
    println!("share in range {share:.6}, mean {mean:.4}");
    assert!(share > 0.99, "{share}");
    assert!((0.1..0.9).contains(&mean), "{mean}");
}

/// At sample time a latent at half resolution is one level ahead: its mip
/// `L - 1` has the texel density of output mip `L`.
#[test]
fn sample_time_rule_follows_texel_density() {
    let mut t = Tsnc::parse(&synthetic(0)).unwrap();
    t.latents[0].width = 16;
    t.latents[0].n_mips = 5;
    t.latents[2].width = 8;
    t.latents[2].n_mips = 4;
    let at = |latent| [0, 1, 2, 4].map(|level| t.sample_mip(latent, level));
    assert_eq!(at(0), [0, 1, 2, 4]);
    assert_eq!(at(2), [0, 0, 1, 3]);
}

#[test]
fn one_sample_at_mip_0_matches_the_mip_decode() {
    let t = Tsnc::parse(&synthetic(0)).unwrap();
    let (w, h, mip) = t.decode_mip(0).unwrap();
    for (i, texel) in mip.chunks(6).enumerate() {
        let u = ((i as u32 % w) as f32 + 0.5) / w as f32;
        let v = ((i as u32 / w) as f32 + 0.5) / h as f32;
        assert_eq!(&t.decode_sample(u, v, 0)[..6], texel);
    }
}
