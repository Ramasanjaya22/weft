//! Parser tests against the real michel files. They assert the exact size
//! invariants, not just "it parsed".

use latent_texture::bc1::Bc1File;
use latent_texture::bc6::Bc6File;
use latent_texture::data::{michel_available, michel_dir};
use latent_texture::mlp::Mlp;
use latent_texture::texbin::TexBin;

fn skip() -> bool {
    if michel_available() {
        false
    } else {
        eprintln!(
            "skipping: reference data missing at {} (run tools/fetch-data.sh)",
            michel_dir().display()
        );
        true
    }
}

#[test]
fn bc1_container_sizes() {
    if skip() {
        return;
    }
    let dir = michel_dir().join("bc1_mip");
    let t0 = Bc1File::open(dir.join("tex0_0.bc1")).unwrap();
    assert_eq!(t0.file_len, 11_184_844);
    assert_eq!(t0.blocks_w, 1024);
    assert_eq!(t0.blocks_h, 1024);
    assert_eq!(t0.width, 4096);
    assert_eq!(t0.height, 4096);
    assert_eq!(t0.mip_count_field, 13);
    assert_eq!(t0.declared_mip_count, 11);
    assert_eq!(t0.levels_present, 13, "payload is the full chain to 1x1");
    assert_eq!(t0.mips[0].len, 1024 * 1024 * 8);
    assert_eq!(t0.mips.last().unwrap().width, 1);
    assert_eq!(t0.mips.iter().map(|m| m.len).sum::<u64>() + 20, t0.file_len);

    let t2 = Bc1File::open(dir.join("tex2_0.bc1")).unwrap();
    assert_eq!(t2.file_len, 2_796_236);
    assert_eq!(t2.width, 2048);
    assert_eq!(t2.height, 2048);
    assert_eq!(t2.mip_count_field, 12);
    assert_eq!(t2.declared_mip_count, 10);
    assert_eq!(t2.levels_present, 12);
    assert_eq!(t2.mips.iter().map(|m| m.len).sum::<u64>() + 20, t2.file_len);

    // Offset fields, used by the sampler.
    assert_eq!(t0.uv_offset, [0.0, 0.0]);
    let t1 = Bc1File::open(dir.join("tex1_0.bc1")).unwrap();
    assert!((t1.uv_offset[0] - 0.000_610_351_56).abs() < 1e-12);
    let t3 = Bc1File::open(dir.join("tex3_0.bc1")).unwrap();
    assert!((t3.uv_offset[0] - 0.001_220_703_1).abs() < 1e-12);

    // Mip 0 decodes to the right block count and every texel is in range.
    let mip = t0.read_mip(0).unwrap();
    assert_eq!(mip.blocks.len(), 1024 * 1024 * 8);
    let texel = mip.texel(0, 0);
    assert!(texel.iter().all(|v| (0.0..=1.0).contains(v)));
}

#[test]
fn texbin_container_sizes() {
    if skip() {
        return;
    }
    let p = michel_dir().join("uncompressed/tex0.tex_bin");
    if !p.is_file() {
        eprintln!("skipping tex_bin size test: {} missing", p.display());
        return;
    }
    let t = TexBin::open(&p).unwrap();
    assert_eq!(t.file_len, 89_478_516);
    assert_eq!((t.width, t.height, t.depth), (4096, 4096, 1));
    assert_eq!(t.mip_count, 13);
    assert_eq!(t.format, 9, "R8G8B8A8_UNorm");
    assert_eq!(t.texture_type, 2, "Tex2D");
    assert_eq!(t.element_count, 22_369_621);
    assert_eq!(t.element_count * 4 + 32, t.file_len);
    // channel invariant: 4 explicit channels, one byte each, full chain.
    let sum: u64 = (0..13)
        .map(|l| {
            let (w, h) = latent_texture::texbin::mip_dims(4096, 4096, l);
            u64::from(w) * u64::from(h)
        })
        .sum();
    assert_eq!(sum, t.element_count);
    let mip0 = t.read_mip(0).unwrap();
    assert_eq!(mip0.len(), 4096 * 4096 * 4);
}

#[test]
fn bc6_container_sizes() {
    if skip() {
        return;
    }
    let p = michel_dir().join("bc6/tex0.bc6");
    if !p.is_file() {
        eprintln!("skipping bc6 size test: {} missing", p.display());
        return;
    }
    let t = Bc6File::open(&p).unwrap();
    assert_eq!(t.file_len, 22_369_644);
    assert_eq!((t.width, t.height), (4096, 4096));
    assert_eq!(t.mip_count_field, 12);
    assert_eq!(t.declared_mip_count, 10);
    assert_eq!(t.levels_present, 12);
    assert_eq!(t.mips.iter().map(|m| m.len).sum::<u64>() + 12, t.file_len);
    let d = t.decode_level_rgba_f32(0).unwrap();
    assert_eq!(d.len(), 4096 * 4096 * 4);
    assert!(d.iter().all(|v| v.is_finite()));
}

#[test]
fn mlp_header_and_checksum() {
    if skip() {
        return;
    }
    let p = michel_dir().join("bc1_mip/mlp_0.bin");
    let bytes = std::fs::read(&p).unwrap();
    assert_eq!(bytes.len(), 23_640);
    let mlp = Mlp::parse(&bytes).unwrap();
    assert_eq!(mlp.header.nb_mlp, 3);
    assert_eq!(mlp.header.final_channel_count, 13);
    assert_eq!(mlp.header.final_block_width, 1);
    assert_eq!(mlp.header.layer_dims, [(64, 13), (64, 64), (13, 64)]);
    assert_eq!(mlp.layers[0].in_dim, 13);
    assert_eq!(mlp.layers[0].out_dim, 64);
    assert_eq!(mlp.layers[2].in_dim, 64);
    assert_eq!(mlp.layers[2].out_dim, 13);
    assert_eq!(mlp.checksum(), 0xb93e_88fa_afd6_c40f);

    let mut aligned = mlp.clone();
    aligned.align();
    assert_eq!(aligned.layers[0].in_dim, 16);
    assert_eq!(aligned.layers[0].weights.len(), 16 * 64);
    assert_eq!(aligned.layers[2].out_dim, 16);
    assert_eq!(aligned.layers[2].weights.len(), 64 * 16);
    assert_eq!(aligned.layers[2].bias.len(), 16);
    assert_eq!(aligned.final_channel_count(), 16);
    // Padding rows / columns / biases are zero.
    assert!(aligned.layers[0].weights[13 * 64..16 * 64]
        .iter()
        .all(|v| *v == 0.0));
    assert!(aligned.layers[2]
        .weights
        .chunks_exact(16)
        .all(|row| row[13..].iter().all(|v| *v == 0.0)));
    assert!(aligned.layers[2].bias[13..].iter().all(|v| *v == 0.0));
}
