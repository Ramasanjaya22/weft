//! Lossless contract: decode(encode(chain)) gives the reference texels.

use ntc_lossless::{decode, encode, texels, Format, Level, Search};

/// splitmix64, so the fixtures are the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn mip_chain(mut w: u32, mut h: u32) -> Vec<(u32, u32)> {
    let mut chain = vec![(w, h)];
    while (w, h) != (1, 1) {
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
        chain.push((w, h));
    }
    chain
}

/// Arbitrary block bytes reach every mode, including `E0 == E1` and black.
fn random_chain(format: Format, width: u32, height: u32, seed: u64) -> Vec<Level> {
    let mut rng = Rng(seed);
    mip_chain(width, height)
        .into_iter()
        .map(|(width, height)| {
            let n = width.div_ceil(4) as usize * height.div_ceil(4) as usize;
            let mut blocks = Vec::with_capacity(n * 8);
            for b in 0..n {
                let mut block = rng.next().to_le_bytes();
                if b % 3 == 0 {
                    // Equal endpoints: several indices decode to one texel.
                    let e = format.endpoint_bytes() / 2;
                    block.copy_within(0..e, e);
                }
                if b % 7 == 0 {
                    block[..format.endpoint_bytes()].fill(0);
                }
                blocks.extend_from_slice(&block);
            }
            Level {
                width,
                height,
                blocks,
            }
        })
        .collect()
}

fn assert_texel_exact(format: Format, chain: &[Level]) {
    for search in [Search::Spec, Search::Tuned] {
        let file = encode(format, chain, search).unwrap().bytes;
        let (got_format, got) = decode(&file).unwrap();
        assert_eq!(got_format, format);
        assert_eq!(got.len(), chain.len());
        for (mip, (a, b)) in chain.iter().zip(&got).enumerate() {
            assert_eq!((a.width, a.height), (b.width, b.height));
            assert_eq!(
                texels(format, a).unwrap(),
                texels(format, b).unwrap(),
                "{format:?} mip {mip} {search:?}"
            );
        }
    }
}

#[test]
fn random_bc1_chain_is_texel_exact() {
    assert_texel_exact(Format::Bc1, &random_chain(Format::Bc1, 64, 32, 1));
}

#[test]
fn random_bc4_chain_is_texel_exact() {
    assert_texel_exact(Format::Bc4, &random_chain(Format::Bc4, 64, 32, 2));
}

#[test]
fn encoding_is_deterministic_across_thread_counts() {
    let chain = random_chain(Format::Bc1, 64, 64, 3);
    let on = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| encode(Format::Bc1, &chain, Search::Tuned).unwrap().bytes)
    };
    assert_eq!(on(1), on(4));
}

#[test]
fn flat_blocks_cost_almost_no_index_bits() {
    // E0 == E1 everywhere and index 0: the free choice must cost nothing.
    let block = [7u8, 7, 0, 0, 0, 0, 0, 0];
    let chain = [Level {
        width: 64,
        height: 64,
        blocks: block.repeat(256),
    }];
    let out = encode(Format::Bc4, &chain, Search::Tuned).unwrap();
    // 256 blocks, 4096 texels. Only the black/white entries of the 6-value
    // mode carry probability mass away from the one reachable texel value.
    assert!(out.stats.index_bytes < 32, "{}", out.stats.index_bytes);
    assert_eq!(out.stats.free_texels, 4096);
}

#[test]
fn truncated_file_is_an_error() {
    let chain = random_chain(Format::Bc1, 16, 16, 4);
    let file = encode(Format::Bc1, &chain, Search::Spec).unwrap().bytes;
    for len in [0, 3, file.len() / 2, file.len() - 1] {
        assert!(decode(&file[..len]).is_err(), "length {len}");
    }
}
