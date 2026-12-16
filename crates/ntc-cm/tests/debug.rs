use ntc_cm::{decode, encode, Params};
use ntc_lossless::{Format, Level};

fn rand_level(w: u32, h: u32, seed: u64) -> Level {
    let blocks = (w.div_ceil(4) * h.div_ceil(4)) as usize;
    let mut state = seed | 1;
    let mut bytes = Vec::with_capacity(blocks * 8);
    for _ in 0..blocks {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        bytes.extend_from_slice(&state.to_le_bytes());
    }
    Level { width: w, height: h, blocks: bytes }
}

#[test]
fn levels() {
    let params = Params::default();
    for fmt in [Format::Bc1, Format::Bc4] {
        for depth in 1..4usize {
            let mut levels = vec![rand_level(64, 64, 7)];
            if depth >= 2 { levels.push(rand_level(32, 32, 8)); }
            if depth >= 3 { levels.push(rand_level(4, 4, 9)); }
            let enc = encode(fmt, 0, &levels, &params);
            let (_, _, got) = decode(&enc, &params).expect("decode");
            let mut first = None;
            for (li, (a, b)) in got.iter().zip(&levels).enumerate() {
                if a.blocks != b.blocks {
                    let i = a.blocks.chunks(8).zip(b.blocks.chunks(8)).position(|(x, y)| x != y).unwrap();
                    first = Some((li, i));
                }
            }
            println!("{:?} depth {depth}: enc {} bytes, first diff {:?}", fmt, enc.len(), first);
            if let Some((li, i)) = first {
                println!("  ref {:?}", &levels[li].blocks[i * 8..i * 8 + 8]);
                println!("  got {:?}", &got[li].blocks[i * 8..i * 8 + 8]);
            }
        }
    }
}
