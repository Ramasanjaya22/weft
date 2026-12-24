//! A parser must never panic on mutated or truncated input (spec section 2.4).

use weft::tsnc::Tsnc;
use weft::tsnx::Weft;

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 33
}

#[test]
fn parsers_do_not_panic_on_mutated_bytes() {
    let container = include_bytes!("../../../conformance/vector.tsncx");
    let tsnc = Weft::parse(container).expect("vector parses").tsnc;
    let mut seed = 0x1234_5678_9abc_def0u64;
    for round in 0..4000u32 {
        // Container: truncate, flip a byte, or random bytes.
        let mut c = container.to_vec();
        match round % 3 {
            0 => {
                let n = (lcg(&mut seed) as usize) % c.len().max(1);
                c.truncate(n);
            }
            1 => {
                let i = (lcg(&mut seed) as usize) % c.len();
                c[i] ^= 1u8 << (lcg(&mut seed) % 8);
            }
            _ => {
                c = (0..((lcg(&mut seed) as usize) % 256))
                    .map(|_| lcg(&mut seed) as u8)
                    .collect();
            }
        }
        let _ = Weft::parse(&c);
        // Bundle: mutate only header/small region to keep it fast.
        let mut t = tsnc.clone();
        if !t.is_empty() {
            let i = (lcg(&mut seed) as usize) % t.len().min(4096);
            t[i] ^= 1u8 << (lcg(&mut seed) % 8);
            let n = (lcg(&mut seed) as usize) % t.len();
            if round % 5 == 0 {
                t.truncate(n);
            }
        }
        let _ = Tsnc::parse(&t);
    }
}
