//! Integer-only prediction machinery: logistic stretch/squash, adaptive
//! counters, a logistic mixer and an adaptive probability map (SSE).
//!
//! Every table here is built with IEEE-754 operations that are exactly rounded
//! (`sqrt`, `*`, `/`), so encoder and decoder build bit-identical tables.

use std::sync::LazyLock;

pub const P12_MAX: i32 = 4095;

/// `2^-x` for `x >= 0`, Q30; `step = 2^(-1/4096)` from 12 exactly-rounded roots.
static EXP2_NEG_LUT: LazyLock<Vec<u64>> = LazyLock::new(|| {
    let mut step = 0.5f64;
    for _ in 0..12 {
        step = step.sqrt();
    }
    let mut v = f64::from(1u32 << 30);
    (0..4096)
        .map(|_| {
            let out = v.round() as u64;
            v *= step;
            out
        })
        .collect()
});

/// `2^(-x/4096)` in Q30, `x >= 0`.
#[inline]
fn exp2_neg(x: u32) -> u64 {
    let whole = x >> 12;
    if whole >= 31 {
        0
    } else {
        EXP2_NEG_LUT[(x & 4095) as usize] >> whole
    }
}

/// `squash(x) = 4096 / (1 + 2^(-x/256))`, x in `-2047..=2047`.
static SQUASH: LazyLock<[i16; 4096]> = LazyLock::new(|| {
    let mut t = [0i16; 4096];
    for x in 0..=2047u32 {
        let e = exp2_neg(x * 16) as f64 / f64::from(1u32 << 30);
        let v = (4096.0 / (1.0 + e)).round() as i32;
        t[(x as usize) + 2048] = v as i16;
        t[2048 - (x as usize)] = (4096 - v) as i16;
    }
    t
});

static STRETCH: LazyLock<[i16; 4096]> = LazyLock::new(|| {
    let mut t = [0i16; 4096];
    let mut x: i32 = -2047;
    for p in 0..4096usize {
        while x < 2047 && i32::from(SQUASH[(x + 1 + 2048) as usize]) <= p as i32 {
            x += 1;
        }
        t[p] = x as i16;
    }
    t
});

/// Logistic stretch: 12-bit probability to a signed logit in `-2047..=2047`.
#[inline]
pub fn stretch(p12: i32) -> i32 {
    i32::from(STRETCH[p12.clamp(0, 4095) as usize])
}

/// Logistic squash: signed logit to a 12-bit probability.
#[inline]
pub fn squash(x: i32) -> i32 {
    i32::from(SQUASH[(x.clamp(-2047, 2047) + 2048) as usize])
}

/// `65536 / (n + 2)`: the adaptive rate of a counter that has seen `n` bits.
static RECIP: LazyLock<[u32; 256]> = LazyLock::new(|| {
    let mut t = [0u32; 256];
    for n in 0..256 {
        t[n] = (65536 / (n as u32 + 2)).max(1);
    }
    t
});

/// Adaptive bit counter: 16-bit probability plus a hit count, packed in a u32.
///
/// The probability is stored XOR `0x8000` so a zeroed table means "p = 0.5".
#[derive(Clone, Copy, Default)]
pub struct Counter(pub u32);

const P_BIAS: u32 = 0x8000;

impl Counter {
    /// Probability that the next bit is one, in `1..4094`.
    #[inline]
    pub fn prob(&self) -> i32 {
        let p16 = ((self.0 >> 16) as u16) ^ (P_BIAS as u16);
        (i32::from(p16) >> 4).clamp(1, 4094)
    }

    #[inline]
    pub fn update(&mut self, bit: u8, limit: u8) {
        let recip: &[u32; 256] = &RECIP;
        let p16 = ((self.0 >> 16) as u32) ^ P_BIAS;
        let n = ((self.0 >> 8) & 0xFF) as usize;
        let target: i32 = if bit == 1 { 65535 } else { 0 };
        let rate = recip[n.min(limit as usize)] as i32;
        let np = p16 as i32 + (((target - p16 as i32) * rate) >> 16);
        let np = np.clamp(1, 65534) as u32;
        let nn = (n + 1).min(limit as usize) as u32;
        self.0 = ((np ^ P_BIAS) << 16) | (nn << 8);
    }
}

/// Per-model counter table.
pub struct Table {
    pub slots: Vec<Counter>,
    pub mask: u32,
    limit: u8,
}

impl Table {
    pub fn new(bits: u32, limit: u8) -> Self {
        let slots = 1u32 << bits;
        Self {
            slots: vec![Counter(0); slots as usize],
            mask: slots - 1,
            limit,
        }
    }

    #[inline]
    pub fn prob(&self, idx: u32) -> i32 {
        self.slots[(idx & self.mask) as usize].prob()
    }

    #[inline]
    pub fn update(&mut self, idx: u32, bit: u8) {
        self.slots[(idx & self.mask) as usize].update(bit, self.limit);
    }
}

/// Logistic mixer: weighted sum of stretched inputs, one weight set per context.
pub struct Mixer {
    pub n: usize,
    weights: Vec<i32>,
    base: usize,
    st: [i32; 16],
    p: i32,
}

impl Mixer {
    pub fn new(n: usize, sets: usize) -> Self {
        let init = (65536 / n as i32).max(1);
        Self {
            n,
            weights: vec![init; n * sets],
            base: 0,
            st: [0; 16],
            p: 2048,
        }
    }

    #[inline]
    pub fn predict(&mut self, st: &[i32], ctx: usize) -> i32 {
        debug_assert_eq!(st.len(), self.n);
        self.base = ctx * self.n;
        let mut dot: i64 = 0;
        for i in 0..self.n {
            self.st[i] = st[i];
            dot += i64::from(self.weights[self.base + i]) * i64::from(st[i]);
        }
        let p = squash((dot >> 16) as i32);
        self.p = p;
        p
    }

    /// `err` is already `((bit << 12) - p) * rate`.
    #[inline]
    pub fn update(&mut self, err: i32) {
        for i in 0..self.n {
            let w = self.weights[self.base + i] + ((self.st[i] * err) >> 16);
            self.weights[self.base + i] = w.clamp(-(1 << 22), 1 << 22);
        }
    }
}

/// Adaptive probability map: 33 interpolated buckets of the mixed probability,
/// one curve per context.
pub struct Apm {
    t: Vec<u16>,
    ctx: usize,
    p: i32,
}

const APM_BUCKETS: usize = 33;

impl Apm {
    pub fn new(contexts: usize) -> Self {
        let mut t = vec![0u16; contexts * APM_BUCKETS];
        for c in 0..contexts {
            for j in 0..APM_BUCKETS {
                let x = ((j as i32) - 16) * 128;
                t[c * APM_BUCKETS + j] = (squash(x) * 16) as u16;
            }
        }
        Self { t, ctx: 0, p: 2048 }
    }

    pub fn contexts(&self) -> usize {
        self.t.len() / APM_BUCKETS
    }

    #[inline]
    pub fn pp(&mut self, p12: i32, ctx: usize) -> i32 {
        let p = p12.clamp(0, 4095);
        let bucket = (p >> 7) as usize;
        let wt = p & 127;
        let base = (ctx % self.contexts()) * APM_BUCKETS + bucket;
        let a = i32::from(self.t[base]);
        let b = i32::from(self.t[base + 1]);
        self.ctx = base;
        let out = (a * (128 - wt) + b * wt) >> 11;
        self.p = out.clamp(1, 4094);
        self.p
    }

    #[inline]
    pub fn update(&mut self, bit: u8, rate: u32) {
        let target = if bit == 1 {
            (1i32 << 16) + (1i32 << rate) - 2
        } else {
            0
        };
        let a = i32::from(self.t[self.ctx]) + ((target - i32::from(self.t[self.ctx])) >> rate);
        let b =
            i32::from(self.t[self.ctx + 1]) + ((target - i32::from(self.t[self.ctx + 1])) >> rate);
        self.t[self.ctx] = a.clamp(0, 65535) as u16;
        self.t[self.ctx + 1] = b.clamp(0, 65535) as u16;
    }
}
