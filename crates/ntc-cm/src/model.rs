//! Context-mixing model for lossless BC1/BC4 blocks.
//!
//! Each 8-byte block is coded in a fixed semantic order: both endpoints first,
//! then the sixteen palette indices. Everything the model sees comes from
//! blocks that are already decoded, so the decoder rebuilds identical contexts:
//!
//! * endpoints: a gradient prediction from the left/top/top-left blocks (and,
//!   for the second endpoint, the contrast of the left block), coded bit by bit
//!   with contexts on the prediction prefix, neighbour values and mip parents;
//! * indices: the true decoded palette is known before any index is read, so
//!   each texel is predicted from already decoded neighbours and every palette
//!   entry is scored by `exp(-d^2 / T)` against that prediction; the resulting
//!   geometric weights are mixed with adaptive neighbour/template/mip contexts;
//! * both: two LZP match models over the canonical block history, plus a
//!   logistic mixer and an SSE stage.
//!
//! Indices that decode to the same texel are canonicalised to one representative
//! for the shared history, and the remaining free choice is coded separately.
//!
//! All arithmetic is integer; encoder and decoder differ only in where the bit
//! comes from.

use std::sync::LazyLock;

use anyhow::{bail, Result};
use ntc_lossless::{Format, Level};

use crate::mix::{stretch, Apm, Mixer, Table};
use crate::rc::{Codec, Decoder, Encoder};

/// Mixer inputs per bit.
const NIN: usize = 10;
/// Distinct counter tables (one per mixer input).
const TABS: usize = NIN;
const MIP_CLASSES: usize = 3;
/// Dictionaries: neighbour endpoints, left endpoints, first endpoint, both
/// endpoints, neighbour indices.
const DICTS: usize = 5;
/// Match-model input for a bit that has no position in the block bit stream.
const NO_BIT: usize = usize::MAX;

/// `-log2(p/4096)` in Q8 for a 12-bit probability, for diagnostics only.
static COST: LazyLock<[u32; 4096]> = LazyLock::new(|| {
    let mut t = [0u32; 4096];
    for (i, slot) in t.iter_mut().enumerate() {
        let p = (i as f64 / 4096.0).max(1.0 / 4096.0);
        *slot = ((-p.log2()) * 256.0).round() as u32;
    }
    t
});

/// `4096 * 2^(-i/64)`: the geometric palette weight of a squared-distance
/// bucket, in Q12. Index 0 is a perfect match; 1023 is ~`2^-16`.
static GEO: LazyLock<[u32; 1024]> = LazyLock::new(|| {
    let mut step = 0.5f64;
    for _ in 0..12 {
        step = step.sqrt();
    }
    let mut v = 4096.0f64;
    let mut out = [0u32; 1024];
    for slot in out.iter_mut() {
        *slot = (v.round() as u32).max(1);
        for _ in 0..64 {
            v *= step;
        }
    }
    out
});

fn hash1(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

#[inline]
fn zip2(a: u32, b: u32) -> u32 {
    hash1(a.wrapping_mul(0x9E37_79B1) ^ b.rotate_left(15))
}

#[inline]
fn zip3(a: u32, b: u32, c: u32) -> u32 {
    hash1(a ^ b.wrapping_mul(0x85EB_CA77) ^ c.wrapping_mul(0xC2B2_AE3D))
}

#[derive(Clone, Debug)]
pub struct Params {
    /// log2 of each counter table.
    pub ctx_bits: u32,
    /// log2 of each LZP table.
    pub lzp_bits: u32,
    /// Counter adaptation caps, one per mixer input.
    pub limits: [u8; TABS],
    /// Mixer learning-rate multiplier.
    pub mix_gain: i32,
    /// SSE adaptation rate (shift).
    pub apm_rate: u32,
    /// Weight of the SSE output in the final probability, in eighths.
    pub apm_weight: i32,
    /// Squared-distance shift per channel class: larger means flatter.
    pub geo_shift: [u8; 16],
    /// Blend of the mip-parent texel into the prediction, in 256ths.
    pub coarse_guess: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            ctx_bits: 20,
            lzp_bits: 21,
            limits: [48, 20, 24, 20, 60, 60, 16, 24, 30, 30],
            mix_gain: 7,
            apm_rate: 7,
            apm_weight: 3,
            geo_shift: [16; 16],
            coarse_guess: 0,
        }
    }
}

/// One mip level's block grid, stored as the little-endian u64 of its 8 bytes.
struct Grid {
    w: u32,
    h: u32,
    bw: usize,
    bh: usize,
    blocks: Vec<u64>,
}

impl Grid {
    fn new(w: u32, h: u32) -> Self {
        let bw = w.div_ceil(4) as usize;
        let bh = h.div_ceil(4) as usize;
        Self {
            w,
            h,
            bw,
            bh,
            blocks: vec![0; bw * bh],
        }
    }
}

struct Match {
    table: Vec<u32>,
    pred: u64,
    alive: bool,
    bits: u32,
    mask: u32,
}

impl Match {
    fn new(bits: u32) -> Self {
        let slots = 1usize << bits;
        Self {
            table: vec![0; slots],
            pred: 0,
            alive: false,
            bits: 0,
            mask: (slots - 1) as u32,
        }
    }
}

/// The four neighbour blocks of one block, already decoded.
#[derive(Clone, Copy, Default)]
struct Neigh {
    left: Option<u64>,
    top: Option<u64>,
    tl: Option<u64>,
    coarse: Option<u64>,
}

struct BitCtx {
    idx: [u32; NIN],
    mix: usize,
    apm: usize,
    bit_pos: usize,
}

pub struct Model {
    fmt: Format,
    channel: u8,
    p: Params,
    tabs: [Table; TABS],
    choice: Table,
    mixer: Mixer,
    apm: Apm,
    grid: Vec<Grid>,
    history: Vec<u64>,
    m1: Match,
    m2: Match,
    /// Predictions from the dictionaries in use for the current field.
    d: [Match; 2],
    /// Last block seen under each dictionary key, see `key`.
    dict: [Vec<u64>; DICTS],
    /// Blocks that a copy flag reproduced whole.
    pub stats_copied: u64,
    /// Diagnostics: Q8 bits per field class (0 = e0, 1 = e1, 2 = index,
    /// 3 = copy and duplicate-choice flags).
    pub cost: [f64; 4],
    class: usize,
    stats_on: bool,
}

impl Model {
    fn new(fmt: Format, channel: u8, dims: &[(u32, u32)], p: &Params) -> Self {
        let mut tabs: [Table; TABS] = std::array::from_fn(|i| Table::new(p.ctx_bits, p.limits[i]));
        tabs[6] = Table::new(10, p.limits[6]);
        let grid = dims.iter().map(|&(w, h)| Grid::new(w, h)).collect();
        Self {
            fmt,
            channel,
            p: p.clone(),
            tabs,
            choice: Table::new(10, 40),
            mixer: Mixer::new(NIN, 3 * MIP_CLASSES * 3 * 4),
            apm: Apm::new(3 * MIP_CLASSES * 16),
            grid,
            history: Vec::new(),
            m1: Match::new(p.lzp_bits),
            m2: Match::new(p.lzp_bits),
            d: [Match::new(0), Match::new(0)],
            dict: std::array::from_fn(|_| vec![0; 1 << p.lzp_bits.min(18)]),
            stats_copied: 0,
            cost: [0.0; 4],
            class: 0,
            stats_on: true,
        }
    }

    fn ncomp(&self) -> usize {
        self.fmt.channels()
    }

    fn index_bits(&self) -> usize {
        self.fmt.index_bits() as usize
    }

    fn mip_class(&self, level: usize) -> usize {
        level.min(MIP_CLASSES - 1)
    }

    /// The block one mip level up that covers `(bx, by)`.
    fn coarse_block(&self, level: usize, bx: usize, by: usize) -> Option<u64> {
        let up = self.grid.get(level + 1)?;
        let cx = (bx / 2).min(up.bw - 1);
        let cy = (by / 2).min(up.bh - 1);
        Some(up.blocks[cy * up.bw + cx])
    }

    /// Q8 8-bit-step values of every palette entry of a block.
    fn pal8(&self, ends: [[u32; 3]; 2]) -> [[i32; 3]; 8] {
        let palette = self.fmt.palette(ends);
        let scale = self.fmt.scale();
        let mut out = [[0i32; 3]; 8];
        for (i, entry) in palette.iter().enumerate().take(1 << self.index_bits()) {
            for c in 0..self.ncomp() {
                out[i][c] = ((entry.color[c] * 256) / scale) as i32;
            }
        }
        out
    }

    #[inline]
    fn index_of(&self, block: u64, t: usize) -> usize {
        match self.fmt {
            Format::Bc1 => ((block >> (32 + 2 * t)) & 3) as usize,
            Format::Bc4 => ((block >> (16 + 3 * t)) & 7) as usize,
        }
    }

    #[inline]
    fn index_shift(&self, t: usize) -> usize {
        match self.fmt {
            Format::Bc1 => 32 + 2 * t,
            Format::Bc4 => 16 + 3 * t,
        }
    }

    #[inline]
    fn set_index(&self, block: &mut u64, t: usize, v: usize) {
        let bits = self.index_bits();
        let at = self.index_shift(t);
        let mask = ((1u64 << bits) - 1) << at;
        *block = (*block & !mask) | ((v as u64) << at);
    }

    /// Where endpoint `e` starts inside the little-endian u64 of the block.
    #[inline]
    fn endpoint_shift(&self, e: usize) -> usize {
        match self.fmt {
            Format::Bc1 => e * 16,
            Format::Bc4 => e * 8,
        }
    }

    #[inline]
    fn set_endpoint_bits(&self, block: &mut u64, e: usize, width: usize, value: u32) {
        let shift = self.endpoint_shift(e);
        let mask = (if width == 16 { 0xFFFFu64 } else { 0xFFu64 }) << shift;
        *block = (*block & !mask) | ((u64::from(value) << shift) & mask);
    }

    /// The component a bit position belongs to, and its bit index inside it.
    /// `k` counts from the most significant bit of the endpoint.
    fn component(&self, k: usize) -> (usize, u32) {
        match self.fmt {
            Format::Bc1 => {
                if k < 5 {
                    (0, 4 - k as u32)
                } else if k < 11 {
                    (1, 10 - k as u32)
                } else {
                    (2, 15 - k as u32)
                }
            }
            Format::Bc4 => (0, 7 - k as u32),
        }
    }

    fn endpoint_width(&self) -> usize {
        match self.fmt {
            Format::Bc1 => 16,
            Format::Bc4 => 8,
        }
    }

    fn component_max(&self, comp: usize) -> u32 {
        match self.fmt {
            Format::Bc1 => [31, 63, 31][comp],
            Format::Bc4 => 255,
        }
    }

    fn endpoints_of(&self, block: Option<u64>) -> Option<[[u32; 3]; 2]> {
        block.map(|b| self.fmt.endpoints(&b.to_le_bytes()))
    }

    /// Q8 value of one texel of a block.
    #[inline]
    fn texel(pal: &[[i32; 3]; 8], block: u64, t: usize, fmt: Format) -> [i32; 3] {
        let index = match fmt {
            Format::Bc1 => ((block >> (32 + 2 * t)) & 3) as usize,
            Format::Bc4 => ((block >> (16 + 3 * t)) & 7) as usize,
        };
        pal[index]
    }
}

// --- bit coding -----------------------------------------------------------

impl Model {
    #[inline]
    fn codeb<C: Codec>(&mut self, coder: &mut C, ctx: &BitCtx, bit_in: u8) -> u8 {
        let mut st = [0i32; NIN];
        for i in 0..NIN {
            st[i] = stretch(self.tabs[i].prob(ctx.idx[i]));
        }
        let pm = self.mixer.predict(&st, ctx.mix);
        let pa = self.apm.pp(pm, ctx.apm);
        let w = self.p.apm_weight;
        let pf = ((pm * (8 - w)) + (pa * w)) >> 3;
        let p16 = ((pf.clamp(1, 4094) << 4) as u32).clamp(16, 65520);
        let bit = coder.bit(p16, bit_in);
        let err = (((bit as i32) << 12) - pm) * self.p.mix_gain;
        self.mixer.update(err);
        for i in 0..NIN {
            self.tabs[i].update(ctx.idx[i], bit);
        }
        self.apm.update(bit, self.p.apm_rate);
        if ctx.bit_pos != NO_BIT {
            // A wrong bit kills a match for the rest of the block.
            let [d0, d1] = &mut self.d;
            for m in [&mut self.m1, &mut self.m2, d0, d1] {
                if m.alive {
                    let pb = ((m.pred >> ctx.bit_pos) & 1) as u8;
                    if pb == bit {
                        m.bits += 1;
                    } else {
                        m.alive = false;
                    }
                }
            }
        }
        if self.stats_on {
            self.cost[self.class] += cost_of(pf, bit);
        }
        bit
    }

    /// Context index of a match-model input: state, predicted bit, and whether
    /// the prediction still stands.
    #[inline]
    fn match_input(&self, which: usize, bit_pos: usize) -> u32 {
        let m = if which == 0 { &self.m1 } else { &self.m2 };
        if !m.alive || bit_pos == NO_BIT {
            return 0;
        }
        let pred = ((m.pred >> bit_pos) & 1) as u32;
        let state = 1 + (m.bits.min(31) >> 2).min(7);
        state | (pred << 4)
    }

    #[inline]
    fn match_state(&self) -> usize {
        let exact = (self.m1.alive as usize) + (self.m2.alive as usize);
        exact + 3 * (self.d[0].alive as usize + 2 * self.d[1].alive as usize)
    }

    /// Both endpoints of a block as stored, and its index bits.
    #[inline]
    fn split(&self, block: u64) -> (u32, u64) {
        let bits = 2 * self.endpoint_width() as u32;
        ((block & ((1u64 << bits) - 1)) as u32, block >> bits)
    }

    /// Slot of dictionary `which` for this block and its neighbours.
    fn key(&self, which: usize, block: u64, nb: &Neigh) -> usize {
        let ends = |b: Option<u64>| b.map_or(u32::MAX, |b| self.split(b).0);
        let indices = |b: Option<u64>| b.map_or(u64::MAX, |b| self.split(b).1);
        let fold = |v: u64| zip2(v as u32, (v >> 32) as u32);
        let h = match which {
            0 => zip2(ends(nb.left), ends(nb.top)),
            1 => hash1(ends(nb.left)),
            2 => hash1(self.split(block).0 & ((1 << self.endpoint_width()) - 1)),
            3 => hash1(self.split(block).0),
            _ => zip2(fold(indices(nb.left)), fold(indices(nb.top))),
        };
        h as usize & (self.dict[which].len() - 1)
    }

    /// Point predictor `slot` at what dictionary `which` last saw.
    fn lookup(&mut self, slot: usize, which: usize, block: u64, nb: &Neigh) {
        let pred = self.dict[which][self.key(which, block, nb)];
        let d = &mut self.d[slot];
        d.pred = pred;
        d.alive = pred != 0;
        d.bits = 0;
    }

    /// Context index of a dictionary input. Unlike the exact match models it
    /// keeps predicting after a miss, flagged by `alive`.
    #[inline]
    fn dict_input(&self, slot: usize, bit_pos: usize) -> u32 {
        let d = &self.d[slot];
        let pred = ((d.pred >> bit_pos) & 1) as u32;
        let run = (d.bits.min(31) >> 2).min(7);
        pred | u32::from(d.alive) << 1 | run << 2 | u32::from(d.pred == 0) << 5
    }

    #[inline]
    fn code_direct<C: Codec>(&mut self, coder: &mut C, idx: u32, bit_in: u8) -> u8 {
        let p12 = self.choice.prob(idx);
        let p16 = ((p12 << 4) as u32).clamp(64, 65472);
        let bit = coder.bit(p16, bit_in);
        self.choice.update(idx, bit);
        if self.stats_on {
            self.cost[3] += cost_of(p12, bit);
        }
        bit
    }
}

/// Code length in Q8 bits of `bit` under probability-of-one `p12`.
#[inline]
fn cost_of(p12: i32, bit: u8) -> f64 {
    let p = p12.clamp(1, 4094);
    f64::from(COST[if bit == 1 { p } else { 4096 - p } as usize])
}

// --- endpoints ------------------------------------------------------------

/// Endpoint values of the neighbours, resolved once per block.
#[derive(Clone, Copy, Default)]
struct NbEnds {
    left: Option<[[u32; 3]; 2]>,
    top: Option<[[u32; 3]; 2]>,
    tl: Option<[[u32; 3]; 2]>,
    coarse: Option<[[u32; 3]; 2]>,
}

impl Model {
    fn predict_endpoint(&self, nb: &NbEnds, e: usize, comp: usize, e0: u32) -> u32 {
        let max = self.component_max(comp);
        let l = nb.left.map(|v| v[e][comp]);
        let t = nb.top.map(|v| v[e][comp]);
        let x = nb.tl.map(|v| v[e][comp]);
        let c = nb.coarse.map(|v| v[e][comp]);
        let clamp = |v: i64| v.clamp(0, i64::from(max)) as u32;
        if e == 1 {
            let base = match (nb.left, nb.top) {
                (Some(lv), _) => i64::from(e0) + (i64::from(lv[1][comp]) - i64::from(lv[0][comp])),
                (None, Some(tv)) => {
                    i64::from(e0) + (i64::from(tv[1][comp]) - i64::from(tv[0][comp]))
                }
                _ => i64::from(e0),
            };
            return clamp(base);
        }
        match (l, t, x) {
            (Some(lv), Some(tv), Some(xv)) => clamp(i64::from(lv) + i64::from(tv) - i64::from(xv)),
            (Some(lv), Some(tv), None) => clamp((i64::from(lv) + i64::from(tv)) / 2),
            (Some(lv), None, _) => lv,
            (None, Some(tv), _) => tv,
            (None, None, _) => c.unwrap_or(max / 2),
        }
    }

    fn component_width(&self, comp: usize) -> usize {
        (match self.fmt {
            Format::Bc1 => [5, 6, 5][comp],
            Format::Bc4 => 8,
        }) as usize
    }

    fn component_shift(&self, comp: usize) -> usize {
        (match self.fmt {
            Format::Bc1 => [11, 5, 0][comp],
            Format::Bc4 => 0,
        }) as usize
    }

    /// Code the two endpoints of one block.
    ///
    /// The first endpoint is predicted from the left/top/top-left gradient; the
    /// second carries the contrast of the left block on top of the first.
    /// Every bit is coded with contexts on the prediction prefix, the
    /// neighbour values and the mip parent.
    fn code_endpoints<C: Codec>(
        &mut self,
        coder: &mut C,
        block: &mut u64,
        nb: &Neigh,
        level: usize,
    ) {
        let width = self.endpoint_width();
        let ncomp = self.ncomp();
        let mip = self.mip_class(level);
        let channel = u32::from(self.channel);
        let ends = NbEnds {
            left: self.endpoints_of(nb.left),
            top: self.endpoints_of(nb.top),
            tl: self.endpoints_of(nb.tl),
            coarse: self.endpoints_of(nb.coarse),
        };

        self.lookup(0, 0, *block, nb);
        self.lookup(1, 1, *block, nb);
        for e in 0..2 {
            if e == 1 {
                self.lookup(0, 2, *block, nb);
            }
            let e0 = if e == 1 {
                ((*block >> self.endpoint_shift(0)) & if width == 16 { 0xFFFF } else { 0xFF })
                    as u32
            } else {
                0
            };
            let mut preds = [0u32; 3];
            let mut acts = [0u32; 3];
            for comp in 0..ncomp {
                preds[comp] = self.predict_endpoint(&ends, e, comp, e0);
                let l = ends.left.map(|v| v[e][comp]);
                let t = ends.top.map(|v| v[e][comp]);
                let x = ends.tl.map(|v| v[e][comp]);
                acts[comp] = match (l, t) {
                    (Some(a), Some(b)) => {
                        let d = (i64::from(a) - i64::from(b)).unsigned_abs()
                            + x.map(|xv| (i64::from(b) - i64::from(xv)).unsigned_abs())
                                .unwrap_or(0);
                        ((d * 8) / (u64::from(self.component_max(comp)) + 1)).min(7) as u32
                    }
                    _ => 0,
                };
            }
            let raw = preds;
            let mut value = 0u32;
            let mut comp = usize::MAX;
            let mut comp_acc = 0u32;
            let mut comp_done = 0u32;
            let mut streak = 0u32;
            let mut eq = true;
            for k in 0..width {
                let (c, bitpos) = self.component(k);
                if c != comp && c > 0 {
                    // Colour channels move together: carry the residual of the
                    // previous component over, rescaled to this one's range.
                    let max_prev = i64::from(self.component_max(c - 1)) + 1;
                    let max_now = i64::from(self.component_max(c)) + 1;
                    let residual = i64::from(comp_acc) - i64::from(raw[c - 1]);
                    let shifted = i64::from(raw[c]) + residual * max_now / max_prev;
                    preds[c] = shifted.clamp(0, max_now - 1) as u32;
                }
                if c != comp {
                    comp = c;
                    comp_acc = 0;
                    comp_done = 0;
                    streak = 0;
                    eq = true;
                }
                let pred = preds[comp];
                let pb = (pred >> bitpos) & 1;
                let act = acts[comp];
                let maxc = self.component_max(comp);
                let q4 = |v: u32| ((v * 4) / (maxc + 1)).min(3);
                let lval = ends.left.map(|v| v[e][comp]);
                let tval = ends.top.map(|v| v[e][comp]);
                let cval = ends.coarse.map(|v| v[e][comp]);
                let other = if e == 1 {
                    ends.left.map(|v| v[0][comp]).unwrap_or(e0)
                } else {
                    ends.tl.map(|v| v[0][comp]).unwrap_or(0)
                };
                let lb = lval.map(|v| (v >> bitpos) & 1).unwrap_or(0);
                let tb = tval.map(|v| (v >> bitpos) & 1).unwrap_or(0);
                let bit_pos = self.endpoint_shift(e) + (width - 1 - k);
                let m1 = self.match_input(0, bit_pos);
                let m2 = self.match_input(1, bit_pos);
                self.class = e;
                let mut idx = [0u32; NIN];
                idx[0] = zip3(
                    comp as u32
                        | (comp_done << 8)
                        | (comp_acc << 16)
                        | (streak.min(7) << 24)
                        | (pb << 27)
                        | ((eq as u32) << 28),
                    channel | ((mip as u32) << 4) | ((e as u32) << 6) | (act << 8),
                    (comp as u32) << 2 | (bitpos << 4),
                );
                idx[1] = zip3(
                    comp as u32
                        | (comp_done << 8)
                        | (pb << 16)
                        | (streak.min(7) << 17)
                        | ((e as u32) << 20),
                    q4(lval.unwrap_or(0)) | (q4(tval.unwrap_or(0)) << 2) | (lb << 4) | (tb << 5),
                    bitpos,
                );
                idx[2] = zip2(
                    comp as u32
                        | (comp_done << 8)
                        | ((e as u32) << 16)
                        | (pb << 18)
                        | ((mip as u32) << 19),
                    q4(cval.unwrap_or(0)) | (streak.min(7) << 2),
                );
                idx[3] = zip2(
                    comp as u32 | (comp_done << 8) | ((e as u32) << 16) | (pb << 18),
                    q4(other) | (streak.min(7) << 2) | ((eq as u32) << 5),
                );
                idx[4] = m1 | (channel << 12);
                idx[5] = m2 | (channel << 12);
                let at = (bit_pos as u32) << 8 | channel << 13;
                idx[8] = self.dict_input(0, bit_pos) | at;
                idx[9] = self.dict_input(1, bit_pos) | at;
                idx[6] = ((e as u32) << 6) | ((comp as u32) << 3) | comp_done;
                idx[7] = zip3(
                    lb | (tb << 1) | (pb << 2) | (comp_done << 3),
                    comp as u32 | ((e as u32) << 4) | (bitpos << 5),
                    act | (channel << 3),
                );
                let bit = self.codeb(
                    coder,
                    &BitCtx {
                        idx,
                        mix: (e * MIP_CLASSES + mip) * 3 + self.match_state(),
                        apm: (e * MIP_CLASSES + mip) * 16 + bit_pos.min(15),
                        bit_pos,
                    },
                    Self::bit_of(*block, bit_pos),
                );
                value = (value << 1) | u32::from(bit);
                comp_acc = (comp_acc << 1) | u32::from(bit);
                comp_done += 1;
                if u32::from(bit) == pb {
                    streak = (streak + 1).min(7);
                } else {
                    streak = 0;
                    eq = false;
                }
            }
            self.set_endpoint_bits(block, e, width, value);
        }
    }

    #[inline]
    fn bit_of(block: u64, bit: usize) -> u8 {
        ((block >> bit) & 1) as u8
    }
}

// --- indices --------------------------------------------------------------

impl Model {
    fn code_indices<C: Codec>(
        &mut self,
        coder: &mut C,
        block: &mut u64,
        canon: &mut u64,
        nb: &Neigh,
        level: usize,
        bx: usize,
        by: usize,
    ) {
        let fmt = self.fmt;
        let k = self.index_bits();
        let n = 1usize << k;
        let mip = self.mip_class(level);
        let channel = u32::from(self.channel);
        let shift = u32::from(self.p.geo_shift[usize::from(self.channel) & 15]);
        let ends = fmt.endpoints(&block.to_le_bytes());
        let pal = self.pal8(ends);
        let palette = fmt.palette(ends);

        // Canonical classes: indices that decode to the same entry share one rep.
        let mut rep = [0usize; 8];
        let mut cls_mask = [0u16; 8];
        for i in 0..n {
            rep[i] = (0..i).find(|&j| palette[j] == palette[i]).unwrap_or(i);
            cls_mask[rep[i]] |= 1 << i;
        }
        let mut reps_mask = 0u16;
        for i in 0..n {
            if rep[i] == i {
                reps_mask |= 1 << i;
            }
        }
        // Palette spread, quantised: how much the entries actually differ.
        let mut spread = 0i32;
        for c in 0..self.ncomp() {
            let mut lo = i32::MAX;
            let mut hi = i32::MIN;
            for i in 0..n {
                if rep[i] == i {
                    lo = lo.min(pal[i][c]);
                    hi = hi.max(pal[i][c]);
                }
            }
            spread = spread.max(hi - lo);
        }
        let spread_q = ((spread >> 5) as u32).min(15);

        // Neighbour texels we can see, in Q8.
        let left_pal = nb.left.map(|b| self.pal8(fmt.endpoints(&b.to_le_bytes())));
        let top_pal = nb.top.map(|b| self.pal8(fmt.endpoints(&b.to_le_bytes())));
        let coarse_pal = nb
            .coarse
            .map(|b| self.pal8(fmt.endpoints(&b.to_le_bytes())));
        let tl_val = nb
            .tl
            .map(|b| Self::texel(&self.pal8(fmt.endpoints(&b.to_le_bytes())), b, 15, fmt))
            .unwrap_or([0; 3]);

        self.lookup(0, 3, *block, nb);
        self.lookup(1, 4, *block, nb);
        let mut cur = [[0i32; 3]; 16];
        for t in 0..16 {
            let tx = t & 3;
            let ty = t >> 2;
            let stored = self.index_of(*block, t);
            let canonical = rep[stored];
            let coarse_texel = (by % 2 * 2 + ty / 2) * 4 + (bx % 2 * 2 + tx / 2);
            let lv = if tx > 0 {
                cur[t - 1]
            } else {
                match (left_pal, nb.left) {
                    (Some(p), Some(b)) => Self::texel(&p, b, ty * 4 + 3, fmt),
                    _ => tl_val,
                }
            };
            let tv = if ty > 0 {
                cur[t - 4]
            } else {
                match (top_pal, nb.top) {
                    (Some(p), Some(b)) => Self::texel(&p, b, 12 + tx, fmt),
                    _ => tl_val,
                }
            };
            let tlv = if tx > 0 && ty > 0 {
                cur[t - 5]
            } else if tx > 0 {
                match (top_pal, nb.top) {
                    (Some(p), Some(b)) => Self::texel(&p, b, 12 + tx - 1, fmt),
                    _ => tl_val,
                }
            } else if ty > 0 {
                match (left_pal, nb.left) {
                    (Some(p), Some(b)) => Self::texel(&p, b, (ty - 1) * 4 + 3, fmt),
                    _ => tl_val,
                }
            } else {
                tl_val
            };
            let mut guess = [0i32; 3];
            for c in 0..self.ncomp() {
                guess[c] = (lv[c] + tv[c] - tlv[c]).clamp(0, 255 * 256);
            }
            let gradient_guess = guess;
            if self.p.coarse_guess > 0 {
                if let (Some(p), Some(b)) = (coarse_pal, nb.coarse) {
                    let cv = Self::texel(&p, b, coarse_texel, fmt);
                    let w = self.p.coarse_guess as i32;
                    for c in 0..self.ncomp() {
                        guess[c] = ((guess[c] * (256 - w)) + cv[c] * w) >> 8;
                    }
                }
            }

            // Geometric weights of the representative entries.
            let mut w = [1u32; 8];
            let mut nearest = 0usize;
            let mut best = u64::MAX;
            for i in 0..n {
                if rep[i] != i {
                    continue;
                }
                let mut d: u64 = 0;
                for c in 0..self.ncomp() {
                    let diff = i64::from(pal[i][c]) - i64::from(guess[c]);
                    d += (diff * diff) as u64;
                }
                let slot = ((d >> shift).min(1023)) as usize;
                w[i] = GEO[slot];
                if d < best {
                    best = d;
                    nearest = i;
                }
            }

            // A second geometric estimate, from the gradient guess alone, lets
            // the mixer pick between the two predictors per context.
            let mut nearest_grad = 0usize;
            let mut grad_sb = 0u32;
            {
                let mut best = u64::MAX;
                let mut wg = [1u32; 8];
                for i in 0..n {
                    if rep[i] != i {
                        continue;
                    }
                    let mut d: u64 = 0;
                    for c in 0..self.ncomp() {
                        let diff = i64::from(pal[i][c]) - i64::from(gradient_guess[c]);
                        d += (diff * diff) as u64;
                    }
                    wg[i] = GEO[((d >> shift).min(1023)) as usize];
                    if d < best {
                        best = d;
                        nearest_grad = i;
                    }
                }
                // Bits the gradient-only model would spend on each branch.
                let (mut w0, mut w1) = (0u64, 0u64);
                for val in 0..n {
                    if reps_mask & (1 << val) == 0 {
                        continue;
                    }
                    if val & (n >> 1) != 0 {
                        w1 += u64::from(wg[val]);
                    } else {
                        w0 += u64::from(wg[val]);
                    }
                }
                let p1 = ((w1 * 65535) / (w0 + w1).max(1)).clamp(1, 65534) as i32;
                grad_sb = ((stretch(p1) + 2048) >> 6) as u32 & 63;
            }

            let lidx = if tx > 0 {
                self.index_of(*block, t - 1)
            } else {
                match nb.left {
                    Some(b) => self.index_of(b, ty * 4 + 3),
                    None => 0,
                }
            };
            let tidx = if ty > 0 {
                self.index_of(*block, t - 4)
            } else {
                match nb.top {
                    Some(b) => self.index_of(b, 12 + tx),
                    None => 0,
                }
            };
            let coarse_idx = match nb.coarse {
                Some(b) => self.index_of(b, coarse_texel),
                None => 0,
            };
            let prev1 = if t > 0 {
                self.index_of(*block, t - 1)
            } else {
                15
            };
            let prev2 = if t > 1 {
                self.index_of(*block, t - 2)
            } else {
                15
            };
            let prev4 = if t > 3 {
                self.index_of(*block, t - 4)
            } else {
                15
            };

            // Ragged binary tree over the representative index values.
            let mut prefix = 0usize;
            for lev in (0..k).rev() {
                let bm = 1usize << lev;
                let (mut w0, mut w1) = (0u64, 0u64);
                let (mut lo_ok, mut hi_ok) = (false, false);
                for val in 0..n {
                    if reps_mask & (1 << val) == 0 || (val >> (lev + 1)) != (prefix >> (lev + 1)) {
                        continue;
                    }
                    if val & bm != 0 {
                        hi_ok = true;
                        w1 += u64::from(w[val]);
                    } else {
                        lo_ok = true;
                        w0 += u64::from(w[val]);
                    }
                }
                if !lo_ok || !hi_ok {
                    if hi_ok {
                        prefix |= bm;
                    }
                    continue;
                }
                let p1 = ((w1 * 65535) / (w0 + w1)).clamp(1, 65534) as i32;
                let sb = ((stretch(p1) + 2048) >> 6) as u32 & 63;
                let bit_pos = self.index_shift(t) + lev;
                let m1 = self.match_input(0, bit_pos);
                let m2 = self.match_input(1, bit_pos);
                self.class = 2;
                let mut idx = [0u32; NIN];
                idx[0] = zip3(
                    t as u32 | (lidx as u32) << 4 | (tidx as u32) << 7,
                    prefix as u32 | (mip as u32) << 8 | channel << 10,
                    sb,
                );
                idx[1] = zip3(
                    prev1 as u32 | (prev2 as u32) << 3 | (prev4 as u32) << 6,
                    t as u32 | (lev as u32) << 4 | (prefix as u32) << 6,
                    channel << 8,
                );
                idx[2] = zip3(
                    coarse_idx as u32 | (mip as u32) << 3,
                    t as u32 | (prefix as u32) << 4,
                    sb,
                );
                idx[3] = zip3(
                    sb | (nearest as u32) << 6 | (mip as u32) << 9,
                    prefix as u32 | channel << 3,
                    lev as u32,
                );
                idx[4] = m1 | channel << 12 | (mip as u32) << 16;
                idx[5] = zip3(
                    grad_sb,
                    (nearest_grad as u32) | ((mip as u32) << 4),
                    (prefix as u32) << 6,
                );
                idx[6] = t as u32 | (prefix as u32) << 4 | (lev as u32) << 7;
                let at = (bit_pos as u32) << 8 | channel << 15 | 1 << 19;
                idx[8] = self.dict_input(0, bit_pos) | at;
                idx[9] = self.dict_input(1, bit_pos) | at;
                idx[7] = zip3(
                    lidx as u32 | (tidx as u32) << 3 | (spread_q as u32) << 6,
                    t as u32 | (prefix as u32) << 4,
                    sb,
                );
                let bit = self.codeb(
                    coder,
                    &BitCtx {
                        idx,
                        mix: (2 * MIP_CLASSES + mip) * 3 + self.match_state(),
                        apm: (2 * MIP_CLASSES + mip) * 16 + t,
                        bit_pos,
                    },
                    ((canonical >> lev) & 1) as u8,
                );
                if bit == 1 {
                    prefix |= bm;
                }
            }

            // The free choice: which of the equivalent indices was stored.
            let class = cls_mask[prefix];
            let members = class.count_ones() as usize;
            let mut actual = prefix;
            if members > 1 {
                // Position of the stored index inside its class (garbage when
                // decoding, where the coder ignores the hint).
                let mut target = 0usize;
                let mut seen = 0usize;
                for val in 0..n {
                    if class & (1 << val) == 0 {
                        continue;
                    }
                    if val == stored {
                        target = seen;
                        break;
                    }
                    seen += 1;
                }
                // Both sides walk positions 1..members and stop at the first 1,
                // or fall through to position 0.
                let mut chosen = 0usize;
                let mut seen = 0usize;
                for val in 0..n {
                    if class & (1 << val) == 0 {
                        continue;
                    }
                    if seen == 0 {
                        seen += 1;
                        continue;
                    }
                    let ci = zip3(
                        members as u32,
                        seen as u32,
                        t as u32 | channel << 4 | spread_q << 9,
                    );
                    let bit = self.code_direct(coder, ci, u8::from(target == seen));
                    if bit == 1 {
                        chosen = seen;
                        break;
                    }
                    seen += 1;
                }
                let mut seen = 0usize;
                for val in 0..n {
                    if class & (1 << val) == 0 {
                        continue;
                    }
                    if seen == chosen {
                        actual = val;
                        break;
                    }
                    seen += 1;
                }
            }
            let _ = canonical;
            self.set_index(block, t, actual);
            self.set_index(canon, t, prefix);
            cur[t] = pal[actual];
        }
    }
}

// --- block and level drivers ----------------------------------------------

impl Model {
    fn code_block<C: Codec>(
        &mut self,
        coder: &mut C,
        level: usize,
        bx: usize,
        by: usize,
        reference: Option<u64>,
    ) {
        let bw = self.grid[level].bw;
        let at = by * bw + bx;
        if let Some(r) = reference {
            self.grid[level].blocks[at] = r;
        }
        let (left, top, tl) = (
            if bx > 0 {
                Some(self.grid[level].blocks[at - 1])
            } else {
                None
            },
            if by > 0 {
                Some(self.grid[level].blocks[at - bw])
            } else {
                None
            },
            if bx > 0 && by > 0 {
                Some(self.grid[level].blocks[at - bw - 1])
            } else {
                None
            },
        );
        let nb = Neigh {
            left,
            top,
            tl,
            coarse: self.coarse_block(level, bx, by),
        };

        // Match models: look up what followed this context last time.
        let n = self.history.len();
        let h1 = if n >= 1 {
            Some(
                (hash1(self.history[n - 1] as u32 ^ (self.history[n - 1] >> 32) as u32)
                    & self.m1.mask) as usize,
            )
        } else {
            None
        };
        let h2: Option<usize> = None;
        self.m1.alive = false;
        self.m1.bits = 0;
        if let Some(h) = h1 {
            let slot = self.m1.table[h];
            if slot != 0 {
                self.m1.pred = self.history[(slot - 1) as usize];
                self.m1.alive = true;
            }
        }
        // Second match model: the block directly above. Strong on 2D coherence
        // even when the block is not an exact repeat.
        self.m2.bits = 0;
        self.m2.alive = false;
        if let Some(t) = top {
            self.m2.pred = t;
            self.m2.alive = true;
        }

        // Copy prediction: a repeated block costs one flag, not 64 bits plus
        // dozens of index decisions. Candidates in order: what followed this
        // context last time, the block above, the block to the left.
        let mut copied = None;
        let mut kind = 0u32;
        for candidate in [
            if self.m1.alive {
                Some(self.m1.pred)
            } else {
                None
            },
            top,
            left,
        ]
        .into_iter()
        {
            let Some(c) = candidate else {
                kind += 1;
                continue;
            };
            let ci = zip3(
                kind,
                u32::from(self.channel) | (self.mip_class(level) as u32) << 4,
                (self.m1.alive as u32) | (self.m2.alive as u32) << 1 | (self.m1.bits.min(15)) << 2,
            );
            let want = u8::from(reference == Some(c));
            let bit = self.code_direct(coder, ci, want);
            if bit == 1 {
                copied = Some(c);
                break;
            }
            kind += 1;
        }

        let mut block = self.grid[level].blocks[at];
        let mut canon;
        if let Some(c) = copied {
            block = c;
            canon = c;
            self.stats_copied += 1;
        } else {
            self.code_endpoints(coder, &mut block, &nb, level);
            canon = block;
            self.code_indices(coder, &mut block, &mut canon, &nb, level, bx, by);
        }
        self.grid[level].blocks[at] = block;
        for which in 0..DICTS {
            let k = self.key(which, block, &nb);
            self.dict[which][k] = block;
        }

        if let Some(h) = h1 {
            self.m1.table[h] = n as u32 + 1;
        }
        self.history.push(canon);
    }

    fn run<C: Codec>(&mut self, coder: &mut C, reference: Option<&[Vec<u64>]>) {
        for level in (0..self.grid.len()).rev() {
            let (bw, bh) = (self.grid[level].bw, self.grid[level].bh);
            for by in 0..bh {
                for bx in 0..bw {
                    let r = reference.map(|levels| levels[level][by * bw + bx]);
                    self.code_block(coder, level, bx, by, r);
                }
            }
        }
    }
}

// --- public entry points --------------------------------------------------

const MAGIC: &[u8; 4] = b"NCM1";

/// Bits spent per field class (first endpoint, second, indices, flags).
pub type Stats = [f64; 4];

/// Encode a whole mip chain of one texture.
pub fn encode(format: Format, channel: u8, levels: &[Level], params: &Params) -> Vec<u8> {
    encode_with_stats(format, channel, levels, params).0
}

/// Like [`encode`], also returning where the bits went.
pub fn encode_with_stats(
    format: Format,
    channel: u8,
    levels: &[Level],
    params: &Params,
) -> (Vec<u8>, Stats) {
    let dims: Vec<(u32, u32)> = levels.iter().map(|l| (l.width, l.height)).collect();
    let reference: Vec<Vec<u64>> = levels
        .iter()
        .map(|l| {
            l.blocks
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect()
        })
        .collect();

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.push(match format {
        Format::Bc1 => 1,
        Format::Bc4 => 4,
    });
    out.push(channel);
    out.push(levels.len() as u8);
    for &(w, h) in &dims {
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
    }

    let mut model = Model::new(format, channel, &dims, params);
    let mut coder = Encoder::new();
    model.run(&mut coder, Some(&reference));
    out.extend(coder.finish());
    (out, model.cost.map(|q8| q8 / 256.0))
}

/// Decode a stream produced by [`encode`].
pub fn decode(bytes: &[u8], params: &Params) -> Result<(Format, u8, Vec<Level>)> {
    if bytes.len() < 8 || &bytes[..4] != MAGIC {
        bail!("not an NCM1 stream");
    }
    let format = match bytes[4] {
        1 => Format::Bc1,
        4 => Format::Bc4,
        other => bail!("unknown format byte {other}"),
    };
    let channel = bytes[5];
    let count = bytes[6] as usize;
    let mut at = 7;
    let mut dims = Vec::with_capacity(count);
    for _ in 0..count {
        if at + 8 > bytes.len() {
            bail!("truncated level table");
        }
        let w = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let h = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
        at += 8;
        dims.push((w, h));
    }
    let mut model = Model::new(format, channel, &dims, params);
    let mut coder = Decoder::new(&bytes[at..]);
    model.run(&mut coder, None);
    if coder.overrun {
        bail!("range coder overran the stream");
    }
    let levels = model
        .grid
        .iter()
        .map(|g| {
            let mut blocks = Vec::with_capacity(g.blocks.len() * 8);
            for b in &g.blocks {
                blocks.extend_from_slice(&b.to_le_bytes());
            }
            Level {
                width: g.w,
                height: g.h,
                blocks,
            }
        })
        .collect();
    Ok((format, channel, levels))
}
