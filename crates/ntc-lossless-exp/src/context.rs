//! Neighbour-context rANS prototype for BC1/BC4 endpoints and indices.
//!
//! Static per-texture context tables are written into the stream and counted.
//! Encoder and decoder build the same contexts from already decoded left/top
//! neighbour blocks, so decoding is raster order and exact.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::cache::{inputs_fingerprint, output};
use crate::source::{CachedTexture, MaterialStream};
use ntc_lossless::Format;

const TOTAL: u32 = 1 << 16;
const BITS: u32 = 16;
const LOW: u32 = 1 << 23;
const VERSION: &str = "exp-v1";

// --- byte-renormalised rANS (same layout as the U1 coder) ----------------

#[derive(Default)]
struct Encoder {
    symbols: Vec<(u32, u32)>,
}

impl Encoder {
    fn push(&mut self, start: u32, freq: u32) {
        debug_assert!(freq > 0 && start + freq <= TOTAL);
        self.symbols.push((start, freq));
    }
    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut x = LOW;
        for &(start, freq) in self.symbols.iter().rev() {
            let limit = ((LOW >> BITS) << 8) * freq;
            while x >= limit {
                out.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << BITS) + (x % freq) + start;
        }
        out.extend(x.to_be_bytes().iter().rev());
        out.reverse();
        out
    }
}

struct Decoder<'a> {
    bytes: &'a [u8],
    at: usize,
    x: u32,
}

impl<'a> Decoder<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self> {
        let Some(head) = bytes.first_chunk::<4>() else {
            bail!("rANS stream shorter than state");
        };
        Ok(Self {
            bytes,
            at: 4,
            x: u32::from_be_bytes(*head),
        })
    }
    fn slot(&self) -> u32 {
        self.x & (TOTAL - 1)
    }
    fn advance(&mut self, start: u32, freq: u32) -> Result<()> {
        self.x = freq * (self.x >> BITS) + self.slot() - start;
        while self.x < LOW {
            let Some(&byte) = self.bytes.get(self.at) else {
                bail!("rANS stream truncated");
            };
            self.x = (self.x << 8) | u32::from(byte);
            self.at += 1;
        }
        Ok(())
    }
    fn finish(self) -> Result<()> {
        if self.x != LOW || self.at != self.bytes.len() {
            bail!("rANS stream did not end cleanly");
        }
        Ok(())
    }
}

// --- model configuration --------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EndpointMode {
    Value,
    ResidualLeft,
    ResidualMedian,
}

impl EndpointMode {
    fn label(self) -> &'static str {
        match self {
            EndpointMode::Value => "value-lefttop16",
            EndpointMode::ResidualLeft => "residual-left-act4",
            EndpointMode::ResidualMedian => "residual-median-act4",
        }
    }
    fn contexts(self) -> usize {
        match self {
            EndpointMode::Value => 16,
            EndpointMode::ResidualLeft | EndpointMode::ResidualMedian => 4,
        }
    }
    fn is_residual(self) -> bool {
        !matches!(self, EndpointMode::Value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndexMode {
    Neighbor,
    NeighborPos,
}

impl IndexMode {
    fn label(self) -> &'static str {
        match self {
            IndexMode::Neighbor => "neighbor",
            IndexMode::NeighborPos => "neighbor+texelpos",
        }
    }
    fn contexts(self, k: usize) -> usize {
        match self {
            IndexMode::Neighbor => k * k,
            IndexMode::NeighborPos => 16 * k * k,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Config {
    pub ep: EndpointMode,
    pub idx: IndexMode,
}

fn endpoint_fields(format: Format) -> Vec<(usize, usize)> {
    match format {
        Format::Bc1 => vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)],
        Format::Bc4 => vec![(0, 0), (1, 0)],
    }
}

fn quantize4(v: u32, max: u32) -> usize {
    ((v * 4) / (max + 1)).min(3) as usize
}

fn normalize(counts: &[u64]) -> Vec<u32> {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return vec![0; counts.len()];
    }
    let used = counts.iter().filter(|&&c| c > 0).count() as u64;
    let spare = u64::from(TOTAL) - used;
    let mut freq: Vec<u32> = counts
        .iter()
        .map(|&n| {
            if n == 0 {
                0
            } else {
                (1 + n * spare / total) as u32
            }
        })
        .collect();
    let largest = (0..freq.len()).max_by_key(|&s| freq[s]).expect("symbols");
    let sum: u32 = freq.iter().sum();
    freq[largest] += TOTAL - sum;
    freq
}

fn write_tables(out: &mut Vec<u8>, tables: &[Vec<Vec<u32>>], symbols: &[usize]) {
    for (ti, table) in tables.iter().enumerate() {
        let k = symbols[ti];
        for freq in table {
            let mut bitmap = vec![0u8; k.div_ceil(8)];
            for s in 0..k {
                if freq[s] > 0 {
                    bitmap[s / 8] |= 1 << (s % 8);
                }
            }
            out.extend(bitmap);
            for &f in freq {
                if f > 0 {
                    out.extend(((f - 1) as u16).to_le_bytes());
                }
            }
        }
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.0.len() < n {
            bail!("context stream truncated");
        }
        let (h, t) = self.0.split_at(n);
        self.0 = t;
        Ok(h)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
}

fn read_tables(r: &mut Reader, tables: usize, symbols: usize) -> Result<Vec<Vec<u32>>> {
    let mut out = Vec::with_capacity(tables);
    for _ in 0..tables {
        let bitmap = r.take(symbols.div_ceil(8))?;
        let mut freq = vec![0u32; symbols];
        for s in 0..symbols {
            if bitmap[s / 8] >> (s % 8) & 1 == 1 {
                let f = u16::from_le_bytes(r.take(2)?.try_into()?) as u32 + 1;
                freq[s] = f;
            }
        }
        let sum: u32 = freq.iter().sum();
        if sum != 0 && sum != TOTAL {
            bail!("bad context table sum {sum}");
        }
        out.push(freq);
    }
    Ok(out)
}

fn symbol_for(freq: &[u32], slot: u32) -> Result<(usize, u32, u32)> {
    let mut start = 0u32;
    for (s, &f) in freq.iter().enumerate() {
        if f > 0 && slot < start + f {
            return Ok((s, start, f));
        }
        start += f;
    }
    bail!("slot {slot} outside table")
}

// --- contexts and predictors ---------------------------------------------

fn neighbour_endpoints(
    format: Format,
    blocks: &[u8],
    wb: usize,
    x: usize,
    y: usize,
    e: usize,
    c: usize,
) -> (u32, u32) {
    let get = |bx: usize, by: usize| -> u32 {
        let b = by * wb + bx;
        format.endpoints(&blocks[b * 8..b * 8 + 8])[e][c]
    };
    let left = if x > 0 { Some(get(x - 1, y)) } else { None };
    let top = if y > 0 { Some(get(x, y - 1)) } else { None };
    let l = left.or(top).unwrap_or(0);
    let t = top.or(left).unwrap_or(0);
    (l, t)
}

fn predict_endpoint(
    format: Format,
    blocks: &[u8],
    wb: usize,
    x: usize,
    y: usize,
    e: usize,
    c: usize,
    mode: EndpointMode,
) -> u32 {
    if !mode.is_residual() {
        return 0;
    }
    let max = format.endpoint_max(c);
    let get = |bx: usize, by: usize| -> u32 {
        let b = by * wb + bx;
        format.endpoints(&blocks[b * 8..b * 8 + 8])[e][c]
    };
    let left = if x > 0 { Some(get(x - 1, y)) } else { None };
    let top = if y > 0 { Some(get(x, y - 1)) } else { None };
    match mode {
        EndpointMode::ResidualLeft => left.or(top).unwrap_or(0),
        EndpointMode::ResidualMedian => match (left, top) {
            (None, None) => 0,
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (Some(a), Some(b)) => {
                let d = if x > 0 && y > 0 {
                    get(x - 1, y - 1)
                } else {
                    0
                };
                if d >= a.max(b) {
                    a.min(b)
                } else if d <= a.min(b) {
                    a.max(b)
                } else {
                    (a as i64 + b as i64 - d as i64).clamp(0, max as i64) as u32
                }
            }
        },
        EndpointMode::Value => 0,
    }
}

fn endpoint_symbol(
    format: Format,
    blocks: &[u8],
    wb: usize,
    x: usize,
    y: usize,
    e: usize,
    c: usize,
    mode: EndpointMode,
    value: u32,
) -> (usize, u32) {
    let max = format.endpoint_max(c);
    let (l, t) = neighbour_endpoints(format, blocks, wb, x, y, e, c);
    let ctx = match mode {
        EndpointMode::Value => quantize4(l, max) * 4 + quantize4(t, max),
        EndpointMode::ResidualLeft | EndpointMode::ResidualMedian => {
            let diff = l.abs_diff(t);
            ((u64::from(diff) * 4) / u64::from(max + 1)).min(3) as usize
        }
    };
    let symbol = if mode.is_residual() {
        let pred = predict_endpoint(format, blocks, wb, x, y, e, c, mode);
        (value + max + 1 - pred % (max + 1)) % (max + 1)
    } else {
        value
    };
    (ctx, symbol)
}

fn neighbour_indices(
    format: Format,
    blocks: &[u8],
    wb: usize,
    x: usize,
    y: usize,
    i: usize,
) -> (usize, usize) {
    let get = |bx: usize, by: usize| -> usize {
        let b = by * wb + bx;
        format.index(&blocks[b * 8..b * 8 + 8], i)
    };
    let left = if x > 0 { Some(get(x - 1, y)) } else { None };
    let top = if y > 0 { Some(get(x, y - 1)) } else { None };
    (left.or(top).unwrap_or(0), top.or(left).unwrap_or(0))
}

fn index_context(
    format: Format,
    blocks: &[u8],
    wb: usize,
    x: usize,
    y: usize,
    i: usize,
    mode: IndexMode,
) -> usize {
    let k = 1usize << format.index_bits();
    let (l, t) = neighbour_indices(format, blocks, wb, x, y, i);
    match mode {
        IndexMode::Neighbor => l * k + t,
        IndexMode::NeighborPos => i * k * k + l * k + t,
    }
}

// --- endpoint / index streams ---------------------------------------------

struct StreamPart {
    tables: Vec<u8>,
    stream: Vec<u8>,
}

impl StreamPart {
    fn bytes(&self) -> usize {
        self.tables.len() + self.stream.len()
    }
}

fn encode_endpoints(t: &CachedTexture, mode: EndpointMode) -> Result<StreamPart> {
    let format = t.format;
    let fields = endpoint_fields(format);
    let contexts = mode.contexts();
    let mut counts: Vec<Vec<Vec<u64>>> = fields
        .iter()
        .map(|&(_, c)| {
            let k = format.endpoint_max(c) as usize + 1;
            vec![vec![0u64; k]; contexts]
        })
        .collect();
    for level in &t.levels {
        let wb = level.blocks_wide();
        let blocks = level.blocks.as_chunks::<8>().0;
        for (b, block) in blocks.iter().enumerate() {
            let x = b % wb;
            let y = b / wb;
            let ends = format.endpoints(block);
            for (fi, &(e, c)) in fields.iter().enumerate() {
                let (ctx, sym) =
                    endpoint_symbol(format, &level.blocks, wb, x, y, e, c, mode, ends[e][c]);
                counts[fi][ctx][sym as usize] += 1;
            }
        }
    }
    let symbols: Vec<usize> = fields
        .iter()
        .map(|&(_, c)| format.endpoint_max(c) as usize + 1)
        .collect();
    let tables: Vec<Vec<Vec<u32>>> = counts
        .iter()
        .map(|by_ctx| by_ctx.iter().map(|row| normalize(row)).collect())
        .collect();
    let mut blob = Vec::new();
    write_tables(&mut blob, &tables, &symbols);

    let mut encoder = Encoder::default();
    for level in &t.levels {
        let wb = level.blocks_wide();
        let blocks = level.blocks.as_chunks::<8>().0;
        for (b, block) in blocks.iter().enumerate() {
            let x = b % wb;
            let y = b / wb;
            let ends = format.endpoints(block);
            for (fi, &(e, c)) in fields.iter().enumerate() {
                let (ctx, sym) =
                    endpoint_symbol(format, &level.blocks, wb, x, y, e, c, mode, ends[e][c]);
                let freq = &tables[fi][ctx];
                let mut start = 0u32;
                for &f in &freq[..sym as usize] {
                    start += f;
                }
                encoder.push(start, freq[sym as usize]);
            }
        }
    }
    Ok(StreamPart {
        tables: blob,
        stream: encoder.finish(),
    })
}

fn encode_indices(t: &CachedTexture, mode: IndexMode) -> Result<StreamPart> {
    let format = t.format;
    let k = 1usize << format.index_bits();
    let contexts = mode.contexts(k);
    let mut counts = vec![vec![0u64; k]; contexts];
    for level in &t.levels {
        let wb = level.blocks_wide();
        let blocks = level.blocks.as_chunks::<8>().0;
        for (b, block) in blocks.iter().enumerate() {
            let x = b % wb;
            let y = b / wb;
            for i in 0..16 {
                let ctx = index_context(format, &level.blocks, wb, x, y, i, mode);
                let sym = format.index(block, i);
                counts[ctx][sym] += 1;
            }
        }
    }
    let tables: Vec<Vec<u32>> = counts.iter().map(|row| normalize(row)).collect();
    let mut blob = Vec::new();
    write_tables(&mut blob, &[tables.clone()], &[k]);

    let mut encoder = Encoder::default();
    for level in &t.levels {
        let wb = level.blocks_wide();
        let blocks = level.blocks.as_chunks::<8>().0;
        for (b, block) in blocks.iter().enumerate() {
            let x = b % wb;
            let y = b / wb;
            for i in 0..16 {
                let ctx = index_context(format, &level.blocks, wb, x, y, i, mode);
                let sym = format.index(block, i);
                let freq = &tables[ctx];
                let mut start = 0u32;
                for &f in &freq[..sym] {
                    start += f;
                }
                encoder.push(start, freq[sym]);
            }
        }
    }
    Ok(StreamPart {
        tables: blob,
        stream: encoder.finish(),
    })
}

fn write_header(out: &mut Vec<u8>, format: Format, dims: &[(u32, u32)]) {
    out.extend(b"NTCC");
    out.extend([1u8, format as u8, dims.len() as u8, 0u8]);
    for &(w, h) in dims {
        out.extend(w.to_le_bytes());
        out.extend(h.to_le_bytes());
    }
}

fn encode_texture(t: &CachedTexture, cfg: Config) -> Result<(Vec<u8>, SizeParts)> {
    let ep = encode_endpoints(t, cfg.ep)?;
    let idx = encode_indices(t, cfg.idx)?;
    let dims: Vec<(u32, u32)> = t.levels.iter().map(|l| (l.width, l.height)).collect();
    let mut out = Vec::new();
    write_header(&mut out, t.format, &dims);
    out.extend(&ep.tables);
    out.extend(&idx.tables);
    out.extend((ep.stream.len() as u32).to_le_bytes());
    out.extend(&ep.stream);
    out.extend(&idx.stream);
    // The 4-byte stream length is counted with the header so every byte of
    // the file has a column and the columns sum to `total`.
    let header = 8 + 8 * t.levels.len() + 4;
    let parts = SizeParts {
        header,
        ep_tables: ep.tables.len(),
        ep_stream: ep.stream.len(),
        idx_tables: idx.tables.len(),
        idx_stream: idx.stream.len(),
        total: out.len(),
    };
    debug_assert_eq!(
        parts.header + parts.ep_tables + parts.ep_stream + parts.idx_tables + parts.idx_stream,
        parts.total
    );
    Ok((out, parts))
}

#[derive(Clone, Default, Debug)]
struct SizeParts {
    header: usize,
    ep_tables: usize,
    ep_stream: usize,
    idx_tables: usize,
    idx_stream: usize,
    total: usize,
}

fn decode_texture(format: Format, dims: &[(u32, u32)], cfg: Config, bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    let fields = endpoint_fields(format);
    let k = 1usize << format.index_bits();
    let mut r = Reader(bytes);
    let magic = r.take(4)?;
    if magic != b"NTCC" {
        bail!("bad context magic");
    }
    let version = r.take(1)?[0];
    let fmt = r.take(1)?[0];
    let mips = r.take(1)?[0] as usize;
    let _reserved = r.take(1)?;
    if version != 1 || fmt != format as u8 || mips != dims.len() {
        bail!("context header mismatch");
    }
    for &(w, h) in dims {
        let hw = r.u32()?;
        let hh = r.u32()?;
        if (hw, hh) != (w, h) {
            bail!("context level dimensions mismatch");
        }
    }
    let mut ep_tables = Vec::new();
    for &(_, c) in &fields {
        let symbols = format.endpoint_max(c) as usize + 1;
        ep_tables.push(read_tables(&mut r, cfg.ep.contexts(), symbols)?);
    }
    let idx_tables = read_tables(&mut r, cfg.idx.contexts(k), k)?;
    let ends_len = r.u32()? as usize;
    let ends_bytes = r.take(ends_len)?;
    let idx_bytes = r.0;
    let mut ep_dec = Decoder::new(ends_bytes)?;
    let mut idx_dec = Decoder::new(idx_bytes)?;

    let mut levels = Vec::with_capacity(dims.len());
    for &(width, height) in dims {
        let wb = width.div_ceil(4) as usize;
        let hb = height.div_ceil(4) as usize;
        let n = wb * hb;
        let mut blocks = vec![0u8; n * 8];
        for b in 0..n {
            let x = b % wb;
            let y = b / wb;
            let mut ends_val = [[0u32; 3]; 2];
            for (fi, &(e, c)) in fields.iter().enumerate() {
                let max = format.endpoint_max(c);
                let (l, t) = neighbour_endpoints(format, &blocks, wb, x, y, e, c);
                let ctx = match cfg.ep {
                    EndpointMode::Value => quantize4(l, max) * 4 + quantize4(t, max),
                    EndpointMode::ResidualLeft | EndpointMode::ResidualMedian => {
                        let diff = l.abs_diff(t);
                        ((u64::from(diff) * 4) / u64::from(max + 1)).min(3) as usize
                    }
                };
                let freq = &ep_tables[fi][ctx];
                let (sym, start, f) = symbol_for(freq, ep_dec.slot())?;
                ep_dec.advance(start, f)?;
                let value = if cfg.ep.is_residual() {
                    let pred = predict_endpoint(format, &blocks, wb, x, y, e, c, cfg.ep);
                    (sym as u32 + pred) % (max + 1)
                } else {
                    sym as u32
                };
                ends_val[e][c] = value;
            }
            format.write_endpoints(ends_val, &mut blocks[b * 8..b * 8 + 8]);
            for i in 0..16 {
                let ctx = index_context(format, &blocks, wb, x, y, i, cfg.idx);
                let freq = &idx_tables[ctx];
                let (sym, start, f) = symbol_for(freq, idx_dec.slot())?;
                idx_dec.advance(start, f)?;
                format.write_index(&mut blocks[b * 8..b * 8 + 8], i, sym);
            }
        }
        levels.push(blocks);
    }
    ep_dec.finish()?;
    idx_dec.finish()?;
    Ok(levels)
}

fn decode_seconds(format: Format, dims: &[(u32, u32)], cfg: Config, bytes: &[u8]) -> Result<f64> {
    // The caller already decoded once to verify, so one timed decode is warm.
    let t = Instant::now();
    let _ = decode_texture(format, dims, cfg, bytes)?;
    Ok(t.elapsed().as_secs_f64())
}

// --- command --------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ModeKey {
    ep: EndpointMode,
    idx: IndexMode,
}

impl ModeKey {
    fn label(self) -> String {
        format!("{}|{}", self.ep.label(), self.idx.label())
    }
}

#[derive(Default, Clone)]
struct Aggregate {
    raw_bytes: u64,
    texels: u64,
    header: u64,
    ep_tables: u64,
    ep_stream: u64,
    idx_tables: u64,
    idx_stream: u64,
    total: u64,
    decode_secs: f64,
    textures: u64,
    verified: bool,
}

impl Aggregate {
    fn add(&mut self, raw: u64, texels: u64, parts: &SizeParts, secs: f64, verified: bool) {
        self.raw_bytes += raw;
        self.texels += texels;
        self.header += parts.header as u64;
        self.ep_tables += parts.ep_tables as u64;
        self.ep_stream += parts.ep_stream as u64;
        self.idx_tables += parts.idx_tables as u64;
        self.idx_stream += parts.idx_stream as u64;
        self.total += parts.total as u64;
        self.decode_secs += secs;
        self.textures += 1;
        self.verified = verified;
    }
}

fn texels_of(t: &CachedTexture) -> u64 {
    t.levels
        .iter()
        .map(|l| u64::from(l.width) * u64::from(l.height))
        .sum()
}

fn raw_of(t: &CachedTexture) -> u64 {
    t.levels.iter().map(|l| l.blocks.len() as u64).sum()
}

/// Measure every endpoint/index mode combination on a material without decode
/// verification (used to pick the tuned choice on the tune half).
fn measure_modes(m: &MaterialStream) -> Result<BTreeMap<ModeKey, (u64, u64, SizeParts)>> {
    let rows: Vec<Result<BTreeMap<ModeKey, (u64, u64, SizeParts)>>> = m
        .textures
        .par_iter()
        .map(|t| {
            let mut out = BTreeMap::new();
            let ep_modes = [
                EndpointMode::Value,
                EndpointMode::ResidualLeft,
                EndpointMode::ResidualMedian,
            ];
            let idx_modes = [IndexMode::Neighbor, IndexMode::NeighborPos];
            let eps: Vec<(EndpointMode, StreamPart)> = ep_modes
                .iter()
                .map(|&mode| Ok((mode, encode_endpoints(t, mode)?)))
                .collect::<Result<_>>()?;
            let idxs: Vec<(IndexMode, StreamPart)> = idx_modes
                .iter()
                .map(|&mode| Ok((mode, encode_indices(t, mode)?)))
                .collect::<Result<_>>()?;
            let header = 8 + 8 * t.levels.len();
            for &(ep_mode, ref ep) in &eps {
                for &(idx_mode, ref idx) in &idxs {
                    let parts = SizeParts {
                        header: header + 4,
                        ep_tables: ep.tables.len(),
                        ep_stream: ep.stream.len(),
                        idx_tables: idx.tables.len(),
                        idx_stream: idx.stream.len(),
                        total: header + 4 + ep.bytes() + idx.bytes(),
                    };
                    out.insert(
                        ModeKey {
                            ep: ep_mode,
                            idx: idx_mode,
                        },
                        (raw_of(t), texels_of(t), parts),
                    );
                }
            }
            Ok(out)
        })
        .collect();
    let mut totals: BTreeMap<ModeKey, (u64, u64, SizeParts)> = BTreeMap::new();
    for row in rows {
        for (k, (raw, texels, parts)) in row? {
            let e = totals.entry(k).or_insert((0, 0, SizeParts::default()));
            e.0 += raw;
            e.1 += texels;
            e.2.header += parts.header;
            e.2.ep_tables += parts.ep_tables;
            e.2.ep_stream += parts.ep_stream;
            e.2.idx_tables += parts.idx_tables;
            e.2.idx_stream += parts.idx_stream;
            e.2.total += parts.total;
        }
    }
    Ok(totals)
}

fn eval_chosen(m: &MaterialStream, cfg: Config) -> Result<(Aggregate, Vec<String>)> {
    let rows: Vec<Result<(Aggregate, String)>> = m
        .textures
        .par_iter()
        .map(|t| {
            let (bytes, parts) = encode_texture(t, cfg)?;
            let hash = sha256_hex(&bytes);
            let dims: Vec<(u32, u32)> = t.levels.iter().map(|l| (l.width, l.height)).collect();
            let restored = decode_texture(t.format, &dims, cfg, &bytes)?;
            let mut verified = true;
            for (a, b) in t.levels.iter().zip(&restored) {
                if a.blocks != *b {
                    verified = false;
                }
            }
            if !verified {
                bail!("context decode mismatch on {}", t.name);
            }
            let secs = decode_seconds(t.format, &dims, cfg, &bytes)?;
            let mut agg = Aggregate::default();
            agg.add(raw_of(t), texels_of(t), &parts, secs, verified);
            Ok((agg, format!("{hash}  {}\n", t.name)))
        })
        .collect();
    let mut out = Aggregate {
        verified: true,
        ..Aggregate::default()
    };
    let mut hashes = Vec::new();
    for row in rows {
        let (a, line) = row?;
        out.raw_bytes += a.raw_bytes;
        out.texels += a.texels;
        out.header += a.header;
        out.ep_tables += a.ep_tables;
        out.ep_stream += a.ep_stream;
        out.idx_tables += a.idx_tables;
        out.idx_stream += a.idx_stream;
        out.total += a.total;
        out.decode_secs += a.decode_secs;
        out.textures += a.textures;
        out.verified &= a.verified;
        hashes.push(line);
    }
    Ok((out, hashes))
}

fn load_materials(cache_dir: &Path) -> Result<Vec<MaterialStream>> {
    let index = cache_dir.join("index.txt");
    let text = std::fs::read_to_string(&index)
        .with_context(|| format!("reading {}", index.display()))?;
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let path = cache_dir.join(line);
        let m = crate::cache::read_cache(&path)
            .with_context(|| format!("cache {} missing or corrupt", path.display()))?;
        out.push(m);
    }
    Ok(out)
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
}

pub fn cmd_context(args: &[String]) -> Result<()> {
    let cache_dir = PathBuf::from(
        arg(args, "--cache").unwrap_or_else(|| "target/lossless-exp/streams".into()),
    );
    let out_dir = PathBuf::from(
        arg(args, "--out").unwrap_or_else(|| "target/lossless-exp/out".into()),
    );
    let force = args.iter().any(|a| a == "--force");
    let index = cache_dir.join("index.txt");
    let text = std::fs::read_to_string(&index)?;
    let paths: Vec<PathBuf> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| cache_dir.join(l))
        .collect();
    let fp = format!("{}:{}:{}", VERSION, "context", inputs_fingerprint(&paths));
    let out_path = out_dir.join("context.tsv");
    if !force {
        if let (Ok(fp_in), Ok(want)) = (
            std::fs::read_to_string(out_path.with_extension("tsv.input")),
            std::fs::read_to_string(out_path.with_extension("tsv.sha256")),
        ) {
            if fp_in.trim() == fp {
                if let Ok(bytes) = std::fs::read(&out_path) {
                    if crate::cache::sha256_hex(&bytes) == want.trim() {
                        eprintln!("context: reused");
                        return Ok(());
                    }
                }
            }
        }
    }
    let materials = load_materials(&cache_dir)?;
    let mut lines = String::from(
        "stage\tsplit\tconfig\theader\tep_tables\tep_stream\tidx_tables\tidx_stream\ttotal_bytes\traw_bytes\ttexels\tbits_per_texel\tdecode_secs\tdecode_MBps\tverified\n",
    );

    // Phase 1: tune all mode combinations on the tune half.
    let mut tune_totals: BTreeMap<ModeKey, Aggregate> = BTreeMap::new();
    for m in &materials {
        if m.split != "tune" {
            continue;
        }
        let modes = measure_modes(m)?;
        for (key, (raw, texels, parts)) in modes {
            let agg = tune_totals.entry(key).or_default();
            agg.add(raw, texels, &parts, 0.0, false);
        }
        eprintln!("context tune modes: {}", m.name);
    }
    for (key, agg) in &tune_totals {
        lines.push_str(&format!(
            "tune-modes\ttune\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t0.000000\t0.00\tfalse\n",
            key.label(),
            agg.header,
            agg.ep_tables,
            agg.ep_stream,
            agg.idx_tables,
            agg.idx_stream,
            agg.total,
            agg.raw_bytes,
            agg.texels,
            agg.total as f64 * 8.0 / agg.texels.max(1) as f64
        ));
    }
    let chosen_key = tune_totals
        .iter()
        .min_by_key(|(_, a)| a.total)
        .map(|(k, _)| *k)
        .context("no tune data; run dump with corpus")?;
    let cfg = Config {
        ep: chosen_key.ep,
        idx: chosen_key.idx,
    };
    eprintln!("context: tuned choice {}", chosen_key.label());

    // Phase 2: final measurements on all splits with the tuned choice.
    let mut all_hashes: Vec<String> = Vec::new();
    let mut split_totals: BTreeMap<String, Aggregate> = BTreeMap::new();
    for m in &materials {
        let (agg, hashes) = eval_chosen(m, cfg)?;
        all_hashes.extend(hashes);
        let e = split_totals.entry(m.split.clone()).or_insert_with(|| Aggregate {
            verified: true,
            ..Aggregate::default()
        });
        e.raw_bytes += agg.raw_bytes;
        e.texels += agg.texels;
        e.header += agg.header;
        e.ep_tables += agg.ep_tables;
        e.ep_stream += agg.ep_stream;
        e.idx_tables += agg.idx_tables;
        e.idx_stream += agg.idx_stream;
        e.total += agg.total;
        e.decode_secs += agg.decode_secs;
        e.textures += agg.textures;
        e.verified &= agg.verified;
        eprintln!(
            "context chosen: {} ({}) {} B verified={}",
            m.name, m.split, agg.total, agg.verified
        );
    }
    for (split, agg) in &split_totals {
        let mbps = if agg.decode_secs > 0.0 {
            agg.raw_bytes as f64 / 1e6 / agg.decode_secs
        } else {
            0.0
        };
        lines.push_str(&format!(
            "chosen\t{split}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.6}\t{:.2}\t{}\n",
            chosen_key.label(),
            agg.header,
            agg.ep_tables,
            agg.ep_stream,
            agg.idx_tables,
            agg.idx_stream,
            agg.total,
            agg.raw_bytes,
            agg.texels,
            agg.total as f64 * 8.0 / agg.texels.max(1) as f64,
            agg.decode_secs,
            mbps,
            agg.verified
        ));
    }
    output(&out_path, &fp, force, || Ok(lines.clone().into_bytes()))?;
    all_hashes.sort();
    let hash_text: String = all_hashes.concat();
    output(&out_dir.join("context.hashes"), &fp, force, || {
        Ok(hash_text.clone().into_bytes())
    })?;
    eprintln!("context: wrote {}", out_path.display());
    Ok(())
}

/// Deterministic byte hash helper used by tests.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ntc_lossless::Level;

    fn synthetic(format: Format) -> CachedTexture {
        let mut seed = 0x9e37_79b9u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let mut levels = Vec::new();
        for (w, h) in [(16u32, 16u32), (8, 8)] {
            let n = w.div_ceil(4) as usize * h.div_ceil(4) as usize;
            let mut blocks = vec![0u8; n * 8];
            for b in 0..n {
                for k in 0..8 {
                    blocks[b * 8 + k] = next();
                }
            }
            levels.push(Level {
                width: w,
                height: h,
                blocks,
            });
        }
        CachedTexture {
            name: "test".into(),
            channel: "base".into(),
            format,
            levels,
        }
    }

    #[test]
    fn context_codec_roundtrips_and_is_deterministic() {
        for format in [Format::Bc1, Format::Bc4] {
            let t = synthetic(format);
            let dims: Vec<(u32, u32)> = t.levels.iter().map(|l| (l.width, l.height)).collect();
            for ep in [
                EndpointMode::Value,
                EndpointMode::ResidualLeft,
                EndpointMode::ResidualMedian,
            ] {
                for idx in [IndexMode::Neighbor, IndexMode::NeighborPos] {
                    let cfg = Config { ep, idx };
                    let (a, parts_a) = encode_texture(&t, cfg).unwrap();
                    let (b, parts_b) = encode_texture(&t, cfg).unwrap();
                    assert_eq!(a, b, "encode must be byte-identical on rerun");
                    assert_eq!(parts_a.total, parts_b.total);
                    assert_eq!(a.len(), parts_a.total);
                    assert_eq!(
                        parts_a.header
                            + parts_a.ep_tables
                            + parts_a.ep_stream
                            + parts_a.idx_tables
                            + parts_a.idx_stream,
                        parts_a.total
                    );
                    let decoded = decode_texture(format, &dims, cfg, &a).unwrap();
                    for (orig, got) in t.levels.iter().zip(&decoded) {
                        assert_eq!(orig.blocks, *got);
                    }
                }
            }
        }
    }
}
