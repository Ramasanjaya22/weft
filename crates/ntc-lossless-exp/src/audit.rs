//! Entropy audit of the raw BC1/BC4 block fields.

use std::collections::BTreeMap;

use anyhow::Result;
use ntc_lossless::Format;

use crate::source::MaterialStream;

#[derive(Default, Clone)]
struct FieldHist {
    /// Order-0 histogram over the field's symbol alphabet.
    order0: Vec<u64>,
    /// Conditional histogram: `contexts * symbols`, context is 4-bit left
    /// value times 4-bit top value (256 contexts).
    cond: Vec<u32>,
    max: u32,
}

impl FieldHist {
    fn new(max: u32) -> Self {
        let symbols = (max + 1) as usize;
        Self {
            order0: vec![0; symbols],
            cond: vec![0; 256 * symbols],
            max,
        }
    }
    fn add(&mut self, value: u32, left: u32, top: u32) {
        self.order0[value as usize] += 1;
        let ql = quantize(left, self.max);
        let qt = quantize(top, self.max);
        let ctx = (ql * 16 + qt) as usize;
        let at = ctx * (self.max as usize + 1) + value as usize;
        self.cond[at] = self.cond[at].saturating_add(1);
    }
}

fn quantize(v: u32, max: u32) -> u32 {
    ((v * 16) / (max + 1)).min(15)
}

#[derive(Default, Clone)]
struct MipAudit {
    blocks: u64,
    endpoints: BTreeMap<String, FieldHist>,
    /// per format: order-0 symbol counts and neighbor-context counts
    index_symbols: BTreeMap<u8, Vec<u64>>,
    index_cond: BTreeMap<u8, Vec<u64>>,
    index_bytes: BTreeMap<u8, Vec<u64>>,
    mode: BTreeMap<u8, [u64; 2]>,
    blocks_by_format: BTreeMap<u8, u64>,
}

#[derive(Default)]
struct SplitAudit {
    mips: BTreeMap<u32, MipAudit>,
}

#[derive(Default)]
pub struct Audit {
    splits: BTreeMap<String, SplitAudit>,
}

fn endpoint_fields(format: Format) -> Vec<(&'static str, u32)> {
    match format {
        Format::Bc1 => vec![
            ("e0.r", 31),
            ("e0.g", 63),
            ("e0.b", 31),
            ("e1.r", 31),
            ("e1.g", 63),
            ("e1.b", 31),
        ],
        Format::Bc4 => vec![("e0", 255), ("e1", 255)],
    }
}

impl Audit {
    pub fn add_material(&mut self, m: &MaterialStream) -> Result<()> {
        let split = self.splits.entry(m.split.clone()).or_default();
        for texture in &m.textures {
            let format = texture.format;
            let fields = endpoint_fields(format);
            let k = 1usize << format.index_bits();
            let split_bytes = format.endpoint_bytes();
            for (mip, level) in texture.levels.iter().enumerate() {
                let mip = mip as u32;
                let entry = split.mips.entry(mip).or_default();
                let wide = level.blocks_wide();
                let blocks = level.blocks.as_chunks::<8>().0;
                entry.blocks += blocks.len() as u64;
                *entry.blocks_by_format.entry(format as u8).or_default() += blocks.len() as u64;
                for (name, max) in &fields {
                    entry
                        .endpoints
                        .entry((*name).to_string())
                        .or_insert_with(|| FieldHist::new(*max));
                }
                let idx_order = entry
                    .index_symbols
                    .entry(format as u8)
                    .or_insert_with(|| vec![0; k]);
                let idx_cond = entry
                    .index_cond
                    .entry(format as u8)
                    .or_insert_with(|| vec![0; k * k * k]);
                let idx_bytes = entry
                    .index_bytes
                    .entry(format as u8)
                    .or_insert_with(|| vec![0; 256]);
                let mode = entry.mode.entry(format as u8).or_insert([0; 2]);
                for (b, block) in blocks.iter().enumerate() {
                    let x = b % wide;
                    let y = b / wide;
                    let left_block = if x > 0 { Some(&blocks[b - 1]) } else { None };
                    let top_block = if y > 0 { Some(&blocks[b - wide]) } else { None };
                    let ends = format.endpoints(block);
                    let left_ends = left_block.map(|l| format.endpoints(l));
                    let top_ends = top_block.map(|l| format.endpoints(l));
                    match format {
                        Format::Bc1 => {
                            for e in 0..2 {
                                for c in 0..3 {
                                    let name = format!("e{e}.{}", ["r", "g", "b"][c]);
                                    let hist = entry.endpoints.get_mut(&name).expect("hist");
                                    let l = left_ends.map(|v| v[e][c]).unwrap_or(0);
                                    let t = top_ends.map(|v| v[e][c]).unwrap_or(0);
                                    hist.add(ends[e][c], l, t);
                                }
                            }
                            let a = ((ends[0][0] << 11) | (ends[0][1] << 5) | ends[0][2]) as u32;
                            let c = ((ends[1][0] << 11) | (ends[1][1] << 5) | ends[1][2]) as u32;
                            mode[(a > c) as usize] += 1;
                        }
                        Format::Bc4 => {
                            for e in 0..2 {
                                let name = if e == 0 { "e0" } else { "e1" };
                                let hist = entry.endpoints.get_mut(name).expect("hist");
                                let l = left_ends.map(|v| v[e][0]).unwrap_or(0);
                                let t = top_ends.map(|v| v[e][0]).unwrap_or(0);
                                hist.add(ends[e][0], l, t);
                            }
                            mode[(ends[0][0] > ends[1][0]) as usize] += 1;
                        }
                    }
                    for i in 0..16 {
                        let v = format.index(block, i) as u64;
                        idx_order[v as usize] += 1;
                        let li = left_block.map(|l| format.index(l, i)).unwrap_or(0);
                        let ti = top_block.map(|l| format.index(l, i)).unwrap_or(0);
                        let ctx = li * k + ti;
                        idx_cond[ctx * k + v as usize] += 1;
                    }
                    for &byte in &block[split_bytes..] {
                        idx_bytes[byte as usize] += 1;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn to_tsv(&self) -> String {
        let mut out = String::from(
            "split\tformat\tmip\tfield\tsymbols\torder0_bps\torder0_bits\tcond_bps\tcond_bits\traw_bits\n",
        );
        for (split, sa) in &self.splits {
            for (mip, m) in &sa.mips {
                let _ = m.blocks;
                for (name, h) in &m.endpoints {
                    let symbols: u64 = h.order0.iter().sum();
                    let h0 = entropy(&h.order0);
                    let hc = cond_entropy(&h.cond, 256, h.max as usize + 1);
                    let fmt = if name.starts_with("e0.") || name.starts_with("e1.") {
                        "bc1"
                    } else {
                        "bc4"
                    };
                    let fmt_id = if fmt == "bc1" { 0u8 } else { 1u8 };
                    let fmt_blocks = m.blocks_by_format.get(&fmt_id).copied().unwrap_or(0) as f64;
                    let raw_per = if fmt == "bc1" {
                        if name.ends_with('g') {
                            6.0
                        } else {
                            5.0
                        }
                    } else {
                        8.0
                    };
                    out.push_str(&format!(
                        "{split}\t{fmt}\t{mip}\t{name}\t{symbols}\t{h0:.6}\t{:.1}\t{hc:.6}\t{:.1}\t{:.1}\n",
                        h0 * symbols as f64,
                        hc * symbols as f64,
                        raw_per * fmt_blocks
                    ));
                }
                for (fmt_id, counts) in &m.index_symbols {
                    let fmt = if *fmt_id == 0 { "bc1" } else { "bc4" };
                    let k = counts.len();
                    let symbols: u64 = counts.iter().sum();
                    let h0 = entropy(counts);
                    let cond = &m.index_cond[fmt_id];
                    let hc = cond_entropy_u64(cond, k * k, k);
                    let raw_per = if fmt == "bc1" { 2.0 } else { 3.0 };
                    out.push_str(&format!(
                        "{split}\t{fmt}\t{mip}\tindices\t{symbols}\t{h0:.6}\t{:.1}\t{hc:.6}\t{:.1}\t{:.1}\n",
                        h0 * symbols as f64,
                        hc * symbols as f64,
                        raw_per * symbols as f64
                    ));
                    let bytes = &m.index_bytes[fmt_id];
                    let byte_symbols: u64 = bytes.iter().sum();
                    let hb = entropy(bytes);
                    out.push_str(&format!(
                        "{split}\t{fmt}\t{mip}\tindex_bytes\t{byte_symbols}\t{hb:.6}\t{:.1}\t\t\t{:.1}\n",
                        hb * byte_symbols as f64,
                        byte_symbols as f64 * 8.0
                    ));
                }
                for (fmt_id, counts) in &m.mode {
                    let fmt = if *fmt_id == 0 { "bc1" } else { "bc4" };
                    let symbols: u64 = counts.iter().sum();
                    let c = counts.map(|v| v as u64);
                    let h0 = entropy(&c);
                    out.push_str(&format!(
                        "{split}\t{fmt}\t{mip}\tmode\t{symbols}\t{h0:.6}\t{:.1}\t0.000000\t0.0\t0.0\n",
                        h0 * symbols as f64
                    ));
                }
            }
        }
        out
    }

    /// Compact summary used in the markdown report: per split and format,
    /// summed over all mips, plus mip 0.
    pub fn summary_rows(&self) -> Vec<SummaryRow> {
        let mut rows = Vec::new();
        for (split, sa) in &self.splits {
            for fmt in [Format::Bc1, Format::Bc4] {
                let fmt_name = if fmt == Format::Bc1 { "bc1" } else { "bc4" };
                for (label, only_mip0) in [("mip0", true), ("all", false)] {
                    let mut order0_bits = 0.0;
                    let mut cond_bits = 0.0;
                    let mut raw_bits = 0.0;
                    let mut mode_bits = 0.0;
                    let mut index_o0 = 0.0;
                    let mut index_cond = 0.0;
                    let mut index_raw = 0.0;
                    let mut index_byte_o0 = 0.0;
                    let mut endpoint_o0 = 0.0;
                    let mut endpoint_cond = 0.0;
                    let mut endpoint_raw = 0.0;
                    let mut blocks = 0u64;
                    let mut symbols = 0u64;
                    for (mip, m) in &sa.mips {
                        if only_mip0 && *mip != 0 {
                            continue;
                        }
                        blocks += m.blocks_by_format.get(&(fmt as u8)).copied().unwrap_or(0);
                        for (name, h) in &m.endpoints {
                            if !field_belongs(name, fmt) {
                                continue;
                            }
                            let sym: u64 = h.order0.iter().sum();
                            symbols += sym;
                            let h0 = entropy(&h.order0);
                            let hc = cond_entropy(&h.cond, 256, h.max as usize + 1);
                            endpoint_o0 += h0 * sym as f64;
                            endpoint_cond += hc * sym as f64;
                            let raw_per = if fmt == Format::Bc1 {
                                if name.ends_with('g') {
                                    6.0
                                } else {
                                    5.0
                                }
                            } else {
                                8.0
                            };
                            endpoint_raw += raw_per * sym as f64;
                        }
                        if let Some(counts) = m.index_symbols.get(&(fmt as u8)) {
                            let k = counts.len();
                            let sym: u64 = counts.iter().sum();
                            let h0 = entropy(counts);
                            let hc = cond_entropy_u64(&m.index_cond[&(fmt as u8)], k * k, k);
                            index_o0 += h0 * sym as f64;
                            index_cond += hc * sym as f64;
                            let raw_per = if fmt == Format::Bc1 { 2.0 } else { 3.0 };
                            index_raw += raw_per * sym as f64;
                            let bytes = &m.index_bytes[&(fmt as u8)];
                            index_byte_o0 += entropy(bytes) * bytes.iter().sum::<u64>() as f64;
                        }
                        if let Some(c) = m.mode.get(&(fmt as u8)) {
                            let cc = c.map(|v| v as u64);
                            mode_bits += entropy(&cc) * cc.iter().sum::<u64>() as f64;
                        }
                        let _ = (order0_bits, cond_bits, raw_bits);
                    }
                    let _ = (&mut order0_bits, &mut cond_bits, &mut raw_bits);
                    order0_bits = endpoint_o0 + index_o0;
                    cond_bits = endpoint_cond + index_cond;
                    raw_bits = endpoint_raw + index_raw;
                    let _ = (&mut mode_bits, &mut index_byte_o0);
                    rows.push(SummaryRow {
                        split: split.clone(),
                        format: fmt_name.to_string(),
                        scope: label.to_string(),
                        blocks,
                        symbols,
                        endpoint_raw_bits: endpoint_raw,
                        endpoint_order0_bits: endpoint_o0,
                        endpoint_cond_bits: endpoint_cond,
                        index_raw_bits: index_raw,
                        index_order0_bits: index_o0,
                        index_cond_bits: index_cond,
                        mode_order0_bits: mode_bits,
                        index_byte_order0_bits: index_byte_o0,
                        order0_bits,
                        cond_bits,
                        raw_bits,
                    });
                }
            }
        }
        rows
    }
}

fn field_belongs(name: &str, fmt: Format) -> bool {
    match fmt {
        Format::Bc1 => name.starts_with("e0.") || name.starts_with("e1."),
        Format::Bc4 => name == "e0" || name == "e1",
    }
}

pub struct SummaryRow {
    pub split: String,
    pub format: String,
    pub scope: String,
    pub blocks: u64,
    pub symbols: u64,
    pub endpoint_raw_bits: f64,
    pub endpoint_order0_bits: f64,
    pub endpoint_cond_bits: f64,
    pub index_raw_bits: f64,
    pub index_order0_bits: f64,
    pub index_cond_bits: f64,
    pub mode_order0_bits: f64,
    pub index_byte_order0_bits: f64,
    pub order0_bits: f64,
    pub cond_bits: f64,
    pub raw_bits: f64,
}

fn entropy(counts: &[u64]) -> f64 {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let n = total as f64;
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            -p * p.log2()
        })
        .sum()
}

fn cond_entropy(cond: &[u32], contexts: usize, symbols: usize) -> f64 {
    let mut total = 0u64;
    let mut acc = 0.0;
    for ctx in 0..contexts {
        let row = &cond[ctx * symbols..(ctx + 1) * symbols];
        let n: u64 = row.iter().map(|&v| v as u64).sum();
        if n == 0 {
            continue;
        }
        total += n;
        let mut h = 0.0;
        for &c in row {
            if c > 0 {
                let p = c as f64 / n as f64;
                h -= p * p.log2();
            }
        }
        acc += n as f64 * h;
    }
    if total == 0 {
        0.0
    } else {
        acc / total as f64
    }
}

fn cond_entropy_u64(cond: &[u64], contexts: usize, symbols: usize) -> f64 {
    let mut total = 0u64;
    let mut acc = 0.0;
    for ctx in 0..contexts {
        let row = &cond[ctx * symbols..(ctx + 1) * symbols];
        let n: u64 = row.iter().sum();
        if n == 0 {
            continue;
        }
        total += n;
        let mut h = 0.0;
        for &c in row {
            if c > 0 {
                let p = c as f64 / n as f64;
                h -= p * p.log2();
            }
        }
        acc += n as f64 * h;
    }
    if total == 0 {
        0.0
    } else {
        acc / total as f64
    }
}

/// Render the markdown entropy tables from the TSV data.
pub fn markdown(audit: &Audit) -> String {
    let mut out = String::new();
    out.push_str("## Entropy audit (raw BC block fields)\n\n");
    out.push_str(
        "Bits are summed over all blocks of the split; bps is bits per symbol. \
         Endpoint conditional context is the 4-bit quantised left and top neighbour \
         values (256 contexts). Index conditional context is the left and top neighbour \
         block's index at the same texel position. Mode is implied by endpoints.\n\n",
    );
    out.push_str("| split | format | scope | blocks | raw bits | endpoint raw | endpoint H0 | endpoint Hctx | index raw | index H0 | index Hctx | mode H0 | H0 total | Hctx total |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in audit.summary_rows() {
        out.push_str(&format!(
            "| {} | {} | {} | {} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} |\n",
            r.split, r.format, r.scope, r.blocks, r.raw_bits, r.endpoint_raw_bits,
            r.endpoint_order0_bits, r.endpoint_cond_bits, r.index_raw_bits,
            r.index_order0_bits, r.index_cond_bits, r.mode_order0_bits,
            r.order0_bits, r.cond_bits
        ));
    }
    out.push_str("\n### Per-field bits per symbol and bits (mip 0)\n\n");
    out.push_str("| split | format | field | symbols | H0 bps | H0 bits | Hctx bps | Hctx bits | raw bits |\n|---|---|---|---:|---:|---:|---:|---:|---:|\n");
    for line in audit.to_tsv().lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 10 || f[2] != "0" || f[3] == "index_bytes" {
            continue;
        }
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            f[0], f[1], f[3], f[4], f[5], f[6], f[7], f[8], f[9]
        ));
    }
    out
}
