//! Empirical conditional entropies of BC endpoints, to see where the context
//! model can still win. Pure measurement: no coder, no stream.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use ntc_lossless::Format;

use crate::cache::write_atomic;
use crate::cm::channel_id;
use crate::source::{CachedTexture, MaterialStream};

/// `4096 * 2^(-i/64)`, the geometric palette weight of a distance bucket.
pub fn geo_weight(i: usize) -> u64 {
    static GEO: std::sync::LazyLock<Vec<u64>> = std::sync::LazyLock::new(|| {
        let mut step = 0.5f64;
        for _ in 0..12 {
            step = step.sqrt();
        }
        let mut v = f64::from(1u32 << 12);
        let mut out = Vec::with_capacity(1024);
        for _ in 0..1024 {
            out.push((v.round() as u64).max(1));
            for _ in 0..64 {
                v *= step;
            }
        }
        out
    });
    GEO[i.min(1023)]
}

fn entropy(counts: &HashMap<(u32, u32), u32>) -> f64 {
    let mut total: HashMap<u32, u32> = HashMap::new();
    for ((ctx, _), &n) in counts {
        *total.entry(*ctx).or_default() += n;
    }
    let mut bits = 0.0;
    for ((ctx, _), &n) in counts {
        let t = f64::from(total[ctx]);
        bits -= f64::from(n) * (f64::from(n) / t).log2();
    }
    bits
}

fn levels_of(t: &CachedTexture) -> Vec<(usize, usize, usize, usize)> {
    let mut out = Vec::new();
    for (i, l) in t.levels.iter().enumerate() {
        out.push((l.blocks_wide(), l.blocks_high(), l.blocks.len() / 8, i));
    }
    out
}

/// One channel's endpoint statistics.
#[derive(Default)]
struct Acc {
    blocks: u64,
    h0: (f64, f64),
    hne: (f64, f64),
    hpred: (f64, f64),
    hres: (f64, f64),
    counts: [HashMap<(u32, u32), u32>; 4],
    /// Index statistics: order-0, neighbour, neighbour+position, geometric.
    idx_counts: [HashMap<(u32, u32), u32>; 3],
    idx_geo_bits: f64,
    texels: u64,
}

impl Acc {
    fn finish(&mut self) {
        self.h0 = (entropy(&self.counts[0]), 0.0);
        self.hne = (entropy(&self.counts[1]), 0.0);
        self.hpred = (entropy(&self.counts[2]), 0.0);
        self.hres = (entropy(&self.counts[3]), 0.0);
    }

    fn finish_idx(&mut self) -> (f64, f64, f64, f64) {
        let h0 = entropy(&self.idx_counts[0]);
        let hne = entropy(&self.idx_counts[1]);
        let hpos = entropy(&self.idx_counts[2]);
        (h0, hne, hpos, self.idx_geo_bits)
    }
}

fn add_texture(t: &CachedTexture, acc: &mut Acc) {
    let fmt = t.format;
    let ncomp = fmt.channels();
    let maxs: Vec<u32> = match fmt {
        Format::Bc1 => vec![31, 63, 31],
        Format::Bc4 => vec![255],
    };
    let levels = levels_of(t);
    for (bw, bh, _count, li) in levels {
        let blocks = &t.levels[li].blocks;
        let block_at = |bx: usize, by: usize| -> Option<[u8; 8]> {
            if bx >= bw || by >= bh {
                return None;
            }
            let at = (by * bw + bx) * 8;
            blocks.get(at..at + 8).map(|s| s.try_into().unwrap())
        };
        for by in 0..bh {
            for bx in 0..bw {
                let Some(block) = block_at(bx, by) else {
                    continue;
                };
                let ends = fmt.endpoints(&block);
                let left = if bx > 0 { block_at(bx - 1, by) } else { None };
                let top = if by > 0 { block_at(bx, by - 1) } else { None };
                let tl = if bx > 0 && by > 0 {
                    block_at(bx - 1, by - 1)
                } else {
                    None
                };
                let le = left.map(|b| fmt.endpoints(&b));
                let te = top.map(|b| fmt.endpoints(&b));
                let xte = tl.map(|b| fmt.endpoints(&b));
                acc.blocks += 1;
                // Index statistics for this block.
                {
                    let k = fmt.index_bits() as usize;
                    let n = 1usize << k;
                    let scale = fmt.scale();
                    let palette = fmt.palette(ends);
                    let mut pal8 = [[0i32; 3]; 8];
                    for (i, entry) in palette.iter().enumerate().take(n) {
                        for c in 0..ncomp {
                            pal8[i][c] = ((entry.color[c] * 256) / scale) as i32;
                        }
                    }
                    let left_t = left.map(|b| {
                        let p = fmt.palette(fmt.endpoints(&b));
                        (0..n)
                            .map(|i| {
                                let mut v = [0i32; 3];
                                for c in 0..ncomp {
                                    v[c] = ((p[i].color[c] * 256) / scale) as i32;
                                }
                                v
                            })
                            .collect::<Vec<_>>()
                    });
                    let top_t = top.map(|b| {
                        let p = fmt.palette(fmt.endpoints(&b));
                        (0..n)
                            .map(|i| {
                                let mut v = [0i32; 3];
                                for c in 0..ncomp {
                                    v[c] = ((p[i].color[c] * 256) / scale) as i32;
                                }
                                v
                            })
                            .collect::<Vec<_>>()
                    });
                    let mut cur = [[0i32; 3]; 16];
                    for t in 0..16 {
                        let tx = t & 3;
                        let ty = t >> 2;
                        let lidx = if tx > 0 {
                            fmt.index(&block, t - 1)
                        } else {
                            left.map(|b| fmt.index(&b, ty * 4 + 3)).unwrap_or(0)
                        };
                        let tidx = if ty > 0 {
                            fmt.index(&block, t - 4)
                        } else {
                            top.map(|b| fmt.index(&b, 12 + tx)).unwrap_or(0)
                        };
                        let idx = fmt.index(&block, t);
                        let nv = n as u32;
                        *acc.idx_counts[0].entry((0, idx as u32)).or_default() += 1;
                        *acc.idx_counts[1]
                            .entry(((lidx as u32) * nv + tidx as u32, idx as u32))
                            .or_default() += 1;
                        *acc.idx_counts[2]
                            .entry((
                                ((lidx as u32) * nv + tidx as u32) * 16 + t as u32,
                                idx as u32,
                            ))
                            .or_default() += 1;
                        // Geometrically weighted cost of this index.
                        let lv = if tx > 0 {
                            cur[t - 1]
                        } else {
                            left_t.as_ref().map(|p| p[lidx]).unwrap_or([0; 3])
                        };
                        let tv = if ty > 0 {
                            cur[t - 4]
                        } else {
                            top_t.as_ref().map(|p| p[tidx]).unwrap_or([0; 3])
                        };
                        let tlv = if tx > 0 && ty > 0 {
                            cur[t - 5]
                        } else if tx > 0 {
                            top_t
                                .as_ref()
                                .map(|p| p[tidx.saturating_sub(1)])
                                .unwrap_or(tv)
                        } else if ty > 0 {
                            left_t.as_ref().map(|p| p[lidx]).unwrap_or(lv)
                        } else {
                            lv
                        };
                        let mut guess = [0i32; 3];
                        for c in 0..ncomp {
                            guess[c] = (lv[c] + tv[c] - tlv[c]).clamp(0, 255 * 256);
                        }
                        let mut w = [1u64; 8];
                        for i in 0..n {
                            let mut d: u64 = 0;
                            for c in 0..ncomp {
                                let diff = i64::from(pal8[i][c]) - i64::from(guess[c]);
                                d += (diff * diff) as u64;
                            }
                            let slot = ((d >> 16).min(1023)) as usize;
                            w[i] = crate::cm_audit::geo_weight(slot);
                        }
                        let total: u64 = w[..n].iter().sum();
                        acc.idx_geo_bits -= (w[idx] as f64 / total as f64).log2();
                        acc.texels += 1;
                        cur[t] = pal8[idx];
                    }
                }
                for e in 0..2 {
                    for comp in 0..ncomp {
                        let max = maxs[comp];
                        let v = ends[e][comp];
                        let l = le.map(|x| x[e][comp]);
                        let t = te.map(|x| x[e][comp]);
                        let x = xte.map(|v| v[e][comp]);
                        let q4 = |v: u32| ((v * 4) / (max + 1)).min(3);
                        let act = match (l, t) {
                            (Some(a), Some(b)) => {
                                let d = (i64::from(a) - i64::from(b)).unsigned_abs()
                                    + x.map(|xv| (i64::from(b) - i64::from(xv)).unsigned_abs())
                                        .unwrap_or(0);
                                ((d * 8) / (u64::from(max) + 1)).min(7) as u32
                            }
                            _ => 0,
                        };
                        let pred = if e == 1 {
                            let base = match (le, te) {
                                (Some(lv), _) => {
                                    i64::from(ends[0][comp])
                                        + (i64::from(lv[1][comp]) - i64::from(lv[0][comp]))
                                }
                                (None, Some(tv)) => {
                                    i64::from(ends[0][comp])
                                        + (i64::from(tv[1][comp]) - i64::from(tv[0][comp]))
                                }
                                _ => i64::from(ends[0][comp]),
                            };
                            base.clamp(0, i64::from(max)) as u32
                        } else {
                            match (l, t, x) {
                                (Some(lv), Some(tv), Some(xv)) => (i64::from(lv) + i64::from(tv)
                                    - i64::from(xv))
                                .clamp(0, i64::from(max))
                                    as u32,
                                (Some(lv), Some(tv), None) => {
                                    ((i64::from(lv) + i64::from(tv)) / 2) as u32
                                }
                                (Some(lv), None, _) => lv,
                                (None, Some(tv), _) => tv,
                                _ => max / 2,
                            }
                        };
                        let side = (e * ncomp + comp) as u32;
                        let c0 = side;
                        let c1 = (side << 12) | (q4(l.unwrap_or(0)) << 2) | q4(t.unwrap_or(0));
                        let c2 = (side << 12) | (q4(pred) << 4) | act;
                        let d = i64::from(v) - i64::from(pred);
                        let q = if d >= 0 {
                            (2 * d) as u32
                        } else {
                            (-2 * d - 1) as u32
                        };
                        let c3 = (side << 12) | (q4(l.unwrap_or(0)) << 2) | q4(t.unwrap_or(0));
                        *acc.counts[0].entry((c0, v)).or_default() += 1;
                        *acc.counts[1].entry((c1, v)).or_default() += 1;
                        *acc.counts[2].entry((c2, v)).or_default() += 1;
                        *acc.counts[3].entry((c3, q)).or_default() += 1;
                    }
                }
            }
        }
    }
}

pub fn cmd_cm_audit(args: &[String], cache_dir: &Path, out_dir: &Path) -> Result<()> {
    let only = args
        .windows(2)
        .find(|w| w[0] == "--only")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "all".into());
    let limit: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--limit")
        .map(|w| w[1].parse().ok())
        .flatten();
    let paths = crate::cache_paths(cache_dir)?;
    let mut materials: Vec<MaterialStream> = Vec::new();
    for p in &paths {
        let m = crate::cache::read_cache(p)
            .with_context(|| format!("cache {} is missing", p.display()))?;
        if only != "all" && m.split != only {
            continue;
        }
        materials.push(m);
    }
    if let Some(n) = limit {
        materials.truncate(n);
    }

    let mut per_channel: HashMap<(String, String), Acc> = HashMap::new();
    for m in &materials {
        for t in &m.textures {
            let key = (m.split.clone(), t.channel.clone());
            let acc = per_channel.entry(key).or_default();
            add_texture(t, acc);
        }
    }
    let mut rows: Vec<_> = per_channel.into_iter().collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let mut tsv = String::from(
        "split\tchannel\tblocks\ttexels\tep_H0\tep_Hne\tep_Hpred\tep_Hres\tidx_H0\tidx_Hne\tidx_Hpos\tidx_geo\tep_bits_per_block\tidx_bits_per_block\n",
    );
    for ((split, channel), mut acc) in rows {
        acc.finish();
        let (i0, ine, ipos, igeo) = acc.finish_idx();
        let b = acc.blocks.max(1) as f64;
        tsv.push_str(&format!(
            "{split}\t{channel}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.1}\t{:.1}\n",
            acc.blocks,
            acc.texels,
            acc.h0.0 / b,
            acc.hne.0 / b,
            acc.hpred.0 / b,
            acc.hres.0 / b,
            i0 / b,
            ine / b,
            ipos / b,
            igeo / b,
            acc.h0.0 / b,
            igeo / b,
        ));
    }
    std::fs::create_dir_all(out_dir)?;
    write_atomic(&out_dir.join("cm-audit.tsv"), tsv.as_bytes())?;
    print!("{tsv}");
    let _ = channel_id("x");
    Ok(())
}
