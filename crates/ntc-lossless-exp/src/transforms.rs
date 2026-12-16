//! Cheap reversible transforms on BC block streams.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::{bail, Result};
use ntc_lossless::{Format, Level};

use crate::source::CachedTexture;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EndpointDelta {
    None,
    Left,
    Top,
    Median,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockOrder {
    Raster,
    Morton,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexLayout {
    Packed,
    BitPlaneConcat,
    BitPlaneSplit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Transform {
    pub delta: EndpointDelta,
    pub order: BlockOrder,
    pub index: IndexLayout,
}

impl Transform {
    pub const BASELINE: Self = Self {
        delta: EndpointDelta::None,
        order: BlockOrder::Raster,
        index: IndexLayout::Packed,
    };
    pub fn label(self) -> String {
        format!(
            "delta={:?},order={:?},index={:?}",
            self.delta, self.order, self.index
        )
    }
}

fn morton(x: u32, y: u32) -> u64 {
    let mut k = 0u64;
    for i in 0..16 {
        k |= u64::from((x >> i) & 1) << (2 * i);
        k |= u64::from((y >> i) & 1) << (2 * i + 1);
    }
    k
}

type OrderCache = Mutex<HashMap<(u32, u32, BlockOrder), Arc<Vec<u32>>>>;

fn order_for(w: usize, h: usize, order: BlockOrder) -> Arc<Vec<u32>> {
    static CACHE: LazyLock<OrderCache> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let cache = &*CACHE;
    let key = (w as u32, h as u32, order);
    if let Some(v) = cache.lock().unwrap().get(&key) {
        return Arc::clone(v);
    }
    let n = w * h;
    let mut v: Vec<u32> = (0..n as u32).collect();
    if order == BlockOrder::Morton {
        v.sort_by_key(|&b| morton((b as usize % w) as u32, (b as usize / w) as u32));
    }
    let arc = Arc::new(v);
    cache.lock().unwrap().insert(key, Arc::clone(&arc));
    arc
}

fn predict_value(
    format: Format,
    blocks: &[u8],
    wb: usize,
    x: usize,
    y: usize,
    e: usize,
    c: usize,
    delta: EndpointDelta,
) -> u32 {
    let max = format.endpoint_max(c);
    let get = |bx: usize, by: usize| -> Option<u32> {
        let b = by * wb + bx;
        let block = &blocks[b * 8..b * 8 + 8];
        Some(format.endpoints(block)[e][c])
    };
    let left = if x > 0 { get(x - 1, y) } else { None };
    let top = if y > 0 { get(x, y - 1) } else { None };
    match delta {
        EndpointDelta::None => 0,
        EndpointDelta::Left => left.unwrap_or(0),
        EndpointDelta::Top => top.unwrap_or(0),
        EndpointDelta::Median => match (left, top) {
            (None, None) => 0,
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (Some(a), Some(b)) => {
                let d = if x > 0 && y > 0 {
                    get(x - 1, y - 1).unwrap_or(0)
                } else {
                    0
                };
                let pred = if d >= a.max(b) {
                    a.min(b)
                } else if d <= a.min(b) {
                    a.max(b)
                } else {
                    (a as i64 + b as i64 - d as i64).clamp(0, max as i64) as u32
                };
                pred
            }
        },
    }
}

/// Transform a texture into endpoint chunks and index chunks. The chunk
/// framing overhead (4 bytes per chunk) is not included here; callers account
/// for it.
pub fn transform_texture(
    t: &CachedTexture,
    cfg: Transform,
) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>)> {
    let split = t.format.endpoint_bytes();
    let mut ends = Vec::new();
    let mut index_chunks = Vec::new();
    if matches!(cfg.index, IndexLayout::Packed | IndexLayout::BitPlaneConcat) {
        index_chunks.push(Vec::new());
    }
    let bits = t.format.index_bits() as usize;
    for level in &t.levels {
        let wb = level.blocks_wide();
        let hb = level.blocks_high();
        let n = wb * hb;
        let blocks = level.blocks.as_chunks::<8>().0;
        let order = order_for(wb, hb, cfg.order);
        // Endpoint deltas are computed against spatial neighbours in the
        // original raster grid, then emitted in the chosen block order.
        let mut delta_ends = vec![[[0u32; 3]; 2]; n];
        for b in 0..n {
            let x = b % wb;
            let y = b / wb;
            let ends = t.format.endpoints(&blocks[b]);
            for e in 0..2 {
                for c in 0..t.format.channels() {
                    let max = t.format.endpoint_max(c);
                    let v = ends[e][c];
                    let pred = match cfg.delta {
                        EndpointDelta::None => 0,
                        _ => predict_value(t.format, &level.blocks, wb, x, y, e, c, cfg.delta),
                    };
                    delta_ends[b][e][c] = (v + max + 1 - pred % (max + 1)) % (max + 1);
                }
            }
        }
        let mut tmp = [0u8; 8];
        for &b in order.iter() {
            tmp.fill(0);
            t.format.write_endpoints(delta_ends[b as usize], &mut tmp);
            ends.extend_from_slice(&tmp[..split]);
        }

        match cfg.index {
            IndexLayout::Packed => {
                let chunk = &mut index_chunks[0];
                for &b in order.iter() {
                    chunk.extend_from_slice(&blocks[b as usize][split..]);
                }
            }
            IndexLayout::BitPlaneConcat => {
                let chunk = &mut index_chunks[0];
                for plane in 0..bits {
                    for &b in order.iter() {
                        let block = &blocks[b as usize];
                        let mut word = 0u16;
                        for i in 0..16 {
                            let v = t.format.index(block, i);
                            if (v >> plane) & 1 != 0 {
                                word |= 1 << i;
                            }
                        }
                        chunk.extend_from_slice(&word.to_le_bytes());
                    }
                }
            }
            IndexLayout::BitPlaneSplit => {
                for plane in 0..bits {
                    let mut chunk = Vec::with_capacity(n * 2);
                    for &b in order.iter() {
                        let block = &blocks[b as usize];
                        let mut word = 0u16;
                        for i in 0..16 {
                            let v = t.format.index(block, i);
                            if (v >> plane) & 1 != 0 {
                                word |= 1 << i;
                            }
                        }
                        chunk.extend_from_slice(&word.to_le_bytes());
                    }
                    index_chunks.push(chunk);
                }
            }
        }
    }
    Ok((vec![ends], index_chunks))
}

/// Inverse of [`transform_texture`], returning the exact BC blocks.
pub fn inverse_texture(
    format: Format,
    levels: &[(u32, u32)],
    cfg: Transform,
    ends: &[u8],
    index_chunks: &[Vec<u8>],
) -> Result<Vec<Vec<u8>>> {
    let split = format.endpoint_bytes();
    let bits = format.index_bits() as usize;
    let mut out_levels = Vec::new();
    let mut ends_at = 0usize;
    let mut split_chunk_at = 0usize;
    let mut concat_at = 0usize;
    let mut packed_at = 0usize;
    for &(width, height) in levels {
        let wb = width.div_ceil(4) as usize;
        let hb = height.div_ceil(4) as usize;
        let n = wb * hb;
        let order = order_for(wb, hb, cfg.order);
        let mut pos_of = vec![0usize; n];
        for (p, &b) in order.iter().enumerate() {
            pos_of[b as usize] = p;
        }
        let mut blocks = vec![0u8; n * 8];
        // Decode endpoints in raster order so neighbour predictions are known.
        for b in 0..n {
            let p = pos_of[b];
            let at = ends_at + p * split;
            let Some(raw) = ends.get(at..at + split) else {
                bail!("endpoint stream truncated");
            };
            let mut tmp = [0u8; 8];
            tmp[..split].copy_from_slice(raw);
            let delta_ends = format.endpoints(&tmp);
            let x = b % wb;
            let y = b / wb;
            let mut ends_val = [[0u32; 3]; 2];
            for e in 0..2 {
                for c in 0..format.channels() {
                    let max = format.endpoint_max(c);
                    let d = delta_ends[e][c];
                    let pred = match cfg.delta {
                        EndpointDelta::None => 0,
                        _ => predict_value(format, &blocks, wb, x, y, e, c, cfg.delta),
                    };
                    ends_val[e][c] = (d + pred) % (max + 1);
                }
            }
            format.write_endpoints(ends_val, &mut blocks[b * 8..b * 8 + 8]);
        }
        ends_at += n * split;
        // Decode indices for every block in output order.
        let mut idx_of_block = vec![[0usize; 16]; n];
        match cfg.index {
            IndexLayout::Packed => {
                let chunk = index_chunks.first().map(|c| c.as_slice()).unwrap_or(&[]);
                let idx_len = 8 - split;
                for (p, &b) in order.iter().enumerate() {
                    let at = packed_at + p * idx_len;
                    let Some(raw) = chunk.get(at..at + idx_len) else {
                        bail!("index stream truncated");
                    };
                    blocks[b as usize * 8 + split..b as usize * 8 + 8].copy_from_slice(raw);
                }
                packed_at += n * idx_len;
            }
            IndexLayout::BitPlaneConcat => {
                let chunk = index_chunks.first().map(|c| c.as_slice()).unwrap_or(&[]);
                for plane in 0..bits {
                    for (p, &b) in order.iter().enumerate() {
                        let at = concat_at + (plane * n + p) * 2;
                        let Some(raw) = chunk.get(at..at + 2) else {
                            bail!("index bitplane stream truncated");
                        };
                        let word = u16::from_le_bytes(raw.try_into().unwrap());
                        for i in 0..16 {
                            if (word >> i) & 1 != 0 {
                                idx_of_block[b as usize][i] |= 1 << plane;
                            }
                        }
                    }
                }
                concat_at += bits * n * 2;
                for b in 0..n {
                    for i in 0..16 {
                        format.write_index(&mut blocks[b * 8..b * 8 + 8], i, idx_of_block[b][i]);
                    }
                }
            }
            IndexLayout::BitPlaneSplit => {
                for plane in 0..bits {
                    let Some(chunk) = index_chunks.get(split_chunk_at + plane) else {
                        bail!("index bitplane chunk missing");
                    };
                    for (p, &b) in order.iter().enumerate() {
                        let at = p * 2;
                        let Some(raw) = chunk.get(at..at + 2) else {
                            bail!("index bitplane chunk truncated");
                        };
                        let word = u16::from_le_bytes(raw.try_into().unwrap());
                        for i in 0..16 {
                            if (word >> i) & 1 != 0 {
                                idx_of_block[b as usize][i] |= 1 << plane;
                            }
                        }
                    }
                }
                split_chunk_at += bits;
                for b in 0..n {
                    for i in 0..16 {
                        format.write_index(&mut blocks[b * 8..b * 8 + 8], i, idx_of_block[b][i]);
                    }
                }
            }
        }
        out_levels.push(blocks);
    }
    Ok(out_levels)
}

/// Verify that a transform is invertible for this texture.
pub fn verify_transform(t: &CachedTexture, cfg: Transform) -> Result<()> {
    let (ends_chunks, index_chunks) = transform_texture(t, cfg)?;
    let levels: Vec<(u32, u32)> = t.levels.iter().map(|l| (l.width, l.height)).collect();
    let restored = inverse_texture(t.format, &levels, cfg, &ends_chunks[0], &index_chunks)?;
    for (li, (a, b)) in t.levels.iter().zip(&restored).enumerate() {
        if a.blocks != *b {
            let at = a
                .blocks
                .iter()
                .zip(b.iter())
                .position(|(x, y)| x != y)
                .unwrap_or(0);
            bail!(
                "transform {} is not invertible at level {li} byte {at}: {} != {}",
                cfg.label(),
                a.blocks.get(at).copied().unwrap_or(0),
                b.get(at).copied().unwrap_or(0)
            );
        }
    }
    Ok(())
}

/// Level metadata helper for tests and the inverse call.
pub fn level_dims(levels: &[Level]) -> Vec<(u32, u32)> {
    levels.iter().map(|l| (l.width, l.height)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(format: Format) -> CachedTexture {
        let mut seed = 0x1234_5678u64;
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
                // Keep some spatial correlation so delta paths are exercised.
                if b > 0 {
                    for k in 0..format.endpoint_bytes() {
                        blocks[b * 8 + k] = blocks[(b - 1) * 8 + k].wrapping_add(next() & 3);
                    }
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
    fn all_transforms_roundtrip_bc1_and_bc4() {
        for format in [Format::Bc1, Format::Bc4] {
            let t = synthetic(format);
            for delta in [
                EndpointDelta::None,
                EndpointDelta::Left,
                EndpointDelta::Top,
                EndpointDelta::Median,
            ] {
                for order in [BlockOrder::Raster, BlockOrder::Morton] {
                    for index in [
                        IndexLayout::Packed,
                        IndexLayout::BitPlaneConcat,
                        IndexLayout::BitPlaneSplit,
                    ] {
                        let cfg = Transform {
                            delta,
                            order,
                            index,
                        };
                        verify_transform(&t, cfg).unwrap();
                    }
                }
            }
        }
    }
}
