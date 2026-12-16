//! Readers for Intel's TextureSetNeuralCompressionSample data files.
//!
//! Formats were derived by arithmetic against the shipped files, not guessed:
//! * `tex_bin`  : 6 u32 header {w, h, depth, mips, format, type}, then [dataSize, dataOffset] u32.
//!   `32 + dataSize == fileLen` exactly (89478516 = 32 + 89478484).
//! * `.bc1`     : 5 u32 {blocksW, blocksH, mipCountField, uvOffsetX(f32), uvOffsetY(f32)},
//!   then the block chain. The chain is `max(1, mipCountField - 2)` real mips; the shipped files
//!   carry two extra 1-block mips at the tail (11184844 = 20 + 1398103 blocks * 8), which is why
//!   the loader clamps the mip count. Mip 0 starts at byte 20.
//! * `mlp_*.bin`: 5 u32 {nbMlp, finalChannelCount, finalBlockWidth, mlp0Width, mlp0Height},
//!   then per layer `[w, h]` (except layer 0) + `w*h` f32 weights + `w` f32 bias.
//!   The buffers are f32 on disk; the runtime converts them to fp16 (`FP32toFP16.compute`).
//!   20 + (832+64)*4 + 8 + (4096+64)*4 + 8 + (832+13)*4 = 23640, the exact file size.

use std::fs;

pub const DOMAIN: usize = 4096; // material domain (mip 0) edge, texels

#[inline]
fn rd_u32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
#[inline]
fn rd_f32(d: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

/// BC1 565 endpoint expansion, as the hardware does it (`(r<<3)|(r>>2)`).
#[inline]
pub fn expand565(v: u16) -> [u8; 3] {
    let r = ((v >> 11) & 31) as u8;
    let g = ((v >> 5) & 63) as u8;
    let b = (v & 31) as u8;
    [(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)]
}

/// Decode one BC1 block into 16 RGB texels (row-major inside the block), values in [0,1].
/// 4-colour mode when c0 > c1, 3-colour + transparent otherwise; the interpolants are the
/// integer formulas truncated on the expanded 8 bit values.
pub fn decode_block(b: &[u8], out: &mut [f32; 48]) {
    let c0 = u16::from_le_bytes([b[0], b[1]]);
    let c1 = u16::from_le_bytes([b[2], b[3]]);
    let bits = rd_u32(b, 4);
    let e0 = expand565(c0);
    let e1 = expand565(c1);
    let mut pal = [[0.0f32; 3]; 4];
    for k in 0..3 {
        pal[0][k] = e0[k] as f32 / 255.0;
        pal[1][k] = e1[k] as f32 / 255.0;
    }
    if c0 > c1 {
        for k in 0..3 {
            pal[2][k] = ((2 * e0[k] as u32 + e1[k] as u32) / 3) as f32 / 255.0;
            pal[3][k] = ((e0[k] as u32 + 2 * e1[k] as u32) / 3) as f32 / 255.0;
        }
    } else {
        for k in 0..3 {
            pal[2][k] = ((e0[k] as u32 + e1[k] as u32) / 2) as f32 / 255.0;
            pal[3][k] = 0.0;
        }
    }
    for s in 0..16 {
        let i = ((bits >> (2 * s)) & 3) as usize;
        for k in 0..3 {
            out[s * 3 + k] = pal[i][k];
        }
    }
}

/// Reorder a texel-major RGB plane `[y][x][c]` into 4x4 block major `[blk][ty][tx][c]`, which is
/// the layout the BC1 files use and the layout the trainer's latent parameter is stored in.
/// A `reshape` can not do this (it would keep rows contiguous), so it is a real permutation.
pub fn to_block_major(rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
    let bw = w / 4;
    let mut out = vec![0.0f32; rgb.len()];
    for by in 0..h / 4 {
        for bx in 0..bw {
            let b = by * bw + bx;
            for ty in 0..4 {
                for tx in 0..4 {
                    let src = ((by * 4 + ty) * w + bx * 4 + tx) * 3;
                    let dst = (b * 16 + ty * 4 + tx) * 3;
                    out[dst] = rgb[src];
                    out[dst + 1] = rgb[src + 1];
                    out[dst + 2] = rgb[src + 2];
                }
            }
        }
    }
    out
}

pub struct Plane {
    pub path: String,
    pub w: usize,
    pub h: usize,
    pub mip_count: usize,
    pub mip_count_field: u32,
    pub uv: [f32; 2],
    /// mip 0 block bytes (bw*bh*8)
    pub blocks: Vec<u8>,
    /// mip 0 decoded RGB, w*h*3 in [0,1]
    pub rgb: Vec<f32>,
}

pub fn load_bc1(path: &str) -> Plane {
    let d = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let bw = rd_u32(&d, 0) as usize;
    let bh = rd_u32(&d, 4) as usize;
    let mipf = rd_u32(&d, 8);
    let uv = [rd_f32(&d, 12), rd_f32(&d, 16)];
    let mip_count = std::cmp::max(1, mipf as i64 - 2) as usize;
    let w = bw * 4;
    let h = bh * 4;
    let nb = bw * bh;
    assert!(d.len() >= 20 + nb * 8, "bc1 too short: {path}");
    let blocks = d[20..20 + nb * 8].to_vec();
    let mut rgb = vec![0.0f32; w * h * 3];
    let mut tmp = [0.0f32; 48];
    for by in 0..bh {
        for bx in 0..bw {
            let o = (by * bw + bx) * 8;
            decode_block(&blocks[o..o + 8], &mut tmp);
            for s in 0..16 {
                let x = bx * 4 + s % 4;
                let y = by * 4 + s / 4;
                let p = (y * w + x) * 3;
                rgb[p] = tmp[s * 3];
                rgb[p + 1] = tmp[s * 3 + 1];
                rgb[p + 2] = tmp[s * 3 + 2];
            }
        }
    }
    Plane { path: path.into(), w, h, mip_count, mip_count_field: mipf, uv, blocks, rgb }
}

pub struct TexBin {
    pub w: usize,
    pub h: usize,
    pub depth: u32,
    pub mips: u32,
    pub format: u32,
    pub typ: u32,
    pub data_size: u32,
    pub rgba: Vec<u8>,
}

pub fn load_tex_bin(path: &str) -> TexBin {
    let d = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let w = rd_u32(&d, 0) as usize;
    let h = rd_u32(&d, 4) as usize;
    let depth = rd_u32(&d, 8);
    let mips = rd_u32(&d, 12);
    let format = rd_u32(&d, 16);
    let typ = rd_u32(&d, 20);
    let data_size = rd_u32(&d, 24);
    let data_off = rd_u32(&d, 28) as usize;
    assert_eq!(
        32 + data_size as usize,
        d.len(),
        "tex_bin header arithmetic does not close for {path}"
    );
    assert!(data_off < 32 || data_off == 0);
    let start = 32 + data_off;
    let rgba = d[start..start + w * h * 4].to_vec();
    TexBin { w, h, depth, mips, format, typ, data_size, rgba }
}

/// Shipped MLP. Each layer is stored as `w*h` f32 weights followed by `w` f32 bias, and the
/// shader reads `buf[out_dim * in + out]`, i.e. row-major `[in][out]`.
pub struct Mlp {
    pub nb_mlp: u32,
    pub final_channel_count: u32,
    /// Third header word; 1 in the shipped file and kept as-is by the writer.
    pub final_block_width: u32,
    pub dims: [(usize, usize); 3], // (in, out) per layer
    pub w: [Vec<f32>; 3],          // [in*out], index in*out_dim + out
    pub b: [Vec<f32>; 3],
}

pub fn load_mlp(path: &str) -> Mlp {
    let d = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let nb_mlp = rd_u32(&d, 0);
    let fcc = rd_u32(&d, 4);
    let fbw = rd_u32(&d, 8);
    let mut off = 20usize;
    let mut dims = [(0usize, 0usize); 3];
    let mut w: [Vec<f32>; 3] = [vec![], vec![], vec![]];
    let mut b: [Vec<f32>; 3] = [vec![], vec![], vec![]];

    let w0 = rd_u32(&d, 12) as usize;
    let h0 = rd_u32(&d, 16) as usize;
    dims[0] = (h0, w0);
    for l in 0..3 {
        if l > 0 {
            let wd = rd_u32(&d, off) as usize;
            let hd = rd_u32(&d, off + 4) as usize;
            off += 8;
            dims[l] = (hd, wd);
        }
        let (ins, outs) = dims[l];
        let n = ins * outs;
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(rd_f32(&d, off + i * 4));
        }
        off += n * 4;
        let mut bv = Vec::with_capacity(outs);
        for i in 0..outs {
            bv.push(rd_f32(&d, off + i * 4));
        }
        off += outs * 4;
        w[l] = v;
        b[l] = bv;
    }
    assert_eq!(off, d.len(), "mlp file size mismatch: {} vs {}", off, d.len());
    Mlp { nb_mlp, final_channel_count: fcc, final_block_width: fbw, dims, w, b }
}

/// Write the same container `load_mlp` reads, little-endian f32 throughout. The shipped
/// `mlp_0.bin` must round-trip through this byte for byte (`shipped_mlp_round_trips_byte_for_byte`),
/// which is what lets a fine-tuned weight set be dropped in next to Intel's.
pub fn save_mlp(
    path: &str,
    nb_mlp: u32,
    final_channel_count: u32,
    final_block_width: u32,
    dims: [(usize, usize); 3],
    w: &[Vec<f32>; 3],
    b: &[Vec<f32>; 3],
) -> usize {
    let mut out = Vec::new();
    for v in [nb_mlp, final_channel_count, final_block_width] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for l in 0..3 {
        let (ins, outs) = dims[l];
        assert_eq!(w[l].len(), ins * outs, "layer {l} weights: {} vs {ins}*{outs}", w[l].len());
        assert_eq!(b[l].len(), outs, "layer {l} bias: {} vs {outs}", b[l].len());
        // Layer 0's pair is the header's mlp0Width / mlp0Height; the reader takes all
        // three pairs from the same place, so write them for every layer.
        out.extend_from_slice(&(outs as u32).to_le_bytes());
        out.extend_from_slice(&(ins as u32).to_le_bytes());
        for v in &w[l] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &b[l] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(path, &out).unwrap_or_else(|e| panic!("write {path}: {e}"));
    out.len()
}

/// The 13 material lanes, as `Textures/Inference.compute` packs them from the five source
/// textures (`data0..data4` = tex0..tex4), plus the shader's channel offsets in common.hlsl.
pub const LANE_SRC: [(usize, usize); 13] = [
    (2, 0), // 0  AO           data2.x
    (3, 1), // 1  diffuse.r    data3.y
    (3, 2), // 2  diffuse.g    data3.z
    (4, 0), // 3  diffuse.b    data4.x
    (1, 0), // 4  displacement data1.x
    (0, 1), // 5  mask.x       data0.y
    (0, 2), // 6  mask.y       data0.z
    (1, 1), // 7  metalness    data1.y
    (2, 1), // 8  normal.x     data2.y
    (2, 2), // 9  normal.y     data2.z
    (3, 0), // 10 normal.z     data3.x
    (1, 2), // 11 roughness    data1.z
    (0, 0), // 12 thickness   data0.x
];

pub const LANE_NAMES: [&str; 13] = [
    "ao", "diff.r", "diff.g", "diff.b", "disp", "mask.x", "mask.y", "metal", "nrm.x", "nrm.y",
    "nrm.z", "rough", "thick",
];

pub struct GtSet {
    pub tex: Vec<TexBin>,
}

impl GtSet {
    /// 13 lane ground-truth values (0..1) at texel (x,y) of mip 0.
    #[inline]
    pub fn lane(&self, x: usize, y: usize, lane: usize) -> f32 {
        let (t, c) = LANE_SRC[lane];
        let tb = &self.tex[t];
        tb.rgba[(y * tb.w + x) * 4 + c] as f32 / 255.0
    }
    #[inline]
    pub fn lanes(&self, x: usize, y: usize, out: &mut [f32; 13]) {
        for l in 0..13 {
            out[l] = self.lane(x, y, l);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gate for the export path: Intel's `mlp_0.bin` read by `load_mlp` and written back by
    /// `save_mlp` must reproduce the shipped file byte for byte, so a fine-tuned weight set saved
    /// in this container is exactly what the runtime and `latent_texture::mlp::Mlp` read.
    #[test]
    fn shipped_mlp_round_trips_byte_for_byte() {
        let root = std::env::var("NTC_DATA_ROOT")
            .unwrap_or_else(|_| "/tmp/poteto-ntc/TextureSetNeuralCompressionSample".to_string());
        let src = format!("{root}/models/michel/bc1_mip/mlp_0.bin");
        if !std::path::Path::new(&src).is_file() {
            eprintln!("skipping: {src} missing (run tools/fetch-data.sh)");
            return;
        }
        let orig = fs::read(&src).unwrap();
        let m = load_mlp(&src);
        assert_eq!(m.final_block_width, 1);
        let out = std::env::temp_dir().join("finetune_probe_mlp_roundtrip.bin");
        let written = save_mlp(
            out.to_str().unwrap(),
            m.nb_mlp,
            m.final_channel_count,
            m.final_block_width,
            m.dims,
            &m.w,
            &m.b,
        );
        let back = fs::read(&out).unwrap();
        assert_eq!(written, 23_640);
        assert_eq!(back.len(), orig.len());
        assert_eq!(back, orig, "round-tripped container differs from the shipped file");
        let m2 = load_mlp(out.to_str().unwrap());
        assert_eq!(m2.dims, m.dims);
    }
}
