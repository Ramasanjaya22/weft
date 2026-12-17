//! The per-set fp16 MLP decoder.
//!
//! `mlp_0.bin` layout, from `unpack_type` in `sdk/src/network/mlp.cpp`:
//!
//! ```text
//! u32 nbMlp, u32 finalChannelCount, u32 finalBlockWidth,
//! u32 mlp0Width, u32 mlp0Height, f32[mlp0Width*mlp0Height + mlp0Width],
//! u32 mlp1Width, u32 mlp1Height, f32[mlp1Width*mlp1Height + mlp1Width],
//! u32 mlp2Width, u32 mlp2Height, f32[mlp2Width*mlp2Height + mlp2Width]
//! ```
//!
//! The weight block is input-major: the scalar HLSL fallback indexes
//! `_MLPWeight0Buffer[MLP0_OUT_DIM * l + x]` with `l` the input lane and `x`
//! the output lane, so the file's `w * h` floats are `[input][output]` with
//! `w` outputs per row. `mlp0Height` is therefore the input width and
//! `mlp0Width` the output width. `align_dimensions` in the sample pads the
//! first layer's input to a multiple of 16 (13 -> 16, zero rows) and the last
//! layer's output to a multiple of 16 (13 -> 16, zero columns and bias
//! entries), then sets `finalChannelCount = 16`.
//!
//! Two CPU accumulation modes are provided:
//!
//! * [`Mlp::decode_f32`] adds the f32 file weights in f32;
//! * [`MlpF16::decode_f16_accum`] rounds every multiply-add to f16, matching
//!   the upstream shader's `float16_t` accumulation.
//!
//! [`MlpF16::decode_f32_accum`] is the third useful mode: f16 operands with an
//! f32 accumulator. The GPU paths use this one, which keeps the 1e-3
//! cross-path error bound while still consuming the same fp16 weights.

use std::path::Path;

use half::f16;

use crate::{io_err, read_u32, Error, Result};

/// Lane count of the padded MLP input and output vectors.
pub const PAD: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Header fields of an `mlp_N.bin` file, as read from disk before padding.
pub struct MlpHeader {
    /// Number of layers in the file. Always 3 for an accepted file.
    pub nb_mlp: u32,
    /// Real output channel count from the file, 13 in the shipped set.
    pub final_channel_count: u32,
    /// `finalBlockWidth` header field, 1 in the shipped file. Read and kept; the decoder does not use it.
    pub final_block_width: u32,
    /// Raw `(width, height)` fields of the three layers, before padding.
    pub layer_dims: [(u32, u32); 3],
}

#[derive(Clone, Debug)]
/// One dense layer: `out[x] = sum over l of in[l] * weight(l, x) + bias[x]`. The decoder applies ReLU after the first two layers.
pub struct Layer {
    /// Input lanes, after padding.
    pub in_dim: usize,
    /// Output lanes, after padding.
    pub out_dim: usize,
    /// `[in_dim][out_dim]`, row-major, zero padded.
    pub weights: Vec<f32>,
    /// `out_dim` values, zero padded.
    pub bias: Vec<f32>,
}

impl Layer {
    #[inline]
    /// Weight from input lane `input` to output lane `output`.
    pub fn weight(&self, input: usize, output: usize) -> f32 {
        self.weights[input * self.out_dim + output]
    }
}

#[derive(Clone, Debug)]
/// Three-layer f32 MLP read from `mlp_N.bin`. [`Mlp::open`] pads it to [`PAD`] lanes; [`Mlp::parse`] does not.
pub struct Mlp {
    /// Header fields as read from the file.
    pub header: MlpHeader,
    /// The three dense layers, in evaluation order.
    pub layers: [Layer; 3],
    aligned: bool,
}

impl Mlp {
    /// Read and parse an `mlp_N.bin` file, then pad it to [`PAD`] input and output lanes.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| io_err(path, e))?;
        let mut mlp = Self::parse(&bytes)?;
        mlp.align();
        Ok(mlp)
    }

    /// Parse without padding. Kept separate so `mlp-info` can print the
    /// on-disk dimensions.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut at = 0usize;
        let nb_mlp = take_u32(bytes, &mut at)?;
        let final_channel_count = take_u32(bytes, &mut at)?;
        let final_block_width = take_u32(bytes, &mut at)?;
        if nb_mlp != 3 {
            return Err(Error::format(
                "mlp",
                format!("expected 3 layers, header says {nb_mlp}"),
            ));
        }

        let mut layers = Vec::with_capacity(3);
        let mut dims = [(0u32, 0u32); 3];
        for layer in 0..3 {
            let width = take_u32(bytes, &mut at)?;
            let height = take_u32(bytes, &mut at)?;
            let out_dim = width as usize;
            let in_dim = height as usize;
            if in_dim == 0 || out_dim == 0 {
                return Err(Error::format(
                    "mlp",
                    format!("layer {layer} has zero dimension"),
                ));
            }
            let count = in_dim
                .checked_mul(out_dim)
                .and_then(|v| v.checked_add(out_dim))
                .ok_or_else(|| Error::format("mlp", "layer size overflow"))?;
            let floats = read_floats(bytes, &mut at, count)?;
            let (weights, bias) = floats.split_at(in_dim * out_dim);
            layers.push(Layer {
                in_dim,
                out_dim,
                weights: weights.to_vec(),
                bias: bias.to_vec(),
            });
            dims[layer] = (width, height);
        }
        if at != bytes.len() {
            return Err(Error::format(
                "mlp",
                format!("{} trailing bytes after the third layer", bytes.len() - at),
            ));
        }
        // The three layers must chain: 13 -> 64 -> 64 -> 13.
        if layers[0].out_dim != layers[1].in_dim || layers[1].out_dim != layers[2].in_dim {
            return Err(Error::format(
                "mlp",
                format!(
                    "layer dimensions do not chain: {} -> {} -> {} -> {}",
                    layers[0].in_dim, layers[0].out_dim, layers[1].out_dim, layers[2].out_dim
                ),
            ));
        }

        Ok(Self {
            header: MlpHeader {
                nb_mlp,
                final_channel_count,
                final_block_width,
                layer_dims: dims,
            },
            layers: [layers.remove(0), layers.remove(0), layers.remove(0)],
            aligned: false,
        })
    }

    /// Reproduce `mlp::align_dimensions`.
    pub fn align(&mut self) {
        if self.aligned {
            return;
        }
        // Layer 0: pad the input dimension (rows) to 16.
        let l0 = &mut self.layers[0];
        if l0.in_dim % PAD != 0 {
            let new_in = l0.in_dim.div_ceil(PAD) * PAD;
            let mut weights = vec![0.0f32; new_in * l0.out_dim];
            weights[..l0.in_dim * l0.out_dim].copy_from_slice(&l0.weights);
            l0.weights = weights;
            l0.in_dim = new_in;
        }
        // Layer 2: pad the output dimension (columns and bias) to 16.
        let l2 = &mut self.layers[2];
        if l2.out_dim % PAD != 0 {
            let new_out = l2.out_dim.div_ceil(PAD) * PAD;
            let mut weights = vec![0.0f32; l2.in_dim * new_out];
            for input in 0..l2.in_dim {
                let src = &l2.weights[input * l2.out_dim..(input + 1) * l2.out_dim];
                weights[input * new_out..input * new_out + l2.out_dim].copy_from_slice(src);
            }
            let mut bias = vec![0.0f32; new_out];
            bias[..l2.out_dim].copy_from_slice(&l2.bias);
            l2.weights = weights;
            l2.bias = bias;
            l2.out_dim = new_out;
        }
        self.aligned = true;
    }

    /// True once the layers have been padded, as [`Mlp::open`] does.
    pub fn is_aligned(&self) -> bool {
        self.aligned
    }

    /// Padded output width (16 for the shipped set).
    pub fn final_channel_count(&self) -> usize {
        self.layers[2].out_dim
    }

    /// Number of real material channels in the shipped set (13).
    pub fn real_channel_count(&self) -> usize {
        self.header.final_channel_count as usize
    }

    /// FNV-1a over the parsed floats in file order, used by `mlp-info` and the
    /// golden test so a different `mlp_0.bin` is noticed.
    pub fn checksum(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for layer in &self.layers {
            for v in layer.weights.iter().chain(layer.bias.iter()) {
                for byte in v.to_le_bytes() {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        hash
    }

    /// Decode one input vector to [`PAD`] output lanes with f32 weights and accumulation. Lanes past the real channel count are padding. Allocates scratch space on each call; use [`Mlp::decode_f32_into`] in loops.
    pub fn decode_f32(&self, input: &[f32; PAD], out: &mut [f32; PAD]) {
        self.decode_f32_into(input, out, &mut Scratch::new(self));
    }

    /// Same as [`Mlp::decode_f32`], but reuses `scratch` for the hidden layers. The MLP must be padded (see [`Mlp::is_aligned`]).
    pub fn decode_f32_into(&self, input: &[f32; PAD], out: &mut [f32; PAD], scratch: &mut Scratch) {
        debug_assert!(self.aligned);
        let l0 = &self.layers[0];
        let l1 = &self.layers[1];
        let l2 = &self.layers[2];
        debug_assert_eq!(l0.in_dim, PAD);
        debug_assert_eq!(l2.out_dim, PAD);
        scratch.h0.resize(l0.out_dim, 0.0);
        scratch.h1.resize(l1.out_dim, 0.0);

        for x in 0..l0.out_dim {
            let mut acc = 0.0f32;
            for l in 0..l0.in_dim {
                acc += input[l] * l0.weight(l, x);
            }
            acc += l0.bias[x];
            scratch.h0[x] = acc.max(0.0);
        }
        for x in 0..l1.out_dim {
            let mut acc = 0.0f32;
            for l in 0..l1.in_dim {
                acc += scratch.h0[l] * l1.weight(l, x);
            }
            acc += l1.bias[x];
            scratch.h1[x] = acc.max(0.0);
        }
        for x in 0..l2.out_dim {
            let mut acc = 0.0f32;
            for l in 0..l2.in_dim {
                acc += scratch.h1[l] * l2.weight(l, x);
            }
            acc += l2.bias[x];
            out[x] = acc;
        }
    }

    /// Convert all weights and biases to f16, keeping the padded shapes.
    pub fn to_f16(&self) -> MlpF16 {
        debug_assert!(self.aligned);
        let map = |layer: &Layer| LayerF16 {
            in_dim: layer.in_dim,
            out_dim: layer.out_dim,
            weights: layer.weights.iter().copied().map(f16::from_f32).collect(),
            bias: layer.bias.iter().copied().map(f16::from_f32).collect(),
        };
        MlpF16 {
            layers: [
                map(&self.layers[0]),
                map(&self.layers[1]),
                map(&self.layers[2]),
            ],
            real_channel_count: self.real_channel_count(),
        }
    }
}

fn take_u32(bytes: &[u8], at: &mut usize) -> Result<u32> {
    let v = read_u32(bytes, *at, "mlp")?;
    *at += 4;
    Ok(v)
}

fn read_floats(bytes: &[u8], at: &mut usize, count: usize) -> Result<Vec<f32>> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| Error::format("mlp", "float block overflow"))?;
    let slice = bytes
        .get(*at..*at + byte_len)
        .ok_or_else(|| Error::format("mlp", "truncated float block"))?;
    let mut out = Vec::with_capacity(count);
    for chunk in slice.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    *at += byte_len;
    Ok(out)
}

#[derive(Clone, Debug)]
/// fp16 counterpart of [`Layer`], with the same shapes.
pub struct LayerF16 {
    /// Input lanes after padding.
    pub in_dim: usize,
    /// Output lanes after padding.
    pub out_dim: usize,
    /// Row-major `[in_dim][out_dim]` fp16 weights.
    pub weights: Vec<f16>,
    /// fp16 bias, `out_dim` values.
    pub bias: Vec<f16>,
}

impl LayerF16 {
    #[inline]
    /// fp16 weight from input lane `input` to output lane `output`.
    pub fn weight(&self, input: usize, output: usize) -> f16 {
        self.weights[input * self.out_dim + output]
    }
}

#[derive(Clone, Debug)]
/// fp16 copy of [`Mlp`], used by the f16 decode paths.
pub struct MlpF16 {
    /// The three fp16 layers, in evaluation order.
    pub layers: [LayerF16; 3],
    /// Real output channel count, copied from the f32 MLP.
    pub real_channel_count: usize,
}

impl MlpF16 {
    /// f16 operands, f32 accumulation. This is the GPU-equivalent path: an
    /// f16*f16 product is exact in f32, so the only difference from the GPU
    /// is the order of additions.
    pub fn decode_f32_accum(&self, input: &[f16; PAD], out: &mut [f32; PAD]) {
        let mut h0 = vec![0.0f32; self.layers[0].out_dim];
        let mut h1 = vec![0.0f32; self.layers[1].out_dim];
        let l0 = &self.layers[0];
        for x in 0..l0.out_dim {
            let mut acc = 0.0f32;
            for l in 0..l0.in_dim {
                acc += f32::from(input[l]) * f32::from(l0.weight(l, x));
            }
            acc += f32::from(l0.bias[x]);
            h0[x] = acc.max(0.0);
        }
        let l1 = &self.layers[1];
        for x in 0..l1.out_dim {
            let mut acc = 0.0f32;
            for l in 0..l1.in_dim {
                acc += h0[l] * f32::from(l1.weight(l, x));
            }
            acc += f32::from(l1.bias[x]);
            h1[x] = acc.max(0.0);
        }
        let l2 = &self.layers[2];
        for x in 0..l2.out_dim {
            let mut acc = 0.0f32;
            for l in 0..l2.in_dim {
                acc += h1[l] * f32::from(l2.weight(l, x));
            }
            acc += f32::from(l2.bias[x]);
            out[x] = acc;
        }
    }

    /// f16 operands and an f16 accumulator, rounding after every multiply-add.
    /// This mirrors the upstream `float16_t` scalar fallback.
    pub fn decode_f16_accum(&self, input: &[f16; PAD], out: &mut [f32; PAD]) {
        let mut h0 = vec![f16::ZERO; self.layers[0].out_dim];
        let mut h1 = vec![f16::ZERO; self.layers[1].out_dim];
        let l0 = &self.layers[0];
        for x in 0..l0.out_dim {
            let mut acc = f16::ZERO;
            for l in 0..l0.in_dim {
                let p = f32::from(input[l]) * f32::from(l0.weight(l, x));
                acc = f16::from_f32(f32::from(acc) + p);
            }
            acc = f16::from_f32(f32::from(acc) + f32::from(l0.bias[x]));
            h0[x] = if acc < f16::ZERO { f16::ZERO } else { acc };
        }
        let l1 = &self.layers[1];
        for x in 0..l1.out_dim {
            let mut acc = f16::ZERO;
            for l in 0..l1.in_dim {
                let p = f32::from(h0[l]) * f32::from(l1.weight(l, x));
                acc = f16::from_f32(f32::from(acc) + p);
            }
            acc = f16::from_f32(f32::from(acc) + f32::from(l1.bias[x]));
            h1[x] = if acc < f16::ZERO { f16::ZERO } else { acc };
        }
        let l2 = &self.layers[2];
        for x in 0..l2.out_dim {
            let mut acc = f16::ZERO;
            for l in 0..l2.in_dim {
                let p = f32::from(h1[l]) * f32::from(l2.weight(l, x));
                acc = f16::from_f32(f32::from(acc) + p);
            }
            acc = f16::from_f32(f32::from(acc) + f32::from(l2.bias[x]));
            out[x] = f32::from(acc);
        }
    }
}

/// Reusable hidden buffers for CPU tile decode.
#[derive(Clone, Debug)]
pub struct Scratch {
    h0: Vec<f32>,
    h1: Vec<f32>,
}

impl Scratch {
    /// Allocate hidden-layer buffers sized for the first two layers of `mlp`.
    pub fn new(mlp: &Mlp) -> Self {
        Self {
            h0: vec![0.0; mlp.layers[0].out_dim],
            h1: vec![0.0; mlp.layers[1].out_dim],
        }
    }
}
