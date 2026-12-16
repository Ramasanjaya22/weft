# Concepts

The format is four BC1 latent planes sampled at a UV, packed into 16 lanes, run through a small MLP,
and written as 13 material channels. The formats are little-endian containers; the metrics
are PSNR, normal angle and a block-boundary seam ratio.

## The model

| piece | shape / rule | where |
|---|---|---|
| latents | four BC1 planes, 3 channels each = 12 lanes | `crates/rdna-latent/src/latent.rs` |
| input lanes | 0..11 latents, 12 LOD, 13..15 zero padding | `LatentMips::sample` |
| MLP layer 0 | 13 -> 64, ReLU | `crates/rdna-latent/src/mlp.rs` |
| MLP layer 1 | 64 -> 64, ReLU | same |
| MLP layer 2 | 64 -> 13, no activation | same |
| padded shape | 16 -> 64 -> 64 -> 16 (zero rows/cols/biases) | `Mlp::align` |
| MACs per pixel | 6144 (16*64 + 64*64 + 64*16) | `crates/rdna-latent-cli/src/main.rs` |
| weights | fp16 at runtime, f32 accumulation | GPU shaders |
| output lanes | 13 material channels + 3 padding | `crates/rdna-latent/src/material.rs` |

The MLP file is 23,640 bytes ([N-mlp-size](reference/numbers.md#n-mlp-size)); padding does
not change the file. The latent set is four `.bc1` files with a base size of 4096x4096 for
`tex0`/`tex1` and 2048x2048 for `tex2`/`tex3`.

### Lane-to-texture mapping

Latent lanes: plane `k` (`0..3`) gives lanes `3k` = R, `3k+1` = G, `3k+2` = B. Lane 12 is the
LOD. Lanes 13..15 are zero.

Output lanes, in MLP order, come from the five RGBA8 source textures:

| lane | channel | source |
|---:|---|---|
| 0 | ao | tex2.r |
| 1 | base_r | tex3.g |
| 2 | base_g | tex3.b |
| 3 | base_b | tex4.r |
| 4 | displacement | tex1.r |
| 5 | mask_r | tex0.g |
| 6 | mask_g | tex0.b |
| 7 | metalness | tex1.g |
| 8 | normal_x | tex2.g |
| 9 | normal_y | tex2.b |
| 10 | normal_z | tex3.r |
| 11 | roughness | tex1.b |
| 12 | thickness | tex0.r |

Note `base_b` is `tex4.r`, not the third channel of `tex3`. This mapping is why the BC6H
per-texture table in `docs/RESULTS.md` looks asymmetric.

### LOD input

The shader computes `lod = clamp(mip / log2(base_width), 0, 1)` for a constant mip
(`LatentSet::lod_value`). It goes in lane 12. It is not thickness; feeding thickness there
drops lane 12 PSNR from 42.1 to 32.0 dB ([numbers](reference/numbers.md#n-cited-lanelod), cited in `prototypes/finetune-probe/README.md`).

## Formats

Byte layouts are in [reference/formats.md](reference/formats.md). Short version:

- `.bc1`: 20-byte header (`blocks_w`, `blocks_h`, `mip_count_field`, `uv_offset_x/y`) then
  BC1 blocks, 8 bytes per 4x4 block, mip 0 first.
- `mlp_0.bin`: three u32 header fields, then three layers of dimensions, f32 weights and f32
  bias, input-major.
- `.tex_bin`: uncompressed RGBA8 reference, six u32 fields plus u64 payload byte count, then
  mip chain.
- `.bc6`: BC6H baseline, three u32 header fields then blocks, 16 bytes per 4x4 block.
- `.tsnc`: Intel bundle, magic `TSNC`, version 2, fp16 network chunk, four BC1 latent chunks.
- `.ntc`: there is no `.ntc` container in this repo. The task brief's "`.ntc` input" is the
  four `.bc1` latent files plus `mlp_0.bin`.

The `.bc1` header's `mip_count_field` is not trusted: the loader uses
`max(1, field - 2)` while the parser derives the present levels from the payload length.

## Quantization

- Latents are BC1: RGB565 endpoints plus 2-bit indices, decoded to f32 in the shader with
  bit-replication (`(r5 << 3) | (r5 >> 2)`), not the hardware 565 expansion. A hardware BC1
  sampler differs by up to 1/255 and fails the 1e-3 bar (cited:
  [N-cited-hwsampler](reference/numbers.md#n-cited-hwsampler)).
- MLP weights and biases are stored f32 in `mlp_0.bin`, converted to fp16 for GPU upload.
  GPU paths use fp16 operands with f32 accumulators. CPU `F16WeightsF32Accum` matches that
  arithmetic; `F16Accum` rounds every multiply-add to fp16 and is only a reference for
  Intel's FMA path.
- Output dtype is f32 by default in `verify`/`compare`; `decode` defaults to unorm8
  (clamp to [0,1], multiply 255, add 0.5, truncate) and supports f16 and f32.

## Quality metrics

`rdtx compare` and `rdtx bakeoff` use the same definitions:

- **PSNR per channel**: `10 * log10(1 / MSE)` over values in [0,1]. Pooled PSNR pools all 13
  channels together; mean-of-lanes averages the 13 per-channel PSNRs.
- **Channel groups**: the material channels are individual, but `normal_x/y/z` form a
  vector. Normals are also scored by angle error.
- **Normal angle p99**: the 99th percentile angle in degrees between decoded and reference
  unit normals. The shipped latent set is 21.36 deg; the fine-tuned one is 19.83 deg ([bake-off rows](reference/numbers.md#n-bake-ntc)).
- **BBGR**: block-boundary gradient ratio, decoded boundary gradient divided by reference
  gradient; 1.0 means no seams.

What they do **not** tell you:

- PSNR is global and dominated by the worst channel; a 33.108 dB set ([N-psnr-ntc](reference/numbers.md#n-psnr-ntc)) still has a 0.991564
  max error in thickness ([N-max-ntc](reference/numbers.md#n-max-ntc)).
- Normal p99 hides the tail beyond p99; a few bad texels do not move the number.
- These are mip-0 spatial metrics. They do not measure temporal stability, filtering between
  mips, or what a material shader does with the channels.
- BC6H vs latent-set numbers are not an apples-to-apples codec claim: BC6H is a fixed-rate 8-bpp
  format with no alpha, scored at 4:1 against RGBA8, while the latent set is 15.986:1.
- f16 accumulation error in the `.tsnc` path is 0.005236 on the plane view
  ([N-tsnc-gpu-cpu-f16](reference/numbers.md#n-tsnc-gpu-cpu-f16)) and 0.007040 on mip 0 of the
  test fixture ([N-tsnc-f16-mip0](reference/numbers.md#n-tsnc-f16-mip0)); both exceed the 1e-3
  latent-set bar. f32 accumulation is 0.000001.
