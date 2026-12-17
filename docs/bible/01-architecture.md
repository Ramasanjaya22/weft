# Architecture

The decode path uses three crates. `rdna-latent` parses formats and runs the CPU reference,
`rdna-latent-vk` uploads data and runs Vulkan compute, and `rdna-latent-cli` is the `ntc` binary. `bakeoff-cpu`
is the CPU kill gate. The lossless crates are apart from the decode path. The decode path is
file -> parsers -> GPU buffers -> compute dispatch -> output buffer -> optional pack pass ->
host readback.

## Crate map

| crate | job | key types | depends on |
|---|---|---|---|
| `rdna-latent` | containers, BC1/BC6H decode, latent sampling, MLP reference | `Bc1File`, `Bc6File`, `TexBin`, `Mlp`, `MlpF16`, `LatentSet`, `LatentMips`, `Tsnc` | `half`, `thiserror`, `bcn-decode` |
| `rdna-latent-vk` | Vulkan device, pipelines, buffers, decode jobs, `.tsnc` kernel | `GpuDecoder`, `Job`, `PackedJob`, `OutputDtype`, `Backend`, `DecodePath`, `TsncGpu` | `rdna-latent`, `ash`, `half`, `thiserror` |
| `rdna-latent-encode` | GPU training of `.tsnc` bundles (Intel's kernels as committed SPIR-V), CPU `decompress` | `Material`, `Channel`, `Preset`, `Compressed`, `compress`, `decompress` | `rdna-latent`, `ash`, `anyhow`, `half`, `zune-jpeg` |
| `rdna-latent-cli` | `ntc` binary: probe, decode, compare, bench, verify, bakeoff, corpus, tsnc | clap arg structs in `crates/rdna-latent-cli/src/main.rs`, `crates/rdna-latent-cli/src/bakeoff.rs`, `crates/rdna-latent-cli/src/tsnc_bench.rs`, `crates/rdna-latent-cli/src/tsnc_quality.rs` | `rdna-latent`, `rdna-latent-vk`, `clap`, `anyhow`, `exr`, `rgbcx`, `png` |
| `bakeoff-cpu` | CPU feasibility gate for a feature-grid latent direction | `BlockModel`, `metrics`, `train` | `rdna-latent`, `bcn-decode`, `rgbcx`, `texpresso`, `rayon`, `half`, `thiserror` |
| `bc-lossless` | lossless BC1/BC4 coder, U1 predictor | see `lab/bc-lossless/Cargo.toml` | |
| `context-mixer` | lossless BC1/BC4 context-mixing coder | see `lab/context-mixer/Cargo.toml` | |
| `bc-lossless-exp` | experiment tool for `context-mixer` | see `lab/bc-lossless-exp/Cargo.toml` | |

`rdna-latent-vk` owns no format knowledge. `rdna-latent` parses files and produces the four latent mips
plus the MLP; `rdna-latent-vk` uploads them and dispatches.

## Decode data flow

```text
models/michel/bc1_mip/tex0_0.bc1 .. tex3_0.bc1 + mlp_0.bin
        |
        v
rdna_latent::Bc1File / LatentSet::load_mips()  ->  four Bc1Mip (8-byte blocks per 4x4)
rdna_latent::Mlp::open()                       ->  13->64->64->13, padded 16->64->64->16
        |
        v
rdna_latent_vk::GpuDecoder::prepare_with_output()
  latent blocks  -> upload buffer  (Memory::Upload: HOST_VISIBLE | HOST_COHERENT)
  weights/bias   -> upload buffers (Memory::Upload)
  output         -> device buffer  (Memory::Device: DEVICE_LOCAL)
  push constants -> region, full, origin, lod, mip, texture sizes/offsets, out dtype
        |
        v
compute dispatch (one of scalar / coopmat16 / coopmat32 / coopmat32-wide)
  per pixel: sample 4 BC1 latents -> 16 lanes -> 3-layer MLP -> 13 channels + padding
        |
        v
optional pack pass (pack.comp): gather 3 chosen channels into PPM/PFM/EXR layout
        |
        v
staging buffer (Memory::Readback: HOST_VISIBLE | HOST_CACHED) -> host bytes
```

The GPU shaders decode BC1 themselves with the same integer/float rules as
`crates/rdna-latent/src/bc1.rs`, so CPU and GPU see identical latents.

## GPU side

Pipelines are created in `crates/rdna-latent-vk/src/gpu.rs` and selected per request by
`GpuDecoder::prepare_with_output`:

| path | shader | workgroup | when selected |
|---|---|---|---|
| scalar | `crates/rdna-latent-vk/shaders/decode.comp` | 64 threads, one invocation per pixel | requested, or no usable cooperative matrix |
| coopmat16 | `crates/rdna-latent-vk/shaders/decode_coopmat.comp` | 64 threads = one subgroup, 16 pixels | legacy baseline; also fallback if the 32x32 kernel cannot run |
| coopmat32-wide | `crates/rdna-latent-vk/shaders/decode_coopmat32_wide.comp` | 256 threads, 32x32 tile, 58,368 B LDS ([N-isa-wide](reference/numbers.md#n-isa-wide)) | benchmark baseline only |
| coopmat32 | `crates/rdna-latent-vk/shaders/decode_coopmat32.comp` | 256 threads, 32x32 tile, 32,768 B LDS ([N-isa-coop32](reference/numbers.md#n-isa-coop32)) | auto when the fp16 16x16x16 -> f32 subgroup configuration exists, geometry fits and LDS fits |
| pack | `crates/rdna-latent-vk/shaders/pack.comp` | 256 threads | `decode` with PPM/PFM/EXR output |
| tsnc | `crates/rdna-latent-vk/shaders/tsnc_decode.comp` | 8x8 threads, one invocation per sample | `tsnc-bench`, `TsncGpu` |

`Backend::Auto` prefers `coopmat32`, then `coopmat16`, then scalar. `bench --path auto` also
measures `coopmat32-wide`, `coopmat16` and scalar rows for comparison. The CLI only exposes
`auto`, `scalar` and `coopmat`; the wide and legacy paths are benchmark baselines.

Buffers use three memory kinds in `crates/rdna-latent-vk/src/gpu.rs`:

- `Memory::Upload`: `HOST_VISIBLE | HOST_COHERENT` for latents, weights, biases and LUTs.
- `Memory::Device`: `DEVICE_LOCAL` for decode output and packed output.
- `Memory::Readback`: `HOST_VISIBLE | HOST_CACHED` for staging readback.

PR #13 moved channel selection, packing and row flipping into `pack.comp` so the host copies
bytes instead of converting per pixel. One decode job serves every row band; only the origin
changes (`Job::set_origin_y`).

## CPU side

`rdna-latent` is the reference:

- `crates/rdna-latent/src/bc1.rs`: `.bc1` parser, BC1 block decode, clamp-to-edge bilinear sample.
- `crates/rdna-latent/src/bc6.rs`: `.bc6` parser and BC6H baseline decode via `bcn-decode`.
- `crates/rdna-latent/src/texbin.rs`: `.tex_bin` RGBA8 parser with mip offsets.
- `crates/rdna-latent/src/mlp.rs`: MLP parser, padding, checksum, f32 and f16-emulation decoders.
- `crates/rdna-latent/src/latent.rs`: latent sampling (12 values + LOD lane) and tile decode.
- `crates/rdna-latent/src/tsnc.rs`: `.tsnc` parser, writer, CPU decoder and sample decode.
- `crates/rdna-latent/src/material.rs`: channel order and mapping to the five source textures.

`bakeoff-cpu` is separate and not used by the decode path. It implements two gate models over
the same material (`blockgate` and `gate`); see `docs/GATE.md`.
