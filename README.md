# rdna-latent

**Neural texture compression for PBR materials on AMD RDNA — encoder and decoder in Rust with Vulkan compute.**

rdna-latent packs a full material set (up to 13 PBR channels: base colour, normals, AO, roughness,
metalness, displacement, …) into a small `.tsnc` bundle — four BC1 latent planes plus a small fp16
MLP — and reconstructs every channel in a compute shader at sample time. No D3D12, no DirectX
Cooperative Vectors, no Python: `ash` + `VK_KHR_cooperative_matrix`, a scalar fallback, and a CPU
reference decoder for verification.

![Lit render on brick_wall_09: source, TSNC HIGH, and a BC5 normal layout at similar size](docs/img/rd-brick-wall.webp)

*`brick_wall_09` (Poly Haven, 2048×2048, 13 channels), lit render. **Source** · **TSNC HIGH**:
6.99 MB, 37.90 dB PSNR, FLIP 0.0478 · **BC5 layout** at similar size: 7.35 MB, 35.62 dB, FLIP
0.0486. TSNC wins pooled PSNR and perceptual FLIP; the BC5 layout keeps the sharper normals (5.83°
vs 11.06° normal p99) — see [Quality and limits](#quality-and-limits).*

## Why it matters

| | |
|---|---|
| **Compression** | 27,985,800 B vs 447,392,580 B RGBA8 — **15.99× smaller** for the 13-channel reference set ([N-readme-compare](docs/bible/reference/numbers.md#n-readme-compare)) |
| **Quality** | 33.108 dB PSNR on the reference set ([N-readme-compare](docs/bible/reference/numbers.md#n-readme-compare)) |
| **Fast decode** | **6.362 ms** for a 4096² × 16-channel material, **32.40 TFLOP/s** on an RX 9060 XT; **4.62×** over the scalar kernel ([N-readme-bench](docs/bible/reference/numbers.md#n-readme-bench)) |
| **Sample-time decode** | **0.637 ms** for a 2560×1440 plane view (f32 accumulation) ([N-readme-tsnc-plane](docs/bible/reference/numbers.md#n-readme-tsnc-plane)) |
| **Fidelity** | GPU vs CPU reference: **0.000928** max abs error, under the 1e-3 bar ([N-readme-verify](docs/bible/reference/numbers.md#n-readme-verify)) |
| **Encoder included** | `rdtx compress` trains a `.tsnc` from your textures on the GPU — HIGH preset in 262.8 s on this card ([N-readme-enc](docs/bible/reference/numbers.md#n-readme-enc)) |

Measured on an AMD Radeon RX 9060 XT (RDNA4, Navi 44) under RADV, Vulkan 1.4.363. Every number is
reproducible with the commands here; the full scoreboard is the
[bible](docs/bible/README.md) and [docs/bible/reference/numbers.md](docs/bible/reference/numbers.md).

## Quick start

Requirements: Rust toolchain; a Vulkan 1.3 device with `shaderFloat16` (the measured path is RDNA;
the scalar path runs without cooperative matrix); `git-lfs` for the reference data; `glslc` only if
you rebuild shaders. Inputs for compression are square power-of-two PNG or JPEG textures.

```sh
cargo build --release -p rdna-latent-cli
./target/release/rdtx --help

# Compress your own material, then decode it back to PNGs.
./target/release/rdtx compress --preset high \
    --texture base=albedo.png --texture normal=normal.png --texture arm=arm.png \
    --out mat.tsnc
./target/release/rdtx decompress mat.tsnc --out decoded/

# Or start from the bundled 2K corpus material.
tools/fetch-bench-data.sh
./target/release/rdtx compress --material data/corpus/polyhaven/brick_wall_09 \
    --preset high --out brick.tsnc
```

Presets are `preview`, `low`, `medium` and `high`. `--out NAME.tsnc` also writes `NAME.channels`,
the output layout that `rdtx rd` and `rdtx decompress` use. The encoder handles 4 to 12 varying
channels and pads the result to the format's 16-channel layout.

Reference data for the decoder benchmarks is not vendored:

```sh
tools/fetch-data.sh        # clones Intel's sample and pulls models/michel (~590 MiB)
```

## Results

### Rate-distortion

![Rate-distortion chart: PSNR and normal p99 vs bundle size on brick_wall_09](docs/img/rd-brick.svg)

`brick_wall_09`, 2048×2048, mip 0, all 13 channels. Fresh run on 2026-12-17 at commit `6e6bcb5`,
RX 9060 XT; TSNC bundles trained by `rdtx compress` ([N-readme-rd-brick](docs/bible/reference/numbers.md#n-readme-rd-brick),
[N-readme-rd-bc5](docs/bible/reference/numbers.md#n-readme-rd-bc5)).

| curve | point | bytes | PSNR (dB) | normal p99 (deg) | FLIP lit (mean) |
|---|---|---:|---:|---:|---:|
| TSNC | LOW | 3,715,327 | 35.354 | 15.64 | 0.0600 |
| TSNC | MEDIUM | 6,470,207 | 37.574 | 11.70 | 0.0498 |
| TSNC | HIGH | 6,994,495 | 37.900 | 11.06 | 0.0478 |
| BC5 layout | normal 2048² + rest 724² | 7,347,712 | 35.624 | 5.83 | 0.0486 |
| BC5 layout | normal 2048² + rest 512² | 6,466,312 | 34.948 | 5.83 | 0.0573 |
| BC1/BC4 | 2048² | 22,369,728 | 45.282 | 2.88 | 0.0249 |

Against the BC5 layout, TSNC's BD-rate is **−46.3% at equal PSNR** and **−20.4% at equal FLIP**;
it loses on normal p99 ([N-readme-rd-bd](docs/bible/reference/numbers.md#n-readme-rd-bd)). The
chart and the table both come from one command, and `tools/rd-chart.mjs` redraws the SVG from any
`rdtx rd` table:

```sh
./target/release/rdtx rd --material brick_wall_09 \
    --tsnc low=brick_low.tsnc --tsnc medium=brick_medium.tsnc --tsnc high=brick_high.tsnc \
    --channels "$(cat brick_high.channels)" --bc-sides 2048 --bc5 2048:724,2048:512 --flip \
    | node tools/rd-chart.mjs docs/img/rd-brick.svg
```

The lit-render PNGs behind the hero image come from the same command with `--render DIR`; source,
`high` and `bc5-n2048-r724` are composed and labelled with ImageMagick.

### Decode speed

`rdtx bench --iterations 200`, 4096×4096 mip 0, 16 output channels, warm median, RX 9060 XT
([N-readme-bench](docs/bible/reference/numbers.md#n-readme-bench)):

| path | accum | GPU ms | TFLOP/s | 1080p ms | latent MiB/s |
|---|---|---:|---:|---:|---:|
| scalar | f32 | 29.416 | 7.01 | 3.636 | 680.7 |
| coopmat16 | f32 | 23.105 | 8.92 | 2.856 | 866.6 |
| coopmat32-wide | f32 | 11.188 | 18.43 | 1.383 | 1789.7 |
| **coopmat32** | **f32** | **6.362** | **32.40** | **0.786** | **3147.2** |
| coopmat32 | f16 | 6.540 | 31.52 | 0.808 | 3061.4 |
| coopmat32 | unorm8 | 6.365 | 32.39 | 0.787 | 3145.5 |

`coopmat32` is 4.62× faster than scalar, 3.63× over coopmat16 and 1.76× over wide
([N-readme-speedup](docs/bible/reference/numbers.md#n-readme-speedup)). `rdtx verify --tile 128`
passes every comparison under the 1e-3 bar; GPU coopmat vs CPU f32 is 0.000928
([N-readme-verify](docs/bible/reference/numbers.md#n-readme-verify)).

### Sample-time decode

`rdtx tsnc-bench` on Intel's 4096² `test1.tsnc`, 2560×1440 plane view, 30 warm-up + median of 5
([N-readme-tsnc-plane](docs/bible/reference/numbers.md#n-readme-tsnc-plane),
[N-readme-tsnc-acc](docs/bible/reference/numbers.md#n-readme-tsnc-acc)):

| view | fetch only | f16 acc | f32 acc |
|---|---:|---:|---:|
| plane | 0.421 ms | 0.602 ms | 0.637 ms |
| mip0 1:1 | 0.444 ms | 0.626 ms | 0.654 ms |
| mip0 random | 1.410 ms | 1.403 ms | 1.384 ms |

![GPU decode of Intel's test1.tsnc (f32 accumulation) next to the CPU reference and their 32× difference](docs/img/tsnc-plane-compare.webp)

GPU decode, CPU reference and their 32× difference, one row per output texture. On the plane view
the f32 default is 0.000001 max abs against CPU (f16: 0.005236) and costs +0.036 ms over f16.
Regenerate with `rdtx tsnc-bench --out docs/img`.

## How it works

1. **Train — `rdtx compress`.** Four BC1 latent planes and a small fp16 MLP are trained on the GPU
   with Intel's own training kernels, shipped as committed SPIR-V (no `dxc` toolchain needed).
   Presets differ in latent resolution and training length.
2. **Store — `.tsnc`.** The bundle holds the four BC1 latent planes plus the MLP weights; the
   whole file is the size in the tables above (3.7–7.0 MB for a 2K material). It reconstructs up
   to 13 material channels from 4–12 varying inputs.
3. **Decode — Vulkan compute.** `rdna-latent-vk` samples the latents and runs the MLP in one
   dispatch. The fast path uses `VK_KHR_cooperative_matrix` (`coopmat32`: 32×32 tiles, f32 latents
   in LDS, weights in registers); the scalar path is the fallback. `rdna-latent` is the CPU
   reference decoder and the reader for `.bc1`, `.bc6`, `.tex_bin` and `.tsnc`.
4. **Verify.** `rdtx verify` cross-checks CPU f32, CPU f16 emulation, GPU scalar and GPU coopmat on
   real tiles. Every performance claim in this README has a command and a row in
   [docs/bible/reference/numbers.md](docs/bible/reference/numbers.md).

## CLI

`rdtx` ships every tool the project uses:

| command | what it does |
|---|---|
| `compress`, `decompress` | train a `.tsnc` on the GPU; decode a bundle to PNGs on the CPU |
| `rd` | rate-distortion points of `.tsnc` bundles and BC layouts, BD-rate, `--flip`, `--render` |
| `bench`, `tsnc-bench`, `decode` | decode throughput, sample-time decode, single-material decode to PPM/PFM/EXR |
| `verify`, `compare` | GPU/CPU accuracy cross-checks; size and quality against uncompressed and BC6H |
| `probe`, `mlp-info` | device/extension/cooperative-matrix report; parsed MLP header and checksum |
| `bakeoff`, `corpus`, `tsnc-quality` | representation bake-off, corpus tables, PSNR against source textures |

Full flags and examples: [docs/bible/reference/cli.md](docs/bible/reference/cli.md).

## Crates

| crate | contents |
|---|---|
| `crates/rdna-latent` | `.bc1`, `.bc6`, `.tex_bin` and `.tsnc` parsers, BC1/BC6H block decode, clamp-to-edge bilinear sampling, reference MLP decoder (f32 and f16-emulated accumulation) |
| `crates/rdna-latent-vk` | `ash` compute backends: `scalar`, `coopmat16`, `coopmat32` (32×32 tiles, f32 latents in LDS, weights in registers) |
| `crates/rdna-latent-encode` | `compress` (GPU training, four presets) and `decompress` (CPU reference) for `.tsnc` bundles; [README](crates/rdna-latent-encode/README.md) |
| `crates/rdna-latent-cli` | the `rdtx` binary |
| `lab/*` | experiments that are **not** part of the product (`bc-lossless`, `context-mixer`, `bc-lossless-exp`, `bakeoff-cpu`, `spv-dispatch`); negative results and the route-A trainer lab stay for the record |

## Quality and limits

On six CC0 materials, against a **BC5 normal layout** at similar bytes, the encoder wins on pooled
PSNR and on FLIP of a lit render, and **loses on worst-case normal error (normal p99)**, most
visibly on sharp normal detail seen close up. Against plain **BC1/BC4** it wins on all three on
most materials. `--prefer-normals` trades PSNR and FLIP for better normal p99; it is opt-in. The
held-out check, the negative results (L2 on normals does nothing; the normal gap is a capacity
limit of the four shared latents) and every decision live in
[docs/bible/decisions.md](docs/bible/decisions.md). What this does that Intel's SDK cannot, and
where Intel is still ahead: [docs/VS-INTEL.md](docs/VS-INTEL.md).

Limits of the shipped v0.1.0 ([CHANGELOG.md](CHANGELOG.md)): square power-of-two inputs, 4 to 12
varying channels; training uses float atomics so two runs are close but not bit-identical; tested
on one GPU (RX 9060 XT) with RADV on Linux — other Vulkan 1.3 devices with float atomics should
work and are unmeasured; not published to crates.io.

## Data and corpus

The reference assets are not vendored. `tools/fetch-data.sh` clones Intel's archived sample and
pulls `models/michel` (~590 MiB), exposing `data/models/michel`. For real materials:

```sh
tools/fetch-bench-data.sh      # 36 CC0 assets (Poly Haven + ambientCG), 2K standard + four 4K, ~1.1 GiB
cargo run --release -p rdna-latent-cli -- corpus --markdown --out docs/CORPUS.md
```

Pinned URLs, checksums and sizes are in `tools/corpus-manifest.tsv`; authors, licenses and source
pages in [docs/data-sources.md](docs/data-sources.md); the generated table in
[docs/CORPUS.md](docs/CORPUS.md). Corpus data stays out of git under `data/corpus`. Every command
resolves the data root from `$RDNA_LATENT_DATA`, then `./data`, then `<workspace>/data`.

<details>
<summary>Container notes</summary>

- `.bc1` header is 20 bytes (`blocks_w, blocks_h, mip_count_field, f32 uv_x, f32 uv_y`). The
  loader's mip count is `max(1, field - 2)`, but the shipped payloads carry the full chain down to
  1×1. The parser derives the present level count from the file size and the mip-chain sum instead
  of trusting the field.
- `.tex_bin` is `[width, height, depth, mip_count, format, type]` (six u32), then a `size_t`
  **byte** count and raw RGBA8. For `tex0.tex_bin`: `4096, 4096, 1, 13, 9, 2`, 89,478,484 payload
  bytes = `4 * sum(mip texels)`. The parser checks both equalities.
- `.bc6` is `[blocks_w, blocks_h, mip_count]` plus a BC6H (UF16) payload. It is the size and
  optional quality baseline, not the ground truth.

</details>

## Status and docs

v0.1.0, encoder and decoder. Entry points:

- [docs/bible/README.md](docs/bible/README.md) — full scoreboard, architecture, concepts, kernels
- [docs/bible/reference/numbers.md](docs/bible/reference/numbers.md) — every measured number and its command
- [docs/bible/decisions.md](docs/bible/decisions.md) — what was tried, kept or rejected
- [docs/VS-INTEL.md](docs/VS-INTEL.md) — comparison with Intel's SDK
- [docs/RESULTS.md](docs/RESULTS.md), [docs/HANDOFF.md](docs/HANDOFF.md), [docs/GATE.md](docs/GATE.md) — measurement notes and the lab record

## License

MIT, matching the upstream sample. The reference data keeps its own license under the fetched
sample. Not affiliated with or endorsed by AMD. AMD and RDNA are trademarks of Advanced Micro
Devices, Inc.
