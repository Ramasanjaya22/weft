# weft

[![weft — 41 second product demo](video/weft-demo.webp)](video/weft-41s.mp4)

**Neural texture compression for PBR materials — encoder and decoder in Rust with Vulkan compute. Formerly rdna-latent (ntc-rs).**

weft packs a full material set (up to 13 PBR channels: base colour, normals, AO, roughness,
metalness, displacement, …) into a small `.tsnc` bundle — four BC1 latent planes plus a small fp16
MLP — and reconstructs every channel in a compute shader at sample time. No D3D12, no DirectX
Cooperative Vectors, no Python: `ash` + `VK_KHR_cooperative_matrix`, a scalar fallback, and a CPU
reference decoder for verification.

![Lit render on brick_wall_09: source, TSNC HIGH, and a BC5 normal layout at similar size](docs/img/rd-brick-wall.webp)

*`brick_wall_09` (Poly Haven, 2048×2048, 13 channels), lit render. **Source** · **TSNC HIGH**:
6.99 MB, 37.88 dB PSNR, FLIP 0.0475 · **BC5 layout** at similar size: 7.35 MB, 35.62 dB, FLIP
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
| **Encoder included** | `weft compress` trains a `.tsnc` from your textures on the GPU — LOW in 105 s, HIGH in 257 s on this card ([N-fix-low](docs/bible/reference/numbers.md#n-fix-low), [N-fix-high](docs/bible/reference/numbers.md#n-fix-high)) |
| **Deterministic** | the same input and preset give byte-identical `.tsnc` bytes (fixed-point gradients, fixed Adam dispatch) ([N-fix-det](docs/bible/reference/numbers.md#n-fix-det)) |
| **Flexible inputs** | rectangular / non-power-of-two PNG or JPEG up to a 4096 padded side; 1–12 varying channels ([N-fix-input](docs/bible/reference/numbers.md#n-fix-input)) |

Measured on an AMD Radeon RX 9060 XT (RDNA4, Navi 44) under RADV, Vulkan 1.4.363. Every number is
reproducible with the commands here; the full scoreboard is the
[bible](docs/bible/README.md) and [docs/bible/reference/numbers.md](docs/bible/reference/numbers.md).

## Quick start

Requirements: Rust toolchain; a Vulkan 1.3 device with `shaderFloat16` (the measured path is RDNA;
the scalar path runs without cooperative matrix); `git-lfs` for the reference data; `glslc` only if
you rebuild shaders. Compression takes PNG or JPEG textures of the same size: rectangular and
non-power-of-two sizes are clamp-padded to the next power-of-two square, and `weft decompress`
crops the output back to the original size recorded in `NAME.dims`.

```sh
cargo build --release -p weft-cli
./target/release/weft --help

# Compress your own material, then decode it back to PNGs.
./target/release/weft compress --preset high \
    --texture base=albedo.png --texture normal=normal.png --texture arm=arm.png \
    --out mat.tsnc
./target/release/weft decompress mat.tsnc --out decoded/

# Or start from the bundled 2K corpus material.
tools/fetch-bench-data.sh
./target/release/weft compress --material data/corpus/polyhaven/brick_wall_09 \
    --preset high --out brick.tsnc
```

Presets are `preview`, `low`, `medium` and `high`, plus two local options: `ultra` (four
full-resolution latents, 11.2 MB) and `wide` (64-wide MLP, same latent layout and bytes as
`high`). `--out NAME.tsnc` also writes `NAME.channels` (the output layout that `weft rd` and
`weft decompress` use) and `NAME.dims`. The encoder accepts 1 to 12 varying channels, pads the
result to the format's 16-channel layout, and is deterministic: two runs of the same command give
bit-identical `.tsnc` bytes (fixed-point gradient accumulation and a fixed Adam dispatch shape).

Reference data for the decoder benchmarks is not vendored:

```sh
tools/fetch-data.sh        # clones Intel's sample and pulls models/michel (~590 MiB)
```

## Results

### Rate-distortion

![Rate-distortion chart: PSNR and normal p99 vs bundle size on brick_wall_09](docs/img/rd-brick.svg)

`brick_wall_09`, 2048×2048, mip 0, all 13 channels. Fresh run on 2026-12-17 at `6e6bcb5` plus the deterministic fixed-point encoder,
RX 9060 XT; TSNC bundles trained by `weft compress` ([N-fix-low](docs/bible/reference/numbers.md#n-fix-low),
[N-fix-high](docs/bible/reference/numbers.md#n-fix-high), [N-fix-bd](docs/bible/reference/numbers.md#n-fix-bd)).

| curve | point | bytes | PSNR (dB) | normal p99 (deg) | FLIP lit (mean) |
|---|---|---:|---:|---:|---:|
| TSNC | LOW | 3,715,327 | 35.265 | 15.90 | 0.0608 |
| TSNC | MEDIUM | 6,470,207 | 37.540 | 11.82 | 0.0497 |
| TSNC | HIGH | 6,994,495 | 37.881 | 11.12 | 0.0475 |
| BC5 layout | normal 2048² + rest 724² | 7,347,712 | 35.624 | 5.83 | 0.0486 |
| BC5 layout | normal 2048² + rest 512² | 6,466,312 | 34.948 | 5.83 | 0.0573 |
| BC1/BC4 | 2048² | 22,369,728 | 45.282 | 2.88 | 0.0249 |

Against the BC5 layout, TSNC's BD-rate is **−45.2% at equal PSNR** and **−17.9% at equal FLIP**;
the baseline `.tsnc` loses on normal p99 ([N-fix-bd](docs/bible/reference/numbers.md#n-fix-bd)); the
opt-in extended bundle below (direct normal plane, full mip chain) beats the BC5 layout on PSNR,
p99 and FLIP at fewer bytes on brick_wall_09 ([N-np03-brick](docs/bible/reference/numbers.md#n-np03-brick)). The
chart and the table both come from one command, and `tools/rd-chart.mjs` redraws the SVG from any
`weft rd` table:

```sh
./target/release/weft rd --material brick_wall_09 \
    --tsnc low=brick_low.tsnc --tsnc medium=brick_medium.tsnc --tsnc high=brick_high.tsnc \
    --channels "$(cat brick_high.channels)" --bc-sides 2048 --bc5 2048:724,2048:512 --flip \
    | node tools/rd-chart.mjs docs/img/rd-brick.svg
```

The lit-render PNGs behind the hero image come from the same command with `--render DIR`; source,
`high` and `bc5-n2048-r724` are composed and labelled with ImageMagick.

### Decode speed

`weft bench --iterations 200`, 4096×4096 mip 0, 16 output channels, warm median, RX 9060 XT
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
([N-readme-speedup](docs/bible/reference/numbers.md#n-readme-speedup)). `weft verify --tile 128`
passes every comparison under the 1e-3 bar; GPU coopmat vs CPU f32 is 0.000928
([N-readme-verify](docs/bible/reference/numbers.md#n-readme-verify)).

### Sample-time decode

`weft tsnc-bench` on Intel's 4096² `test1.tsnc`, 2560×1440 plane view, 30 warm-up + median of 5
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
Regenerate with `weft tsnc-bench --out docs/img`.

## How it works

1. **Train — `weft compress`.** Four BC1 latent planes and a small fp16 MLP are trained on the GPU
   with Intel's own training kernels, shipped as committed SPIR-V (no `dxc` toolchain needed).
   Presets differ in latent resolution, network width and training length. Gradients accumulate
   as fixed-point `int32` with `InterlockedAdd`, so the same input gives the same bundle on every
   run.
2. **Store — `.tsnc`.** The bundle holds the four BC1 latent planes plus the MLP weights; the
   whole file is the size in the tables above (3.7–7.0 MB for a 2K material). It reconstructs up
   to 13 material channels from 1–12 varying inputs.
3. **Decode — Vulkan compute.** `weft-vk` samples the latents and runs the MLP in one
   dispatch. The fast path uses `VK_KHR_cooperative_matrix` (`coopmat32`: 32×32 tiles, f32 latents
   in LDS, weights in registers); the scalar path is the fallback. `weft` is the CPU
   reference decoder and the reader for `.bc1`, `.bc6`, `.tex_bin` and `.tsnc`.
4. **Verify.** `weft verify` cross-checks CPU f32, CPU f16 emulation, GPU scalar and GPU coopmat on
   real tiles. Every performance claim in this README has a command and a row in
   [docs/bible/reference/numbers.md](docs/bible/reference/numbers.md).

## CLI

`weft` ships every tool the project uses:

| command | what it does |
|---|---|
| `compress`, `decompress` | train a `.tsnc` on the GPU; decode a bundle to PNGs on the CPU |
| `rd` | rate-distortion points of `.tsnc` bundles and BC layouts, BD-rate, `--flip`, `--render` |
| `bench`, `tsnc-bench`, `decode` | decode throughput, sample-time decode, single-material decode to PPM/PFM/EXR |
| `verify`, `compare` | GPU/CPU accuracy cross-checks; size and quality against uncompressed and BC6H |
| `probe`, `mlp-info` | device/extension/cooperative-matrix report; parsed MLP header and checksum |
| `bakeoff`, `corpus`, `tsnc-quality` | representation bake-off, corpus tables, PSNR against source textures |

Full flags and examples: [docs/bible/reference/cli.md](docs/bible/reference/cli.md).

## Godot 4 vertical slice

`slice/` is a working adoption prototype: `weft import --material FOLDER --out NAME.weft`
trains a 4K material into one container, `weft godot-export` writes a flat GPU cache, and a Godot
4.8 scene decodes it with a compute shader onto a lit, moving camera. See
[slice/README.md](slice/README.md) for the under-10-minute quickstart and measured numbers.
A minimal C ABI (`weft_version`, `weft_channels`, `weft_decode_mip`) lives in
`crates/weft-ffi` with `include/weft.h`.

## Interoperability and standardisation

- Specification v1: [docs/spec/weft-v1.md](docs/spec/weft-v1.md).

- Engine-native **DDS cache** for Unreal/Unity pipelines: `weft dds-cache input.weft out_dir` writes
  BC1/BC5/BC4 DDS with the full mip chain (4K brick: 44,739,740 B BC vs 268,435,452 B RGBA8 mips for
  the 3 render maps). Batch converter in `integrations/unreal/`.
- **Conformance vector v1** in `conformance/`: `weft conformance check conformance --gpu`.
- **FidelityFX** prototype in `integrations/fidelityfx/` (HLSL kernel + adapter header; SDK 2.4.0
  backends are Windows-only, see its README).
- Unity wrapper in `integrations/unity/` (uncompiled prototype).

## Crates

| crate | contents |
|---|---|
| `crates/weft` | `.bc1`, `.bc6`, `.tex_bin` and `.tsnc` parsers, BC1/BC6H block decode, clamp-to-edge bilinear sampling, reference MLP decoder (f32 and f16-emulated accumulation) |
| `crates/weft-vk` | `ash` compute backends: `scalar`, `coopmat16`, `coopmat32` (32×32 tiles, f32 latents in LDS, weights in registers) |
| `crates/weft-encode` | `compress` (GPU training, four presets) and `decompress` (CPU reference) for `.tsnc` bundles; [README](crates/weft-encode/README.md) |
| `crates/weft-cli` | the `weft` binary, including `import` and `godot-export` |
| `crates/weft-ffi` | C ABI shared library (`libweft_ffi.so`) and header |
| `lab/*` | experiments that are **not** part of the product (`bc-lossless`, `context-mixer`, `bc-lossless-exp`, `bakeoff-cpu`, `spv-dispatch`); negative results and the route-A trainer lab stay for the record |

## Quality and limits

On six CC0 materials, against a **BC5 normal layout** at similar bytes, the baseline `.tsnc`
encoder wins on pooled PSNR and on FLIP of a lit render, and loses on worst-case normal error
(normal p99), most visibly on sharp normal detail seen close up. Against plain **BC1/BC4** the
baseline wins on all three on most materials. The opt-in **extended bundle** (NP03) stores a direct
normal plane instead: BC4 3-bit blocks, with the worst 10% of blocks upgraded to 4-bit indices,
Z rebuilt, full 12-level mip chain. At 9,491,172 B against the BC5 layout at 9,538,912 B it wins
PSNR, normal p99 and FLIP on brick_wall_09, metal_plate_02, aerial_rocks_02, blue_painted_planks
and brushed_concrete; green_metal_rust ties on p99 and wins FLIP but loses 0.95 dB of PSNR
([N-np03-brick](docs/bible/reference/numbers.md#n-np03-brick),
[N-np03-rust](docs/bible/reference/numbers.md#n-np03-rust)). Two encodes are bit-identical and the
Vulkan decode matches the CPU reference below 1e-3
([N-np03-gpu](docs/bible/reference/numbers.md#n-np03-gpu)); `tools/np03-eval.sh` reproduces it. `weft container pack`
puts the `.tsnc` and the plane in one `.weft` file for 125 extra bytes
([N-tsnx-size](docs/bible/reference/numbers.md#n-tsnx-size)).
`--prefer-normals` trades PSNR and FLIP for better normal p99; it is opt-in. The
Two optional presets test the normal trade-off directly: `ultra` adds latent capacity
(11.19 MB, 38.98 dB, 9.51 deg) and `wide` widens the MLP (7.00 MB, 38.22 dB, 10.61 deg);
neither closes normal p99 against the 5.83 deg BC5 layout ([N-fix-ultra](docs/bible/reference/numbers.md#n-fix-ultra)).
A pre-registered normal-p99 check (2026-12-17) found no recipe that closes the gap: the best was
`ultra --prefer-normals` at 35.805 dB / 8.04 deg / FLIP 0.0536 (11.19 MB) against 35.624 dB /
5.83 deg / 0.0486 at 7.35 MB for the BC5 layout; XY-only storage, Z rebuild after decode, the
wider MLP and normal-weighted LOW all failed ([N-exp-ultra-pref](docs/bible/reference/numbers.md#n-exp-ultra-pref)).
The opt-in extended bundle (NP03: direct normal plane, adaptive 3-bit/4-bit blocks, full mip chain)
does beat the BC5 layout on five of six materials at fewer bytes, and fails PSNR on one
([N-np03-rust](docs/bible/reference/numbers.md#n-np03-rust)); the all-4-bit mip0 prototype's
equal-byte claim was corrected (see decisions.md). The
held-out check, the negative results (L2 on normals does nothing; more latent resolution alone
does not close the normal tail) and every decision live in
[docs/bible/decisions.md](docs/bible/decisions.md). Here the measurements and the format notes
stand on their own: every claim is a command you can rerun on your own GPU.

Limits ([CHANGELOG.md](CHANGELOG.md)): inputs are padded to a square power-of-two working size of
at most 4096 per side; 1 to 12 varying channels; training still needs float atomics for the
backward pass on the GPU (the gradient store itself is fixed-point); tested on one GPU
(RX 9060 XT) with RADV on Linux — other Vulkan 1.3 devices with float atomics should work and
are unmeasured; not published to crates.io.

## Data and corpus

The reference assets are not vendored. `tools/fetch-data.sh` clones Intel's archived sample and
pulls `models/michel` (~590 MiB), exposing `data/models/michel`. For real materials:

```sh
tools/fetch-bench-data.sh      # 36 CC0 assets (Poly Haven + ambientCG), 2K standard + four 4K, ~1.1 GiB
cargo run --release -p weft-cli -- corpus --markdown --out docs/CORPUS.md
```

Pinned URLs, checksums and sizes are in `tools/corpus-manifest.tsv`; authors, licenses and source
pages in [docs/data-sources.md](docs/data-sources.md); the generated table in
[docs/CORPUS.md](docs/CORPUS.md). Corpus data stays out of git under `data/corpus`. Every command
resolves the data root from `$WEFT_DATA`, then `./data`, then `<workspace>/data`.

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

v0.2.1, encoder and decoder. Entry points:

- [docs/bible/README.md](docs/bible/README.md) — full scoreboard, architecture, concepts, kernels
- [docs/bible/reference/numbers.md](docs/bible/reference/numbers.md) — every measured number and its command
- [docs/bible/decisions.md](docs/bible/decisions.md) — what was tried, kept or rejected
- [docs/RESULTS.md](docs/RESULTS.md), [docs/HANDOFF.md](docs/HANDOFF.md), [docs/GATE.md](docs/GATE.md) — measurement notes and the lab record

## Demo video

Animated preview above (3 MB WebP); full 41 s cut: [`video/weft-41s.mp4`](video/weft-41s.mp4) (white/black/red, CC0 music).

## License

MIT, matching the upstream sample. The reference data keeps its own license under the fetched
sample. Not affiliated with or endorsed by AMD. AMD and RDNA are trademarks of Advanced Micro
Devices, Inc.
