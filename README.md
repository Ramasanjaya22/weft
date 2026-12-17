<h1 align="center">weft</h1>

<p align="center"><a href="video/weft-41s.mp4"><img src="video/weft-demo.webp" alt="weft — 41 second product demo" width="720"></a></p>

<p align="justify"><strong>Neural texture compression for PBR materials — encoder and decoder in Rust with Vulkan compute. Formerly rdna-latent (ntc-rs).</strong></p>

<p align="justify">weft packs a full material set (up to 13 PBR channels: base colour, normals, AO, roughness, metalness, displacement, …) into a small <code>.tsnc</code> bundle — four BC1 latent planes plus a small fp16 MLP — and reconstructs every channel in a compute shader at sample time. No D3D12, no DirectX Cooperative Vectors, no Python: <code>ash</code> + <code>VK_KHR_cooperative_matrix</code>, a scalar fallback, and a CPU reference decoder for verification.</p>

<p align="center"><img src="docs/img/rd-brick-wall.webp" alt="Lit render on brick_wall_09: source, TSNC HIGH, and a BC5 normal layout at similar size" style="max-width: 100%;"></p>

<p align="justify"><em><code>brick_wall_09</code> (Poly Haven, 2048×2048, 13 channels), lit render. <strong>Source</strong> · <strong>TSNC HIGH</strong>: 6.99 MB, 37.88 dB PSNR, FLIP 0.0475 · <strong>BC5 layout</strong> at similar size: 7.35 MB, 35.62 dB, FLIP 0.0486. TSNC wins pooled PSNR and perceptual FLIP; the BC5 layout keeps the sharper normals (5.83° vs 11.06° normal p99) — see <a href="#quality-and-limits">Quality and limits</a>.</em></p>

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

<p align="justify">Measured on an AMD Radeon RX 9060 XT (RDNA4, Navi 44) under RADV, Vulkan 1.4.363. Every number is reproducible with the commands here; the full scoreboard is the <a href="docs/bible/README.md">bible</a> and <a href="docs/bible/reference/numbers.md">docs/bible/reference/numbers.md</a>.</p>

## Quick start

<p align="justify">Requirements: Rust toolchain; a Vulkan 1.3 device with <code>shaderFloat16</code> (the measured path is RDNA; the scalar path runs without cooperative matrix); <code>git-lfs</code> for the reference data; <code>glslc</code> only if you rebuild shaders. Compression takes PNG or JPEG textures of the same size: rectangular and non-power-of-two sizes are clamp-padded to the next power-of-two square, and <code>weft decompress</code> crops the output back to the original size recorded in <code>NAME.dims</code>.</p>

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

<p align="justify">Presets are <code>preview</code>, <code>low</code>, <code>medium</code> and <code>high</code>, plus two local options: <code>ultra</code> (four full-resolution latents, 11.2 MB) and <code>wide</code> (64-wide MLP, same latent layout and bytes as <code>high</code>). <code>--out NAME.tsnc</code> also writes <code>NAME.channels</code> (the output layout that <code>weft rd</code> and <code>weft decompress</code> use) and <code>NAME.dims</code>. The encoder accepts 1 to 12 varying channels, pads the result to the format's 16-channel layout, and is deterministic: two runs of the same command give bit-identical <code>.tsnc</code> bytes (fixed-point gradient accumulation and a fixed Adam dispatch shape).</p>

<p align="justify">Reference data for the decoder benchmarks is not vendored:</p>

```sh
tools/fetch-data.sh        # clones Intel's sample and pulls models/michel (~590 MiB)
```

## Results

### Rate-distortion

<p align="center"><img src="docs/img/rd-brick.svg" alt="Rate-distortion chart: PSNR and normal p99 vs bundle size on brick_wall_09" style="max-width: 100%;"></p>

<p align="justify"><code>brick_wall_09</code>, 2048×2048, mip 0, all 13 channels. Fresh run on 2026-12-17 at <code>6e6bcb5</code> plus the deterministic fixed-point encoder, RX 9060 XT; TSNC bundles trained by <code>weft compress</code> (<a href="docs/bible/reference/numbers.md#n-fix-low">N-fix-low</a>, <a href="docs/bible/reference/numbers.md#n-fix-high">N-fix-high</a>, <a href="docs/bible/reference/numbers.md#n-fix-bd">N-fix-bd</a>).</p>

| curve | point | bytes | PSNR (dB) | normal p99 (deg) | FLIP lit (mean) |
|---|---|---:|---:|---:|---:|
| TSNC | LOW | 3,715,327 | 35.265 | 15.90 | 0.0608 |
| TSNC | MEDIUM | 6,470,207 | 37.540 | 11.82 | 0.0497 |
| TSNC | HIGH | 6,994,495 | 37.881 | 11.12 | 0.0475 |
| BC5 layout | normal 2048² + rest 724² | 7,347,712 | 35.624 | 5.83 | 0.0486 |
| BC5 layout | normal 2048² + rest 512² | 6,466,312 | 34.948 | 5.83 | 0.0573 |
| BC1/BC4 | 2048² | 22,369,728 | 45.282 | 2.88 | 0.0249 |

<p align="justify">Against the BC5 layout, TSNC's BD-rate is <strong>−45.2% at equal PSNR</strong> and <strong>−17.9% at equal FLIP</strong>; the baseline <code>.tsnc</code> loses on normal p99 (<a href="docs/bible/reference/numbers.md#n-fix-bd">N-fix-bd</a>); the opt-in extended bundle below (direct normal plane, full mip chain) beats the BC5 layout on PSNR, p99 and FLIP at fewer bytes on brick_wall_09 (<a href="docs/bible/reference/numbers.md#n-np03-brick">N-np03-brick</a>). The chart and the table both come from one command, and <code>tools/rd-chart.mjs</code> redraws the SVG from any <code>weft rd</code> table:</p>

```sh
./target/release/weft rd --material brick_wall_09 \
    --tsnc low=brick_low.tsnc --tsnc medium=brick_medium.tsnc --tsnc high=brick_high.tsnc \
    --channels "$(cat brick_high.channels)" --bc-sides 2048 --bc5 2048:724,2048:512 --flip \
    | node tools/rd-chart.mjs docs/img/rd-brick.svg
```

<p align="justify">The lit-render PNGs behind the hero image come from the same command with <code>--render DIR</code>; source, <code>high</code> and <code>bc5-n2048-r724</code> are composed and labelled with ImageMagick.</p>

### Decode speed

<p align="justify"><code>weft bench --iterations 200</code>, 4096×4096 mip 0, 16 output channels, warm median, RX 9060 XT (<a href="docs/bible/reference/numbers.md#n-readme-bench">N-readme-bench</a>):</p>

| path | accum | GPU ms | TFLOP/s | 1080p ms | latent MiB/s |
|---|---|---:|---:|---:|---:|
| scalar | f32 | 29.416 | 7.01 | 3.636 | 680.7 |
| coopmat16 | f32 | 23.105 | 8.92 | 2.856 | 866.6 |
| coopmat32-wide | f32 | 11.188 | 18.43 | 1.383 | 1789.7 |
| **coopmat32** | **f32** | **6.362** | **32.40** | **0.786** | **3147.2** |
| coopmat32 | f16 | 6.540 | 31.52 | 0.808 | 3061.4 |
| coopmat32 | unorm8 | 6.365 | 32.39 | 0.787 | 3145.5 |

<p align="justify"><code>coopmat32</code> is 4.62× faster than scalar, 3.63× over coopmat16 and 1.76× over wide (<a href="docs/bible/reference/numbers.md#n-readme-speedup">N-readme-speedup</a>). <code>weft verify --tile 128</code> passes every comparison under the 1e-3 bar; GPU coopmat vs CPU f32 is 0.000928 (<a href="docs/bible/reference/numbers.md#n-readme-verify">N-readme-verify</a>).</p>

### Sample-time decode

<p align="justify"><code>weft tsnc-bench</code> on Intel's 4096² <code>test1.tsnc</code>, 2560×1440 plane view, 30 warm-up + median of 5 (<a href="docs/bible/reference/numbers.md#n-readme-tsnc-plane">N-readme-tsnc-plane</a>, <a href="docs/bible/reference/numbers.md#n-readme-tsnc-acc">N-readme-tsnc-acc</a>):</p>

| view | fetch only | f16 acc | f32 acc |
|---|---:|---:|---:|
| plane | 0.421 ms | 0.602 ms | 0.637 ms |
| mip0 1:1 | 0.444 ms | 0.626 ms | 0.654 ms |
| mip0 random | 1.410 ms | 1.403 ms | 1.384 ms |

<p align="center"><img src="docs/img/tsnc-plane-compare.webp" alt="GPU decode of Intel's test1.tsnc (f32 accumulation) next to the CPU reference and their 32× difference" style="max-width: 100%;"></p>

<p align="justify">GPU decode, CPU reference and their 32× difference, one row per output texture. On the plane view the f32 default is 0.000001 max abs against CPU (f16: 0.005236) and costs +0.036 ms over f16. Regenerate with <code>weft tsnc-bench --out docs/img</code>.</p>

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

<p align="justify"><code>weft</code> ships every tool the project uses:</p>

| command | what it does |
|---|---|
| `compress`, `decompress` | train a `.tsnc` on the GPU; decode a bundle to PNGs on the CPU |
| `rd` | rate-distortion points of `.tsnc` bundles and BC layouts, BD-rate, `--flip`, `--render` |
| `bench`, `tsnc-bench`, `decode` | decode throughput, sample-time decode, single-material decode to PPM/PFM/EXR |
| `verify`, `compare` | GPU/CPU accuracy cross-checks; size and quality against uncompressed and BC6H |
| `probe`, `mlp-info` | device/extension/cooperative-matrix report; parsed MLP header and checksum |
| `bakeoff`, `corpus`, `tsnc-quality` | representation bake-off, corpus tables, PSNR against source textures |

<p align="justify">Full flags and examples: <a href="docs/bible/reference/cli.md">docs/bible/reference/cli.md</a>.</p>

## Godot 4 vertical slice

<p align="justify"><code>slice/</code> is a working adoption prototype: <code>weft import --material FOLDER --out NAME.weft</code> trains a 4K material into one container, <code>weft godot-export</code> writes a flat GPU cache, and a Godot 4.8 scene decodes it with a compute shader onto a lit, moving camera. See <a href="slice/README.md">slice/README.md</a> for the under-10-minute quickstart and measured numbers. A minimal C ABI (<code>weft_version</code>, <code>weft_channels</code>, <code>weft_decode_mip</code>) lives in <code>crates/weft-ffi</code> with <code>include/weft.h</code>.</p>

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

<p align="justify">On six CC0 materials, against a <strong>BC5 normal layout</strong> at similar bytes, the baseline <code>.tsnc</code> encoder wins on pooled PSNR and on FLIP of a lit render, and loses on worst-case normal error (normal p99), most visibly on sharp normal detail seen close up. Against plain <strong>BC1/BC4</strong> the baseline wins on all three on most materials. The opt-in <strong>extended bundle</strong> (NP03) stores a direct normal plane instead: BC4 3-bit blocks, with the worst 10% of blocks upgraded to 4-bit indices, Z rebuilt, full 12-level mip chain. At 9,491,172 B against the BC5 layout at 9,538,912 B it wins PSNR, normal p99 and FLIP on brick_wall_09, metal_plate_02, aerial_rocks_02, blue_painted_planks and brushed_concrete; green_metal_rust ties on p99 and wins FLIP but loses 0.95 dB of PSNR (<a href="docs/bible/reference/numbers.md#n-np03-brick">N-np03-brick</a>, <a href="docs/bible/reference/numbers.md#n-np03-rust">N-np03-rust</a>). Two encodes are bit-identical and the Vulkan decode matches the CPU reference below 1e-3 (<a href="docs/bible/reference/numbers.md#n-np03-gpu">N-np03-gpu</a>); <code>tools/np03-eval.sh</code> reproduces it. <code>weft container pack</code> puts the <code>.tsnc</code> and the plane in one <code>.weft</code> file for 125 extra bytes (<a href="docs/bible/reference/numbers.md#n-tsnx-size">N-tsnx-size</a>). <code>--prefer-normals</code> trades PSNR and FLIP for better normal p99; it is opt-in. Two optional presets test the normal trade-off directly: <code>ultra</code> adds latent capacity (11.19 MB, 38.98 dB, 9.51 deg) and <code>wide</code> widens the MLP (7.00 MB, 38.22 dB, 10.61 deg); neither closes normal p99 against the 5.83 deg BC5 layout (<a href="docs/bible/reference/numbers.md#n-fix-ultra">N-fix-ultra</a>). A pre-registered normal-p99 check (2026-12-17) found no recipe that closes the gap: the best was <code>ultra --prefer-normals</code> at 35.805 dB / 8.04 deg / FLIP 0.0536 (11.19 MB) against 35.624 dB / 5.83 deg / 0.0486 at 7.35 MB for the BC5 layout; XY-only storage, Z rebuild after decode, the wider MLP and normal-weighted LOW all failed (<a href="docs/bible/reference/numbers.md#n-exp-ultra-pref">N-exp-ultra-pref</a>). The opt-in extended bundle (NP03: direct normal plane, adaptive 3-bit/4-bit blocks, full mip chain) does beat the BC5 layout on five of six materials at fewer bytes, and fails PSNR on one (<a href="docs/bible/reference/numbers.md#n-np03-rust">N-np03-rust</a>); the all-4-bit mip0 prototype's equal-byte claim was corrected (see decisions.md). The held-out check, the negative results (L2 on normals does nothing; more latent resolution alone does not close the normal tail) and every decision live in <a href="docs/bible/decisions.md">docs/bible/decisions.md</a>. Here the measurements and the format notes stand on their own: every claim is a command you can rerun on your own GPU.</p>

<p align="justify">Limits (<a href="CHANGELOG.md">CHANGELOG.md</a>): inputs are padded to a square power-of-two working size of at most 4096 per side; 1 to 12 varying channels; training still needs float atomics for the backward pass on the GPU (the gradient store itself is fixed-point); tested on one GPU (RX 9060 XT) with RADV on Linux — other Vulkan 1.3 devices with float atomics should work and are unmeasured; not published to crates.io.</p>

## Data and corpus

<p align="justify">The reference assets are not vendored. <code>tools/fetch-data.sh</code> clones Intel's archived sample and pulls <code>models/michel</code> (~590 MiB), exposing <code>data/models/michel</code>. For real materials:</p>

```sh
tools/fetch-bench-data.sh      # 36 CC0 assets (Poly Haven + ambientCG), 2K standard + four 4K, ~1.1 GiB
cargo run --release -p weft-cli -- corpus --markdown --out docs/CORPUS.md
```

<p align="justify">Pinned URLs, checksums and sizes are in <code>tools/corpus-manifest.tsv</code>; authors, licenses and source pages in <a href="docs/data-sources.md">docs/data-sources.md</a>; the generated table in <a href="docs/CORPUS.md">docs/CORPUS.md</a>. Corpus data stays out of git under <code>data/corpus</code>. Every command resolves the data root from <code>$WEFT_DATA</code>, then <code>./data</code>, then <code><workspace>/data</code>.</p>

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

<p align="justify">v1.0.0-rc1, encoder and decoder. Entry points:</p>

- [docs/bible/README.md](docs/bible/README.md) — full scoreboard, architecture, concepts, kernels
- [docs/bible/reference/numbers.md](docs/bible/reference/numbers.md) — every measured number and its command
- [docs/bible/decisions.md](docs/bible/decisions.md) — what was tried, kept or rejected
- [docs/RESULTS.md](docs/RESULTS.md), [docs/HANDOFF.md](docs/HANDOFF.md), [docs/GATE.md](docs/GATE.md) — measurement notes and the lab record

## Demo video

<p align="justify">Animated preview above (3 MB WebP); full 41 s cut: <a href="video/weft-41s.mp4"><code>video/weft-41s.mp4</code></a> (white/black/red, CC0 music).</p>

## License

<p align="justify">MIT, matching the upstream sample. The reference data keeps its own license under the fetched sample. Not affiliated with or endorsed by AMD. AMD and RDNA are trademarks of Advanced Micro Devices, Inc.</p>
