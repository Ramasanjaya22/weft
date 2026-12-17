# rdna-latent

**Compress and decode neural-compressed texture sets on AMD RDNA.** Vulkan compute only: no D3D12, no
DirectX Cooperative Vectors, `VK_KHR_cooperative_matrix` is the AMD answer and it is what the
fast kernel uses. It reads a compressed material set (four BC1 latent planes plus a small fp16
MLP) and reconstructs all 13 PBR channels in a compute shader at sample time.

Encoder and decoder. `rdtx compress` trains a `.tsnc` bundle from your textures on the GPU with
Intel's own training kernels (committed as SPIR-V, no dxc needed); `rdtx decompress` turns it
back into PNGs. Against a BC5 normal layout on held-out materials it wins on PSNR and on FLIP of a
lit render, and loses on worst-case normal error (`--prefer-normals` narrows that gap at a cost):
see [docs/bible/decisions.md](docs/bible/decisions.md) before you rely on it.

Status: v0.1.0, encoder and decoder ([CHANGELOG](CHANGELOG.md)), measured on an RX 9060 XT (RDNA4, Navi 44). Every number below
comes from `rdtx` on that card, not from a paper. Full scoreboard:
[docs/bible](docs/bible/README.md). What this does that Intel's SDK cannot, and where Intel is
still ahead: [docs/VS-INTEL.md](docs/VS-INTEL.md).

| measured | value |
|---|---|
| storage, Intel's reference set | 27,985,800 B vs 447,392,580 B RGBA8 (15.99x smaller) |
| quality | 33.108 dB PSNR |
| fastest kernel | `coopmat32`, 6.215 ms for 4096^2 x 16 channels, 33.12 TFLOP/s |
| speedup vs scalar | 4.65x |
| GPU vs CPU reference | 0.000928 max abs, bar is 1e-3 |
| sample-time decode, 2560x1440 plane | 0.774 ms |

Runs on any Vulkan 1.3 device with `shaderFloat16`; the measured, tuned path is RDNA. Not
affiliated with or endorsed by AMD. AMD and RDNA are trademarks of Advanced Micro Devices, Inc.

![GPU decode of Intel's test1.tsnc (f32 accumulation) next to the CPU reference and their 32x difference](docs/img/tsnc-plane-compare.webp)

GPU decode, CPU reference and their difference at 32x gain, one row per output texture, 2560x1440.
Reproduce with `rdtx tsnc-bench --out docs/img`; a fresh run on this machine printed max \|GPU -
CPU\| 0.000001 (f32 acc) against the 1e-3 bar, and 0.804-0.837 ms median GPU time for the plane
view — the same order of magnitude as the headline row above, run to run.

## What works today

`rdtx probe` · `mlp-info` · `decode` · `compare` · `bench` · `verify` · `bakeoff` · `corpus` ·
`tsnc-bench` · `tsnc-quality`.

## Crates

| crate | contents |
|---|---|
| `crates/rdna-latent` | `.bc1`, `.bc6`, `.tex_bin` and `.tsnc` parsers, BC1/BC6H block decode, clamp-to-edge bilinear sampling, reference MLP decoder with f32 and f16-emulated accumulation |
| `crates/rdna-latent-vk` | `ash` compute backends: `scalar`, `coopmat16`, `coopmat32` (32x32 tiles, f32 latents in LDS, weights in registers) |
| `crates/rdna-latent-encode` | `compress` (GPU training, four presets) and `decompress` (CPU reference) for `.tsnc` bundles; [README](crates/rdna-latent-encode/README.md) |
| `crates/rdna-latent-cli` | the `rdtx` binary |
| `lab/*` | experiments that are **not** part of the product: `bc-lossless`, `context-mixer`, `bc-lossless-exp`, `bakeoff-cpu`. They produced negative results and stay for the record |
- Optional: `VK_KHR_cooperative_matrix` with an fp16 A/B, f32 C/D, 16x16x16 subgroup
  configuration. Without it the scalar path still runs and `probe` prints the reason.
- `glslc` (shaderc) for shader rebuilds, `git-lfs` for the data.

## Data

The reference assets are not vendored. They are Git LFS files in the upstream sample.

```sh
tools/fetch-data.sh            # clones upstream into data/upstream, pulls models/michel
                               # (~590 MiB), exposes data/models/michel
```

For the real-material texture benchmark corpus (36 CC0 assets, mixed Poly Haven and
ambientCG, 2K standard with four 4K materials, ~1.1 GiB fetched):

```sh
tools/fetch-bench-data.sh      # downloads, verifies checksums and unpacks data/corpus
cargo run --release -p rdna-latent-cli -- corpus --markdown --out docs/CORPUS.md
```

Pinned URLs, checksums and sizes live in `tools/corpus-manifest.tsv`; authors,
licenses and source pages are in `docs/data-sources.md`; the generated table is
`docs/CORPUS.md`. The corpus data stays out of git under `data/corpus`.


Every test and CLI command resolves the data root from `$RDNA_LATENT_DATA`, then `./data`, then
`<workspace>/data`.

## Usage

```sh
# Compress your own textures (PNG or JPEG, square, power of two) and decode them back.
cargo run --release -p rdna-latent-cli -- compress --preset high \
    --texture base=albedo.png --texture normal=normal.png --texture arm=arm.png --out mat.tsnc
cargo run --release -p rdna-latent-cli -- decompress mat.tsnc --out decoded/
```

```sh
cargo run --release -p rdna-latent-cli -- probe
cargo run --release -p rdna-latent-cli -- mlp-info
cargo run --release -p rdna-latent-cli -- verify --tile 128
cargo run --release -p rdna-latent-cli -- compare
cargo run --release -p rdna-latent-cli -- bench --iterations 10
cargo run --release -p rdna-latent-cli -- decode --width 1024 --height 1024 --out atlas.ppm
cargo run --release -p rdna-latent-cli --example quality_diag
```

`quality_diag` is the measurement tool behind the coverage and per-texture BC6H numbers in
`docs/RESULTS.md`; it does not change the codec or the benchmarks.

`decode` writes `.ppm`, `.pfm` or `.exr` (three selected material channels, default
`1,2,3` = base colour) and decodes in row bands, so a 4096^2 output does not need a
gigabyte of readback. It writes unorm8 by default (`--out-dtype f32` for full-precision
PFM/EXR); `verify` and `compare` use f32.

`decode --timing [RUNS]` (default 5) decodes RUNS times and prints median, min and max of
the GPU times (Vulkan timestamps) and of the CPU wall time of each host stage.
Latent sampling, the MLP and writeback run in one compute dispatch, so they are reported
as a single GPU number. A second pass interleaves the selected channels in the output
file's layout, so the host only copies bytes. The GPU clock takes about a second of
continuous load to ramp up, so a short decode reports slower GPU times than `bench`.

`bench` measures the full 4096^2 material set (mip 0) on both paths, with the path the
driver selected and why. `compare` prints bytes for uncompressed/BC6H/latent set and PSNR plus
max error per material channel against the uncompressed set. See `docs/RESULTS.md` for
the numbers measured on a Radeon RX 9060 XT (RADV).

## The kill gate (`bakeoff-cpu`)

`lab/bakeoff-cpu` answers one question before any GPU work: can a
multi-resolution feature grid plus a 64-wide MLP, stored in far fewer bytes than the
block-compressed material it replaces, reproduce the 4K michel material to within a hair
of BC quality? It is CPU-only (rayon, no GPU, no Python) and prints the whole table. Two
objectives are implemented: `blockgate` (BC1/BC4 block parameters, scored against rgbcx on
packed bytes, the current gate) and `gate` (the first round's shared head, kept on the
record).

```sh
tools/gate.sh                                   # 1024^2 block gate, ~7 min, build included
MODE=shared tools/gate.sh                       # the first round, ~8 min
MIP=4 STEPS_PER_LEVEL=250 tools/gate.sh         # 256^2 smoke run, ~2 min
cargo run --release -p bakeoff-cpu -- blockgate --help
```

The verdict rule, the measured table and the evidence behind the verdict are in
`docs/GATE.md`.

## Notes on the containers

- `.bc1` header is 20 bytes (`blocks_w, blocks_h, mip_count_field, f32 uv_x, f32 uv_y`).
  The loader's mip count is `max(1, field - 2)`, but the shipped payloads carry the full
  chain down to 1x1. The parser derives the present level count from the file size and the
  mip-chain sum instead of trusting the field.
- `.tex_bin` is `[width, height, depth, mip_count, format, type]` (six u32), then a `size_t`
  **byte** count and raw RGBA8. For `tex0.tex_bin`: `4096, 4096, 1, 13, 9, 2`, 89,478,484
  payload bytes = `4 * sum(mip texels)`. The parser checks both equalities.
- `.bc6` is `[blocks_w, blocks_h, mip_count]` plus a BC6H (UF16) payload. It is the size
  and optional quality baseline, not the ground truth.

## License

MIT, matching the upstream sample. The reference data keeps its own license under
`data/upstream` after `tools/fetch-data.sh`.
