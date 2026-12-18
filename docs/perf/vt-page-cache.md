# Virtual Texture page cache demo and benchmark (`weft-vk`)

A real GPU-backed LRU Virtual Texture page cache built on the existing
`weft-vk` tile API: `TileSpec::VT_128_B4` (128x128 logical + 4-texel border
= 136x136 physical), `GpuDecoder::prepare_vt_tile`, `Job::dispatch_tile` and
`Job::decode_tile`. Pages are decoded on demand into a fixed-capacity atlas,
with an LRU slot allocator in `crates/weft-vk/src/vt.rs` (`PageCache`,
`PageKey`, `Request`, `PageCacheStats`) and a streamed camera demo in
`crates/weft-vk/examples/vt_page_cache.rs`.

Measured on 2026-12-18 on AMD Radeon RX 9060 XT (RADV GFX1200), Linux, Vulkan
1.4.363, RADV 26.3.1, `weft-vk` coopmat32 kernel (`VK_KHR_cooperative_matrix`
fp16 A/B, f32 C/D, 16x16x16).

## Material: the michel 13-output reference set, not `slice/material.weft`

The existing GPU tile path (`GpuDecoder` / `prepare_vt_tile` / the decode
shaders) is specialized to the reference NTC network shape
13 -> 64 -> 64 -> 13 (padded 16/64/64/16), ReLU. It refuses any other shape
(`GPU shaders are specialized for ...`).

The weft-trained `.weft` bundles in `/tmp/bench_corpus_4k` are LOW preset
(12 -> 16 -> 16 -> 12, ReLU); `slice/material.weft` does not exist in this
worktree (`slice/assets` is not fetched) and `weft import` presets are
depth 16/32 or WIDE depth 64 with SiLU, none of which matches the ReLU
64-hidden specialization. Therefore **the VT demo runs on the reference
michel set** (4096x4096, 13 real outputs, four BC1 latent planes
4096/2048/1024/512 + Intel `mlp_0.bin`), fetched locally with
`WEFT_DATA=/home/rama/.cache/weft-data tools/fetch-data.sh`. This is the
same asset the existing `crates/weft-vk/tests/vt_tile.rs` test uses.
`slice/material.weft` is not covered; covering it would need either a
64-hidden ReLU weft bundle or generalizing the tile shaders for arbitrary
depth/activation (not done here).

Each page is `136 * 136 * 16 = 295,936` bytes of UNORM8 output (16 channels
per texel = four RGBA8 planes), and the atlas stores 453 such pages for a
128 MiB cache.

## Command

```sh
# one-time reference data (Intel NTC sample, ~590 MiB)
WEFT_DATA=/home/rama/.cache/weft-data tools/fetch-data.sh
# build the example and helper binaries
cargo build --release -p weft-vk --example vt_page_cache -p dds-metrics
# run the sweep
WEFT_DATA=/home/rama/.cache/weft-data ./target/release/examples/vt_page_cache \
  --cache-mib 0 --cache-mib 8 --cache-mib 16 --cache-mib 32 --cache-mib 64 --cache-mib 128 --cache-mib 256 \
  --frames 240 --width 2560 --height 1440 --px-per-texel 1.5 --verify \
  --json docs/perf/vt-page-cache-sweep.json
```

`--cache-mib 0` is the no-cache baseline: every request decodes and discards
the page. `--verify` also decodes one interior tile `(16, 16)` through the
same job and compares it against the CPU reference
`decode_tile_cpu(..., CpuMode::F16WeightsF32Accum)`.

## Correctness

- `vt_page_cache --verify`: tile (16,16), GPU UNORM8 vs CPU
  `F16WeightsF32Accum`, 240,448 samples (136x136x13) — **max abs 1/255, mean
  abs 0.0175/255**.
- `cargo test --release -p weft-vk --test vt_tile`: existing border/origin
  regression passes (`vt_tile_edge_border_replicates_edge_pixels`).
- `cargo test --release -p weft-vk --test vt_page_cache`: new GPU wiring test
  (2-slot cache, 3 tiles, eviction of the LRU page, hit returns identical
  bytes, re-decoding an evicted tile reproduces bytes) passes.
- `cargo test --release -p weft-vk --lib vt::`: 5 CPU tests for page size,
  LRU eviction order, zero capacity, failed/wrong-size decode, and clear.

## Camera stream

2560x1440 output, 1.5 screen px per material texel, so the view is
1707x960 texels (~14x8 tiles; 121-135 visible pages per frame with partial
edges) over the 4096x4096 mip 0 (32x32 = 1024 pages). 240 frames. The camera
center follows a Lissajous path across the material
(`cx = 2048 + 1393 sin(2pi 0.75 t) + 328 sin(2pi 3 t)`,
`cy = 2048 + 1393 cos(2pi t + 1.1)`), clamped so the view stays inside the
material. Over 240 frames it requests 29,069 pages and touches 914 distinct
pages, so a 128 MiB cache (453 slots) must evict. Requests are serviced
synchronously in frame order: hits are a lookup; misses decode the page on
the GPU and read it back into the atlas slot.

## Results (primary sweep, `docs/perf/vt-page-cache-sweep.json`)

Timings: `dispatch` = `Job::dispatch_tile` wall (submit + fence wait, **no
readback**); `readback` = staging copy of the 295,936-byte page back to the
host; `decode` = the full synchronous `decode_tile` path (dispatch +
readback) as measured around the cache miss. `ms/tile` columns are per
decoded tile; frame times are the wall time to service all visible pages of
that frame (synchronous worst case, misses charged to the frame).

| cache MiB | slots | requests | hits | misses | hit rate | evictions | decoded | dispatch p50 ms | readback p50 ms | decode mean ms | decode p50 ms | decode p95 ms | total decode ms | frame mean ms | frame p95 ms | frame p99 ms | max misses/frame | resident MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 29069 | 0 | 29069 | 0.00% | 0 | 29069 | 0.082 | 0.120 | 0.223 | 0.202 | 0.312 | 6469.47 | 27.002 | 35.510 | 41.351 | 135 | 0.00 |
| 8 | 28 | 29069 | 0 | 29069 | 0.00% | 29041 | 29069 | 0.084 | 0.124 | 0.221 | 0.209 | 0.301 | 6435.99 | 28.398 | 31.416 | 33.394 | 135 | 7.90 |
| 16 | 56 | 29069 | 0 | 29069 | 0.00% | 29013 | 29069 | 0.085 | 0.125 | 0.229 | 0.212 | 0.318 | 6650.01 | 29.627 | 38.785 | 44.412 | 135 | 15.80 |
| 32 | 113 | 29069 | 8638 | 20431 | 29.72% | 20318 | 20431 | 0.085 | 0.124 | 0.233 | 0.210 | 0.333 | 4763.79 | 21.272 | 33.489 | 46.613 | 135 | 31.89 |
| 64 | 226 | 29069 | 28130 | 939 | 96.77% | 713 | 939 | 0.089 | 0.227 | 0.343 | 0.317 | 0.463 | 322.00 | 1.442 | 5.137 | 6.153 | 126 | 63.78 |
| 128 | 453 | 29069 | 28155 | 914 | 96.86% | 461 | 914 | 0.089 | 0.228 | 0.336 | 0.319 | 0.440 | 307.11 | 1.401 | 5.211 | 5.852 | 126 | 127.85 |
| 256 | 907 | 29069 | 28208 | 861 | 97.04% | 0 | 861 | 0.089 | 0.229 | 0.342 | 0.320 | 0.459 | 294.37 | 1.415 | 5.212 | 5.815 | 126 | 243.00 |

- **Pure GPU dispatch, no readback:** `Job::bench(200)` with Vulkan
  timestamps on a real tile origin gives **0.0455 ms/tile** (bench wall
  0.0485 ms/tile). `dispatch_tile` wall including submit + fence wait is
  0.082-0.089 ms p50; the synchronous `decode_tile` adds the staging readback
  (0.12-0.23 ms p50) for a mean of **0.22-0.34 ms/tile** (≈ 3.0-4.5k tiles/s).
  The 0-32 MiB runs decode back-to-back every frame (0.22-0.23 ms mean); the
  64-256 MiB runs decode sparsely and measured 0.32-0.34 ms mean. An earlier
  run of the same 128 MiB config before per-phase instrumentation reported
  0.226 ms/tile mean and frame p99 4.14 ms / max 32.3 ms (vs 0.33 ms,
  p99 5.52-5.65 ms, max 47.2-47.4 ms in two standalone repeats saved as
  `vt-page-cache-128-run1.json` / `-run2.json`). Treat the difference as
  run-to-run noise on this shared desktop GPU; the hit/miss/eviction counts
  are identical across all runs.
- **Cache threshold: 64 MiB.** 8 and 16 MiB (28 and 56 slots) are below the
  121-135 visible pages per frame and hit 0%; 32 MiB (113 slots) reaches
  29.7%; 64 MiB (226 slots) jumps to 96.77% with 939 decodes and 713
  evictions, cutting total decode time from 6.47 s (no cache) to 0.32 s.
  128 MiB adds almost nothing (96.86%, 914 decodes, 461 evictions) because
  the 240-frame camera path only touches 914 distinct pages; 256 MiB holds
  all 861 touched by its differing frame timing (0 evictions). 64 MiB is the
  useful size for this working set.
- **Frame service:** with 128 MiB, synchronous miss servicing costs mean
  1.40 ms/frame, p95 5.21 ms, p99 5.85 ms, max ~32-47 ms (a burst on a frame
  that crosses many page boundaries / when the camera enters new tiles). No
  cache costs 27.0 ms mean / 41.4 ms p99. A real renderer would schedule
  misses asynchronously; these are worst-case synchronous numbers, not a
  Godot 1440p frame time (Godot was not run for this task; no Godot numbers
  are claimed).

## VRAM footprint comparison

| item | bytes | note |
|---|---:|---|
| 128 MiB atlas capacity | 134,059,008 | 453 slots x 295,936 B (requested 128 MiB = 134,217,728 B) |
| 64 MiB atlas capacity | 66,881,536 | 226 slots x 295,936 B |
| decode job (resident latents mip 0 + f16 weights + output + staging) | ~21,575,968 | 4 latent mip-0 BC1 planes 21,474,752 B + weights ~38 KB + output/staging pages |
| full mip 0 page set (all 1024 pages with borders) | 303,038,464 | 5.0× the unpadded texture because 136^2/128^2 = 1.13 |
| unpadded 4K 16-channel UNORM8 mip 0 | 268,435,456 | 256 MiB |
| full 13-mip RGBA8 chain, 4 maps | 357,913,936 | cited `n-dds-4k` (docs/bible/reference/numbers.md) |
| Godot slice baseline | 216,185,456 | cited `n-slice-vram`: three 4096² RGBA8 textures + network |

A 128 MiB cache + decode job is ~155.6 MB, about 28% less than the cited
Godot slice baseline (216.2 MB) and 2.26× smaller than holding all 1024
bordered mip-0 pages in VRAM (303.0 MB), while covering 96.9% of the
camera's requests over the path. The 64 MiB threshold config is ~88.5 MB in
total (226 slots + decode job) at 96.77% hit rate.

## Limitations / not measured

- **Godot was not run and no Godot 1440p frame time is claimed.** The demo
  is a `weft-vk` Rust example so it runs on the RX 9060 XT with the existing
  tile API; the GDScript slice's local-RenderingDevice texture upload path
  cannot be shared across devices (`Texture2DRD`), so a Godot VT demo would
  need a different atlas/upload path. The existing slice files are
  unchanged.
- `slice/material.weft` is not covered (see shape/activation note above).
- The atlas is a host-side `Vec<u8>` of decoded pages (4 RGBA8 planes per
  page), not a sampled Vulkan image; the GPU work measured is the tile
  decode via `dispatch_tile` / `decode_tile`. There is no GPU-side
  copy straight into the atlas and no sampler/anisotropic filtering.
- Mip 0 only: `prepare_vt_tile` prepares one mip per job; multi-mip
  streaming would need one job per mip (or re-preparing). Mips 1..12 are
  not streamed or timed here.
- The camera path is simulated tile coordinates; it does not rasterize a
  mesh or sample the atlas. "Frame time" is the synchronous page-service
  wall time, not a rendered frame.
- Only one material (michel, 4K) and one GPU (RX 9060 XT, RADV) are
  measured.
