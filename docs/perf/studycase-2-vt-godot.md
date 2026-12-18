# Studycase 2: runtime VT page cache for 4K `.weft` (Godot 4.8 target)

Question: can `.weft` stream a 4K material through 128x128 tiles (+4 texel border, 136x136 physical)
with a 128 MiB LRU page cache and no pre-baked DDS, and what does that cost per frame at 1440p?

Base commit `1429169` (main). GPU: AMD Radeon RX 9060 XT (RADV GFX1200), Linux 6.18, Godot
`4.8.stable.official.6b1d9928d`. Provenance tags: **[existing]** = taken from committed
`docs/perf/vt-page-cache*.{md,json,txt}` / `slice/out/metrics.json` (measured earlier today / Dec 17 on a quiet
GPU); **[new]** = measured in this run, file saved under `docs/perf/studycase-2-data/`.

**Measurement caveat (read first).** During the **[new]** runs `/sys/class/drm/card*/device/gpu_busy_percent`
read 98-100 % from other agents' workloads, so every **[new]** timing is contended and 1.5-2x slower than
the **[existing]** quiet-GPU numbers. Hit/miss/eviction counts are deterministic and identical in all runs.
Do not compare [new] timings against [existing] ones as a regression; they only bound the noise.

## Verdict

| # | Gate | Result | Evidence |
|---|---|---|---|
| G1 | VT overhead < 1 ms/frame at 1440p | **PARTIAL (FAIL as built)** | Synchronous miss servicing: mean 1.39 ms/frame, p95 5.0-5.1, p99 5.5-5.7 [existing, 128 MiB]. Dispatch-only (no readback) averages 0.36 ms/frame [existing]; hit-only frames cost ~0.03 ms (p50). But p95/p99 (5-6 ms) exceed 1 ms without an async per-frame miss budget, and no Godot-integrated frame time exists. |
| G2 | Tile decode <= 0.1 ms, coopmat32 | **PASS on GPU time / FAIL with readback** | 0.0455 ms/tile Vulkan timestamps, 200 iters [existing]; 0.064-0.084 contended [new]. `decode_tile` incl. 295,936 B readback: 0.33 ms mean [existing], 0.51-0.68 contended [new]. |
| G3 | No DDS disk-cache bloat | **PASS** | The VT path decodes pages into an in-memory atlas; the only file it touches is an optional `--json`. `--bundle` exports temp latent files and removes them on success (`/tmp/weft-vt-<pid>`, 14.5 MB, deleted at exit). No DDS is written. See "Disk" below. |
| G4 | Border/edge diff <= 1/255 | **PASS** | Edge-tile border vs CPU: <=1/255; interior tile vs CPU: <=1/255 (`vt_tile.rs`); **[new]** neighbour-seam test: adjacent pages agree on 136 rows x 4 shared columns x 13 ch with **0/255** worst diff. |
| G5 | Document scalar Unorm8 gap | **DOCUMENTED (gap confirmed)** | `--backend scalar` returns `output dtype unorm8 is only implemented by the 32x32 cooperative-matrix kernel`. Needs `VK_KHR_cooperative_matrix`. |
| G6 | `slice/material.weft` (10-channel brick_wall_001) through the tile path | **FAIL (blocker)** | `vt_page_cache --bundle slice/material.weft` -> `GPU shaders are specialized for 13->64->64->13 padded to 16/64/64/16, got [(16, 16), (16, 16), (16, 16)]`. |
| G7 | Run the Godot slice here | **PARTIAL** | Headless fails (no RenderingDevice, error below); windowed x11+vulkan works and gives the decode-once baseline; **no VT path exists in Godot**, so VT-in-Godot frame time is not measured. |

**Bottom line.** The cache mechanics work and the tile kernel is fast enough on the GPU (G2, G4 pass). But
the answer to "can `.weft` stream the slice's 4K brick wall through 128x128 tiles in Godot" is **not yet**:
(a) the tile shaders only accept the 13->64->64->13 ReLU network, while `slice/material.weft` is
LOW 12->16->16->12 (blocker G6); (b) there is no Godot-side atlas/upload path (the slice's local
`RenderingDevice` cannot share textures with the main renderer, per `slice/README.md`), so the numbers
below are a standalone Rust Vulkan example, not a Godot frame time; (c) the synchronous worst-case frame
overhead is above the 1 ms budget at p95/p99.

## What was measured, and how

All VT numbers come from `crates/weft-vk/examples/vt_page_cache.rs` on the **michel 13-output reference set**
(`~/.cache/weft-data/models/michel/bc1_mip`, 4096x4096), not on `slice/material.weft` (see G6). Camera:
2560x1440, 1.5 px/texel, 240 frames, Lissajous path, 29,069 page requests touching 914 distinct of 1024 pages.

```sh
# build (scratch target dir; /tmp is a 16 GB tmpfs that was full)
CARGO_TARGET_DIR=/home/rama/sc2-scratch/target cargo build --release -p weft-vk --example vt_page_cache --tests
# [new] 64 and 128 MiB, three repeats
WEFT_DATA=$HOME/.cache/weft-data $CARGO_TARGET_DIR/release/examples/vt_page_cache \
  --cache-mib 64 --cache-mib 128 --frames 240 --width 2560 --height 1440 --px-per-texel 1.5 --verify \
  --json docs/perf/studycase-2-data/vt-64-128-run{1,2,3}.json
# [existing] full sweep: tools/vt-page-cache-bench.sh -> docs/perf/vt-page-cache-sweep.{json,txt}
# [new] tests
WEFT_DATA=$HOME/.cache/weft-data cargo test --release -p weft-vk --test vt_tile --test vt_page_cache
# [new] scalar gap
vt_page_cache --backend scalar --cache-mib 128 --frames 10
# [new] slice material through the tile path
vt_page_cache --bundle /mnt/karya/@workspace/ntc-rs/slice/material.weft --cache-mib 128 --frames 10
# [new] Godot decode-once baseline at 1440p
cd /home/rama/sc2-scratch/slice   # rsync copy of slice/ incl. material.weft and assets
godot --path . --display-driver x11 --rendering-driver vulkan --resolution 2560x1440
```

### 1. Tile decode cost (coopmat32, Unorm8, 136x136 page, 295,936 B)

| metric | value | provenance / command |
|---|---:|---|
| pure GPU dispatch, no readback (`Job::bench(200)`, timestamps) | **0.0455 / 0.0457 ms** | [existing] `docs/perf/vt-page-cache-128-run1/2.json` `dispatch_tile_gpu_ms` |
| same, contended GPU | 0.084 / 0.064 / 0.069 ms | [new] `studycase-2-data/vt-64-128-run1/2/3.json` |
| `dispatch_tile` wall incl. submit+fence, p50 | 0.088 ms | [existing] run1/run2 json (128 MiB) |
| `dispatch_tile` wall, p50, contended | 0.120-0.128 ms | [new] run1-3 (128 MiB) |
| `decode_tile` (dispatch + 295,936 B readback) mean / p95 | 0.334 / 0.443 ms | [existing] run1 json |
| same, contended mean / p95 | 0.506-0.666 / 0.963-1.657 ms | [new] run1-3 |

### 2. Tiles decoded per frame, LRU hit/miss (240 frames, 29,069 requests; deterministic, same in all 5 runs)

| cache | slots | hits | misses = decodes | hit rate | evictions | avg decodes/frame | max decodes/frame |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 MiB | 226 | 28,130 | 939 | 96.77 % | 713 | 3.91 | 126 |
| 128 MiB | 453 | 28,155 | 914 | 96.86 % | 461 | 3.81 | 126 |

[existing] `vt-page-cache-sweep.txt` (64/128 rows) reproduced exactly by [new] runs. 0 hits at <= 16 MiB, 29.7 % at 32 MiB, 97.0 % at
256 MiB: 64 MiB is already past the knee for this camera path; 128 MiB buys 25 fewer decodes. Caveat: this is
a single synthetic path over one material; real camera paths with larger working sets will need more.

### 3. Frame cost at 1440p (page-service wall time per frame, misses charged synchronously)

This is **not a rendered frame**: no mesh is rasterized and the atlas is a host `Vec<u8>` (see limitations).

| config | mean | p50 | p95 | p99 | max | provenance |
|---|---:|---:|---:|---:|---:|---|
| 128 MiB, quiet GPU | 1.39 ms | 0.028 | 5.03-5.08 | 5.52-5.65 | 47 | [existing] run1/run2 json |
| 128 MiB, contended | 2.09-2.75 | 0.029-0.032 | 7.97-12.83 | 12.49-16.34 | 74-78 | [new] run1-3 |
| 64 MiB, contended | 2.17-2.81 | 0.016-0.019 | 8.32-12.06 | 13.05-17.80 | 76-92 | [new] run1-3 |
| 0 MiB (no cache), quiet GPU | 27.0 | 26.3 | 35.5 | 41.4 | 42 | [existing] sweep.txt |
| 128 MiB, dispatch only, **no readback**: sum of `dispatch_tile` wall / 240 | 0.36 ms/frame | n/a | n/a | n/a | n/a | [existing] run1/run2 `total_dispatch_ms` 85.6/85.2 (derived) |

Reading: mean frame cost is dominated by a few miss bursts (max 126 decodes in one frame, ~42 ms synchronous;
the cold-start burst is the likely source of the ~47 ms max but the per-frame series was not recorded, so this
is an inference). Steady hit-only frames are ~0.03 ms. The 1 ms budget is met on average only if decodes are
spread across frames and readback is removed (decode straight into a GPU atlas image, which the current
host-`Vec` atlas does not do). At the measured 0.045 ms/tile GPU cost a budget of 8 tiles/frame costs ~0.36 ms.
That policy is **not implemented or measured**; it is arithmetic on [existing] per-tile GPU time.

### 4. Decode-once baseline in Godot at 1440p (slice, existing code, no VT)

`slice/main.gd` decodes the whole 4096^2 material once into 3 RGBA8 textures, then renders a lit plane.

| run | render target | frame avg | median | p95 | p99 | decode_ms (load) | provenance |
|---|---|---:|---:|---:|---:|---:|---|
| Godot 1280x720, quiet GPU | 1280x720 | 0.333 | 0.304 | 0.45 | 1.289 | 128.2 | [existing] `slice/out/metrics.json` (Dec 17) |
| Godot `--resolution 2560x1440`, contended | **2560x1365** (window clipped by display; `frame.png` is 2560x1365) | 1.603 | 1.515 | 2.083 | 2.083 | 168.0 | [new] `studycase-2-data/godot-1440p-metrics.json` |
| same, run 2 | 2560x1365 | 1.574 | 1.389 | 2.083 | 2.425 | 146.9 | [new] `godot-1440p-metrics-run2.json` |

`p95 == p99` in run 1 is timer quantization (2.083 ms step). The ~1.6 ms 1440p baseline is inflated by the 98-100 %
GPU contention and by the larger render target vs the 720p quiet run; the 1.6 vs 0.33 ms gap must not be read
as a resolution-only scaling. An **additive** VT cost on top of this baseline was **not measured**: nothing
runs both in one process. Do not infer a "VT frame time in Godot" from rows 3 and 4.

Slice quality (same runs): PSNR base 32.12 / normal 27.14 / arm 35.11 dB vs source JPG (every 8th texel), identical
in [existing] and [new] runs.

### 5. VRAM resident

| representation | bytes | MiB | provenance |
|---|---:|---:|---|
| VT 128 MiB atlas (453 slots x 295,936 B) | 134,059,008 | 127.85 | [existing] `vt-page-cache.md` |
| + decode job (latent BC1 mip0 + f16 weights + out/staging) | 21,575,968 | 20.6 | [existing] |
| **VT 128 MiB total** | **~155.6 MB** | ~148 | [existing] sum |
| VT 64 MiB total (226 slots + job) | ~88.5 MB | ~84 | [existing] |
| Godot slice decode-once, 3x RGBA8 4096^2 (no mips counted) + network | 216,185,456 | 206 | [existing] `slice/out/metrics.json`, reproduced [new] |
| Pre-baked DDS BC1/BC5/BC4, 4 maps, full 13-mip chain (e.g. bark_willow) | 55,924,712 | 53.3 | [existing] `docs/perf/ktx2-bc7-vs-weft.md` per-asset table |
| Pre-baked DDS BC7/BC5/BC4, 4 maps | 78,294,360 | 74.7 | [existing] same table |
| Computed: BC1 base + BC5 normal + BC1 arm (3 maps) at 4K with mips | 44,739,241 | 42.7 | computed: 4096^2 x (0.5 + 1 + 0.5) B x 4/3 |

Compared like with like (**all VRAM-resident, all 4K, but different materials: michel for VT, brick/bark for
the rest, so channel counts differ: 13 vs 10 vs 4 maps**): VT at 128 MiB is 28 % below the RGBA8 decode-once
slice but **2.8x the pre-baked BC1/5/4 DDS (155.6 vs 55.9 MB) and 2.0x BC7 (78.3 MB)**. Even the 64 MiB
config (88.5 MB) is larger than BC1/5/4 and BC7 pre-baked textures. VT-with-weft does **not** win VRAM against block-compressed
DDS; it wins disk (no DDS cache to ship or write) and against RGBA8 decode-once.
Page atlas stores 16 UNORM8 lanes (4 RGBA8 planes) per texel, 1.13x border overhead.

### 6. Disk

- VT path: reads the `.weft`/latent set (michel `bc1_mip`: 4 BC1 latent planes + `mlp_0.bin`); writes nothing
  persistent. `--bundle` writes a temp latent dir under `$TMPDIR/weft-vt-<pid>` (~14.5 MB for the 4K bundles) and
  removes it on exit.
- Defect found: that temp dir is only removed on the success path. After `--bundle slice/material.weft`
  failed on the shape error, `/tmp/weft-vt-<pid>` remained (I deleted mine; a stale 14.5 MB `/tmp/weft-vt-1050829`
  from an earlier session is still there, on a tmpfs that was at 100 %). Not fixed here (scope).
- Pre-baked DDS baseline for the same 4K asset: 55.9 MB (BC1/5/4) / 78.3 MB (BC7/5/4) on disk uncompressed
  [existing]; `.weft` for `slice/material.weft` is 14,856,587 B [existing file].

### 7. Correctness

| check | result | provenance |
|---|---|---|
| tile (16,16) GPU Unorm8 vs CPU `F16WeightsF32Accum`, 240,448 samples | max 1/255, mean 0.0175/255 | [existing] and [new] `--verify` |
| edge tile (0,0), origin (-4,-4), 4 px border clamp vs CPU edge pixels | <= 1/255 (test asserts) | `cargo test --release -p weft-vk --test vt_tile` [new] pass |
| interior tile (1,1) vs CPU | <= 1/255 | same |
| adjacent pages (1,1)/(2,1) share 4 columns x 136 rows x 13 ch | **0/255** | [new] test `vt_tile_neighbor_seam_matches_within_one_lsb` (added in this change), `-- --nocapture` |
| `vt_page_cache` GPU wiring test (LRU eviction, hit identity, re-decode identity) | pass | [new] `--test vt_page_cache` |
| re-dispatch of same tile is byte-identical | pass | `vt_tile` |

Not covered: mips 1..12, anisotropic/trilinear sampling across pages, sampling the atlas in a shader, lit
quality (FLIP/SSIM).

### 8. Scalar Unorm8 gap

- `OutputDtype::Unorm8` and `F16` exist only in `decode_coopmat32.comp` (`DecodePath::CoopMat` / `CoopMatWide`).
  `prepare_with_output` rejects other combinations (`crates/weft-vk/src/gpu.rs` ~L786).
- Scalar shader (`decode.comp`) comment: `out_dtype unused: scalar path writes f32`; legacy 16-pixel coopmat likewise f32.
- Measured [new]: `vt_page_cache --backend scalar --cache-mib 128 --frames 10` ->
  `Error: Message("output dtype unorm8 is only implemented by the 32x32 cooperative-matrix kernel")`.
- Consequence: a GPU without `VK_KHR_cooperative_matrix` (and the f32 fallback = 4x the atlas bytes per page, 1.18 MB/page,
  453 slots would be 536 MB) cannot do 136x136 Unorm8 page atlases. Only RDNA3/4-class hardware with coopmat is covered; only
  this RADV GFX1200 was tested.

### 9. Godot run details

- Headless: `godot --headless --path /home/rama/sc2-scratch/slice` ->
  `ERROR: no RenderingDevice (run with --rendering-driver vulkan and a display)` at `res://main.gd:28`
  (headless uses the dummy renderer; `create_local_rendering_device()` returns null). Exit 1.
- Windowed: `--display-driver x11 --rendering-driver vulkan` works under this session (`DISPLAY=:0`, Wayland compositor) and writes
  `out/metrics.json` in ~25 s. Only warning noise (`Loaded resource as image file ... load_from_file`).
- No VT code exists in `slice/` ("No streaming/virtual texturing", `slice/README.md`). A Godot VT demo needs a new atlas path.
  The local `RenderingDevice` cannot share textures with the main renderer via `Texture2DRD`, so options are GDExtension with
  a shared Vulkan device, or CPU readback + `ImageTexture.update` per page (the 295,936 B page copy costs readback 0.12-0.25 ms
  plus an `update` of unknown cost).

## Open blockers / next steps (ordered)

1. **Generalize tile shaders** (depth/width/activation) or train a 64-hidden ReLU `.weft` so `slice/material.weft`'s
   brick wall can go through `prepare_vt_tile`. Blocks G6.
2. **GPU-resident atlas**: have `dispatch_tile` write into an atlas image/buffer slot, no host readback (removes the
   0.12-0.25 ms/page readback and the host `Vec` atlas). Prerequisite for any frame-time claim.
3. **Async miss budget** (N tiles/frame, with a lower-mip fallback) and a per-frame time series in the example; measure
   p95/p99 with a quiet GPU to confirm < 1 ms/frame.
4. **Godot integration** (shared Vulkan device via GDExtension) and measure VT vs decode-once frame time in one process
   at true 2560x1440 on a quiet GPU. Cheaper first step: a GDScript CPU-readback prototype to price `ImageTexture.update`.
5. Fix the `--bundle` temp-dir leak on error paths.
6. Re-run the [new] timings on an idle GPU; the contended results here are noisy (3 repeats differ by up to 1.3x).

## Files added by this study

- `docs/perf/studycase-2-vt-godot.md` (this file)
- `docs/perf/studycase-2-data/`: `vt-64-128-run{1,2,3}.{json,txt}`, `godot-1440p-metrics{,-run2}.json`
- `crates/weft-vk/tests/vt_tile.rs`: new test `vt_tile_neighbor_seam_matches_within_one_lsb`
