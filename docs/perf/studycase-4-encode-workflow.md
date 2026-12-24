# Studycase 4: encode time for an artist (negative case)

Question: how long does an artist wait for `weft import`, which presets are usable for iteration, and where does weft belong (build farm vs hot-reload)?

**Verdict: FAIL for hot-reload, PASS for build-farm/CDN positioning.** 4K `--preset low` takes **200 s wall** (170 s training) for one material on this machine; the gate is 30-60 s. Do not sell weft for hot-reload. Position it as a release / CDN build-farm encoder. Usable for iteration only at 2K `preview` (~9 s) and, with caveats, `--iterations 1000` (30 s at 2K, 50 s at 4K); see section 4.

## 0. Setup and provenance

- Machine: AMD Ryzen 7 5700X (16 threads), AMD Radeon RX 9060 XT (RADV GFX1200), Linux. Shared with other agents: load average was 2-16 during runs (training uses the GPU; other jobs add noise). Numbers are single runs, not medians.
- Binary: `/mnt/karya/@workspace/ntc-rs/target/release/weft` (main checkout, mtime 2026-12-18 19:04; repo main @ 1429169). Not rebuilt.
- "wall" = `date` delta around the whole `weft import` process (PNG decode, mips, training, RDO, write). "train" = the `N s` figure `weft import` prints in its own `wrote ...` line.
- **newly measured** = run in this study on 2026-12-18. **existing** = taken from repo/`/tmp` data, not rerun.
- 2K inputs: no 2K corpus exists. I downscaled the 4K raws in `/tmp/bench_corpus_4k/<asset>/raw/` with `vips resize <in> <out> 0.5 --kernel lanczos3` (16-bit kept), keeping the names `diffuse.png nor_gl.png arm.png displacement.png`. Assets: `bark_willow` -> `/tmp/sc4/bark2k`, `metal_plate_02` -> `/tmp/sc4/metal2k`. 2K and 4K scores are therefore not on the same source pixels.
- Quality metric: `tools/bench-ktx2-vs-weft.py` functions (`decode_weft`, `score`): `weft decompress` (CPU reference decode, mip 0) vs the source maps, PSNR in 8-bit sRGB-encoded domain (displacement 16-bit /257), normal angular error in degrees (mean, p99). Baseline for all weft rows below is the **8-bit source map (RGBA8 raw)**.
- `weft import --help` presets: `preview, low, medium, high, ultra, wide`; `--iterations`, `--rdo-drop` (default 4). Source: `crates/weft-encode/src/train.rs`: PREVIEW 100 it; LOW 10000 it, depth 16 ReLU, downscale [1,2,4,8]; MEDIUM 10000 it, depth 32 SiLU, [1,1,2,4]; HIGH/ULTRA/WIDE larger. HIGH/ULTRA/WIDE were **not run** (MEDIUM already takes 363 s at 2K; they are slower still).

## 1. weft import, 2K (newly measured)

Command (all rows): `weft import --material /tmp/sc4/bark2k --out out/<name>.tsncx <flags>` via `tools/sc4-encode-timing-2k.sh`; metal row uses `/tmp/sc4/metal2k`. Scores via `tools/sc4-encode-score-2k.py`.

| asset | flags | wall (s) | train (s) | output bytes | base PSNR dB | arm PSNR dB | normal mean / p99 deg | disp PSNR dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bark2k | `--preset preview` | 8.8 | 1.0 | 3,715,355 | 26.83 | 23.90 | 22.93 / 66.42 | 28.61 |
| bark2k | `--preset low --iterations 1000` | 29.8 | 20.1 | 3,715,355 | 29.99 | 26.68 | 14.33 / 46.11 | 31.51 |
| bark2k | `--preset low --iterations 3000` | 76.3 | 66.9 | 3,715,355 | 30.32 | 27.25 | 13.04 / 41.76 | 32.58 |
| bark2k | `--preset low` (10000 it) | 188.1 | 178.9 | 3,715,355 | 30.47 | 27.56 | 12.39 / 39.96 | 32.95 |
| bark2k | `--preset medium` | 380.4 | 363.2 | 6,470,139 | 33.12 | 30.03 | 9.63 / 32.33 | 35.21 |
| metal2k | `--preset preview` | 9.9 | 1.1 | 3,715,467 | 33.42 | 23.56 | 1.66 / 21.07 | 28.81 |
| metal2k | `--preset low` | 239.4 | 229.7 | 3,715,467 | 38.87 | 30.51 | 1.02 / 20.73 | 36.33 |

Observations (measured):
- Training time is ~18 ms/iteration at 2K and ~17 ms/iteration at 4K (bark LOW: 178.9 s at 2K vs 170.1 s at 4K). It is set by iteration count, not by resolution. Halving the resolution does **not** make LOW cheaper.
- Output size is fixed per preset and resolution (2K 3.72 MB, 4K 14.86 MB), independent of content; preview and low give the same bytes.
- metal2k LOW took 239 s vs bark2k 188 s: it has 10 channels (metalness is stored) and the machine was loaded. I did not separate the two causes.
- Fixed overhead (wall minus train): ~8-10 s at 2K, ~30 s at 4K. Not profiled; PNG decode of four 16-bit maps is the likely cost.

## 2. weft import, 4K

Newly measured (bark_willow, `weft import --material /tmp/bench_corpus_4k/bark_willow/raw --out out/<name>.tsncx <flags>`, `tools/sc4-encode-timing-4k.sh` + `tools/sc4-encode-score-4k.py`; the first preview attempt was SIGTERM'd by something outside the script and rerun alone):

| flags | wall (s) | train (s) | output bytes | base PSNR dB | arm PSNR dB | normal mean / p99 deg | disp PSNR dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--preset preview` | 31.1 | 1.7 | 14,856,475 | 26.03 | 22.29 | 23.32 / 67.63 | 25.75 |
| `--preset low --iterations 1000` | 49.6 | 17.1 | 14,856,475 | 30.60 | 26.80 | 14.10 / 46.33 | 32.90 |
| `--preset low` | 200.0 | 170.1 | 14,856,475 | 32.07 | 28.54 | 11.90 / 39.69 | 35.05 |

Existing (not rerun): `/tmp/bench_corpus_4k/benchmark_matrix.tsv` `import_s` for `--preset low` on six 4K materials: metal_plate_02 217.9 s, green_metal_rust 239.9, corrugated_iron 252.2, cobblestone_floor_08 248.8, bark_willow 199.3, fabric_pattern_07 201.4 (range 199-252 s). `/tmp/bench_bark_willow.log`: 168.7 s train. `docs/perf/ktx2-bc7-vs-weft.md` line 183: "takes ~3 minutes per 4K material on the RX 9060 XT". The newly measured 200.0 s wall matches the existing 199.3 s for the same asset. The existing 4K LOW base PSNR range is 27.98-42.51 dB (`ktx2-bc7-vs-weft.md`, line 19).

## 3. Comparison with BC7 / KTX2 encoders (newly measured, same machine, bark_willow)

Inputs: the same maps reduced to 8-bit (`vips copy in.png "out.png[bitdepth=8]"`) in `/tmp/sc4/bc/bark2k` and `/tmp/sc4/bc/bark4k`. Four maps per material (base, normal, arm, displacement), encoded one after another.

Commands:
- `bc7enc -q -g diffuse.png out.dds` and `... arm.png` (BC7); `bc7enc -q -g -5 nor_gl.png` (BC5); `bc7enc -q -g -4 displacement.png` (BC4). Tool: `~/.cache/bc7enc_rdo/bc7enc` (bc7enc_rdo b943862, local build). No RDO flag, **mip 0 only, no mip chain**.
- `toktx --t2 --encode uastc --uastc_quality 2 --zcmp 19 --genmipmap --threads 8 --assign_oetf {srgb|linear} out.ktx2 in.png` (KTX-Software 4.4.2), full mip chain, zstd supercompression.

| encoder | 2K time, 4 maps (s) | 4K time, 4 maps (s) | 2K bytes | 4K bytes | baseline / quality |
|---|---:|---:|---:|---:|---|
| `weft import --preset preview` | 8.8 | 31.1 | 3,715,355 | 14,856,475 | vs RGBA8: base 26.8/26.0 dB (2K/4K) |
| `weft import --preset low --iterations 1000` | 29.8 | 49.6 | 3,715,355 | 14,856,475 | vs RGBA8: base 30.0/30.6 dB |
| `weft import --preset low` | 188.1 | 200.0 | 3,715,355 | 14,856,475 | vs RGBA8: base 30.5/32.1 dB |
| `weft import --preset medium` | 380.4 | not run | 6,470,139 | not run | vs RGBA8: base 33.1 dB |
| bc7enc BC7/BC5/BC4, mip 0 only | 5.6 (1.18+2.21+1.65+0.57) | 22.9 (4.44+7.69+7.29+3.45) | 14,680,616 | 58,720,808 | BC7 diffuse vs RGBA8: 47.99 dB RGB (bc7enc self-reported, 2K) |
| toktx UASTC q2 + zstd19 + mips | 21.0 | 114.1 | 17,502,256 | 65,265,770 | not scored here; existing 4K range 45.3-53.9 dB base (`ktx2-bc7-vs-weft.md`) |

Byte notes (from `ls -l` in `/tmp/sc4/bc/*`): BC7/BC5/BC4 DDS mip 0: 2K 4,194,452 + 4,194,452 + 4,194,432 + 2,097,280 = 14,680,616 B; 4K 16,777,364 + 16,777,364 + 16,777,344 + 8,388,736 = 58,720,808 B (a full mip chain would add ~33%; not counted). KTX2 files (with mips, zstd): 2K 4,672,151 + 4,450,777 + 5,355,300 + 3,024,028 = 17,502,256 B; 4K 18,376,143 + 17,322,128 + 21,063,216 + 8,504,283 = 65,265,770 B. BC7 arm 2K PSNR (bc7enc, RGB) 46.86 dB.

Ratios (this machine, one run each): 4K weft LOW (200 s) is **~8.7x** slower than bc7enc (22.9 s) and **~1.75x** slower than toktx UASTC (114 s). At 2K it is ~34x and ~9x. weft preview at 4K (31 s) is in the same range as bc7enc 4K, but at 26 dB vs ~48 dB.

Caveat: different baselines. weft is scored against the RGBA8 source after `weft decompress`; the bc7enc number is bc7enc's own PSNR against the 8-bit source; the two 8-bit conversions differ slightly (vips shift vs `/257` rounding). The comparison is indicative, not exact. BC7 and weft are not equal-bytes: weft is 3.9-4x smaller than BC7 mip 0 (2K 3.72 MB vs 14.68 MB) and the quality gap (~30 dB vs ~48 dB) is the price; that trade-off is already documented in `ktx2-bc7-vs-weft.md`.

## 4. Gate

Rule from the task: if 4K LOW > 30-60 s per material, do not sell weft for hot-reload.

| 4K LOW wall | threshold | result |
|---|---|---|
| 200.0 s measured (199-252 s existing range, 6 materials) | 30-60 s | **FAIL** (3.3x-6.7x over even the loose bound) |

Preset usability for an artist iteration loop (one material, wall time, this machine):

| preset | 2K | 4K | usable interactively? |
|---|---|---|---|
| `preview` | 8.8-9.9 s | 31 s (of which 1.7 s training; ~30 s overhead) | 2K: yes, as a layout/"does it import" check only. 4K: borderline at ~30 s. Quality is poor (base 26-33 dB, normal p99 66° on bark): not for judging look. |
| `low --iterations 1000` | 30 s | 50 s | Marginal. Quality close to LOW at 3 dB lower base (bark 4K 30.6 vs 32.1 dB; normal p99 46° vs 40°). Acceptable as a "good enough to eyeball" pass at 2K; not true hot-reload (30-50 s). |
| `low --iterations 3000` | 76 s | not run | No. |
| `low` (default) | 188-239 s | 200-252 s | No. |
| `medium` | 380 s | not run (expect >2x LOW) | No. |
| `high`, `ultra`, `wide` | not run | not run | No (slower than medium by design). |

During iteration, an artist would keep the source PNG/BC7 path (bc7enc BC7: 5.6 s at 2K, 23 s at 4K for four maps; toktx 21 s / 114 s) and run `weft import` only on release candidates.

**Positioning:** weft is a **release / CDN build-farm encoder**: one deterministic ~200 s GPU job per 4K material, output fixed at ~14.9 MB (2K ~3.7 MB). For a project with, say, 500 materials at 4K LOW that is ~28 GPU-hours (500 x 200 s, existing + newly measured single-run figure, not a parallel-scaling test), i.e. an overnight farm job, not an editor action. Not hot-reload.


## 7. Iteration 2 — source-level optimizations (2026-12-18, this worktree)

The 200 s baseline was not dominated by the trainer alone. Profiling with a temporary
`weft import --profile` flag (GPU timestamp queries, skips export) and stage timers gave, on
4K bark_willow LOW preview:

| stage | before | after | why |
|---|---:|---:|---|
| read four 16-bit PNG maps + build channel planes | 5.2 s | 0.8-1.3 s | decode maps and convert planes in parallel with rayon (each output byte unchanged) |
| GPU setup (device, buffers, target mips, pipeline) | 5.2 s | 2.0-3.5 s | target mip chain and `values()` extraction in parallel with rayon |
| latent export (GPU VRAM -> CPU -> BC1 blocks) | 43.9 s | 2.5-3.3 s | GPU compaction shader copies the `value` word of every 16-byte `TsncGradientData` into a contiguous 4-byte-per-element staging buffer in **system RAM**, then rayon packs BC1 blocks; reading 15.8 MB instead of 63.4 MB per latent over PCIe BAR. The `.tsncx` output is byte-identical to the baseline (`cmp`) for preview and LOW. |
| training (100 iterations, preview) | 1.7 s | 1.7 s | unchanged; GPU timestamps: backward 13.4 ms/iter, Adam 7.7 ms/iter under contention |
| **4K preview wall** | **58.2 s** | **9.8 s** | byte-identical output |
| **4K LOW 1000 it wall** | **49.6 s** | **~26 s** (train 17.8 s + overhead ~8 s) | byte-identical output |
| **4K LOW 10000 it wall** | **200.0 s** | **181.5 s** | output byte-identical (`cmp` to baseline) |
| **2K LOW 1000 it wall** | **29.8 s** | **11.1 s** | same quality/bytes |

Commands:

```sh
# from this worktree, binary built with `cargo build --release -p weft-cli`
./target/release/weft import --material /tmp/bench_corpus_4k/bark_willow/raw \
  --out /tmp/sc4/opt/bark4k_low.tsncx --preset low
```

`--profile` is a new diagnostic flag on `weft import`: it prints per-kernel GPU timings and the
stage timers and exits before writing an output. It is not part of normal operation.

**Gate re-check.** 4K LOW at 181.5 s still **FAILS** the 30-60 s hot-reload gate (3-6x over).
4K LOW with `--iterations 1000` is ~26 s and 2K `--iterations 1000` is ~11 s, so a low-quality
iteration pass is now interactive at 2K and borderline at 4K. The positioning is unchanged:
release/CDN build farm, not hot-reload. Training itself (17.5 ms/iter, 10000 iterations) is now the
floor; beating the gate at full LOW quality needs a faster training kernel or fewer iterations,
not more host-side optimization.

The measured export speedup depends on the machine having resizable BAR: the old code read
mapped VRAM at ~22 s per 15 MB latent; the new staging buffer is plain host RAM. On a machine
without BAR, `Gpu::buffer` already fell back to host memory, so the speedup there is smaller.

## 5. Negative findings and limits

- Resolution does not reduce LOW cost (178.9 s at 2K vs 170.1 s at 4K training). Fixed ~30 s overhead at 4K means even a 100-iteration run is 31 s.
- Training time is ~17-18 ms/iteration on this GPU; any meaningful speedup needs fewer iterations (quality loss, see tables) or a faster trainer. A cheap lever is the ~30 s non-training overhead at 4K, not profiled here.
- Single runs, shared GPU/CPU (load 2-16): treat ±10-20% as noise. metal2k LOW (239 s) vs bark2k (188 s) shows that spread plus channel-count difference.
- 4K quality was scored for bark only; 2K for bark and metal. HIGH/ULTRA/WIDE, 4K medium, and other assets were not run (time-box).
- Quality of the downscaled 2K sources is not comparable to the 4K existing numbers.
- bc7enc here is not a quality-matched baseline for encoder speed (no RDO, mip 0 only); toktx includes mips and zstd. Neither tool uses the GPU.

## 6. Reproduce

```
# 2K sources
vips resize /tmp/bench_corpus_4k/bark_willow/raw/diffuse.png /tmp/sc4/bark2k/diffuse.png 0.5 --kernel lanczos3   # repeat for nor_gl, arm, displacement; metal_plate_02 -> /tmp/sc4/metal2k
tools/sc4-encode-timing-2k.sh      # 2K weft import matrix -> /tmp/sc4/out/times.txt
tools/sc4-encode-timing-4k.sh      # 4K bark preview / it1000 / low -> /tmp/sc4/out/times4k.txt
python3 tools/sc4-encode-score-2k.py ; python3 tools/sc4-encode-score-4k.py
```
The scripts hardcode `/tmp/sc4` and the main-checkout binary path; copy them as needed. They require `python3` with `numpy`+`Pillow`.
