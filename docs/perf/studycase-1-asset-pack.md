# Studycase 1 — 4K PBR asset pack / CDN, end to end

Date 2026-12-18. Baseline main `1429169`. GPU: AMD Radeon RX 9060 XT (RDNA4, RADV GFX1200).
CPU: Ryzen 7 5700X (16 threads). Tools: `weft 1.0.0-rc1` built from this commit
(`cargo build --release -p weft-cli`), zstd 1.5.7, `liboo2corelinux64.so.9` via
`/tmp/oodle-bench/oodlebench` (Kraken level 9), toktx v4.4.2, bc7enc_rdo b943862,
`lab/dds-metrics` `dds2ppm`.

This file consolidates the asset-pack study: what the six 4K materials cost in bytes and VRAM
under each representation, what the weft stack adds on top, which gates it passes, and where it
loses. It is a merge of the existing `docs/perf/ktx2-bc7-vs-weft.md` (sizes and quality per
representation), the VT page-cache VRAM numbers in `docs/perf/vt-page-cache.md`, and the
RDO / btrans / Oodle packaging numbers from Studycase 5 (`sc5-oodle/docs/perf/studycase-5-oodle-rdo.md`),
plus measurements re-run in this task. Every number carries a provenance tag and its baseline:
**[existing]** = copied from those measurements (same corpus, same machine), **[new]** = measured
here through `tools/studycase1/regen.py`.

## Question

Can a 4K PBR asset pack (base, normal, arm, displacement per material) ship from a CDN at
**>= 2.5x smaller than a 4K BC1/BC5/BC4 DDS mip chain compressed with the same outer codec**,
with **base PSNR loss <= 0.3 dB** and **normal p99 angular loss <= 2 deg** versus the weft
baseline, when the pack uses the current default **RDO-4** training and the **`weft pack`**
(btrans + zstd) container? And what does that cost in VRAM and encode time?

## Verdict

| # | gate | threshold | measured | result |
|---|---|---|---:|---|
| 1 | size vs BC1/BC5/BC4 4K chain + Oodle, same codec | >= 2.5x | **2.85x** RDO-4 + Kraken 9 (204,267,693 / 71,567,338); **3.06x** with `weft pack` + Kraken 9 (66,753,185); **3.18x** RDO-4 + `weft pack` vs BC1 chain + zstd -19 (214,018,314 / 67,390,506) | **PASS** |
| 1b | same, vs BC7/BC5/BC4 4K chain + Oodle | (info) | 4.16x / 4.46x | PASS |
| 2 | base PSNR drop, RDO-4 vs baseline | <= 0.3 dB | mean **-0.02 dB**, worst **-0.59 dB** (green_metal_rust); 1/6 assets over the limit | **FAIL (1/6)** |
| 3 | normal p99 angular drop, RDO-4 vs baseline | <= 2 deg | worst **+1.04 deg** (cobblestone_floor_08); mean +0.25 deg | **PASS** |
| 4 | container pack/unpack roundtrip | byte-identical | WPKD `.weftp` unpack = SHA-256 match, `.tsncx` container pack/unpack = `cmp` identical, rebuilt container = byte-identical to the corpus `.weft` | **PASS** |

Overall: **PASS on size, PASS on normals, FAIL on base PSNR for 1 of 6 assets, PASS on roundtrip.**
The failure is real but small and local to `green_metal_rust`; do not publish an unqualified
"RDO-4 is quality-neutral".

## Corpus

Six Poly Haven 4K PBR materials under `/tmp/bench_corpus_4k` **[existing]**:

| asset | maps | channels in the bundle | source PNGs | `.weft` (LOW, pre-RDO) |
|---|---:|---:|---:|---:|
| bark_willow | 4 | 9 | 274,390,741 B | 14,856,475 B |
| cobblestone_floor_08 | 4 | 9 | 109,069,868 B | 14,856,475 B |
| corrugated_iron | 4 | 9 | 203,047,648 B | 14,856,482 B |
| fabric_pattern_07 | 3 (no displacement) | 8 | 137,829,602 B | 14,856,462 B |
| green_metal_rust | 4 | 9 | 114,958,468 B | 14,856,475 B |
| metal_plate_02 | 4 | 9 | 225,491,103 B | 14,856,587 B |
| **total** | | | **1,064,787,430 B** | **89,138,956 B** |

All six are 4K with 8-9 stored channels (12 padded network outputs for the four-map assets), so
they satisfy "4K, >= 6 channels". Sources are the 4K PNG maps (Poly Haven `files.json` in each
asset folder), laid out as `raw/{diffuse,nor_gl,arm,displacement}.png`. The baseline bundles were
trained before commit `93827b3` added RDO levels; the RDO-4 bundles are
`weft import --preset low` with the current default `--rdo-drop 4`, cached at
`~/.cache/weft-bench/rdo4/<asset>.weft`. Both the baseline and RDO-4 bundles are exactly
89,138,956 B raw (RDO only changes bit values, the file size is the same).

Note the bundle size scales with source resolution (LOW latents are 1/1, 1/2, 1/4, 1/8 of the
material per `crates/weft-encode/src/lib.rs`), so `14.86 MB` is the 4K number, not a constant.

## Commands

```sh
# driver used for every byte total in this file (default: re-measures the weft family, ~5 min)
tools/studycase1/run.sh                 # writes docs/perf/studycase-1-asset-pack.json
tools/studycase1/run.sh --quick         # seconds, reuses ~/.cache/weft-bench/studycase1/sizes.json

# what the driver runs, per asset and per representation:
weft pack <asset>.weft -o <asset>.weftp --level 19                     # btrans + zstd -19
weft unpack <asset>.weftp -o <out>.weft && cmp <out>.weft <asset>.weft
zstd -19 -T1 -q -c <file> | wc -c                                      # raw weft / DDS outer size
/tmp/oodle-bench/oodlebench kraken 9 <file>                            # Oodle Kraken 9
# external btrans+K9: split each btrans segment into c0_lo|c0_hi|c1_lo|c1_hi|indices,
# compress each stream with Oodle, sum (this is what `weft pack` does with zstd)
weft import --material /tmp/bench_corpus_4k/<asset>/raw --out <asset>.weft --preset low --rdo-drop 4
weft dds-cache <asset>.weft <dir>                                      # BC1/BC5/BC4 full chain
weft dds-cache --bc7 --bc7enc <bc7enc> <asset>.weft <dir>              # BC7 base/arm
toktx --t2 --encode uastc --uastc_quality 2 --zcmp 19 --genmipmap ...  # KTX2 UASTC + Zstd
```

Quality numbers (PSNR / normal angles) are not re-derived here: they are mip-0 scores against
the source PNGs produced by `tools/bench-ktx2-vs-weft.py` and stored in
`docs/perf/ktx2-bc7-vs-weft.json` **[existing]**. Re-scoring is a separate hours-long pass.

## 1. Bytes

### 1.1 Totals (bytes on disk)

All rows are the sum over the six assets. "weft" rows are the raw `.weft` bytes; the outer-codec
columns compress those raw bytes, so they are not additive with each other.

| representation | total bytes | x source PNG | x weft baseline |
|---|---:|---:|---:|
| source PNGs | 1,064,787,430 | 1.000x | 11.95x |
| weft baseline (LOW, no RDO), raw | 89,138,956 | 0.084x | 1.000x |
| weft baseline + zstd -19 | 85,672,987 | 0.080x | 0.961x |
| weft baseline + Oodle Kraken 9 | 85,715,526 | 0.081x | 0.961x |
| weft baseline + `weft pack` (btrans + zstd -19) | 81,929,443 | 0.077x | 0.919x |
| weft **RDO-4** raw | 89,138,956 | 0.084x | 1.000x |
| weft RDO-4 + zstd -19 | 77,436,788 | 0.073x | 0.869x |
| weft RDO-4 + Oodle Kraken 9 | 71,567,338 | 0.067x | 0.803x |
| **weft RDO-4 + `weft pack` (btrans + zstd -19)** | **67,390,506** | **0.063x** | **0.756x** |
| weft RDO-4 + btrans + Oodle Kraken 9 (external) | 66,753,185 | 0.063x | 0.749x |
| DDS BC1/BC5/BC4, 4K 13-mip chain, raw | 324,363,300 | 0.305x | 3.639x |
| DDS BC1/BC5/BC4 + zstd -19 | 214,018,314 | 0.201x | 2.401x |
| DDS BC1/BC5/BC4 + Oodle Kraken 9 | 204,267,693 | 0.192x | 2.292x |
| DDS BC7/BC5/BC4, 4K 13-mip chain, raw | 458,581,188 | 0.431x | 5.145x |
| DDS BC7/BC5/BC4 + zstd -19 | 310,768,928 | 0.292x | 3.486x |
| DDS BC7/BC5/BC4 + Oodle Kraken 9 | 297,981,174 | 0.280x | 3.343x |
| KTX2 UASTC q2 + Zstd 19 (already supercompressed) | 330,625,016 | 0.311x | 3.709x |
| BC1/BC5/BC4 at 2048^2 (equal-bytes point, raw) | 81,093,668 | 0.076x | 0.910x |
| BC7/BC5/BC4 at 1792^2 (equal-bytes point, raw) | 87,779,812 | 0.082x | 0.985x |

Reproduced headline totals **[new]**, all nine exact against the consolidated study (the driver
prints `delta +0` for each): baseline 89,138,956 / 85,672,987 zstd / 85,715,526 Oodle /
81,929,443 pack; RDO-4 89,138,956 / 77,436,788 zstd / 71,567,338 Oodle / 67,390,506 pack /
66,753,185 btrans+K9. `tools/studycase1/run.sh --quick` recomputes all of them in seconds from
the cached sizes; the default mode re-measured them from the bundles and got the same numbers.

Reading the stack (all vs the 85,672,987 B baseline `.weft` + zstd -19):

| step | total bytes | saving vs baseline+zstd | added by this step |
|---|---:|---:|---:|
| baseline + zstd -19 | 85,672,987 | - | - |
| baseline + `weft pack` | 81,929,443 | 4.4% | btrans: 4.4% |
| RDO-4 + zstd -19 | 77,436,788 | 9.6% | RDO-4: 9.6% |
| RDO-4 + Oodle | 71,567,338 | 16.5% | Oodle over zstd: 7.6% |
| RDO-4 + `weft pack` | 67,390,506 | 21.4% | btrans over RDO-4+zstd: 13.0% |
| RDO-4 + btrans + Oodle | 66,753,185 | 22.1% | Oodle over btrans+zstd: **0.95%** |

### 1.2 Same-codec ratios (the gate)

Two DDS baselines are kept apart, because they are not iso-quality:

- **via-weft** = `weft dds-cache` from the decoded bundle. Same loss as weft, so this is the
  iso-quality comparison. Full 4K mip chain, measured. **[existing]**
- **direct** = bc7enc from the source PNGs (4K), i.e. BC quality far above weft. Only mip 0 was
  compressed; the full-chain column is the mip-0 compressed size x 4/3 (an estimate, not a
  build). **[existing estimate]**

| comparison (same outer codec on both sides) | DDS bytes | weft bytes | ratio | gate (>=2.5x) |
|---|---:|---:|---:|---|
| BC1/5/4 4K via-weft chain, Kraken 9 vs RDO-4 + Kraken 9 | 204,267,693 | 71,567,338 | **2.85x** | PASS |
| BC1/5/4 4K via-weft chain, Kraken 9 vs RDO-4 + `weft pack` + Kraken 9 | 204,267,693 | 66,753,185 | **3.06x** | PASS |
| BC1/5/4 4K via-weft chain, zstd -19 vs RDO-4 + `weft pack` | 214,018,314 | 67,390,506 | **3.18x** | PASS |
| BC1/5/4 4K direct, Kraken 9 est. (195,737,149) vs RDO-4 + Kraken 9 | 195,737,149 | 71,567,338 | **2.74x** | PASS |
| BC1/5/4 4K direct, Kraken 9 est. vs RDO-4 + btrans + Kraken 9 | 195,737,149 | 66,753,185 | **2.93x** | PASS |
| BC1/5/4 4K direct, zstd -19 est. (205,794,011) vs RDO-4 + `weft pack` | 205,794,011 | 67,390,506 | **3.05x** | PASS |
| BC7/5/4 4K via-weft chain, Kraken 9 vs RDO-4 + Kraken 9 | 297,981,174 | 71,567,338 | 4.16x | PASS |
| BC7/5/4 4K direct, Kraken 9 est. (305,554,880) vs RDO-4 + btrans + Kraken 9 | 305,554,880 | 66,753,185 | 4.58x | PASS |
| KTX2 UASTC q2 + Zstd 19 (already compressed) vs RDO-4 + `weft pack` | 330,625,016 | 67,390,506 | 4.91x | PASS |

The gate is met at the corpus level with **2.85x** against the honest iso-quality BC1/BC5/BC4
chain and **3.06x** once the shipped `weft pack` layer is used. Per asset, however, the ratio
spread is wide and **2 of 6 assets are below 2.5x** against BC1/5/4 + Kraken 9:

| asset | RDO-4 + pack (zstd) | RDO-4 + Kraken 9 | BC1/5/4 K9 | ratio (pack) | btrans+K9 | ratio (btrans+K9) | BC7/5/4 K9 | ratio | KTX2 | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bark_willow | 11,235,668 | 12,023,829 | 41,958,045 | 3.73x | 11,217,360 | 3.74x | 56,427,387 | 5.03x | 65,314,420 | 5.82x |
| cobblestone_floor_08 | 11,391,857 | 12,175,826 | 44,229,970 | 3.88x | 11,188,365 | 3.95x | 61,519,838 | 5.50x | 65,373,046 | 5.84x |
| corrugated_iron | 11,403,270 | 12,098,096 | 31,511,236 | 2.76x | 11,376,139 | 2.77x | 44,554,687 | 3.92x | 52,544,091 | 4.62x |
| fabric_pattern_07 | 11,065,648 | 11,746,735 | 34,036,120 | 3.08x | 10,951,430 | 3.11x | 52,614,897 | 4.80x | 51,713,017 | 4.72x |
| green_metal_rust | 11,348,084 | 12,065,986 | 25,598,305 | **2.26x** | 11,237,264 | **2.28x** | 40,663,533 | 3.62x | 50,610,979 | 4.50x |
| metal_plate_02 | 10,945,979 | 11,456,866 | 26,934,017 | **2.46x** | 10,782,627 | **2.50x** | 42,200,832 | 3.91x | 45,069,463 | 4.18x |

"Ratio (pack)" = BC1/5/4 chain / weft pack size; the btrans+K9 column divides by the measured
btrans+Kraken total. Smooth materials (metal_plate_02, green_metal_rust) compress well as BC and
are where 2.5x does not hold per asset.

### 1.3 Per-asset bytes

| asset | maps | source PNGs | weft baseline | RDO-4 + pack | RDO-4 + Kraken 9 | RDO-4 + btrans + Kraken 9 | KTX2 | BC1/5/4 raw | BC7/5/4 raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bark_willow | 4 | 274,390,741 | 14,856,475 | 11,235,668 | 12,023,829 | 11,217,360 | 65,314,420 | 55,924,712 | 78,294,360 |
| cobblestone_floor_08 | 4 | 109,069,868 | 14,856,475 | 11,391,857 | 12,175,826 | 11,188,365 | 65,373,046 | 55,924,712 | 78,294,360 |
| corrugated_iron | 4 | 203,047,648 | 14,856,482 | 11,403,270 | 12,098,096 | 11,376,139 | 52,544,091 | 55,924,712 | 78,294,360 |
| fabric_pattern_07 | 3 | 137,829,602 | 14,856,462 | 11,065,648 | 11,746,735 | 10,951,430 | 51,713,017 | 44,739,740 | 67,109,388 |
| green_metal_rust | 4 | 114,958,468 | 14,856,475 | 11,348,084 | 12,065,986 | 11,237,264 | 50,610,979 | 55,924,712 | 78,294,360 |
| metal_plate_02 | 4 | 225,491,103 | 14,856,587 | 10,945,979 | 11,456,866 | 10,782,627 | 45,069,463 | 55,924,712 | 78,294,360 |
| **total** | | **1,064,787,430** | **89,138,956** | **67,390,506** | **71,567,338** | **66,753,185** | **330,625,016** | **324,363,300** | **458,581,188** |

## 2. VRAM

Two different questions are mixed if these are put in one column: what a representation costs
resident in VRAM, and what the weft VT path costs. Bytes are exact chain sizes (mip sum) where
the representation is a full chain; MiB = bytes / 1,048,576.

| representation | bytes | MiB | note |
|---|---:|---:|---|
| RGBA8, 4 maps, 13-mip 4K chain | 357,913,936 | 341.3 | uncompressed reference **[existing]** (4 x 89.5 MB) |
| BC1/BC5/BC4, 4 maps, 13-mip 4K chain | 55,924,712 | 53.3 | measured `weft dds-cache` output **[new]** |
| BC7/BC5/BC4, 4 maps, 13-mip 4K chain | 78,294,360 | 74.7 | measured `weft dds-cache --bc7` output **[new]** |
| `.weft` bundle (RDO-4, 4K LOW) | 14,856,587 | 14.2 | on disk and as resident latents; adds decode output textures, not counted here |
| `.weftp` pack (best packaging, 4K LOW) | 10,945,979-11,403,270 | 10.4-10.9 | metal_plate_02 .. corrugated_iron |
| weft VT path, 64 MiB page cache + decode job | 88,457,504 | 84.4 | 226 slots x 295,936 B + 21,575,968 B, michel 13-output reference set **[existing]** |
| weft VT path, 128 MiB page cache + decode job | 155,634,976 | 148.4 | 453 slots, 96.86% hit rate, michel set **[existing]** |
| Godot slice decode-once baseline | 216,185,456 | 206.2 | 3 x 4096^2 RGBA8 + network **[existing]** |

Ratios: the raw `.weft` bundle is **24.1x** smaller than the RGBA8 4-map chain (341.3 / 14.2)
and **3.76x** smaller than the BC1/5/4 chain (53.3 / 14.2). The VT path is a different trade:
64 MiB cache + decode job (84.4 MiB) is **2.44x** smaller than the 206.2 MiB slice baseline and
**4.04x** smaller than the RGBA8 chain, but it is **larger** than a plain BC1/5/4 chain (53.3 MiB)
or BC7 chain (74.7 MiB). VRAM is only a weft win against uncompressed RGBA8 (or against
decode-once), never against a block-compressed cache at the same quality target.

The VT numbers are for the michel 13-output reference set (16 channels/page) because the
`weft-vk` tile shaders are specialized to that network shape, not for the LOW 12-output bundles
of this corpus; do not read 341.3 MiB / 14.2 MiB as a sampled-texture ratio.

## 3. Quality (mip 0 vs source PNG)

Scored by `tools/bench-ktx2-vs-weft.py` in the 8-bit sRGB domain; normal maps are compared as
unit vectors (mean and p99 angular error), displacement as PSNR over the 16-bit source scaled to
8 bits. **[existing]**

| asset | representation | base / arm PSNR | normal mean / p99 | disp PSNR |
|---|---|---|---:|---:|
| bark_willow | weft baseline | 31.53 / 29.08 dB | 11.76 / 39.91 deg | 36.50 dB |
| bark_willow | weft RDO-4 | 32.07 / 28.54 dB | 11.90 / 39.69 deg | 35.05 dB |
| bark_willow | DDS BC1/5/4 via weft 4K | 31.32 / 28.97 dB | 12.13 / 39.95 deg | 36.49 dB |
| cobblestone_floor_08 | weft baseline | 30.39 / 33.40 dB | 7.17 / 31.54 deg | 34.10 dB |
| cobblestone_floor_08 | weft RDO-4 | 30.35 / 33.39 dB | 7.41 / 32.58 deg | 33.18 dB |
| cobblestone_floor_08 | DDS BC1/5/4 via weft 4K | 30.06 / 33.10 dB | 7.39 / 32.75 deg | 34.09 dB |
| corrugated_iron | weft baseline | 36.49 / 31.10 dB | 5.11 / 17.93 deg | 35.29 dB |
| corrugated_iron | weft RDO-4 | 36.56 / 31.32 dB | 5.15 / 17.93 deg | 34.21 dB |
| corrugated_iron | DDS BC1/5/4 via weft 4K | 35.95 / 31.09 dB | 5.15 / 17.95 deg | 35.28 dB |
| fabric_pattern_07 | weft baseline | 28.04 / 32.86 dB | 3.71 / 11.51 deg | n/a |
| fabric_pattern_07 | weft RDO-4 | 27.98 / 33.07 dB | 3.90 / 11.75 deg | n/a |
| fabric_pattern_07 | DDS BC1/5/4 via weft 4K | 27.82 / 32.67 dB | 3.75 / 11.62 deg | n/a |
| green_metal_rust | weft baseline | 42.51 / 36.04 dB | 0.39 / 1.90 deg | 36.06 dB |
| green_metal_rust | weft RDO-4 | 41.92 / 36.13 dB | 0.40 / 2.01 deg | 35.24 dB |
| green_metal_rust | DDS BC1/5/4 via weft 4K | 41.70 / 35.44 dB | 0.39 / 1.90 deg | 36.03 dB |
| metal_plate_02 | weft baseline | 38.03 / 30.07 dB | 1.00 / 13.22 deg | 39.45 dB |
| metal_plate_02 | weft RDO-4 | 38.00 / 30.00 dB | 1.08 / 13.52 deg | 38.27 dB |
| metal_plate_02 | DDS BC1/5/4 via weft 4K | 36.95 / 29.38 dB | 1.01 / 13.53 deg | 39.43 dB |

### 3.1 RDO-4 delta vs baseline

| asset | base PSNR | arm PSNR | normal mean | normal p99 | disp PSNR |
|---|---:|---:|---:|---:|---:|
| bark_willow | +0.541 dB | -0.538 dB | +0.141 deg | -0.222 deg | -1.45 dB |
| cobblestone_floor_08 | -0.039 dB | -0.005 dB | +0.241 deg | +1.040 deg | -0.93 dB |
| corrugated_iron | +0.070 dB | +0.225 dB | +0.036 deg | +0.001 deg | -1.08 dB |
| fabric_pattern_07 | -0.059 dB | +0.215 dB | +0.186 deg | +0.246 deg | n/a |
| green_metal_rust | **-0.592 dB** | +0.096 dB | +0.016 deg | +0.102 deg | -0.82 dB |
| metal_plate_02 | -0.029 dB | -0.067 dB | +0.077 deg | +0.304 deg | -1.18 dB |
| **gate** | mean **-0.018 dB**, worst **-0.592 dB**: FAIL 1/6 | worst -0.538 dB | worst +0.241 deg | worst **+1.040 deg**: PASS (limit 2) | always -0.8..-1.5 dB (not gated) |

Displacement PSNR always drops 0.8-1.5 dB under RDO-4; that is the visible cost of the 9.6%
bit saving and is not part of the stated gate. btrans and Oodle are lossless and add no quality
cost.

## 4. Encode time

Measured with the GPU shared with other workers (`gpu_busy_percent` 6-100% during the runs, load
average 3-17), so treat these as upper bounds, not clean-machine numbers.

| step | scope | time | note |
|---|---|---:|---|
| `weft import --preset low` (RDO-4 default) | per 4K 4-map asset | 199.3-252.2 s (6 assets) | **[existing]** `benchmark_matrix.tsv` `import_s`; GPU shared |
| `weft import --preset low --rdo-drop 4`, one asset re-run | metal_plate_02 | **260.6 s** training (5m07 wall incl. GPU-lock wait and setup) | **[new]** output byte-identical to the cached bundle (`sha256 b06f0472…a3deb378`), so RDO-4 training is deterministic here |
| `weft import --rdo-drop 5` | per asset | 280-391 s | **[existing]** sc5, 3 assets |
| `weft pack --level 19` (btrans + zstd) | per 4K bundle | 3.8 s mean (45.6 s for 12 packs) | **[new]** 6 baseline + 6 RDO-4 |
| zstd -19 on the raw bundle | per 4K bundle | 5.3 s mean (63.9 s for 12 files) | **[new]** |
| Oodle Kraken 9 on the raw bundle | per 4K bundle | ~9 s (8.65 s single metal_plate_02 run) | **[new]** |
| extern btrans + Kraken 9 (20 streams + meta) | per 4K bundle | ~10 s | **[new]** |
| full DDS BC1/5/4 bake | metal_plate_02 | 7.13 s | **[existing]** `bake_ms` |
| toktx KTX2 UASTC q2 encode | per map | not measured | - |

Distribution-side cost is small: a 4K bundle packs in 3.8 s (45.6 s for the twelve packs behind
this table, baseline and RDO-4), and the RDO-4 training itself is the same 200-260 s as baseline
training (RDO is a quantization choice during the existing training loop, not an extra pass).
The fresh metal_plate_02 retrain finished in 260.6 s and produced the cached bundle byte for
byte (same SHA-256), so the RDO-4 numbers in this file can be rebuilt from source exactly.

## 5. Container / packaging roundtrip

Verified on `metal_plate_02` (the other five use the same code path):

```sh
weft pack ~/.cache/weft-bench/rdo4/metal_plate_02.weft -o /tmp/sc1/packtest/mp.weftp --level 19
# packed ... (14856587 -> 10945979 bytes, 26.3% saved, 1.357x), sha256 b06f0472...a3deb378
weft unpack /tmp/sc1/packtest/mp.weftp -o /tmp/sc1/packtest/mp.unpacked.weft
cmp /tmp/sc1/packtest/mp.unpacked.weft ~/.cache/weft-bench/rdo4/metal_plate_02.weft   # identical

weft container unpack /tmp/bench_corpus_4k/metal_plate_02/metal_plate_02.weft -o /tmp/cont
weft container pack --tsnc /tmp/cont/metal_plate_02.tsnc --out /tmp/cont/rebuilt.tsncx
cmp /tmp/cont/rebuilt.tsncx /tmp/bench_corpus_4k/metal_plate_02/metal_plate_02.weft       # identical
weft container unpack /tmp/cont/rebuilt.tsncx -o /tmp/cont/back
# .tsnc, .channels, .dims all cmp-identical to the unpacked sections
```

Result: `WPKD` pack/unpack is byte-identical to the input bundle, and the `.tsncx` container
roundtrip reproduces the corpus `.weft` byte for byte (14,856,587 B: 14,856,447 B tsnc +
0 B plane + 140 B container). **The recommendation is verified end to end:** train with the
default RDO-4, ship `weft pack` (btrans + zstd -19), keep Oodle as an optional extra that buys
**0.95%** (Kraken 9) / 1.5% (Leviathan 9) over the shipped layer.

## 6. Recommendation

1. **Default stays RDO-4.** Raw size is unchanged (89.1 MB across the corpus), and it is worth
   9.6% after zstd and 13% once btrans is applied; quality cost is -0.02 dB mean base PSNR and
   +0.25 deg mean normal p99, with `green_metal_rust` the one asset over the 0.3 dB limit.
2. **Packaging: `weft pack` (btrans + zstd -19).** 67,390,506 B for the corpus (0.756x the
   baseline bundle, 5.3 MB saved vs RDO-4 + zstd alone). It is lossless and self-describing,
   verifies SHA-256 on unpack, and roundtrips byte-identically.
3. **Oodle is optional and not worth a proprietary dependency:** +0.95% Kraken 9 / +1.5%
   Leviathan 9 over btrans + zstd; once the streams are transposed, zstd captures almost all of
   what Oodle adds.
4. **Defensible size claim:** "a 4K PBR material ships in ~11 MB (67.4 MB for six), versus a
   4K BC1/BC5/BC4 mip chain at 204 MB after Kraken 9 (+/- per asset: 2.3-4.0x smaller) and a
   BC7 chain at 298 MB (3.6-5.5x); at lower fidelity than either." Do not quote 2.5x+ per
   material without the per-asset caveat (metal_plate_02 and green_metal_rust fall to 2.5x /
   2.3x).
5. **CDN path:** train once, `weft pack`, upload 67.4 MB for the six materials, download,
   `weft unpack` (SHA-256 verified), decode in engine. That is **11.2 MB per material** mean
   versus 34.0 MB per material for the BC1/5/4 4K chain + Kraken 9 (204.3 MB / six) and 49.7 MB
   for BC7/5/4 + Kraken 9.
6. **Do not use RDO-5** (sc5): saves ~13% more but costs 2.2-3.3 dB base PSNR and up to 9 deg
   normal p99.

## 7. Negative results and boundaries (read before pitching)

- **Equal bytes, weft loses.** BC1/BC5/BC4 at 2048^2 is 13,981,672 B raw per four-map asset
  (0.91x the `.weft` baseline) and beats weft LOW on base PSNR for 5/6 assets, arm PSNR for
  4/6, and normal p99 for 6/6; displacement 5/5. Downloaded, the 2K BC1 set compresses to
  42,101,686 B (zstd -19) / 40,020,206 B (Kraken 9), i.e. **0.62x / 0.59x** the RDO-4 pack
  size. Weft's
  wins at equal bytes are metal_plate_02 base/arm and green_metal_rust arm only. The advantage is
  resolution: at 4K the BC chains are 3-5x larger.
- **The 2K case is a tie at best.** The 2K extended bundle (LOW base + NP03 normal plane) totals
  9,491,172 B against a BC5-layout 2K chain at 9,538,912 B, and loses on `green_metal_rust` by
  -0.95 dB PSNR; MEDIUM does not fix it (12,245,956 B @ 47.853 dB vs BC5 12,589,472 B @
  48.438 dB) **[existing, docs/bible/decisions.md]**. At 1K-2K there is no clear weft win.
- **`green_metal_rust` RDO-4 base PSNR -0.592 dB** breaks the 0.3 dB gate. Its normals are nearly
  flat already (p99 1.90 deg baseline), so the loss sits in the base/arm channels; RDO-4's win on
  this asset is size, not fidelity (2.28x per asset vs BC1+K9, the lowest of the six).
- **Per-asset size gate fails on smooth materials:** metal_plate_02 2.46-2.50x and
  green_metal_rust 2.26-2.28x against BC1/5/4 + Kraken 9; the corpus total (2.85-3.06x) is what
  passes.
- **VRAM is not a win over BC caches:** the VT path at 64 MiB cache is 84.4 MiB, larger than a
  BC1/5/4 chain (53.3 MiB) and a BC7 chain (74.7 MiB); it only beats RGBA8 (341.3 MiB) and the
  decode-once Godot baseline (206.2 MiB).
- **Quality rows are mip 0 only.** No lit FLIP/SSIM, no mips 1+ quality, no Godot runtime.
  KTX2/BC7 4K are not iso-quality baselines (they are 11-18 dB better on base than weft LOW);
  the iso-quality BC baseline is the via-weft chain.
- **Baseline vs RDO-4 are separate training runs**, so the deltas include run-to-run noise
  (bark_willow's +0.54 dB is noise, not an RDO gain). Re-training the baseline with
  `--rdo-drop 0` under the current code would isolate RDO; not done here.
- **Encode times were measured with the GPU shared** with another worker; they are upper bounds.

## 8. Reproduce

```sh
# bytes, ratios, gates (~5 min; --quick reuses the cache in seconds)
tools/studycase1/run.sh
tools/studycase1/run.sh --quick

# the driver writes docs/perf/studycase-1-asset-pack.json and
# ~/.cache/weft-bench/studycase1/sizes.json; exit code 1 if a headline total drifts
# by more than 4096 B (pack headers/meta differ by <1 KB between builds)

# one-time inputs, if the caches are missing:
#   corpus: /tmp/bench_corpus_4k (Poly Haven 4K PNGs; see files.json per asset)
#   RDO-4 bundles: weft import --material /tmp/bench_corpus_4k/<asset>/raw \
#                    --out ~/.cache/weft-bench/rdo4/<asset>.weft --preset low   # rdo-drop 4 default
#   DDS caches: weft dds-cache [--bc7] <asset>.weft ~/.cache/weft-bench/dds_bc1|dds_bc7/<asset>
#   KTX2: toktx per map (see docs/perf/ktx2-bc7-vs-weft.md)
#   quality: tools/bench-ktx2-vs-weft.py --corpus /tmp/bench_corpus_4k ... (hours)
```

Raw driver output for the run behind this file (drop `--quick` to regenerate):

```
weft_baseline_raw                89,138,956   delta +0
weft_baseline_zstd19             85,672,987   delta +0
weft_baseline_oodle_k9           85,715,526   delta +0
weft_baseline_btrans_z19         81,929,443   delta +0
weft_rdo4_raw                    89,138,956   delta +0
weft_rdo4_zstd19                 77,436,788   delta +0
weft_rdo4_oodle_k9               71,567,338   delta +0
weft_rdo4_btrans_z19             67,390,506   delta +0
weft_rdo4_btrans_k9              66,753,185   delta +0
raw_png_bytes                 1,064,787,430
bc1_chain_raw                   324,363,300     bc1_chain_zstd19  214,018,314   bc1_chain_oodle_k9  204,267,693
bc7_chain_raw                   458,581,188     bc7_chain_zstd19  310,768,928   bc7_chain_oodle_k9  297,981,174
ktx2_uastc_total                330,625,016
gates: size vs BC1+K9 PASS (2.854x), vs BC1+zstd PASS (3.176x), vs BC7+K9 PASS (4.164x),
       base PSNR <= 0.3 dB FAIL (green_metal_rust -0.592), normal p99 <= 2 deg PASS (+1.040)
```
