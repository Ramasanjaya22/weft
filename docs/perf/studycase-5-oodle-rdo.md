# Studycase 5: RDO + split-stream + Oodle against DDS BCn + Oodle

Date 2026-12-18. weft binary: `/mnt/karya/@workspace/ntc-rs/target/release/weft` built at main `1429169` (`weft 1.0.0-rc1`).
Machine: Ryzen 7 5700X (16 threads), RX 9060 XT (RADV). Heavy runs went through `pc-resource-cap/run-capped.sh` (4 CPUs); the GPU was shared with another worker, so training times are inflated.
Oodle: `/tmp/oodle-bench/oodlebench <kraken|leviathan> 9 <file>` (liboo2corelinux64.so.9). zstd 1.5.7, `zstd -19 -T1`.

## Question

What is the real extra saving of RDO level 4 (and 5), the `weft pack` split-stream layer (btrans) and Oodle over a raw `.weft` + zstd, and does "4-5x smaller than DDS BCn + Oodle" hold?

## Verdict (read this first)

| gate | result |
|---|---|
| size: >= 3x smaller than DDS BCn + Oodle (same codec on both sides) | **FAIL (narrowly) against BC1/BC5/BC4 + Oodle** (2.74x RDO-4 + Kraken 9; 2.93x with btrans; 3.05x only when both sides use zstd -19 and weft uses `weft pack`), **PASS only against BC7/BC5/BC4** (4.23-4.58x), where weft has far lower fidelity |
| quality: base PSNR drop <= 0.3 dB, normal p99 drop <= 2 deg (RDO-4 vs baseline) | **PARTIAL**: mean base delta -0.02 dB, worst normal p99 +1.04 deg PASS; worst base drop -0.59 dB (green_metal_rust) breaks the 0.3 dB limit on 1 of 6 assets |
| overall | **PARTIAL.** Do not publish an unqualified "4-5x". Defensible wording: "about 2.7-2.9x smaller than a BC1/BC5/BC4 4K mip chain with Oodle (1.9x-3.8x per asset), about 4.2-4.6x smaller than BC7/BC5/BC4 with Oodle, at lower fidelity than either." |

RDO-5 (selector-only) saves much more but fails the quality gate on all 3 assets tried (base -2.2 to -3.3 dB; normal p99 +0.6 to +9.1 deg). It is not a candidate.

Every number below states its baseline. Provenance tags: **[existing]** from `docs/perf/ktx2-bc7-vs-weft.md/.json` (same corpus, 2026-12-18); **[new]** measured in this study. Three baselines are never mixed in one ratio: weft vs DDS vs KTX2.

## 1. weft family: RDO x btrans x codec (6 x 4K assets, totals in bytes)

Inputs: baseline `.weft` = `/tmp/bench_corpus_4k/<asset>/<asset>.weft` (pre-RDO, 89,138,956 B). RDO-4 `.weft` = `/home/rama/.cache/weft-bench/rdo4/<asset>.weft` (`weft import --preset low`, default `--rdo-drop 4`, same size 89,138,956 B raw). RDO-4 and baseline are different training runs. All `.weft` are the same raw size; RDO only changes bit values, so the saving appears only after an outer codec.

"btrans" = the five byte-transposed streams per BC1 latent (`c0_lo | c0_hi | c1_lo | c1_hi | indices`) compressed independently. With zstd -19 this is exactly what `weft pack` writes (actual files: baseline 81,929,443 B, RDO-4 67,390,506 B; the 12 KB difference from my stream sum is meta/headers). **btrans + Oodle is an external experiment** (`tools/studycase5/btrans_exp.py` splits the same streams and calls `oodlebench`); `weft pack` has no Oodle codec.

| weft variant | raw | zstd -19 | Oodle Kraken 9 | Oodle Leviathan 9 | btrans + zstd -19 | btrans + Kraken 9 | btrans + Leviathan 9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 89,138,956 | 85,672,987 [existing, reproduced] | 85,715,526 [existing, reproduced] | 84,862,464 [new] | 81,917,563 [new; `weft pack` file 81,929,443] | 81,363,233 [new] | 80,839,960 [new] |
| RDO-4 | 89,138,956 | 77,436,788 [existing, reproduced] | 71,567,338 [existing, reproduced] | 70,819,283 [new] | 67,378,553 [new; `weft pack` files 67,390,506] | 66,753,185 [new] | 66,354,074 [new] |

Per-asset: `/tmp/sc5/exp_base.json`, `exp_rdo4.json` (provenance of the table below).

| asset | baseline raw | base z19 | base K9 | base btrans+z19 | RDO-4 z19 | RDO-4 K9 | RDO-4 L9 | RDO-4 btrans+z19 | RDO-4 btrans+K9 | RDO-4 btrans+L9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| metal_plate_02 | 14,856,587 | 14,145,360 | 14,112,990 | 13,254,932 | 12,403,348 | 11,456,866 | 11,368,822 | 10,943,848 | 10,782,627 | 10,729,659 |
| bark_willow | 14,856,475 | 14,226,713 | 14,224,971 | 13,672,958 | 12,850,018 | 12,023,829 | 11,886,474 | 11,233,705 | 11,217,360 | 11,164,990 |
| green_metal_rust | 14,856,475 | 14,393,516 | 14,426,911 | 13,702,254 | 13,278,823 | 12,065,986 | 11,997,606 | 11,346,113 | 11,237,264 | 11,156,868 |
| fabric_pattern_07 | 14,856,462 | 14,177,703 | 14,169,232 | 13,566,117 | 12,718,827 | 11,746,735 | 11,607,157 | 11,063,700 | 10,951,430 | 10,914,379 |
| cobblestone_floor_08 | 14,856,475 | 14,368,898 | 14,385,245 | 13,836,194 | 13,172,341 | 12,175,826 | 12,033,902 | 11,389,892 | 11,188,365 | 11,125,980 |
| corrugated_iron | 14,856,482 | 14,360,797 | 14,396,177 | 13,885,108 | 13,013,431 | 12,098,096 | 11,925,322 | 11,401,295 | 11,376,139 | 11,262,198 |

### Reading it (all vs the raw `.weft` + zstd -19 baseline, 85,672,987 B, unless stated)

| step | total bytes | saving vs baseline `.weft` + zstd -19 | what it adds on top of the previous row |
|---|---:|---:|---|
| baseline + zstd -19 | 85,672,987 | 0% | |
| baseline + btrans + zstd -19 (`weft pack` on baseline) | 81,917,563 | 4.4% | btrans alone: 4.4% (3.3-6.3% per asset vs the same asset's zstd -19) |
| RDO-4 + zstd -19 | 77,436,788 | 9.6% | RDO-4 alone: 9.6% |
| RDO-4 + Kraken 9 | 71,567,338 | 16.5% | Oodle over zstd: 7.6% |
| RDO-4 + btrans + zstd -19 (`weft pack` on RDO-4) | 67,378,553 | 21.4% | btrans over RDO-4 + zstd: 13.0% |
| RDO-4 + btrans + Kraken 9 | 66,753,185 | 22.1% | Oodle over btrans+zstd: only 0.9% |
| RDO-4 + btrans + Leviathan 9 | 66,354,074 | 22.5% | Leviathan over Kraken: 0.6% |

Honest takeaways:
- The whole stack (RDO-4 + btrans + Oodle) saves 22.1-22.5% against baseline + zstd -19. Raw `.weft` -> that is 1.28-1.29x, not a multiplier on the DDS ratio.
- Oodle over RDO-4 gives 16.5% only because Oodle fits the interleaved BC1 block structure better than zstd. Once btrans separates the streams, zstd -19 and Kraken 9 differ by 0.9%: **btrans captures nearly all of what Oodle adds**, so btrans+zstd (shipped in `weft pack`) is the practical choice and Oodle is a marginal +0.9%/+1.5% (Kraken/Leviathan).
- The index stream is 62% of the packed RDO-4 payload and does not compress: 41.99 MB (zstd), 42.01 MB (K9), 41.88 MB (L9), summed over all four latents and six assets (raw index bytes are 44.57 MB, half of the 89.14 MB total). RDO-4 only shrinks the four endpoint streams (baseline 39.7 MB -> 25.4 MB with zstd).
- Baseline `.weft` is poorly compressible by any codec (Oodle K9 85.7 MB, same as zstd 85.7 MB): the "Oodle saves 16.5%" figure is entirely an RDO-4 effect.

Per endpoint/index stream (totals over the six assets, bytes, zstd -19 / K9 / L9) [new]:

| stream | baseline | RDO-4 |
|---|---|---|
| c0_lo | 10,129,633 / 10,028,909 / 9,984,401 | 5,343,575 / 5,275,135 / 5,214,598 |
| c0_hi | 9,589,679 / 9,475,499 / 9,325,323 | 7,313,069 / 7,130,520 / 7,051,759 |
| c1_lo | 10,106,777 / 9,957,089 / 9,916,502 | 5,356,651 / 5,167,322 / 5,110,877 |
| c1_hi | 9,833,846 / 9,683,657 / 9,510,095 | 7,379,076 / 7,174,277 / 7,093,229 |
| indices | 42,257,628 / 42,218,079 / 42,103,639 | 41,986,182 / 42,005,931 / 41,883,611 |

## 2. RDO-5 (selector-only), 3 assets only (time-boxed) [new]

Trained with `weft import --material /tmp/bench_corpus_4k/<asset>/raw --preset low --rdo-drop 5` (RDO-5 training takes 280-391 s per asset with GPU contention; the other three assets were not trained). Quality is measured by `tools/studycase5/q5.py` (reuses `tools/bench-ktx2-vs-weft.py` scoring, mip 0 vs source PNG). Baseline and RDO-4 quality are [existing].

| asset | variant | base / arm PSNR | normal mean / p99 | disp PSNR | Kraken 9 | btrans + Kraken 9 |
|---|---|---|---|---:|---:|---:|
| metal_plate_02 | baseline | 38.03 / 30.07 dB | 1.00 / 13.22 deg | 39.45 dB | 14,112,990 | 13,071,949 |
| | RDO-4 | 38.00 / 30.00 dB | 1.08 / 13.52 deg | 38.27 dB | 11,456,866 | 10,782,627 |
| | RDO-5 | 34.71 / 26.30 dB | 1.52 / 19.53 deg | 34.24 dB | 9,608,338 | 8,460,134 |
| bark_willow | baseline | 31.53 / 29.08 dB | 11.76 / 39.91 deg | 36.50 dB | 14,224,971 | 13,666,342 |
| | RDO-4 | 32.07 / 28.54 dB | 11.90 / 39.69 deg | 35.05 dB | 12,023,829 | 11,217,360 |
| | RDO-5 | 29.38 / 27.44 dB | 14.63 / 48.96 deg | 34.11 dB | 10,833,176 | 9,677,699 |
| green_metal_rust | baseline | 42.51 / 36.04 dB | 0.39 / 1.90 deg | 36.06 dB | 14,426,911 | 13,585,601 |
| | RDO-4 | 41.92 / 36.13 dB | 0.40 / 2.01 deg | 35.24 dB | 12,065,986 | 11,237,264 |
| | RDO-5 | 40.30 / 33.81 dB | 0.65 / 2.54 deg | 33.10 dB | 10,395,547 | 9,213,075 |

RDO-5 on these 3 assets: Kraken 9 total 30,837,061 B vs baseline 42,764,872 B (-27.9%) vs RDO-4 35,546,681 B (-13.2%). Base PSNR drops 2.2-3.3 dB vs baseline, normal p99 rises 0.6-9.1 deg: **gate FAIL**. Not recommended.

## 3. RDO-4 quality delta vs baseline [existing, from `docs/perf/ktx2-bc7-vs-weft.json`]

Delta = RDO-4 minus baseline (positive PSNR = better; positive p99 = worse). Baseline and RDO-4 come from separate training runs, so deltas include run-to-run noise (bark_willow base +0.54 dB is training noise, not an RDO gain).

| asset | base PSNR | arm PSNR | normal mean | normal p99 | disp PSNR |
|---|---:|---:|---:|---:|---:|
| metal_plate_02 | -0.03 dB | -0.07 dB | +0.08 deg | +0.30 deg | -1.18 dB |
| bark_willow | +0.54 dB | -0.54 dB | +0.14 deg | -0.22 deg | -1.45 dB |
| green_metal_rust | **-0.59 dB** | +0.10 dB | +0.02 deg | +0.10 deg | -0.82 dB |
| fabric_pattern_07 | -0.06 dB | +0.22 dB | +0.19 deg | +0.25 deg | n/a |
| cobblestone_floor_08 | -0.04 dB | -0.01 dB | +0.24 deg | +1.04 deg | -0.93 dB |
| corrugated_iron | +0.07 dB | +0.23 dB | +0.04 deg | 0.00 deg | -1.08 dB |

Gate check: normal p99 worst +1.04 deg (limit 2 deg): PASS. Mean base delta -0.02 dB: PASS; worst-asset base -0.59 dB (limit 0.3 dB): FAIL on green_metal_rust. Displacement PSNR always drops 0.8-1.5 dB (not part of the gate, but it is the visible cost of RDO-4). btrans and Oodle are lossless, so they have no quality cost.

## 4. Against DDS BCn + Oodle, KTX2 (full 4K mip chain, six assets)

Weft side: RDO-4 `.weft`, raw 89,138,956 B. DDS sides: full 4096^2 chain (13 mips) for all four maps (BC1 base/arm, BC5 normal, BC4 displacement; BC7 variant has BC7 base/arm). Two DDS provenances:

- **via-weft** DDS (`weft dds-cache` from the decoded weft): carries weft's own loss, so quality equals weft quality, but they are smoother and compress better. [existing] full chain compressed totals.
- **direct** DDS (bc7enc from the source PNG, mip 0 only, 4K): high quality. Newly compressed here with the three codecs; the full chain is **estimated as mip-0 compressed x 4/3** (a lower-bound estimate; via-weft measured chain K9 204,267,693 vs direct-estimate 195,737,149, 4% apart, so the estimate is reasonable).

Same-codec totals (bytes) and ratios:

| comparison (same codec on both sides) | DDS | weft | ratio |
|---|---:|---:|---:|
| **BC1/5/4 direct, K9 (est. full chain)** vs RDO-4 + K9 | 195,737,149 [new, est] | 71,567,338 | **2.74x** |
| BC1/5/4 direct, K9 (est.) vs RDO-4 + btrans + K9 | 195,737,149 | 66,753,185 | **2.93x** |
| BC1/5/4 direct, L9 (est. 192,188,867) vs RDO-4 + L9 / + btrans + L9 | 192,188,867 [new, est] | 70,819,283 / 66,354,074 | 2.71x / 2.90x |
| BC1/5/4 direct, zstd -19 (est. 205,794,011) vs RDO-4 + zstd -19 / + btrans (`weft pack` files) | 205,794,011 [new, est] | 77,436,788 / 67,390,506 | 2.66x / 3.05x |
| BC1/5/4 via-weft, K9 (measured chain) vs RDO-4 + K9 / + btrans + K9 | 204,267,693 [existing] | 71,567,338 / 66,753,185 | 2.85x / 3.06x |
| BC1/5/4 via-weft, zstd -19 vs RDO-4 + zstd -19 / `weft pack` | 214,018,314 [existing] | 77,436,788 / 67,390,506 | 2.76x / 3.18x |
| **BC7/5/4 direct, K9 (est. 305,554,880)** vs RDO-4 + K9 / + btrans + K9 | 305,554,880 [new, est] | 71,567,338 / 66,753,185 | **4.27x / 4.58x** |
| BC7/5/4 direct, L9 (est. 299,753,793) vs RDO-4 + L9 / + btrans + L9 | 299,753,793 [new, est] | 70,819,283 / 66,354,074 | 4.23x / 4.52x |
| BC7/5/4 via-weft, K9 (measured chain) vs RDO-4 + K9 / + btrans + K9 | 297,981,174 [existing] | 71,567,338 / 66,753,185 | 4.16x / 4.46x |
| KTX2 UASTC q2 + zcmp19 (330,625,016 B, already Zstd) vs RDO-4 + zstd -19 / `weft pack` | 330,625,016 [existing] | 77,436,788 / 67,390,506 | 4.27x / 4.91x |
| KTX2 vs RDO-4 + K9 / + btrans + K9 | 330,625,016 | 71,567,338 / 66,753,185 | 4.62x / 4.95x |

(The KTX2 file can be re-compressed with Oodle in principle, but the row compares against its shipped size; it is a different baseline from the DDS rows.)

Per-asset spread (RDO-4 + btrans + K9 weft vs same-codec K9 baselines):

| asset | weft RDO-4 btrans+K9 | BC1/5/4 direct K9 (est.) | ratio | BC1/5/4 via-weft K9 [existing] | ratio | BC7/5/4 direct K9 (est.) | ratio | KTX2 [existing] | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| metal_plate_02 | 10,782,627 | 20,566,080 | 1.91x | 26,934,017 | 2.50x | 38,081,912 | 3.53x | 45,069,463 | 4.18x |
| bark_willow | 11,217,360 | 41,812,871 | 3.73x | 41,958,045 | 3.74x | 60,341,816 | 5.38x | 65,314,420 | 5.82x |
| green_metal_rust | 11,237,264 | 24,947,207 | 2.22x | 25,598,305 | 2.28x | 42,061,291 | 3.74x | 50,610,979 | 4.50x |
| fabric_pattern_07 | 10,951,430 | 30,838,041 | 2.82x | 34,036,120 | 3.11x | 52,312,815 | 4.78x | 51,713,017 | 4.72x |
| cobblestone_floor_08 | 11,188,365 | 42,153,960 | 3.77x | 44,229,970 | 3.95x | 61,460,940 | 5.49x | 65,373,046 | 5.84x |
| corrugated_iron | 11,376,139 | 35,418,991 | 3.11x | 31,511,236 | 2.77x | 51,296,107 | 4.51x | 52,544,091 | 4.62x |

The weft file is a constant ~14.86 MB; the DDS+Oodle size depends on the content, so the ratio spans 1.9x (smooth metal_plate_02) to 3.8x (noisy cobblestone) against BC1/BC5/BC4, 3.5x to 5.5x against BC7.

### Fidelity of what is being compared [existing, mip 0 vs source PNG]

| representation (6-asset range) | base PSNR | arm PSNR | normal p99 |
|---|---|---|---|
| weft baseline / RDO-4 | 28.0-42.5 dB | 29.1-36.1 dB | 1.9-39.9 deg |
| BC1/5/4 4K direct (bc7enc) | 36.7-46.5 dB | 34.9-50.1 dB | 0.02-12.5 deg |
| BC7/5/4 4K direct | 45.3-53.9 dB | 42.6-56.8 dB | 0.02-12.5 deg |
| KTX2 UASTC q2 | 43.6-53.4 dB | 42.3-57.3 dB | 0.45-13.1 deg |
| BC1/5/4 2K at 13.98 MB raw (near equal raw bytes) | 30.9-43.2 dB | 26.9-45.7 dB | 0.64-34.6 deg |

So the "x smaller" ratios above are **not** iso-quality: direct BC1 at 4K is 4-9 dB better on base than weft, and BC7/KTX2 are about 11-17 dB better. The existing study already found that BC1/5/4 at 2048^2 with Oodle (mip-0 40,020,206 B total) is smaller than weft RDO-4 + Oodle (71,567,338 B) and beats weft LOW on most PSNR/normal metrics at equal raw bytes. The only iso-quality baseline here is **via-weft DDS** (same loss as weft): 2.85x (RDO-4 + K9) or 3.06x (+ btrans) vs BC1/5/4, 4.16x/4.46x vs BC7/5/4.

## 5. Container / split-stream: what exists in code

| feature | exists? | measured |
|---|---|---|
| `weft pack` / `weft unpack` (WPKD `.weftp`): btrans of BC1 latents into 5 streams + zstd per stream, meta zstd, SHA-256 verified | yes (`crates/weft-cli/src/pack.rs`, merged 45fdc9f) | baseline -8.0% total (89,138,956 -> 81,929,443 B), RDO-4 -24.4% (89,138,956 -> 67,390,506 B) [new, `weft pack <in> -o <out> --level 19`]; unpack round trip `cmp`-identical on metal_plate_02 and bark_willow RDO-4 [new] |
| `weft container pack|info|unpack` (`.weft` / `.tsncx`: tsnc + sidecars + NP03 plane) | yes | it is a **container**, not a compressor; it does not change size. Not measured as a saving. |
| per-channel / per-map split streams (separate base, normal, arm planes) | not implemented (each of the four latents mixes all 12 channels; no per-channel stream) | n/a |
| separate endpoint/index streams | yes, inside `weft pack` (c0/c1 lo/hi + index streams) | see section 1 |
| Oodle inside `weft pack` | not implemented | external experiment only (btrans + K9/L9, section 1) |
| index-stream modelling beyond zstd (context mixing) | prototyped in `lab/bc-lossless-exp` (`docs/perf/lossless/`), not in the CLI; its own report records size gate FAIL against zstd split | not re-run here |

Why btrans helps RDO-4 so much: RDO-4 clears the low two bits of RGB565 endpoints, so the transposed `c0_lo`/`c1_lo` streams shrink from ~10.1 MB to ~5.3 MB (zstd) while the interleaved 8-byte blocks hide that from a generic compressor. The 42 MB index stream is the floor: neither RDO-4, btrans nor Oodle change it (under 1% at best).

## 6. Recommendation

1. Do not use "4-5x smaller than DDS BCn + Oodle". Measured on this corpus the full stack (RDO-4 + btrans + Oodle) is **2.7-2.9x vs BC1/BC5/BC4 4K + Oodle** (1.9-3.8x per asset) and **4.2-4.6x vs BC7/BC5/BC4 4K + Oodle**, and in neither case at equal quality.
2. A defensible sentence: "a 14.9 MB `.weft` (about 11.2 MB with the lossless `weft pack` layer) replaces a 4K BC1/BC5/BC4 chain that is 195-205 MB after Oodle/zstd (324 MB raw), at lower fidelity." State the fidelity gap next to it.
3. If the pitch needs >= 3x vs BC1/5/4, it holds only (a) with btrans against via-weft DDS (3.06x K9, 3.18x zstd) or against direct DDS compressed with zstd -19 (3.05x, `weft pack` vs zstd), or (b) on noisy assets (3.7-3.8x); against Oodle-compressed direct DDS it is 2.90-2.93x, and it fails on smooth materials.
4. Ship `weft pack` (btrans + zstd -19) rather than Oodle: Oodle adds only 0.9% (Kraken 9) / 1.5% (Leviathan 9) over btrans + zstd -19, at the cost of a proprietary dependency and a slower, closed codec.
5. Keep RDO-4 as the default; do not enable RDO-5 (about -13% more size on the 3 assets tried, 2.2-3.3 dB base PSNR and up to 9 deg normal p99 lost).
6. Fix before relying on the RDO-4 quality row: baseline and RDO-4 are separate training runs; retraining baseline under the current code (`--rdo-drop 0`) would isolate RDO from run noise. Not done here.

## 7. Not measured / caveats

- RDO-5 only on 3 of 6 assets (time box); no RDO-5 full-corpus total and no RDO-5 vs DDS ratio.
- Direct-from-source BC1/BC7 full chains are estimated (mip 0 x 4/3), not built; the via-weft chains are measured.
- Via-weft DDS were not run through Leviathan 9 (the attempt over 458 MB exceeded the time box).
- No lit/perceptual metrics (FLIP/SSIM), no mips 1+ quality, no Godot frame times.
- Oodle over btrans streams was run by an external script; `weft pack` itself is zstd only.
- Training times for RDO-5 (280-391 s per asset) were taken while the GPU was shared.

## Reproduce

```sh
W=/mnt/karya/@workspace/ntc-rs/target/release/weft
# weft pack (zstd -19 btrans), baseline and RDO-4
$W pack /tmp/bench_corpus_4k/<asset>/<asset>.weft -o /tmp/sc5/pack_base/<asset>.weftp --level 19 --verbose
$W pack /home/rama/.cache/weft-bench/rdo4/<asset>.weft -o /tmp/sc5/pack_rdo4/<asset>.weftp --level 19
$W unpack /tmp/sc5/pack_rdo4/<asset>.weftp -o /tmp/x.weft && cmp /tmp/x.weft /home/rama/.cache/weft-bench/rdo4/<asset>.weft
# raw / btrans x {zstd -19, Kraken 9, Leviathan 9}
python3 tools/studycase5/btrans_exp.py out.json <weft files...>     # uses weft pack --verbose for segment offsets
# direct-from-source mip-0 DDS compression (bc7enc DDS from docs/perf/ktx2-bc7-vs-weft.md workflow)
python3 tools/studycase5/dds_src_exp.py dds_src.json
# RDO-5 training + quality
$W import --material /tmp/bench_corpus_4k/<asset>/raw --out <asset>.weft --preset low --rdo-drop 5
python3 tools/studycase5/q5.py <asset> <asset>.weft rdo5
```

Raw data: `/tmp/sc5/{exp_base,exp_rdo4,exp_rdo5_a,exp_rdo5_b,exp_rdo5_c,dds_src,totals}.json` (not committed).
