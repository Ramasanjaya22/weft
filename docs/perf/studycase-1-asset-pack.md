# Studycase 1: 4K asset pack

**Size passes, normals pass, base colour fails on 1 of 6 materials.** The recipe in
[studycase 5](studycase-5-oodle-rdo.md) fixes that failure and replaces this one.

Six Poly Haven 4K materials, `--preset low`, RDO-4. Quality is mip 0 against the source PNG.

| gate | limit | measured | |
|---|---|---|---|
| Size vs BC1/BC5/BC4 13-mip chain, both Kraken 9 | ≥ 2.5x | 2.85x; 3.06x with byte-transposed streams | PASS |
| Base PSNR vs weft without RDO | ≤ 0.3 dB loss | mean -0.02, worst **-0.59** (green_metal_rust) | **FAIL 1/6** |
| Normal p99 vs weft without RDO | ≤ 2 deg worse | worst +1.04 (cobblestone_floor_08) | PASS |
| Pack and unpack | identical | identical | PASS |

## Bytes, six materials

| | raw | zstd -19 | Kraken 9 |
|---|---:|---:|---:|
| Source PNG | 1,064,787,430 | | |
| weft, no RDO | 89,138,956 | 85,672,987 | 85,715,526 |
| weft RDO-4 | 89,138,956 | 77,436,788 | 71,567,338 |
| **weft RDO-4, byte-transposed** | | **67,390,506** (`weft pack`) | 66,753,185 (external) |
| BC1/BC5/BC4 chain, baked from weft | 324,363,300 | 214,018,314 | 204,267,693 |
| BC7/BC5/BC4 chain, baked from weft | 458,581,188 | 310,768,928 | 297,981,174 |
| KTX2 UASTC q2 + zstd 19 | 330,625,016 | | |

The BC chains are baked from decoded weft, so both sides carry weft's loss.

## Where it loses

- **Smooth materials miss 2.5x.** `weft pack` against BC1/BC5/BC4 + Kraken 9: green_metal_rust 2.26x, metal_plate_02 2.46x. The best is cobblestone_floor_08 at 3.88x.
- **Equal bytes.** BC1/BC5/BC4 at 2048² wins base PSNR on 5/6 and normal p99 on 6/6. With Kraken 9 it is 40,020,206 B, 0.59x the RDO-4 pack.
- **VRAM.** A 64 MiB page cache plus decode job takes 84.4 MiB. A BC1/BC5/BC4 chain takes 53.3 MiB.
- **Displacement** drops 0.8–1.5 dB under RDO-4. No gate covered it.

Baseline and RDO-4 are separate training runs, so quality deltas include run noise.
No lit metrics, no quality below mip 0.

## Reproduce

`tools/studycase1/run.sh` (about 5 minutes; `--quick` uses cached sizes). Needs the corpus in
`/tmp/bench_corpus_4k` and RDO-4 bundles in `~/.cache/weft-bench/rdo4`.
Data: [sizes](studycase-1-asset-pack.json), [quality](ktx2-bc7-vs-weft.json).
Full report: `git show 38c3d09:docs/perf/studycase-1-asset-pack.md`.
