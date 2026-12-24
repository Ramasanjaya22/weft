# Studycase 5: smallest download

**3.2x smaller than a BC1/BC5/BC4 mip chain with the same zstd, 3.1x with Oodle Kraken. Lower
quality than that chain.** "4–5x" does not hold against BC1.

Six 4K materials. The BC chain is all 13 mips, encoded from the source PNGs.

| material | recipe | `weft pack` | BC chain, zstd -19 | ratio | ratio, Kraken 9 | base PSNR | normal p99 |
|---|---|---:|---:|---:|---:|---:|---:|
| metal_plate_02 | RDO-4, coarsen 250 | 10,594,383 | 23,247,514 | 2.19x | 2.07x | -0.208 dB | +0.483 deg |
| bark_willow | RDO-4, coarsen 500 | 9,992,344 | 44,068,962 | 4.41x | 4.23x | +0.045 | +1.122 |
| green_metal_rust | RDO-1 | 12,588,712 | 27,599,497 | 2.19x | 2.06x | **-0.291** | +0.340 |
| fabric_pattern_07 | RDO-4, coarsen 200 | 10,677,559 | 33,995,777 | 3.18x | 3.00x | -0.214 | +0.314 |
| cobblestone_floor_08 | RDO-4, coarsen 250 | 10,862,313 | 44,019,436 | 4.05x | 4.00x | -0.285 | **+1.225** |
| corrugated_iron | RDO-4, coarsen 250 | 10,878,135 | 37,418,819 | 3.44x | 3.30x | -0.206 | +0.124 |
| **total** | | **65,593,446** | **210,350,005** | **3.207x** | **3.076x** | | |

Quality columns are the change from weft without RDO. Gates: total ≥ 3x, base ≥ -0.3 dB,
p99 ≤ +2 deg. **All pass**, but the base margin is 0.009 dB and separate training runs vary by
more than that. Retrain the baseline before publishing.

Kraken totals: weft 65,188,728 B (streams split externally), BC chain 200,525,616 B.

## Quality gap

Range over six materials, mip 0 against source:

| | base PSNR | normal p99 |
|---|---|---|
| weft, RDO-4 | 28.0–42.5 dB | 1.9–39.9 deg |
| BC1/BC5/BC4 4K | 36.7–46.5 dB | 0.02–12.5 deg |
| BC7/BC5/BC4 4K | 45.3–53.9 dB | 0.02–12.5 deg |

## What each step does

- **RDO-4** saves 9.6% after zstd, at no size change before it.
- **`weft pack`** saves another 13.0%, lossless. It splits BC1 endpoints and selectors into streams.
- **`weft sel-coarsen`** (lossy) and RDO-1 on green_metal_rust save a further 2.7% net.
- **Oodle** adds only 0.6% on top. Not worth the dependency.
- **RDO-5** is rejected: 2.2–3.3 dB worse base and up to 9.1 deg worse p99 on the three materials tried.

Coarsening also costs displacement: metal_plate_02 drops from 39.45 to 37.65 dB. No gate covers it.
Thresholds were tuned on these six materials. No lit metrics, no quality below mip 0.

## Reproduce

```sh
WEFT_BIN=$PWD/target/release/weft SC5_OUT=/tmp/sc5-final tools/studycase5/run_final.sh

# one material by hand
weft sel-coarsen in.weft -o out.weft --max-mse 250 --fit-endpoints
weft pack out.weft -o out.weftp --level 19
```

Full report: `git show 38c3d09:docs/perf/studycase-5-oodle-rdo.md`.
