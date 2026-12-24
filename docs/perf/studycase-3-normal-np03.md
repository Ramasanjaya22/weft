# Studycase 3: NP03 normal plane vs BC5

**NP03 beats BC5 on 5 of 6 materials for 3.28% more bytes. At equal bytes it is a tie.**

4096² normals, angle error against the 8-bit source, mean / p99 in degrees. BC5 is
`bc7enc -q -g -5` at the same resolution. NP03 is the default `--upgrade-frac 0.10`.

| material | normals inside the network | BC5 | NP03 |
|---|---:|---:|---:|
| metal_plate_02 | 1.082 / 13.525 | 0.0419 / 1.2984 | **0.0250 / 0.6453** |
| corrugated_iron | 5.148 / 17.929 | 0.6198 / 2.0489 | **0.5566 / 1.5201** |
| cobblestone_floor_08 | 7.408 / 32.585 | 1.2824 / 8.5124 | **1.1835 / 7.9484** |
| bark_willow | 11.905 / 39.690 | 2.5970 / 12.4742 | **2.3957 / 11.9419** |
| fabric_pattern_07 | 3.899 / 11.755 | 0.3135 / 1.0155 | **0.2809 / 0.9141** |
| green_metal_rust | 0.403 / 2.007 | 0.0004 / 0.0198 | 0.0003 / 0.0198 (tie, 8-bit floor) |

| gate: win mean and p99 on ≥ 5/6 | mean | p99 | |
|---|---|---|---|
| Default budget, +3.28% bytes | 5 wins, 1 tie | 5 wins, 1 tie | PASS |
| Equal bytes (`--upgrade-frac 0`, +0.78%) | 3 wins, 3 ties | 3 wins, 3 ties | **FAIL** |

A win is at least 0.5% lower.

## Which to use

- **Detailed normals:** NP03 at full resolution.
- **Near-flat normals:** leave them in the network. They cost 102 bytes there.
- **Fixed byte budget:** `--bc4-encoder hq --bc4-radius 5 --l4-search 0 --upgrade-frac 0` matches bc7enc.
- **2K plane under a 4K material:** little gain on fine detail. bark_willow only goes from 11.9 to 10.6 deg mean.

## Cost

| | |
|---|---|
| Plane with mips | 23,103,667 B at 4K, 5,775,947 B at 2K |
| Decode, 2560x1440 | 0.820 ms, against 0.771 ms with normals in the network |
| Encode, one 4K map | 28 s, against 7–10 s for bc7enc |

`weft import` never writes a plane. Build one with `weft normal-plane` and `weft container pack`.

## What was wrong before

The first run failed because the `rgbcx` crate's BC4 encoder ignores its quality setting. The new
encoder (`crates/weft-cli/src/bc4.rs`) changes no bytes in the format and nothing in the decoder.
Tried and dropped: a second refinement round (no gain, twice the time), radius 12 (worse p99),
choosing upgrade blocks by `sum` or `gain` (worse than `worst`).

No lit metrics. Only mip 0 was scored.

## Reproduce

```sh
python3 tools/studycase3-normal-iter.py --weft target/release/weft --out /tmp/sc3it \
  --variants "angular:0,0.05,0.1,0.2:worst:8:2;hq:0,0.1:worst:5:0" --json /tmp/sc3it/all.json
tools/studycase3-decode-cost.sh
```

Data: [this encoder](studycase-3-normal-np03-iter.json), [old encoder](studycase-3-normal-np03.json),
[decode timing](studycase-3-decode-cost.log).
Full report: `git show 38c3d09:docs/perf/studycase-3-normal-np03.md`.
