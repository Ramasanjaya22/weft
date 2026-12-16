# Lossless mode, context-mixing coder (NCM1): final state

Date: 2026-12-16. The owner stopped the search here. **The gate is not met** (decode speed),
and the size target is **not verified** on any full split.

Code: `lab/context-mixer` (codec), `lab/bc-lossless-exp` (harness). Every round is in
[cm-rounds.tsv](cm-rounds.tsv); the sweep script is `tools/lossless-sweep.sh`.

## What the sizes below are

A sample of the tune split: the top-left 1/8 x 1/8 (in texels) of every mip level of all 198
tune textures, 1,322,574 blocks, 10,580,592 raw BC bytes. The bar is `brotli -q 11` on the
endpoint and index streams of the same sample. A sample is **not** the full split: the
absolute byte targets (tune <= 291.6 MB, holdout <= 302.7 MB, michel <= 60.3 MB) cannot be
checked from it.

## Size

Current defaults (round `B-dicts`):

| format | ours (B) | brotli split (B) | difference | endpoints ours / brotli (B) | indices ours / brotli (B) |
|---|---:|---:|---:|---:|---:|
| all | 4,678,102 | 5,303,959 | -11.80% | 914,013 / 1,012,058 | 3,729,870 / 4,291,901 |
| BC1 | 561,173 | 600,562 | -6.56% | 171,897 / 182,635 | 387,052 / 417,927 |
| BC4 | 4,116,929 | 4,703,397 | -12.47% | 742,117 / 829,423 | 3,342,818 / 3,873,974 |

Measured but **not adopted** (defaults unchanged, options not tested together):

| round | option | all | BC1 | BC4 |
|---|---|---:|---:|---:|
| `cg128` | `--opt coarse_guess=128` | -14.28% | -9.38% | -14.91% |
| `cg64` | `--opt coarse_guess=64` | -12.78% | -7.48% | -13.46% |
| `lim127` | all counter limits 127 | -12.20% | -6.89% | -12.88% |
| `geo18` | `--opt geo=18` | -11.89% | -6.62% | -12.57% |

The stretch target of 20% was not reached by any round. BC1 alone did not reach 10%.

## Why BC1 lost to brotli, and what changed it

The per-field bit counter charged `-log2(p1)` whatever bit was coded, so its split of the
output was meaningless. With it fixed, BC1 indices already beat brotli and BC1 endpoints
lost by 19%.

| round | change | BC1 | all |
|---|---|---:|---:|
| `r0` | state as found, correct accounting | +0.92% | -10.79% |
| `A-crosscomp` | G and B predictions take the previous channel's residual | -5.27% | -11.49% |
| `B-dicts` | dictionaries predict endpoints and index words from repeats | -6.56% | -11.80% |

## Decode speed

0.75 MB/s (BC1) and 1.16 MB/s (BC4), 1.11 MB/s overall, against a gate of at least 3 MB/s.
Raw BC bytes per second, one thread, textures decoded one after another, under
`run-capped.sh` (nice 19) on a shared machine, so it is not a clean benchmark. No round
exceeded 1.37 MB/s. The coder is a bitwise context mixer with ten table lookups per bit;
reaching 3 MB/s needs a different design, not parameter changes.

## Gates

| gate | status | evidence and limits |
|---|---|---|
| G1 texel-exact | PASS on the sample only | SHA-256 of the decoded BC blocks of every mip equals the reference for all 198 sample textures; `context-mixer` round-trip tests. Full tune, holdout and michel: not verified. |
| G2 size (>= 10% under brotli split) | **not verified** | -11.80% on the tune sample with defaults; BC1 alone -6.56%. No full split was run with this code. |
| G3 determinism | PARTLY | each sample texture encoded twice with identical bytes. Across processes, thread counts and machines: not verified. |
| G4 decode cost (>= 3 MB/s) | **FAIL** | 1.11 MB/s, see above. |
| G5 visual evidence | not run | no sheet was rendered for this coder. |

## Not run or not verified

- Holdout and michel: never run with this coder.
- Full tune split: a run was started and stopped before it finished; no numbers from it.
- Earlier numbers on 349,527 blocks per channel (BC4 -7.87%, BC1 +3.66%) come from the code
  before this work and are not comparable with the sample above.
- The NCM1 stream does not store the model parameters: the decoder must be given the same
  `Params` as the encoder. A file format would have to record them.
- `lab/context-mixer` and `lab/bc-lossless-exp` still have clippy warnings.
