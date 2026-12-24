# Studycase 3: normal maps, NP03 vs BC5 vs the weft MLP (TSNC internal)

Measured 2026-12-18 on branch `Ramasanjaya22/sc3-normal`: weft base `1429169` + the `--png/--dump-xy` flags
(commit `7a26654`, "[existing]" rows below) + this iteration's BC4 encoder work ("[new]" rows, the commit
that adds `crates/weft-cli/src/bc4.rs` on the same branch).
GPU: AMD Radeon RX 9060 XT (RADV GFX1200). CPU: 16 threads, **shared with other agents' jobs** for most
runs (load average 13-33 during the sweeps; see the timing caveat in section 8).
Raw data: `docs/perf/studycase-3-normal-np03.json` (previous encoder, every number in section 3a),
`docs/perf/studycase-3-normal-np03-iter.json` (this iteration, every number in sections 3b and 6),
`docs/perf/studycase-3-decode-cost.log`.

**Question.** When does NP03 (weft's extra normal plane) win, when does it lose, and should normals always leave the MLP?

**Short answer (updated after this iteration).**
(1) The previous FAIL had one dominant cause, and it was not the NP03 idea: the `rgbcx` crate's BC4 encoder
ignores `Quality` and emits a fixed min/max block, so NP03's plain blocks were 9-25% worse in mean angle
than bc7enc_rdo's BC5 encoder at the same rate. Replacing that encoder (format and decoder untouched) makes
NP03 **win on both metrics at its default budget**: at +3.28% bytes (`--upgrade-frac 0.10`) it beats
bc7enc_rdo BC5 at the same resolution on **5/6 assets in mean (−4.6% to −40.4%) and 5/6 in p99 (−6.6% to
−50.3%), 0 losses**, with green_metal_rust tied at the 8-bit quantisation floor. **Gate: PASS at the default
budget.** At equal bytes (`--upgrade-frac 0`, +0.78%) it is parity-to-slightly-better, not a win
(mean −0.04% to −2.38%, p99 0.00% to −3.25%, no losses): the plain-block encoder now matches bc7enc exactly
and the angular refinement buys under 3%.
(2) Against the MLP's own normals, any direct 4K plane (NP03 or BC5) is 4.5x to ~1,000x better on mean angle
on 6/6 assets, but costs 5.8 MB (2K plane) to 23.1 MB (4K plane) per material against 102 bytes for MLP
normals. Normals should leave the MLP whenever the source has real detail; only near-flat maps
(green_metal_rust) are fine inside the MLP.

## 1. What NP03 is and how to toggle it

- `NP03` = "extended bundle" normal plane, a weft extension (not Intel TSNC): `docs/bible/reference/formats.md` section `NP03`,
  design in `docs/bible/decisions.md` ("Extended bundle NP03"). Encoder/decoder: `crates/weft-cli/src/normal_plane.rs`
  (`np03_encode_level`/`prepare_level` + `emit_level`); the plain-block BC4 encoders live in
  `crates/weft-cli/src/bc4.rs` [new].
- Layout (unchanged by this iteration): stores only X and Y, Z is rebuilt (like BC5). Every 4x4 block is two BC4 blocks
  (16 B) except the worst `frac` of blocks, which become two 4-bit linear blocks (20 B). One mask bit per block.
  Full mip chain: 2x2 box of unit normals, renormalised, per level. `frac` default 0.10 (`--upgrade-frac`).
- Rate is fixed per resolution, independent of content: 2048^2 chain 5,775,947 B at frac 0.10 vs BC5 chain 5,592,432 B (+3.28%);
  4096^2 chain 23,103,667 B vs 22,369,648 B (+3.28%). Reproduces `N-np03-chain` in `docs/bible/reference/numbers.md` byte for byte.
  **The bytes are identical to the previous encoder** — only which endpoints/selectors go inside each block changed.
- Encoder knobs added in this iteration (`weft normal-plane`, all default to the measured best) [new]:
  - `--bc4-encoder rgbcx|hq|angular` (default `angular`): `rgbcx` is the crate's old fixed min/max coder (the previous behaviour,
    kept for reproducing old numbers); `hq` is a port of `rgbcx::encode_bc4_hq` (the exhaustive endpoint search
    bc7enc_rdo runs for BC5, radius 5, both BC4 modes); `angular` is `hq` seeds refined on the angle metric, alternating x and y.
  - `--bc4-radius` (default 8): endpoint search radius around (max, min).
  - `--bc4-rounds` (default 1): alternating angular refinement rounds.
  - `--l4-search` (default 2): endpoint search radius for the 4-bit upgrade blocks (`0` = raw min/max, the previous behaviour).
  - `--upgrade-select worst|sum|gain` (default `worst`): which blocks take the 4-bit upgrade — block's worst texel (previous),
    block's summed squared angle, or the measured sum-squared-angle reduction.
- Toggle in weft-cli (no flag on `weft import`, which always trains normals into the MLP):
  - `weft compress --no-normals ...` drops normal_x/y/z from the MLP (the `.tsnc` becomes a "nn" base).
  - `weft normal-plane --method np03 --upgrade-frac 0.10 --out X.np` encodes the plane (reads the manifest corpus via `--material`, or any square RGB normal PNG via `--png`).
  - `weft container pack --tsnc nn.tsnc --plane X.np --out X.tsncx` packs both; `weft tsnc-bench --file X.tsncx` decodes the plane fused in the same dispatch.
  - So NP03 is still opt-in by construction. Nothing on the `weft import` path (the corpus `.weft` bundles) emits it.
- Related MLP knobs, not used here: `weft compress --prefer-normals`, `--normal-boost`, `--normal-xy` (documented "measured worse").

## 2. Method (one metric for everything in sections 3 and 6)

Metric: per-texel angle in degrees between the unit source normal and the decoded normal, mean and p99 over every mip-0 texel
(numpy `percentile`, linear interpolation). BC5 and NP03 rebuild Z from X,Y and renormalise. The source is the **8-bit** normal PNG that was
given to the encoders: `~/.cache/weft-bench/eq_src/<asset>/{4096,2048}/normal.png` (existing from `tools/bench-ktx2-vs-weft.py`; 2048 is a PIL BOX downsample of 4096).
Reference check: this script reproduces the existing `docs/perf/ktx2-bc7-vs-weft.md` normal numbers (MLP RDO-4 metal 1.082/13.525 vs 1.08/13.52; BC5 direct 4K metal 0.042/1.298 vs 0.04/1.30; BC5 2K up-sampled 0.265/6.284 vs 0.27/6.28) and the Rust-side
scorer inside `normal-plane --png` agrees with the Python scorer on the same decoded planes (metal 4K frac 0.1: 0.0281/0.7999 Rust vs 0.0276/0.800 Python).

**Scorer precision caveat** [new]: at these magnitudes the `float32` dot product in the Python scorer loses ~1% of the
mean (angles near 0 make `dot` round to 1.0). On the same decoded file, metal f=0: python float32 0.041523 / 1.295884,
python float64 0.041983 / 1.295963, Rust f64 scorer 0.0420 / 1.2960. Rankings are unaffected (all pairs agree in sign and
rough size); every [new] number below uses the *same* float32 script as the [existing] ones, so the deltas are apples to apples,
and the Rust/f64 values are ~1% higher in absolute terms.

Representations (provenance in brackets):

| label | what | provenance |
|---|---|---|
| MLP LOW rdo4 | `.weft` (weft import --preset low, default `--rdo-drop 4`), decode to 4096^2, 3-channel normal | existing decode `~/.cache/weft-bench/decoded/<asset>/weft_rdo4/`, newly scored in the first study |
| BC5 via weft dds-cache | `weft dds-cache <asset>.weft` BC5 normal (MLP decode, then rgbcx) | existing DDS `~/.cache/weft-bench/dds_bc1/<asset>/<asset>_normal.dds` |
| BC5 bc7enc direct | `bc7enc -q -g -5` BC5 from the source PNG (bc7enc_rdo b943862) at 4096 and 2048 | existing DDS `~/.cache/weft-bench/eq/<asset>/{src_bc1_bc5_bc4_4k,equal_bytes_bc1_bc5_bc4_2k}/dds/normal.dds` |
| NP03 f=x | `weft normal-plane --method np03 --png <eq_src normal.png> --upgrade-frac 0,0.05,0.1,0.2 --dump-xy ...` | [existing] with the rgbcx encoder; [new] with `hq`/`angular` and `--l4-search` |

Resolution caveat on bytes: the MLP's normals are decoded at 4096 and cost nothing extra (see section 4), so the like-for-like byte comparison for NP03 is against BC5 at the same side, not against the MLP.

Assets: the six 4K corpus materials in `/tmp/bench_corpus_4k/<asset>/`. `src adj-texel dev` below is the mean angle between horizontally adjacent source normals (a detail/high-frequency proxy, computed in the first study).
Win rule used for the counts [new]: **win** = lower by at least 0.5%, **loss** = higher by at least 0.5%, otherwise a tie
(the previous study used "within 0.0005 deg"; section 5 gives both readings for the equal-bytes row, they disagree only on
metal_corrugated-scale differences under 1%).

## 3. Quality: NP03 vs BC5 vs MLP at 4096 (mean / p99, degrees; lower is better)

`weft normal-plane` bytes are the same for every encoder and every asset: NP03 f=0 22,544,427 B (+0.78% vs BC5 chain 22,369,648),
f=0.05 22,824,047 (+2.03%), f=0.10 23,103,667 (+3.28%), f=0.20 23,662,907 (+5.78%).

### 3a. Previous encoder (rgbcx crate BC4) — the FAIL of the first study [existing]

| asset | src adj-texel dev | MLP LOW rdo4 | BC5 via weft dds-cache | **BC5 bc7enc direct** | NP03 f=0 (+0.78%) | NP03 f=0.05 (+2.03%) | NP03 f=0.10 (+3.28%, default) | NP03 f=0.20 (+5.78%) |
|---|---|---|---|---|---|---|---|---|
| metal_plate_02 | 0.36 | 1.082 / 13.525 | 1.009 / 13.530 | 0.042 / 1.298 | 0.049 / 1.483 | 0.028 / 0.800 | **0.028 / 0.800** | 0.028 / 0.800 |
| green_metal_rust | 0.11 | 0.403 / 2.007 | 0.386 / 1.905 | 0.0004 / 0.020 | 0.0005 / 0.020 | 0.0003 / 0.020 | **0.0003 / 0.020** | 0.0003 / 0.020 |
| corrugated_iron | 5.42 | 5.148 / 17.929 | 5.153 / 17.949 | 0.620 / 2.049 | 0.743 / 2.412 | 0.700 / 1.955 | **0.667 / 1.799** | 0.613 / 1.563 |
| cobblestone_floor_08 | 7.63 | 7.408 / 32.585 | 7.391 / 32.754 | 1.282 / 8.512 | 1.435 / 8.963 | 1.357 / 8.137 | **1.305 / 8.019** | 1.228 / 7.945 |
| bark_willow | 14.75 | 11.905 / 39.690 | 12.128 / 39.954 | 2.597 / 12.474 | 2.833 / 12.834 | 2.718 / 12.047 | **2.634 / 11.973** | 2.491 / 11.901 |
| fabric_pattern_07 | 2.34 | 3.899 / 11.755 | 3.747 / 11.616 | 0.313 / 1.015 | 0.392 / 1.141 | 0.372 / 1.030 | **0.356 / 1.011** | 0.325 / 0.951 |

Win counts of that encoder vs **BC5 bc7enc direct, same resolution** (W/tie/L over the six assets; tie = within 0.0005 deg):

| NP03 setting (bytes vs BC5 chain) | 4096 mean | 4096 p99 |
|---|---|---|
| f=0 (+0.78%, "equal bytes") | 0/1/5 | 0/1/5 |
| f=0.10 (+3.28%, default) | 1/1/4 | 5/1/0 |

### 3b. This iteration: `--bc4-encoder angular --bc4-radius 8 --l4-search 2` (new default) [new]

Every number below is a fresh measurement with `tools/studycase3-normal-iter.py`; every run also reproduces the
bc7enc baseline from the same DDS, which is why the base column matches 3a.

| asset | BC5 bc7enc 4K | NP03 f=0 (+0.78%) | NP03 f=0.05 (+2.03%) | NP03 f=0.10 (+3.28%, default) | NP03 f=0.20 (+5.78%) |
|---|---|---|---|---|---|
| metal_plate_02 | 0.0419 / 1.2984 | 0.0415 / 1.2959 | 0.0250 / 0.6453 | **0.0250 / 0.6453** | 0.0250 / 0.6453 |
| green_metal_rust | 0.0004 / 0.0198 | 0.0004 / 0.0198 | 0.0003 / 0.0198 | **0.0003 / 0.0198** | 0.0003 / 0.0198 |
| corrugated_iron | 0.6198 / 2.0489 | 0.6167 / 2.0254 | 0.5826 / 1.6768 | **0.5566 / 1.5201** | 0.5124 / 1.3834 |
| cobblestone_floor_08 | 1.2824 / 8.5124 | 1.2818 / 8.4206 | 1.2234 / 8.0175 | **1.1835 / 7.9484** | 1.1227 / 7.8824 |
| bark_willow | 2.5970 / 12.4742 | 2.5351 / 12.0689 | 2.4592 / 11.9799 | **2.3957 / 11.9419** | 2.2856 / 11.8890 |
| fabric_pattern_07 | 0.3135 / 1.0155 | 0.3116 / 1.0137 | 0.2953 / 0.9899 | **0.2809 / 0.9141** | 0.2538 / 0.6977 |

Same rows as percent change against bc7enc BC5 at the same resolution (negative is better):

| asset | f=0 mean | f=0 p99 | f=0.10 mean | f=0.10 p99 | f=0.20 mean | f=0.20 p99 |
|---|---|---|---|---|---|---|
| metal_plate_02 | −0.96% | −0.20% | −40.44% | −50.30% | −40.44% | −50.30% |
| green_metal_rust | −0.14% | 0.00% | −33.70% | 0.00% | −33.70% | 0.00% |
| corrugated_iron | −0.49% | −1.15% | −10.20% | −25.81% | −17.32% | −32.48% |
| cobblestone_floor_08 | −0.04% | −1.08% | −7.71% | −6.63% | −12.45% | −7.40% |
| bark_willow | −2.38% | −3.25% | −7.75% | −4.27% | −11.99% | −4.69% |
| fabric_pattern_07 | −0.59% | −0.17% | −10.40% | −9.99% | −19.04% | −31.29% |

Reading:

- **The plain-block encoder was the gap.** `--bc4-encoder hq --bc4-radius 5 --l4-search 0` is a port of the encoder
  bc7enc_rdo runs for BC5, and it reproduces the bc7enc baseline to the last digit on all six assets at f=0
  (+0.00% mean and p99 on 6/6, table in section 6, E2). NP03 f=0 is now exactly as good as bc7enc BC5 at the same rate;
  what is left is the 0.78% mask.
- The angular refinement + wider radius + upgrade-block endpoint search add the rest: at f=0.10, mean improves 4.6-40.4%
  and p99 6.6-50.3% over bc7enc BC5 on 5/6 assets, and nothing gets worse on any asset.
- The 4-bit upgrade budget is still what buys the big drops, and it still saturates on sparse maps: metal_plate_02
  gives the same result at f=0.05, 0.10 and 0.20. The 4-bit upgrade itself got better (`--l4-search 2` alone takes
  metal f=0.10 from 0.0276/0.7999 to 0.0250/0.6453, −9% mean / −19% p99), because the upgrade blocks were the worst
  blocks and their endpoints were the raw block min/max.
- green_metal_rust is a tie on normals: p99 is 0.0198 deg for every representation, its source normals are near-flat, and both
  encoders sit at the 8-bit quantisation floor. The known -0.95 dB loss in `docs/bible/decisions.md` is whole-material PSNR
  (`N-np03-rust`: 45.708 vs 46.662 dB, normal p99 0.02 vs 0.02, FLIP 0.0145 vs 0.0183) and comes from the LOW base on the
  other channels, not from the plane (existing number, not re-measured here).
- Detail level still decides how much the plane helps, but it no longer decides whether NP03 beats BC5: dense maps
  (corrugated, cobblestone, bark, fabric) gain 7.7-10.4% mean at f=0.10 now instead of losing 1.4-13.5%.

### 3c. Plane at 2048 up-sampled to the 4096 reference (the "equal total bytes" way to use a plane next to 4K latents) [existing, encoder now better]

Both decoded 2048 x/y planes bilinear-up-sampled (PIL BILINEAR, same as the existing `ktx2-bc7-vs-weft.md` BC1@2K rows) and scored against the
4096 source. Bytes: NP03 f=0.10 5,775,947 B / BC5 5,592,432 B at 2048. These rows were measured with the *old* encoder; the new
one is strictly better at the same bytes, so treat them as a lower bound for NP03 (2K plane bytes are resolution-bound, not
block-coding-bound, so the gap moves little).

| asset | MLP LOW rdo4 (4096, +0 B) | BC5 bc7enc 2K to 4K | NP03 f=0 2K to 4K | NP03 f=0.10 2K to 4K | NP03 f=0.20 2K to 4K |
|---|---|---|---|---|---|
| metal_plate_02 | 1.082 / 13.525 | 0.265 / 6.284 | 0.264 / 6.253 | 0.262 / 6.202 | 0.262 / 6.202 |
| green_metal_rust | 0.403 / 2.007 | 0.104 / 0.636 | 0.104 / 0.636 | 0.104 / 0.636 | 0.104 / 0.636 |
| corrugated_iron | 5.148 / 17.929 | 3.936 / 14.202 | 3.917 / 14.150 | 3.914 / 14.133 | 3.911 / 14.126 |
| cobblestone_floor_08 | 7.408 / 32.585 | 5.278 / 24.448 | 5.250 / 24.295 | 5.240 / 24.255 | 5.232 / 24.237 |
| bark_willow | 11.905 / 39.690 | 10.641 / 34.625 | 10.576 / 34.519 | 10.577 / 34.499 | 10.570 / 34.470 |
| fabric_pattern_07 | 3.899 / 11.755 | 1.251 / 3.649 | 1.229 / 3.585 | 1.217 / 3.532 | 1.208 / 3.512 |

NP03 is lower than BC5 on both metrics on 5/6 assets and tied on rust, but by 0.6-1.4% in mean and 0.4-1.3% in p99 (fabric: 2.7% mean, 3.2% p99), because the 2x resolution loss (not the block coding) dominates the error. Treat this as a tie.
It also shows that a 2K plane helps the MLP little on high-frequency maps: bark 11.9 to 10.6 deg mean, p99 39.7 to 34.5; cobblestone 7.41 to 5.24, p99 32.6 to 24.3.

### 3d. NP03/BC5 plane vs the MLP's own normals (4096 reference) [existing for the MLP rows, NP03 row now better]

| asset | MLP mean/p99 | NP03 4K f=0.10 mean/p99 (old encoder) | mean improvement | p99 improvement | NP03 2K-to-4K mean/p99 |
|---|---|---|---|---|---|
| metal_plate_02 | 1.082 / 13.525 | 0.028 / 0.800 | 39x | 17x | 0.262 / 6.202 |
| green_metal_rust | 0.403 / 2.007 | 0.0003 / 0.020 | >1,000x (both near the 8-bit floor) | 100x | 0.104 / 0.636 |
| corrugated_iron | 5.148 / 17.929 | 0.667 / 1.799 | 7.7x | 10x | 3.914 / 14.133 |
| cobblestone_floor_08 | 7.408 / 32.585 | 1.305 / 8.019 | 5.7x | 4.1x | 5.240 / 24.255 |
| bark_willow | 11.905 / 39.690 | 2.634 / 11.973 | 4.5x | 3.3x | 10.577 / 34.499 |
| fabric_pattern_07 | 3.899 / 11.755 | 0.356 / 1.011 | 11x | 12x | 1.217 / 3.532 |

With the new encoder the NP03 column improves to section 3b's f=0.10 row (e.g. corrugated 0.557/1.520, bark 2.396/11.942,
fabric 0.281/0.914), so the plane-vs-MLP gap grows by another 8-40%. NP03 beats the MLP on 6/6 assets on both metrics.
Existing numbers say the same for the MLP knobs: `RDO-4` costs up to 1.0 deg p99 on normals (`ktx2-bc7-vs-weft.md`).

## 4. Bytes and decode cost (unchanged by this iteration)

### Bytes (per material, normal channel only)

| representation | bytes | provenance |
|---|---:|---|
| MLP normals (in `.weft`) | **102 B** (3,715,327 vs 3,715,225 B for `--no-normals`, 2K LOW, same material) | existing: `weft compress --material .../metal_plate_02 --preset low [--no-normals] --iterations 300` |
| NP03 plane 2048, f=0.10, full chain | 5,775,947 | existing (`weft normal-plane --png`), = `N-np03-chain` |
| BC5 2048 chain (16 B/block) | 5,592,432 | computed by the same command, matches bc7enc 2K DDS mip0 size x chain |
| NP03 plane 4096, f=0.10, full chain | 23,103,667 | existing; **identical** with the new encoder (the encoder changes block contents only) |
| BC5 4096 chain | 22,369,648 | existing |
| `.tsncx` LOW nn (2K) + NP03 2K | 9,491,297 (3,715,225 + 5,775,947 + 125 B container) | existing (`weft container pack`) |

So moving normals out of the MLP adds 5.78 MB per 2K material (+39% over the 14.86 MB 4K `.weft`, or +155% of the 3.72 MB 2K `.tsnc`) or 23.1 MB per 4K material (+156% over the 4K `.weft`).
Outer-codec (zstd / Oodle) effect on an NP03 plane was **not measured**; the existing zstd/Oodle numbers are for whole `.weft` and BC1/BC5/BC4 DDS sets only.

### Decode cost (GPU, 2560x1440 plane view, f32 accumulation, unorm8 output, median of 15, 3 interleaved runs) [existing]

Same material (metal_plate_02, 2K), same machine, back to back (`tools/studycase3-decode-cost.sh`, raw lines in `docs/perf/studycase-3-decode-cost.log`):

| variant | plane view ms (3 runs) | mip0 1:1 ms (3 runs) |
|---|---|---|
| LOW with MLP normals (12 outputs) | 0.771, 0.772, 0.766 | 0.763, 0.764, 0.773 |
| LOW `--no-normals` (9 outputs, no plane) | 0.678, 0.672, 0.674 | 0.683, 0.677, 0.680 |
| LOW nn + fused NP03 normal, unorm8 out | 0.820, 0.818, 0.821 | 0.818, 0.820, 0.826 |
| (same, f32 output; not comparable to the rows above) | 0.951, 0.955, 0.961 | 0.982, 0.978, 0.969 |

- NP03 fused vs MLP normals: **+0.05 ms (+6.4%) in the plane view** (0.820 vs 0.771) and +0.054 ms (+7%) at mip0 1:1 (0.821 vs 0.767).
- The **decode side is untouched** by this iteration: the bitstream format and the GPU kernel are identical. Verified on a fresh
  1024^2 plane from the new encoder: `weft normal-plane --verify-gpu` reports worst |GPU − CPU| = 0.000001 (< 1e-3 bar) over 11 levels,
  and two encodes of the same input are byte-identical (`cmp` clean) [new].
- Existing numbers, not re-measured: NP03 fused fetch +0.127 to +0.146 ms plane view across six materials (`N-np03-fused-packed`), mip0 random view +31% to +35% unorm8 / +24% to +27% f32 over the base; separate NP03 level pass 205.9 us for 2048^2 and 296.2 us for the chain (`N-np03-bench`).
- Not measured: ALU/cos counts. The plane decode is a BC4 fetch + Z rebuild + normalize (`np03_decode.comp`); it does no network evaluation.

### Encode cost [new]

Wall clock, single 4096^2 normal map (metal_plate_02), 16 threads, measured back to back on a machine shared with other agents
(load average 15.9 during round 1; use as a ratio, not an absolute):

| encoder | wall time, round 1 | round 2 |
|---|---:|---:|
| `bc7enc -q -g -5` (the BC5 baseline) | 9.5 s | 6.9 s |
| weft `hq --bc4-radius 5 --l4-search 0` | 3.4 s | 3.3 s |
| weft `hq --bc4-radius 5 --l4-search 2` | 7.7 s | 7.6 s |
| weft default `angular --bc4-radius 8 --l4-search 2` | 28.4 s | 28.3 s |

The sweeps in section 6 ran while other workers used the same 16 cores; individual `encode_s` values in the JSON range from
30 s to 65 s per 4K asset for the default, which is contention, not a different workload. Pre-iteration encode time was 1.3-1.4 s
for the rgbcx encoder at 4096^2, so the default is ~20x the old encoder and ~4x the bc7enc baseline; `--bc4-encoder hq --bc4-radius 5 --l4-search 0`
is ~2.5x the old encoder, half of bc7enc, and exactly as good at equal bytes (section 6, E2).

## 5. Gate and verdict

Gate (from the task): *NP03 must win mean AND p99 on >= 5/6 assets at equal bytes, or at its default +3.28% budget, against bc7enc_rdo BC5 at the same resolution.*

| test | result | pass |
|---|---|---|
| **default budget, f=0.10 (+3.28%), mean, 4K** | **5/6 wins** (corrugated −10.2%, cobblestone −7.7%, bark −7.8%, fabric −10.4%, metal −40.4%), 1 tie (rust, at the 8-bit floor), **0 losses** | **PASS** |
| **default budget, f=0.10, p99, 4K** | **5/6 wins** (−6.6% to −50.3%), 1 tie (rust, exactly 0.0198 for both), **0 losses** | **PASS** |
| equal bytes, f=0 (+0.78%), mean, 4K | 3/6 wins under the 0.5% rule (metal −0.96%, bark −2.38%, fabric −0.59%), 3 ties (corrugated −0.49%, rust −0.14%, cobble −0.04%), 0 losses; under the old 0.0005 deg band it reads 4 wins/2 ties | fails 5/6 (parity to slightly better) |
| equal bytes, f=0 (+0.78%), p99, 4K | 3/6 wins (corrugated −1.15%, cobble −1.08%, bark −3.25%), 3 ties (metal −0.20%, rust 0.00%, fabric −0.17%), 0 losses | fails 5/6 (parity to slightly better) |
| f=0.20 (+5.78%), mean and p99 | 5/6 wins both, rust tie | pass, not needed |
| 2K up-sampled to 4K, mean and p99 | 5/6 wins by 0.4-3.2%, rust tied (old encoder, resolution-bound) | noise-level; resolution-bound |
| existing: whole-material vs rgbcx-Balanced BC5 *layout* at equal total bytes (`N-np03-brick` ... `N-np03-rust`, 2K corpus, 6 other assets) | 5/6 pass on PSNR+p99+FLIP, rust loses -0.95 dB PSNR | existing; baseline is rgbcx, not bc7enc, and that BC5 layout trades resolution of the other channels |

**Gate: PASS at the default budget (+3.28%), mean and p99, 5/6 assets each, zero regressions.** NP03 remains opt-in in weft-cli
only because nothing on the `weft import` path emits a plane yet; the quality objection that kept it opt-in is gone.
The equal-bytes claim does **not** hold: at f=0 NP03 is at parity with bc7enc BC5 (mean −0.04% to −2.4%), because a BC4 plane and a
BC5 plane are the same 16 bytes per block and both encoders are now equally good; NP03's win comes entirely from the +3.28% upgrade budget.

### Exact boundary (this corpus, normal channel only)

NP03 default (`angular` r8, l4 2, select worst) vs bc7enc BC5 at the same resolution:

| asset | adj-texel dev | f=0.10 p99 | f=0.10 mean | verdict |
|---|---:|---|---|---|
| metal_plate_02 | 0.36 | −50.3% (0.645 vs 1.298) | −40.4% (0.0250 vs 0.0419) | **wins both** |
| green_metal_rust | 0.11 | tie (0.0198) | tie (0.0003 vs 0.0004, below the 8-bit floor) | tie |
| fabric_pattern_07 | 2.34 | −10.0% (0.914 vs 1.015) | −10.4% (0.2809 vs 0.3135) | **wins both** |
| corrugated_iron | 5.42 | −25.8% (1.520 vs 2.049) | −10.2% (0.5566 vs 0.6198) | **wins both** |
| cobblestone_floor_08 | 7.63 | −6.6% (7.948 vs 8.512) | −7.7% (1.1835 vs 1.2824) | **wins both** |
| bark_willow | 14.75 | −4.3% (11.942 vs 12.474) | −7.8% (2.3957 vs 2.5970) | **wins both** |

- **NP03 wins everywhere except near-flat maps**, and the win no longer depends on how much detail the map has: sparse
  (metal, −40%) and dense (bark, −8%) both win. The remaining tie is green_metal_rust, where the source itself is at the
  8-bit floor (source tilt p99 2.9 deg) and both encoders produce 0.0198 deg p99.
- **Cheapest way to get the win:** `--l4-search 2` is half the story at f=0.10 (metal 0.0276 → 0.0250 without touching the
  plain blocks) and `--bc4-encoder angular` is what makes f=0 parity instead of a loss.
- **What would still not pass:** equal bytes. A BC4/BC5 pair at 16 B/block has no free rate to spend, so NP03's only lever is the
  0.78% mask + 25% per upgraded block; the measured return at f=0.05 (+2.03%) is already −40% mean / −50% p99 on a sparse map
  and −5 to −6% on the dense ones. Anyone who needs equal bytes exactly should use plain `hq` BC5 (section 6, E2), which ties
  bc7enc to the digit.

### Should normals always leave the MLP?

No. Decision rule from these data:

1. Source has real detail (any asset here except green_metal_rust): **yes, take them out.** The MLP normals are 4.5x to 39x worse in mean and 3.3x to 17x worse in p99 than a 4K plane (section 3d), and the MLP p99 is 11.8-39.7 deg on five of six assets (rust: 2.0). MLP normals are **free in bytes (102 B)** and cost ~+14% decode time on the plane view for the three extra outputs, so the cost of leaving is the plane itself: +5.78 MB (2K) / +23.1 MB (4K) per material, +6.4% decode (fused NP03 vs MLP normals, plane view).
2. A 2K plane buys much less than a 4K plane on high-frequency maps (section 3c: bark 11.9 to 10.6 deg mean, cobblestone 7.41 to 5.24). Where the normal detail is at 4K, a half-resolution plane is mostly resolution-limited; low-frequency maps gain more (fabric 3.90 to 1.22, metal 1.08 to 0.26).
3. Near-flat maps (green_metal_rust: MLP 0.40 / 2.0 deg, source tilt p99 2.9 deg): **keep in the MLP**; moving them costs 5.8-23.1 MB for an error that is already sub-visible. This is not a lit render result; no FLIP/SSIM was measured here.
4. NP03 vs plain BC5 for the plane: with the new encoder, NP03 at its default +3.28% is the better plane on 5/6 assets
   (p99 −6.6% to −50.3%, mean −7.7% to −40.4%); plain `hq` BC5 is the right choice only where bytes are hard-capped or
   where an equal-rate comparison is the point (it is exactly as good as bc7enc BC5, unlike the old rgbcx path).

## 6. Experiments log (every experiment run in this iteration) [new]

All at 4096^2, all six assets, mean / p99 in degrees, against bc7enc BC5 (`bc7enc -q -g -5`) re-scored from the same DDS.
Win counts use the 0.5% rule. Raw numbers: `docs/perf/studycase-3-normal-np03-iter.json` (one key per sweep, with the
bc7enc baseline re-scored inside each run).

| # | encoder / setting | frac | mean wins | p99 wins | notes |
|---|---|---|---:|---:|---|
| E1 | `rgbcx` (old default), l4 0, select worst | 0 | 0/6 | 0/6 | re-run of the old encoder: reproduces section 3a on all six assets (metal 0.0490/1.4831, corrugated 0.7427/2.4115, cobble 1.4346/8.9627, bark 2.8330/12.8336, fabric 0.3924/1.1409) |
| E1 | `rgbcx`, l4 0 | 0.10 | 1/6 | 5/6 | reproduces section 3a's FAIL (metal 0.0276/0.7999 identical) |
| E2 | `hq` r5, l4 0 (port of `rgbcx::encode_bc4_hq`) | 0 | 0/6 | 0/6 | **+0.00% vs bc7enc on 6/6 assets, mean and p99** — bit-for-bit quality parity at the same rate |
| E2 | `hq` r5, l4 0 | 0.10 | 5/6 | 5/6 | the upgrade budget alone is enough for the gate once the encoder is fixed |
| E3 | `hq` r5, l4 2 | 0.10 | 5/6 | 5/6 | corrugated 0.5584/1.5298 vs E2's 0.5680/1.5654 (−1.7% / −2.3%), fabric 0.2824/0.9130 vs 0.2895/0.9151 (−2.5% / −0.2%) |
| E4 | `hq` r8, l4 0 | 0 | 4/6 (old rule: 3) | 3/6 | wider L2 search improves mean, is a wash on the tail (bark p99 12.484 vs 12.474 at r5) |
| E5 | `hq` r12, l4 0 | 0 | — | — | bark p99 12.522, worse than r5 and r8: past r8 the L2 optimum starts costing angular tail |
| E6 | `angular` r5, l4 0 | 0 | 3/6 | 4/6 | metal p99 1.3158 vs 1.2984 — mean-oriented refinement alone can cost the tail |
| E7 | `angular` r8, l4 0 | 0 | 4/6 | 5/6 | metal 0.0415/1.2959 (−1.0% / −0.2%), bark 2.5351/12.0689 (−2.4% / −3.2%) |
| E8 | `angular` r8, rounds 2 | 0 | — | — | 0.0420/1.2951 vs 0.0420/1.2960 (Rust scorer): no gain, 2x the time — rounds stays 1 |
| E9 | `hq` r5, l4 2, select `gain` | 0.10 | 5/6 | 5/6 | corrugated 0.5641/1.5485, cobble 1.1939/8.0296 — **worse than `worst`** with l4 search on (0.5584/1.5298, 1.1864/7.9684); only helps when the upgrade blocks are still raw min/max |
| E9 | `hq` r5, l4 2, select `sum` | 0.10 | 5/6 | 5/6 | corrugated 0.5655/1.5334, fabric 0.2875/0.9078 — same story, `worst` stays the default |
| E10 | `l4-search` 0 / 2 / 3 / 4, `hq` r5 | 0.10 | — | — | 1024^2 crops, corrugated mean 0.6615 / 0.6518 / 0.6510 / 0.6503; fabric 0.2753 / 0.2682 / 0.2677 / 0.2675; bark 2.0306 / 2.0152 / 2.0137 / 2.0135 → radius 2 captures the gain, keep 2 |
| E11 | **default** `angular` r8, l4 2, select worst | 0 / 0.05 / 0.1 / 0.2 | 4/6, 5/6, 5/6, 5/6 | 5/6, 5/6, 5/6, 5/6 | section 3b; f=0.05 already reaches the f=0.10 numbers on metal (saturation) |

Rejected/marginal: rounds 2 (E8, no gain for 2x the time), radius 12 (E5, better L2, worse angular tail),
`select sum|gain` (E9, they only beat `worst` before the upgrade blocks got an endpoint search; with `--l4-search 2` `worst`
is better on every asset, so the mean-oriented rules stay flags).

Decode compatibility checks [new]: bitstream/decoder/GPU kernel untouched; new planes decode to the CPU reference within
1e-6 on the GPU (`--verify-gpu`, 11 levels) and encode deterministically (`cmp` on two runs). Byte counts are identical to
the old encoder, so every byte table in the bible still holds.

## 7. Commands

```sh
cargo build --release -p weft-cli                       # builds the new encoder + --png/--dump-xy flags
# every number in section 3b and 6 (6 assets x variants x fracs; CPU only; inputs are the existing ~/.cache/weft-bench artifacts)
python3 tools/studycase3-normal-iter.py --weft target/release/weft --out /tmp/sc3it \
    --variants "angular:0,0.05,0.1,0.2:worst:8:2;hq:0,0.1:worst:5:0" --json /tmp/sc3it/all.json
# the previous study's numbers (section 3a), same harness
python3 tools/studycase3-normal.py --weft target/release/weft --out /tmp/sc3 --json /tmp/sc3/all.json
# one NP03 point by hand
weft normal-plane --method np03 --png ~/.cache/weft-bench/eq_src/metal_plate_02/4096/normal.png \
    --upgrade-frac 0,0.05,0.1,0.2 --dump-xy /tmp/sc3/x.xy.png --out /tmp/sc3/x.np
# faster encoder variants / the exact-parity BC5 equivalent
weft normal-plane --method np03 --png IN.png --bc4-encoder hq --bc4-radius 5 --l4-search 2 --upgrade-frac 0.1
weft normal-plane --method np03 --png IN.png --bc4-encoder hq --bc4-radius 5 --l4-search 0 --upgrade-frac 0
# decode compatibility of a new plane (GPU vs CPU reference, every level)
weft normal-plane --verify-gpu /tmp/sc3/x.f0.1.np
# GPU decode timing of the plane alone
weft normal-plane --bench-gpu /tmp/sc3/x.f0.1.np
# section 4 decode cost (trains two 2K LOW bundles with 300 iterations each, ~16 s each, then 3 interleaved tsnc-bench rounds)
tools/studycase3-decode-cost.sh
# existing baselines this study reuses (see docs/perf/ktx2-bc7-vs-weft.md): bc7enc -q -g -5 in.png out.dds ; weft dds-cache ; weft import --preset low
# tests
cargo test -p weft-cli --release normal_plane:: bc4::
```

## 8. Caveats and what is not measured

- Reference is the 8-bit PNG fed to the encoders (`eq_src`), not the 16-bit source in `/tmp/bench_corpus_4k/<asset>/raw/nor_gl.png`; all representations share it, and the existing `ktx2-bc7-vs-weft.md` normal rows use the same 8-bit conversion.
- The Python scorer computes in `float32`; at 0.04 deg means that costs ~1% of the absolute value versus `float64`/the Rust f64
  scorer on the same file (section 2). All deltas here are between two planes scored by the same script, so the ranking holds,
  but do not compare these means against f64 numbers from another tool.
- Only normal mip 0 was scored; mips 1..12 error is printed by `weft normal-plane` for the corpus path (`np03 ... mip1 p99`) but not collected here. No lit FLIP/SSIM, no renderer, no Godot.
- The baseline is bc7enc_rdo b943862 `-g -5` BC5 (its own encoder quality). A slower BC5 encoder could shift the f=0 baseline;
  the f=0.10 conclusions are relative to this encoder. The `hq` port shows the baseline is exactly `rgbcx::encode_bc4_hq`
  (radius 5, both modes, squared value error), so a stronger BC5 encoder would need a different search, not a different mode set.
- `weft rd` (whole-material PSNR/FLIP vs BC layouts) was **not re-run**: it needs the 2K polyhaven corpus and training for each
  material (`tools/np03-eval.sh`), and 4 of the 6 assets here (bark_willow, cobblestone_floor_08, corrugated_iron,
  fabric_pattern_07) are not in `tools/corpus-manifest.tsv` at all. Whole-material rows are existing numbers from `docs/bible/`
  and were measured with the **old** encoder, so they understate NP03 now.
- Decode times were measured while other agents were using the same GPU; plane and 1:1 rows were stable (3 runs within 0.01 ms), random-view rows were not and are excluded.
- Encode times in this iteration were measured on a shared 16-core box (load average 13-33). Only the A/B ratios in section 4 are
  meaningful; the per-asset `encode_s` values in the JSON drift by 2x with load.
- The `weft normal-plane --png` path covers square RGB normal maps only.
- Determinism holds per configuration: the angular encoder is a deterministic function of the source (no RNG, no timeouts,
  rayon `collect` preserves block order), and two encodes of the same input are byte-identical. **Different `--bc4-*` settings
  produce different (equally sized) bitstreams**, so `N-np03-det`'s hashes only hold for the encoder settings used there (the
  old rgbcx default) — re-run `tools/np03-eval.sh` to refresh those hashes if the default becomes the shipped one.
