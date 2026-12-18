# Studycase 3: normal maps, NP03 vs BC5 vs the weft MLP (TSNC internal)

Measured 2026-12-18, weft base `1429169` + the `--png/--dump-xy` flags added to `weft normal-plane` in this change.
GPU: AMD Radeon RX 9060 XT (RADV GFX1200), shared with other agents' jobs during the decode-cost runs (see caveats).
Raw data: `docs/perf/studycase-3-normal-np03.json` (every number below), `docs/perf/studycase-3-decode-cost.log`.

**Question.** When does NP03 (weft's extra normal plane) win, when does it lose, and should normals always leave the MLP?

**Short answer.** (1) NP03 against a strong BC5 encoder (bc7enc_rdo) at the same resolution: it does not win at equal bytes
(+0.78%: 0/6), and at its default budget (+3.28%) it wins p99 on 5/6 but mean angle on only 2/6. Gate: **FAIL, NP03 stays opt-in.**
(2) Against the MLP's own normals, any direct 4K plane (NP03 or BC5) is 4.5x to ~1,000x better on mean angle on 6/6 assets, but costs
5.8 MB (2K plane) to 23.1 MB (4K plane) per material against 102 bytes for MLP normals. Normals should leave the MLP whenever
the source has real detail; only near-flat maps (green_metal_rust) are fine inside the MLP.

## 1. What NP03 is and how to toggle it

- `NP03` = "extended bundle" normal plane, a weft extension (not Intel TSNC): `docs/bible/reference/formats.md` section `NP03`,
  design in `docs/bible/decisions.md` ("Extended bundle NP03"). Encoder/decoder: `crates/weft-cli/src/normal_plane.rs`
  (`np03_encode_level`), GPU decode `crates/weft-vk/shaders/np03_decode.comp`, fused into the TSNC kernel as spec constant `NORMALS`.
- Layout: stores only X and Y, Z is rebuilt (like BC5). Every 4x4 block is two BC4 blocks (rgbcx `Quality::Balanced`, 16 B) except the worst
  `frac` of blocks (ranked by worst per-texel angular error of the BC4 decode), which become two 4-bit linear blocks (20 B). One mask bit per block.
  Full mip chain: 2x2 box of unit normals, renormalised, per level. `frac` default 0.10 (`--upgrade-frac`).
- Rate is fixed per resolution, independent of content: 2048^2 chain 5,775,947 B at frac 0.10 vs BC5 chain 5,592,432 B (+3.28%);
  4096^2 chain 23,103,667 B vs 22,369,648 B (+3.28%). Reproduces `N-np03-chain` in `docs/bible/reference/numbers.md` byte for byte.
- Toggle in weft-cli (no flag on `weft import`, which always trains normals into the MLP):
  - `weft compress --no-normals ...` drops normal_x/y/z from the MLP (the `.tsnc` becomes a "nn" base).
  - `weft normal-plane --method np03 --upgrade-frac 0.10 --out X.np` encodes the plane (reads the manifest corpus via `--material`, or any square RGB normal PNG via the new `--png`).
  - `weft container pack --tsnc nn.tsnc --plane X.np --out X.tsncx` packs both; `weft tsnc-bench --file X.tsncx` decodes the plane fused in the same dispatch.
  - So today NP03 is opt-in by construction. Nothing on the `weft import` path (the corpus `.weft` bundles) emits it.
- Related MLP knobs, not used here: `weft compress --prefer-normals`, `--normal-boost`, `--normal-xy` (documented "measured worse").

## 2. Method (one metric for everything in section 3)

Metric: per-texel angle in degrees between the unit source normal and the decoded normal, mean and p99 over every mip-0 texel
(numpy `percentile`, linear interpolation). BC5 and NP03 rebuild Z from X,Y and renormalise. The source is the **8-bit** normal PNG that was
given to the encoders: `~/.cache/weft-bench/eq_src/<asset>/{4096,2048}/normal.png` (existing from `tools/bench-ktx2-vs-weft.py`; 2048 is a PIL BOX downsample of 4096).
Reference check: this script reproduces the existing `docs/perf/ktx2-bc7-vs-weft.md` normal numbers (MLP RDO-4 metal 1.082/13.525 vs 1.08/13.52; BC5 direct 4K metal 0.042/1.298 vs 0.04/1.30; BC5 2K up-sampled 0.265/6.284 vs 0.27/6.28) and the Rust-side
scorer inside `normal-plane --png` agrees with the Python scorer on the same decoded planes (metal 4K frac 0.1: 0.0281/0.7999 Rust vs 0.0276/0.800 Python).

Representations (provenance in brackets):

| label | what | provenance |
|---|---|---|
| MLP LOW rdo4 | `.weft` (weft import --preset low, default `--rdo-drop 4`), decode to 4096^2, 3-channel normal | existing decode `~/.cache/weft-bench/decoded/<asset>/weft_rdo4/`, newly scored here |
| BC5 via weft dds-cache | `weft dds-cache <asset>.weft` BC5 normal (MLP decode, then rgbcx) | existing DDS `~/.cache/weft-bench/dds_bc1/<asset>/<asset>_normal.dds`, newly scored |
| BC5 bc7enc direct | `bc7enc -q -g -5` BC5 from the source PNG (bc7enc_rdo b943862) at 4096 and 2048 | existing DDS `~/.cache/weft-bench/eq/<asset>/{src_bc1_bc5_bc4_4k,equal_bytes_bc1_bc5_bc4_2k}/dds/normal.dds`, newly scored |
| NP03 f=x | `weft normal-plane --method np03 --png <eq_src normal.png> --upgrade-frac 0,0.05,0.1,0.2 --dump-xy ...` | **newly measured** |

NP03 at f=0 is exactly two rgbcx-Balanced BC4 planes plus a 1-bit/block mask, so it equals rgbcx-Balanced BC5 (the encoder `weft rd --bc5` uses, `crates/weft-cli/src/rd.rs:399`)
by construction; I did not encode a separate rgbcx BC5 file. bc7enc BC5 is the stronger baseline.

Resolution caveat on bytes: the MLP's normals are decoded at 4096 and cost nothing extra (see section 4), so the like-for-like byte comparison for NP03 is against BC5 at the same side, not against the MLP.

Assets: the six 4K corpus materials in `/tmp/bench_corpus_4k/<asset>/`. `src adj-texel dev` below is the mean angle between horizontally adjacent source normals (a detail/high-frequency proxy, newly computed from the 4096 source, `docs/perf/studycase-3-normal-np03.json`).

## 3. Quality: NP03 vs BC5 vs MLP at 4096 (mean / p99, degrees; lower is better)

`weft normal-plane` bytes are the same for every asset: NP03 f=0 22,544,427 B (+0.78% vs BC5 chain 22,369,648), f=0.05 22,824,047 (+2.03%), f=0.10 23,103,667 (+3.28%), f=0.20 23,662,907 (+5.78%).

| asset | src adj-texel dev | MLP LOW rdo4 | BC5 via weft dds-cache | **BC5 bc7enc direct** | NP03 f=0 (+0.78%) | NP03 f=0.05 (+2.03%) | NP03 f=0.10 (+3.28%, default) | NP03 f=0.20 (+5.78%) |
|---|---:|---|---|---|---|---|---|---|
| metal_plate_02 | 0.36 | 1.082 / 13.525 | 1.009 / 13.530 | 0.042 / 1.298 | 0.049 / 1.483 | 0.028 / 0.800 | **0.028 / 0.800** | 0.028 / 0.800 |
| green_metal_rust | 0.11 | 0.403 / 2.007 | 0.386 / 1.905 | 0.0004 / 0.020 | 0.0005 / 0.020 | 0.0003 / 0.020 | **0.0003 / 0.020** | 0.0003 / 0.020 |
| corrugated_iron | 5.42 | 5.148 / 17.929 | 5.153 / 17.949 | 0.620 / 2.049 | 0.743 / 2.412 | 0.700 / 1.955 | **0.667 / 1.799** | 0.613 / 1.563 |
| cobblestone_floor_08 | 7.63 | 7.408 / 32.585 | 7.391 / 32.754 | 1.282 / 8.512 | 1.435 / 8.963 | 1.357 / 8.137 | **1.305 / 8.019** | 1.228 / 7.945 |
| bark_willow | 14.75 | 11.905 / 39.690 | 12.128 / 39.954 | 2.597 / 12.474 | 2.833 / 12.834 | 2.718 / 12.047 | **2.634 / 11.973** | 2.491 / 11.901 |
| fabric_pattern_07 | 2.34 | 3.899 / 11.755 | 3.747 / 11.616 | 0.313 / 1.015 | 0.392 / 1.141 | 0.372 / 1.030 | **0.356 / 1.011** | 0.325 / 0.951 |

Win counts of NP03 vs **BC5 bc7enc direct, same resolution** (W/tie/L over the six assets; tie = within 0.0005 deg):

| NP03 setting (bytes vs BC5 chain) | 4096 mean | 4096 p99 | 2048 mean | 2048 p99 |
|---|---|---|---|---|
| f=0 (+0.78%, "equal bytes") | 0/1/5 | 0/1/5 | 0/1/5 | 0/1/5 |
| f=0.05 (+2.03%) | 1/1/4 | 4/1/1 | 1/1/4 | 4/1/1 |
| f=0.10 (+3.28%, default) | 1/1/4 | 5/1/0 | 1/1/4 | 4/1/1 |
| f=0.20 (+5.78%) | 4/1/1 | 5/1/0 | 4/1/1 | 5/1/0 |

(2048 numbers, per-asset, are in the next table; both rows use the 2048 BOX-downsampled source as reference and as encoder input.)

| asset | BC5 bc7enc 2048 | NP03 f=0 2048 | NP03 f=0.10 2048 | NP03 f=0.20 2048 |
|---|---|---|---|---|
| metal_plate_02 | 0.053 / 1.732 | 0.061 / 2.019 | 0.038 / 1.076 | 0.038 / 1.076 |
| green_metal_rust | 0.0008 / 0.020 | 0.0010 / 0.020 | 0.0004 / 0.020 | 0.0004 / 0.020 |
| corrugated_iron | 0.577 / 1.799 | 0.681 / 2.023 | 0.620 / 1.583 | 0.575 / 1.418 |
| cobblestone_floor_08 | 1.338 / 8.317 | 1.482 / 8.567 | 1.344 / 7.698 | 1.255 / 7.553 |
| bark_willow | 3.100 / 12.612 | 3.310 / 12.914 | 3.140 / 12.228 | 3.008 / 12.040 |
| fabric_pattern_07 | 0.521 / 1.430 | 0.631 / 1.675 | 0.578 / 1.435 | 0.534 / 1.348 |

Reading:

- NP03's plain blocks (rgbcx Balanced BC4) are 9-25% worse in mean and 3-18% worse in p99 than bc7enc's BC5 on five of six assets (f=0 rows; rust ties at the 8-bit floor). The wins come only from the upgraded 4-bit blocks.
- The upgrade budget saturates on sparse maps: metal_plate_02 gives the same result at f=0.05, 0.10, 0.20 (few hard blocks, all already upgraded at 5%).
- On dense-detail maps (corrugated, cobblestone, bark, fabric: adjacent-texel deviation >= 2.3 deg) 10% upgraded blocks is not enough to beat bc7enc BC5 on mean angle; 20% (+5.78% bytes) does, but that is no longer equal bytes.
- p99 improves earlier than mean because the upgrade rule ranks blocks by their *worst* texel.
- green_metal_rust is a tie on normals (p99 0.020 for both; its source normals are near-flat, so both sit at the 8-bit floor). The known -0.95 dB loss in `docs/bible/decisions.md`
  is whole-material PSNR (`N-np03-rust`: 45.708 vs 46.662 dB, normal p99 0.02 vs 0.02, FLIP 0.0145 vs 0.0183) and comes from the LOW base on the other channels, not from the plane (existing number, not re-measured here).

### 3b. Plane at 2048 up-sampled to the 4096 reference (the "equal total bytes" way to use a plane next to 4K latents)

Both decoded 2048 x/y planes bilinear-up-sampled (PIL BILINEAR, same as the existing `ktx2-bc7-vs-weft.md` BC1@2K rows) and scored against the 4096 source. Bytes: NP03 f=0.10 5,775,947 B / BC5 5,592,432 B at 2048.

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

### 3c. NP03/BC5 plane vs the MLP's own normals (4096 reference)

| asset | MLP mean/p99 | NP03 4K f=0.10 mean/p99 | mean improvement | p99 improvement | NP03 2K-to-4K mean/p99 |
|---|---|---|---|---|---|
| metal_plate_02 | 1.082 / 13.525 | 0.028 / 0.800 | 39x | 17x | 0.262 / 6.202 |
| green_metal_rust | 0.403 / 2.007 | 0.0003 / 0.020 | >1,000x (both near the 8-bit floor) | 100x | 0.104 / 0.636 |
| corrugated_iron | 5.148 / 17.929 | 0.667 / 1.799 | 7.7x | 10x | 3.914 / 14.133 |
| cobblestone_floor_08 | 7.408 / 32.585 | 1.305 / 8.019 | 5.7x | 4.1x | 5.240 / 24.255 |
| bark_willow | 11.905 / 39.690 | 2.634 / 11.973 | 4.5x | 3.3x | 10.577 / 34.499 |
| fabric_pattern_07 | 3.899 / 11.755 | 0.356 / 1.011 | 11x | 12x | 1.217 / 3.532 |

NP03 f=0.10 beats the MLP on 6/6 assets on both metrics (4K plane). A plain BC5 plane (bc7enc) does too; the MLP-vs-plane decision is much larger than the NP03-vs-BC5 decision.
Existing numbers say the same for the MLP knobs: `RDO-4` costs up to 1.0 deg p99 on normals (`ktx2-bc7-vs-weft.md`).

## 4. Bytes and decode cost

### Bytes (per material, normal channel only)

| representation | bytes | provenance |
|---|---:|---|
| MLP normals (in `.weft`) | **102 B** (3,715,327 vs 3,715,225 B for `--no-normals`, 2K LOW, same material) | newly measured: `weft compress --material .../metal_plate_02 --preset low [--no-normals] --iterations 300`, `docs/perf/studycase-3-decode-cost.log`; latents are shared, only the final MLP layer differs. The 4K `.weft` stays 14,856,475-14,856,587 B regardless (`ktx2-bc7-vs-weft.md`). |
| NP03 plane 2048, f=0.10, full chain | 5,775,947 | newly measured (`weft normal-plane --png`), = `N-np03-chain` |
| BC5 2048 chain (16 B/block) | 5,592,432 | computed by the same command, matches bc7enc 2K DDS mip0 size x chain |
| NP03 plane 4096, f=0.10, full chain | 23,103,667 | newly measured |
| BC5 4096 chain | 22,369,648 | newly measured |
| `.tsncx` LOW nn (2K) + NP03 2K | 9,491,297 (3,715,225 + 5,775,947 + 125 B container) | newly measured (`weft container pack`) |

So moving normals out of the MLP adds 5.78 MB per 2K material (+39% over the 14.86 MB 4K `.weft`, or +155% of the 3.72 MB 2K `.tsnc`) or 23.1 MB per 4K material (+156% over the 4K `.weft`).
Outer-codec (zstd / Oodle) effect on an NP03 plane was **not measured**; the existing zstd/Oodle numbers are for whole `.weft` and BC1/BC5/BC4 DDS sets only.

### Decode cost (GPU, 2560x1440 plane view, f32 accumulation, unorm8 output, median of 15, 3 interleaved runs)

Same material (metal_plate_02, 2K), same machine, back to back (`tools/studycase3-decode-cost.sh`, raw lines in `docs/perf/studycase-3-decode-cost.log`):

| variant | plane view ms (3 runs) | mip0 1:1 ms (3 runs) |
|---|---|---|
| LOW with MLP normals (12 outputs) | 0.771, 0.772, 0.766 | 0.763, 0.764, 0.773 |
| LOW `--no-normals` (9 outputs, no plane) | 0.678, 0.672, 0.674 | 0.683, 0.677, 0.680 |
| LOW nn + fused NP03 normal, unorm8 out | 0.820, 0.818, 0.821 | 0.818, 0.820, 0.826 |
| (same, f32 output; not comparable to the rows above) | 0.951, 0.955, 0.961 | 0.982, 0.978, 0.969 |

- NP03 fused vs MLP normals: **+0.05 ms (+6.4%) in the plane view** (0.820 vs 0.771) and +0.054 ms (+7%) at mip0 1:1 (0.821 vs 0.767). The fused fetch itself costs +0.14 ms (+21%, unorm8) over the nn base, but the MLP's three extra outputs already cost +0.095 ms (+14%), so the net is small.
- Existing numbers, not re-measured: NP03 fused fetch +0.127 to +0.146 ms plane view across six materials (`N-np03-fused-packed`), mip0 random view +31% to +35% unorm8 / +24% to +27% f32 over the base; separate NP03 level pass 205.9 us for 2048^2 and 296.2 us for the chain (`N-np03-bench`).
- Newly measured NP03 separate pass: `weft normal-plane --bench-gpu`, 2048^2 chain 294.9 us (level 0 207.3 us), 4096^2 chain 1,088.4 us (level 0 799.5 us). 4K cost is ~3.7x the 2K cost, as the texel count predicts (20-21 Gtexel/s).
- Not measured: ALU/cos counts. The plane decode is a BC4 fetch + Z rebuild + normalize (`np03_decode.comp`); it does no network evaluation. The MLP path pays for its three outputs in the last 16->12 layer (+0.095 ms measured above).
- Random mip0 samples were noisy in these runs (other agents used the GPU: min/max spread up to 2.4 ms on a single row); do not use the random-view rows from the log. Plane and 1:1 rows were stable (spread < 0.05 ms).

## 5. Gate and verdict

Gate (from the task): *NP03 default only if it wins >= 5/6 assets at equal bytes.*

| test | result | pass |
|---|---|---|
| vs BC5 bc7enc at equal bytes (NP03 f=0, +0.78%), mean and p99, 4K | 0/6 wins (rust ties) | **FAIL** |
| vs BC5 bc7enc at default budget (f=0.10, +3.28% bytes), p99, 4K | 5/6 wins, 1 tie (rust), 0 losses | pass on p99 only, not equal bytes |
| same, mean angle, 4K | 1/6 wins (metal), 1 tie (rust), 4 losses (corrugated +7.6%, cobblestone +1.8%, bark +1.4%, fabric +13.5% worse) | **FAIL** |
| same, 2K up-sampled to 4K, mean and p99 | 5/6 wins by 0.4-3.2%, rust tied | noise-level; resolution-bound |
| existing: whole-material vs rgbcx-Balanced BC5 *layout* at equal total bytes (`N-np03-brick` ... `N-np03-rust`, 2K corpus, 6 other assets incl. brick_wall_09, aerial_rocks_02) | 5/6 pass on PSNR+p99+FLIP, rust loses -0.95 dB PSNR | existing; baseline is rgbcx, not bc7enc, and BC5 layout there trades resolution of the other channels |

**Gate: FAIL (against a strong BC5 encoder at equal bytes).** The 5/6 whole-material win in the bible is real but is measured against a weaker rgbcx BC5 baseline and a BC layout that lowers the resolution of the other channels, which is not what this study isolates.
**NP03 stays opt-in.**

### Exact boundary (this corpus, normal channel only)

NP03 f=0.10 (opt-in, +3.28% bytes over BC5) vs bc7enc BC5 at the same resolution:

| asset | adj-texel dev | p99 | mean | wins? |
|---|---:|---|---|---|
| metal_plate_02 | 0.36 | -38% (0.80 vs 1.30) | -34% (0.028 vs 0.042) | **wins both** |
| green_metal_rust | 0.11 | tie (0.020) | -25% (0.0003 vs 0.0004, below 8-bit floor) | tie |
| fabric_pattern_07 | 2.34 | -0.4% (1.011 vs 1.015, win by 0.004) | +13.5% worse (0.356 vs 0.313) | p99 wins (marginal), mean loses |
| corrugated_iron | 5.42 | -12% (1.80 vs 2.05) | +7.6% worse (0.667 vs 0.620) | p99 wins, mean loses |
| cobblestone_floor_08 | 7.63 | -5.8% (8.02 vs 8.51) | +1.8% worse (1.305 vs 1.282) | p99 wins, mean loses |
| bark_willow | 14.75 | -4.0% (11.97 vs 12.47) | +1.4% worse (2.634 vs 2.597) | p99 wins, mean loses |

- **NP03 wins:** sparse / mostly-flat normal maps with a few hard features (metal_plate_02: 0.36 deg adjacent deviation, p99 source tilt 19.7 deg). Upgrading 5% of blocks already captures the whole tail (f=0.05, 0.10 and 0.20 give identical results).
- **NP03 loses on mean angle:** maps where a large share of blocks are hard (fabric, corrugated, cobblestone, bark: >= 2.3 deg adjacent deviation). 10% of blocks cannot cover them, and the rgbcx-Balanced BC4 on the other 90% is worse than bc7enc BC5. It still wins or ties p99 there.
- **It cannot win at all (tie):** near-flat maps (green_metal_rust: source tilt p99 2.9 deg). Both sit at the 8-bit quantisation floor; any plane is fine and so is the MLP (0.40 / 2.0 deg).
- **Cheapest path to a default (hypothesis, not measured here):** replace rgbcx Balanced BC4 for the plain blocks with a stronger BC4 endpoint search (bc7enc-class); at f=0 NP03 loses to bc7enc BC5 by 9-25% mean on five of six assets, which is exactly the encoder gap, so closing it should move the f=0.10 point from 1/6 to ~5/6 mean wins at the same bytes. Alternatively raise the default frac to ~0.20 (+5.78%), which already wins mean 4/6, p99 5/6.

### Should normals always leave the MLP?

No. Decision rule from these data:

1. Source has real detail (any asset here except green_metal_rust): **yes, take them out.** The MLP normals are 4.5x to 39x worse in mean and 3.3x to 17x worse in p99 than a 4K plane (section 3c), and the MLP p99 is 11.8-39.7 deg on five of six assets (rust: 2.0). MLP normals are **free in bytes (102 B)** and cost ~+14% decode time on the plane view for the three extra outputs, so the cost of leaving is the plane itself: +5.78 MB (2K) / +23.1 MB (4K) per material, +6.4% decode (fused NP03 vs MLP normals, plane view).
2. A 2K plane buys much less than a 4K plane on high-frequency maps (section 3b: bark 11.9 to 10.6 deg mean, cobblestone 7.41 to 5.24). Where the normal detail is at 4K, a half-resolution plane is mostly resolution-limited; low-frequency maps gain more (fabric 3.90 to 1.22, metal 1.08 to 0.26).
3. Near-flat maps (green_metal_rust: MLP 0.40 / 2.0 deg, source tilt p99 2.9 deg): **keep in the MLP**; moving them costs 5.8-23.1 MB for an error that is already sub-visible. This is not a lit render result; no FLIP/SSIM was measured here.
4. Whether to use NP03 or plain BC5 for the plane is the smaller question: choose NP03 only where its p99 win matters (sparse maps, tail-sensitive shading) and +3.28% bytes is acceptable; otherwise a bc7enc BC5 plane is as good on mean.

## 6. Commands

```sh
cargo build --release -p weft-cli                       # builds the new --png/--dump-xy flags
# every number in section 3 (6 assets x {4096,2048}; ~3.5 min total, CPU only; inputs are the existing ~/.cache/weft-bench artifacts)
python3 tools/studycase3-normal.py --weft target/release/weft --out /tmp/sc3 --json /tmp/sc3/all.json
# one NP03 point by hand
weft normal-plane --method np03 --png ~/.cache/weft-bench/eq_src/metal_plate_02/4096/normal.png \
    --upgrade-frac 0,0.05,0.1,0.2 --dump-xy /tmp/sc3/x.xy.png --out /tmp/sc3/x.np
# GPU decode of the plane alone
weft normal-plane --bench-gpu /tmp/sc3/x.np
# section 4 decode cost (trains two 2K LOW bundles with 300 iterations each, ~16 s each, then 3 interleaved tsnc-bench rounds)
tools/studycase3-decode-cost.sh
# existing baselines this study reuses (see docs/perf/ktx2-bc7-vs-weft.md): bc7enc -q -g -5 in.png out.dds ; weft dds-cache ; weft import --preset low
```

## 7. Caveats and what is not measured

- Reference is the 8-bit PNG fed to the encoders (`eq_src`), not the 16-bit source in `/tmp/bench_corpus_4k/<asset>/raw/nor_gl.png`; all representations share it, and the existing `ktx2-bc7-vs-weft.md` normal rows use the same 8-bit conversion.
- Only normal mip 0 was scored; mips 1..12 error is printed by `weft normal-plane` for the corpus path (`np03 ... mip1 p99`) but not collected here. No lit FLIP/SSIM, no renderer, no Godot.
- The baseline is bc7enc_rdo b943862 `-g -5` BC5 (its own encoder quality; no higher-quality BC5 flag was tried). A slower BC5 encoder could shift the f=0 baseline; the p99 and mean conclusions are relative to this encoder.
- `weft rd` (whole-material PSNR/FLIP vs BC layouts) was **not re-run**: it needs the 2K polyhaven corpus and training for each material (`tools/np03-eval.sh`), and 4 of the 6 assets here (bark_willow, cobblestone_floor_08, corrugated_iron, fabric_pattern_07) are not in `tools/corpus-manifest.tsv` at all, so `np03-eval.sh` cannot take them. Whole-material rows are existing numbers from `docs/bible/`.
- Decode times were measured while other agents were using the same GPU; plane and 1:1 rows were stable (3 runs within 0.01 ms), random-view rows were not and are excluded. The `--no-normals`/with-normals 2K bundles use 300 training iterations on purpose (decode time depends on tensor shapes, not weights; file sizes 3,715,327 / 3,715,225 B are for that quick training but the latent planes are fixed-size BC1 so the 102 B difference holds).
- NP03 encode is deterministic (existing `N-np03-det`); here encode time is 0.3 s (2048^2, 12 levels) and 1.3-1.4 s (4096^2, 13 levels) on 16 threads.
- The `weft normal-plane --png` path covers square RGB normal maps only.
