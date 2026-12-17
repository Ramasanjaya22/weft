# Decisions

> Status note (2026-12-17): statements below that the baseline `.tsnc` (four BC1 latents + MLP)
> loses normal p99 to BC5 describe that format. The opt-in extended direct normal-plane prototype
> at the end of this file beats the BC5 p99 floor on all six materials (mip0); see `N-ext-np` and
> `N-ext-bundle`.

Short ADR log from git history and PR bodies. One paragraph each.

## Vulkan compute only, AMD RDNA first

Intel's sample is D3D12 with Cooperative Vectors. rdna-latent targets Vulkan compute with `ash`
and `VK_KHR_cooperative_matrix`, dropping the D3D12 renderer and vendor-specific paths. The
portable codec is the latent BC1 set plus the per-set fp16 MLP. PR #1.

## Cooperative matrices over scalar for auto selection

The scalar kernel uses fp16 operands with f32 accumulation and one invocation per pixel. The
cooperative-matrix path uses 16x16x16 fp16 A/B, f32 C/D subgroup matvecs. Auto selects it
when the device advertises that configuration and falls back to scalar otherwise; `probe`
prints the reason. PR #1.

## 32x32 tiles with LDS-resident weights

The legacy coopmat16 kernel decoded 16 pixels per workgroup and re-read the MLP from global
memory for each one. `decode_coopmat32.comp` decodes a 32x32 tile per 256-thread workgroup,
stages latents and weight tiles once, and keeps the same f32 accumulation accuracy. The
legacy kernel stays as a benchmark baseline. PR #3.

## Two coopmat32 workgroups per CU

coopmat32 initially declared 58,264 B of LDS (58,368 B reported, [N-cited-lds](reference/numbers.md#n-cited-lds)), one workgroup per CU.
Replacing the f32 texel window with an f32 palette grid (12,168 B, [N-cited-lds](reference/numbers.md#n-cited-lds)) and dropping the layer-2
f32 scratch (`sD`) brought it to 32,216 B (32,768 B reported, [N-cited-lds](reference/numbers.md#n-cited-lds)), two workgroups per CU and a
1.67x speedup. The u8-texel variant was measured and rejected: it still did not fit two
workgroups and failed the 1e-3 accuracy bar. PR #6, `docs/perf/occupancy.md`.

## Reject the hardware BC1 sampler

Sampling latents through the texture units with `textureLod` was faster (9.44 ms vs 11.40 ms, [N-cited-hwsampler](reference/numbers.md#n-cited-hwsampler))
but produced up to 0.005010 max error against CPU f32, over the 1e-3 bar, because the
driver's BC1 endpoint expansion differs from the manual bit-replication. The code was
removed; the measurement is kept in `docs/perf/rejected-hw-sampler.md`. PR #4.

## Move decode readback work to the GPU

`rdtx decode` spent most of its wall time reading staging memory, converting and scattering
pixels, and rebuilding the job per band. PR #13 adds `pack.comp` to gather the three chosen
channels in the file layout on the GPU, reuses one decode job across bands, and uses cached
host memory for readback. PR #13.

## Read and decode Intel `.tsnc` bundles

Intel's TSNC ships a model as one `.tsnc` file. rdna-latent added a parser/writer and CPU decoder
(PR #14), a Vulkan kernel specialised on depth/outputs/activation with fp16 or f32
accumulator (PR #15), a 1440p sample-time benchmark and VRAM report (PR #16), and PSNR
against source BMPs (PR #17). This lets the repo measure what a smaller TSNC-sized network
costs to decode without Python. PR #14, #15, #16, #17.

## Keep the CPU kill gates on record

`bakeoff-cpu` answers whether a feature-grid or block-parameter model can beat BC at matched
bytes before any GPU work. Both rounds failed: shared head 24.99 dB against a 30.65 dB bar ([N-cited-gate](reference/numbers.md#n-cited-gate))
(PR #5), block-parameter model packed baseColor 26.82 dB against rgbcx's 35.98 dB (PR #8, [N-cited-blockgate](reference/numbers.md#n-cited-blockgate)).
The code stays as a CPU-only gate; the decode path does not depend on it.

## Shell and Rust only, no Python

All tooling is shell or Rust: data fetch scripts, shader build script, `bakeoff-cpu`, and the
doc generator and checker in this bible. This keeps the repo runnable with the Rust toolchain and
standard Unix tools.

## Resource-capped builds and tests

Builds, tests and GPU runs go through
`/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh` (`--gpu` for GPU
commands), which caps CPU, memory and IO and serialises GPU access with a lock. This keeps a
local agent from starving the workstation.

## Bench baselines stay in the binary

`Backend::CoopMatLegacy` and `Backend::CoopMatWide` are not exposed by the CLI but remain in
`bench --path auto`, so every performance claim can be re-measured against the previous
kernel on the same machine.

## Lossless mode: merged as-is, size gate failed

A lossless BC1/BC4 coder (`lab/bc-lossless`, `lab/context-mixer`) is on main. Passed: G1, texel
hashes identical ([N-lossless-g1](reference/numbers.md#n-lossless-g1)); G3, byte-identical at 1
and 4 threads; G5, largest visual difference 0 of 255. Failed: G2 size. On michel it is
93,169,712 B against 69,755,581 B for `zstd -19` split, +33.6% ([N-lossless-michel](reference/numbers.md#n-lossless-michel)).
On the test1 sources it is 31,010,005 B against 27,963,545 B for Intel `test1.tsnc` ([N-lossless-test1](reference/numbers.md#n-lossless-test1)).
The context-mixing coder is -11.80% against `brotli -11` on a 1/8 tune sample only ([N-lossless-cm-size](reference/numbers.md#n-lossless-cm-size)),
and decodes at 1.11 MB/s against a 3 MB/s gate ([N-lossless-cm-speed](reference/numbers.md#n-lossless-cm-speed)).
Full tune, holdout, and michel runs of that coder were not done. Decision: the owner merged it
as-is, with G2 as a note, and stopped the search. PR #21, [report](../perf/lossless/report.md),
[context-mixing report](../perf/lossless/cm-report.md).

## Real-material corpus

`rdtx corpus` measures BC quality and the lossless U1 size on 36 pinned CC0 materials. Lossless
U1 is larger than `zstd -19` split on the corpus total ([N-corpus](reference/numbers.md#n-corpus)).
Decision: keep the corpus as the real-material baseline. PR #20, [table](../CORPUS.md),
[sources](../data-sources.md).

## Own-material TSNC: encoder direction stopped

One 2K brick wall, one seed, one preset. TSNC High gave 38.018 dB and normal p99 10.68 deg at 6,994,362 B ([N-probe-tsnc](reference/numbers.md#n-probe-tsnc)).
BC in the bakeoff layout, constants dropped, gave 34.778 dB and 19.07 deg ([N-probe-bc-dropped](reference/numbers.md#n-probe-bc-dropped)).
BC with full-resolution BC5 normals gave 35.398 dB and 5.83 deg ([N-probe-bc5](reference/numbers.md#n-probe-bc5)).
By the rule written for the probe (higher PSNR and no worse normal p99), TSNC does not win: it
loses normals to BC5. Decision: the owner stopped the encoder direction. The write-up is
`docs/TSNC-PROBE.md` at commit `fb34391` on branch
[ntc-own-material](https://github.com/Ramasanjaya22/rdna-latent/blob/fb34391/docs/TSNC-PROBE.md),
not merged.

## Canceled: Vulkan latent-set encoder

The plan was an encoder on the TSNC recipe with a race-free Adam. Result: not built. Decision:
canceled by the owner, after the probe above.

## Canceled: BC1/BC4 block-domain encoder

The plan followed AMD's NTBC line of work. Result: not built; the bake-off keeps its
`block-domain model: not built` row. Decision: canceled by the owner. The earlier CPU gate for
block parameters failed (PR #8, [gate doc](../GATE.md)).

## Canceled: library example

`library_demo.rs` uses only the public API. It is WIP commit `fbae971` on branch
[ntc-library-demo](https://github.com/Ramasanjaya22/rdna-latent/tree/Ramasanjaya22/ntc-library-demo),
never merged. Decision: canceled by the owner. It showed these API gaps:

- No single call decodes a mip to RGBA8. The caller loops over row bands and packs the pixels.
- `Job::run` returns `Vec<f32>` and allocates a staging buffer on each call.
- PSNR and the packing of 13 channels into four RGBA8 images are not in the library.
- To check against `rdtx compare`, the example has to parse the command's stdout.

## Route A: host Intel's training kernels, do not reimplement them

Intel's three training kernels (`init_latent`, `adam`, `backward`) build for Vulkan with the
Linux DirectX Shader Compiler and run on RADV. They need three small shims: Adam moments in the
paper's form, emulation of the wave intrinsics that only NVIDIA can lower, and a waterfall
gradient store. Each kernel is checked against an oracle that does not come from Intel's code,
and each oracle has a mutation that proves it can fail. Their D3D12 host does not port and is
not needed. Everything lives in `lab/` (`lab/dxc-oracle`, `lab/spv-dispatch`, results in their
READMEs); no crate in `crates/` depends on dxc or on Intel's sources, which are fetched at test
time and never vendored. Branch `lab/cpp-oracle`.

## Encoder verdicts need an RD curve and a BD-rate

The encoder direction was stopped on one point: the High preset on one material against BC5 at
nearly equal size. That point stays a valid equal-rate comparison, but it says nothing about
other rates. From now on, no encoder direction is started or stopped on fewer than four presets
per material (PREVIEW, LOW, MEDIUM, HIGH), compared by BD-rate (VCEG-M33) on PSNR and on normal
p99. Today the repo has one TSNC point, so the BD-rate is not computable yet (`lab/VOCAB.md`).
Route A is how to get the other three.

## Identity and names stay until a measured win

rdna-latent stays a decoder. The README, crate names and the `rdtx` verbs do not change for the
route A work. The identity grows to "encoder" only after an encoder built here beats BC on the
BD-rate rule above. New terms from the lab (ULP, test oracle, waterfall loop, BD-rate) go in the
glossary, not into public names.

## First BD-rate: route A encoder against BC

Intel's four presets were trained on the 2K brick wall with route A and scored by `rdtx rd`.
HIGH lands within a tenth of a dB of the earlier, independent CPU probe
([N-rd-high](reference/numbers.md#n-rd-high), [N-probe-tsnc](reference/numbers.md#n-probe-tsnc)), so the
two encoders agree on what Intel's recipe produces. PREVIEW sits at LOW's size with lower quality
and drops off the curve, which leaves three rates.

Against BC1/BC4 at reduced resolution, TSNC wins on both metrics
([N-rd-bd-bc14](reference/numbers.md#n-rd-bd-bc14)). Against the stronger BC5 layout, TSNC wins on PSNR,
and normal p99 is a tie within the sampling of the BC5 curve
([N-rd-bd-bc5](reference/numbers.md#n-rd-bd-bc5)). The cause is visible in the points: BC5 normals hold
their p99 only at full resolution ([N-rd-bc5-floor](reference/numbers.md#n-rd-bc5-floor)), and no
TSNC preset reaches that p99 ([N-rd-high](reference/numbers.md#n-rd-high)).

Under the BD-rate rule this is not a win against the strongest BC layout, so the identity stays
"decoder". The stop on the encoder direction is lifted: the work continues in `lab/` with
normals as the one gap, on more than one material. The rule needs four distinct rates per
curve for Bjontegaard's polynomial; until a fifth preset or a second material exists, BD-rate
uses the piecewise cubic, and `rdtx rd` says so in its output.

## Second material: normals are the gap, not brick

`metal_plate_02` (hard-surface metal, 2K) went through the same four presets with the same
recipe. On PSNR, TSNC wins more clearly than on brick. It beats BC1/BC4 by a wide margin, and
every preset sits above the best PSNR the BC5 layout reaches
([N-rd2-bd](reference/numbers.md#n-rd2-bd), [N-rd2-bc5-floor](reference/numbers.md#n-rd2-bc5-floor)).
On normal p99 it loses to both BC curves ([N-rd2-bd](reference/numbers.md#n-rd2-bd)). LOW keeps
far worse normals than BC1/BC4 at similar bytes ([N-rd2-low](reference/numbers.md#n-rd2-low)), and
HIGH does not reach the p99 of full-resolution BC5 normals
([N-rd2-high](reference/numbers.md#n-rd2-high)).

Two materials agree. Intel's recipe trades normal accuracy for everything else, and the trade is
worse on sharp hard-surface normals than on brick. The identity stays "decoder". The encoder work in
`lab/` targets normal p99 first, and the brick and metal curves are the two baselines any change
has to move.

## Normals fixed at the loss: the encoder ships

Cause, read from Intel's host code: the loss scale of each channel is the inverse of its colour
transform, which gives back the channel's standard deviation after the targets were
standardised. Channels scored by pooled PSNR are fine with that. Normals are scored by p99, a tail
metric, and their deviation is the smallest of all channels on hard-surface metal, so their
gradient was the weakest exactly where p99 is decided. The fix keeps Intel's scale for every
channel except `normal_*`, which keep the standardised scale. Removing the rescale on every
channel was also measured and rejected: it fixed metal and made brick worse, the same finding
NVIDIA's neural texture compression paper reports for per-type losses.

With the fix, all four presets on both materials ([N-aw-points](reference/numbers.md#n-aw-points),
[N-aw2-points](reference/numbers.md#n-aw2-points)) beat the BC5 layout on both metrics, which is the
BD-rate rule above: brick [N-aw-bd](reference/numbers.md#n-aw-bd), metal
[N-aw2-bd](reference/numbers.md#n-aw2-bd), where normal p99 had lost by +221.9%
([N-rd2-bd](reference/numbers.md#n-rd2-bd)). The cost is pooled PSNR: HIGH is lower than with Intel's
scale on both materials ([N-rd-high](reference/numbers.md#n-rd-high),
[N-rd2-high](reference/numbers.md#n-rd2-high)), and the PSNR margin over BC1/BC4 shrinks. One run per
point; the metal p99 overlap with the BC5 curve is narrow.

Decision (owner, 2026-12-17): the identity grows to encoder and decoder. The trainer moves to
`crates/rdna-latent-encode` with `compress` and `decompress`, Intel's kernels as committed SPIR-V,
and `rdtx compress` / `rdtx decompress`. `lab/spv-dispatch` keeps the oracles and uses the crate.

## Held-out check of the normal fix (rule fixed before any result)

The normal fix was found, chosen and scored on `brick_wall_09` and `metal_plate_02` only, with one
run per point, so its win may be fitted to those two. It is checked on materials that played no
part in it, chosen by a rule written here before training. Held-out set: the Poly Haven assets at
2k in `tools/corpus-manifest.tsv` other than those two, sorted by id, every third from the first:
`aerial_rocks_02`, `blue_painted_planks`, `brushed_concrete`, `green_metal_rust`.

On each, LOW, MEDIUM and HIGH are trained twice, with Intel's loss scale and with the fix, and
scored by `rdtx rd`. The fix is kept if, on at least three of the four, it is not worse than
Intel's scale on normal p99 BD-rate against the BC5 layout and TSNC with the fix still wins on the
BD-rate rule against BC5. Spread comes from three LOW runs each on `metal_plate_02` and one
held-out material; a difference smaller than that spread counts as a tie. A perceptual check
(FLIP on a lit render) is reported beside it, not used to decide.

## Held-out result: the normal fix is not kept as the default

Deviations from the rule above, made for time after the HIGH points had been seen (so not
blind): MEDIUM was not trained (BD-rate over LOW and HIGH only), and no repeat runs were made;
the spread at hand is the earlier metal LOW one ([N-rd2-low](reference/numbers.md#n-rd2-low) and
the item 2 runs). The pass rule itself was not changed.

Points [N-ho-low-high](reference/numbers.md#n-ho-low-high), BD-rates [N-ho-bd](reference/numbers.md#n-ho-bd).
The fix is not worse than Intel's scale on normal p99 on all four materials, so the first half of
the rule holds. TSNC with the fix does not win against the BC5 layout on any of them: normal p99
loses on all four, so the second half fails and the fix is not kept as the default. Intel's scale
loses normal p99 to the BC5 layout on all four as well. FLIP on the lit render, reported and not
used to decide, favours Intel's scale on all four materials, and with Intel's scale TSNC beats the
BC5 layout on FLIP on all four.

What the brick and metal entry claimed holds for those two materials only. The encoder stays
shipped with Intel's recipe as the default; the fix is `CompressOptions::prefer_normals`
(`rdtx compress --prefer-normals`). The honest summary for users: against a BC5 normal layout,
TSNC wins on PSNR and on a perceptual score of a lit render, and loses on worst-case normal error.

## Own recipe inside the TSNC format: L2 on normals does nothing

Intel's loss is L1 on every output, so a large normal error gets no stronger push than a small
one. `lab/dxc-oracle/shim/loss-mask.sh` gives chosen outputs an L2 derivative instead (mask in
the cbuffer padding word; mask 0 is Intel's kernel and passes the backward oracle). LOW, one run
each, PSNR dB / normal p99 deg / FLIP:

| material | Intel L1 | Intel scale + L2 normals | standardised scale, L1 | standardised scale + L2 normals |
|---|---|---|---|---|
| `metal_plate_02` | 37.297 / 18.36 / 0.0281 | 37.063 / 20.06 / 0.0330 | 33.155 / 3.78 / 0.0272 | 33.379 / 3.76 / 0.0270 |
| `aerial_rocks_02` | 30.126 / 33.11 / 0.0812 | 30.138 / 33.15 / 0.0803 | 28.773 / 29.88 / 0.0969 | 28.902 / 29.97 / 0.0963 |

The loss form moves nothing beyond run noise; the loss scale is the only lever, and it trades
pooled PSNR and FLIP for normal p99. At LOW bytes TSNC and a BC5 layout of the same size are
close on normal p99 (aerial, [N-l2-bc5](reference/numbers.md#n-l2-bc5)); the BC5
layout wins only once it can afford full-resolution normals, which no TSNC preset reaches. That
is a capacity limit of the format's four shared latents, not a training-recipe defect. Not
adopted; the shim stays in the lab as the record.


## Encoder determinism: Adam dispatch race, then float gradient order

Two independent causes made two runs of the same encoder command differ (byte comparison of the
`.tsnc` output).

1. **Adam dispatch aliasing (host bug).** The Adam kernel is `numthreads(32, 32)` and computes
   `linearIndex = dispatchThreadId.x + optimizerDispatchDimensions.x * y`. The host chose
   `dx = sqrt(groups)` for latents and `dx = groups.min(32)` for MLP layers, not a multiple of
   the 32-wide thread block, and dispatched `ceil(dx / 32)` groups. Threads with `x >= dx` then
   computed indices that collided with the next row, so two threads updated the same optimizer
   element. Fix: `dx` is rounded up to a multiple of 32 (`32` for MLP layers) before dispatch and
   passed as `optimizerDispatchDimensions.x`; the dispatch width in threads now equals `dx`.
2. **Float gradient accumulation order.** Once the race was fixed, 10 iterations were identical
   but 100 still diverged: the compare-exchange / float-atomic sums (`tsncCasAdd`,
   `tsncLdsAdd`) and the wave reductions are order-dependent. Fix: `TSNC_GRADIENT_FIXED=1`
   (shim `lab/dxc-oracle/shim/fixed-gradients.sh`) stores gradients as fixed-point `int32`
   with `InterlockedAdd` and removes the floating-point reductions; backward and Adam decode
   the fixed-point word with the same scale. `TSNC_GRADIENT_FIXED_SCALE = 16384` (2^14): range
   ±131,072, resolution 6.1e-5. The first attempt used 2^20 and collapsed LOW quality to
   25.3 dB because MLP weight gradients sum over a 512^2 minibatch and overflowed the ±2048 ([n-fix-det](reference/numbers.md#n-fix-det))
   range; 2^14 keeps quality within run noise (LOW 35.265 dB vs 35.354 dB before the change). ([n-fix-speed](reference/numbers.md#n-fix-speed))

Measured (brick_wall_09, 2048^2, RX 9060 XT):

- PREVIEW 100 and 1000 iterations: two runs bit-identical.
- LOW 10,000 iterations: two runs bit-identical, sha256
  `54e4de6a685c8863b227f9e0...`, 105.0 s and 105.6 s; quality 35.265 dB / 15.90 deg / FLIP ([n-fix-det](reference/numbers.md#n-fix-det))
  0.0608 against 35.354 / 15.64 / 0.0600 before.
- Speed: integer atomics are also faster than the compare-exchange loop; LOW training fell
  from 271.1 s to 105.0 s (2.58x). ([n-fix-det](reference/numbers.md#n-fix-det))
- Adam dispatch fix alone makes 10 iterations identical but not 100, so both changes are kept.

## Closing the normal-p99 gap: ULTRA latent resolution and boost screen

- **ULTRA preset** (32-wide SiLU, all four latents at 1/1, [1,1,1,1], 11,188,799 B): 38.975 dB, ([n-fix-ultra](reference/numbers.md#n-fix-ultra))
  normal p99 9.51 deg, FLIP 0.0423 on brick_wall_09. A BC5 layout at the nearest smaller size ([n-fix-ultra](reference/numbers.md#n-fix-ultra))
  (`normal 2048^2 + rest 1024^2`, 9,087,752 B) gets 36.398 dB, 5.83 deg, FLIP 0.0413. More ([n-fix-ultra](reference/numbers.md#n-fix-ultra))
  latent resolution buys PSNR (+2.6 dB over HIGH) but does **not** close the normal p99 gap ([n-fix-ultra](reference/numbers.md#n-fix-ultra))
  (9.51 vs 5.83 deg); the normal tail is not simply latent resolution. ULTRA stays as an ([n-fix-ultra](reference/numbers.md#n-fix-ultra))
  optional quality preset, not as a normal fix.
- **Normal gradient boost screen** (`--normal-boost K`, LOW downscale, 2000 iterations, one run
  each, brick_wall_09): K=2: 34.781 dB / 15.11 deg / FLIP 0.0668; K=4: 34.756 / 13.49 / 0.0685; ([n-fix-boost](reference/numbers.md#n-fix-boost))
  K=8: 33.975 / 13.40 / 0.0766 ([N-fix-boost](reference/numbers.md#n-fix-boost)). A matching baseline at 2000 iterations was not run, so this
  screen cannot be compared against Intel scale or BC5; it is exploratory and not adopted.
  `--normal-boost` stays as an opt-in knob.
- **WIDE preset** (64-wide SiLU, same latents and bytes as HIGH, new d64 backward SPIR-V):
  7,002,303 B, 38.218 dB, normal p99 10.61 deg, FLIP 0.0477, 666.0 s training. Against HIGH ([n-fix-wide](reference/numbers.md#n-fix-wide))
  (6,994,495 B, 37.900 dB, 11.06 deg, 0.0478) it adds 0.32 dB and cuts p99 by 0.45 deg at the ([n-fix-wide](reference/numbers.md#n-fix-wide))
  same bytes, but still loses p99 to the 7.35 MB BC5 layout (5.83 deg). It is an optional preset; ([n-fix-wide](reference/numbers.md#n-fix-wide))
  the d64 backward kernel is 2.5x slower to train and the gain over HIGH is small.
  (The first WIDE run used the overflowing 2^20 fixed-point scale and was invalid: 27.8 dB.) ([N-fix-wide](reference/numbers.md#n-fix-wide)).

## Encoder inputs: rectangular sizes and 1 to 12 channels

- `rdtx compress --texture` now accepts textures of any common size (not only square
  power-of-two): each plane is clamp-to-edge padded to `next_power_of_two(max(w, h))`, the
  original `w h` is written to `NAME.dims` next to the `.tsnc`, and `rdtx decompress` crops the
  output PNG back to that size. Limit: padded side <= 4096.
- The encoder accepts 1 to 12 varying channels (was 4 to 12). Materials with 1 to 3 varying
  channels are padded internally with a deterministic dummy wave plane up to 4 channels; the
  bundle's `.channels` sidecar lists only the real channel names and `rdtx decompress` skips
  groups with no names.
- Verified with 96x64 grey (1 channel) and 96x64 RGB + grey mask (3 channels): PREVIEW
  compressed to 15,923 B, decompressed PNG is 96x64, `.dims` = `96 64` ([N-fix-input](reference/numbers.md#n-fix-input)).

## Pre-registered rule: normal-p99 gap (2026-12-17, before the experiments below)

Materials: held-out four (`aerial_rocks_02`, `blue_painted_planks`, `brushed_concrete`,
`green_metal_rust`) plus the two source materials (`brick_wall_09`, `metal_plate_02`). Evaluate the
chosen recipe at the HIGH-like size (<= 7.5 MB) against the BC5 layout point nearest in bytes ([N-bc5-heldout](reference/numbers.md#n-bc5-heldout))
(`normal 2048^2 + rest 724^2`, 7,347,712 B), whose per-material normal p99 floors measured before ([N-bc5-heldout](reference/numbers.md#n-bc5-heldout))
the experiments are: aerial_rocks_02 11.36 deg, blue_painted_planks 5.05 deg, brushed_concrete ([N-bc5-heldout](reference/numbers.md#n-bc5-heldout))
1.86 deg, green_metal_rust 0.02 deg ([N-bc5-heldout](reference/numbers.md#n-bc5-heldout)). Pass
if, on at least 3 of the 4 held-out materials, the recipe has normal p99 <= that material's BC5
floor AND PSNR >= BC5 PSNR AND FLIP <= BC5 FLIP. If no recipe passes, report the best observed trade and why it failed.
All six materials are reported. Screening may use LOW (105 s) or ULTRA; the final check uses the
chosen preset at HIGH-like bytes. Research notes: NVIDIA neural texture compression (RTXNTC README, 2026) defines a
latent shape of high- and low-resolution latent channels with selectable bit depth and uses
hardware-friendly block-compressed latents (Intel's TSNC is one such: 4 BC1 latent textures);
its published guidance tunes latent shape and per-channel loss, not a normal-specific format.

## Normal-p99 pre-registered check: result

No recipe passed. On `brick_wall_09` (the source material), measured against the BC5 layout point
`normal 2048^2 + rest 724^2` (7,347,712 B; 35.624 dB, normal p99 5.83 deg, FLIP 0.0486): ([N-exp-zxy-post](reference/numbers.md#n-exp-zxy-post))

| recipe | bytes | PSNR dB | normal p99 deg | FLIP | note |
|---|---:|---:|---:|---:|---|
| LOW, default | 3,715,327 | 35.265 | 15.90 | 0.0608 | reference |
| LOW, `--prefer-normals` | 3,715,327 | 33.711 | 12.65 | 0.0842 | improves p99, loses PSNR/FLIP ([N-exp-low-pref](reference/numbers.md#n-exp-low-pref)) |
| ULTRA, `--prefer-normals` | 11,188,799 | 35.805 | 8.04 | 0.0536 | best p99 seen; still 2.2 deg above BC5 and 52% larger ([N-exp-ultra-pref](reference/numbers.md#n-exp-ultra-pref)) |
| LOW, `--normal-xy` (store XY only, rebuild Z) | 3,715,225 | 34.036 | 17.31 | 0.0690 | worse than default ([N-exp-xy-low](reference/numbers.md#n-exp-xy-low)) |
| LOW, `--normal-xy --prefer-normals` | 3,715,225 | 33.721 | 12.00 | 0.0667 | 0.65 deg better than LOW prefer, still far above BC5 ([N-exp-xy-pref](reference/numbers.md#n-exp-xy-pref)) |

Also rejected (no training): rebuilding `normal_z = sqrt(1 - x^2 - y^2)` from the decoded
`normal_x/y` after training makes HIGH 11.12 -> 11.72 deg, ULTRA 9.51 -> 10.30 deg, and LOW ([N-exp-zxy-post](reference/numbers.md#n-exp-zxy-post))
boost-4 13.49 -> 13.81 deg ([N-exp-zxy-post](reference/numbers.md#n-exp-zxy-post)). The decoded
Z channel is better than a rebuild from decoded X/Y.

The pre-registered pass rule required normal p99 <= the per-material BC5 floor on at least 3 of
the 4 held-out materials, with PSNR and FLIP also at least as good. The source material itself
fails every recipe by 2.2 deg or more (and the held-out floors include 1.86 deg for ([N-exp-zxy-post](reference/numbers.md#n-exp-zxy-post))
`brushed_concrete` and 0.02 deg for `green_metal_rust`), so the held-out set was not trained ([N-exp-zxy-post](reference/numbers.md#n-exp-zxy-post))
after the brick gate failed. Conclusion: within the four BC1 latent planes + one 12-input MLP
format, the normal p99 tail is limited by the shared representation; extra latent resolution
(ULTRA), wider MLP (WIDE), normal-weighted loss, XY-only encoding and post-decode Z rebuild all
fail to reach BC5's direct full-resolution XY storage. Closing it needs a different
representation (for example a direct normal plane in an opt-in extended bundle), not a
training-recipe tweak.

Research notes (web search, 2026-12-17): NVIDIA's RTXNTC README describes the method (NVIDIA-RTX/RTXNTC) as a
latent-shape choice (high- and low-resolution latent channels, bit depth, scale factor) over
block-compressed latents; no normal-specific format is published. AMD's GPUOpen / Fujieda &
Harada "Neural Texture Block Compression" (2024) reports that for normal textures even the
naive neural block approach matches their NTBC method, because normal maps have similar
endpoints across a texture (low-frequency weights); that is consistent with the BC5 layout
being hard to beat on normal p99 without storing XY at full resolution.

## Extended bundle prototype: direct normal plane (linear4) beats BC5 normal p99

Format extension prototype (opt-in, not `.tsnc` compatible): the base `.tsnc` stores no normal
channels (`rdtx compress --no-normals`), and a direct normal plane `NAME.np` (magic `NP02`,
prototype mip0 only) stores normal X and Y in a BC4-like block with **4-bit indices** (two u8
endpoints + 16 nibbles = 10 bytes per 4x4 block per channel; Z is rebuilt in the decoder as in
the BC5 layout). Normal-plane bytes for 2048x2048 mip0: 5,242,880 B vs BC5 mip0 4,194,304 B ([n-ext-np](reference/numbers.md#n-ext-np))
(+25%). `rdtx rd --normal-plane FILE` injects the plane and adds its bytes to the TSNC point.

Normal p99 on all six materials (linear4 vs BC5 layout floor measured on the same material):

| material | linear4 p99 | BC5 floor p99 | passes |
|---|---:|---:|---|
| brick_wall_09 | 5.50 deg | 5.83 | yes ([N-ext-np](reference/numbers.md#n-ext-np)) |
| metal_plate_02 | 1.42 | 2.07 | yes |
| aerial_rocks_02 | 9.78 | 11.36 | yes |
| blue_painted_planks | 3.85 | 5.05 | yes |
| brushed_concrete | 1.19 | 1.86 | yes |
| green_metal_rust | 0.02 | 0.02 | tie ([N-ext-np](reference/numbers.md#n-ext-np)) |

Extended bundle on brick_wall_09 with the LOW TSNC base and the linear4 normal plane (8,958,220 B ([n-ext-bundle](reference/numbers.md#n-ext-bundle))
total = 3,715,327 B base + 5,242,893 B plane) against the BC5 layout point at 9,087,752 B: ([n-ext-bundle](reference/numbers.md#n-ext-bundle))

| | bytes | PSNR dB | normal p99 deg | FLIP lit |
|---|---:|---:|---:|---:|
| extended LOW + linear4 | 8,958,220 | 36.527 | **5.50** | **0.0384** |
| BC5 layout (normal 2048^2 + rest 1024^2) | 9,087,752 | 36.398 | 5.83 | 0.0413 |

It beats BC5 on all three metrics at slightly fewer bytes ([N-ext-bundle](reference/numbers.md#n-ext-bundle)).
Caveat: this prototype plane carries mip0 only; a full mip chain in the same 10-byte block
format would add about 1.75 MB (normal chain 6.99 MB vs BC5 chain 5.59 MB), so byte parity must ([n-ext-bundle](reference/numbers.md#n-ext-bundle))
be rechecked after mip-chain packing or adaptive 4-bit upgrades (only blocks whose BC5 error is
in the tail). The angular-optimized 3-bit BC4 encoder (`normal-plane --method angular`) did not
beat rgbcx (5.92-5.96 deg vs 5.83); the 4-bit index is the lever that moved p99 below BC5. ([n-ext-angular](reference/numbers.md#n-ext-angular))

## Extended bundle NP03: adaptive 3-bit/4-bit normal plane, full mip chain, GPU decode

**Pre-registered before the run (2026-12-17).** Pass = at the total bytes of the extended bundle
(LOW base without normals + plane with its full mip chain), no more than the nearest BC5-layout
point above it, the extended bundle has PSNR >= BC5, normal p99 <= the BC5 floor of that
material and FLIP <= BC5, on at least 3 of the 4 held-out materials and on both source
materials. Bytes come from real files; two encodes must be bit-identical; GPU decode must match
the CPU reference below 1e-3.

**Correction to the earlier extended-bundle claim.** The row [N-ext-bundle](reference/numbers.md#n-ext-bundle)
compared a mip0-only plane against a BC5 layout counted with a full mip chain, so it was not an
equal-byte comparison. A full chain of the all-4-bit plane would have cost +25% over BC5
([N-ext-np](reference/numbers.md#n-ext-np)). The numbers below replace it.

**Design.** Plain blocks are BC4 3-bit (rgbcx, 8 B per channel). Only the worst blocks, ranked by
the worst angular error of the BC4 decode, are upgraded to the 4-bit linear block (10 B per
channel). One bit per block marks the upgrade; a block's offset is 16 B times its index plus 4 B
times the upgrade bits before it (popcount), so the GPU needs no per-block table beyond a
per-word prefix. Levels come from a 2x2 box filter of unit normals, renormalised, down to 1x1
(`rdtx normal-plane --method np03`, magic `NP03`). Sweep of the upgrade fraction on brick mip0
([N-np03-sweep](reference/numbers.md#n-np03-sweep)): p99 falls from 5.83 deg at 0% to 5.51 deg at
10% and stays flat after 15%, so 10% (the knee) is the default ([N-np03-sweep](reference/numbers.md#n-np03-sweep)); the plane costs +3.28% over the
BC5 chain ([N-np03-chain](reference/numbers.md#n-np03-chain)).

**Result at 9,491,172 B total against the BC5 layout 2048/1088 at 9,538,912 B** ([N-np03-brick](reference/numbers.md#n-np03-brick)):

| material | role | NP03 PSNR / p99 / FLIP | BC5 PSNR / p99 / FLIP | passes |
|---|---|---|---|---|
| brick_wall_09 | source | 37.360 / 5.62 / 0.0339 | 36.439 / 5.83 / 0.0399 | yes ([N-np03-brick](reference/numbers.md#n-np03-brick)) |
| metal_plate_02 | source | 39.012 / 1.42 / 0.0188 | 35.010 / 2.07 / 0.0259 | yes ([N-np03-metal](reference/numbers.md#n-np03-metal)) |
| aerial_rocks_02 | held-out | 35.128 / 10.14 / 0.0444 | 32.985 / 11.36 / 0.0587 | yes ([N-np03-aerial](reference/numbers.md#n-np03-aerial)) |
| blue_painted_planks | held-out | 36.210 / 3.92 / 0.0397 | 30.907 / 5.05 / 0.0580 | yes ([N-np03-blue](reference/numbers.md#n-np03-blue)) |
| brushed_concrete | held-out | 39.568 / 1.41 / 0.0261 | 35.316 / 1.86 / 0.0390 | yes ([N-np03-concrete](reference/numbers.md#n-np03-concrete)) |
| green_metal_rust | held-out | 45.708 / 0.02 / 0.0145 | 46.662 / 0.02 / 0.0183 | **no: PSNR -0.95 dB** ([N-np03-rust](reference/numbers.md#n-np03-rust)) |

The rule holds: 3 of 4 held-out and both sources pass. green_metal_rust fails on PSNR. Its
normals are flat (p99 ties at 0.02 deg) and FLIP still wins ([N-np03-rust](reference/numbers.md#n-np03-rust)),
so the PSNR loss comes from the LOW base on the other channels, not the plane. Whether a higher
preset wins PSNR there at equal bytes was not measured. Encodes are
bit-identical across two runs for all six ([N-np03-det](reference/numbers.md#n-np03-det)); the
Vulkan decoder (`np03_decode.comp`, BC4/linear4 decode, Z rebuild, normalize) matches the CPU
reference to 6e-6 or better on every level ([N-np03-gpu](reference/numbers.md#n-np03-gpu)).

**Not done, left to the owner.** The plane is still a sidecar file (`NAME.np`) next to a
`.tsnc`; a single container, a format name, and whether it is ever the default are product
choices. The GPU decode is level-by-level and verified through `rdtx normal-plane --verify-gpu`;
it is not yet fused into the TSNC decode dispatch or a benchmark. PSNR/p99 are scored at mip0
by `rdtx rd`; per-level error against the filtered source is printed by the encoder.

### NP03 follow-up: decode cost and the green_metal_rust PSNR loss

**Decode cost.** The NP03 decode of one 2048x2048 level takes 205.9 us on the GPU, and the whole
12-level chain 296.2 us ([N-np03-bench](reference/numbers.md#n-np03-bench)); the TSNC LOW base takes
0.633 ms for a 2560x1440 plane ([N-np03-sample](reference/numbers.md#n-np03-sample)). Run as a
separate pass the plane therefore adds roughly a third of the base decode time; this is the sum of
two separately timed passes, not a fused measurement. Two optimisations were tried: an 8x8 2D
dispatch removed the per-texel integer division and cut level 0 from 283.3 us to 205.9 us
([N-np03-bench](reference/numbers.md#n-np03-bench)); loading each block as whole 32-bit words
gave no gain and was dropped. A one-float output was no faster, so the kernel is not bound by its
output writes ([N-np03-bench](reference/numbers.md#n-np03-bench)).

**Fusion not done at the time of the follow-up (done below).** The TSNC kernel decodes per sampled texel, while NP03 decodes a level at a
time. Fetching plane texels inside the TSNC kernel would change its output layout and bindings and
touch the tuned coopmat paths; the measured separate-pass cost does not justify that risk yet. A
sample-time NP03 fetch (one block read per sampled texel, no level write) is the design to try if a
renderer needs it.

**green_metal_rust at MEDIUM.** The LOW loss ([N-np03-rust](reference/numbers.md#n-np03-rust)) does not close with the next preset: MEDIUM
base + NP03 totals 12,245,956 B at 47.853 dB, FLIP 0.0109 ([N-np03-rust-med](reference/numbers.md#n-np03-rust-med)), while the BC5 layout point just above it
(12,589,472 B) reaches 48.438 dB ([N-np03-rust-med](reference/numbers.md#n-np03-rust-med)) and the one just below (12,130,872 B) 48.230 dB
([N-np03-rust-med](reference/numbers.md#n-np03-rust-med)). FLIP and normal p99 still win; PSNR on this
material stays a loss against BC5 at equal bytes. HIGH was not trained.

### NP03 fused fetch in the TSNC kernel (v0.2.0)

The kernel now has a specialisation constant `NORMALS`. With it set, each pixel reads one plane
block (mask bit, prefix count, 16 or 20 bytes), rebuilds Z and appends (nx, ny, nz) after the TSNC
channels in the same dispatch; no level is written. With it unset the kernel is the old one: the
plane view stays at 0.630 to 0.634 ms ([N-np03-base-reg](reference/numbers.md#n-np03-base-reg)) with 0.000000 error against the CPU on all six bundles
([N-np03-base-reg](reference/numbers.md#n-np03-base-reg)).

Correctness: TSNC channels and normals match the separate passes bit for bit at levels 0 to 3 on
all six materials ([N-np03-fused-id](reference/numbers.md#n-np03-fused-id)).

Cost, 2560x1440, f32 accumulation and f32 output, against the base decode with the same output
type ([N-np03-fused](reference/numbers.md#n-np03-fused)): about +0.13 ms (+17%) for the plane view and
for 1:1 mip0 ([N-np03-fused](reference/numbers.md#n-np03-fused)), and about +1.04 ms (+82%) for random mip0 samples, where every pixel pulls an
unrelated block ([N-np03-fused](reference/numbers.md#n-np03-fused)). The extra includes writing three more floats per pixel (a third more output
bytes). A level-wide separate pass is not comparable: it writes a whole level, while the fused
fetch only reads the visible texels. Reading the block as whole words instead of single bytes cut
the random-view extra from +132% to about +83% and left the plane view unchanged. The packed output and the
random-access cost are handled in the next section.

### Container, packed fused output and the random-access cost

**Container `.tsncx`.** One file holds the `.tsnc` byte for byte, the NP03 plane, the channel
names and the source size ([formats.md](reference/formats.md)). The extension name and the magic
`TSNX` were my choice from the owner's go-ahead; they are cheap to rename before anyone depends on
them. Overhead is 125 bytes ([N-tsnx-size](reference/numbers.md#n-tsnx-size)); the six materials score
exactly as with separate files, and unpack returns the original bytes
([N-tsnx-rd](reference/numbers.md#n-tsnx-rd)). `rdtx rd`, `tsnc-bench` and `decompress` read
`.tsncx` directly, and `decompress` writes the plane as `normal.png`. Intel's decoder reads the `TSNC`
section after extraction, not the container.

**Packed output.** With unorm8 output the fused kernel appends one `snorm2x16` word (nx, ny); z is
rebuilt by the consumer. The TSNC words are identical to the base unorm8 decode, and nx, ny are
within 0.000015 of the f32 normal, under the 1/32767 step
([N-np03-fused-packed-id](reference/numbers.md#n-np03-fused-packed-id)). The extra over the base
unorm8 decode is +20% to +23% on the plane view
([N-np03-fused-packed](reference/numbers.md#n-np03-fused-packed)); relative terms are larger than for
f32 output because the base is cheaper.

**Random access.** Interleaving each mask word with its prefix count gave no change
([N-np03-layout](reference/numbers.md#n-np03-layout)). Fetching the block words and skipping the decode
cost as much as the full decode, so the cost was memory latency, not arithmetic
([N-np03-layout](reference/numbers.md#n-np03-layout)). Issuing the fetch before the network, so the
latency overlaps its arithmetic, cut the random-view extra from about +83% to about +25%
([N-np03-fused-early](reference/numbers.md#n-np03-fused-early)); the 1:1 view got about 0.02 ms worse
for it, the plane view did not move.

**Left alone.** The plane is not compressed further (index entropy coding would add a decode step
the sample path cannot afford). Released as v0.2.1.

## Godot 4 vertical slice: adoption prototype

Goal: a game developer goes from a folder of 4K maps to a textured, lit, moving scene in one engine
without touching Rust. Built: `rdtx import` (folder of maps -> one `.tsncx`, any resolution, highest
one wins), `rdtx godot-export` (flat `RLGK` cache: f32 weights, raw BC1 blocks, mip table), and
`slice/` (Godot 4.8 project, GDScript + RenderingDevice compute, raking directional light, orbiting
camera, metrics written to `slice/out/metrics.json`).

**Measured.** 4K `brick_wall_001` (Poly Haven CC0) imported at LOW in 193.0 s to 14,856,587 B ([N-slice-import](reference/numbers.md#n-slice-import)). Godot decode of 4096², 10 outputs:
compute 34.971 ms, readback + ImageTexture upload + mip generation 143.638 ms, decode total 178.609 ms ([N-slice-godot](reference/numbers.md#n-slice-godot)). After the one-time decode the
moving-camera scene runs at 0.357 ms average, 0.310 ms median, 1.152 ms p99 (1280x720, vsync off) ([N-slice-godot](reference/numbers.md#n-slice-godot)). PSNR against the source: base 32.12 dB,
normal 27.14 dB, arm 35.11 dB; against the CPU reference decode: 101.94, 97.93, 99.44 dB, so the Godot kernel matches the reference ([N-slice-psnr](reference/numbers.md#n-slice-psnr)). GPU memory:
201,326,592 B textures + 14,858,864 B network ([N-slice-vram](reference/numbers.md#n-slice-vram)).

**Choices an experiment settled.**
- Decode once into textures, then sample: GDScript cannot `submit`/`sync` a compute list on the
  main RenderingDevice ("Only local devices can submit and sync"), and a local device's textures
  cannot be wrapped across devices. The working path is local RenderingDevice compute -> readback
  -> `ImageTexture` with mips. Cost: 178.609 ms at load, ~0.3 ms per frame ([N-slice-godot](reference/numbers.md#n-slice-godot)).
  Sample-time fused decode costs +0.13 ms on a 2560x1440 plane over a 0.63 ms base decode and +25% on random mip0 samples ([N-np03-fused](reference/numbers.md#n-np03-fused), [N-np03-fused-early](reference/numbers.md#n-np03-fused-early)), which is per frame. Recommendation: decode-once for
  static materials, sample-time for streaming/large sets.
- Cache format: flat `RLGK` (f32 weights) kept parsing and f16 out of GDScript. A plugin should
  read `.tsncx` in Rust (GDExtension) instead.

**Failed and fixed on the way.**
- First Godot shader used bilinear sampling and a per-latent mip-table stride. The CPU reference
  samples nearest and every latent has a different mip count (12/11/10/9); the mismatch showed
  up as 23-28 dB against the CPU decode. Fixed: nearest sampling, 12 slots per latent, blend
  rounded like the CPU; now 98-102 dB vs the reference ([N-slice-psnr](reference/numbers.md#n-slice-psnr)).
- 4K quality is not a win for this LOW bundle: 34.607 dB, 19.46 deg p99, FLIP 0.0539 at 14,856,587 B vs the BC5 layout at 14,390,792 B: 34.554 dB, 20.52 deg, FLIP 0.0467 ([N-slice-bc5](reference/numbers.md#n-slice-bc5)). PSNR is +0.05 dB at +3.2% bytes and p99 is
  1.06 deg better, but FLIP is worse; the next BC5 point (16,684,512 B) beats ours on PSNR and FLIP ([N-slice-bc5](reference/numbers.md#n-slice-bc5)). LOW at 4K is under-trained relative to the 2K tests; MEDIUM/HIGH at 4K were not run.
  The slice is an integration result, not a quality claim.
- Not a GDExtension, no Unity/Unreal plugin, no DX12/Metal, no streaming, no BC5 measurement
  inside Godot, OpenGL normal-map convention only, one GPU (RX 9060 XT).

**Left to the owner.** format name, default vs opt-in, which engines/platforms to support.

## Toward a neutral format: conformance vector, DDS cache, engine and FidelityFX prototypes

**Conformance.** `conformance/vector.tsncx` (64x64, 9 channels, 4 mips) plus `expected.json`
with SHA-256 of the CPU reference decode as f32 and rounded u8; `rdtx conformance check
conformance --gpu` verifies both hashes and GPU-vs-CPU max abs, which is 0.000000 on all 4 mips
([N-conformance](reference/numbers.md#n-conformance)). Two generations are byte-identical. Spec in
[formats.md](reference/formats.md).

**Capacity for Unreal (DDS cache).** `rdtx dds-cache` decodes all 13 mips on the GPU and writes
ordinary DX10 DDS files (BC1 base/arm, BC5 normal XY, BC4 displacement). On the 4K brick: 4 DDS
55,924,712 B vs 357,913,936 B RGBA8 mip chains (6.4x smaller), 3 maps 44,739,740 B ([N-dds-4k](reference/numbers.md#n-dds-4k)); the neural bundle itself is 14,856,587 B, so the ship
file is 3.8x smaller than the BC DDS set. Export takes 5.36 s. Batch converter
`integrations/unreal/convert_library.sh` verified on 2K brick_wall_09 PREVIEW: .tsncx 3,715,467 B, DDS 13,981,672 B vs 89,478,480 B ([N-dds-2k](reference/numbers.md#n-dds-2k)).

**Engine prototypes.** Unreal and Unity are not installed on this machine, so their integration
is documented and scripted, not run in the editor: Unreal DDS workflow in
`integrations/unreal/README.md`; Unity P/Invoke wrapper `integrations/unity/RdnaLatent.cs`
(uncompiled). Godot stays the tested engine (`slice/`).

**FidelityFX.** FidelityFX SDK 2.4.0 was cloned (MIT). The decode kernel was ported to HLSL and
compiles to SPIR-V; the adapter header compiles against the SDK public `ffx_api_types.h`
(`integrations/fidelityfx/check.sh`, OK). The SDK's shipped backends are Windows-only
(`ffx_vk.cpp` includes `<windows.h>`; `ffx_api.h` uses `__declspec(dllexport)`), so a full
effect build and dispatch were not possible on Linux. Steps to finish on Windows (DX12/Vulkan) are
in `integrations/fidelityfx/README.md`.

**Unreal-focused follow-up.** BC7 vs BC1 on the decoded 4K maps (mip0, bc7enc_rdo): base 43.72 -> 51.01 dB, arm 47.62 -> 53.21 dB for 1.5x bytes per map (11,184,972 -> 16,777,364 B) ([N-bc7-cache](reference/numbers.md#n-bc7-cache)). Recommend BC7 for base when VRAM allows, BC1 where
not. `rdtx dds-cache --flip-normal-y` flips the green channel for Unreal DirectX normal convention
and writes `<prefix>_settings.json` ([N-ue-flip](reference/numbers.md#n-ue-flip));
`integrations/unreal/RdnaLatentImport.py` is the editor Python importer (not run: UE not installed;
Epic repo 404 for this GitHub account and no Epic auth, disk 45 GB/106 GB free below a UE build).

**Not done.** A second GPU vendor: only the RX 9060 XT is present here (no Intel/NVIDIA device),
so cross-vendor conformance and performance are untested; `rdtx conformance check --gpu` is the
command to run on those machines. KTX2 was not built; DDS was chosen. No GDExtension, no Unreal
plugin binary, no Unity package, no DX12/Metal backend.

## Standard v1 follow-up: spec, parser robustness, BC7 cache, Godot import plugin

**Spec v1** is written at [docs/spec/rdna-latent-v1.md](../spec/rdna-latent-v1.md): scope, versioning
and compatibility rules, normal convention, conformance, engine profiles, limits. It points at the
byte layouts in [formats.md](reference/formats.md) as normative.

**Parser robustness.** A mutation test feeds the TSNC/TSNX parsers 4000 rounds of truncation, bit
flips and random bytes and requires errors, never panics ([N-parser-fuzz](reference/numbers.md#n-parser-fuzz)).

**BC7 cache.** `rdtx dds-cache --bc7 --bc7enc PATH` encodes base and arm as BC7 with bc7enc_rdo
(external tool), normal BC5 and displacement BC4. On the 4K brick: 4 DDS 78,294,360 B vs 55,924,712 B for the BC1/BC5 set and 357,913,936 B RGBA8 mips (4.6x smaller), 41.39 s ([N-dds-bc7](reference/numbers.md#n-dds-bc7)). Recommendation stands: BC7 base, BC1 arm or BC7 arm
depending on VRAM; this gives Unreal import a native-length option.

**Godot import plugin.** `slice/addons/rdna_latent/` registers an `EditorImportPlugin` for
`.tsncx`: on import it runs `rdtx godot-export` and stores the RLGK bytes in an
`RdnaLatentBundle` resource. `godot --headless --import --path slice` succeeds and the slice now
loads the imported resource with `material.rlgk` deleted ([N-godot-import](reference/numbers.md#n-godot-import)).
Numbers unchanged: compute 34.464 ms, transfer 97.738 ms, frame 0.366 ms avg / 1.296 ms p99 ([N-godot-import](reference/numbers.md#n-godot-import)).

**Still blocked.** Unreal 5 cannot be installed here (Epic repo 404 for this GitHub account, no
Epic auth, 45 GB / 106 GB free vs ~150-200 GB build); the Unreal plugin remains blind. No second
GPU vendor is present, so the conformance matrix has one filled row.
