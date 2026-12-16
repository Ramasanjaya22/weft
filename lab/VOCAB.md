# Vocabulary that changed something (2026-12-16)

Each term is here because it named a check this repo was missing, and the check was run. Words
that produced no experiment are listed last, so nobody mistakes them for done work.

Labels: **measured** (ran here), **inferred** (follows from a measurement), **guess**.

## Terms with an experiment

| term | primary source | gap in the repo before | experiment | result | recommendation |
|---|---|---|---|---|---|
| ULP | Goldberg 1991, <https://dl.acm.org/doi/10.1145/103162.103163> | 0 hits in docs or crates | Adam GPU vs CPU per element per step (`lab/spv-dispatch`) | measured: Intel kernel off by 691 ULP on v, paper form by 3. Measured too: past one binade the count stops meaning anything (3558 ULP at 1000 steps is 50 eps absolute) | Use ULP inside one binade and absolute eps outside it. State the bar before the run. |
| test oracle | Barr et al. 2015, <https://doi.org/10.1109/TSE.2014.2372785> | 0 hits; tests compared against our own decoder | CPU reference written from the paper next to one written from the ISA | measured: the ISA-derived model agrees with the GPU to 0 ULP, including the cancellation. A reference copied from the code under test would have passed the defect. | Every lab check names its oracle, and the oracle never comes from the code it judges. |
| catastrophic cancellation | Goldberg 1991, section 1.4 | none | ISA dump of `adam`; paper-form shim | measured: ACO lowers `lerp` as `g + b*(m - g)`; paper form drops v error from 691 to 3 ULP for 112 bytes of SPIR-V | Ship route A with `adam-paper-form.sh`. Training impact: not measured. |
| float atomic add (`VK_EXT_shader_atomic_float`) | <https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_shader_atomic_float.html> | 0 hits outside `docs/archive` | `spv-dispatch accumulate`: 16,777,216 adds into 16 / 1024 / 65536 slots | measured: supported on RADV. In VRAM, native wins only at 16 slots (84 vs 255 ms) and loses at 1024 (16.6 vs 8.1) and 65536 (9.5 vs 2.2). In host memory it is 100-400x slower. Neither path is deterministic. | Keep Intel's compare-exchange loop. Allocate gradient buffers device-local. |
| BD-rate | Bjontegaard, VCEG-M33, <https://www.itu.int/wftp3/av-arch/video-site/0104_Aus/VCEG-M33.doc> | 0 hits; glossary had "RD curve" but no curve exists | compute BD-rate from every encoder point in the repo | measured: **not computable**. One TSNC point exists (High preset, brick_wall_09); BD-rate needs four per curve. That point sits near equal rate with BC5 (6,994,362 vs 6,980,552 B), so the single-point verdict holds *at that rate*. At other rates it is unknown. | Measure PREVIEW/LOW/MEDIUM/HIGH before any encoder verdict. Route A is how to get them. |
| determinism hash | (practice, no primary source) | used ad hoc | FNV-1a over every result buffer, two runs | measured: `init_latent` and `adam` byte-identical across runs; `accumulate` is not (5-7 distinct results in 7 runs) | Keep the hash in every dispatcher mode. Any training step that uses atomics is non-deterministic by construction. |
| straight-through estimator | Bengio et al. 2013, <https://arxiv.org/abs/1308.3432> | 0 hits; nobody had read Intel's latent backward | finite-difference oracle on `backward`, latent conservation law | measured: Intel passes gradients straight through the quantizer **and** the sigmoid (no sigmoid derivative); GPU matches that rule to 1e-7 | Keep as Intel wrote it for parity; whether adding the sigmoid derivative trains better is an open experiment. |
| waterfall loop | building block `readfirstlane` in AMD GPUOpen, "AMD GCN Assembly: Cross-Lane Operations", <https://gpuopen.com/learn/amd-gcn-assembly-cross-lane-operations/>; the name "waterfall" is not on that page (unverified) | none | three gradient stores in `backward`, same oracle, timed | measured: waterfall 13-17 ms, Intel's grouping on the shim 55-78 ms, per-lane CAS 214-218 ms (262,144 samples); all three pass | Route A uses the waterfall store. |
| mutation test | DeMillo, Lipton, Sayward 1978, <https://doi.org/10.1109/C-M.1978.218136> | 0 hits | `SPV_MUTATE=1`: GPU gets a loss scale 1% off | measured: every row of every variant fails (1.7e-3 to 5.0e-3 against a 3e-4 bar) | Every oracle in `lab/` ships with a mutation that proves it can fail. |

## Terms recorded, no experiment yet

| term | primary source | where Intel uses it | why not run yet |
|---|---|---|---|
| loss scaling | Micikevicius et al. 2018, <https://arxiv.org/abs/1710.03740> | `tsnc_optimizer.hlsl:31` (`lossScales[3]`) | Backward runs now. In Intel's kernel the scales weight the L1 sign per channel (the mutation test above used it). Whether they act as mixed-precision loss scaling is a training-loop question. |
| quantization-aware training | Jacob et al. 2018, <https://arxiv.org/abs/1712.05877> | `tsnc_training.hlsl:74-130` quantizes BC1 endpoints in the forward pass | The forward quantization is confirmed indirectly (inputs decoded as predicted). A QAT-vs-no-QAT quality comparison needs the full training loop. |
| FLIP | Andersson et al. 2020, <https://research.nvidia.com/labs/rtr/publication/andersson2020flip/> | none | A perceptual metric beside PSNR; needs encoder output to judge. |

## Checked and dismissed

- `TSNC_EPSILON` clamp on the bias correction: `1 - b^t` is smallest at t = 1, where it is
  `1 - 0.999 = 1e-3`, nine orders above the 1e-12 clamp. Measured: active on 0 of 100 steps. Dead
  code, harmless. (This corrects an earlier guess in chat that the clamp could matter for large t.
  Large t moves the denominator toward 1, away from the clamp.)
- Normal p99 of 19.83 deg appears for both `N-bake-ft` (michel) and `N-probe-bc` (brick_wall_09).
  The probe write-up at `fb34391:docs/TSNC-PROBE.md:19` records 19.83 for its own row, so the two
  numbers come from separate sources. Coincidence, not a copy error, as far as the record goes.
