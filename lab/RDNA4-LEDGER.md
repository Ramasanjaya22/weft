# RDNA4 claim ledger (2026-12-16)

Every architectural claim used in `lab/`, where it comes from, what it predicted for our kernels,
and what the RX 9060 XT (RADV GFX1200, Mesa 26.3.1) said when it was measured.

Sources: `ISA` = AMD "RDNA4" Instruction Set Architecture Reference Guide (2025), line numbers
of its `pdftotext -layout` text. `WP` = AMD RDNA whitepaper (2019, RDNA1), background only.
Predictions were written in the task prompt before any measurement. Labels: **confirmed**,
**refuted**, **mixed**, **unmeasured**.

## Where the training time goes (measured first)

GPU timestamps, HIGH preset shape (window 512, depth 32, 12 outputs, latents 2048/2048/1024/1024),
median of 200 iterations after 100 warm-up, `spv-dispatch train --profile 1`:

| backward variant | ms per iteration | what it removes |
|---|---|---|
| as shipped in stage 4 (waterfall store, wave64) | 78.3 | nothing |
| gradients summed into a register, one write per thread | 3.8 | every gradient memory operation |
| same, and latent sampling replaced by a constant | 1.4 | also the latent reads |
| Adam, all seven dispatches | 2.8 | (separate) |

95% of `backward` was the gradient store, and the latent half of it dominated. That ablation, not
the ISA, chose what to work on.

## Claims

| # | claim | source | kernel decision it predicts | result |
|---|---|---|---|---|
| 1 | wave64 issues each instruction twice; RDNA is built for wave32 | ISA L830-837; WP L134 | `backward` faster at wave32 | **mixed.** Atomic-bound kernels gain (78.3 -> 56.0 ms as shipped, 24.9 -> 23.3 ms for the final store). The compute-only ablation loses (3.8 -> 4.5 ms). wave32 helps where memory latency dominates, not ALU work. |
| 2 | 0-64 kB LDS per wave, allocated in 1 kB blocks; 128 kB per WGP | ISA L1415-1416, L8256 | the 1,868 MLP gradients of HIGH (7.5 kB) fit in one workgroup's LDS | **confirmed.** The pipeline builds and runs, and the oracle passes. Occupancy effect: unmeasured. |
| 3 | `DS_ADD_F32` exists; float atomic add is round-to-nearest-even, MODE ignored | ISA L8755, L8880 | privatize MLP gradients in LDS, one global add per workgroup (H1) | **confirmed, small.** -8% on the shipped store, -18% once latent stores are fixed (30.4 -> 24.9 ms). `ds_add_f32` is emitted (12 in the ISA dump) but is no faster than a compare-exchange on LDS (26.0 vs 24.9 ms). Privatizing matters; the LDS atomic flavour does not. |
| 4 | `BUFFER_ATOMIC_ADD_F32`, no-return form selected by TH | ISA L6142, L2519-2521 | once contention drops, native float add beats compare-exchange (H3) | **refuted.** 81.3 ms against 30.4 ms for the same store as per-lane compare-exchange, with 4,632 `buffer_atomic_add_f32` in the dump. Same sign as the earlier `accumulate` benchmark. Cause: unknown (guess: L2 float-atomic throughput). |
| 5 | `BUFFER_ATOMIC_CMPSWAP_B32` returns the pre-op value | ISA L6148 | a compare-exchange costs a round trip per attempt | **confirmed indirectly.** It is the fastest store measured, as long as each lane attempts once. |
| 6 | `V_READFIRSTLANE_B32` reads the lowest active lane; DPP/permlane exist, cost not in ISA | ISA L17776, L5036-5037 | a waterfall loop costs one round per distinct index in the wave | **confirmed.** Latent texels are mostly distinct per lane, so the waterfall ran close to one round per lane. The hybrid store (reduce only when every lane shares an index, else one attempt per lane) took `backward` from 78.3 to 30.4 ms. |
| 7 | at most 256 VGPRs per wave, allocated in blocks | ISA L1245-1247 | `backward` (12 inputs, two 32-wide layers, per-thread arrays) may not fit | **measured, no cheap lever.** HIGH kernel (`d32_o12_silu`): VGPR high-water 256, 547 `scratch_load_b32` and 515 `scratch_store_b32` instructions (the earlier 1,030 stores was not reproduced). dxc `-O3 -Zpr`, wave64 (+1.6 ms, slower) and recomputing the layer-0 pre-activation (`lab/dxc-oracle/shim/recompute-layer0.sh`, dxc merges it back, identical ISA) leave spills unchanged at 23.7 ms per backward. Next: split backward into two dispatches or shrink per-thread gradient arrays; needs per-block spill attribution first. |
| 8 | WMMA 16x16x16 f16/bf16 with f32 accumulate | ISA L5303-5313, L5443-5444 | the decoder's cooperative-matrix path could run at wave32 | **refuted.** An opt-in wave32 build of `coopmat32` (eight subgroups, branch `lab/decoder-wave32`, not merged) is slower: `rdtx bench` median of 3, f32 out 6.49 ms at wave64 vs 23.55 ms at wave32, unorm8 6.46 vs 14.91 ms. The decoder keeps subgroup 64. |
| 9 | cache sizes (L0 16 kB, L1 128 kB, scalar 16 kB) | WP L276, L374, L539, L620 | none | **RDNA1, unconfirmed.** The RDNA4 ISA does not state them; nothing here relies on them. |
| 10 | atomic scope field (CU/SE/DEV/SYS); RMW at scope can complete in cache | ISA L2526-2549 | device-scope atomics resolve in L2 | **unmeasured.** |
| 11 | deterministic gradients via a fixed-order reduction (H4) | (design, not ISA) | removes run-to-run spread at some cost | **unmeasured.** The LDS stage still uses atomics, so results still vary run to run. |

## Result

The stored `backward` default for training is now: hybrid store (wave-reduce only when every
lane stores to one address, otherwise one compare-exchange per lane), MLP gradients privatized
in LDS and flushed once per workgroup, wave32. HIGH-shape `backward` 78.3 -> 23.3 ms, one
training iteration 81.1 -> 26.1 ms (3.1x). Quality gate and oracle: `lab/spv-dispatch/README.md`,
stage 5.

## Quality gate (stopped early by the owner)

Same recipe and seed, `rdtx rd`, original kernel (waterfall store, wave64) against the new
default (hybrid store, LDS for MLP gradients, wave32).

| point | original | new default |
|---|---|---|
| brick HIGH, PSNR / p99 (2 runs each) | 37.912 / 11.01, 37.932 / 10.97 | 37.896 / 11.05, 37.876 / 11.14 |
| brick MEDIUM (1 run each) | 37.505 / 11.88 | 37.512 / 11.88 |
| brick LOW (1 run each) | 35.183 / 16.25 | 35.261 / 15.88 |
| metal HIGH (1 run each) | 40.409 / 5.02 | 40.437 / 5.07 |
| metal MEDIUM (1 run each) | 40.040 / 5.57 | 40.087 / 5.55 |
| metal LOW, PSNR / p99 (2 runs each) | 37.132 / 19.56, 37.212 / 19.24 | 37.126 / 20.26, 37.111 / 20.17 |
| BD-rate brick vs BC1/BC4 (PSNR, p99) | -61.9%, -70.3% | -62.4%, -70.9% |
| BD-rate brick vs BC5 layout (PSNR, p99) | -44.1%, -1.3% | -44.9%, -2.6% |
| BD-rate metal vs BC1/BC4 (PSNR, p99) | -72.4%, +70.1% | -72.5%, +70.8% |
| BD-rate metal vs BC5 layout (p99) | +221.9% | +223.4% |
| training time HIGH / MEDIUM / LOW | 810 / 770 / 349 s | 261 / 267 / 216 s |

Reading: every PSNR difference is within 0.1 dB and changes sign between points, and BD-rates
move by under 1.5 percentage points. Two cells sit outside their tiny two-run spread: brick HIGH
p99 (+0.1 deg) and metal LOW p99 (+0.6 to +1.0 deg). With two runs per arm that cannot separate a
real bias from a different training trajectory: the new store sums in a different order, which
changes where training goes. A third brick HIGH run per arm and three more metal LOW runs per arm
were started, then stopped on request, unscored. **Open:** five runs per arm on metal LOW decide it.
