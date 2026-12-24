# spv-dispatch: run Intel's training kernels on this GPU

Route A of the encoder decision: host Intel's shaders, compiled from their HLSL by dxc, with our
own Vulkan code, and check each one against an expectation that does not come from their code.

Reproduce stages 1-3, from an empty directory, in about 50 s (stage 4 has its own script,
`rd.sh`, about 35 minutes):

```sh
lab/spv-dispatch/run.sh /tmp/route-a
```

It builds the shaders (`lab/dxc-oracle/run.sh`), the two accumulate shaders (glslang), this
crate, and runs every check below. The crate is standalone on purpose, outside the product
workspace; nothing in `crates/` depends on it or on dxc.

```
spv-dispatch init-latent <init_latent.spv> [--width 64] [--height 64]
spv-dispatch adam <adam.spv> [--steps 100] [--seed 1]
spv-dispatch accumulate <cas.spv> [--adds 16777216]     (native.spv in the same directory)
spv-dispatch backward <dir>          (backward_{shim,waterfall,perlane}.spv in <dir>)
spv-dispatch backward-time <dir>
```

Measured on an RX 9060 XT, RADV GFX1200, Mesa 26.3.1, 2026-12-16.

## Stage 1: `init_latent`

The HLSL writes `0.1 * value + 3.0` into the three endpoint-0 slots of every 4x4 block and
`- 3.0` into the three endpoint-1 slots, at `base = mipOffset + width*height + blockIndex*6 + channel`.
From a zeroed 64x64 latent: 768 slots at +3.0, 768 at -3.0, nothing else touched, buffer hash
`137c3b3b19ef2325` on every run.

dxc gives the cbuffer and every structured buffer binding 0 unless the register classes are
shifted; `-fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 20 0` is what makes the modules
dispatchable.

## Stage 2: `adam`

Oracle: `src/adam_ref.rs`, Adam written from Kingma & Ba 2014, Algorithm 1, not from Intel's HLSL.
Its unit tests pin two properties from the paper (the first step moves theta by alpha whatever the
gradient's scale; a zero gradient is a fixed point).

Setup: 4097 elements (not a multiple of 4) plus 7 sentinel elements, Intel's dispatch shape
(4 scalars per thread, `dispatchX = min(threads, 32)`), Intel's host constants (b1 0.9, b2 0.999,
`invBias = 1 / max(1 - b^t, 1e-12)`), 100 steps, stale moments of 7.5 before step 0.

Pass bars were written into `main.rs` before the first run, from the arithmetic: a contracted fma
moves a result by at most one ULP per step and the recurrences carry that forward, so m <= 10 ULP
(decays by 0.9), v <= 100 ULP (decays by 0.999 over 100 steps), theta <= 64 ULP.

| check | Intel kernel (`lerp` moments) | paper-form moments |
|---|---|---|
| cbuffer offsets read from the SPIR-V = Intel's `TSNC_STATIC_ASSERT`s (40 B, lr at 16) | PASS | PASS |
| m, max ULP vs paper | 5 | 5 |
| v, max ULP vs paper | **691** (step 5) | 3 |
| theta, max ULP vs paper | 20 | 15 |
| mixed-sign population, v error in eps * g^2 | 3.19 | 0.08 |
| step 0 discards stale moments; zero gradient leaves theta bit-identical | PASS | PASS |
| gradient field zeroed after every step | PASS | PASS |
| tail: elements past the count untouched | PASS | PASS |
| NaN / Inf | none | none |
| final buffer hash, two runs | `99763336c56d2b76` twice | `5606691b9b6b4ee7` twice |
| verdict | **FAIL** on v | **PASS**, also on seeds 2, 3, 4 |

### Root cause of the 691 ULP

`RADV_DEBUG=shaders` shows how ACO lowers the moments:

```
v_sub_f32  t, m, g          ; m - g
v_fma_f32  m', b1, t, g     ; g + b1*(m - g)
v_sub_f32  t, v, g2
v_fmac_f32 v', b2, t, g2    ; g2 + b2*(v - g2)
```

SPIR-V `FMix` (HLSL `lerp`) becomes `g + b*(m - g)`. With b2 = 0.999 the result is about a
thousand times smaller than the operands, so roughly ten bits cancel. A host-side model of exactly
those instructions (`ACO-form` column in the output) agrees with the GPU to 0 ULP on m and v and
1 ULP on theta, so the cause is attributed, not guessed. The paper's form,
`b*m + (1 - b)*g`, adds two same-sign terms and loses nothing.

`lab/dxc-oracle/shim/adam-paper-form.sh` applies that form behind `-DTSNC_ADAM_PAPER_FORM=1`; it
costs 112 bytes of SPIR-V. Whether the error matters for training quality is not measured. It is
worst in the first steps, while v is still small next to g^2 (inferred from where the peak sits).

### Where the ULP bar stops meaning anything

At 1000 steps both kernels report about 3500 ULP on theta. Theta started in [1, 2) and drifted to
0.011, where one ULP is about a hundredth of what it is at 1. The absolute error there is 50 eps,
well inside the 0.5 eps per step the bar assumed. The ULP bar is stated for 100 steps inside one
binade. Longer runs have to be judged by the absolute column.

## Accumulate: Intel's compare-exchange loop against float atomic add

Intel adds gradients with an `InterlockedCompareExchange` loop (`tsnc_training.hlsl:47-63`)
because D3D12 has no float atomic add. This GPU reports `shaderBufferFloat32AtomicAdd = true`, and
ACO emits `buffer_atomic_add_f32` for it. The benchmark sends 16,777,216 adds into 16, 1024 or 65536
slots, 7 runs per cell, timed by wall clock around submit and wait.

| slots | CAS ms | native ms | max rel. error vs f64 (both) | distinct results in 7 runs |
|---|---|---|---|---|
| 16 | 255 | 84 | 2.0e-5 | 7 / 7 |
| 1024 | 8.1 | 16.6 | 4.9e-6 | 7 / 7 |
| 65536 | 2.2 | 9.5 | 9.4e-7 | 5 / 7 |

With buffers forced into system memory (`SPV_SYSTEM_MEMORY=1`), CAS barely moves but the native
path takes 776-974 ms in every cell.

Readings:
- Native float add only wins under extreme contention (16 hot slots). Intel's gradient store
  reduces within the wave before its atomic, so it lives in the low-contention rows, where the
  compare-exchange loop is 2-4x faster. **Keep Intel's loop.** Why the hardware float atomic is
  slower at low contention is not explained here (guess: lower L2 float-atomic throughput).
- Neither path is deterministic: the order of the adds changes the rounding. Bit-identical
  training would need a fixed-order reduction, not a different atomic.
- Allocate gradient buffers in device-local memory. Float atomics on host memory are two orders
  of magnitude slower (measured). Integer compare-exchange is not affected.

## Stage 3: `backward`

One thread is one training sample. It samples the four latents (with Intel's BC1 emulation),
runs the 12-16-16-6 ReLU MLP, takes the L1 loss against two target textures, and adds the
gradient of every parameter it touched with atomics.

### Getting it to run at all

The first shim only replaced `WaveMultiPrefixCountBits` and `WaveMultiPrefixSum`. That module
passed `spirv-val`, but RADV segfaulted inside `vkCreateComputePipelines`. The validation layer
named the cause: `WaveMatch` lowers to `OpGroupNonUniformPartitionNV`
(`SPV_NV_shader_subgroup_partitioned`), which only NVIDIA implements. `spirv-val` checks that a
module is well formed, not that a device supports it. The shim now emulates `WaveMatch` too. All
three emulations count only active lanes (from a ballot), so they keep the intrinsics' meaning
under divergence. `lab/dxc-oracle/run.sh` flags any build that still carries the NVIDIA
extension. The validation layer reports 0 errors on all three variants.

### Oracle

The test makes every sample identical, so the expected totals need no model of Intel's random
sampling. Every texel holds the same selector and endpoints, so any position decodes to the same
12 inputs, and both targets are 1x1 constant textures. Each of N = 4096 threads then adds the
same per-sample gradient:

- MLP weights and biases: total = N * dL/dw. dL/dw comes from central differences of an f64
  forward pass written in `src/backward.rs`. The setup keeps every ReLU and every quantization
  step at least a safe margin from its kink, so the derivative is exact up to 1e-10.
- Latents: the sum of the endpoint-0 gradients = N * dL/dx * (1 - s), endpoint-1 = N * dL/dx * s,
  and the selectors' sum is N * sum_c dL/dx_c * (e1 - e0). Finite differences cannot pass
  through the quantizer, so this checks a conservation law instead of a derivative.
- Parameters and moments untouched, random state advanced by exactly one LCG step, no NaN.

The bar was fixed before the run: N equal-sign f32 adds have a relative error of at most
(N-1) * 2^-24 = 2.4e-4, so the bar is 3e-4 of the family's scale. **Mutation test:**
`SPV_MUTATE=1` gives the GPU a loss scale 1% off. Every variant then fails every row, with
errors of 1.7e-3 to 5.0e-3. The oracle can fail, so its passes mean something.

| variant | layer 0 / 1 / 2 max error | latent conservation | other checks |
|---|---|---|---|
| shim (Intel's algorithm) | 1.1e-6 / 1.3e-6 / 6.1e-7 | 9.2e-8 | PASS |
| waterfall | 5.4e-7 / 7.8e-7 / 4.9e-7 | 1.2e-7 | PASS |
| per-lane CAS | 5.1e-5 / 5.2e-5 / 3.1e-5 | 1.3e-7 | PASS |

The per-lane variant is about 50x less accurate on the weights. It adds 4096 values one at a time
into each weight, where the other two first sum each wave of identical values.

### Straight-through estimator, as Intel wrote it

`tsncLatentPixelBackward` treats both the quantizer and the sigmoid as identity: the gradient
stored for a raw endpoint is `dL/dx * (1 - s)`, with no sigmoid derivative. The GPU matches that
rule to 1e-7, so this is what the kernel does on purpose. Whether skipping the sigmoid
derivative helps or hurts training is not measured.

### Price of the gradient store

262,144 samples, latents 256x256, median of 7 dispatches, wall clock around submit and wait. Two
full runs gave:

| variant | run 1 ms (min..max) | run 2 ms (min..max) |
|---|---|---|
| shim, O(lanes) per store | 78.1 (67.4..78.6) | 55.4 (48.3..69.9) |
| **waterfall, O(distinct indices)** | **17.2** (16.2..18.8) | **13.2** (13.2..13.7) |
| per-lane CAS, no reduction | 218.3 (213.4..224.2) | 214.2 (210.8..216.8) |

Absolute times move between runs, most likely GPU clock state (guess). The order does not.
Waterfall is 4.2-4.5x faster than the shim by median, and at least 2.6x when comparing the
shim's fastest sample with the waterfall's slowest. Per-lane CAS is the slowest: every lane of a
wave hits the same weight address, and the contention dominates.

**Recommendation:** route A uses the waterfall store. It is Intel's algorithm with a cheaper
grouping (the first active lane's index picks a group, `WaveActiveSum` reduces it), it needs only
core subgroup operations, and it is as accurate as Intel's own grouping.

## Stage 4: the training loop, four presets, a BD-rate

`spv-dispatch train <spv-dir> --preset PREVIEW|LOW|MEDIUM|HIGH --material DIR --out FILE` runs
Intel's recipe end to end on this GPU and writes a `.tsnc` that the repo's own reader parses
before the file is saved. `lab/spv-dispatch/rd.sh` trains all four and scores them with
`weft rd`, which decodes on the CPU with the reader that ships in `crates/`.

What the host does, and where it comes from (`tsnc_compress_private.cpp`, Intel, MIT):

| step | Intel | here |
|---|---|---|
| presets | 225-268: depth, iterations, activation, learning rates, latent downscale | same table |
| latents | 1018-1135, 2076-2092: `source / downscale`, chain minus log2(downscale) mips, normal-random values, `init_latent` per mip, offsets of 22 elements per block | same |
| MLP init | `fillWeightBiasBuffer` 1469-1530 | approximated: normal weights, columns scaled to unit variance over 10,000 samples |
| colour transform | `imageTransformAndMean` (not read) | per channel 1/std, loss scale = std, folded into the last layer at export |
| loop | 1794-1840: decay both rates, `backward`, Adam on 3 layers, Adam on 4 latents | same, 100 iterations per submit, one barrier after `backward` and one after the Adams |
| backward | Intel's gradient store | waterfall store (stage 3) |
| Adam | `lerp` moments | paper-form moments (stage 2) |
| out-of-chain mips | `lodMax` = longest chain's count; D3D12 reads past the end as zero | kept, with `VK_EXT_robustness2` so Vulkan reads zero too |
| export | `lrintf(v * 31)`, truncating fp16 | the trainer's own quantizer, round-to-nearest fp16 |

The exporter is pinned by a test: 20,000 random blocks, every texel the repo's `bc1_texel`
decodes equals what the training forward pass computes, across all selector codes, both endpoint
orders and equal endpoints.

### Results (brick_wall_09, 2K, RX 9060 XT)

| preset | bytes | PSNR | normal p99 | train time |
|---|---|---|---|---|
| PREVIEW | 3,715,259 | 29.962 | 30.90 | 4 s |
| LOW | 3,715,259 | 35.183 | 16.25 | 349 s |
| MEDIUM | 6,470,075 | 37.505 | 11.88 | 770 s |
| HIGH | 6,994,363 | 37.912 | 11.01 | 810 s |

Cross-checks:
- `weft rd` reproduces the earlier probe's BC rows exactly (7,041,408 B / 34.778 dB / 19.07 deg,
  6,986,368 / 34.763 / 19.12, 6,980,552 / 35.398 / 5.83), so the scorer measures what the probe
  measured.
- HIGH matches the probe's independent CPU trainer within 0.11 dB and 0.33 deg (38.018 / 10.68 at
  6,994,362 B). Two implementations of Intel's recipe agree. The `re-encoder` worker's own CPU
  trainer reported 34.825 dB / 15.74 deg for HIGH on its branch (`Ramasanjaya22/re-encoder`,
  not merged). Hosting Intel's kernels beats that reimplementation by about 3 dB.
- HIGH trains in 810 s here, against about 36 minutes for the CPU probe.

BD-rate, piecewise cubic over the common quality range (PREVIEW drops off the curve at LOW's
size, which leaves three rates, too few for Bjontegaard's polynomial):

| anchor | equal PSNR | equal normal p99 |
|---|---|---|
| BC1/BC4 at reduced resolution | -61.9% | -70.3% |
| BC5 layout (normal x/y BC5, z rebuilt, rest smaller) | -44.1% | -1.3% |

### Second material: metal_plate_02

`rd.sh /tmp/rd-metal metal_plate_02`, same recipe, same byte sizes:

| preset | PSNR | normal p99 |
|---|---|---|
| PREVIEW | 29.851 | 21.18 |
| LOW | 37.132 | 19.56 |
| MEDIUM | 40.040 | 5.57 |
| HIGH | 40.409 | 5.02 |

| anchor | equal PSNR | equal normal p99 |
|---|---|---|
| BC1/BC4 | -72.4% | +70.1% |
| BC5 layout | every TSNC point above its best (34.825 dB) | +221.9% |

On hard-surface metal the split is sharper than on brick. TSNC is far ahead on PSNR, and behind on
normals against both BC curves. BC5 normals reach 2.07 deg at full resolution, and BC1/BC4 at 724^2
(2.8 MB) already reaches 8.79 deg, while LOW keeps 19.56 deg at 3.7 MB. Normals are the gap on both
materials. Here the sign does not depend on interpolation: BC5 with 1624^2 normals stores
3,737,864 B at 4.56 deg, which already beats HIGH (5.02 deg at 6,994,363 B).

On brick, the p99 number against the BC5 layout is not stable. As BC5 samples were added inside its p99
jump it read +13.0%, then +4.2%, then -1.3%. BC5 normals keep 5.83 deg only at full resolution,
and any resampled normal loses most of it (15.18 deg at 1936^2). The curve is close to a step,
and interpolating across a step measures the sampling, not the codec. Reading: TSNC wins
clearly on PSNR and on BC1/BC4, and ties the BC5 layout on normals at best.

## Stage 5: RDNA4 tuning of `backward`

Full claim ledger, ablation and quality gate: `lab/RDNA4-LEDGER.md`.

- GPU timestamps (`train --profile 1`) put 95% of `backward` in the gradient store.
- New training default: hybrid store (wave-reduce only when every lane writes one address, else
  one compare-exchange per lane), MLP gradients privatized in LDS and flushed once per
  workgroup, wave32 (`--wave 64 --backward <file>` restores the old kernel). Shim:
  `lab/dxc-oracle/shim/backward-variants.sh`.
- HIGH-shape `backward` 78.3 -> 23.3 ms. Training HIGH / MEDIUM / LOW 810 / 770 / 349 s ->
  261 / 267 / 216 s.
- Stage-3 oracle passes at wave64 and wave32; the mutation still fails.
- Native `buffer_atomic_add_f32` is slower than compare-exchange here (81.3 vs 30.4 ms);
  `ds_add_f32` is no faster than LDS compare-exchange.
- Quality: PSNR within 0.1 dB everywhere; metal LOW normal p99 +0.6..1.0 deg in 2 runs per arm.
  Not settled.

## Binding map

| kernel | binding | resource |
|---|---|---|
| `init_latent` | 0 | `LatentConstants`, 32 B uniform |
| | 10, 11 | `latentMipDimensions`, `latentMipOffsets` |
| | 20 | `latentGradientData`, 16 B stride |
| `adam` | 0 | `AdamConstants`, 40 B uniform |
| | 20 | `optimizerData`, 16 B stride `{value, gradient bits, m, v}` |
| `accumulate.comp` | 0, 1 | params, slots |
| `backward` | 0 | `BackwardConstants`, 128 B uniform |
| | 10..17 | mip dimensions and offsets of latents 0-3 |
| | 18, 19 | target textures (sampled images) |
| | 20 | random state, one u32 per thread |
| | 21..24 | latent 0-3 gradient data |
| | 25..27 | MLP layer 0-2 gradient data |
| | 30 | linear sampler (`-fvk-s-shift 30 0`) |
