# spv-dispatch: run Intel's training kernels on this GPU

Route A of the encoder decision: host Intel's shaders, compiled from their HLSL by dxc, with our
own Vulkan code, and check each one against an expectation that does not come from their code.

Reproduce everything, from an empty directory, in about 36 s:

```sh
lab/spv-dispatch/run.sh /tmp/route-a
```

It builds the shaders (`lab/dxc-oracle/run.sh`), the two accumulate shaders (glslang), this
crate, and runs the three checks below. The crate is standalone on purpose, outside the product
workspace; nothing in `crates/` depends on it or on dxc.

```
spv-dispatch init-latent <init_latent.spv> [--width 64] [--height 64]
spv-dispatch adam <adam.spv> [--steps 100] [--seed 1]
spv-dispatch accumulate <cas.spv> [--adds 16777216]     (native.spv in the same directory)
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

## Binding map

| kernel | binding | resource |
|---|---|---|
| `init_latent` | 0 | `LatentConstants`, 32 B uniform |
| | 10, 11 | `latentMipDimensions`, `latentMipOffsets` |
| | 20 | `latentGradientData`, 16 B stride |
| `adam` | 0 | `AdamConstants`, 40 B uniform |
| | 20 | `optimizerData`, 16 B stride `{value, gradient bits, m, v}` |
| `accumulate.comp` | 0, 1 | params, slots |
