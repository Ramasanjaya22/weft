# Verdict

**Yes — Intel's shipped NTC network can be continued-trained on this AMD GPU, in Rust, and it gets
better at the same bytes.** At byte-identical output — Intel's four BC1 latent planes untouched and
the same 5,901-parameter MLP stored as fp16 — five minutes of MLP-only Adam (5,765 steps) raised
mean PSNR against `tex_bin` over all 16.7 M mip 0 texels from **36.48 to 37.67 dB**, and over the
25 % of tiles never sampled during training from **36.71 to 37.82 dB (+1.11 dB)**. The full
20-minute run that also trained the 125.8 M latent parameters reached 37.44 dB held out (+0.73 dB),
and that gain does survive real BC1 re-encoding — it costs 0.13 dB (37.56 dB float → 37.44 dB
bytes) — so the quantiser is not the limit; the latent half simply does not pay for itself at this
step budget, while MLP-only training does. Latent-only training with a frozen MLP moved **nothing**
(36.610 dB held out, identical to where it started), so the gain is in the MLP, and the useful next
step for `crates/ntc-train` is per-set MLP fine-tuning on top of a fixed latent, not latent
re-training.

## The numbers

PSNR vs `tex_bin`, mip 0, dB. "Held out" = 65 of 256 256×256 tiles, chosen by a hash of the tile
coordinates, never sampled during training (the same 65 tiles for every row).

| model | all texels | train 75 % | held out 25 % | steps | wall |
|---|---|---|---|---|---|
| shipped: Intel's BC1 bytes + Intel's MLP | 36.476 | 36.408 | 36.711 | – | – |
| step 0, shipped latent re-encoded through my real BC1 encoder | 36.366 | 36.295 | 36.610 | – | – |
| **MLP only, Intel's latent bytes untouched** | **37.672** | 37.626 | **37.823** | 5,765 | 300 s |
| all params, 20 min, latent stored as BC1 | 37.249 | 37.196 | 37.436 | 1,022 | 1,201 s |
| 〃 same run, float latent (no BC1) | 37.684 | 37.733 | 37.561 | 1,022 | |
| latent only, MLP frozen | 36.404 | 36.344 | 36.610 | 265 | 301 s |
| 〃 same run, float latent (no BC1) | 36.555 | 36.511 | 36.711 | 265 | |

Per-lane held-out PSNR, the shipped network against the two runs that moved:

| model | ao | diff.r | diff.g | diff.b | disp | mask.x | mask.y | metal | nrm.x | nrm.y | nrm.z | rough | thick | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 35.49 | 34.17 | 34.98 | 36.63 | 40.23 | 49.14 | 35.34 | 49.35 | 28.23 | 27.10 | 30.60 | 34.61 | 41.39 | 36.71 |
| all params (BC1 latent) | 35.51 | 34.76 | 35.47 | 37.40 | 41.05 | 51.13 | 35.47 | 51.21 | 28.43 | 28.14 | 31.61 | 34.73 | 41.74 | 37.44 |
| MLP only, Intel bytes | 35.65 | 34.86 | 35.57 | 37.47 | 41.31 | 52.38 | 35.60 | 52.47 | 28.61 | 28.27 | 31.88 | 34.85 | 42.78 | 37.82 |

Every lane improves; the biggest gains are the ones the MLP owns outright (mask 49.1 → 52.4,
metalness 49.4 → 52.5, thickness 41.4 → 42.8), the normals move least (28.2 → 28.6), which is what
you expect when the latent is frozen and only the decoder is re-fit.

## Parity (the gate)

The GPU decode (burn 0.22.1 / cubecl-hip, `Device::rocm(0)`) against a separate, straight f32 CPU
implementation of the HLSL math, on 65,536 held-out texels × 13 lanes:

* max |GPU − CPU| = **4.77e-7**, mean 3.2e-8 (bar: < 1e-3);
* PSNR vs `tex_bin` over the whole mip: CPU 36.4763 dB, GPU 36.4763 dB, **delta 0.0000 dB**
  (bar: < 0.01 dB), identical to 3 decimals on all 13 lanes.

So the model is the shader, not an approximation of it. The BC1 encoder used inside the training
loop is separately checked every run: it writes a real 8,388,628-byte `.bc1` mip 0, that file is
read back with the *file* reader and agrees with the GPU's own decode to 1 ulp, and it re-encodes
the shipped latent at 40.2 dB in latent space, which costs 0.10 dB of material PSNR (36.711 →
36.610 held out).

## Time and memory

* GPU: Radeon RX 9060 XT (gfx1200), ROCm 10.2 / HIP 7.17, burn 0.22.1 + cubecl-hip 0.11.4.
* Full run (latent + MLP): 1,022 steps in 1,201 s = **0.9 steps/s** at 65,536 texels/step.
* MLP-only run: 5,765 steps in 300 s = **19 steps/s** (50 ms/step).
* Peak VRAM observed on the card: **11.6 GB**, of which 1.9 GB was already in use by the desktop;
  the latent alone is 125.8 M f32 (503 MB) and Adam triples it.
* The 12× step-rate gap is the whole story of the two results: a latent step has to gather 13
  blocks per sampled texel and scatter a gradient into 503 MB of latent, so 20 minutes buys 1,022
  of them; with the latent frozen there is no latent gradient and 5 minutes buys 5,765 MLP steps.

## What was held out, and what was measured

* Mip **0 only**, all 16.7 M texels of the 4096² domain, no mip selection during training or eval.
* Held-out set: `hash(tile_x, tile_y) % 4 == 0` over the 16×16 grid of 256×256 tiles → 65 tiles,
  25 % of the image, spatially scattered, never sampled. Both columns are reported above.
* Lane 12 is the shader's `compute_lod`, not thickness: at a mip 0 point sample it is 0. Feeding
  the real thickness there instead *drops* lane 12 from 42.1 dB to 32.0 dB, so the shipped weight
  file really was trained with the LOD in that lane.
* Loss fell in every run (e.g. full run MSE 4.96e-4 → 4.24e-4 on the training batches) and PSNR
  rose with it; no run had a falling loss with flat PSNR.
* The comparison is not equal-time and does not need to be: MLP-only is both far cheaper and
  better, which is the point.

## Reproduce

```sh
NTC_DATA_ROOT=/path/to/TextureSetNeuralCompressionSample tools/run-finetune-probe.sh
```

Runs parity, the encoder self-check, the three training runs and the tables, in about 35 minutes
on this box. Crate: `prototypes/finetune-probe/` (own workspace, never joins the ntc-rs build).
Full console output of the run behind this file: [`run.log`](run.log); its generated tables:
[`report.md`](report.md).
