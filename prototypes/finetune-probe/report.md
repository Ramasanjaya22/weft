# finetune-probe - continuing Intel's shipped NTC network on an AMD GPU (burn/ROCm)

GPU: AMD Radeon RX 9060 XT. burn 0.22.1 + cubecl-hip (ROCm). Latent re-encoded through a real BC1 encoder, MLP weights fp16-quantised every step.

Held out: 65 of 256 256x256 tiles (hash of tile coords), never sampled during training. Every PSNR is vs `tex_bin`, mip 0.

## Per-lane PSNR, held-out texels (dB)

| model | ao | diff.r | diff.g | diff.b | disp | mask.x | mask.y | metal | nrm.x | nrm.y | nrm.z | rough | thick | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped (Intel bytes, Intel MLP) | 35.49 | 34.17 | 34.98 | 36.63 | 40.23 | 49.14 | 35.34 | 49.35 | 28.23 | 27.10 | 30.60 | 34.61 | 41.39 | **36.71** |
| step 0, my BC1 re-encode of the shipped latent | 35.35 | 34.13 | 34.93 | 36.59 | 40.04 | 49.07 | 35.22 | 49.27 | 28.15 | 27.06 | 30.55 | 34.54 | 41.02 | **36.61** |
| after training, all params (my BC1 latent) | 35.51 | 34.76 | 35.47 | 37.40 | 41.05 | 51.13 | 35.47 | 51.21 | 28.43 | 28.14 | 31.61 | 34.73 | 41.74 | **37.44** |
|   after training, all params (my BC1 latent) (float latent) | 35.66 | 34.81 | 35.52 | 37.44 | 41.38 | 51.24 | 35.61 | 51.31 | 28.52 | 28.18 | 31.67 | 34.80 | 42.14 | **37.56** |
| control: latent only, MLP frozen | 35.36 | 34.13 | 34.93 | 36.59 | 40.04 | 49.07 | 35.22 | 49.27 | 28.15 | 27.06 | 30.55 | 34.54 | 41.02 | **36.61** |
|   control: latent only, MLP frozen (float latent) | 35.49 | 34.17 | 34.98 | 36.63 | 40.23 | 49.14 | 35.34 | 49.35 | 28.23 | 27.10 | 30.60 | 34.61 | 41.39 | **36.71** |
| control: MLP only, Intel's latent bytes untouched | 35.65 | 34.86 | 35.57 | 37.47 | 41.31 | 52.38 | 35.60 | 52.47 | 28.61 | 28.27 | 31.88 | 34.85 | 42.78 | **37.82** |

## Mean PSNR by texel set

| model | all | train (75%) | held out (25%) | steps | wall | loss first -> last |
|---|---|---|---|---|---|---|
| shipped | 36.476 | 36.408 | 36.711 | - | - | - |
| step 0 re-encoded | 36.366 | 36.295 | 36.610 | - | - | - |
| after training, all params (my BC1 latent) | 37.249 | 37.196 | 37.436 | 1022 | 1201 s | 0.000496 -> 0.000424 |
|  (float latent, no BC1) | 37.684 | 37.733 | 37.561 | 1022 | | |
| control: latent only, MLP frozen | 36.404 | 36.344 | 36.610 | 265 | 301 s | 0.000493 -> 0.000493 |
|  (float latent, no BC1) | 36.555 | 36.511 | 36.711 | 265 | | |
| control: MLP only, Intel's latent bytes untouched | 37.672 | 37.626 | 37.823 | 5765 | 300 s | 0.000492 -> 0.000407 |

## Time and memory

- GPU: AMD Radeon RX 9060 XT
- peak VRAM on the card during the run: 11.61 GB (whole card; 1.89 GB was already in use by the desktop when we started)
- main run: 1022 steps in 1201 s = 0.9 steps/s at batch 65536 (65536 texels)
- latent parameters: 125829120 (125.8 M floats)

## BC1 encoder check

plane 0: wrote 8388628 bytes (4096x4096, 1048576 blocks, 295434 blocks had to be reordered so c0>c1); re-read with the file decoder and compared to the GPU decode: max diff 5.960e-8 -> consistent within 1 ulp
