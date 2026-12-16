# TSNC sample-time decode on the RX 9060 XT

`cargo build --release && target/release/rdtx tsnc-bench --out out`, after `tools/fetch-tsnc.sh`.
RADV, Intel `tests/data/test1.tsnc`, latents read from storage buffers, one compute dispatch of 8x8 groups.

```
GPU      : AMD Radeon RX 9060 XT (RADV GFX1200)
bundle   : 12 -> 16 -> 16 -> 9, Relu, latents [4096, 4096, 2048, 2048]
frame    : 2560x1440 = 3686400 samples, 30 warm-up + median of 5

| view | kernel | GPU ms median | min | max |
|---|---|---|---|---|
| plane | latent fetch only | 0.481 | 0.478 | 0.486 |
| plane | decode, f16 acc | 0.736 | 0.715 | 0.749 |
| plane | decode, f32 acc | 0.750 | 0.738 | 0.770 |
| mip0 1:1 | latent fetch only | 0.504 | 0.498 | 0.523 |
| mip0 1:1 | decode, f16 acc | 0.783 | 0.779 | 0.785 |
| mip0 1:1 | decode, f32 acc | 0.772 | 0.760 | 0.774 |
| mip0 random | latent fetch only | 1.680 | 1.674 | 1.684 |
| mip0 random | decode, f16 acc | 1.573 | 1.570 | 1.574 |
| mip0 random | decode, f32 acc | 1.618 | 1.606 | 1.628 |

3 textures of 4096x4096 with 13 mips:

| representation | bytes | MiB |
|---|---|---|
| TSNC as buffers (measured here): latents + weights | 27963456 | 26.67 |
|   latent payload | 27962080 | 26.67 |
|   weights and biases | 1376 | 0.00 |
| TSNC with latents as BC1 images + weights | 28050784 | 26.75 |
| BC1 images, same outputs | 33619968 | 32.06 |
| BC7 images, same outputs | 67239936 | 64.12 |
| RGBA8 images, same outputs | 268566528 | 256.12 |

plane view, max |GPU - CPU| over all outputs:
  f16 acc: 0.005236
  f32 acc: 0.000001
```

## Limits

- Compute only. No rasterisation, no other load, no material shading around the decode.
- Latents are decoded from storage buffers by the shader, not sampled from BC1 images by the texture units.
- Point sampling, one mip per latent, no filtering between texels or mips.
- The sample buffer (u, v, mip) is read from memory; a material shader gets it from interpolation.
- The latent-fetch row is not a clean baseline for the network cost: it is slower than the full decode in the scattered view.
- Sampling the same outputs from ordinary BC textures was not timed.

## Quality against the source textures

`tools/fetch-tsnc.sh --references`, then `ntc tsnc-quality --reference data/tsnc/default_mat_0_ref_diff.bmp --reference data/tsnc/default_mat_0_ref_norm.bmp --reference data/tsnc/default_mat_0_ref_arm.bmp`.
PSNR of mip 0 over RGB. BC1 is rgbcx of the same source.

| source | TSNC, point latents | TSNC, bilinear latents | BC1 |
|---|---|---|---|
| default_mat_0_ref_diff.bmp | 34.97 dB | 36.21 dB | 39.92 dB |
| default_mat_0_ref_norm.bmp | 39.80 dB | 39.80 dB | 45.28 dB |
| default_mat_0_ref_arm.bmp | 41.84 dB | 42.27 dB | 45.93 dB |

On this bundle TSNC is 17% smaller than BC1 and 3.7 to 5.5 dB worse.
The timings above and the GPU kernel use point sampling, the rule of Intel's decoders.
Bilinear latents help by up to 1.2 dB and were measured on the CPU only.
How Intel trained this fixture (preset, iterations) is not recorded in it.
