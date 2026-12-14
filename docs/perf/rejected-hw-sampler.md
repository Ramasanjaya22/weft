# Rejected: hardware BC1 latent sampler

Goal: decode a neural-compressed material set with zero runtime shader changes.

Status: **rejected, code removed.** The texture-unit sampling path was implemented, measured,
and deleted. This file keeps the numbers so the next person does not rebuild it.

## What was measured

The four latent mips were uploaded as `VK_FORMAT_BC1_RGB_UNORM_BLOCK` images (requested mip
as level 0), sampled with `textureLod`, clamp-to-edge. `manual` is the BC1 palette decode plus
f32 bilinear currently shipped. Full 4096x4096 michel mip 0, f32 output, median of three
200-iteration runs on the RX 9060 XT:

```text
path        sampler     gpu ms   TFLOP/s
scalar      manual      30.572      6.74
coopmat16   manual      24.695      8.35
coopmat32   manual      11.403     18.08
coopmat32   hw-linear    9.437     21.84
coopmat32   hw-nearest   9.312     22.12
```

The manual path spends 6.18 ms of its 10.58 ms unorm8 time in latent sampling
(`docs/perf/coopmat32.md`). The texture unit removed **2.0 ms** of that 6.18 ms, **32%**;
it did not reach 6 ms (hw-linear is 9.44 ms).

## Accuracy: fails the 1e-3 bar

`verify --tile 128`, max abs vs CPU f32, with the per-channel maxima the verify prints:

```text
tile                         manual     hw-linear   per-channel max (hw)
(2048,2048) mip 0            0.000928   0.005010    0.0014 0.0011 0.0009 0.0007 0.0025 0.0001 0.0014
                                                    0.0001 0.0021 0.0018 0.0011 0.0020 0.0050
(2032,2032) border straddle  0.000794   0.003925    0.0019 0.0009 0.0007 0.0007 0.0025 0.0001 0.0018
                                                    0.0001 0.0021 0.0016 0.0011 0.0020 0.0039
(480,480) mip 2              0.000858   0.007872    0.0036 0.0029 0.0030 0.0014 0.0027 0.0010 0.0036
                                                    0.0010 0.0037 0.0038 0.0037 0.0023 0.0079
```

Against the GPU scalar kernel the hardware path is 0.005217 / 0.004356 / 0.007762; the manual
path is 0.000436 / 0.000399 / 0.000554. `compare` manual is 33.108 dB (max 0.991564), hardware
33.114 dB (max 0.991560): the aggregate PSNR does not rescue the max-abs failure.

The error pattern follows a per-latent error up to 1/255 = 0.0039, amplified by the MLP. That
is the driver's BC1 565 endpoint expansion differing from the manual bit-replication
(`(r5 << 3) | (r5 >> 2)`); it is not a UV or half-texel shift. No correction layer was added
on top of the failing sampler.

## TMU vs filtering

- hw-nearest (hardware decode, one texel): 9.312 ms
- hw-linear (hardware decode, bilinear): 9.437 ms

Filter weights cost **0.125 ms**. The rest of the hardware path is the same MLP plus BC1
decode and 16 dependent fetches per pixel (4 taps x 4 textures); with one workgroup per CU
(next section) the TMU latency is not hidden. The sampling cost was not palette expansion, so
moving expansion to the texture unit was never going to remove most of the 6.18 ms.

## Next measurement: shared-memory budget per workgroup

The manual kernel declares 58,368 B of LDS (RADV shader stats), so only one 256-thread
workgroup fits in the 64 KiB (65,536 B) limit. Arithmetic:

```text
sTexR + sTexG + sTexB   2,826 texels/plane x 3 planes x 4 B = 33,912 B  (33.1 KiB)
sB0 + sB1 + sB2         4,096 + 4,096 + 1,024 B             =  9,216 B  ( 9.0 KiB)
sA0 + sAH + sD          2,304 + 8,448 + 4,352 B             = 15,104 B  (14.8 KiB)
sSX0 + sSY0                                                 =     32 B
total                                                       = 58,264 B  (56.9 KiB)
RADV report (with padding)                                  = 58,368 B
```

Two workgroups per CU need **32,768 B each (32 KiB)**, so the kernel must give up
58,264 - 32,768 = **25,496 B (24.9 KiB)**. The f32 latent planes are 33.1 KiB, 58% of the
total and the only buffer large enough to close that gap. The alternatives:

| latent representation | latent B | total with bias + coop + sD | fits 32 KiB? |
|---|---:|---:|---|
| f32 texels (current) | 33,912 | 58,264 | no |
| f16 texels | 16,956 | 41,308 | no |
| f32 palettes (234 blocks x 52 B) | 12,168 | 36,520 | no |
| f32 palettes, no f32 sD | 12,168 | 32,168 | yes, 600 B margin |
| unorm8 texels | 8,478 | 32,830 | no (and accuracy would fail) |

f16 latents were already measured and fail at mip 2 (1.047e-3). The only accuracy-clean path
to two workgroups is the f32 palette grid, which needs the 4.3 KiB layer-2 f32 scratch
removed as well (reuse `sAH` or store layer 2 straight to the output). That is the next
measurement: build the palette variant with no `sD`, confirm the two-workgroup occupancy, and
compare time and verify against the current texel kernel. Palette sampling measured ~1.1 ms
slower than texel sampling at one workgroup in the earlier 256-thread kernel; whether the
extra occupancy wins is unknown. Do not implement this without measuring both.

## What was removed

The BC1 image upload, sampler and combined-image-sampler descriptors, the `sampler_mode` push
constant and shader branch, the `--sampler` flag, and the `hw` bench rows. `manual` was always
the default; the shipped kernel is unchanged.
