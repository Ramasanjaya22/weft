# Two coopmat32 workgroups per CU

Goal: decode a neural-compressed material set with zero runtime shader changes.

The previous 32x32 kernel declared 58,264 B of shared memory (58,368 B as RADV
reports it), so only one 256-thread workgroup ran per CU. This note records the
budget variants that were measured on the way to two workgroups on the RX 9060
XT (RADV GFX1200, 65,536 B per CU), michel 4096x4096 mip 0.

## Budget by variant

```text
variant                 LDS computed   RADV     workgroups/CU   f32 ms
wide f32 texels            58,264 B   58,368 B        1          11.254
u8 texels (rejected)       32,830 B   33,792 B        1          11.28
palette + no sD            32,216 B   32,768 B        2           6.751
```

The wide variant is the previous budget: `sTexR/G/B` three f32 planes of 2,826
texels each (33,912 B), the three row-replicated bias matrices (9,216 B), the
cooperative-matrix staging `sA0 + sAH + sD` (2,304 + 8,448 + 4,352 B) and 32 B
of scalars. RADV rounds 58,264 B to 58,368 B (57 KiB).

### Step 1: u8 texels (measured, rejected)

Three planes of 2,826 u8 texels are 8,478 B, which brings the computed total to
32,830 B. RADV still reports 33,792 B (33 KiB), so it is still one workgroup;
the bench is 11.28 ms f32. It also fails the accuracy bar: the staged values are
not bit-identical to the f32 window. `p0` and `p1` are exact multiples of
1/255, but the interpolants `p2 = (2p0+p1)/3` and `p3 = (p0+2p1)/3` are not.
Rounding them to u8 changes a latent by up to 0.5/255 = 0.00196, which the MLP
amplifies:

```text
tile                         f32 window   u8 window    per-channel max (u8)
(2048,2048) mip 0             0.000928    0.004962    0.0014 0.0011 0.0009 0.0007 0.0018 0.0001 0.0015
                                                    0.0001 0.0017 0.0016 0.0011 0.0020 0.0050
(2032,2032) border straddle   0.000794    0.005439    0.0014 0.0009 0.0007 0.0007 0.0017 0.0001 0.0015
                                                    0.0001 0.0014 0.0013 0.0011 0.0017 0.0054
(480,480) mip 2               0.000858    0.004815    0.0019 0.0012 0.0012 0.0007 0.0019 0.0008 0.0019
                                                    0.0008 0.0023 0.0015 0.0041 0.0020 0.0048
```

So step 1 does not reach two workgroups and does not meet the 1e-3 bar; it was
reverted.

### Step 2: f32 palettes + no sD (shipped)

The f32 palette grid is 234 blocks x (4 palettes x RGB f32 + one index word) =
234 x 52 B = **12,168 B** (`sPal` 11,232 B + `sPalIdx` 936 B). The palette
arithmetic is the same f32 path as before, so the latents stay bit-exact.
Layer 2 now stores f32 straight to the output buffer and narrows to an f16
accumulator in `sAH` for f16/unorm8, so the 4,352 B `sD` is gone. `sBX0/sBY0/
sNBX` add 48 B. Total:

```text
sPal + sPalIdx            12,168 B
sB0 + sB1 + sB2            9,216 B
sA0 + sAH                  2,304 + 8,448 B
sSX0/sSY0/sBX0/sBY0/sNBX      80 B
total                     32,216 B  (RADV reports 32,768 B = 32 KiB)
```

The palette grid removes 21,744 B (33,912 -> 12,168), `sD` removes 4,352 B,
the block-origin arrays add 48 B: 58,264 - 21,744 - 4,352 + 48 = **32,216 B**.
RADV rounds to exactly 32 KiB, so two workgroups fit in the 64 KiB CU budget.

## Bench (median of three 200-iteration runs)

```text
  path          out        gpu ms   wall ms   TFLOP/s  1080p ms latent MiB/s
  scalar        f32        30.951    30.956      6.66     3.825      646.9
  coopmat16     f32        25.019    25.025      8.24     3.092      800.3
  coopmat32-wide f32       11.254    11.255     18.32     1.391     1779.2
  coopmat32     f32         6.751     6.756     30.54     0.834     2966.0
  coopmat32     f16         6.861     6.863     30.05     0.848     2918.4
  coopmat32     unorm8      6.650     6.657     31.00     0.822     3011.0
```

`coopmat32` is 1.67x faster than the previous budget (11.254 -> 6.751 ms) and
3.68x faster than coopmat16. The new kernel needs the region to be a multiple of
32 for the direct f32 store; other sizes fall back to the legacy kernel.

## Verify

Both the wide and palette kernels keep the exact f32 palette/decode math:

```text
tile                         wide       palette    palette vs scalar
(2048,2048) mip 0            0.000928   0.000928   0.000436
(2032,2032) border straddle  0.000794   0.000794   0.000399
(480,480) mip 2              0.000858   0.000858   0.000554
```

`compare` is unchanged at 33.108 dB, max 0.991564.

## unorm8 decode default

`decode` now defaults to `--out-dtype unorm8`: the GPU output buffer is 218 MB
for the 4096x4096 set instead of 872 MB as f32. The readback converts to f32
for the image writers; `--out-dtype f32` keeps full precision for PFM/EXR.
At two workgroups the kernel is no longer write-limited (6.650 vs 6.751 ms),
but the smaller buffer and readback remain. `verify` and `compare` stay f32.
A full 4096x4096 decode with the default unorm8 and with `--out-dtype f32`
produces PPM files that differ by at most 1 byte in 0.87% of bytes (439,325 of
50,331,648), which is the expected 8-bit quantization.
