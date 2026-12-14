# Measured results

Machine: AMD Radeon RX 9060 XT (Navi 44, RDNA4, `RADV GFX1200`), Vulkan 1.4.363, driver
26.3.1, subgroup size 64. Data: `models/michel` from the upstream sample, full set.

Commands:

```sh
tools/fetch-data.sh
cargo run --release -p ntc-cli -- probe
cargo run --release -p ntc-cli -- verify --tile 128
cargo run --release -p ntc-cli -- compare
cargo run --release -p ntc-cli -- bench --iterations 10
```

## Probe

`VK_KHR_cooperative_matrix` is advertised. Selected configuration:

```text
M   N   K   A        B        C        Result   Sat  Scope     Stages
16  16  16  FLOAT16  FLOAT16  FLOAT32  FLOAT32  false SUBGROUP  COMPUTE
```

`maxPushConstantsSize` 256, `maxStorageBufferRange` 4294967295, `timestampPeriod` 10,
`shaderFloat16` true, `storageBuffer16BitAccess` true.

## verify --tile 128

64x64 and 128x128 tiles both pass; the 128x128 tile at (2048, 2048), mip 0:

```text
CPU f32 vs f16-weights/f32-accum : max 0.000737
CPU f32 vs f16-accum             : max 0.002120
GPU scalar vs CPU f32            : max 0.000737
GPU scalar vs CPU wire           : max 0.000000
GPU coopmat vs CPU f32           : max 0.000928
GPU coopmat vs CPU wire          : max 0.000436
GPU coopmat vs GPU scalar        : max 0.000436
PASS: all GPU/CPU comparisons under 1e-3 in the material domain
```

The 256x256 tile at the same origin measured 0.000943 (scalar) and 0.000942 (coopmat)
against CPU f32, and 0.000437 coopmat vs scalar.

## compare

```text
device      : AMD Radeon RX 9060 XT (RADV GFX1200) (coopmat: VK_KHR_cooperative_matrix: fp16 A/B, f32 C/D, 16x16x16, subgroup scope, compute stage)
set         : michel, 4096x4096 mip 0

bytes (whole material set, all mips + mlp):
  representation                      bytes    ratio
  uncompressed RGBA8              447392580    1.000
  BC6H (5 textures)               111848220    4.000
  NTC (4 BC1 + mlp)                27985800   15.986

quality vs uncompressed RGBA8:
  representation   PSNR dB    max abs
  NTC               33.108   0.991564
  BC6H              29.122   0.936218

  channel           NTC dB   BC6H dB    NTC max
  ao                35.400    32.038   0.821273
  base_r            34.232    32.184   0.547929
  base_g            35.102    32.584   0.370043
  base_b            36.878    40.455   0.225418
  displacement      40.337    42.374   0.573156
  mask_r            48.117    42.837   0.369123
  mask_g            35.270    37.089   0.819902
  metalness         48.299    44.446   0.369676
  normal_x          28.320    22.440   0.640630
  normal_y          27.153    22.468   0.759010
  normal_z          30.653    26.948   0.554214
  roughness         33.827    38.631   0.642036
  thickness         40.854    37.575   0.991564
```

PSNR is `10*log10(1/MSE)` over channel values in `[0,1]`; max abs is per channel over the
4096x4096 mip 0 set. The NTC number uses the cooperative-matrix path.

## bench --iterations 10

Full 4096x4096 mip 0 decode, 13 material channels, output 832 MiB:

```text
  path         gpu ms    wall ms   1080p ms material MiB/s   latent MiB/s      iters
  scalar       35.629     35.790      4.404      23351.5          562.0         10
  coopmat      25.215     25.286      3.116      32996.2          794.1         10

coopmat speedup over scalar: 1.41x
```

`gpu ms` is one dispatch measured by Vulkan timestamp queries; `1080p ms` scales the full
set by pixel count. `material MiB/s` counts 13 f32 channels written; `latent MiB/s` counts
the four BC1 mips and the MLP bytes consumed.

## Container numbers (asserted by the parser tests)

```text
tex0_0.bc1 / tex1_0.bc1 : 11,184,844 bytes, 4096x4096, header 20, 11 declared mips, 13 present
tex2_0.bc1 / tex3_0.bc1 :  2,796,236 bytes, 2048x2048, header 20, 10 declared mips, 12 present
mlp_0.bin               : 23,640 bytes, checksum 0xb93e88faafd6c40f (raw parse)
tex0.tex_bin            : 89,478,516 bytes, 4096x4096, 13 mips, payload 89,478,484
tex0.bc6                : 22,369,644 bytes, 4096x4096, 10 declared levels, 12 present
```

## Measurement notes (review follow-up)

### BC6H is 8 bits per texel, not 16

A BC6H block is 16 bytes for 4x4 texels: **1 byte per texel = 8 bpp**. The uncompressed
source is RGBA8 (4 bytes per texel = 32 bpp). The byte table's `447,392,580 / 111,848,220 =
4.000` is exactly that 4:1 ratio. BC6H is an HDR endpoint format with no alpha; it cannot be
expected to be near-lossless on a 32-bpp source. The 29.122 dB overall number is consistent
with a 4:1 fixed-rate block codec on high-frequency material channels.

### Where the three base-colour channels actually come from

`material.rs` maps `baseColor = (d3.g, d3.b, d4.r)`:

| material channel | texture | component |
|---|---|---|
| base_r (1) | tex3 | g |
| base_g (2) | tex3 | b |
| base_b (3) | tex4 | r |

So base_b is **not** the third channel of tex3. The BC6H table below is per texture; it
reproduces the compare numbers exactly and shows that within tex3 the three BC6H channels
are 26.9-32.6 dB, while tex4.r is 40.5 dB:

```text
tex  ch  mean    std     grad     BC6 dB   BC6 max
tex0 r   0.0379  0.1521  0.00383  37.575   0.919005
tex0 g   0.0201  0.0808  0.00076  42.837   0.368415
tex0 b   0.6883  0.2623  0.03415  37.089   0.907012
tex1 r   0.5292  0.0595  0.00784  42.374   0.546044
tex1 g   0.0201  0.0809  0.00068  44.446   0.368415
tex1 b   0.5952  0.1358  0.02393  38.631   0.704450
tex2 r   0.6879  0.2619  0.03354  32.038   0.936218
tex2 g   0.5002  0.1699  0.12868  22.440   0.719085
tex2 b   0.5003  0.1707  0.12725  22.468   0.771301
tex3 r   0.9287  0.0959  0.07376  26.948   0.544474
tex3 g   0.3283  0.1439  0.03950  32.184   0.696533
tex3 b   0.1998  0.1128  0.03696  32.584   0.538203
tex4 r   0.0860  0.0660  0.02792  40.455   0.249939
tex4 g   0.0000  0.0000  0.00000    inf     0.000000
tex4 b   0.0000  0.0000  0.00000    inf     0.000000
```

`grad` is the mean absolute horizontal + vertical neighbour difference over the 16.7M
texels. The ordering is monotone in detail: tex2.g/b (normal detail, grad 0.128) at 22.4 dB,
tex3.r (normal.z, grad 0.0738) at 26.9 dB, tex3.g/b (grad 0.0395/0.0370) at 32.2/32.6 dB,
tex4.r (grad 0.0279) at 40.5 dB. The 8 dB gap is texture content, not a channel order bug.

### BC6H decoder validation

The decoder is `bcn-decode` 0.1.0 (MIT/Apache, spec-derived, no unsafe). The new
`crates/ntc-core/tests/bc6h_validation.rs` builds a mode-15 UF16 block whose endpoints are
the only non-zero fields, so the result is hand-computable: with E1 delta zero and all
indices zero every texel equals `(E0 * 31) >> 6` as a half bit pattern. It asserts:

- `E0 = [0x8000, 0x0000, 0xFFFF]` decodes to `[1.5, 0.0, 65504.0]` for all 16 texels;
- `E0 = [0, 0, 0]` decodes to zero; `E0 = [0x8000; 3]` decodes to 1.5;
- `E0 = [0x7FFF, 0x0001, 0x4000]` matches the independently computed `finish` values;
- the real `tex4.bc6` decodes green and blue to exactly 0.0 over a 4096x128 band while red
  is non-zero, which would fail on any channel swap.

All three tests pass. The BC6H number did not move: it is a content result, not a decoder
bug.

### NTC coverage and the 0.99 max error

The strict latent coverage test is `u + offset_x <= 1` and `v + offset_y <= 1` for all four
latent planes (`tex3` has the largest offset, 5 texels at 4096). Out of **16,777,216**
texels, **16,736,281 are inside** and **40,935 are outside** (right 5 columns plus bottom 5
rows, minus the overlap). The shader clamps to edge, so outside texels are still decoded and
counted; they are not a skipped region.

Whole-texture NTC PSNR is **33.108141 dB** over 218,103,808 channel samples. Excluding the
40,935 outside texels: **33.122215 dB** over 217,571,653 samples. The outside border alone is
29.448006 dB over 532,155 samples. The headline 33.108 is the whole texture; dropping the
border changes it by +0.014 dB.

The 0.99 max abs is the thickness channel at texel **(2414, 3959)**, UV
**(0.58947754, 0.96667480)**, which is **inside** the covered region (outside starts at
y >= 4091 / v >= 0.99866). Reference 0.992157, NTC estimate 0.000593, error 0.991564. The
top five thickness errors are all inside:

```text
(2414,3959) uv (0.58947754,0.96667480) ref 0.992157 est 0.000593 err 0.991564 inside
(3912,4084) uv (0.95520020,0.99719238) ref 0.992157 est 0.000657 err 0.991500 inside
(2415,3960) uv (0.58972168,0.96691895) ref 0.992157 est 0.001721 err 0.990435 inside
(3911,4083) uv (0.95495605,0.99694824) ref 0.988235 est 0.001780 err 0.986455 inside
(4079,3719) uv (0.99597168,0.90808105) ref 0.980392 est 0.125956 err 0.854436 inside
```

Thickness is a near-binary mask (mostly 0, sharp 1 regions). The BC1 latent at 4:1 plus the
MLP misses a thin high-value island; that is a real codec error, not a UV-border clamp.
