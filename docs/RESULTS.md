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
