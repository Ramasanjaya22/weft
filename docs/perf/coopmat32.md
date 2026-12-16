# coopmat32 measurements

> Occupancy update: the shipped kernel now uses a 12,168 B f32 palette grid and
> no `sD`, reports 32,768 B of LDS and runs two workgroups per CU at 6.75 ms.
> See `docs/perf/occupancy.md`; the numbers below are the previous budget.

Machine: AMD Radeon RX 9060 XT (Navi 44, RADV GFX1200, Mesa 26.3.1), Vulkan 1.4.363,
subgroup size 64, 64 KiB max compute shared memory. Data: `models/michel`, 4096x4096 mip 0.

Commands (`cargo run --release`):

```sh
cargo run --release -p latent-texture-cli -- bench --iterations 200
cargo run --release -p latent-texture-cli -- verify --tile 128
cargo run --release -p latent-texture-cli -- compare
```

Raw logs: `bench-after.txt`, `verify-after.txt`, `compare-after.txt`, `bench-before.txt`,
`compare-before.txt` in this directory.

## Bench (median of three 200-iteration runs)

```text
  path        out        gpu ms   wall ms   TFLOP/s  1080p ms latent MiB/s
  scalar      f32        30.813    30.827      6.69     3.808      649.8
  coopmat16   f32        24.944    24.948      8.26     3.083      802.7
  coopmat32   f32        11.541    11.543     17.86     1.426     1734.8
  coopmat32   f16        10.926    10.950     18.87     1.350     1832.6
  coopmat32   unorm8     10.578    10.580     19.49     1.307     1892.9
```

Before the change (same machine, `bench --iterations 10` from the earlier run):
scalar 35.629 ms, coopmat 25.215 ms, 1.41x. The new kernel is 2.16x over the legacy
cooperative-matrix kernel and 2.67x over scalar in the same process.

## Ablations

| variant | gpu ms (unorm8) | conclusion |
|---|---:|---|
| full | 10.578 | |
| sampling -> constant | 4.399 | sampling 6.18 ms |
| sampling + B constant | 4.255 | weight register load 0.14 ms |

Compute: 16.8M pixels x 12288 FLOP = 206.2 GFLOP. 206.2 / 4.255 ms = 48.5 TFLOP/s for the
f32-accumulating matvec pipeline, ~46% of the 106 TFLOP/s f16-accumulator peak.

## Accuracy

`verify --tile 128` now checks the requested tile, a 64x64 tile at (2032,2032) that
straddles 32x32 workgroup borders in both axes, and a 64x64 tile at mip 2:

```text
requested  (2048,2048) mip 0: coopmat vs CPU f32 0.000928, vs scalar 0.000436
straddle   (2032,2032) mip 0: coopmat vs CPU f32 0.000794, vs scalar 0.000399
other mip  (480,480)   mip 2: coopmat vs CPU f32 0.000858, vs scalar 0.000554
PASS
```

`compare` is unchanged: NTC 33.108 dB, max abs 0.991564, byte table unchanged.

## Rejected options

- f16 latent texels: 0.001047 vs CPU f32 at mip 2, over the 1e-3 bar; also slower.
- f16 accumulators: CPU f16-accum parity 0.002120, over the bar.
- Two workgroups per CU (shared memory <= 32 KiB): requires f16 latents or dropping the f32
  palette/bias state; the f16 variant fails accuracy and the restructured variant did not
  verify, so it is not shipped.
