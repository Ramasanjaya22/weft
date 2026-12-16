# Benchmark

`rdtx bench` measures a full 4096x4096 mip 0 decode with 16 output channels across paths and
output dtypes. Warm the GPU clock first: the RX 9060 XT takes about a second of continuous
load to ramp up, and a short `--iterations 1` run reports a slower cold number.

## 1. Warm run

```sh
RDNA_LATENT_DATA=/path/to/data target/release/rdtx bench --iterations 200
```

Run it three times and take the median. Measured warm medians:
scalar [N-bench-scalar](../reference/numbers.md#n-bench-scalar),
coopmat16 [N-bench-coop16](../reference/numbers.md#n-bench-coop16),
wide [N-bench-wide](../reference/numbers.md#n-bench-wide),
coopmat32 f32 [N-bench-coop32](../reference/numbers.md#n-bench-coop32),
f16 [N-bench-f16](../reference/numbers.md#n-bench-f16),
unorm8 [N-bench-unorm8](../reference/numbers.md#n-bench-unorm8).
Speedups: [N-speedup-scalar](../reference/numbers.md#n-speedup-scalar),
[N-speedup-coop16](../reference/numbers.md#n-speedup-coop16),
[N-speedup-wide](../reference/numbers.md#n-speedup-wide).

## 2. Cold run (for comparison only)

```sh
target/release/rdtx bench --iterations 1
```

Cold coopmat32 f32 is [N-bench-cold-coop32](../reference/numbers.md#n-bench-cold-coop32), about
8% slower than the warm median. Do not quote cold numbers as the kernel's throughput.

## 3. One path or one size

```sh
target/release/rdtx bench --path scalar --iterations 200
target/release/rdtx bench --path coopmat --iterations 200
target/release/rdtx bench --width 1920 --height 1080 --iterations 200
```

`--path auto` measures scalar, coopmat16, coopmat32-wide, coopmat32 f32, f16 and unorm8.
`TFLOP/s` counts `2 * 6144` MACs per pixel; `1080p ms` scales the full set by pixel count.
