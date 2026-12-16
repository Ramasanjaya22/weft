# Read, bench and measure a `.tsnc`

Intel's TSNC ships a model as one `.tsnc` bundle: fp16 network plus four BC1 latent chunks.
rdna-latent reads, writes and CPU-decodes it, runs a Vulkan kernel on it, and scores it against
the source BMPs.

## 1. Fetch the fixture

```sh
tools/fetch-tsnc.sh
```

Downloads Intel `tests/data/test1.tsnc` (Git LFS, 28 MB) into `data/tsnc/test1.tsnc`.
With `--references`, also pulls the three 4096^2 source BMPs (201 MB):

```sh
tools/fetch-tsnc.sh --references
```

## 2. Inspect and CPU-decode

```rust
let tsnc = rdna_latent::tsnc::Tsnc::open("data/tsnc/test1.tsnc")?;
let channels = tsnc.output_channels();
let (w, h, rgba) = tsnc.decode_mip(0)?;
let sample = tsnc.decode_sample(0.5, 0.5, 0);
let bytes = tsnc.to_bytes();
```

The parser enforces packed chunks and the version 2 layout; see
[reference/formats.md](../reference/formats.md).

## 3. Time a 2560x1440 frame

```sh
target/release/rdtx tsnc-bench \
  --file data/tsnc/test1.tsnc --width 2560 --height 1440 \
  --warmup 30 --runs 5 --out tsnc-out
```

It prints GPU time for three views (plane, mip0 1:1, mip0 random) and three kernels
(latent fetch only, decode f16 accum, decode f32 accum), resident bytes against BC1/BC7/RGBA8
images with the same outputs, and `plane.png` (GPU f32 acc | CPU | 32x difference).
Measured: [N-tsnc-plane-f16](../reference/numbers.md#n-tsnc-plane-f16),
[N-tsnc-vram](../reference/numbers.md#n-tsnc-vram),
[N-tsnc-vram-bc1](../reference/numbers.md#n-tsnc-vram-bc1).

Limits: compute only, no rasterisation or material shading, point sampling, one mip per
latent, sample buffer read from memory. The f16 accumulator matches Intel's FMA path but
exceeds the 1e-3 latent-set bar ([N-tsnc-gpu-cpu-f16](../reference/numbers.md#n-tsnc-gpu-cpu-f16));
f32 accumulation is 0.000001 ([N-tsnc-gpu-cpu-f32](../reference/numbers.md#n-tsnc-gpu-cpu-f32)).

## 4. Measure quality against the source BMPs

```sh
target/release/rdtx tsnc-quality \
  --file data/tsnc/test1.tsnc \
  --reference data/tsnc/default_mat_0_ref_diff.bmp \
  --reference data/tsnc/default_mat_0_ref_norm.bmp \
  --reference data/tsnc/default_mat_0_ref_arm.bmp
```

Prints PSNR of point-latent and bilinear-latent CPU decode next to BC1 of the same sources.
Measured: [N-tsnc-q-diff](../reference/numbers.md#n-tsnc-q-diff),
[N-tsnc-q-norm](../reference/numbers.md#n-tsnc-q-norm),
[N-tsnc-q-arm](../reference/numbers.md#n-tsnc-q-arm).
