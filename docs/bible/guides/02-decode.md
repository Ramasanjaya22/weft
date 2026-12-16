# Decode a texture

`rdtx decode` writes three selected material channels as PPM, PFM or EXR. Default channels are
`1,2,3` (base colour), default output is unorm8, default band is 128 rows.

## 1. Decode base colour

```sh
RDNA_LATENT_DATA=/path/to/data target/release/rdtx decode \
  --width 1024 --height 1024 --out atlas.ppm
```

Output: `atlas.ppm`, `channels: base_r, base_g, base_b`. Full 4096x4096 mip 0 with no
`--width/--height`:

```sh
target/release/rdtx decode --out full.ppm
```

## 2. Pick channels

Channel indices are in `crates/rdna-latent/src/material.rs` order:

```text
0 ao, 1 base_r, 2 base_g, 3 base_b, 4 displacement, 5 mask_r, 6 mask_g,
7 metalness, 8 normal_x, 9 normal_y, 10 normal_z, 11 roughness, 12 thickness
```

```sh
target/release/rdtx decode --channels 8,9,10 --out normal.ppm
target/release/rdtx decode --channels 0,11,12 --out ao_rough_thick.ppm
```

## 3. High-precision output

```sh
target/release/rdtx decode --channels 8,9,10 --out-dtype f32 --out normal.pfm
target/release/rdtx decode --out base.exr
```

`.pfm` and `.exr` force f32 output. `--out-dtype unorm8` is the default because it writes
218 MB for the 4096^2 set instead of 872 MB as f32.

## 4. Time the stages

```sh
target/release/rdtx decode --timing 5 --out atlas.ppm
```

Reports median [min, max] over 5 runs: GPU decode (sampling + MLP + writeback), GPU pack +
staging copy, and CPU wall times for setup, command recording, submit, fence wait, readback
and total. Numbers: [N-decode-gpu](../reference/numbers.md#n-decode-gpu),
[N-decode-pack](../reference/numbers.md#n-decode-pack),
[N-decode-total](../reference/numbers.md#n-decode-total).

## 5. Path and band options

- `--path auto|scalar|coopmat`: `auto` picks coopmat32 when available.
- `--mip N`: sample latent mip N (0 is full resolution).
- `--band ROWS`: rows per dispatch (default 128). A downscaled decode or a size not divisible
  by 32 falls back to the legacy kernel, which writes f32 only.
