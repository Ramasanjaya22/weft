# Compare and make a visual sheet

`rdtx compare` prints bytes and PSNR for uncompressed, BC6H and the latent set, plus per-channel PSNR
and max error. Use `rdtx decode` for images.

## 1. Run compare

```sh
RDNA_LATENT_DATA=/path/to/data target/release/rdtx compare
```

Output sections:

- bytes: uncompressed RGBA8, BC6H (five textures), latent set (four BC1 + MLP), ratio to RGBA8.
- quality vs uncompressed: pooled PSNR and max abs for the latent set and BC6H.
- per channel: NTC dB, BC6H dB, NTC max abs for all 13 channels.

Measured numbers: [N-bytes-ntc](../reference/numbers.md#n-bytes-ntc),
[N-psnr-ntc](../reference/numbers.md#n-psnr-ntc),
[N-psnr-bc6h](../reference/numbers.md#n-psnr-bc6h),
[N-chan-normal](../reference/numbers.md#n-chan-normal).

Options: `--mip N`, `--path auto|scalar|coopmat`, `--band ROWS`, `--no-bc6-quality` (skip
the BC6H decode pass, keep its byte counts).

## 2. Decode views

```sh
target/release/rdtx decode --channels 1,2,3 --out base.ppm
target/release/rdtx decode --channels 8,9,10 --out normal.ppm
target/release/rdtx decode --channels 0,11,12 --out ao_rough_thick.ppm
```

For a half-resolution visual, pass `--width 2048 --height 2048`.

## 3. Build a sheet

```sh
magick base.ppm normal.ppm ao_rough_thick.ppm +append sheet.png
```

Or label each tile and stack two rows:

```sh
magick montage -label base base.ppm -label normal normal.ppm \
  -label 'ao / rough / thick' ao_rough_thick.ppm -tile 3x1 -geometry +4+4 sheet.png
```

The decoded values are linear channel values written directly to PPM; the sheet is for
spotting seams, missing islands and channel mix-ups, not for a calibrated comparison. For a
quantitative check use `compare` or `bakeoff`.
