# Lossless mode: predicted probabilities plus an exact residual

Status: the coding math and the lossless round trip work. The non-neural predictor (U1)
**fails the size gate**: it is 33.6% larger than `zstd -19` on split streams on michel. The
neural predictor (U2) was not built, because the gate says to stop there.

## What "lossless" means here

- The decoded texels equal the texels of the reference BC1/BC4 texture, every block, every mip.
  It is not lossless against the source image: BC1 and BC4 are lossy.
- It saves disk, download and streaming bytes. VRAM stays at the BC size, because the decoder
  rebuilds BC blocks at load time.
- Block bytes can differ from the source in one way only: an index may be replaced by another
  index that selects an identical palette entry.

## Math

Theory base: the predictor shape of AMD's Neural Texture Block Compression
(Fujieda and Harada 2024). NTBC is lossy. Here its predictions only set symbol
probabilities, and an entropy coder stores the exact block fields.

Per block: endpoints `E0, E1` (RGB565 for BC1, 8 bit for BC4), indices `n_i`, `i = 0..15`.
The predictor gives an endpoint mean `mu` per channel and a guessed colour `c_hat_i` per texel.

1. **Endpoints.** For each channel with largest value `q`,
   `P(E = v) = L(v + 1/2) - L(v - 1/2)`, `L` the logistic CDF with mean `mu` (in endpoint
   steps) and scale `s`, tails folded into `0` and `q`. `E0` and `E1` share `mu` and `s`.
2. **Indices** are coded after the endpoints, against the true palette `c_n`. The decoder
   already knows the four or eight colours, so the guess only has to choose among them.
3. **Index model.** `d_n = -||c_hat_i - c_n||^2`, `p = softmax(d / T)`,
   `q(n) = (1 - K eps) p(n) + eps`, `K` the palette size, `eps = 2^-12`.
4. **Free choices.** Palette entries that are equal as exact fractions (with equal alpha) are
   merged into one symbol whose probability is their sum, so the choice costs zero bits.
   Exact fractions make this hold for any interpolation rounding.
5. **No mode stream.** The BC1 and BC4 mode bit is `[E0 > E1]`, which the endpoints decide.
6. **Rate.** `Bits = -sum log2 P(E) - sum log2 q(n)`. `s` (per channel) and `T` are fitted per
   texture and mip by minimising it on up to 4096 blocks. Distortion is zero by construction.
7. **Coder.** Byte rANS with 16-bit frequencies. Every table that feeds it is built in
   integers (the exponential table comes from `sqrt` and multiply, which IEEE 754 rounds
   exactly), so encoder and decoder agree on any thread count.

### U1 predictor

A stored image with one texel per `2^shift x 2^shift` blocks, quantised to `bits` bits, and
bilinearly upsampled to `c_hat`. `mu` is the mean of `c_hat` over the block. The image is
coded as median-prediction residuals with rANS, or packed raw if that is smaller.

- "spec" is `shift = 0`, `bits = 8`: one texel per block, which is a quarter-resolution image.
- "tuned" picks the smallest of `shift` 0 to 2, `bits` 3, 4, 5, 6 or 8, and a constant
  predictor, per mip.

### File

```text
"NTCL" u8 version u8 format u8 mips
per mip: u32 width, u32 height, u8 shift, u8 bits, u8 s[channels], u8 T,
         then (u32 length, bytes) for the predictor image, endpoints and indices
```

## Reference encode

rgbcx 0.1, `Quality::Balanced`, the encoder and setting of `rdtx bakeoff`. michel is one BC1
(base colour) and ten BC4, 13 mips, 123,033,064 bytes: the bakeoff's `BC1+BC4 1/1 full chain`.
The `test1.tsnc` sources (`default_mat_0_ref_{diff,norm,arm}.bmp`) are one BC1 each, mips by a
2x2 box filter.

## Results

Run it: `tools/lossless-gates.sh <out> data/tsnc` (after `tools/fetch-data.sh` and the fetch
of the three BMPs; the BMP fetch option is in PR #17). Full tables:
[report.md](perf/lossless/report.md), [verify.log](perf/lossless/verify.log).

michel, all 11 textures and 13 mips:

| entry | bytes | bits per texel | saved vs raw BC | vs zstd split |
|---|---:|---:|---:|---:|
| raw BC | 123,033,064 | 4.000 | 0.0% | +76.4% |
| zstd -19 raw | 72,882,759 | 2.370 | 40.8% | +4.5% |
| zstd -19 split | 69,755,581 | 2.268 | 43.3% | 0.0% |
| ours, spec | 104,576,622 | 3.400 | 15.0% | +49.9% |
| ours, tuned | 93,169,712 | 3.029 | 24.3% | +33.6% |

The three `test1.tsnc` source textures against Intel's file. TSNC PSNR is `rdtx tsnc-quality`
(PR #17) with point latents; bilinear latents in brackets.

| entry | file bytes | PSNR diff / norm / arm (dB) | texel-exact vs BC? | decode cost | platform |
|---|---:|---|---|---|---|
| Intel test1.tsnc | 27,963,545 | 34.97 / 39.80 / 41.84 (36.21 / 39.80 / 42.27) | no | 0.74 ms GPU per 1440p frame at sample time (PR #16) | DX12; our Vulkan kernel on Linux |
| raw BC1 | 33,554,472 | 39.92 / 45.28 / 45.93 | yes | 0 | any |
| zstd -19 raw | 18,971,735 | 39.92 / 45.28 / 45.93 | yes | not measured | any |
| zstd -19 split | 17,372,774 | 39.92 / 45.28 / 45.93 | yes | not measured | any |
| ours, lossless mode (U1) | 31,010,005 | 39.92 / 45.28 / 45.93 | yes | 3.8 to 3.9 s per texture, one CPU thread | CPU, Linux |

**Win condition (smaller than test1.tsnc and higher PSNR): does not hold for ours.** Ours is
1.11 times the size of test1.tsnc, with higher PSNR. Plain `zstd -19` on split BC1 streams
does meet it (0.62 times the size), but like every row except TSNC it keeps the BC VRAM size,
which TSNC also reduces.

## Why U1 loses

- On BC1 index streams it gains nothing: michel base indices are 5,589,169 bytes against
  5,592,412 raw, `tsnc-diff` 5,588,052. A smooth image says nothing about which of four
  colours a texel takes inside its block.
- The stored image often costs more than it saves: the normal maps pick the constant
  predictor.
- The coder has no memory of repeats. `zstd` compresses `mask_r` and `metalness` to under
  230 kB; ours needs 450 to 850 kB.

To beat `zstd -19` split on michel, a U2 predictor has to remove at least a further 25.1% of
the tuned U1 total, model bytes included. Nothing measured here shows that it can.

## Not done

- U2 (neural predictor) and therefore the trained `s` and `T`.
- No context model over already decoded neighbours. It is outside the given math, and it is
  the obvious way to get the repeat and correlation gains that a stored predictor misses.

## Context-mixing coder

A second coder (`lab/context-mixer`) replaces the stored predictor with adaptive context models.
On a sample of the tune split it is 11.8% smaller than `brotli -q 11` split, but it decodes
at about 1.1 MB/s and was never run on holdout or michel. See
[cm-report.md](perf/lossless/cm-report.md).
