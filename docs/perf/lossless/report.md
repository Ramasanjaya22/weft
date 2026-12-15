# Lossless mode: gates and size tables

Status: U1 (non-neural predictor) round-trips exactly but fails the size gate; U2 was not built.
Math and summary: [docs/LOSSLESS.md](../../LOSSLESS.md).

Machine: AMD Ryzen 7 5700X 8-Core Processor, 16 threads, Linux 6.18.66-2-cachyos-lts x86_64
Date: 2026-12-15
Encoder: rgbcx 0.1 Balanced (the encoder and setting of `ntc bakeoff`)
Build/run cap: `/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh`

## Gates

| gate | result | evidence |
|---|---|---|
| G1 lossless | PASS | 143 michel texel hashes (11 textures x 13 mips) and 39 tsnc hashes (3 x 13 mips) identical to reference BC decode, fresh process, 1 and 4 threads; `verify.log` |
| G2 size | FAIL | michel tuned 93,169,712 B vs zstd -19 split 69,755,581 B (+33.6%); test1 sources 31,010,005 B vs 17,372,774 B (+78.5%); Intel `test1.tsnc` is 27,963,545 B |
| G3 determinism | PASS | encode at 1 and 4 threads: 18 `.ntcl` files byte-identical (`cmp`); decode at 1 and 4 threads: all texel hashes identical; `verify.log` |
| G4 decode cost | measured | 2.96 to 3.92 s per 4096x4096 full chain, one CPU thread, median of 3; `verify.log` |
| G5 visual evidence | PASS | `sheet.png` (2088x4976), reference crop vs lossless crop vs abs-diff x16: largest crop difference 0 of 255 |

Win condition against Intel `test1.tsnc` (smaller file AND higher PSNR than `.tsnc` on the same sources): FAIL on size. Ours is 1.11x the size of `test1.tsnc` with higher PSNR (texel-exact vs BC1: 39.92 / 45.28 / 45.93 dB against TSNC 34.97 / 39.80 / 41.84 dB). Plain `zstd -19` split beats both on size (17,372,774 B) but keeps the BC VRAM size, which TSNC reduces.

## Full tables

rgbcx 0.1 Balanced. Sizes in bytes.

| texture | texels | raw BC | zstd raw | zstd split | ours spec | ours tuned | tuned endpoints / indices / predictor / header | free texels | PSNR vs source |
|---|---|---|---|---|---|---|---|---|---|
| michel-base | 22369621 | 11184824 | 6606939 | 5956982 | 15797982 | 10783387 | 5186290 / 5589169 / 7583 / 345 | 0 | 41.53 dB |
| michel-ao | 22369621 | 11184824 | 9344003 | 9003386 | 12016900 | 11190996 | 3242537 / 7937584 / 10556 / 319 | 1278048 | 48.81 dB |
| michel-displacement | 22369621 | 11184824 | 7895475 | 7405082 | 11754462 | 11219172 | 3195087 / 7971868 / 51898 / 319 | 954832 | 59.93 dB |
| michel-mask_r | 22369621 | 11184824 | 217967 | 226575 | 957498 | 850817 | 352502 / 483774 / 14222 / 319 | 21087680 | 81.11 dB |
| michel-mask_g | 22369621 | 11184824 | 9857777 | 9480234 | 12224346 | 11386165 | 3238384 / 8136894 / 10568 / 319 | 704144 | 48.52 dB |
| michel-metalness | 22369621 | 11184824 | 63590 | 72702 | 475104 | 449598 | 355027 / 80564 / 13688 / 319 | 22155136 | 115.61 dB |
| michel-normal_x | 22369621 | 11184824 | 10497546 | 10351385 | 12780948 | 11553668 | 3197196 / 8356127 / 26 / 319 | 87776 | 36.85 dB |
| michel-normal_y | 22369621 | 11184824 | 10402860 | 10184998 | 12673381 | 11554281 | 3197625 / 8356311 / 26 / 319 | 90272 | 36.90 dB |
| michel-normal_z | 22369621 | 11184824 | 9612114 | 9152246 | 12002593 | 11064264 | 2894413 / 8169506 / 26 / 319 | 562432 | 42.60 dB |
| michel-roughness | 22369621 | 11184824 | 7480341 | 7038183 | 11401299 | 10667118 | 3178950 / 7473985 / 13864 / 319 | 2558704 | 50.11 dB |
| michel-thickness | 22369621 | 11184824 | 904147 | 883808 | 2492109 | 2450246 | 526661 / 1811203 / 112063 / 319 | 20360304 | 60.82 dB |
| total | 246065831 | 123033064 | 72882759 | 69755581 | 104576622 | 93169712 | 28564672 / 64366985 / 234520 / 3535 | | |

| total | bytes | bits per texel | saved vs raw BC | vs zstd split |
|---|---|---|---|---|
| raw BC | 123033064 | 4.000 | 0.0% | +76.4% |
| zstd -19 raw | 72882759 | 2.370 | 40.8% | +4.5% |
| zstd -19 split | 69755581 | 2.268 | 43.3% | +0.0% |
| ours spec | 104576622 | 3.400 | 15.0% | +49.9% |
| ours tuned | 93169712 | 3.029 | 24.3% | +33.6% |

sheet.png: largest crop difference 0 of 255

| texture | texels | raw BC | zstd raw | zstd split | ours spec | ours tuned | tuned endpoints / indices / predictor / header | free texels | PSNR vs source |
|---|---|---|---|---|---|---|---|---|---|
| tsnc-diff | 22369621 | 11184824 | 7168538 | 6480067 | 14735089 | 12613934 | 7025489 / 5588052 / 48 / 345 | 0 | 39.92 dB |
| tsnc-norm | 22369621 | 11184824 | 4867278 | 4640584 | 10671845 | 9805532 | 4922439 / 4845440 / 37308 / 345 | 0 | 45.28 dB |
| tsnc-arm | 22369621 | 11184824 | 6935919 | 6252123 | 9676526 | 8590539 | 3108814 / 5455626 / 25754 / 345 | 0 | 45.93 dB |
| total | 67108863 | 33554472 | 18971735 | 17372774 | 35083460 | 31010005 | 15056742 / 15889118 / 63110 / 1035 | | |

| total | bytes | bits per texel | saved vs raw BC | vs zstd split |
|---|---|---|---|---|
| raw BC | 33554472 | 4.000 | 0.0% | +93.1% |
| zstd -19 raw | 18971735 | 2.262 | 43.5% | +9.2% |
| zstd -19 split | 17372774 | 2.071 | 48.2% | +0.0% |
| ours spec | 35083460 | 4.182 | -4.6% | +101.9% |
| ours tuned | 31010005 | 3.697 | 7.6% | +78.5% |

## Commands

```bash
# build and encode all sets at 4 and 1 threads, compare files, verify hashes
tools/lossless-gates.sh target/lossless <dir with default_mat_0_ref_*.bmp>

# decode timing and texel hashes at 1 and 4 threads
# see verify.sh in the run scratchpad; outputs are in verify.log
```

The visual sheet is produced by `ntc-lossless encode` into its output directory as `sheet.png`.
