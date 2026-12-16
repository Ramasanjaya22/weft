# TSNC on our own material: can ntc-rs compress it?

```sh
tools/fetch-bench-data.sh
RUSTFLAGS="-C target-cpu=native" cargo run --release -p ntc-cli --example tsnc_probe -- --data data
```

CPU only, about 36 minutes with 4 threads. Prototype: `crates/ntc-cli/examples/tsnc_probe.rs`.

Material: `polyhaven:brick_wall_09` (CC0, 2048x2048), the first 2K material in the manifest.
Recipe: TSNC "High", trained from random initialisation for 10,000 steps (`docs/TSNC-STUDY.md`).
All quality is mip 0 against the uncompressed 2048x2048 source, 13 channels, with the bakeoff's
rgbcx Balanced encoder and metrics. Bytes include the full mip chain.

| representation | bytes | PSNR (dB) | normal p99 (deg) |
|---|---:|---:|---:|
| BC1/BC4 2048^2, bakeoff layout | 30,758,376 | 45.282 | 2.88 |
| BC1/BC4 2048^2, constants dropped | 22,369,728 | 45.282 | 2.88 |
| BC1/BC4 1024^2, bakeoff layout | 7,689,704 | 34.440 | 19.83 |
| BC1/BC4 1148^2, constants dropped | 7,041,408 | 34.778 | 19.07 |
| **TSNC High** | **6,994,362** | **38.018** | **10.68** |
| BC1/BC4 1144^2, constants dropped | 6,986,368 | 34.763 | 19.12 |
| BC5 normal 2048^2 (z rebuilt) + rest 644^2 | 6,980,552 | 35.398 | 5.83 |

"Constants dropped" stores no texture for the three constant channels, so BC gets a higher
resolution for the same bytes.

## Verdict

**Win against the bakeoff's BC layout** (one resolution for every channel): at fewer bytes than
BC, +3.2 dB PSNR and normal p99 10.7 deg against 19.1 deg.

**The normal result does not survive a better BC layout.** Keeping normal x/y at full resolution
and rebuilding z in the shader gives p99 5.8 deg at slightly fewer bytes than TSNC. TSNC still
has 2.6 dB more PSNR there. This row was added after the TSNC result was seen. By the win rule
(higher PSNR and no worse p99), TSNC does not beat this layout.

Neither compressed option is close to full-resolution BC (45.3 dB, 2.9 deg) at 3.2x the bytes.

## Limits

- One material, one seed, one preset.
- 13 network outputs, where TSNC caps at 12.
- The port fixes the study's defects (same quantiser at export and in training, matching latent
  mip selection, no out-of-chain mips, rounding fp16, clamped output). The Adam race is absent on
  the CPU. Nothing was filed upstream.
- No decode-time measurement.
