# Numbers

Every measured number in this bible lives here. Chapters link to a row instead of
copying the value. Rows marked **re-run** were run on this machine on 2026-12-15
at commit `10de0d3` through
`/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh` (`--gpu` for
GPU commands), with `$WEFT_DATA` pointing at the fetched michel data and the Intel
`.tsnc` fixture. Rows marked **cited** come from a merged PR body or a doc in the
repo and were not re-run.

Hardware for every re-run row: AMD Radeon RX 9060 XT (Navi 44, RDNA4, `RADV
GFX1200`), Vulkan 1.4.363, driver 26.3.1, subgroup 64, 64 KiB compute shared
memory. Data: `models/michel`, 4096x4096, 13 channels.

## Device and containers

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-device"></a>N-device | GPU | AMD Radeon RX 9060 XT (RADV GFX1200) | `weft probe` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-subgroup"></a>N-subgroup | subgroup size | 64 | `weft probe` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-extensions"></a>N-extensions | extensions | 248 | `weft probe` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-coop-configs"></a>N-coop-configs | cooperative matrix configurations | 20 | `weft probe` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-coop-selected"></a>N-coop-selected | selected cooperative matrix | 16x16x16, fp16 A/B, f32 C/D, subgroup, compute | `weft probe` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-mlp-size"></a>N-mlp-size | `mlp_0.bin` size | 23640 bytes | `weft mlp-info` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-mlp-dims"></a>N-mlp-dims | MLP dims raw / padded | 13 -> 64 -> 64 -> 13 / 16 -> 64 -> 64 -> 16 | `weft mlp-info` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-mlp-checksum"></a>N-mlp-checksum | MLP checksum | 0xb93e88faafd6c40f | `weft mlp-info` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-latent-payload"></a>N-latent-payload | base latent payload, four planes | 8388608 bytes at mip 0 | `weft mlp-info` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tests"></a>N-tests | workspace tests | 44 passed, 0 failed | `cargo test --release --workspace -- --nocapture` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |

## Size and quality (`weft compare`)

Command: `weft compare`. Hardware and date as above.

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-bytes-uncompressed"></a>N-bytes-uncompressed | uncompressed RGBA8 | 447392580 bytes | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-bytes-bc6h"></a>N-bytes-bc6h | BC6H, five textures | 111848220 bytes, ratio 4.000 | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-bytes-ntc"></a>N-bytes-ntc | latent set, four BC1 + MLP | 27985800 bytes, ratio 15.986 | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-psnr-ntc"></a>N-psnr-ntc | latent-set PSNR, pooled 13 channels | 33.108 dB | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-max-ntc"></a>N-max-ntc | latent-set max abs error | 0.991564 (thickness) | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-psnr-bc6h"></a>N-psnr-bc6h | BC6H PSNR | 29.122 dB | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-max-bc6h"></a>N-max-bc6h | BC6H max abs error | 0.936218 | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-chan-ao"></a>N-chan-ao | ao PSNR latent set / BC6H | 35.400 / 32.038 dB | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-chan-base"></a>N-chan-base | base_r / base_g / base_b PSNR latent set | 34.232 / 35.102 / 36.878 dB | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-chan-normal"></a>N-chan-normal | normal_x / normal_y / normal_z PSNR latent set | 28.320 / 27.153 / 30.653 dB | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-chan-rough"></a>N-chan-rough | roughness PSNR latent set / BC6H | 33.827 / 38.631 dB | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-chan-thick"></a>N-chan-thick | thickness PSNR latent set / BC6H | 40.854 / 37.575 dB | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-chan-metal"></a>N-chan-metal | metalness PSNR latent set / BC6H | 48.299 / 44.446 dB | `weft compare` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |

## Decode throughput (`weft bench`)

Warm: median of three `weft bench --iterations 200` runs (full 4096x4096 mip 0,
16 output channels). Cold: one `weft bench --iterations 1` run.

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-bench-scalar"></a>N-bench-scalar | scalar f32 | 28.921 ms, 7.13 TFLOP/s | `weft bench --iterations 200` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-bench-coop16"></a>N-bench-coop16 | coopmat16 f32 | 22.969 ms, 8.97 TFLOP/s | `weft bench --iterations 200` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-bench-wide"></a>N-bench-wide | coopmat32-wide f32 | 11.022 ms, 18.70 TFLOP/s | `weft bench --iterations 200` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-bench-coop32"></a>N-bench-coop32 | coopmat32 f32 | 6.215 ms, 33.12 TFLOP/s | `weft bench --iterations 200` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-bench-f16"></a>N-bench-f16 | coopmat32 f16 | 6.403 ms, 32.15 TFLOP/s | `weft bench --iterations 200` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-bench-unorm8"></a>N-bench-unorm8 | coopmat32 unorm8 | 6.259 ms, 32.85 TFLOP/s | `weft bench --iterations 200` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-speedup-scalar"></a>N-speedup-scalar | coopmat32 speedup over scalar | 4.65x | `weft bench --iterations 200` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-speedup-coop16"></a>N-speedup-coop16 | coopmat32 speedup over coopmat16 | 3.70x | `weft bench --iterations 200` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-speedup-wide"></a>N-speedup-wide | coopmat32 speedup over wide | 1.77x | `weft bench --iterations 200` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-bench-cold-coop32"></a>N-bench-cold-coop32 | cold coopmat32 f32 | 6.697 ms | `weft bench --iterations 1` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-bench-cold-scalar"></a>N-bench-cold-scalar | cold scalar f32 | 31.070 ms | `weft bench --iterations 1` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-decode-gpu"></a>N-decode-gpu | decode GPU, sampling+MLP+writeback | 11.173 [9.231, 13.291] ms | `weft decode --timing 5` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-decode-pack"></a>N-decode-pack | decode GPU, pack+staging copy | 2.450 [2.355, 2.575] ms | `weft decode --timing 5` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-decode-total"></a>N-decode-total | decode loop wall total | 36.743 [34.996, 38.195] ms | `weft decode --timing 5` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-decode-setup"></a>N-decode-setup | job setup CPU wall | 14.291 [13.692, 15.306] ms | `weft decode --timing 5` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |

## Accuracy cross-checks (`weft verify`)

Max abs error in the material domain. Command: `weft verify --tile 128`.

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-verify-f16w"></a>N-verify-f16w | CPU f32 vs f16 weights/f32 accum | 0.000737 | `weft verify --tile 128` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-verify-f16a"></a>N-verify-f16a | CPU f32 vs f16 accum | 0.002120 | `weft verify --tile 128` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-verify-scalar"></a>N-verify-scalar | GPU scalar vs CPU f32 | 0.000737 | `weft verify --tile 128` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-verify-wire"></a>N-verify-wire | GPU scalar vs CPU wire | 0.000000 | `weft verify --tile 128` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-verify-coop"></a>N-verify-coop | GPU coopmat vs CPU f32 | 0.000928 | `weft verify --tile 128` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-verify-coop-scalar"></a>N-verify-coop-scalar | GPU coopmat vs GPU scalar | 0.000436 | `weft verify --tile 128` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-verify-straddle"></a>N-verify-straddle | border-straddle tile coopmat vs CPU | 0.000794 | `weft verify --tile 128` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-verify-mip2"></a>N-verify-mip2 | mip 2 tile coopmat vs CPU | 0.000858 | `weft verify --tile 128` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |

## Bake-off (`weft bakeoff --markdown`)

michel 4096x4096, mip 0 quality against full-resolution `tex_bin`; bytes and
quality are stable, timing cells move between runs.

| id | representation | bytes | ratio | PSNR dB | normal p99 deg | BBGR | encode ms | decode ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| <a id="n-bake-bc1-quarter"></a>N-bake-bc1-quarter | BC1+BC4 1/4 full chain | 7689704 | 58.181 | 24.809 | 61.83 | 0.9213 | 174.6 | 0 (TMU) |
| <a id="n-bake-ntc"></a>N-bake-ntc | Intel NTC shipped | 27985800 | 15.986 | 33.108 | 21.36 | 0.8561 | n/a | 6.098 |
| <a id="n-bake-ft"></a>N-bake-ft | Intel NTC, fine-tuned here | 27985800 | 15.986 | 33.891 | 19.83 | 0.8675 | n/a | 6.088 |
| <a id="n-bake-bc1-half"></a>N-bake-bc1-half | BC1+BC4 1/2 full chain | 30758376 | 14.545 | 28.838 | 35.66 | 0.8607 | 625.9 | 0 (TMU) |
| <a id="n-bake-bc1-mip0"></a>N-bake-bc1-mip0 | BC1+BC4 1/1 mip 0 only | 92274688 | 4.848 | 42.594 | 5.85 | 0.9363 | 1619.3 | 0 (TMU) |
| <a id="n-bake-bc1-full"></a>N-bake-bc1-full | BC1+BC4 1/1 full chain | 123033064 | 3.636 | 42.594 | 5.85 | 0.9363 | 2465.7 | 0 (TMU) |
| <a id="n-bake-uncomp"></a>N-bake-uncomp | uncompressed RGBA8 | 447392420 | 1.000 | inf | 0.00 | 1.0000 | 0.0 | 0 |

All rows: command `weft bakeoff --markdown`, commit 10de0d3, RX 9060 XT,
2026-12-15 re-run. The fine-tuned row's `+1.196 dB` mean-of-lanes gain (all
texels) and `+1.11 dB` held-out gain are **cited** from PR #7 / PR #11 and
`data/michel/bc1_mip/README.md` (not re-trained here).

## TSNC (`.tsnc`)

Fixture: Intel `tests/data/test1.tsnc`, 3 textures of 4096x4096 with 13 mips,
network 12 -> 16 -> 16 -> 9, ReLU, latents 4096/4096/2048/2048. Frame: 2560x1440
= 3686400 samples, 30 warm-up + median of 5.

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-tsnc-plane-fetch"></a>N-tsnc-plane-fetch | plane, latent fetch only | 0.503 ms | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-plane-f16"></a>N-tsnc-plane-f16 | plane, decode f16 accum | 0.774 ms | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-plane-f32"></a>N-tsnc-plane-f32 | plane, decode f32 accum | 0.796 ms | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-mip0-f16"></a>N-tsnc-mip0-f16 | mip0 1:1, decode f16 accum | 0.769 ms | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-random-f16"></a>N-tsnc-random-f16 | mip0 random, decode f16 accum | 1.604 ms | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-vram"></a>N-tsnc-vram | TSNC resident buffers | 27963456 bytes (26.67 MiB) | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-vram-bc1"></a>N-tsnc-vram-bc1 | BC1 images, same outputs | 33619968 bytes (32.06 MiB) | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-vram-bc7"></a>N-tsnc-vram-bc7 | BC7 images, same outputs | 67239936 bytes (64.12 MiB) | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-vram-rgba"></a>N-tsnc-vram-rgba | RGBA8 images, same outputs | 268566528 bytes (256.12 MiB) | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-gpu-cpu-f16"></a>N-tsnc-gpu-cpu-f16 | plane GPU vs CPU, f16 accum | 0.005236 max abs | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-gpu-cpu-f32"></a>N-tsnc-gpu-cpu-f32 | plane GPU vs CPU, f32 accum | 0.000001 max abs | `weft tsnc-bench` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-f32-cost"></a>N-tsnc-f32-cost | price of f32 over f16, plane view | 0.771 vs 0.737 ms (+4.6%); second run +0.037 ms (+5.1%) | `weft tsnc-bench` | af68729 | RX 9060 XT | 2026-12-16 re-run |
| <a id="n-tsnc-acc-gate"></a>N-tsnc-acc-gate | accuracy gate, f32 vs the 1e-3 bar | 0.000001 max abs, 5236x better than f16 | `tools/check-tsnc-accuracy.sh` | af68729 | RX 9060 XT | 2026-12-16 re-run |
| <a id="n-tsnc-q-diff"></a>N-tsnc-q-diff | diff PSNR point / bilinear / BC1 | 34.97 / 36.21 / 39.92 dB | `weft tsnc-quality --reference ...` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-q-norm"></a>N-tsnc-q-norm | norm PSNR point / bilinear / BC1 | 39.80 / 39.80 / 45.28 dB | `weft tsnc-quality --reference ...` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-q-arm"></a>N-tsnc-q-arm | arm PSNR point / bilinear / BC1 | 41.84 / 42.27 / 45.93 dB | `weft tsnc-quality --reference ...` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-f16-mip0"></a>N-tsnc-f16-mip0 | test fixture mip 0 f16 accum error | 0.007040 | `cargo test --release --workspace -- --nocapture` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |
| <a id="n-tsnc-f16-mip3"></a>N-tsnc-f16-mip3 | test fixture mip 3 f16 accum error | 0.004906 | `cargo test --release --workspace -- --nocapture` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |

## Route A rate-distortion (`weft rd`)

Materials `polyhaven:brick_wall_09` (rows `N-rd-*`) and `polyhaven:metal_plate_02` (rows `N-rd2-*`),
2048x2048, mip 0, all 13 channels, re-run on 2026-12-16.
Bundles trained by `lab/spv-dispatch` (Intel's kernels on this GPU, 10,000 iterations except
PREVIEW), scored by `weft rd`. Bytes are the `.tsnc` file size. Reproduce with
`lab/spv-dispatch/rd.sh`.

| id | point | value | source |
|---|---|---|---|
| <a id="n-rd-preview"></a>N-rd-preview | TSNC PREVIEW, 100 iterations | 3,715,259 B, 29.962 dB, normal p99 30.90 deg | `weft rd` |
| <a id="n-rd-low"></a>N-rd-low | TSNC LOW | 3,715,259 B, 35.183 dB, normal p99 16.25 deg | `weft rd` |
| <a id="n-rd-medium"></a>N-rd-medium | TSNC MEDIUM | 6,470,075 B, 37.505 dB, normal p99 11.88 deg | `weft rd` |
| <a id="n-rd-high"></a>N-rd-high | TSNC HIGH | 6,994,363 B, 37.912 dB, normal p99 11.01 deg | `weft rd` |
| <a id="n-rd-train"></a>N-rd-train | training wall time, LOW / MEDIUM / HIGH | 349 s / 770 s / 810 s | `spv-dispatch train` |
| <a id="n-rd-bc5-floor"></a>N-rd-bc5-floor | BC5 normal 2048^2 + rest 256^2 | 5,810,952 B, 33.528 dB, normal p99 5.83 deg | `weft rd` |
| <a id="n-rd-bd-bc14"></a>N-rd-bd-bc14 | BD-rate, TSNC against BC1/BC4 | -61.9% at equal PSNR, -70.3% at equal normal p99 | `weft rd`, piecewise cubic, 3 TSNC points |
| <a id="n-rd-bd-bc5"></a>N-rd-bd-bc5 | BD-rate, TSNC against the BC5 layout | -44.1% at equal PSNR; -1.3% at equal normal p99, +4.2% and +13.0% with sparser BC5 samples | `weft rd`, piecewise cubic |
| <a id="n-rd2-low"></a>N-rd2-low | `metal_plate_02`, TSNC LOW (PREVIEW: 29.851 dB, 21.18 deg) | 3,715,259 B, 37.132 dB, normal p99 19.56 deg | `weft rd` |
| <a id="n-rd2-medium"></a>N-rd2-medium | `metal_plate_02`, TSNC MEDIUM | 6,470,075 B, 40.040 dB, normal p99 5.57 deg | `weft rd` |
| <a id="n-rd2-high"></a>N-rd2-high | `metal_plate_02`, TSNC HIGH | 6,994,363 B, 40.409 dB, normal p99 5.02 deg | `weft rd` |
| <a id="n-rd2-bc5-floor"></a>N-rd2-bc5-floor | `metal_plate_02`, BC5 normal 2048^2 + rest 256^2; best BC5-layout PSNR is 34.825 dB at rest 1024^2 | 5,810,952 B, 30.200 dB, normal p99 2.07 deg | `weft rd` |
| <a id="n-aw-points"></a>N-aw-points | `brick_wall_09`, metric-aware loss scale, PREVIEW / LOW / MEDIUM / HIGH | 27.605 dB 26.92 deg / 33.978 dB 12.43 deg / 35.249 dB 9.24 deg / 35.745 dB 8.37 deg, same bytes as N-rd-* | `weft rd`, one run per point, 2026-12-17 |
| <a id="n-aw-bd"></a>N-aw-bd | `brick_wall_09`, metric-aware, BD-rate of TSNC | BC1/BC4: -21.8% at equal PSNR, -73.5% at equal normal p99; BC5 layout: -16.9% at equal PSNR, -5.4% at equal normal p99 | `weft rd`, piecewise cubic, 3 TSNC points |
| <a id="n-aw2-points"></a>N-aw2-points | `metal_plate_02`, metric-aware loss scale, PREVIEW / LOW / MEDIUM / HIGH | 24.340 dB 19.25 deg / 33.155 dB 3.78 deg / 36.021 dB 3.17 deg / 35.906 dB 3.07 deg | `weft rd`, one run per point, 2026-12-17 |
| <a id="n-aw2-bd"></a>N-aw2-bd | `metal_plate_02`, metric-aware, BD-rate of TSNC | BC1/BC4: -5.8% at equal PSNR, -71.4% at equal normal p99; BC5 layout: -42.7% at equal PSNR, -7.3% at equal normal p99 (p99 overlap 3.07..3.78 deg only) | `weft rd`, piecewise cubic |
| <a id="n-aw-train"></a>N-aw-train | training wall time, LOW / MEDIUM / HIGH, after RDNA4 tuning | 219 s / 270 s / 263 s | `spv-dispatch train` |
| <a id="n-ho-low-high"></a>N-ho-low-high | held-out, LOW / HIGH, Intel scale then fix, PSNR dB / normal p99 deg / FLIP | aerial_rocks_02: 30.126/33.11/0.0812, 32.433/24.00/0.0603; fix 28.773/29.88/0.0969, 31.239/19.76/0.0704. blue_painted_planks: 33.266/21.37/0.0596, 35.195/17.14/0.0537; fix 29.417/15.43/0.0764, 31.366/10.96/0.0593. brushed_concrete: 36.651/10.35/0.0461, 39.417/6.57/0.0318; fix 32.017/6.62/0.0662, 34.135/4.47/0.0407. green_metal_rust: 44.934/2.41/0.0222, 47.284/1.35/0.0135; fix 37.376/0.64/0.0292, 39.996/0.64/0.0240 | `weft rd --flip`, one run per point, 2026-12-17 |
| <a id="n-ho-bd"></a>N-ho-bd | held-out, BD-rate against the BC5 layout, PSNR / normal p99 / FLIP; "above" or "below" means every TSNC point is outside the BC5 range | Intel scale: aerial -29.4% / +30.3% / -34.4%; blue above / +96.8% / above; concrete above / +126.1% / -51.3%; rust -46.5% / below / -42.9%. Fix: aerial -6.7% / +7.7% / -6.7%; blue -46.3% / +2.7% / -39.4%; concrete +36.6% / +4.6% / -3.9%; rust below / +168.6% / +184.0% | `weft rd --flip`, piecewise cubic over LOW and HIGH |
| <a id="n-l2-bc5"></a>N-l2-bc5 | `aerial_rocks_02`, BC5 layout normal 1448^2 + rest 512^2, the point nearest TSNC LOW in bytes | 3,672,696 B, 28.808 dB, normal p99 30.15 deg, FLIP 0.0995 | `weft rd --flip`, 2026-12-17 |
| <a id="n-rd2-bd"></a>N-rd2-bd | `metal_plate_02`, BD-rate of TSNC | BC1/BC4: -72.4% at equal PSNR, +70.1% at equal normal p99; BC5 layout: TSNC above its whole PSNR range, +221.9% at equal normal p99 | `weft rd`, piecewise cubic |

## Kernel shader stats

Command: `RADV_DEBUG=shaders,shaderstats,nocache MESA_SHADER_CACHE_DISABLE=true
weft verify --tile 128` (first five) and `... weft tsnc-bench` (TSNC variants).
Values are RADV's `*** SHADER STATS ***` report. Commit 10de0d3, RX 9060 XT,
2026-12-15 re-run.

| id | kernel | VGPRs | SGPRs | spilled SGPRs / VGPRs | LDS bytes | scratch | code size | instructions | subgroups/SIMD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| <a id="n-isa-scalar"></a>N-isa-scalar | scalar (`decode.comp`) | 144 | 108 | 3112 / 0 | 0 | 0 | 122612 | 18134 | 10 |
| <a id="n-isa-pack"></a>N-isa-pack | pack (`pack.comp`) | 12 | 108 | 0 / 0 | 0 | 0 | 2836 | 541 | 32 |
| <a id="n-isa-coop16"></a>N-isa-coop16 | coopmat16 (`decode_coopmat.comp`) | 120 | 108 | 0 / 0 | 9216 | 0 | 5992 | 1003 | 8 |
| <a id="n-isa-coop32"></a>N-isa-coop32 | coopmat32 (`decode_coopmat32.comp`) | 96 | 108 | 0 / 0 | 32768 | 0 | 5684 | 939 | 8 |
| <a id="n-isa-wide"></a>N-isa-wide | coopmat32-wide (`decode_coopmat32_wide.comp`) | 96 | 108 | 0 / 0 | 58368 | 0 | 8824 | 1497 | 4 |
| <a id="n-isa-tsnc-fetch"></a>N-isa-tsnc-fetch | TSNC latent fetch only | 36 | 108 | 0 / 0 | 0 | 0 | 2628 | 484 | 32 |
| <a id="n-isa-tsnc-f16"></a>N-isa-tsnc-f16 | TSNC decode, f16 accum | 48 | 108 | 5 / 0 | 0 | 0 | 6024 | 978 | 32 |
| <a id="n-isa-tsnc-f32"></a>N-isa-tsnc-f32 | TSNC decode, f32 accum | 48 | 108 | 5 / 0 | 0 | 0 | 8120 | 1247 | 32 |

## Validation

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-validation"></a>N-validation | validation errors per run | 0; before the memory-model fix on 2026-12-24, 3 x `VUID-VkShaderModuleCreateInfo-pCode-08740` | `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation weft verify --tile 64` | 10de0d3 | RX 9060 XT | 2026-12-15 re-run |

## Cited from PR bodies and repo docs (not re-run)

| id | metric | value | source |
|---|---|---|---|
| <a id="n-cited-hwsampler"></a>N-cited-hwsampler | hardware BC1 sampler vs manual | 9.44 ms vs 11.40 ms; max error 0.005010 / 0.003925 / 0.007872 | PR #4, `docs/perf/rejected-hw-sampler.md` |
| <a id="n-cited-gate"></a>N-cited-gate | feature-grid shared-head gate | 24.99 dB vs 30.65 bar; normal p99 57.07 deg vs 37.79 | PR #5, `docs/GATE.md` |
| <a id="n-cited-blockgate"></a>N-cited-blockgate | block-parameter gate | packed baseColor 26.82 dB vs rgbcx 35.98 dB | PR #8, `docs/GATE.md` |
| <a id="n-cited-lds"></a>N-cited-lds | LDS budget before occupancy change | 58264 B computed / 58368 B RADV, one workgroup/CU; after 32216 B / 32768 B, two/CU | PR #6, `docs/perf/occupancy.md` |
| <a id="n-cited-ft"></a>N-cited-ft | fine-tune mean-of-lanes gain | +1.196 dB all texels, +1.11 dB held-out at identical bytes | PR #7, PR #11, `data/michel/bc1_mip/README.md` |
| <a id="n-cited-results"></a>N-cited-results | earlier bench --iterations 200 (median of 3) | scalar 30.951, coopmat16 25.019, wide 11.254, coopmat32 6.751 ms | `docs/RESULTS.md` |
| <a id="n-lossless-g1"></a>N-lossless-g1 | lossless G1, texel hashes identical to reference BC decode | 143 michel + 39 tsnc, PASS | PR #21, `docs/perf/lossless/report.md` |
| <a id="n-lossless-michel"></a>N-lossless-michel | lossless G2, michel: ours tuned vs zstd -19 split | 93,169,712 B vs 69,755,581 B (+33.6%) | PR #21, `docs/perf/lossless/report.md` |
| <a id="n-lossless-test1"></a>N-lossless-test1 | lossless G2, test1 sources: ours tuned vs Intel `test1.tsnc` | 31,010,005 B vs 27,963,545 B (+10.9%) | PR #21 owner comment |
| <a id="n-lossless-cm-size"></a>N-lossless-cm-size | context-mixing coder vs brotli -11 split, 1/8 tune sample | -11.80% (BC1 -6.56%, BC4 -12.47%) | `docs/perf/lossless/cm-report.md` |
| <a id="n-lossless-cm-speed"></a>N-lossless-cm-speed | context-mixing coder decode speed, one thread | 1.11 MB/s against a 3 MB/s gate | `docs/perf/lossless/cm-report.md` |
| <a id="n-probe-tsnc"></a>N-probe-tsnc | own-material TSNC High, `brick_wall_09` 2K | 6,994,362 B, 38.018 dB, normal p99 10.68 deg | commit `fb34391`, `docs/TSNC-PROBE.md` |
| <a id="n-probe-bc"></a>N-probe-bc | same material, BC1/BC4 1024^2 bakeoff layout | 7,689,704 B, 34.440 dB, normal p99 19.83 deg | commit `fb34391`, `docs/TSNC-PROBE.md` |
| <a id="n-probe-bc-dropped"></a>N-probe-bc-dropped | same material, BC1/BC4 1148^2, constants dropped | 7,041,408 B, 34.778 dB, normal p99 19.07 deg | commit `fb34391`, `docs/TSNC-PROBE.md` |
| <a id="n-probe-bc5"></a>N-probe-bc5 | same material, BC5 normal 2048^2 + rest 644^2 | 6,980,552 B, 35.398 dB, normal p99 5.83 deg | commit `fb34391`, `docs/TSNC-PROBE.md` |
| <a id="n-corpus"></a>N-corpus | corpus, 36 materials: raw BC, zstd -19 split, lossless U1 | 1,384,125,776 B / 682,784,629 B / 978,333,936 B | PR #20, `docs/CORPUS.md` |
| <a id="n-cited-lanelod"></a>N-cited-lanelod | lane 12 PSNR with thickness fed as LOD | 42.1 dB drops to 32.0 dB | `prototypes/finetune-probe/README.md` |

## README re-run (2026-12-17, commit `6e6bcb5`)

Fresh run for the README visuals and tables on `brick_wall_09` (Poly Haven, 2048x2048, 13
channels) and the michel fixture, RX 9060 XT (RADV GFX1200), through `run-capped.sh`
(`--gpu` for GPU commands). Reproduce:

```sh
weft compress --material data/corpus/polyhaven/brick_wall_09 --preset high --out /tmp/rd/brick_high.tsnc
weft rd --material brick_wall_09 --tsnc low=... --tsnc medium=... --tsnc high=... \
    --channels "$(cat /tmp/rd/brick_high.channels)" --bc-sides 2048 --bc5 2048:724,2048:512 --flip \
    | node tools/rd-chart.mjs docs/img/rd-brick.svg
weft bench --iterations 200
weft verify --tile 128
weft tsnc-bench --out /tmp/rd/bench
weft compare
```

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-readme-enc"></a>N-readme-enc | encoder on brick_wall_09, LOW / MEDIUM / HIGH | 3,715,327 B / 271.1 s, 6,470,207 B / 334.0 s, 6,994,495 B / 262.8 s | `weft compress` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-readme-rd-brick"></a>N-readme-rd-brick | TSNC LOW / MEDIUM / HIGH, PSNR / normal p99 / FLIP | 35.354 dB / 15.64 deg / 0.0600; 37.574 / 11.70 / 0.0498; 37.900 / 11.06 / 0.0478 | `weft rd --flip` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-readme-rd-bc5"></a>N-readme-rd-bc5 | BC5 layout normal 2048^2 + rest 724^2 / 512^2, same material | 7,347,712 B, 35.624 dB / 5.83 deg / 0.0486; 6,466,312 B, 34.948 dB / 5.83 deg / 0.0573 | `weft rd --flip` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-readme-rd-bd"></a>N-readme-rd-bd | BD-rate, TSNC against the BC5 layout, 3 TSNC points | -46.3% at equal PSNR, -20.4% at equal FLIP; normal p99 loses | `weft rd --flip` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-readme-bench"></a>N-readme-bench | 4096^2 x 16 decode, warm median of 200 | scalar 29.416 ms / 7.01 TFLOP/s; coopmat16 23.105 / 8.92; wide 11.188 / 18.43; coopmat32 f32 6.362 / 32.40; f16 6.540 / 31.52; unorm8 6.365 / 32.39 | `weft bench --iterations 200` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-readme-speedup"></a>N-readme-speedup | coopmat32 speedup over scalar / coopmat16 / wide | 4.62x / 3.63x / 1.76x | `weft bench --iterations 200` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-readme-verify"></a>N-readme-verify | GPU coopmat vs CPU f32, main tile | 0.000928 max abs, PASS (bar 1e-3) | `weft verify --tile 128` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-readme-tsnc-plane"></a>N-readme-tsnc-plane | sample-time decode, 2560x1440 plane, median | latent fetch 0.421 ms; f16 acc 0.602 ms; f32 acc 0.637 ms | `weft tsnc-bench` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-readme-tsnc-acc"></a>N-readme-tsnc-acc | plane view max abs GPU vs CPU | f16 acc 0.005236; f32 acc 0.000001 | `weft tsnc-bench` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-readme-compare"></a>N-readme-compare | michel fitted set size and quality | 27,985,800 B vs 447,392,580 B (15.986x); 33.108 dB PSNR | `weft compare` | 6e6bcb5 | RX 9060 XT | 2026-12-17 re-run |

## Gap-closing experiments (2026-12-17, branch `experiment/close-gaps` on `6e6bcb5`)

RX 9060 XT (RADV GFX1200), through `run-capped.sh` (`--gpu` for GPU commands). Commands as in
the preceding section, plus `weft compress --preset ultra|wide` and the fixed-point SPIR-V
build (`tools/build-encoder-spirv.sh`).

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-fix-det"></a>N-fix-det | deterministic encoder, LOW 10,000 iterations, two runs | bit-identical, sha256 `54e4de6a685c8863b227f9e0…`, 105.0 s and 105.6 s | `weft compress --preset low` twice | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-fix-quality"></a>N-fix-quality | brick_wall_09 LOW, fixed-point vs before, PSNR / normal p99 / FLIP | 35.265 dB / 15.90 deg / 0.0608 vs 35.354 / 15.64 / 0.0600 | `weft rd --flip` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-fix-speed"></a>N-fix-speed | LOW training wall time, fixed-point vs before | 105.0 s vs 271.1 s (2.58x) | `weft compress --preset low` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-fix-ultra"></a>N-fix-ultra | ULTRA preset (`[1,1,1,1]`), brick_wall_09 | 11,188,799 B, 38.975 dB, normal p99 9.51 deg, FLIP 0.0423, 335.2 s | `weft compress --preset ultra`; `weft rd --flip` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-fix-boost"></a>N-fix-boost | normal-boost screen, LOW downscale, 2000 iterations, K=2/4/8 | 34.781/15.11/0.0668; 34.756/13.49/0.0685; 33.975/13.40/0.0766 (PSNR dB / normal p99 deg / FLIP) | `weft compress --normal-boost`; `weft rd --flip` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-fix-input"></a>N-fix-input | 96x64 grey (1 channel) and 96x64 RGB+mask (3 channels), PREVIEW | 15,923 B each, padded to 128x128, decompressed PNG 96x64, `.dims` = `96 64` | `weft compress --texture`; `weft decompress` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-fix-wide"></a>N-fix-wide | WIDE preset (64-wide SiLU, latents as HIGH), brick_wall_09 | 7,002,303 B, 38.218 dB, normal p99 10.61 deg, FLIP 0.0477, 666.0 s | `weft compress --preset wide`; `weft rd --flip` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |

## Fixed encoder rerun (2026-12-17, branch `experiment/close-gaps`)

brick_wall_09, 2048x2048, all 13 channels, RX 9060 XT, after the deterministic fixed-point shader
and Adam dispatch fix; `weft rd --flip` and `weft compress`.

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-fix-low"></a>N-fix-low | TSNC LOW, PSNR / normal p99 / FLIP, training | 35.265 dB / 15.90 deg / 0.0608, 105.0 s | `weft compress --preset low`; `weft rd --flip` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-fix-medium"></a>N-fix-medium | TSNC MEDIUM, PSNR / normal p99 / FLIP, training | 37.540 dB / 11.82 deg / 0.0497, 253.0 s | `weft compress --preset medium`; `weft rd --flip` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-fix-high"></a>N-fix-high | TSNC HIGH, PSNR / normal p99 / FLIP, training | 37.881 dB / 11.12 deg / 0.0475, 256.8 s | `weft compress --preset high`; `weft rd --flip` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-fix-bd"></a>N-fix-bd | BD-rate of fixed TSNC against the BC5 layout, 3 TSNC points | -45.2% at equal PSNR, -17.9% at equal FLIP, normal p99 loses | `weft rd --flip` | experiment/close-gaps | RX 9060 XT | 2026-12-17 re-run |

| <a id="n-bc5-heldout"></a>N-bc5-heldout | BC5 layout normal 2048^2 + rest 724^2 on the held-out four, PSNR / normal p99 | aerial_rocks_02 31.466 dB / 11.36 deg; blue_painted_planks 29.189 / 5.05; brushed_concrete 33.934 / 1.86; green_metal_rust 44.102 / 0.02 | `weft rd --material M --bc-sides 2048 --bc5 2048:724` | main | RX 9060 XT | 2026-12-17 |

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-exp-low-pref"></a>N-exp-low-pref | brick_wall_09 LOW --prefer-normals | 33.711 dB / 12.65 deg / FLIP 0.0842, 123.9 s | `weft compress --preset low --prefer-normals`; `weft rd --flip` | experiment/normal-p99 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-exp-ultra-pref"></a>N-exp-ultra-pref | brick_wall_09 ULTRA --prefer-normals | 11,188,799 B, 35.805 dB / 8.04 deg / FLIP 0.0536, 288.0 s | `weft compress --preset ultra --prefer-normals`; `weft rd --flip` | experiment/normal-p99 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-exp-xy-low"></a>N-exp-xy-low | brick_wall_09 LOW --normal-xy | 3,715,225 B, 34.036 dB / 17.31 deg / FLIP 0.0690, 114.3 s | `weft compress --preset low --normal-xy`; `weft rd --normal-xy --flip` | experiment/normal-p99 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-exp-xy-pref"></a>N-exp-xy-pref | brick_wall_09 LOW --normal-xy --prefer-normals | 3,715,225 B, 33.721 dB / 12.00 deg / FLIP 0.0667, 133.2 s | `weft compress --preset low --normal-xy --prefer-normals`; `weft rd --normal-xy --flip` | experiment/normal-p99 | RX 9060 XT | 2026-12-17 re-run |
| <a id="n-exp-zxy-post"></a>N-exp-zxy-post | normal_z rebuilt from decoded x/y, p99 before -> after | HIGH 11.12 -> 11.72; ULTRA 9.51 -> 10.30; LOW boost-4 13.49 -> 13.81 deg | `weft rd --normal-xy` | experiment/normal-p99 | RX 9060 XT | 2026-12-17 re-run |

| id | metric | value | command | commit | hardware | date |
|---|---|---|---|---|---|---|
| <a id="n-ext-np"></a>N-ext-np | direct normal plane linear4, p99 on six materials vs BC5 floor | brick 5.50 vs 5.83; metal 1.42 vs 2.07; aerial 9.78 vs 11.36; blue 3.85 vs 5.05; concrete 1.19 vs 1.86; rust 0.02 vs 0.02 deg; mip0 5,242,880 B | `weft normal-plane --method linear4` | experiment/normal-plane | RX 9060 XT | 2026-12-17 |
| <a id="n-ext-bundle"></a>N-ext-bundle | extended LOW + linear4 normal plane on brick_wall_09 vs BC5 layout 9,087,752 B | 8,958,220 B, 36.527 dB / 5.50 deg / FLIP 0.0384 vs BC5 36.398 dB / 5.83 deg / FLIP 0.0413 | `weft rd --normal-plane`; `weft normal-plane --method linear4` | experiment/normal-plane | RX 9060 XT | 2026-12-17 |
| <a id="n-ext-angular"></a>N-ext-angular | angular-optimized 3-bit BC4 vs rgbcx (brick_wall_09 mip0) | 5.92-5.96 deg vs 5.83 deg (PSNR 39.06-39.10 vs 39.05) | `weft normal-plane --method angular` | experiment/normal-plane | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-sweep"></a>N-np03-sweep | brick_wall_09 mip0 adaptive upgrade fraction (BC4 3-bit + linear4 on the worst blocks): fraction, plane bytes, p99 | 0.00 4,227,072 B 5.83 deg; 0.05 4,279,500 B 5.69; 0.10 4,331,928 B 5.51; 0.15 4,384,360 B 5.48; 0.20 4,436,788 B 5.49; 1.00 5,275,648 B 5.50 | `weft normal-plane --method adaptive --upgrade-frac ...` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-chain"></a>N-np03-chain | NP03 plane, full 12-level mip chain, 2048x2048, 10% upgraded vs BC5 normal chain | 5,775,947 B vs 5,592,432 B (+3.28%); 15% upgraded 5,845,855 B (+4.53%) | `weft normal-plane --method np03` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-brick"></a>N-np03-brick | extended LOW + NP03 on brick_wall_09, full chain, vs BC5 layout 2048/1088 | 9,491,172 B, 37.360 dB / 5.62 deg / FLIP 0.0339 vs 9,538,912 B, 36.439 dB / 5.83 deg / 0.0399 | `tools/np03-eval.sh`; `weft normal-plane --method np03`; `weft rd --normal-plane --flip` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-metal"></a>N-np03-metal | same on metal_plate_02 | 9,491,172 B, 39.012 dB / 1.42 deg / 0.0188 vs 9,538,912 B, 35.010 dB / 2.07 deg / 0.0259 | `tools/np03-eval.sh`; `weft normal-plane --method np03`; `weft rd --normal-plane --flip` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-aerial"></a>N-np03-aerial | same on aerial_rocks_02 | 9,491,172 B, 35.128 dB / 10.14 deg / 0.0444 vs 9,538,912 B, 32.985 dB / 11.36 deg / 0.0587 | `tools/np03-eval.sh`; `weft normal-plane --method np03`; `weft rd --normal-plane --flip` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-blue"></a>N-np03-blue | same on blue_painted_planks | 9,491,172 B, 36.210 dB / 3.92 deg / 0.0397 vs 9,538,912 B, 30.907 dB / 5.05 deg / 0.0580 | `tools/np03-eval.sh`; `weft normal-plane --method np03`; `weft rd --normal-plane --flip` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-concrete"></a>N-np03-concrete | same on brushed_concrete | 9,491,172 B, 39.568 dB / 1.41 deg / 0.0261 vs 9,538,912 B, 35.316 dB / 1.86 deg / 0.0390 | `tools/np03-eval.sh`; `weft normal-plane --method np03`; `weft rd --normal-plane --flip` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-rust"></a>N-np03-rust | same on green_metal_rust (PSNR loss, normal tie) | 9,491,172 B, 45.708 dB / 0.02 deg / 0.0145 vs 9,538,912 B, 46.662 dB / 0.02 deg / 0.0183 | `tools/np03-eval.sh`; `weft normal-plane --method np03`; `weft rd --normal-plane --flip` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-gpu"></a>N-np03-gpu | NP03 Vulkan decode vs CPU reference, 12 levels per material, worst max abs error | 0.000006 (aerial_rocks_02), 0.000000 on the other five; bar 1e-3 | `weft normal-plane --verify-gpu` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-det"></a>N-np03-det | NP03 encode run twice, sha256 prefix per material | brick 886fcf6a3eab, metal b428fac51646, aerial 180df8be0f69, blue 845adb339e14, concrete 3253c351aa59, rust d5c9753bf4cf; each pair bit-identical | `tools/np03-eval.sh` | experiment/np03-adaptive | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-bench"></a>N-np03-bench | NP03 Vulkan decode of one 2048x2048 level to unit normals (200 dispatches, GPU timestamps): 1D dispatch vs 8x8 2D dispatch; whole 12-level chain | level 0: 283.3 us -> 205.9 us (-27%, 20.4 Gtexel/s); chain 373.3 us -> 296.2 us (0.296 ms); a one-float output also ran 275.7 us, so the kernel is not write-bound | `weft normal-plane --bench-gpu` | experiment/np03-bench-medium | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-sample"></a>N-np03-sample | TSNC LOW base decode at 2560x1440, plane view, f32 accumulation, median GPU time | 0.633 ms (f16 accumulation 0.598 ms, latent fetch only 0.409 ms) | `weft tsnc-bench --file brick_wall_09_low_nn.tsnc --runs 15` | experiment/np03-bench-medium | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-rust-med"></a>N-np03-rust-med | green_metal_rust, MEDIUM base without normals + NP03 vs BC5 layout points above it | 12,245,956 B, 47.853 dB / 0.02 deg / FLIP 0.0109 vs 12,589,472 B (2048/1448), 48.438 dB / 0.02 deg / 0.0163 and 12,130,872 B (2048/1400), 48.230 dB | `weft rd --tsnc MED_NP03=... --normal-plane --bc5 2048:1400,2048:1448 --flip` | experiment/np03-bench-medium | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-fused"></a>N-np03-fused | fused NP03 fetch in the TSNC kernel, extra GPU time over the base decode (f32 acc, f32 out), 2560x1440, six materials | plane view +0.127 to +0.129 ms (+16.7% to +17.1%); mip0 1:1 +0.132 to +0.141 ms (+17.4% to +18.7%); mip0 random +1.026 to +1.058 ms (+80.8% to +85.4%); brick plane view 0.757 -> 0.886 ms | `weft tsnc-bench --file BASE.tsnc --normal-plane NP.np --runs 15` | feat/np03-fused-fetch | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-fused-id"></a>N-np03-fused-id | fused output vs separate passes, levels 0-3, six materials | TSNC channels max abs 0.000000, normals max abs 0.000000 (bit-identical) | `weft tsnc-bench --file BASE.tsnc --normal-plane NP.np --runs 15` | feat/np03-fused-fetch | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-base-reg"></a>N-np03-base-reg | base kernel with NORMALS = 0 after the change, plane view f32 acc, six bundles | 0.630 to 0.634 ms (before: 0.633 ms), GPU vs CPU max abs 0.000000 | `weft tsnc-bench --file BASE.tsnc --runs 15` | feat/np03-fused-fetch | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-fused-early"></a>N-np03-fused-early | fused NP03 fetch issued before the network, f32 out, extra GPU time over the base decode, six materials | plane view +0.128 to +0.133 ms (+16.9% to +17.6%); mip0 1:1 +0.144 to +0.157 ms (+18.9% to +20.7%); mip0 random +0.297 to +0.335 ms (+23.5% to +27.1%), was +1.026 to +1.058 ms (+80.8% to +85.4%) with the fetch after the network | `weft tsnc-bench --file BUNDLE.tsncx --runs 15` | feat/tsnx-container-packed | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-fused-packed"></a>N-np03-fused-packed | fused NP03 normal with unorm8 output (one snorm2x16 word for nx, ny), extra GPU time, six materials | plane view +0.127 to +0.146 ms (+20.2% to +23.2%); mip0 1:1 +0.137 to +0.157 ms (+22.0% to +25.2%); mip0 random +0.252 to +0.274 ms (+31.1% to +34.6%); brick plane view 0.630 -> 0.771 ms | `weft tsnc-bench --file BUNDLE.tsncx --runs 15` | feat/tsnx-container-packed | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-fused-packed-id"></a>N-np03-fused-packed-id | packed fused output against the base unorm8 decode and the f32 fused normal, six materials | 0 TSNC words differ; normal x and y within 0.000015 of f32 (bar 1/32767 = 0.000031) | `weft tsnc-bench --file BUNDLE.tsncx --runs 15` | feat/tsnx-container-packed | RX 9060 XT | 2026-12-17 |
| <a id="n-np03-layout"></a>N-np03-layout | random mip0 extra, f32 out, brick_wall_09: mask and prefix interleaved vs separate arrays; block words fetched but not decoded | 1.047 ms interleaved vs 1.026 to 1.058 ms separate (no change); fetch without decode 1.208 ms (memory latency, not decode) | `weft tsnc-bench --file BUNDLE.tsncx --runs 15` | feat/tsnx-container-packed | RX 9060 XT | 2026-12-17 |
| <a id="n-tsnx-size"></a>N-tsnx-size | .tsncx of brick_wall_09 LOW without normals + NP03 | 9,491,297 B = 3,715,225 B tsnc + 5,775,947 B plane + 125 B container; every one of the six materials gives the same size | `weft container pack`; `weft container info` | feat/tsnx-container-packed | RX 9060 XT | 2026-12-17 |
| <a id="n-tsnx-rd"></a>N-tsnx-rd | six materials scored from the .tsncx at 9,491,297 B vs the BC5 layout 2048/1088 at 9,538,912 B | same PSNR, p99 and FLIP as the separate files: brick 37.360 dB / 5.62 deg / 0.0339; metal 39.012 / 1.42 / 0.0188; aerial 35.128 / 10.14 / 0.0444; blue 36.210 / 3.92 / 0.0397; concrete 39.568 / 1.41 / 0.0261; rust 45.708 / 0.02 / 0.0145; unpack gives the original files byte for byte | `tools/np03-eval.sh` | feat/tsnx-container-packed | RX 9060 XT | 2026-12-17 |
| <a id="n-slice-import"></a>N-slice-import | weft import, 4K brick_wall_001 (Poly Haven CC0) JPG folder -> one .tsncx, preset LOW | 14,856,587 B, 10 channels, 193.0 s training, 30 s JPG decode before it | `weft import --material slice/assets --out slice/material.tsncx --preset low` | feat/godot-slice | RX 9060 XT | 2026-12-17 |
| <a id="n-slice-godot"></a>N-slice-godot | Godot 4.8 slice, 4096², 10 outputs: GPU decode, readback/upload, frame time at 1280x720 vsync off | compute 34.971 ms, transfer 143.638 ms, decode total 178.609 ms; frame avg 0.357 ms / median 0.310 / p95 0.631 / p99 1.152 ms; fps avg 2802 | `godot --path slice --display-driver x11 --rendering-driver vulkan`; `slice/out/metrics.json` | feat/godot-slice | RX 9060 XT | 2026-12-17 |
| <a id="n-slice-psnr"></a>N-slice-psnr | Godot decoded textures vs source RGB (every 8th texel) and vs CPU reference decode | source: base 32.12, normal 27.14, arm 35.11 dB; Godot vs CPU: base 101.94, normal 97.93, arm 99.44 dB | `godot --path slice`; `weft decompress` | feat/godot-slice | RX 9060 XT | 2026-12-17 |
| <a id="n-slice-vram"></a>N-slice-vram | slice GPU memory, three 4096² RGBA8 textures + network/latent buffers | 201,326,592 B textures + 14,858,864 B network = 216,185,456 B | `slice/out/metrics.json` | feat/godot-slice | RX 9060 XT | 2026-12-17 |
| <a id="n-slice-bc5"></a>N-slice-bc5 | 4K brick_wall_001 LOW vs BC5 layout at equal-ish bytes | ours 14,856,587 B: 34.607 dB / 19.46 deg / FLIP 0.0539; BC5 2048/1624 14,390,792 B: 34.554 / 20.52 / 0.0467; BC5 2048/1824 16,684,512 B: 34.764 / 20.52 / 0.0447 | `weft rd --material brick_wall_001 --tsnc OUR=slice/material.tsncx --flip` | feat/godot-slice | RX 9060 XT | 2026-12-17 |
| <a id="n-dds-4k"></a>N-dds-4k | weft dds-cache on 4K brick_wall_001 LOW (10 outputs), 13 mips: DDS BC files vs RGBA8 mip chains | 4 DDS 55,924,712 B vs 357,913,936 B (6.4x smaller); 3 maps 44,739,740 B vs 268,435,452 B; export 5.36 s; bundle 14,856,587 B | `weft dds-cache slice/material.tsncx DIR` | feat/standard-integrations | RX 9060 XT | 2026-12-17 |
| <a id="n-dds-2k"></a>N-dds-2k | batch Unreal converter test, brick_wall_09 2K PREVIEW | .tsncx 3,715,467 B, DDS 13,981,672 B vs 89,478,480 B RGBA8 mips (6.4x), 1.33 s | `integrations/unreal/convert_library.sh` | feat/standard-integrations | RX 9060 XT | 2026-12-17 |
| <a id="n-conformance"></a>N-conformance | conformance vector v1, 64x64 9 channels 4 mips: CPU SHA-256 hashes and GPU max abs | 4 mips hash OK, GPU max abs 0.000000; two gen runs byte-identical (vector.tsncx 5,268 B) | `weft conformance gen/check --gpu` | feat/standard-integrations | RX 9060 XT | 2026-12-17 |
| <a id="n-bc7-cache"></a>N-bc7-cache | BC7 vs BC1 cache quality at mip0, 4K brick_wall_001 decoded maps (bc7enc_rdo, PSNR vs decoded reference, ffmpeg YUV PSNR) | base: BC1 43.72 dB vs BC7 51.01 dB; arm: BC1 47.62 dB vs BC7 53.21 dB; size per map mip0 11,184,972 B (BC1) vs 16,777,364 B (BC7) | `bc7enc_rdo`; `ffmpeg -lavfi psnr` | feat/standard-integrations | RX 9060 XT | 2026-12-17 |
| <a id="n-dds-bc7"></a>N-dds-bc7 | weft dds-cache --bc7 on 4K brick_wall_001 (base+arm BC7, normal BC5, displacement BC4), 13 mips | 4 DDS 78,294,360 B vs 55,924,712 B BC1/BC5 and 357,913,936 B RGBA8 mips (4.6x); BC7 base/arm 22,369,796 B each; 41.39 s | `weft dds-cache --bc7 --bc7enc bc7enc ...` | feat/standard-integrations | RX 9060 XT | 2026-12-17 |
| <a id="n-godot-import"></a>N-godot-import | Godot 4.8 EditorImportPlugin (.tsncx -> .res via weft godot-export), headless import, slice run from imported resource without .rlgk | import OK, 1 resource; compute 34.464 ms, transfer 97.738 ms; frame avg 0.366 / median 0.318 / p99 1.296 ms; PSNR base 32.12 / normal 27.14 / arm 35.11 dB unchanged | `godot --headless --import --path slice`; `godot --path slice --display-driver x11 --rendering-driver vulkan` | feat/standard-integrations | RX 9060 XT | 2026-12-17 |
| <a id="n-parser-fuzz"></a>N-parser-fuzz | TSNC/TSNX parser mutation test: 4000 rounds of truncation/bit flips/random bytes | no panic, errors returned; test passes | `cargo test -p weft --test robustness` | feat/standard-integrations | CPU | 2026-12-17 |
| <a id="n-ue-flip"></a>N-ue-flip | weft dds-cache --flip-normal-y on 4K brick | 4 DDS 55,924,712 B (same bytes), normal green flipped, settings json written; 4.91 s | `weft dds-cache slice/material.tsncx DIR --flip-normal-y` | feat/standard-integrations | RX 9060 XT | 2026-12-17 |
| <a id="n-pack-4k"></a>N-pack-4k | opt-in `weft pack --level 19` (split-stream BC1 btrans + zstd), 6 4K `.weft` + 6 2K RDO drop-4 `.tsnc`, unpack byte-identical on all 12 | 4K `.weft` 81,929,443 B vs 89,138,956 B raw / 85,672,987 B `zstd -19` / 85,715,526 B Oodle Kraken 9 (8.09% saved vs raw, 4.37% under zstd -19); RDO drop-4 `.tsnc` 16,014,798 B vs 22,291,350 B raw / 18,819,132 B `zstd -19` / 17,149,056 B Oodle (28.16% saved vs raw, 14.90% under zstd -19) | `weft pack FILE --out FILE.weftp --level 19`; `weft unpack`; `zstd -19`; `oodlebench kraken 9` | pack layer on 93827b3 | CPU | 2026-12-18 |
