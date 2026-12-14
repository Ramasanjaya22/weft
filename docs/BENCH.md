# Bake-off: the same material at matched bytes

Command: `cargo run --release -p ntc-cli -- bakeoff --markdown`

Machine: AMD Radeon RX 9060 XT (RADV GFX1200) | Vulkan 1.4.363 | driver 26.3.1 | subgroup 64 | 16 threads

Method: michel, 4096x4096, 13 channels | byte points: full mip chain (13 levels) at 1/1, 1/2 and 1/4 resolution, plus 1/1 with the mip chain dropped | quality: decoded mip 0 against the full-resolution `tex_bin`; 1/2 and 1/4 points bilinearly upsampled to 4096x4096 first | BC: rgbcx Balanced | NTC decode: coopmat32 f32, 20 iters x 3, GPU timestamps

NTC path: VK_KHR_cooperative_matrix: fp16 A/B, f32 C/D, 16x16x16, subgroup scope, compute stage

| representation | bytes | ratio vs uncompressed | PSNR (dB) | normal p99 (deg) | BBGR | encode (ms) | decode (ms) | VRAM after transcode (bytes) | custom shader |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BC1+BC4 1/4 full chain | 7,689,704 | 58.181 | 24.809 | 61.83 | 0.9213 | 68.8 | 0.000 (TMU) | 7,689,704 (blocks) | no |
| Intel NTC shipped | 27,985,800 | 15.986 | 33.108 | 21.36 | 0.8561 | n/a (shipped) | 6.262 | 27,985,800 (latents + MLP) | yes |
| Intel NTC, fine-tuned here | 27,985,800 | 15.986 | 33.891 | 19.83 | 0.8675 | n/a (offline fine-tune) | 6.283 | 27,985,800 (latents + MLP) | yes |
| BC1+BC4 1/2 full chain | 30,758,376 | 14.545 | 28.838 | 35.66 | 0.8607 | 235.9 | 0.000 (TMU) | 30,758,376 (blocks) | no |
| BC1+BC4 1/1 mip 0 only | 92,274,688 | 4.848 | 42.594 | 5.85 | 0.9363 | 572.7 | 0.000 (TMU) | 92,274,688 (blocks) | no |
| BC1+BC4 1/1 full chain | 123,033,064 | 3.636 | 42.594 | 5.85 | 0.9363 | 858.0 | 0.000 (TMU) | 123,033,064 (blocks) | no |
| uncompressed RGBA8 | 447,392,420 | 1.000 | inf | 0.00 | 1.0000 | 0.0 | 0.000 | 447,392,420 (RGBA8) | no |
| block-domain model | not built | not built | not built | not built | not built | not built | not built | not built | not built |

RD answer: At the byte point closest above NTC's 27,985,800 bytes (BC1+BC4 1/2 full chain at 30,758,376 bytes), BC1+BC4 does not beat NTC on PSNR: 28.838 dB against NTC's 33.108 dB, and does not beat NTC on normal p99: 35.66 deg against NTC's 21.36 deg.

Notes:

- Table sorted by bytes. Uncompressed is the sum of the five `.tex_bin` payloads. BC1+BC4 is the rgbcx block payload for each byte point: `1/1 full chain` encodes every level, `1/2` and `1/4` are 2x2 box-downsampled from the full-resolution source and carry their own full mip chain, `1/1 mip 0 only` encodes the full-resolution base level and drops the chain. NTC is the four `.bc1` files plus `mlp_0.bin`.
- Quality is always against the full-resolution `tex_bin` reference at mip 0. The `1/2` and `1/4` rows are bilinearly upsampled to full resolution before metrics, so they are scored on what a renderer sampling that asset at full size actually receives. The mip-drop row keeps full-resolution mip-0 quality and loses only the filtered levels.
- BC1+BC4 packs base colour as one BC1 (`base_r`, `base_g`, `base_b`) and the other ten channels as BC4 (`ao`, `displacement`, `mask_r`, `mask_g`, `metalness`, `normal_x`, `normal_y`, `normal_z`, `roughness`, `thickness`). Quality is measured after decoding the packed blocks.
- Encode time is the median of three rgbcx runs over all thirteen channels and every mip of that byte point, using parallel block encode; the packed output is identical across runs. NTC is a shipped offline training artifact; its encode is not reproduced in this process, so the cell is `n/a` rather than an estimate. Timing cells are from the run that wrote this file and move between runs; bytes and quality columns do not.
- Decode time for NTC is the existing GPU bench (`ntc bench`): median of three runs of the requested iterations, Vulkan timestamp queries, f32 output. BC1+BC4 sample through the texture units, so there is no compute decode pass and its decode cell is zero.
- VRAM after transcode is the packed footprint the GPU keeps: none of the built rows expands at load. NTC samples its BC1 latents and MLP directly and therefore needs a custom shader; transcoding NTC to plain BC1+BC4 instead would occupy the BC row's bytes and need no custom shader.
- PSNR is `10*log10(1/MSE)` over all thirteen channels in [0,1]; normal p99 is the 99th percentile angle between decoded and reference normalTS; BBGR is the block-boundary gradient ratio normalised by the reference (1.0 = no seams).
- No fine-tuned NTC row: `prototypes/finetune-probe` reports a held-out PSNR gain at identical bytes but the repository tracks no fine-tuned MLP weight file, so the weights are not reachable from this command and NTC appears only at its shipped point.
- Block-domain model is not built. The row stays in the table so the gap is visible, not hidden.

Totals for this run: uncompressed 447,392,420 bytes, NTC 27,985,800 bytes.
