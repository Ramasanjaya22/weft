# Bake-off: the same material, every representation

Command: `cargo run --release -p ntc-cli -- bakeoff --markdown`

Machine: AMD Radeon RX 9060 XT (RADV GFX1200) | Vulkan 1.4.363 | driver 26.3.1 | subgroup 64 | 16 threads

Method: michel, 4096x4096, 13 channels | bytes: whole set, full mip chain (13 levels) | quality: mip 0 after decode | BC: rgbcx Balanced | NTC decode: coopmat32 f32, 20 iters x 3, GPU timestamps

NTC path: VK_KHR_cooperative_matrix: fp16 A/B, f32 C/D, 16x16x16, subgroup scope, compute stage

| representation | bytes | ratio vs uncompressed | PSNR (dB) | normal p99 (deg) | BBGR | encode (ms) | decode (ms) | VRAM after transcode (bytes) | custom shader |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| uncompressed RGBA8 | 447,392,420 | 1.000 | inf | 0.00 | 1.0000 | 0 | 0 | 447,392,420 (RGBA8) | no |
| BC1+BC4 (rgbcx Balanced) | 123,033,064 | 3.636 | 42.594 | 5.85 | 0.9363 | 916.4 | 0 (TMU) | 123,033,064 (blocks) | no |
| Intel NTC (4 BC1 + MLP) | 27,985,800 | 15.986 | 33.108 | 21.36 | 0.8561 | n/a (shipped) | 6.085 | 27,985,800 (latents + MLP) | yes |
| block-domain model | not built | not built | not built | not built | not built | not built | not built | not built | not built |

Notes:

- Bytes cover the whole material set, full mip chain. Uncompressed is the sum of the five `.tex_bin` payloads; BC1+BC4 is the rgbcx block payload; NTC is the four `.bc1` files plus `mlp_0.bin`. Quality is measured at mip 0, 4096x4096.
- BC1+BC4 packs base colour as one BC1 (`base_r`, `base_g`, `base_b`) and the other ten channels as BC4 (`ao`, `displacement`, `mask_r`, `mask_g`, `metalness`, `normal_x`, `normal_y`, `normal_z`, `roughness`, `thickness`). Quality is measured after decoding the packed blocks.
- Encode time is the median of three rgbcx runs over all thirteen channels and every mip, using parallel block encode; the packed output is identical across runs. NTC is a shipped offline training artifact; its encode is not reproduced in this process, so the cell is `n/a` rather than an estimate.
- Decode time for NTC is the existing GPU bench (`ntc bench`): median of three runs of the requested iterations, Vulkan timestamp queries, f32 output. BC1+BC4 sample through the texture units, so there is no compute decode pass and its decode cell is zero.
- VRAM after transcode is the packed footprint the GPU keeps: none of the built rows expands at load. NTC samples its BC1 latents and MLP directly and therefore needs a custom shader; transcoding NTC to plain BC1+BC4 instead would occupy the BC row's bytes and need no custom shader.
- PSNR is `10*log10(1/MSE)` over all thirteen channels in [0,1]; normal p99 is the 99th percentile angle between decoded and reference normalTS; BBGR is the block-boundary gradient ratio normalised by the reference (1.0 = no seams).
- Block-domain model is not built. The row stays in the table so the gap is visible, not hidden.

Totals for this run: uncompressed 447,392,420 bytes, NTC 27,985,800 bytes.
