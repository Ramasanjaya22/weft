# weft vs KTX2 UASTC+Zstd, BC1/BC5/BC4 DDS, BC7 DDS, and near-equal-bytes BC

Generated 2026-12-18 18:32:13 on AMD Radeon RX 9060 XT (RADV GFX1200) (RADV, Linux). weft base `93827b3` + VT/bench changes; 
tools: toktx v4.4.2, KTX-Software 4.4.2, *** Zstandard CLI (64-bit) v1.5.7, by Yann Collet ***, bc7enc_rdo git b943862 (built locally, OpenMP), Oodle liboo2corelinux64.so.9 Kraken level 9 via /tmp/oodle-bench/oodlebench.

All sizes are bytes on disk. KTX2 files are already Zstd supercompressed (`--zcmp 19`), so no second zstd pass is applied. 
DDS files carry the full 13-mip chain at 4096x4096; the `zstd -19` / Oodle columns compress each DDS file separately and sum. 
Quality is mip 0 against the original PNG source maps: base and arm are PSNR over RGB (arm = ao, roughness, metalness), 
normal is angular error between unit normals (mean and p99 over all 16.7M texels; BC5 normal maps rebuild Z from X/Y). 
Displacement PSNR is over the 16-bit grayscale source normalised to 8 bits. **Not measured:** lit FLIP/SSIM (needs a renderer), 
mips 1..12 quality, and BC7 for normals/displacement (BC5/BC4 are kept; only base and arm use BC7).

## Findings (measured)

- **Size.** The six `.weft` bundles total 89,138,956 B (0.084x the 1.06 GB of source PNGs). KTX2 UASTC q2+zcmp19 is 3.71x that (330,625,016 B), 4K BC1/BC5/BC4 DDS is 3.64x (324,363,300 B), 4K BC7/BC5/BC4 DDS is 5.14x (458,581,188 B). The 4-5x comment in the README holds against those engine caches, not against reduced-resolution BC at equal bytes.
- **Outer compression.** `.weft` baseline: zstd -19 85,672,987 B, Oodle Kraken 9 85,715,526 B. `.weft` RDO-4 (same raw bytes, current default `--rdo-drop 4`): zstd -19 77,436,788 B (9.6% smaller), Oodle 71,567,338 B (16.5% smaller). KTX2 is already Zstd-supercompressed and cannot be re-compressed by the same amount; 4K BC1/5/4 DDS totals 214,018,314 B zstd / 204,267,693 B Oodle, 4K BC7/5/4 DDS 310,768,928 B / 297,981,174 B.
- **Equal raw bytes.** Against BC1/BC5/BC4 at 2048^2 (81,093,668 B total, 0.91x weft) and BC7/BC5/BC4 at 1792^2 (87,779,812 B, 0.98x weft), the weft `.weft` baseline wins base PSNR on 1/6 assets, arm PSNR on 2/6, normal p99 on 0/6, and displacement PSNR on 0/6 with a displacement map. In other words BC1@2K beats weft LOW on most PSNR/normal metrics at comparable or fewer bytes; weft's wins are metal_plate_02 base/arm and green_metal_rust arm.
- **Equal compressed bytes.** The 2048^2 BC1/BC5/BC4 mip-0 DDS compresses to 42,101,686 B total with zstd -19 and 40,020,206 B with Oodle (mip-0 only; full chain is ~4/3 of that), already below the weft RDO-4 total (77,436,788 B zstd, 71,567,338 B Oodle). So weft does not win at equal compressed bytes either on this corpus.
- **Quality vs the 4K block-compressed baselines.** Direct-from-source 4K BC7/BC5/BC4 (458,581,188 B) and KTX2 UASTC (330,625,016 B) reach 45.3-53.9 dB base PSNR and 42.6-56.8 dB arm PSNR; weft LOW is 27.98-42.51 dB base and 29.08-36.04 dB arm at ~1/3.6 to 1/5.1 of the bytes. That is the actual trade: weft trades quality for a much smaller single file, it does not dominate BC/KTX2 at equal bytes.
- **RDO-4 quality delta vs baseline** (across the six assets): base PSNR -0.59 to +0.54 dB, arm PSNR -0.54 to +0.23 dB, normal p99 -0.22 to +1.04 deg, displacement PSNR -1.45 to -0.82 dB. RDO-4's size win costs at most about 0.6 dB on base, 0.5 dB on arm, 1.0 deg on normal p99 and 1.5 dB on displacement; the largest per-asset changes are in the per-asset table.

## Totals across the corpus

| representation | total bytes | x raw PNG | x weft | notes |
|---|---:|---:|---:|---|
| source PNGs (4 maps, 4K) | 1,064,787,430 | 1.000x | 11.95x | lossless source files |
| weft `.weft` baseline (LOW, no RDO) | 89,138,956 | 0.084x | 1.00x | existing corpus bundles; no zstd/oodle extra; no NP03 plane |
| weft `.weft` RDO-4 (current default `weft import --preset low`) | 89,138,956 | 0.084x | 1.00x | retrained with commit 93827b3 default rdo-drop 4 |
| KTX2 UASTC q2 + Zstd 19 + mipmaps | 330,625,016 | 0.311x | 3.71x | toktx v4.4.2, per-map files (base/normal/arm/displacement); already supercompressed |
| DDS BC1/BC5/BC4 full mip chain (raw, no outer compression) | 324,363,300 | 0.305x | 3.64x | weft dds-cache; base/arm BC1, normal BC5, displacement BC4 |
| DDS BC7/BC5/BC4 full mip chain (raw) | 458,581,188 | 0.431x | 5.14x | weft dds-cache --bc7 (bc7enc_rdo); base/arm BC7, normal BC5, displacement BC4 |
| BC1/BC5/BC4 full 4K mip chain, direct from source | 324,363,300 | 0.305x | 3.64x | bc7enc_rdo encoded straight from the raw PNGs (not via weft); chain bytes estimated |
| BC7/BC5/BC4 full 4K mip chain, direct from source | 458,581,188 | 0.431x | 5.14x | bc7enc_rdo straight from the raw PNGs; base/arm BC7, normal BC5, displacement BC4 |
| BC1/BC5/BC4 at 2048^2 (near equal bytes) | 81,093,668 | 0.076x | 0.91x | encoded from 2K BOX-downsampled source with bc7enc; chain bytes estimated |
| BC7/BC5/BC4 at 1792^2 (near equal bytes) | 87,779,812 | 0.082x | 0.98x | encoded from 1792^2 BOX-downsampled source with bc7enc; chain bytes estimated |

Compression of `.weft` and DDS with the two outer codecs (totals):

| representation | raw bytes | zstd -19 | Oodle Kraken 9 |
|---|---:|---:|---:|
| weft `.weft` baseline | 89,138,956 | 85,672,987 | 85,715,526 |
| weft `.weft` RDO-4 | 89,138,956 | 77,436,788 | 71,567,338 |
| DDS BC1/BC5/BC4 | 324,363,300 | 214,018,314 | 204,267,693 |
| DDS BC7/BC5/BC4 | 458,581,188 | 310,768,928 | 297,981,174 |

KTX2 UASTC files use `--zcmp 19` (Zstd) internally, so their disk size is already the compressed size.

## Per-asset bytes

| asset | maps | raw PNGs | weft baseline | weft RDO-4 | weft zstd19 | weft Oodle | KTX2 UASTC+Zstd | DDS BC1/5/4 (from weft) | DDS BC7/5/4 (from weft) | BC1/5/4@4K source | BC7/5/4@4K source | BC1@2K | BC7@1792 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bark_willow | 4 | 274,390,741 | 14,856,475 | 14,856,475 | 14,226,713 | 14,224,971 | 65,314,420 | 55,924,712 | 78,294,360 | 55,924,712 | 78,294,360 | 13,981,672 | 14,986,808 |
| cobblestone_floor_08 | 4 | 109,069,868 | 14,856,475 | 14,856,475 | 14,368,898 | 14,385,245 | 65,373,046 | 55,924,712 | 78,294,360 | 55,924,712 | 78,294,360 | 13,981,672 | 14,986,808 |
| corrugated_iron | 4 | 203,047,648 | 14,856,482 | 14,856,482 | 14,360,797 | 14,396,177 | 52,544,091 | 55,924,712 | 78,294,360 | 55,924,712 | 78,294,360 | 13,981,672 | 14,986,808 |
| fabric_pattern_07 | 3 | 137,829,602 | 14,856,462 | 14,856,462 | 14,177,703 | 14,169,232 | 51,713,017 | 44,739,740 | 67,109,388 | 44,739,740 | 67,109,388 | 11,185,308 | 12,845,772 |
| green_metal_rust | 4 | 114,958,468 | 14,856,475 | 14,856,475 | 14,393,516 | 14,426,911 | 50,610,979 | 55,924,712 | 78,294,360 | 55,924,712 | 78,294,360 | 13,981,672 | 14,986,808 |
| metal_plate_02 | 4 | 225,491,103 | 14,856,587 | 14,856,587 | 14,145,360 | 14,112,990 | 45,069,463 | 55,924,712 | 78,294,360 | 55,924,712 | 78,294,360 | 13,981,672 | 14,986,808 |

### Per-asset outer-codec sizes (bytes)

| asset | weft baseline | weft zstd19 | weft Oodle | weft RDO-4 | RDO-4 zstd19 | RDO-4 Oodle | DDS BC1/5/4 | DDS zstd19 | DDS Oodle | DDS BC7/5/4 | BC7 zstd19 | BC7 Oodle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bark_willow | 14,856,475 | 14,226,713 | 14,224,971 | 14,856,475 | 12,850,018 | 12,023,829 | 55,924,712 | 43,301,399 | 41,958,045 | 78,294,360 | 58,361,534 | 56,427,387 |
| cobblestone_floor_08 | 14,856,475 | 14,368,898 | 14,385,245 | 14,856,475 | 13,172,341 | 12,175,826 | 55,924,712 | 45,571,418 | 44,229,970 | 78,294,360 | 63,303,408 | 61,519,838 |
| corrugated_iron | 14,856,482 | 14,360,797 | 14,396,177 | 14,856,482 | 13,013,431 | 12,098,096 | 55,924,712 | 33,368,188 | 31,511,236 | 78,294,360 | 47,248,194 | 44,554,687 |
| fabric_pattern_07 | 14,856,462 | 14,177,703 | 14,169,232 | 14,856,462 | 12,718,827 | 11,746,735 | 44,739,740 | 35,564,296 | 34,036,120 | 67,109,388 | 54,013,486 | 52,614,897 |
| green_metal_rust | 14,856,475 | 14,393,516 | 14,426,911 | 14,856,475 | 13,278,823 | 12,065,986 | 55,924,712 | 27,297,083 | 25,598,305 | 78,294,360 | 43,091,960 | 40,663,533 |
| metal_plate_02 | 14,856,587 | 14,145,360 | 14,112,990 | 14,856,587 | 12,403,348 | 11,456,866 | 55,924,712 | 28,915,930 | 26,934,017 | 78,294,360 | 44,750,346 | 42,200,832 |

## Quality against the original 4K PNG maps (mip 0)

Each cell: base PSNR / arm PSNR; normal angular mean, p99; displacement PSNR where the source has it.

| asset | representation | bytes | base / arm PSNR | normal mean / p99 | disp PSNR |
|---|---|---:|---|---|---:|
| bark_willow | weft `.weft` baseline | 14,856,475 | 31.53 / 29.08 dB | 11.76° / 39.91° | 36.50 dB |
| bark_willow | weft `.weft` RDO-4 | 14,856,475 | 32.07 / 28.54 dB | 11.90° / 39.69° | 35.05 dB |
| bark_willow | KTX2 UASTC q2+zcmp19 | 65,314,420 | 48.09 / 47.28 dB | 4.12° / 13.08° | 56.26 dB |
| bark_willow | DDS BC1/BC5/BC4 4K | 55,924,712 | 31.32 / 28.97 dB | 12.13° / 39.95° | 36.49 dB |
| bark_willow | DDS BC7/BC5/BC4 4K (via weft) | 78,294,360 | 31.52 / 29.07 dB | 12.13° / 39.95° | 36.49 dB |
| bark_willow | BC1/BC5/BC4 4K, direct from source | 55,924,712 | 40.47 / 39.51 dB | 2.60° / 12.47° | 64.54 dB |
| bark_willow | BC7/BC5/BC4 4K, direct from source | 78,294,360 | 48.89 / 47.46 dB | 2.60° / 12.47° | 64.54 dB |
| bark_willow | BC1/BC5/BC4 2048^2 (near equal bytes) | 13,981,672 | 33.61 / 31.61 dB | 10.64° / 34.62° | 47.30 dB |
| bark_willow | BC7/BC5/BC4 1792^2 (near equal bytes) | 14,986,808 | 33.44 / 31.21 dB | 11.73° / 38.47° | 47.18 dB |
| cobblestone_floor_08 | weft `.weft` baseline | 14,856,475 | 30.39 / 33.40 dB | 7.17° / 31.54° | 34.10 dB |
| cobblestone_floor_08 | weft `.weft` RDO-4 | 14,856,475 | 30.35 / 33.39 dB | 7.41° / 32.58° | 33.18 dB |
| cobblestone_floor_08 | KTX2 UASTC q2+zcmp19 | 65,373,046 | 47.96 / 44.67 dB | 2.16° / 9.40° | 61.44 dB |
| cobblestone_floor_08 | DDS BC1/BC5/BC4 4K | 55,924,712 | 30.06 / 33.10 dB | 7.39° / 32.75° | 34.09 dB |
| cobblestone_floor_08 | DDS BC7/BC5/BC4 4K (via weft) | 78,294,360 | 30.38 / 33.37 dB | 7.39° / 32.75° | 34.09 dB |
| cobblestone_floor_08 | BC1/BC5/BC4 4K, direct from source | 55,924,712 | 38.42 / 39.42 dB | 1.28° / 8.51° | 62.80 dB |
| cobblestone_floor_08 | BC7/BC5/BC4 4K, direct from source | 78,294,360 | 48.90 / 44.16 dB | 1.28° / 8.51° | 62.80 dB |
| cobblestone_floor_08 | BC1/BC5/BC4 2048^2 (near equal bytes) | 13,981,672 | 30.92 / 34.73 dB | 5.28° / 24.45° | 49.01 dB |
| cobblestone_floor_08 | BC7/BC5/BC4 1792^2 (near equal bytes) | 14,986,808 | 30.51 / 34.85 dB | 5.78° / 27.14° | 49.35 dB |
| corrugated_iron | weft `.weft` baseline | 14,856,482 | 36.49 / 31.10 dB | 5.11° / 17.93° | 35.29 dB |
| corrugated_iron | weft `.weft` RDO-4 | 14,856,482 | 36.56 / 31.32 dB | 5.15° / 17.93° | 34.21 dB |
| corrugated_iron | KTX2 UASTC q2+zcmp19 | 52,544,091 | 50.99 / 57.34 dB | 1.47° / 4.72° | 53.64 dB |
| corrugated_iron | DDS BC1/BC5/BC4 4K | 55,924,712 | 35.95 / 31.09 dB | 5.15° / 17.95° | 35.28 dB |
| corrugated_iron | DDS BC7/BC5/BC4 4K (via weft) | 78,294,360 | 36.46 / 31.10 dB | 5.15° / 17.95° | 35.28 dB |
| corrugated_iron | BC1/BC5/BC4 4K, direct from source | 55,924,712 | 43.13 / 50.13 dB | 0.62° / 2.05° | 95.18 dB |
| corrugated_iron | BC7/BC5/BC4 4K, direct from source | 78,294,360 | 51.49 / 56.79 dB | 0.62° / 2.05° | 95.18 dB |
| corrugated_iron | BC1/BC5/BC4 2048^2 (near equal bytes) | 13,981,672 | 38.43 / 45.69 dB | 3.94° / 14.20° | 52.72 dB |
| corrugated_iron | BC7/BC5/BC4 1792^2 (near equal bytes) | 14,986,808 | 38.80 / 46.16 dB | 4.24° / 15.48° | 53.36 dB |
| fabric_pattern_07 | weft `.weft` baseline | 14,856,462 | 28.04 / 32.86 dB | 3.71° / 11.51° | n/a |
| fabric_pattern_07 | weft `.weft` RDO-4 | 14,856,462 | 27.98 / 33.07 dB | 3.90° / 11.75° | n/a |
| fabric_pattern_07 | KTX2 UASTC q2+zcmp19 | 51,713,017 | 43.60 / 51.88 dB | 0.77° / 2.29° | n/a |
| fabric_pattern_07 | DDS BC1/BC5/BC4 4K | 44,739,740 | 27.82 / 32.67 dB | 3.75° / 11.62° | n/a |
| fabric_pattern_07 | DDS BC7/BC5/BC4 4K (via weft) | 67,109,388 | 28.03 / 32.85 dB | 3.75° / 11.62° | n/a |
| fabric_pattern_07 | BC1/BC5/BC4 4K, direct from source | 44,739,740 | 36.70 / 42.65 dB | 0.31° / 1.02° | n/a |
| fabric_pattern_07 | BC7/BC5/BC4 4K, direct from source | 67,109,388 | 45.28 / 52.80 dB | 0.31° / 1.02° | n/a |
| fabric_pattern_07 | BC1/BC5/BC4 2048^2 (near equal bytes) | 11,185,308 | 31.54 / 37.48 dB | 1.25° / 3.65° | n/a |
| fabric_pattern_07 | BC7/BC5/BC4 1792^2 (near equal bytes) | 12,845,772 | 31.70 / 37.66 dB | 1.44° / 4.55° | n/a |
| green_metal_rust | weft `.weft` baseline | 14,856,475 | 42.51 / 36.04 dB | 0.39° / 1.90° | 36.06 dB |
| green_metal_rust | weft `.weft` RDO-4 | 14,856,475 | 41.92 / 36.13 dB | 0.40° / 2.01° | 35.24 dB |
| green_metal_rust | KTX2 UASTC q2+zcmp19 | 50,610,979 | 53.42 / 43.92 dB | 0.02° / 0.45° | 53.92 dB |
| green_metal_rust | DDS BC1/BC5/BC4 4K | 55,924,712 | 41.70 / 35.44 dB | 0.39° / 1.90° | 36.03 dB |
| green_metal_rust | DDS BC7/BC5/BC4 4K (via weft) | 78,294,360 | 42.45 / 35.93 dB | 0.39° / 1.90° | 36.03 dB |
| green_metal_rust | BC1/BC5/BC4 4K, direct from source | 55,924,712 | 46.47 / 39.12 dB | 0.00° / 0.02° | 57.67 dB |
| green_metal_rust | BC7/BC5/BC4 4K, direct from source | 78,294,360 | 53.91 / 42.56 dB | 0.00° / 0.02° | 57.67 dB |
| green_metal_rust | BC1/BC5/BC4 2048^2 (near equal bytes) | 13,981,672 | 43.22 / 33.78 dB | 0.10° / 0.64° | 45.73 dB |
| green_metal_rust | BC7/BC5/BC4 1792^2 (near equal bytes) | 14,986,808 | 44.39 / 33.69 dB | 0.10° / 0.64° | 45.76 dB |
| metal_plate_02 | weft `.weft` baseline | 14,856,587 | 38.03 / 30.07 dB | 1.00° / 13.22° | 39.45 dB |
| metal_plate_02 | weft `.weft` RDO-4 | 14,856,587 | 38.00 / 30.00 dB | 1.08° / 13.52° | 38.27 dB |
| metal_plate_02 | KTX2 UASTC q2+zcmp19 | 45,069,463 | 50.37 / 42.34 dB | 0.09° / 2.40° | 57.12 dB |
| metal_plate_02 | DDS BC1/BC5/BC4 4K | 55,924,712 | 36.95 / 29.38 dB | 1.01° / 13.53° | 39.43 dB |
| metal_plate_02 | DDS BC7/BC5/BC4 4K (via weft) | 78,294,360 | 37.98 / 30.05 dB | 1.01° / 13.53° | 39.43 dB |
| metal_plate_02 | BC1/BC5/BC4 4K, direct from source | 55,924,712 | 42.02 / 34.92 dB | 0.04° / 1.30° | 62.89 dB |
| metal_plate_02 | BC7/BC5/BC4 4K, direct from source | 78,294,360 | 51.02 / 42.82 dB | 0.04° / 1.30° | 62.89 dB |
| metal_plate_02 | BC1/BC5/BC4 2048^2 (near equal bytes) | 13,981,672 | 34.96 / 26.89 dB | 0.27° / 6.28° | 49.79 dB |
| metal_plate_02 | BC7/BC5/BC4 1792^2 (near equal bytes) | 14,986,808 | 34.82 / 26.62 dB | 0.29° / 7.13° | 48.67 dB |

## Equal-bytes check

weft's `.weft` is a fixed ~14.86 MB regardless of material (the four BC1 latent planes at 4096/2048/1024/512 dominate). 
A BC1/BC5/BC4 DDS chain at 2048^2 is 13.98 MB for four maps (11.18 MB for the three-map fabric asset), and a BC7/BC5/BC4 chain 
at 1792^2 is 14.99 MB (12.84 MB for fabric). That is the near-equal-bytes baseline measured above; the 4K BC7 and KTX2 rows are 3-5x larger 
than the weft bundle, so they are not equal-bytes points but the 'good quality, many bytes' end of the curve.

weft bundles are also compared with outer compression: baseline zstd -19 / Oodle and RDO-4 zstd -19 / Oodle. The equal-bytes BC rows list raw chain bytes and quality; 
bc7enc writes mip-0-only DDS, so the mip-0 compressed size of those DDS is listed separately (`mip0 raw -> zstd19 / Oodle`) and is **not** a full-chain figure.

| asset | weft base bytes (zstd19 / Oodle) | weft RDO-4 bytes (zstd19 / Oodle) | weft base/arm/normal | BC1@2K chain bytes (mip0 DDS raw -> zstd19 / Oodle) | BC1@2K base/arm/normal | BC7@1792 chain bytes (mip0 DDS raw -> zstd19 / Oodle) | BC7@1792 base/arm/normal |
|---|---:|---:|---|---:|---|---:|---|
| bark_willow | 14,856,475 (14,226,713 / 14,224,971) | 14,856,475 (12,850,018 / 12,023,829) | 31.53 / 29.08 dB / 11.76° mean, 39.91° p99 | 13,981,672 (10,486,352 -> 8,643,849 / 8,335,274) | 33.61 / 31.61 dB / 10.64° mean, 34.62° p99 | 14,986,808 (11,240,016 -> 9,425,354 / 9,113,459) | 33.44 / 31.21 dB / 11.73° mean, 38.47° p99 |
| cobblestone_floor_08 | 14,856,475 (14,368,898 / 14,385,245) | 14,856,475 (13,172,341 / 12,175,826) | 30.39 / 33.40 dB / 7.17° mean, 31.54° p99 | 13,981,672 (10,486,352 -> 8,681,492 / 8,384,429) | 30.92 / 34.73 dB / 5.28° mean, 24.45° p99 | 14,986,808 (11,240,016 -> 9,653,314 / 9,315,047) | 30.51 / 34.85 dB / 5.78° mean, 27.14° p99 |
| corrugated_iron | 14,856,482 (14,360,797 / 14,396,177) | 14,856,482 (13,013,431 / 12,098,096) | 36.49 / 31.10 dB / 5.11° mean, 17.93° p99 | 13,981,672 (10,486,352 -> 7,420,102 / 7,116,996) | 38.43 / 45.69 dB / 3.94° mean, 14.20° p99 | 14,986,808 (11,240,016 -> 8,208,546 / 7,892,357) | 38.80 / 46.16 dB / 4.24° mean, 15.48° p99 |
| fabric_pattern_07 | 14,856,462 (14,177,703 / 14,169,232) | 14,856,462 (12,718,827 / 11,746,735) | 28.04 / 32.86 dB / 3.71° mean, 11.51° p99 | 11,185,308 (8,389,052 -> 7,027,217 / 6,651,055) | 31.54 / 37.48 dB / 1.25° mean, 3.65° p99 | 12,845,772 (9,634,236 -> 8,460,523 / 8,357,884) | 31.70 / 37.66 dB / 1.44° mean, 4.55° p99 |
| green_metal_rust | 14,856,475 (14,393,516 / 14,426,911) | 14,856,475 (13,278,823 / 12,065,986) | 42.51 / 36.04 dB / 0.39° mean, 1.90° p99 | 13,981,672 (10,486,352 -> 5,527,315 / 5,121,271) | 43.22 / 33.78 dB / 0.10° mean, 0.64° p99 | 14,986,808 (11,240,016 -> 6,904,749 / 6,537,391) | 44.39 / 33.69 dB / 0.10° mean, 0.64° p99 |
| metal_plate_02 | 14,856,587 (14,145,360 / 14,112,990) | 14,856,587 (12,403,348 / 11,456,866) | 38.03 / 30.07 dB / 1.00° mean, 13.22° p99 | 13,981,672 (10,486,352 -> 4,801,711 / 4,411,181) | 34.96 / 26.89 dB / 0.27° mean, 6.28° p99 | 14,986,808 (11,240,016 -> 6,508,052 / 6,084,164) | 34.82 / 26.62 dB / 0.29° mean, 7.13° p99 |

## Commands

Run from the worktree root (paths are this machine's defaults; see `--help`):

```sh
# one-time local tools
cargo build --release -p weft-cli -p dds-metrics
# tarball from github.com/KhronosGroup/KTX-Software/releases v4.4.2 -> ~/.local/opt/ktx/KTX-Software-4.4.2-Linux-x86_64
# bc7enc_rdo (richgel999/bc7enc_rdo b943862) built with cmake -DCMAKE_CXX_FLAGS='-include cstdint -include cstring -include cstdlib' -> ~/.cache/bc7enc_rdo/bc7enc
# RDO-4 bundles (current default): tools/bench-ktx2-vs-weft.py --train-rdo4
python3 tools/bench-ktx2-vs-weft.py \
  --corpus /tmp/bench_corpus_4k --work /home/rama/.cache/weft-bench \
  --toktx-root ~/.local/opt/ktx/KTX-Software-4.4.2-Linux-x86_64 \
  --bc7enc ~/.cache/bc7enc_rdo/bc7enc --oodlebench /tmp/oodle-bench/oodlebench \
  --json docs/perf/ktx2-bc7-vs-weft.json --md docs/perf/ktx2-bc7-vs-weft.md
```

Per-step commands (exact flags, also recorded in `work/commands.log`):

```sh
weft decompress <asset>.weft --out <dir>                          # CPU reference decode -> PNG
toktx --t2 --encode uastc --uastc_quality 2 --zcmp 19 --genmipmap --threads 8 --assign_oetf {srgb|linear} out.ktx2 raw.png
ktx extract --transcode rgba8 --level 0 out.ktx2 out.png          # UASTC mip 0 -> PNG (RGBA8 transcode)
weft dds-cache <asset>.weft outdir                                 # BC1/BC5/BC4 DDS, full mip chain
weft dds-cache --bc7 --bc7enc bc7enc <asset>.weft outdir           # BC7 base/arm, BC5 normal, BC4 displacement
zstd -19 -T16 -q <file>                                            # outer compression measurement
bc7enc -q -g -1|-4|-5 in.png out.dds ; bc7enc -q -g in.png out.dds  # equal-bytes BC1/BC4/BC5/BC7
dds2ppm in.dds out.ppm [--grey]                                    # lab/dds-metrics (bcn-decode 0.1) mip 0
```

## Caveats

- The baseline `.weft` bundles in `/tmp/bench_corpus_4k` were trained before commit `93827b3` added RDO levels; the RDO-4 row retrains the same four PNGs with the current default (`--preset low --rdo-drop 4`).
- RDO-4 retraining is deterministic in the encoder but takes ~3 minutes per 4K material on the RX 9060 XT; if a row is missing, check `work/logs/rdo4-*.log`.
- PSNR is computed in the 8-bit sRGB-encoded domain of the PNG bytes (no linearisation, no perceptual weighting), matching the repo's `weft decompress` output. Displacement source is 16-bit and was scaled /257 to 8 bits.
- Normal angular errors compare GL-convention normals after normalising both sides; BC5 stores X,Y and rebuilds Z, so its angular error includes the Z reconstruction approximation.
- BC1/BC5/BC4 and BC7 DDS rows are produced by **weft's own decoder feeding rgbcx/bc7enc**, so they carry weft's loss on top of block compression; the equal-bytes rows are encoded straight from the source and are the fair BC baseline.
- On outer-compressed bytes the equal-bytes BC rows are smaller than weft: the mip-0-only BC DDS set is 10.49 MB (four maps at 2048^2; 8.39 MB for three-map fabric) and compresses to 4.80-8.68 MB with zstd -19 / 4.41-8.38 MB with Oodle Kraken 9, while weft RDO-4 is 14.86 MB raw -> 12.40-13.28 MB (zstd -19) / 11.46-12.18 MB (Oodle). Even allowing a 4/3 factor for the full mip chain the compressed BC set stays below weft on all six assets, so weft does not win at equal compressed bytes here.
- No GPU renderer / lit FLIP / SSIM was measured; no Godot numbers are claimed in this file (the VT page-cache demo is reported separately in `docs/perf/vt-page-cache.md`).
