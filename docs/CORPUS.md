# Benchmark corpus: real PBR materials

Command: `cargo run --release -p latent-texture-cli -- corpus --markdown --out docs/CORPUS.md`

Commit: `92d236c14b9874ce1317e72a14f5217c9a113136`

Machine: AMD Ryzen 7 5700X 8-Core Processor | 4 threads | Linux 6.18.66-2-cachyos-lts x86_64

Date: 2026-12-15 02:39 UTC

Manifest: `corpus-manifest.tsv` | 36 materials | rgbcx Balanced | 2K JPG/PNG, four 4K materials | channels: 13 (missing maps use neutral defaults) | BC: one BC1 (base colour) + ten BC4 (other channels), full mip chain, quality at mip 0 against the source maps | lossless mode: NTCL U1 spec, one stream per BC texture | zstd -19 split: endpoints and indices compressed apart per texture

| material | category | res | maps | raw BC bytes | PSNR (dB) | normal p99 (deg) | BBGR | zstd -19 split | lossless mode | vs raw BC | vs zstd split |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| polyhaven:brick_wall_001 | brick | 4k | 4 | 123,033,064 | 45.859 | 3.21 | 0.9433 | 64,021,967 | 93,160,744 | +24.3% | -45.5% |
| polyhaven:brick_wall_09 | brick | 2k | 4 | 30,758,376 | 45.282 | 2.88 | 0.9539 | 18,653,921 | 24,046,826 | +21.8% | -28.9% |
| polyhaven:brushed_concrete | concrete | 2k | 4 | 30,758,376 | 44.566 | 1.64 | 0.9713 | 18,406,652 | 23,929,940 | +22.2% | -30.0% |
| polyhaven:concrete_floor_02 | concrete | 2k | 4 | 30,758,376 | 38.553 | 1.61 | 0.9722 | 18,479,233 | 24,090,629 | +21.7% | -30.4% |
| polyhaven:brown_planks_03 | wood | 4k | 4 | 123,033,064 | 41.745 | 3.00 | 0.9596 | 65,645,274 | 94,738,343 | +23.0% | -44.3% |
| polyhaven:american_walnut_veneer | wood | 2k | 4 | 30,758,376 | 48.481 | 0.64 | 0.9572 | 15,348,220 | 22,896,595 | +25.6% | -49.2% |
| polyhaven:blue_metal_plate | metal | 4k | 4 | 123,033,064 | 52.662 | 0.46 | 0.8942 | 40,561,371 | 76,951,275 | +37.5% | -89.7% |
| polyhaven:metal_plate_02 | metal | 2k | 4 | 30,758,376 | 46.269 | 1.42 | 0.9589 | 12,594,197 | 20,520,736 | +33.3% | -62.9% |
| polyhaven:brown_leather | fabric | 2k | 4 | 30,758,376 | 42.935 | 2.63 | 0.9648 | 19,134,519 | 23,817,155 | +22.6% | -24.5% |
| polyhaven:denim_fabric | fabric | 2k | 4 | 30,758,376 | 35.129 | 1.49 | 0.9793 | 18,014,082 | 23,711,210 | +22.9% | -31.6% |
| polyhaven:rock_wall_08 | rock | 2k | 4 | 30,758,376 | 43.931 | 4.61 | 0.9634 | 18,108,074 | 24,162,185 | +21.4% | -33.4% |
| polyhaven:aerial_rocks_02 | rock | 2k | 4 | 30,758,376 | 39.997 | 5.49 | 0.9544 | 18,637,897 | 24,109,582 | +21.6% | -29.4% |
| polyhaven:asphalt_01 | ground | 2k | 4 | 30,758,376 | 43.768 | 3.73 | 0.9653 | 18,430,836 | 24,113,278 | +21.6% | -30.8% |
| polyhaven:brown_floor_tiles | tile | 2k | 4 | 30,758,376 | 44.903 | 0.91 | 0.9718 | 14,175,634 | 21,707,013 | +29.4% | -53.1% |
| polyhaven:grey_plaster | plaster | 2k | 4 | 30,758,376 | 38.719 | 0.64 | 0.9745 | 17,653,220 | 23,927,906 | +22.2% | -35.5% |
| polyhaven:leafy_grass | organic | 2k | 4 | 30,758,376 | 38.217 | 7.02 | 0.9479 | 19,797,536 | 24,779,260 | +19.4% | -25.2% |
| polyhaven:green_metal_rust | rust | 2k | 4 | 30,758,376 | 52.146 | 0.00 | 0.9046 | 12,226,783 | 19,952,485 | +35.1% | -63.2% |
| polyhaven:blue_painted_planks | painted | 2k | 4 | 30,758,376 | 41.244 | 3.16 | 0.9575 | 16,405,930 | 23,920,563 | +22.2% | -45.8% |
| ambientcg:Bricks097 | brick | 2k | 5 | 15,379,320 | 40.710 | 4.05 | 0.9426 | 8,381,423 | 11,002,764 | +28.5% | -31.3% |
| ambientcg:Concrete034 | concrete | 4k | 4 | 61,516,664 | 47.600 | 2.02 | 0.9710 | 25,970,923 | 37,244,376 | +39.5% | -43.4% |
| ambientcg:Concrete047A | concrete | 2k | 5 | 30,758,376 | 39.504 | 3.21 | 0.9657 | 16,871,090 | 22,033,383 | +28.4% | -30.6% |
| ambientcg:Wood051 | wood | 2k | 4 | 30,758,376 | 47.065 | 2.37 | 0.9274 | 12,741,899 | 18,048,589 | +41.3% | -41.6% |
| ambientcg:WoodFloor064 | wood | 2k | 4 | 30,758,376 | 48.835 | 0.45 | 0.9136 | 9,522,350 | 17,086,724 | +44.4% | -79.4% |
| ambientcg:Metal032 | metal | 2k | 5 | 30,758,376 | 48.736 | 0.00 | 0.9729 | 9,688,757 | 16,962,959 | +44.9% | -75.1% |
| ambientcg:Metal063 | rust | 2k | 5 | 30,758,376 | 42.881 | 0.00 | 0.9743 | 11,084,802 | 19,200,226 | +37.6% | -73.2% |
| ambientcg:Fabric085 | fabric | 2k | 5 | 30,758,376 | 42.877 | 3.56 | 0.9508 | 17,335,431 | 21,887,820 | +28.8% | -26.3% |
| ambientcg:Carpet016 | fabric | 2k | 5 | 30,758,376 | 44.074 | 4.05 | 0.9266 | 17,043,109 | 22,234,152 | +27.7% | -30.5% |
| ambientcg:Rock058 | rock | 2k | 5 | 30,758,376 | 45.065 | 3.57 | 0.9513 | 16,369,265 | 21,645,245 | +29.6% | -32.2% |
| ambientcg:Rock064 | rock | 2k | 5 | 30,758,376 | 40.217 | 3.37 | 0.9510 | 8,783,541 | 21,755,530 | +29.3% | -147.7% |
| ambientcg:Asphalt033 | ground | 2k | 5 | 30,758,376 | 40.214 | 6.72 | 0.9537 | 17,575,036 | 21,988,406 | +28.5% | -25.1% |
| ambientcg:Road012A | ground | 2k | 5 | 30,758,376 | 41.876 | 6.65 | 0.9635 | 17,391,852 | 21,656,649 | +29.6% | -24.5% |
| ambientcg:Tiles141 | tile | 2k | 4 | 30,758,376 | 45.041 | 1.21 | 0.9528 | 11,839,342 | 18,492,216 | +39.9% | -56.2% |
| ambientcg:Plaster001 | plaster | 2k | 4 | 30,758,376 | 44.862 | 5.71 | 0.9627 | 14,454,846 | 19,033,963 | +38.1% | -31.7% |
| ambientcg:Grass001 | organic | 2k | 5 | 30,758,376 | 38.570 | 9.86 | 0.9105 | 18,149,560 | 22,190,886 | +27.9% | -22.3% |
| ambientcg:PaintedPlaster017 | painted | 2k | 4 | 15,379,320 | 43.773 | 4.50 | 0.9658 | 5,778,515 | 9,479,658 | +38.4% | -64.1% |
| ambientcg:Ground037 | organic | 2k | 5 | 30,758,376 | 33.745 | 7.07 | 0.9623 | 17,507,542 | 21,854,665 | +28.9% | -24.8% |
| **corpus** | 36 materials | | | **1,384,125,776** | **43.335** (mean) | **3.14** (mean) | **0.9531** (mean) | **682,784,629** | **978,333,936** | **+29.3%** | **-43.3%** |

Notes:

- Raw BC is the rgbcx block payload for all eleven BC textures over the full mip chain (base colour as BC1, the other ten material channels as BC4). Quality is measured after decoding mip 0 and comparing against the source maps; PSNR pools all 13 channels in [0,1], normal p99 is the 99th-percentile normalTS angle, BBGR is the block-boundary gradient ratio (1.0 = no seams).
- Missing maps use the neutral defaults in `latent_texture::material::CHANNEL_DEFAULTS`: roughness 1.0, flat normal (0.5, 0.5, 1.0), AO 1.0, metalness/displacement/mask/thickness 0, base colour mid grey. ambientCG materials without AO or metalness exercise these defaults.
- zstd -19 split compresses each texture's endpoint bytes and index bytes separately (BC1 4+4, BC4 2+6) over its whole mip chain. Lossless mode is the NTCL U1 spec encoder from the lossless-mode work: it rebuilds the exact BC texels and stores predictor probabilities plus residuals. Savings are `(1 - lossless / baseline)`.
- Source assets, authors, licenses and URLs are in `docs/data-sources.md`; pinned URLs, checksums and sizes are in `tools/corpus-manifest.tsv`; `tools/fetch-bench-data.sh` downloads and verifies them into the gitignored `data/corpus`.
