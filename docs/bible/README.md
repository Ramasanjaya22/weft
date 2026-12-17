# rdna-latent bible

rdna-latent is a Rust decoder for neural texture-set compression (Intel NTC) on AMD RDNA, Vulkan compute only.
It decodes Intel's NTC model: four BC1 latent planes plus a per-set fp16 MLP, turned into 13
material channels at sample time. It replaces the D3D12 demo path with `ash` compute and
`VK_KHR_cooperative_matrix`.

## Scoreboard

| item | value | source |
|---|---|---|
| latent-set size vs uncompressed | 27,985,800 B vs 447,392,580 B (15.986x smaller) | [N-bytes-ntc](reference/numbers.md#n-bytes-ntc) |
| latent-set quality vs uncompressed | 33.108 dB PSNR, max 0.991564 | [N-psnr-ntc](reference/numbers.md#n-psnr-ntc) |
| BC6H quality at 4x smaller | 29.122 dB PSNR | [N-psnr-bc6h](reference/numbers.md#n-psnr-bc6h) |
| fastest decode kernel | coopmat32 f32, warm: 6.215 ms and 33.12 TFLOP/s on RX 9060 XT, 4096^2 x 16 channels | [N-bench-coop32](reference/numbers.md#n-bench-coop32) |
| speedup vs scalar | 4.65x | [N-speedup-scalar](reference/numbers.md#n-speedup-scalar) |
| GPU/CPU accuracy | 0.000928 max abs, under the 1e-3 bar | [N-verify-coop](reference/numbers.md#n-verify-coop) |
| TSNC sample-time decode | 0.774 ms for a 2560x1440 plane view | [N-tsnc-plane-f16](reference/numbers.md#n-tsnc-plane-f16) |
| lossless BC, michel | exact, but 93,169,712 B vs 69,755,581 B for `zstd -19` split (+33.6%) | [N-lossless-michel](reference/numbers.md#n-lossless-michel) |
| corpus | 36 materials, lossless U1 larger than `zstd -19` split | [N-corpus](reference/numbers.md#n-corpus) |
| own-material TSNC probe (baseline .tsnc) | 38.018 dB, normal p99 10.68 deg; loses normals to BC5 (5.83 deg) | [probe rows](reference/numbers.md#n-probe-tsnc) |
| extended bundle NP03: adaptive 3/4-bit normal plane, full mip chain | at 9,491,172 B beats BC5 layout 9,538,912 B on PSNR, p99 and FLIP on 5 of 6 materials (brick 37.360 dB, 5.62 deg, FLIP 0.0339 vs 36.439 dB, 5.83 deg, 0.0399); green_metal_rust loses 0.95 dB PSNR | [N-np03-brick](reference/numbers.md#n-np03-brick), [N-np03-rust](reference/numbers.md#n-np03-rust) |

## Final status

The project shipped v0.1.0: the coopmat32 decode kernel, the `.tsnc` reader, kernel, benchmark,
and quality tool, the bake-off, the texture corpus, a lossless BC coder, and this bible. The
lossless coder is exact but not smaller than `zstd -19`. Encoder work resumed on 2026-12-17:
deterministic fixed-point training, flexible inputs, ULTRA/WIDE presets (PR #25), pre-registered
normal experiments (PR #26), and an opt-in extended bundle with a direct 4-bit-index normal
plane that beats the BC5 normal p99 floor on all six materials (PR #28; mip0 prototype). Open
ideas are in [roadmap.md](roadmap.md).

## Chapters, in reading order

| chapter | what it answers |
|---|---|
| [00-big-picture.md](00-big-picture.md) | why the format exists, where rdna-latent sits |
| [01-architecture.md](01-architecture.md) | crates, decode data flow, GPU and CPU sides |
| [02-concepts.md](02-concepts.md) | model, latents, lanes, formats, metrics |
| [03-kernels.md](03-kernels.md) | one table per kernel, how to reproduce the numbers |
| [guides/01-build-and-test.md](guides/01-build-and-test.md) | build and test under `run-capped.sh` |
| [guides/02-decode.md](guides/02-decode.md) | decode a texture |
| [guides/03-verify.md](guides/03-verify.md) | verify against the reference |
| [guides/04-benchmark.md](guides/04-benchmark.md) | benchmark, cold vs warm GPU clock |
| [guides/05-bakeoff.md](guides/05-bakeoff.md) | run the bake-off |
| [guides/06-compare-visual.md](guides/06-compare-visual.md) | compare and make a visual sheet |
| [guides/07-tsnc.md](guides/07-tsnc.md) | read, bench and measure a `.tsnc` |
| [guides/08-library.md](guides/08-library.md) | call rdna-latent as a library |
| [guides/09-add-kernel.md](guides/09-add-kernel.md) | add a new kernel |
| [guides/10-add-shader.md](guides/10-add-shader.md) | add a shader |
| [reference/cli.md](reference/cli.md) | generated CLI reference |
| [reference/formats.md](reference/formats.md) | byte layouts |
| [reference/numbers.md](reference/numbers.md) | every measured number |
| [lossless report](../perf/lossless/report.md) | lossless gates G1 to G5 and size tables |
| [context-mixing report](../perf/lossless/cm-report.md) | the second lossless coder |
| [corpus table](../CORPUS.md) | BC and lossless numbers for 36 materials |
| [decisions.md](decisions.md) | ADR log |
| [known-issues.md](known-issues.md) | open defects |
| [roadmap.md](roadmap.md) | open ideas, not pursued |
| [glossary.md](glossary.md) | terms |

Run `tools/check-docs.sh` after editing any chapter.
