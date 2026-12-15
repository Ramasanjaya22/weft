# ntc-rs bible

ntc-rs is a Rust SDK for neural texture-set compression (NTC) on AMD RDNA, Vulkan compute only.
It decodes Intel's NTC model: four BC1 latent planes plus a per-set fp16 MLP, turned into 13
material channels at sample time. It replaces the D3D12 demo path with `ash` compute and
`VK_KHR_cooperative_matrix`.

## Scoreboard

| item | value | source |
|---|---|---|
| NTC size vs uncompressed | 27,985,800 B vs 447,392,580 B (15.986x smaller) | [N-bytes-ntc](reference/numbers.md#n-bytes-ntc) |
| NTC quality vs uncompressed | 33.108 dB PSNR, max 0.991564 | [N-psnr-ntc](reference/numbers.md#n-psnr-ntc) |
| BC6H quality at 4x smaller | 29.122 dB PSNR | [N-psnr-bc6h](reference/numbers.md#n-psnr-bc6h) |
| fastest decode kernel | coopmat32 f32, 6.215 ms for 4096^2 x 16 channels | [N-bench-coop32](reference/numbers.md#n-bench-coop32) |
| speedup vs scalar | 4.65x | [N-speedup-scalar](reference/numbers.md#n-speedup-scalar) |
| GPU/CPU accuracy | 0.000928 max abs, under the 1e-3 bar | [N-verify-coop](reference/numbers.md#n-verify-coop) |
| TSNC sample-time decode | 0.774 ms for a 2560x1440 plane view | [N-tsnc-plane-f16](reference/numbers.md#n-tsnc-plane-f16) |

In flight, not shipped: lossless mode (item 100) and PR #18
(shared shader list, https://github.com/Ramasanjaya22/ntc-rs/pull/18). Lossless work
lives in the sibling worktree `../../../ntc-lossless/docs/LOSSLESS.md`.

## Chapters, in reading order

| chapter | what it answers |
|---|---|
| [00-big-picture.md](00-big-picture.md) | why NTC exists, where ntc-rs sits |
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
| [guides/08-library.md](guides/08-library.md) | call ntc-rs as a library |
| [guides/09-add-kernel.md](guides/09-add-kernel.md) | add a new kernel |
| [guides/10-add-shader.md](guides/10-add-shader.md) | add a shader |
| [reference/cli.md](reference/cli.md) | generated CLI reference |
| [reference/formats.md](reference/formats.md) | byte layouts |
| [reference/numbers.md](reference/numbers.md) | every measured number |
| [decisions.md](decisions.md) | ADR log |
| [known-issues.md](known-issues.md) | open defects |
| [roadmap.md](roadmap.md) | planned work |
| [glossary.md](glossary.md) | terms |

Run `tools/check-docs.sh` after editing any chapter.
