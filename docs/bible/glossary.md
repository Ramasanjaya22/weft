# Glossary

| term | meaning |
|---|---|
| NTC | Neural Texture Compression, Intel's technique and sample: BC1 latents plus an MLP decoder. |
| TSNC | Intel's newer texture set neural compression bundle format (`.tsnc`). |
| NTBC | Neural Texture Block Compression; AMD's line of work, read as theory only. |
| latent | One of four BC1 textures whose sampled RGB values feed the MLP. |
| lane | One input or output slot of the MLP; input lanes 0..15, output lanes 0..15. |
| LOD lane | Input lane 12, `mip / log2(base_width)` clamped to [0,1]. |
| MLP | Multi-layer perceptron: 13 -> 64 -> 64 -> 13, padded 16 -> 64 -> 64 -> 16. |
| coopmat | `VK_KHR_cooperative_matrix`; 16x16x16 fp16 A/B, f32 C/D matvecs in this repo. |
| coopmat32 | 32x32 output tile kernel with a 32 KiB LDS palette grid, two workgroups per CU. |
| coopmat16 | Legacy 16-pixel cooperative-matrix kernel, benchmark baseline. |
| wide | coopmat32-wide, previous 58 KiB f32-texel LDS budget, benchmark baseline. |
| LDS | Local data share, workgroup shared memory on RDNA. |
| VGPR / SGPR | Vector / scalar general-purpose registers reported by RADV shader stats. |
| PSNR | Peak signal-to-noise ratio, `10 log10(1/MSE)` over [0,1] values. |
| BBGR | Block-boundary gradient ratio; decoded boundary gradient divided by reference. |
| normal p99 | 99th percentile angle error between decoded and reference unit normals. |
| unorm8 | 8-bit normalized output: clamp to [0,1], multiply 255, add 0.5, truncate. |
| RD curve | Rate-distortion comparison: quality against bytes at several byte points. |
| run-capped.sh | Resource-cap wrapper used for builds, tests and GPU commands. |
| kill gate | CPU-only feasibility test in `bakeoff-cpu` that can stop a direction before GPU work. |
| ULP | Unit in the last place: the gap between adjacent f32 values at a magnitude. Counts compare only inside one binade (Goldberg 1991). |
| BD-rate | Bjontegaard delta rate: average byte difference between two RD curves at equal quality, from a cubic fit; needs four points per curve (VCEG-M33). |
| test oracle | The independent judge a check compares against, derived from a paper or spec, never from the code under test. |
| catastrophic cancellation | Subtracting nearly equal floats loses leading bits; `lerp` lowered as `g + b*(m - g)` does this when `b` is near 1. |
| float atomic add | `VK_EXT_shader_atomic_float` `shaderBufferFloat32AtomicAdd`, the Vulkan alternative to Intel's compare-exchange gradient loop. |
| QAT | Quantization-aware training: the forward pass simulates the target quantization (BC1 endpoints in Intel's trainer) so weights adapt to it. |
