# Big picture

Neural texture-set compression shrinks a PBR material set from RGBA8 to BC1 latents plus a tiny MLP, then reconstructs
13 channels in a compute shader. On the RX 9060 XT it is 15.986x smaller than RGBA8 at
33.108 dB PSNR ([N-psnr-ntc](reference/numbers.md#n-psnr-ntc)). rdna-latent implements the decode side in Rust on Vulkan compute.

## The problem

A 4K PBR material set has five RGBA8 textures. The reference michel set is 447,392,580 bytes
([N-bytes-uncompressed](reference/numbers.md#n-bytes-uncompressed)). Block compression helps
(BC6H is 111,848,220 bytes, [N-bytes-bc6h](reference/numbers.md#n-bytes-bc6h)), but BC6H is
fixed-rate and still carries every channel separately.

Neural texture compression stores the material in a compressed latent space and learns a
small network to expand it. The cost moves from bytes to shader work: you decode on the GPU
instead of sampling a block format through texture units.

## The format in one page

Intel's NTC stores four BC1 textures ("latents") and one MLP (`mlp_0.bin`). For each output
texel:

1. Sample the four BC1 planes bilinearly at `uv + planeOffset`, with clamp-to-edge.
2. Pack the 12 latent values plus the LOD lane into a 16-wide vector.
3. Run `16 -> 64 -> 64 -> 16` MLP (ReLU on the two hidden layers) with fp16 weights and f32
   accumulation.
4. Take 13 output lanes as material channels; lane 13..15 are padding.

Total for michel: four `.bc1` files plus `mlp_0.bin` = 27,985,800 bytes
([N-bytes-ntc](reference/numbers.md#n-bytes-ntc)).

## Integration points and VRAM

| point | what happens | saves VRAM? |
|---|---|---|
| load | copy latents + MLP into buffers or images | no, it is the storage |
| install | pick the kernel for the device | no |
| stream | upload latents/weights once, keep resident | no |
| sample time | run the decode kernel or shader for the frame | yes, the resident set is 27,985,800 B instead of 447,392,580 B ([N-bytes-ntc](reference/numbers.md#n-bytes-ntc)) |

Only the sample-time path saves VRAM. The others still store latent-set bytes instead of RGBA8,
but the decoder is the point of the format.

## Where rdna-latent sits

| project | what it does | relation |
|---|---|---|
| Intel NTC (`TextureSetNeuralCompressionSample`) | original D3D12 sample, BC1 latents + MLP | source of formats and weights; ported here |
| Intel TSNC (`intel/tsnc`) | newer bundle format `.tsnc`, smaller network | reader, CPU decode, Vulkan kernel and CLI commands added |
| AMD NTBC | neural block compression, predicts BC blocks | read as a theory base; rdna-latent does not implement it |
| rdna-latent | Rust decode SDK, Vulkan compute on AMD RDNA | this repo |

## Goals

- Decode Intel NTC at sample time on AMD RDNA with Vulkan compute only.
- Keep CPU and GPU latents bit-identical; keep GPU/CPU material error under 1e-3.
- Measure every claim on real hardware: size, PSNR, normals, timing, occupancy.
- Read and measure Intel `.tsnc` bundles without Python.

## Non-goals

- D3D12 renderer, DirectX Cooperative Vectors, Intel/NVIDIA specific paths.
- Python tooling. Shell and Rust only.
- Lossy training of a new block-domain codec (both gates failed; see `docs/GATE.md`).
- Encoding a latent set from source textures. The shipped latents and MLP are inputs.
