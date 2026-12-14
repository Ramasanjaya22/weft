# ntc-rs

Rust SDK for neural texture-set compression (NTC) on AMD RDNA, Vulkan compute only.

Ported from Intel's archived `TextureSetNeuralCompressionSample` (MIT). The D3D12 renderer,
DirectX Cooperative Vectors, and the Intel/NVIDIA specific paths are out of scope; the codec
daylight is the latent-space BC1 texture set plus the per-set fp16 MLP decoder, and the AMD
answer to cooperative vectors is `VK_KHR_cooperative_matrix`.

Reference data (Git LFS, not vendored) comes from the upstream sample via `tools/fetch-data.sh`.
