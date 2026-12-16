# Can Intel's compress path be built on Linux/AMD? (measured, 2026-12-16)

Answer: **yes for the kernels, no for their host.** Intel's three training kernels compile to
valid SPIR-V on this machine, one of them only after a two-function shim. Their D3D12 host does
not, which is the one piece we would replace with our own Rust host anyway.

Reproduce: `lab/dxc-oracle/run.sh [work-dir]` (7 s from scratch, bash only, no Python).
It fetches `intel/tsnc` at `36d994ae` (no LFS), installs the Linux DirectX Shader Compiler into
`$HOME/.local/share/dxc-1.10.2611` if absent, then writes `results.tsv`.

## Results

| target | compiler | result | detail |
|---|---|---|---|
| `tsnc_shared/tsnc_half.cpp` | clang++ | ok | needs `-D__cdecl= -D__success(x)=` |
| `tsnc_shared/tsnc_bc1.cpp` | clang++ | ok | same shims |
| `tsnc_shared/tsnc_serializer.cpp` | clang++ | ok | same shims |
| `tsnc_shared/tsnc_prefilter.cpp` | clang++ | ok | same shims |
| `tsnc_shared/tsnc_texture_bundle.cpp` | clang++ | ok | same shims |
| `tsnc_decompress/tsnc_decompress.cpp` | clang++ | ok | decompress host is portable too |
| `tsnc_compress/tsnc_compress.cpp` | clang++ | **fail** | `agility/include/d3d12.h` (D3D12 agility SDK) |
| `optimizer/adam` | glslang 11.16 | fail | `float16_t` unsupported (dxc-only 16-bit type) |
| `optimizer/adam` | dxc 1.10.2611 | **ok** | 2,948 B SPIR-V |
| `optimizer/init_latent` | dxc 1.10.2611 | **ok** | 3,516 B SPIR-V |
| `optimizer/backward` | dxc 1.10.2611 | fail | `WaveMultiPrefixCountBits` has no SPIR-V backend |
| `optimizer/backward` + shim | dxc 1.10.2611 | **ok** | 366,620 B SPIR-V, `spirv-val` clean |
| `decompress/inference` | — | skipped | library shader, no entry point; our Rust decoder covers it |

Flag facts that had to be discovered, not guessed: `-enable-16bit-types` is required for
`float16_t`; the entry selects itself with `-DTSNC_ENTRY_ADAM=1` / `TSNC_ENTRY_INIT_LATENT=1` /
`TSNC_ENTRY_BACKWARD=1`; the layer sizes (`TSNC_MODEL_LAYER1_IN=16`, `TSNC_MODEL_LAYER2_IN=16`,
`TSNC_MODEL_LAYER2_OUT=6`) come from `source/tsnc_compress/CMakeLists.txt`.

## The shim, and why it is small

`tsncStoreGradient` in `tsnc_training.hlsl` uses two DXIL-only intrinsics:

- `WaveMultiPrefixCountBits(true, matchMask)` — this lane's rank inside its match group
- `WaveMultiPrefixSum(value, matchMask)` — prefix sum over that group

The kernel only needs "am I the last lane of my group" and the group total. The shim counts
lower lanes that carry the same index with `WaveReadLaneAt`, which is exact. Cost: one broadcast
per lane per gradient store, i.e. deliberately slow and unmeasured on device. That is the trade:
buildable in 40 lines versus not buildable at all.

`shim/apply.sh` patches a fetched tree in place; `shim/tsnc_wave_shim.hlsl` is the code.

## What this decides, and what it does not

Decides: the encoder direction does **not** need Intel's C++ host and does **not** need a rewrite
of their math. Their kernels are reachable from Vulkan through dxc, and their serializer, BC1
decoder and prefilter compile as plain C++ if a host ever needs byte-exact output.

Does not decide: speed. The shim has never run on a GPU, the SPIR-V has never been dispatched by
our `ash` code, and nothing here says the training loop converges to the quality their D3D12 path
reaches. Those are the next three measurements, in that order, and each one is cheap.

## Tooling note

`dxc` lives at `$HOME/.local/share/dxc-1.10.2611/bin/dxc`, outside `PATH`, installed by this
script only. It is a lab tool: no product build depends on it, and the Rust crates still build on
a machine without it.
