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

## Stage 1 dispatched on the GPU (2026-12-16)

`lab/spv-dispatch` hosts `init_latent` with our own `ash` code. On an RX 9060 XT (RADV GFX1200),
one group of 32x32 over a 64x64 latent:

```
endpoint0 : 768 slots at +3.0 (expected 768)
endpoint1 : 768 slots at -3.0 (expected 768)
unexpected: 0    selectors written: 0
buffer hash: 137c3b3b19ef2325   (identical on a second run)
init_latent: OK
```

Two things had to be right and both were checked against the HLSL, not against the output:
the descriptor map (b0, t10, t11, u20 after `-fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 20 0`,
because dxc otherwise gives the cbuffer and every structured buffer binding 0) and the index
math `base = mipOffset + width * height + blockIndex * 6 + channel`, which is what makes the
expected counts 768/768.

Next in order: `adam` (needs the weight, moment and gradient buffers plus a larger constant
block), then `backward` with the shim, which is the only stage whose cost is still unmeasured.

## Stage 2: adam on the GPU (2026-12-16)

Full write-up and reproduction: `lab/spv-dispatch/README.md` (`lab/spv-dispatch/run.sh`, about 36 s
from an empty directory).

- The cbuffer offsets read from the compiled SPIR-V match Intel's own `TSNC_STATIC_ASSERT`s
  (40 B, learning rate at 16).
- Against Adam written from the paper, Intel's kernel misses the pre-declared bar on the second
  moment: 691 ULP. RADV lowers `lerp` as `g + b*(m - g)`, which cancels about ten bits when b2 is
  0.999. Shown by the ISA dump, and by a host model of those exact instructions that matches the
  GPU to 0 ULP.
- `shim/adam-paper-form.sh` switches the moments to `b*m + (1 - b)*g` behind
  `-DTSNC_ADAM_PAPER_FORM=1`. That build passes every check on four seeds: 3 ULP on v, edge cases
  green, byte-identical across runs.
- Intel's compare-exchange gradient loop beats `VK_EXT_shader_atomic_float` here except under
  16-slot contention, and float atomics on host memory are two orders of magnitude slower.

Next: `backward` with the wave shim, the last kernel whose cost is unmeasured.

## Stage 3: backward on the GPU (2026-12-16)

**Correction to the first table:** `backward + shim` showed "ok, spirv-val clean" because it
compiled. It was not runnable on AMD. `WaveMatch` lowers to `SPV_NV_shader_subgroup_partitioned`,
which only NVIDIA implements, and RADV segfaulted in `vkCreateComputePipelines` on it. The
validation layer named the extension. The shim now emulates `WaveMatch` as well, counting only
active lanes, and `run.sh` flags any build that still carries the NVIDIA extension. Lesson:
`spirv-val` says a module is well formed, not that a device supports it. A build only counts once
it has been dispatched.

Results, full write-up in `lab/spv-dispatch/README.md`:

- All three gradient stores (Intel's algorithm on the shim, a waterfall loop, a per-lane
  compare-exchange) match a finite-difference oracle within the pre-declared bar. A 1% loss-scale
  mutation fails every row.
- Waterfall is 4.2-4.5x faster than the shim (13-17 ms against 55-78 ms for 262,144 samples).
  Per-lane is slowest, at 214-218 ms.
- Intel's latent backward is a straight-through estimator through both the quantizer and the
  sigmoid. Read from the code, and the GPU matches it.

Every Intel training kernel now runs on this machine: `init_latent`, `adam`, `backward`. What is
left for an end-to-end encoder is host work: the training loop, the target textures, the mip
chain, and the `.tsnc` writer.

## Stage 4: end-to-end encoder (2026-12-16)

The host training loop drives all three kernels through Intel's four presets and writes `.tsnc`
files that the repo's own reader parses. `weft rd` scores them against BC. Results and
BD-rates are in `lab/spv-dispatch/README.md`, reproducible with `lab/spv-dispatch/rd.sh`. HIGH
lands within 0.11 dB of the earlier independent CPU probe. That earlier route A note ("not
reachable in this budget", from the `re-encoder` worker) no longer holds: route A trained all four
presets in about 32 minutes of GPU time.
