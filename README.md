<h1 align="center">weft</h1>

<p align="center"><a href="video/weft-41s.mp4"><img src="video/weft-demo.webp" alt="weft — 41 second product demo" width="720"></a></p>

<p align="justify"><strong>weft</strong> is a neural texture codec for PBR materials. Give it a folder of texture maps — base colour, normal, AO, roughness, metalness, displacement — and it trains a small neural network on your GPU, then packs the whole material into one compact <code>.weft</code> file. At runtime a compute shader rebuilds every channel, or you can bake the material into ordinary DDS/BC textures for your engine. It is written in Rust, uses plain Vulkan compute, and is MIT licensed with no royalties.</p>

<p align="justify">It started as <code>rdna-latent</code> (formerly <code>ntc-rs</code>) and was renamed to <code>weft</code>. The base bundle format follows Intel's open TSNC sample; weft adds an optional normal plane, a single-file container, a deterministic encoder, a conformance vector and engine caches.</p>

## Why people use it

| | |
|---|---|
| **Small files** | A 4K material that is 107 MB of PNG maps becomes a single 14.9 MB `.weft` file. A 4K reference set that is 447 MB uncompressed becomes 28 MB (16× smaller). |
| **Fast decode** | A 4096² × 16-channel material decodes in **6.36 ms** on an RX 9060 XT (32.4 TFLOP/s). Sampling a 1440p plane costs 0.64 ms. |
| **Trustworthy** | The GPU decoder matches the CPU reference to 0.000928 max absolute error (bar 1e-3). Encoding the same material twice gives byte-identical files. |
| **Good where BC5 hurts** | The optional normal plane beats the BC5 layout at equal bytes on 5 of 6 test materials, with one loss shown honestly. |
| **Engine friendly** | `weft dds-cache` turns a `.weft` into native BC1/BC5/BC4 or BC7 DDS with the full mip chain: 45 MB instead of 268 MB of RGBA8 mips for the three render maps. |

## Try it

You need Rust and a Vulkan 1.3 GPU (the fast path uses cooperative matrices; a scalar fallback works without them).

```sh
# Build the CLI
cargo build --release -p weft-cli
./target/release/weft --help

# One folder of maps -> one .weft container (trains on your GPU)
./target/release/weft import --material my_material/ --out material.weft --preset low

# Bake engine-ready DDS (DirectX normal convention for Unreal, all mips)
./target/release/weft dds-cache material.weft out/ --flip-normal-y

# Check a decoder against the conformance vector
./target/release/weft conformance check conformance --gpu
```

<p align="justify">The Godot 4 demo lives in <a href="slice/README.md"><code>slice/</code></a>: import a 4K material, decode it on the GPU into textures, and see it on a lit, moving camera. It runs in under ten minutes with <code>slice/tools/run-slice.sh</code>. The Unreal, Unity and FidelityFX integration notes are in <a href="integrations/"><code>integrations/</code></a>.</p>

## How it works

1. **Train.** `weft import` (or `weft compress`) trains four BC1 latent textures and a small fp16 network on the GPU. Presets trade training time and file size for quality: `preview`, `low`, `medium`, `high`, `ultra`, `wide`.
2. **Store.** Everything lives in one file. A `.weft` container holds the `.tsnc` bundle, optional normal plane, channel names and source size. The optional NP03 plane stores direct normals in 3-bit blocks, upgrading only the worst 10% of blocks to 4-bit, with a full 12-level mip chain and Z rebuilt in the shader.
3. **Decode or bake.** A Vulkan compute shader samples the latents and runs the network in one dispatch, or `weft dds-cache` decodes every mip and writes ordinary DDS BC textures for engines. There is also a C ABI (`libweft_ffi.so`, `weft.h`) and a reference CPU decoder.

## Results at a glance

<p align="justify">Measured on an AMD Radeon RX 9060 XT (RDNA4, Linux, RADV). Every number is reproducible; the full tables and commands are in <a href="docs/bible/reference/numbers.md"><code>docs/bible/reference/numbers.md</code></a>.</p>

| What | Result |
|---|---|
| 4K material, PNG maps → `.weft` | 106.9 MB → 14.86 MB (7.2× smaller) |
| 4K uncompressed reference set | 447 MB → 28 MB (15.99× smaller), 33.1 dB |
| Decode 4096² × 16 channels | 6.36 ms, 32.4 TFLOP/s |
| GPU vs CPU reference | 0.000928 max abs |
| 2K extended bundle vs BC5 layout | 9.49 MB vs 9.54 MB; wins PSNR, normal p99 and FLIP on 5 of 6 materials; one loses 0.95 dB PSNR |
| 4K DDS cache (base/normal/arm) | 44.7 MB BC vs 268 MB RGBA8 mips |

The [dev log](docs/bible/decisions.md) keeps the negative results too — what did not work and why.

## What is tested, and what is not

- **Tested:** Godot 4.8 slice (compute decode, 4K material, lit moving camera), Linux with an AMD RX 9060 XT under RADV, the CLI and the CPU reference decoder.
- **Prototype, not run in engine:** the Unreal plugin (commandlet + editor Python importer) is written blind, the Unity wrapper is uncompiled, and the FidelityFX HLSL/header prototype was checked but its SDK backends are Windows-only.
- **Not measured:** Intel and NVIDIA GPUs, DX12 and Metal backends, streaming or virtual textures. Only one GPU was available for measurements.
- **Limits:** inputs are padded to a square power-of-two size up to 4096 per side; 1–12 varying channels; training needs float atomics on the GPU; the normals in source maps use the OpenGL +Y convention (use `--flip-normal-y` for DirectX/Unreal).

## Spec, docs and license

<p align="justify">The format and conformance rules are in <a href="docs/spec/weft-v1.md"><code>docs/spec/weft-v1.md</code></a>; legacy <code>.tsncx</code> files with magic <code>TSNX</code> are still read. The hands-on guide to the numbers, kernels and decisions is the <a href="docs/bible/README.md">bible</a>, and the 41-second demo is <a href="video/weft-41s.mp4"><code>video/weft-41s.mp4</code></a>.</p>

<p align="justify">MIT. Not affiliated with or endorsed by AMD, Intel or Epic. AMD, RDNA, Unreal and FidelityFX are trademarks of their owners.</p>
