# Godot 4 vertical slice

A 4K material, one import command, one `.tsncx`, decoded on the GPU and drawn on a lit, moving
camera in Godot 4.8 (Vulkan Forward+). This is an adoption prototype, not an engine plugin: it
uses GDScript + `RenderingDevice` compute, not a GDExtension.

## Quickstart (under 10 minutes on Linux + Vulkan)

From the repository root:

```sh
cargo build --release -p rdna-latent-cli       # builds rdtx
slice/tools/fetch-material.sh                  # 4K brick_wall_001 JPGs into slice/assets (14 MB)
./target/release/rdtx import --material slice/assets --out slice/material.tsncx --preset low
~/bin/godot --headless --import --path slice        # addon importer runs rdtx godot-export -> .res
~/bin/godot --path slice --display-driver x11 --rendering-driver vulkan
# or: /home/rama/.local/bin/godot ... (path to your Godot 4.8 binary)
```

`rdtx import` reads every `*_{diffuse,nor_gl,arm,disp}_*` map at the highest resolution it finds
(4K here), trains on the GPU and packs one `.tsncx` (base bundle, channel names, source size).
The addon `addons/rdna_latent/` registers an `EditorImportPlugin` for `.tsncx`: on import it runs
`rdtx godot-export` and stores the flat `RLGK` cache (f32 weights, BC1 blocks, mip table, channel
names) in an `RdnaLatentBundle` resource. The manual `rdtx godot-export` path still works as a
fallback (`material.rlgk`). The scene decodes the 4096x4096 bundle with a
compute shader (`decode.glsl`) into three RGBA8 textures (base, normal, arm), uploads them once as
`ImageTexture` with mips, and puts them on a `PlaneMesh` with `render.gdshader` (albedo, normal map,
AO/roughness/metalness) under a raking directional light and an orbiting camera.

## What it measures (written to `slice/out/metrics.json`)

- `compute_ms`: time for the GPU decode dispatch (best of 3), 4096x4096, 10 outputs.
- `transfer_ms`: readback + `ImageTexture` upload + mip generation, one time at load.
- frame time average / median / p95 / p99 over 240 frames after 40 warm-up frames (vsync off).
- PSNR of each decoded map against the source JPG (sampled every 8th texel in both axes).
- VRAM: three 4096x4096 RGBA8 textures + network/latent buffers.

Run with `run-capped.sh --gpu` when other GPU work may be running (one GPU job at a time).

## Choices this slice settled (see docs/bible/decisions.md)

- **GDScript + local RenderingDevice + ImageTexture upload** instead of GDExtension or a main-RD
  compute pass: the main RenderingDevice cannot submit/sync compute lists from GDScript, and local
  RD textures cannot be wrapped by `Texture2DRD` across devices. Decode-once + upload costs 130 ms
  at load on this machine and leaves the per-frame cost at plain texture sampling.
- **Sample-time fused decode** was measured with the same slice material earlier through
  `rdtx tsnc-bench --normal-plane`: +0.13 ms on a 2560x1440 plane over a 0.63 ms base decode, and
  +25% for random mip0 samples. That is a per-frame cost; decode-once spends 130 ms at load and
  ~0 per frame, so decode-once wins for a static material and sample-time wins for streaming.
- **Cache format `RLGK`** (flat f32 weights + raw BC1 blocks) keeps parsing out of GDScript and
  drops f16 support requirements. A product plugin should read `.tsncx` directly in Rust.

## Known gaps (not done here)

- No GDExtension / Unity / Unreal plugin; no DX12/Metal backend; only measured on RX 9060 XT,
  RADV, Linux.
- BC5-layout comparison is not measured inside Godot; use `rdtx rd` on the same 4K material.
- Normal maps assume OpenGL (+Y) convention; DirectX normal maps need a Y flip.
- No streaming/virtual texturing, no sRGB/linear edge cases beyond the shader hints above.
