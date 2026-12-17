# Changelog

## Unreleased

- Spec v1 `docs/spec/rdna-latent-v1.md`; parser mutation test (4000 rounds, no panic).
- `rdtx dds-cache --bc7 --bc7enc PATH`: BC7 base/arm cache (4K: 78,294,360 B vs 357,913,936 B RGBA8 mips).
- Godot `EditorImportPlugin` addon (`slice/addons/rdna_latent/`) imports `.tsncx` automatically;
  `godot --headless --import` tested.

- `rdtx dds-cache INPUT OUT_DIR`: GPU decode of every mip to engine-native DDS (BC1 base/arm,
  BC5 normal, BC4 displacement) for Unreal/Unity; 4K brick 55,924,712 B vs 357,913,936 B RGBA8 mips.
- `rdtx conformance gen|check [--gpu]` and `conformance/` vector v1 (SHA-256 hashes, GPU 1e-3 bar).
- `integrations/unreal/` batch converter and DDS workflow, `integrations/unity/` P/Invoke wrapper,
  `integrations/fidelityfx/` HLSL kernel + adapter header + checks (SDK backends are Windows-only).
- `docs/bible/reference/formats.md`: DDS cache and conformance sections.

- `rdtx import --material FOLDER --out NAME.tsncx --preset P`: folder of material maps at any
  resolution -> one `.tsncx` on the GPU (highest resolution of each map wins).
- `rdtx godot-export`: flat `RLGK` GPU cache for the Godot slice (f32 weights, BC1 blocks, mip table).
- `crates/rdna-latent-ffi`: C ABI (`rdna_version`, `rdna_channels`, `rdna_channel_count`,
  `rdna_decode_mip`) + `include/rdna_latent.h`; Linux release tarball via `tools/package-release.sh`.
- `slice/`: Godot 4.8 vertical slice (GDScript + RenderingDevice compute, 4K material, lit moving
  camera, metrics) with quickstart and GPU CI workflow `.github/workflows/gpu-slice.yml`.

## v0.2.1 (2026-12-17)

- **`.tsncx` container** (magic `TSNX`): one file with the `.tsnc`, an optional NP03 plane, channel
  names and source size, 125 bytes of overhead. `rdtx tsnx pack|info|unpack`; `rdtx rd`,
  `rdtx tsnc-bench` and `rdtx decompress` read it (and `decompress` writes `normal.png` from the
  plane). Format in `docs/bible/reference/formats.md`.
- **Packed fused output:** with unorm8 output the kernel appends one `snorm2x16` word for (nx, ny).
- **Faster fused fetch on random samples:** the plane block is fetched before the network runs;
  the random-view extra fell from about +83% to about +25%.

## v0.2.0 (2026-12-17)

- **Fused NP03 fetch in the TSNC kernel.** `TsncGpu::set_normal_plane` uploads an NP03 plane and
  `run_frame_normals` / `decode_mip_normals` append a unit normal (nx, ny, nz) after the TSNC channels
  in the same dispatch: one block read per sampled texel, no level written. Output is bit-identical
  to decoding the plane in a separate pass. `rdtx tsnc-bench --normal-plane FILE` verifies and times it.
  The kernel without a plane is unchanged (specialisation constant `NORMALS = 0`).

- Extended normal plane NP03 (opt-in sidecar, not `.tsnc`-compatible): BC4 3-bit blocks with the
  worst 10% upgraded to 4-bit indices, full mip chain, Z rebuilt. `rdtx normal-plane --method np03`
  encodes (deterministic), `--verify-gpu` checks the new Vulkan shader `np03_decode.comp`
  against the CPU reference, `rdtx rd --normal-plane` scores it, `tools/np03-eval.sh` reproduces
  the six-material run. At 9,491,172 B it beats the BC5 layout at 9,538,912 B on PSNR, normal p99
  and FLIP on five of six materials; green_metal_rust loses 0.95 dB PSNR. The earlier mip0-only
  equal-byte claim is corrected in `docs/bible/decisions.md`.
- `rdtx compress --no-normals`, `rdtx rd --normal-plane`.
- `rdtx normal-plane --bench-gpu` times the NP03 GPU decode per level; the shader now uses an 8x8 2D
  dispatch (level 0 283 us -> 206 us). `green_metal_rust` still loses PSNR at MEDIUM (negative result).

### Encoder

- Deterministic training: fixed-point int32 gradient accumulation (`TSNC_GRADIENT_FIXED`, scale
  2^14) replaces order-dependent float atomics/reductions, and the Adam dispatch width in
  threads is now a multiple of 32 (fixed a host aliasing race). Two LOW runs on the same
  material are bit-identical; LOW training time on brick_wall_09 fell from 271 s to 105 s.
- `rdtx compress --texture` accepts rectangular and non-power-of-two inputs (clamp-to-edge
  padded to the next power-of-two square, original size in `NAME.dims`, cropped back by
  `rdtx decompress`), up to a padded side of 4096.
- Materials with 1 to 12 varying channels are accepted (was 4 to 12); 1-3 channels are padded
  internally and the sidecar lists only real channel names.
- New optional presets: `ultra` (four full-resolution latents, 11.2 MB) and `wide` (64-wide
  MLP, same latent layout as `high`, ~7.0 MB). `--normal-boost K` scales normal gradients
  relative to Intel's recipe.


## v0.1.0 (2026-12-17)

First release: encoder and decoder for Intel's TSNC neural texture format (`.tsnc`), in Rust
with Vulkan compute, measured on an AMD RX 9060 XT (RDNA4) under RADV.

### What you get

- `rdtx compress` and `rdtx decompress`, and the `rdna-latent-encode` library
  (`compress`, `decompress`). Four presets: PREVIEW, LOW, MEDIUM, HIGH. Intel's training kernels
  ship as committed SPIR-V, so no shader toolchain is needed.
- The decoder: `rdna-latent` (CPU reference) and `rdna-latent-vk` (Vulkan, cooperative-matrix
  kernels), unchanged in quality: GPU against CPU stays under the 1e-3 bar.
- `rdtx rd`: rate-distortion against BC1/BC4 and a BC5 normal layout, BD-rate, and FLIP on a
  lit render (`--flip`, NVIDIA's reference implementation via `nv-flip`).

### What the measurements say

On six CC0 materials, against a BC5 normal layout at similar bytes, TSNC from this encoder wins
on pooled PSNR and on FLIP of a lit render, and **loses on worst-case normal error (normal
p99)**, most visibly on sharp normal detail seen close up. Against plain BC1/BC4 it wins on all
three on most materials. `--prefer-normals` trades PSNR and FLIP for better normal p99. Numbers,
the held-out check and the negative results: `docs/bible/decisions.md`.

### Fixed before release

- Encoded bundles now pad the last layer to a multiple of three outputs (zero weights), as
  Intel's bundles do. Earlier builds wrote e.g. 10 outputs, which the CPU decoder accepted but the
  GPU decoder rejected. Measurements in the docs used CPU decode and are unaffected; padded files
  are 68 to 136 bytes larger.
- `rdtx compress` creates the output folder and names the file in write errors.
- GPU training no longer makes the desktop lag (compute-only queue, low global priority, short
  submits).

### Limits

- Square power-of-two inputs, 4 to 12 varying channels.
- Training uses float atomics: two runs are close, not bit-identical.
- Tested on one GPU (RX 9060 XT) with RADV on Linux. Other Vulkan 1.3 devices with float atomics
  should work; they are unmeasured.
- Not published to crates.io.
