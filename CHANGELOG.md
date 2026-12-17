# Changelog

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
