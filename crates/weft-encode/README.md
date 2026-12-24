# weft-encode

Compress PBR material channels into an Intel TSNC (`.tsnc`) neural texture bundle on a Vulkan
GPU, and decompress it. Part of [weft](../../README.md).

```rust,no_run
use weft_encode::{compress, decompress, CompressOptions, Material, Preset};

let material = Material::from_polyhaven_dir("data/corpus/polyhaven/brick_wall_09")?;
let bundle = compress(&material, Preset::High, &CompressOptions::default())?;
bundle.write("brick.tsnc")?; // also writes brick.channels
let mip0 = decompress(&bundle.bytes, 0)?;
# Ok::<(), weft_encode::Error>(())
```

Or build a [`Material`] from your own planes with `Material::new(size)` and `push(name, plane)`.

- **No shader toolchain.** Intel's training kernels (MIT) are compiled once with dxc and
  committed as SPIR-V in `spirv/`; `tools/build-encoder-spirv.sh`
  regenerates them, except the `*_rdo` kernels, whose HLSL changes are not in the repo yet.
- **Desktop stays responsive.** Training runs on a compute-only queue at low global priority,
  five iterations per submit.
- **Intel's recipe by default.** `CompressOptions::prefer_normals` (CLI `--prefer-normals`)
  trains `normal_*` channels for their worst-case error instead: better normal p99, lower PSNR
  and FLIP. On held-out materials neither setting beats a BC5 normal layout on normal p99; see
  `docs/bible/decisions.md`.
- **Deterministic.** The same input on the same device gives byte-identical files.
- **Limits.** 1 to 12 varying channels, padded to a square power of two up to 4096, one
  Vulkan 1.3 device with float atomics.

Command line: `weft compress` and `weft decompress`, see the top-level README.
