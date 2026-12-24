# Call weft as a library

Depend on `weft` for parsing and the CPU reference, `weft-vk` for Vulkan decode, and
`weft-encode` for training. Not on crates.io yet, so use git.

## 1. Add the crates

```toml
[dependencies]
weft = { git = "https://github.com/Ramasanjaya22/weft" }
weft-vk = { git = "https://github.com/Ramasanjaya22/weft" }
weft-encode = { git = "https://github.com/Ramasanjaya22/weft" }
```

## 2. CPU reference decode

```rust
use weft::latent::{decode_tile_cpu, CpuMode, LatentSet};
use weft::mlp::Mlp;

let latents = LatentSet::open("data/models/michel/bc1_mip", 0)?;
let mlp = Mlp::open("data/models/michel/bc1_mip/mlp_0.bin")?;
let mips = latents.load_mips(0)?;
let f16_mlp = mlp.to_f16();
let tile = decode_tile_cpu(
    &mips, &mlp, &f16_mlp,
    4096, 4096,          // full output size (UV space)
    2048, 2048, 64, 64,  // tile origin and size
    CpuMode::F16WeightsF32Accum,
);
```

`tile` is `64 * 64 * 13` f32 values in channel order from `crates/weft-core/src/material.rs`.

## 3. GPU decode

```rust
use weft_vk::{Backend, GpuDecoder, OutputDtype};

let gpu = GpuDecoder::new()?;
let job = gpu.prepare_with_output(
    &latents, &mlp,
    0,                       // mip
    128, 128,                // region size
    0, 0,                    // origin x, y
    128, 128,                // full output size
    Backend::Auto,
    OutputDtype::F32,
)?;
let out = job.run()?;        // 128 * 128 * 16 f32 channels
```

Use `job.packed([1, 2, 3], PackFormat::Unorm8, false)?` when you want three interleaved
channels in file layout instead of all 16 f32 channels. `GpuDecoder::chosen(Backend::Auto)`
returns the selected path and the reason string.

## 4. TSNC

```rust
use weft_vk::tsnc::{Accumulator, FrameOptions, TsncGpu};

let tsnc = weft::tsnc::Tsnc::open("data/tsnc/test1.tsnc")?;
let gpu = GpuDecoder::new()?;
let kernel = TsncGpu::new(&gpu, &tsnc)?;
let samples = vec![[0.5f32, 0.5, 0.0, 0.0]; 2560 * 1440];
let run = kernel.run_frame(
    2560, 1440, &samples,
    FrameOptions { acc: Accumulator::F32, network: true, unorm8: false },
    30, 5,
)?;
```

## 5. Compress and decompress from Rust

`crates/weft-encode` is the library behind `weft compress` and `weft decompress`.

```rust
use weft_encode::{compress, decompress, CompressOptions, Material, Preset};

let mut material = Material::new(2048)?;          // square, power of two
material.push("normal_x", normal_x_plane)?;       // row-major, values in [0, 1]
// ... 1 to 12 varying channels; constant ones return false and are not stored ...
let bundle = compress(&material, Preset::Medium, &CompressOptions::default())?;
bundle.write("material.tsnc")?;                  // writes material.channels too
let mip0 = decompress(&bundle.bytes, 0)?;         // CPU reference decode
```

`compress` creates and releases its own Vulkan device on each call, on a compute-only queue at
low priority. `CompressOptions::prefer_normals` trains channels named `normal_*` for their
worst-case error, at a cost in PSNR and FLIP.
