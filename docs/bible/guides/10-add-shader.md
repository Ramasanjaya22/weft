# Add a shader

Shaders live in `crates/weft-vk/shaders/` and are built to SPIR-V by `crates/weft-vk/build.rs`
(with `glslc` when present, else copied from `crates/weft-vk/spirv/`). `tools/build-spirv.sh`
regenerates the committed SPIR-V.

## 1. Write the shader

Add `shaders/<name>.comp`. Use `#version 460` or `#version 450` plus the
extensions you need. Keep `layout(local_size_x = ...)` explicit and comment the workgroup
and wave assumptions.

## 2. Register it in the build

Add one line to `crates/weft-vk/shaders.list`:

```text
<name>.comp <out>.spv [glslc defines...]
```

`build.rs` and `tools/build-spirv.sh` both read that file (PR #18).

## 3. Regenerate and build

```sh
tools/build-spirv.sh
cargo build --release
```

Commit the regenerated `spirv/<out>.spv` with the source change.

## 4. Load it

Add `include_bytes!(concat!(env!("OUT_DIR"), "/<out>.spv"))` in the Rust module that owns
the pipeline (`crates/weft-vk/src/gpu.rs` or `crates/weft-vk/src/tsnc.rs`), create the
pipeline in `GpuDecoder::new`/`TsncGpu::new`, and destroy it in `Drop`.

## 5. Check

```sh
cargo test --release --workspace -- --nocapture
target/release/weft verify --tile 128
```

Run `verify` once with the validation layer (see [03-verify.md](03-verify.md)). It must print no
errors. After editing a shader, run `tools/build-spirv.sh` and commit the result; CI checks it.
