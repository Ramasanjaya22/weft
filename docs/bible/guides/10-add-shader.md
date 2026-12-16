# Add a shader

Shaders live in `crates/latent-texture-vk/shaders/` and are built to SPIR-V by `crates/latent-texture-vk/build.rs`
(with `glslc` when present, else copied from `crates/latent-texture-vk/spirv/`). `tools/build-spirv.sh`
regenerates the committed SPIR-V.

## 1. Write the shader

Add `shaders/<name>.comp`. Use `#version 460` or `#version 450` plus the
extensions you need. Keep `layout(local_size_x = ...)` explicit and comment the workgroup
and wave assumptions.

## 2. Register it in the build

Add one line to `crates/latent-texture-vk/shaders.list`:

```text
<name>.comp <out>.spv [glslc defines...]
```

`build.rs` and `tools/build-spirv.sh` both read that file (PR #18).

## 3. Regenerate and build

```sh
tools/build-spirv.sh
$R cargo build --release
```

Commit the regenerated `spirv/<out>.spv` with the source change.

## 4. Load it

Add `include_bytes!(concat!(env!("OUT_DIR"), "/<out>.spv"))` in the Rust module that owns
the pipeline (`crates/latent-texture-vk/src/gpu.rs` or `crates/latent-texture-vk/src/tsnc.rs`), create the
pipeline in `GpuDecoder::new`/`TsncGpu::new`, and destroy it in `Drop`.

## 5. Check

```sh
$R cargo test --release --workspace -- --nocapture
target/release/ltx verify --tile 128
```

If the shader uses `VulkanMemoryModel` (for example `GL_KHR_memory_scope_semantics`), note
the validation VUID in `known-issues.md` until the device feature is enabled.
