# Add a shader

Shaders live in `crates/ntc-vk/shaders/` and are built to SPIR-V by `crates/ntc-vk/build.rs`
(with `glslc` when present, else copied from `crates/ntc-vk/spirv/`). `tools/build-spirv.sh`
regenerates the committed SPIR-V.

## 1. Write the shader

Add `shaders/<name>.comp`. Use `#version 460` or `#version 450` plus the
extensions you need. Keep `layout(local_size_x = ...)` explicit and comment the workgroup
and wave assumptions.

## 2. Register it in the build

On main, edit both lists:

- `crates/ntc-vk/build.rs`: add `("<src>.comp", "<out>.spv", &[...])`;
- `tools/build-spirv.sh`: add the source/output pair, including any `-D` defines.

PR #18 (open, not merged) replaces both with a shared shader list so they cannot drift. After
it lands, add the shader there once.

## 3. Regenerate and build

```sh
tools/build-spirv.sh
$R cargo build --release
```

Commit the regenerated `spirv/<out>.spv` with the source change.

## 4. Load it

Add `include_bytes!(concat!(env!("OUT_DIR"), "/<out>.spv"))` in the Rust module that owns
the pipeline (`crates/ntc-vk/src/gpu.rs` or `crates/ntc-vk/src/tsnc.rs`), create the
pipeline in `GpuDecoder::new`/`TsncGpu::new`, and destroy it in `Drop`.

## 5. Check

```sh
$R cargo test --release --workspace -- --nocapture
target/release/ntc verify --tile 128
```

If the shader uses `VulkanMemoryModel` (for example `GL_KHR_memory_scope_semantics`), note
the validation VUID in `known-issues.md` until the device feature is enabled.
