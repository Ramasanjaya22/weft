# Add a new kernel

A decode kernel is a GLSL compute shader plus a `DecodePath` variant, a pipeline in
`crates/ntc-vk/src/gpu.rs`, a build entry, and a bench/verify row.

## 1. Copy the closest shader

Start from `crates/ntc-vk/shaders/decode_coopmat32.comp` for a 32x32 tile or
`crates/ntc-vk/shaders/decode.comp` for one-pixel-per-invocation. Keep the push-constant
layout and buffer bindings identical if you want to reuse `prepare_with_output`; add fields
only at the end.

## 2. Add the path enum

In `crates/ntc-vk/src/lib.rs`:

- add a `DecodePath` variant and its `Display` string;
- add a `Backend` variant if the CLI should expose it (benchmark-only paths stay private to
  `Backend`, like `CoopMatLegacy` and `CoopMatWide`);
- update `FromStr` if the CLI exposes it.

## 3. Wire the pipeline

In `crates/ntc-vk/src/gpu.rs`:

- add a `pipeline_*` field on `GpuDecoder`, create it in `GpuDecoder::new` and destroy it in
  `Drop`;
- select it in `prepare_with_output` with explicit capability checks (subgroup size, LDS,
  geometry, dtype) and a fallback reason;
- add a dispatch row in the `match path` that computes `total_pixels`/workgroups;
- add the LDS constant if the shader declares shared memory.

## 4. Build the shader

Add the source/output pair to `crates/ntc-vk/build.rs` and to `tools/build-spirv.sh`, then:

```sh
tools/build-spirv.sh
$R cargo build --release
```

PR #18 replaces both lists with one shared shader list; after it lands, add the shader there
once.

## 5. Measure it

- `ntc verify --tile 128 --path <new>`: CPU f32 vs new path must stay under 1e-3.
- `ntc bench --iterations 200`: add a row for the new path in `bench` if it should be
  visible; `auto` currently lists scalar, coopmat16, wide, coopmat32 f32/f16/unorm8.
- Dump RADV stats and record the new row in `reference/numbers.md`:
  `RADV_DEBUG=shaders,shaderstats,nocache MESA_SHADER_CACHE_DISABLE=true ntc verify --tile 128`.
- Update `03-kernels.md` and run `tools/check-docs.sh`.
