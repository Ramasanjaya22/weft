# Known issues

Open defects and doc mismatches on main at `10de0d3`. Each links to the evidence instead of
copying it.

## Vulkan validation: VulkanMemoryModel capability

`ntc verify` and `ntc tsnc-bench` print 3 validation errors of type
`VUID-VkShaderModuleCreateInfo-pCode-08740` when the validation layer is enabled. The
shaders declare `VulkanMemoryModel` (via `GL_KHR_memory_scope_semantics`) but the device does
not enable `VkPhysicalDeviceVulkan12Features::vulkanMemoryModel`. See
[N-validation](reference/numbers.md#n-validation) and
`crates/ntc-vk/shaders/decode_coopmat.comp`. Fix by enabling the feature when creating the
device, or dropping the extension if the shaders do not need it.

## Normals are the weakest channel

Normal channels have the lowest PSNR: `normal_x` 28.320, `normal_y` 27.153, `normal_z`
30.653 dB ([N-chan-normal](reference/numbers.md#n-chan-normal)). Normal angle p99 is 21.36
deg for shipped NTC and 19.83 deg for the fine-tuned MLP
([N-bake-ntc](reference/numbers.md#n-bake-ntc), [N-bake-ft](reference/numbers.md#n-bake-ft)).
Fine-tuning improves the tail but does not remove it.

## f16 accumulation exceeds the 1e-3 bar

The `.tsnc` kernel's f16 accumulator (Intel's FMA path) gives 0.005236 max abs on the plane
view ([N-tsnc-gpu-cpu-f16](reference/numbers.md#n-tsnc-gpu-cpu-f16)) and 0.007040 on mip 0 of
the test fixture ([N-tsnc-f16-mip0](reference/numbers.md#n-tsnc-f16-mip0)), both over 1e-3.
f32 accumulation is 0.000001 ([N-tsnc-gpu-cpu-f32](reference/numbers.md#n-tsnc-gpu-cpu-f32)).
The NTC MLP path uses f16 operands with f32 accumulation and stays under 1e-3.

## TSNC BC1 format code differs from the format document

`crates/ntc-core/src/tsnc.rs` uses `FORMAT_BC1 = 0` because the shipped fixture stores 0.
Intel's format document says 1. The reader rejects anything other than 0; the writer writes
0. Decide whether to accept both.

## PR #18 open: shader list drift and fmt

PR #18 (https://github.com/Ramasanjaya22/ntc-rs/pull/18) is open, not merged. It adds a
shared shader list so `build.rs` and `tools/build-spirv.sh` cannot drift (`build-spirv.sh`
currently skips `pack.comp`), and formats `crates/ntc-cli/src/bakeoff.rs` so
`cargo fmt --all --check` passes. Until it merges, main fails the fmt check.

## Bake-off footnote contradicts the table

`docs/BENCH.md` and the bakeoff note say "No fine-tuned NTC row" and that no fine-tuned MLP
file is tracked, while the same table has the "Intel NTC, fine-tuned here" row and
`data/michel/bc1_mip/mlp_0_finetuned.bin` exists. The row is real; the footnote is stale.

## README command list is stale

`README.md` lists only `probe`, `mlp-info`, `decode`, `compare`, `bench`, `verify` for
`ntc-cli`; the binary also has `bakeoff`, `tsnc-bench` and `tsnc-quality`. See the generated
[reference/cli.md](reference/cli.md).

## Module and shader comments drift

- `crates/ntc-vk/src/lib.rs` says three compute pipelines; `gpu.rs` creates five NTC pipelines
  (scalar, pack, coopmat16, coopmat32, coopmat32-wide).
- `crates/ntc-vk/shaders/decode_coopmat32.comp` comments describe a "17 or 33 texel" window
  where the code uses 18 and 33 texels.
- `crates/ntc-vk/shaders/decode_coopmat32_wide.comp` has the same 17/33 comment.

## Clippy warnings

`cargo clippy --workspace --all-targets` exits 0 with warnings; PR #14's body says it failed
on main, which no longer matches the current tree.
