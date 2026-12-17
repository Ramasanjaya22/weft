# Known issues

Open defects and doc mismatches on main at `4d4ad48`. Each links to the evidence instead of
copying it.

## Vulkan validation: VulkanMemoryModel capability

`rdtx verify` and `rdtx tsnc-bench` print 3 validation errors of type
`VUID-VkShaderModuleCreateInfo-pCode-08740` when the validation layer is enabled. The
shaders declare `VulkanMemoryModel` (via `GL_KHR_memory_scope_semantics`) but the device does
not enable `VkPhysicalDeviceVulkan12Features::vulkanMemoryModel`. See
[N-validation](reference/numbers.md#n-validation) and
`crates/rdna-latent-vk/shaders/decode_coopmat.comp`. Fix by enabling the feature when creating the
device, or dropping the extension if the shaders do not need it.

## Normals are the weakest channel

Normal channels have the lowest PSNR: `normal_x` 28.320, `normal_y` 27.153, `normal_z`
30.653 dB ([N-chan-normal](reference/numbers.md#n-chan-normal)). Normal angle p99 is 21.36
deg for the shipped latent set and 19.83 deg for the fine-tuned MLP ([bake-off rows](reference/numbers.md#n-bake-ntc))
([N-bake-ntc](reference/numbers.md#n-bake-ntc), [N-bake-ft](reference/numbers.md#n-bake-ft)).
Fine-tuning improves the tail but does not remove it.

## f16 accumulation is a speed reference, not a default (closed)

The `.tsnc` kernel's f16 accumulator reproduces Intel's FMA path and gives 0.005236 max abs on
the plane view ([N-tsnc-gpu-cpu-f16](reference/numbers.md#n-tsnc-gpu-cpu-f16)) and 0.007040 on
mip 0 of the test fixture ([N-tsnc-f16-mip0](reference/numbers.md#n-tsnc-f16-mip0)), both over
1e-3. f32 accumulation is 0.000001 ([N-tsnc-gpu-cpu-f32](reference/numbers.md#n-tsnc-gpu-cpu-f32)),
5236x better.

Decision: f32 is the default. f16 stays in `tsnc-bench` as the like-for-like comparison against
Intel's path. The price of that default is measured rather than assumed, not quoted from a
spreadsheet: see [N-tsnc-f32-cost](reference/numbers.md#n-tsnc-f32-cost), where it moves a few
percent between runs like every timing cell in this bible. `tsnc-bench` prints the verdict from
the run itself, and `tools/check-tsnc-accuracy.sh` fails if f32 crosses the accuracy bar or if
it stops beating f16 by a wide margin ([N-tsnc-acc-gate](reference/numbers.md#n-tsnc-acc-gate)).

Related upstream defect, recorded here because it is the same failure mode: Intel's issue #1
reports `tsncFloat32ToFloat16` truncating the mantissa despite a round-to-nearest comment. See
`corpus/` for the pinned text.

## TSNC BC1 format code differs from the format document (closed)

`crates/rdna-latent/src/tsnc.rs` writes `FORMAT_BC1 = 0` because the shipped fixture stores 0,
while Intel's format document says 1. Decided: the reader accepts both codes and the writer
keeps 0, the value every shipped bundle uses. Test: `accepts_both_bc1_format_codes_and_rejects_others`
in `crates/rdna-latent/tests/tsnc.rs` also asserts that 2, 3 and 255 are still refused.

## Module and shader comments drift

- `crates/rdna-latent-vk/src/lib.rs` says three compute pipelines; `gpu.rs` creates five latent-set pipelines
  (scalar, pack, coopmat16, coopmat32, coopmat32-wide).
- `crates/rdna-latent-vk/shaders/decode_coopmat32.comp` comments describe a "17 or 33 texel" window
  where the code uses 18 and 33 texels.
- `crates/rdna-latent-vk/shaders/decode_coopmat32_wide.comp` has the same 17/33 comment.

## Lossless coder limits

The size gate failed, and the context-mixing coder is too slow
([decisions.md](decisions.md#lossless-mode-merged-as-is-size-gate-failed)). Its NCM1 stream
does not store the model parameters, so the decoder must get the same `Params` as the encoder
([context-mixing report](../perf/lossless/cm-report.md)).

## Clippy warnings

`cargo clippy --workspace --all-targets` reports warnings, among them some in `lab/context-mixer`
and `lab/bc-lossless-exp`.

## Encoded bundles before v0.1.0 had an unpadded last layer

Bundles written by the encoder before the v0.1.0 release stored as many outputs as the material
has channels (10 for the corpus materials). `rdtx tsnc-bench` and the GPU decoder require a
multiple of three and reject them; the CPU decoder reads them. All bundles behind the measurements
in `decisions.md` are of that kind and were scored with CPU decode, so their quality numbers stand;
their byte counts are 68 to 136 bytes below a padded file. Re-encode to use them on the GPU.
`crates/rdna-latent-encode/tests/roundtrip.rs` checks the padding.

