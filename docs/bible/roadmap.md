# Roadmap

The project is closed. Nothing is in flight. [decisions.md](decisions.md) records what shipped,
what stopped, and why. The items below are open and not pursued.

## If work resumes

- Make validation clean: enable `vulkanMemoryModel`, or drop the scope-semantics extension
  ([known-issues.md](known-issues.md)).
- Try these decode kernel ideas. None is measured.
    - Drop the u8 LDS latent window and sample BC1 through the texture units (TMU). The
      hardware sampler failed the 1e-3 accuracy bar before (PR #4,
      [rejected sampler](../perf/rejected-hw-sampler.md)). The shipped kernel stages an f32
      palette grid, not a u8 window (PR #6).
    - Move the weights to an SSBO.
    - Alias `H1` and `H2`.
    - Try wave32 last.
- Do not count on f16 accumulation: it fails the 1e-3 gate
  ([N-verify-f16a](reference/numbers.md#n-verify-f16a)).
- Compare the fine-tuned latent set at 33.891 dB ([N-bake-ft](reference/numbers.md#n-bake-ft)) with BC side by side by eye. Nobody has done that check.
- Reduce the normal angle error; normals are the weakest channels
  ([N-chan-normal](reference/numbers.md#n-chan-normal)).
- Decide whether to accept TSNC format code 1 as well as 0.

## Canceled

The Vulkan latent-set encoder, the BC1/BC4 block-domain encoder, and the library example are canceled.
See [decisions.md](decisions.md).

## Leads from the pinned upstream corpus

Read from `corpus/` (tag `v1.0.0`), not guessed:

- Intel's compression API has four quality presets: `PREVIEW`, `LOW`, `MEDIUM`, `HIGH`. If the
  encoder direction is ever reopened, start from those four, not from a single "high" preset.
- Upstream issue #1 says their `tsncFloat32ToFloat16` truncates the mantissa and loses subnormals.
  A port that needs f16 conversion should round correctly instead of copying theirs.
- `TSNC_COMPRESSION_MAX_INPUT_IMAGES`, the per-texture channel limits and the bundle caps in
  `docs/api/constants/` define what an encoder has to accept before any kernel work starts.
