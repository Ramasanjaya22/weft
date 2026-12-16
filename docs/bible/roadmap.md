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
