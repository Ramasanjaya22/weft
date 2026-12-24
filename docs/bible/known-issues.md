# Known issues

## Open

- **The default training kernels cannot be rebuilt.** The `*_rdo.spv` files in
  `crates/weft-encode/spirv/` were compiled from HLSL changes that were never committed. The `--rdo-drop 0` kernels can be rebuilt
  with `tools/build-encoder-spirv.sh`.
- **Normals are the weakest channel.** Shipped latent set, angle p99:
  21.36 deg ([N-bake-ntc](reference/numbers.md#n-bake-ntc)). Fine-tuned:
  19.83 deg ([N-bake-ft](reference/numbers.md#n-bake-ft)). The opt-in
  [NP03 plane](../perf/studycase-3-normal-np03.md) avoids this.
- **The page cache is not usable from an engine.** Its atlas is a buffer, with no page table, no
  fallback mip and mip 0 only ([studycase 2](../perf/studycase-2-vt-godot.md)).
- **8-bit output needs cooperative matrices.** The scalar path only writes f32.
- **Lossless coder.** Larger than zstd and slow
  ([decision](decisions.md#lossless-mode-merged-as-is-size-gate-failed)). Its NCM1 stream does not
  store `Params`; the decoder must be given the encoder's
  ([report](../perf/lossless/cm-report.md)).
- **Bundles from before v0.1.0** have an unpadded last layer. Only the CPU decoder reads them;
  re-encode for the GPU.
- **Clippy** reports warnings in `lab/`. CI requires `crates/` to be clean.

## Settled

- **f32 accumulation is the default.** f16 misses the 1e-3 accuracy bar
  ([N-tsnc-gpu-cpu-f16](reference/numbers.md#n-tsnc-gpu-cpu-f16)) and stays in `tsnc-bench` only for
  comparison with Intel's path. `tools/check-tsnc-accuracy.sh` guards this; the cost is
  [N-tsnc-f32-cost](reference/numbers.md#n-tsnc-f32-cost).
- **TSNC BC1 format code.** Intel's document says 1, its fixture stores 0. We read both and write 0.
