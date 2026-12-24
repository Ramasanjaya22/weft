# Roadmap

Nothing is scheduled. Finished and rejected work is in [decisions.md](decisions.md).

## Most useful next

1. Connect the page cache to Godot: GDExtension, sampleable atlas, page table, fallback mip
   ([studycase 2](../perf/studycase-2-vt-godot.md)).
2. Retrain the studycase 5 baseline. Its quality margin is smaller than training noise
   ([studycase 5](../perf/studycase-5-oodle-rdo.md)).
3. Rewrite and commit the RDO kernel source ([known issues](known-issues.md)).
4. Test an NVIDIA or Intel GPU.

## Unmeasured ideas

- **Decoder:** weights in an SSBO; alias `H1` and `H2`.
- **Trainer:** split `backward` into two dispatches to stop register spills
  ([ledger](../../lab/RDNA4-LEDGER.md)).
- **Quality:** compare the fine-tuned latent set ([N-bake-ft](reference/numbers.md#n-bake-ft)) with
  BC by eye.

## Do not retry

- Hardware BC1 sampling: [fails the accuracy bar](../perf/rejected-hw-sampler.md).
- f16 accumulation: [N-verify-f16a](reference/numbers.md#n-verify-f16a).
- wave32 decoding: 2–4 times slower than wave64 ([ledger](../../lab/RDNA4-LEDGER.md), row 8).
- RDO-5: [fails quality](../perf/studycase-5-oodle-rdo.md).
