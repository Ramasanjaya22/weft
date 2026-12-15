# Roadmap

Planned and in-flight work, with links instead of duplicated design text.

## In flight

- **Lossless mode (item 100)** — branch `Ramasanjaya22/ntc-lossless` in the sibling worktree.
  Coding math and lossless round trip work; the non-neural predictor U1 fails the size gate
  (33.6% larger than `zstd -19` on split streams on michel), so the neural U2 predictor was
  not built. See `../../../ntc-lossless/docs/LOSSLESS.md`.
- **PR #18, shared shader list** — https://github.com/Ramasanjaya22/ntc-rs/pull/18. Fixes
  shader-list drift between `crates/ntc-vk/build.rs` and `tools/build-spirv.sh` and the fmt
  failure in `crates/ntc-cli/src/bakeoff.rs`. Open, not merged.

## Paused

- **Library demo** — branch `Ramasanjaya22/ntc-library-demo` with `library_demo.rs` using
  only the public API. Paused, not merged; see [guides/08-library.md](guides/08-library.md).

## Planned

- Enable `vulkanMemoryModel` or drop the scope-semantics extension, so validation is clean
  ([known-issues.md](known-issues.md)).
- Reduce normal angle error; normals are the weakest channels at 28.320 / 27.153 / 30.653 dB
  ([N-chan-normal](reference/numbers.md#n-chan-normal)).
- Decide on TSNC format code 0 vs 1 and accept both on read.
- Fix stale docs listed in [known-issues.md](known-issues.md).
- Block-domain NTC model is not built; the bake-off keeps the row visible as a gap
  ([N-bake-bc1-half](reference/numbers.md#n-bake-bc1-half) shows the matched-byte comparison).
