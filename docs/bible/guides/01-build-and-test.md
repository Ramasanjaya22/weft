# Build and test

All commands run from the repo root. Use the resource-capped wrapper for builds and tests:
`/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh`.

## 1. Get the data

```sh
tools/fetch-data.sh
```

The script clones Intel's sample into `data/upstream`, pulls `models/michel` (~590 MiB,
Git LFS) and links `data/models/michel`. To reuse an existing checkout, set `NTC_DATA` to a
directory that already contains `models/michel`.

## 2. Build

```sh
R=/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh
$R cargo build --release
```

The build compiles the shaders with `glslc` when it is installed, otherwise it copies the
committed SPIR-V from `crates/ntc-vk/spirv/`. `tools/build-spirv.sh` regenerates those
committed files; on main it skips `pack.comp`, which PR #18 fixes with a shared shader list.

## 3. Test

```sh
$R --gpu cargo test --release --workspace -- --nocapture
```

Expected: 44 tests passed, 0 failed ([N-tests](../reference/numbers.md#n-tests)). The test
fixture needs `NTC_DATA` for the `.tsnc` tests:

```sh
NTC_DATA=/path/to/data $R --gpu cargo test --release --workspace -- --nocapture
```

## 4. Format and lint

```sh
$R cargo fmt --all --check
$R cargo clippy --workspace --all-targets
```

`cargo fmt --all --check` currently fails on `crates/ntc-cli/src/bakeoff.rs`; PR #18 fixes
the formatting. Clippy exits 0 with warnings.
