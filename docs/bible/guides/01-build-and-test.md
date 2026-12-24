# Build and test

All commands run from the repo root. Use the resource-capped wrapper for builds and tests:
`/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh`.

## 1. Get the data

```sh
tools/fetch-data.sh
```

The script clones Intel's sample into `data/upstream`, pulls `models/michel` (~590 MiB,
Git LFS) and links `data/models/michel`. To reuse an existing checkout, set `$WEFT_DATA` to a
directory that already contains `models/michel`.

## 2. Build

```sh
R=/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh
$R cargo build --release
```

The build compiles the shaders with `glslc` when it is installed, otherwise it copies the
committed SPIR-V from `crates/weft-vk/spirv/`. `tools/build-spirv.sh` regenerates those
committed files. Both read `crates/weft-vk/shaders.list`.

## 3. Test

```sh
$R --gpu cargo test --release --workspace -- --nocapture
```

Tests that miss a GPU, reference data or the 4K corpus skip, and the harness reports a skip as
`ok`. Set `WEFT_NO_SKIP=1` to make every skip fail.

Expected: 0 failed. The count was 44 at commit `10de0d3` ([N-tests](../reference/numbers.md#n-tests)), before the lossless
crates added tests. The test
fixture needs `$WEFT_DATA` for the `.tsnc` tests:

```sh
WEFT_DATA=/path/to/data $R --gpu cargo test --release --workspace -- --nocapture
```

## 4. Format and lint

```sh
$R cargo fmt --all --check
$R cargo clippy --workspace --all-targets
```

CI fails on clippy warnings in `crates/`. `lab/` still has some.
