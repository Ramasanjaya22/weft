# Kernels

Five decode kernels: scalar, coopmat16, coopmat32-wide, coopmat32 and the TSNC kernel. All
run wave64 on the RX 9060 XT (subgroup 64) and report zero scratch. Values below are RADV
shader stats; each links to its row in [reference/numbers.md](reference/numbers.md).

## How the numbers were obtained

Run the CLI with RADV's shader dump and stats on stderr, with the shader cache disabled so
the pipeline compiles fresh:

```sh
RADV_DEBUG=shaders,shaderstats,nocache MESA_SHADER_CACHE_DISABLE=true \
  target/release/ltx verify --tile 128 >/dev/null 2>isa.log
RADV_DEBUG=shaders,shaderstats,nocache MESA_SHADER_CACHE_DISABLE=true \
  target/release/ltx tsnc-bench --file data/tsnc/test1.tsnc >/dev/null 2>tsnc-isa.log
```

`isa.log` contains one `Compute Shader` block per pipeline, each with a `*** SHADER STATS ***`
table (`VGPRs`, `SGPRs`, `Spilled SGPRs`, `Spilled VGPRs`, `LDS size`, `Scratch size`, code
size, instructions) and a disassembly. `verify` creates the five NTC pipelines in the order
scalar, pack, coopmat16, coopmat32, coopmat32-wide; the TSNC run adds the TSNC variants.
Workgroup size comes from `layout(local_size_x = ...)` in each shader; wave size is the
device subgroup size (64).

## scalar

Shader: `crates/latent-texture-vk/shaders/decode.comp`. One invocation per output pixel, manual BC1
decode, fp16 operands, f32 accumulator. Selected when the backend is `scalar` or when no
usable cooperative-matrix configuration exists.

| metric | value | row |
|---|---|---|
| LDS bytes | 0 | [N-isa-scalar](reference/numbers.md#n-isa-scalar) |
| VGPRs | 144 | [N-isa-scalar](reference/numbers.md#n-isa-scalar) |
| SGPRs / spilled | 108 / 3112 | [N-isa-scalar](reference/numbers.md#n-isa-scalar) |
| scratch | 0 | [N-isa-scalar](reference/numbers.md#n-isa-scalar) |
| workgroup | 64 (1 wave) | `decode.comp` |
| code size / instructions | 122612 / 18134 | [N-isa-scalar](reference/numbers.md#n-isa-scalar) |

## coopmat16

Shader: `crates/latent-texture-vk/shaders/decode_coopmat.comp`. One 64-wide subgroup decodes 16 pixels
with `VK_KHR_cooperative_matrix` 16x16x16 matvecs; weights are read from global memory. Kept
as the benchmark baseline and as a fallback when coopmat32 cannot run.

| metric | value | row |
|---|---|---|
| LDS bytes | 9216 | [N-isa-coop16](reference/numbers.md#n-isa-coop16) |
| VGPRs | 120 | [N-isa-coop16](reference/numbers.md#n-isa-coop16) |
| SGPRs / spilled | 108 / 0 | [N-isa-coop16](reference/numbers.md#n-isa-coop16) |
| scratch | 0 | [N-isa-coop16](reference/numbers.md#n-isa-coop16) |
| workgroup | 64 (1 wave) | `decode_coopmat.comp` |
| code size / instructions | 5992 / 1003 | [N-isa-coop16](reference/numbers.md#n-isa-coop16) |

## coopmat32

Shader: `crates/latent-texture-vk/shaders/decode_coopmat32.comp`. 256 threads (four 64-wide subgroups)
decode a 32x32 output tile. BC1 blocks covering the tile plus halo are staged in an f32
palette grid; fp16 weight tiles stay in registers. 32,216 B computed LDS, 32,768 B reported ([N-isa-coop32](reference/numbers.md#n-isa-coop32)),
so two workgroups fit per CU. Auto-selected on this GPU.

| metric | value | row |
|---|---|---|
| LDS bytes | 32768 reported (32216 computed) | [N-isa-coop32](reference/numbers.md#n-isa-coop32) |
| VGPRs | 96 | [N-isa-coop32](reference/numbers.md#n-isa-coop32) |
| SGPRs / spilled | 108 / 0 | [N-isa-coop32](reference/numbers.md#n-isa-coop32) |
| scratch | 0 | [N-isa-coop32](reference/numbers.md#n-isa-coop32) |
| workgroup | 256 (4 waves) | `decode_coopmat32.comp` |
| code size / instructions | 5684 / 939 | [N-isa-coop32](reference/numbers.md#n-isa-coop32) |

When selected: the device advertises the fp16 A/B, f32 C/D, 16x16x16 subgroup compute
configuration; subgroup size is 64; the region is a multiple of 32 for the direct f32 store;
LDS and palette block limits fit; otherwise it falls back to coopmat16 when available.

## coopmat32-wide

Shader: `crates/latent-texture-vk/shaders/decode_coopmat32_wide.comp`. Same 32x32 tiling as coopmat32
but stages f32 texel planes instead of a palette grid: 58,368 B reported LDS ([N-isa-wide](reference/numbers.md#n-isa-wide)), one workgroup
per CU. Benchmark baseline only; the CLI never selects it.

| metric | value | row |
|---|---|---|
| LDS bytes | 58368 reported (58264 computed) | [N-isa-wide](reference/numbers.md#n-isa-wide) |
| VGPRs | 96 | [N-isa-wide](reference/numbers.md#n-isa-wide) |
| SGPRs / spilled | 108 / 0 | [N-isa-wide](reference/numbers.md#n-isa-wide) |
| scratch | 0 | [N-isa-wide](reference/numbers.md#n-isa-wide) |
| workgroup | 256 (4 waves) | `decode_coopmat32_wide.comp` |
| code size / instructions | 8824 / 1497 | [N-isa-wide](reference/numbers.md#n-isa-wide) |

## TSNC kernel

Shader: `crates/latent-texture-vk/shaders/tsnc_decode.comp`, built twice: fp16 accumulator (default) and
f32 accumulator (`-DACC32`). `layout(local_size_x = 8, local_size_y = 8)` = 64 threads, one
wave, one invocation per sample. Specialised at pipeline creation on depth, output count,
activation, blend, sample mode, unorm8 and network on/off. No cooperative matrix, no LDS.

| metric | value | row |
|---|---|---|
| LDS bytes | 0 | [N-isa-tsnc-f16](reference/numbers.md#n-isa-tsnc-f16) |
| VGPRs | 36 latent-fetch / 48 decode | [N-isa-tsnc-fetch](reference/numbers.md#n-isa-tsnc-fetch), [N-isa-tsnc-f16](reference/numbers.md#n-isa-tsnc-f16) |
| SGPRs / spilled | 108 / 0 fetch, 108 / 5 decode | [N-isa-tsnc-fetch](reference/numbers.md#n-isa-tsnc-fetch), [N-isa-tsnc-f32](reference/numbers.md#n-isa-tsnc-f32) |
| scratch | 0 | [N-isa-tsnc-f16](reference/numbers.md#n-isa-tsnc-f16) |
| workgroup | 8x8 = 64 (1 wave) | `tsnc_decode.comp` |
| code size / instructions | 2628 / 484 fetch, 6024 / 978 f16, 8120 / 1247 f32 | [N-isa-tsnc-f32](reference/numbers.md#n-isa-tsnc-f32) |

When selected: `ntc tsnc-bench` and `TsncGpu::run_frame`, for bundles whose network is
`12 -> D -> D -> {6,9,12}` with `D` in `{16,32,64}` (`crates/latent-texture-vk/src/tsnc.rs`).
