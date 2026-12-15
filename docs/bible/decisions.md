# Decisions

Short ADR log from git history and PR bodies. One paragraph each.

## Vulkan compute only, AMD RDNA first

Intel's sample is D3D12 with Cooperative Vectors. ntc-rs targets Vulkan compute with `ash`
and `VK_KHR_cooperative_matrix`, dropping the D3D12 renderer and vendor-specific paths. The
portable codec is the latent BC1 set plus the per-set fp16 MLP. PR #1.

## Cooperative matrices over scalar for auto selection

The scalar kernel uses fp16 operands with f32 accumulation and one invocation per pixel. The
cooperative-matrix path uses 16x16x16 fp16 A/B, f32 C/D subgroup matvecs. Auto selects it
when the device advertises that configuration and falls back to scalar otherwise; `probe`
prints the reason. PR #1.

## 32x32 tiles with LDS-resident weights

The legacy coopmat16 kernel decoded 16 pixels per workgroup and re-read the MLP from global
memory for each one. `decode_coopmat32.comp` decodes a 32x32 tile per 256-thread workgroup,
stages latents and weight tiles once, and keeps the same f32 accumulation accuracy. The
legacy kernel stays as a benchmark baseline. PR #3.

## Two coopmat32 workgroups per CU

coopmat32 initially declared 58,264 B of LDS (58,368 B reported), one workgroup per CU.
Replacing the f32 texel window with an f32 palette grid (12,168 B) and dropping the layer-2
f32 scratch (`sD`) brought it to 32,216 B (32,768 B reported), two workgroups per CU and a
1.67x speedup. The u8-texel variant was measured and rejected: it still did not fit two
workgroups and failed the 1e-3 accuracy bar. PR #6, `docs/perf/occupancy.md`.

## Reject the hardware BC1 sampler

Sampling latents through the texture units with `textureLod` was faster (9.44 ms vs 11.40 ms)
but produced up to 0.005010 max error against CPU f32, over the 1e-3 bar, because the
driver's BC1 endpoint expansion differs from the manual bit-replication. The code was
removed; the measurement is kept in `docs/perf/rejected-hw-sampler.md`. PR #4.

## Move decode readback work to the GPU

`ntc decode` spent most of its wall time reading staging memory, converting and scattering
pixels, and rebuilding the job per band. PR #13 adds `pack.comp` to gather the three chosen
channels in the file layout on the GPU, reuses one decode job across bands, and uses cached
host memory for readback. PR #13.

## Read and decode Intel `.tsnc` bundles

Intel's TSNC ships a model as one `.tsnc` file. ntc-rs added a parser/writer and CPU decoder
(PR #14), a Vulkan kernel specialised on depth/outputs/activation with fp16 or f32
accumulator (PR #15), a 1440p sample-time benchmark and VRAM report (PR #16), and PSNR
against source BMPs (PR #17). This lets the repo measure what a smaller TSNC-sized network
costs to decode without Python. PR #14, #15, #16, #17.

## Keep the CPU kill gates on record

`ntc-train` answers whether a feature-grid or block-parameter model can beat BC at matched
bytes before any GPU work. Both rounds failed: shared head 24.99 dB against a 30.65 dB bar
(PR #5), block-parameter model packed baseColor 26.82 dB against rgbcx's 35.98 dB (PR #8).
The code stays as a CPU-only gate; the decode path does not depend on it.

## Shell and Rust only, no Python

All tooling is shell or Rust: data fetch scripts, shader build script, `ntc-train`, and the
doc generator/checker in this bible. This keeps the repo runnable with the Rust toolchain and
standard Unix tools.

## Resource-capped builds and tests

Builds, tests and GPU runs go through
`/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh` (`--gpu` for GPU
commands), which caps CPU, memory and IO and serialises GPU access with a lock. This keeps a
local agent from starving the workstation.

## Bench baselines stay in the binary

`Backend::CoopMatLegacy` and `Backend::CoopMatWide` are not exposed by the CLI but remain in
`bench --path auto`, so every performance claim can be re-measured against the previous
kernel on the same machine.
