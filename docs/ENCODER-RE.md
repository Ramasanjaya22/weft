# Intel's compress path, reverse-engineered

> **Status note, added when this map was merged (2026-12-16).** The map of Intel's compress path
> (sections 1-5) is the reason this file is in the repo; its citations were not re-checked line by
> line. Three parts are out of date or wrong:
>
> - **Section 8 is superseded.** Intel's kernels now run end to end on Vulkan here (route A,
>   `lab/spv-dispatch`, `lab/spv-dispatch/rd.sh`), all four presets. HIGH on the same material reaches
>   37.912 dB and 11.01 deg at 6,994,363 B, against 34.825 dB and 15.74 deg for the CPU trainer
>   described below. Numbers: `docs/bible/reference/numbers.md`, rows `N-rd-*`. The verdict under
>   the BD-rate rule is in `docs/bible/decisions.md`.
> - **The BC5 byte note in section 9 is wrong.** In the BC5 layout normal z is rebuilt in the shader,
>   not stored, so the textures stored at the reduced side are `stored - 3`, as the probe and
>   `rdtx rd` count them. The prototype's `eval` used `stored - 2`, which charges for a z texture it
>   then discards. The probe did not undercount.
> - **`lab/encoder-proto` is not merged.** The commands in section 7 refer to it on branch
>   `Ramasanjaya22/re-encoder` (commit `cd7f261`), which stays local.

Source: `github.com/intel/tsnc` at tag `v1.0.0`, MIT. Every path below is a file in that tag; line
numbers were read from a shallow clone of the tag (`git clone --depth 1 --branch v1.0.0`). The API
pages cited as `docs/api/...` are the pages pinned in `corpus/manifest.tsv` from the same tree. This
document is the map; `docs/bible/decisions.md` keeps the verdict history.

What this repo already had: a `.tsnc` v2 reader, a CPU reference decoder and a Vulkan compute
decoder (`crates/rdna-latent`, `crates/rdna-latent-vk`). What it did not have: the compress side.
Nothing below was guessed; where the code's behaviour is inferred from a second file, both files are
named.

## 1. The public surface

| entry point | file | what it does |
|---|---|---|
| `tsncCompressGetOptionsForPreset` | `source/tsnc_compress/tsnc_compress.cpp:26-29`, body in `tsnc_compress_private.cpp:369-395` | copies one of four static `TsncCompressParameters` into the caller's struct |
| `tsncCompressGetCompressedBufferSize` | `tsnc_compress.cpp:31-34`, body `tsnc_compress_private.cpp:397-435` | BC1 block bytes for one texture's mip chain; the host allocates the readback of one latent surface |
| `tsncCompressGetCompressedBundleDataSize` | `tsnc_compress.cpp:41-44`, body `tsnc_compress_private.cpp:2101-2155` | host scratch for a whole bundle: MLP weights and biases plus every latent's BC1 blocks |
| `tsncCompressContextCreate` | `tsnc_compress.cpp:36-39`, body `tsnc_compress_private.cpp:959-1016` | wraps a `ID3D12Device` and two allocators; no compression happens here |
| `tsncCompressAsync` | `tsnc_compress.cpp:46-77` | prepare, record every training step into one command list, submit; returns before the GPU finishes |
| `tsncCompressWaitAsync` | `tsnc_compress.cpp:79-104` | wait on the fence, then `CreateTextureBundle` (the export) |
| `tsncCompress` | `tsnc_compress.cpp:106-117` | `Async` then `WaitAsync`; no separate one-shot path exists |
| `tsncCompressContextDestroy` | `tsnc_compress.cpp:119-135` | waits for a pending submission, releases resources |

`tsncCompress` is D3D12-only: `include/host/tsnc_compress/tsnc_compress.h:196-204` takes an
`ID3D12Device*`, and the shaders are compiled `cs_6_6` (`source/tsnc_compress/CMakeLists.txt:67`).
There is no CPU or Vulkan path in the SDK. The API pages for these calls are
`docs/api/functions/tsncCompress.md`, `tsncCompressAsync.md`, `tsncCompressWaitAsync.md`,
`tsncCompressGetOptionsForPreset.md`, `tsncCompressGetCompressedBufferSize.md`,
`tsncCompressGetCompressedBundleDataSize.md`.

## 2. The four presets

`tsnc_compress_private.cpp:224-265`. Field order is `TsncCompressParameters`
(`include/host/tsnc_compress/tsnc_compress.h:154-163`): `depth, window, iterationCount,
activationFunction, learningRateForLatent, learningRateForMlp, downscaleFactors[4]`.

| preset | depth | window | iterations | activation | lr latent | lr MLP | downscale |
|---|---:|---:|---:|---|---:|---:|---|
| `HIGH` | 32 | 512 | 10,000 | SiLU | 0.1 | 0.01 | 1 1 2 2 |
| `MEDIUM` | 32 | 512 | 10,000 | SiLU | 0.1 | 0.01 | 1 1 2 4 |
| `LOW` | 16 | 512 | 10,000 | ReLU | 0.1 | 0.01 | 1 2 4 8 |
| `PREVIEW` | 16 | 512 | 100 | ReLU | 0.1 | 0.01 | 1 2 4 8 |

`downscaleFactors` is per latent surface, so `1 1 2 2` means two BC1 latents at source resolution
and two at half in each axis (`tsnc_compress_private.cpp:2072-2099`); `LOW` and `PREVIEW` move the
latent set to 1, 1/2, 1/4 and 1/8 in each axis. `PREVIEW` is the same shape as `LOW` with 1% of the
steps.

## 3. Stage map

Every stage below runs on the compressing machine. Only stages S9 and S10 decide what a shipped file
can reproduce; everything before them is search.

### S0 — input validation and channel packing

`getCompressInputLayout` (`tsnc_compress_private.cpp:78-138`), `configurePackedInputTextures`
(`:139-153`).

- **Input**: 2 to 12 uncompressed textures (`TSNC_COMPRESSION_MIN_INPUT_IMAGES` 2,
  `TSNC_COMPRESSION_MAX_INPUT_IMAGES` 12, `include/host/tsnc_compress/tsnc_compress.h:30-40`), one to
  four channels per image (`TSNC_COMPRESSION_MAX_CHANNELS_PER_INPUT_IMAGE` 4), six to twelve channels in
  total, every image at the same width, height and mip count. Width and height must be multiples of 4.
- **Output**: a flat channel list in texture order then channel order, packed three at a time into
  RGB training images (`packedTextureCount = ceil(channels / 3)`, at most 4), padded with zeros. The
  MLP's output width is `3 * packedTextureCount`.
- **Cost**: CPU only, one pass over the descriptions.

Consequence for this repo: the 13-channel material layout cannot be compressed, because 13 channels
need five packed textures and the cap is four, i.e. twelve channels. One channel has to go (this
prototype drops `normal_z` and rebuilds it, the same choice the BC5 baseline row makes).

### S1 — mip chain generation (caller side, not inside the compressor)

`tsncMipPyramidGenerator` (`source/tsnc_shared/tsnc_prefilter.cpp:1663-1750`) and
`tsncMipPyramidGeneratorWithProgress` (`:1755-1775`); structs and call contract in
`include/host/tsnc_shared/tsnc_prefilter.h:180-252`. The encoder tool generates the chain itself
before compressing (`tools/tsnc_encoder/tsnc_encoder.cpp:1400-1450`) and passes the full chain in.

- **Input**: the base image, `startIndex` (normally 1), `count`, a prefilter and a generation mode.
- **Output**: each mip written into a caller buffer, with per-level descriptions.
- **Modes**: `TSNC_MIP_GENERATION_RECURSIVE` filters mip n from mip n-1; `TSNC_MIP_GENERATION_DIRECT_FROM_BASE`
  always filters from mip 0 (`include/host/tsnc_shared/tsnc_prefilter.h:49-53`, used at
  `tsnc_prefilter.cpp:1696-1705`). The tool's defaults are `gaussian` and `recursive`
  (`tsnc_encoder.cpp:449-453`; flags at `:976-978`).
- **Cost**: CPU, `width * height` output texels per level times the kernel footprint; the whole chain
  is 4/3 of mip 0. Nothing here is GPU.

### S2 — prefilter types

`include/host/tsnc_shared/tsnc_prefilter.h:30-44` lists ten: point, bilinear, triangle, gaussian,
lanczos2, lanczos3, kaiser, toksvig, bicubic, sharpen. Dispatch is a
`[type][pixel format]` table (`tsnc_prefilter.cpp:69-80` for the ISPC build, `:186-196` for the C
fallback). Special cases: bicubic is a 4x4 window (`:1527-1553`), sharpen is a 5-tap unsharp
(`:1555-1576`), triangle and gaussian round the sample origin instead of interpolating
(`:1578-1585`), and lanczos/kaiser go through a normalised separable kernel loop (`:1586-1615`).
Filters run on stored values; there is no sRGB linearisation anywhere in the chain.

### S3 — per-channel normalisation

`imageTransformAndMean` (`tsnc_compress_private.cpp:1853-1910`), `createColorTransform`
(`:1911-1956`), inverse by `tsnxMatrixDiagonalPseudoInverse` (`tsnc_compress_matrix.cpp`).

- **Input**: every input texture's data plus a `uint8 -> [0,1]` table (`:2459-2461`).
- **Output**: per channel a mean and a gain `1 / (std + epsilon)`, as a diagonal matrix plus its
  inverse.
- **Cost**: two passes per texture over mip 0 only (`:1866-1908`).
- **Why it matters**: the gain is the loss scale (`:1399-1408`) and the mean and inverse are folded
  into the last MLP layer at export (`:2283-2308`), so the runtime needs no extra constants. The
  "transform" is diagonal: it decorrelates nothing, it only equalises.

### S4 — packed input upload

`tsncCompressPrivatePrepare` (`tsnc_compress_private.cpp:2438-2780`), the upload loop at `:2543-2640`.

- **Input**: the packed RGB triplets, per mip level.
- **Output**: up to four `R32G32B32A32_FLOAT` textures with full mip chains; texel value is
  `(source - mean) * gain`, alpha 1.
- **Cost**: 16 bytes per texel per packed texture, 4/3 for the chain: 4 × 85 MB for a 2048² set.
  This is the largest memory item in the compressor.

### S5 — MLP initialisation

`fillWeightBiasBuffer` (`:1469-1566`), layer sizes at `:2627-2634`: input 12,
`mlpOutput = {depth, depth, 3 * packed}`, `mlpInput = {12, depth, depth}`.

- Weights: standard normal. Layer 0 and 2 are seeded from a uniform input distribution; layer 1 from
  a half-normal one (`:1495-1500`, selected at `:2649`), matching the activation before it.
- Then each output column is divided by the standard deviation of its response over 10,000 random
  inputs, and the bias is set to minus the same mean: output starts roughly zero-mean, unit-variance.
- **Cost**: 10,000 x `input` multiply-adds per layer for the distribution pass, on the CPU.

### S6 — latent initialisation

`createLatent` (`:1018-1179`) and `initializeLatent` (`:1304-1357`).

- Each latent is a buffer of 22 floats per block (`MlpBcBlock`,
  `source/tsnc_compress/tsnc_compress_constants.h:89-102`): 16 selector logits and 6 endpoint
  logits, filled from standard normal.
- Mip count per latent is the source chain length minus `log2(downscale)` (`:2087-2091`), so a
  `1 1 2 2` preset on a 2048² set gives 12, 12, 11 and 11 levels.
- **Cost**: 88 bytes per block for the parameters plus the same again for the Adam moments;
  873,820 blocks on a 2048² four-map material, about 98 MB of parameters.

### S7 — the training step

`tsncCompressPrivateRecordIterations` (`:1794-1852`) records all iterations into one command list;
the backward pass is `backward` (`:1567-1599`) and the kernels are
`include/gpu/tsnc_compress/tsnc_optimizer.hlsl` and `tsnc_training.hlsl`.

- **Sample**: `window x window` jittered UVs per iteration, four latents sampled trilinearly at a mip
  drawn as `pow(rand, 4) * lodMax` and the packed targets sampled trilinearly at the same UV and mip
  (`tsnc_optimizer.hlsl:78-101`).
- **BC1 emulation**: the forward pass takes each endpoint logit through `sigmoid`, then the quantiser
  `clamp(floor(v * scale), 0, scale - 1)` (`tsnc_training.hlsl:74-84`), and decodes the block with the
  same integer thirds the runtime uses (`tsnc_training.hlsl:115-133`; the runtime's own decode is
  `source/tsnc_shared/tsnc_block.ispc:135-142`). There is no separate "BC1 approximation" pass: the
  latent *is* BC1 blocks, trained in place.
- **Backward**: straight through both quantisers, no `s(1-s)` term (`tsnc_training.hlsl:146-171`);
  gradients are summed per parameter, not averaged.
- **Loss**: L1 in normalised units scaled by each channel's gain, which makes it L1 in source units
  (`tsnc_optimizer.hlsl:73-76`, `:139`).
- **Cost**: one dispatch of `window²` threads per step for forward and backward together, then one
  Adam dispatch per MLP layer and per latent. For `HIGH` on a 2048² set: 10,000 steps x 262,144
  samples = 2.62e9 samples, and 70,000 Adam dispatches.

### S8 — optimiser schedule

Adam 0.9 / 0.999 / 1e-8 (`tsnc_optimizer.hlsl:165-200`). Each step relaxes both learning rates
towards a floor (`tsnc_compress_private.cpp:1814-1816`):

```text
lr = 0.99995 * lr + 0.00005 * floor     floor 0.001 (MLP), 0.005 (latent)
```

After 10,000 steps the rates are still about 0.0065 and 0.063: the schedule is a long, soft decay,
not a cosine.

### S9 — export

`tsncCompressPrivateCreateTextureBundle` (`:2157-2417`).

1. Read back the three MLP buffers and the four latent buffers (`:2179-2249`).
2. Fold the channel transform into the last layer: weights times the inverse gain, bias times the
   inverse gain plus the mean (`:2280-2308`). Outputs past the real channel count are zeroed.
3. Convert every weight to fp16 (`:2313-2316`, `convertToFloat16` at `:2141-2152`).
4. Pack each latent mip to BC1 bytes (`:2335-2385`): `getBlockPointers` (`:2013-2070`) addresses the
   16 selectors and 6 endpoints of a block, `convertBc1` (`:1977-2010`) takes `sigmoid`, quantises
   endpoints to RGB565 and selectors to two bits, swaps the endpoints so `c0 > c1`, maps the four
   selector values through `{0, 2, 3, 1}`, and flattens a block whose endpoints are equal.
- **Cost**: 8 bytes per block of output plus a full readback of every latent parameter buffer; all of
  it on the CPU.

### S10 — container write

`tsncTextureBundleGetBufferSize` (`source/tsnc_shared/tsnc_texture_bundle.cpp:1100-1116`),
`tsncTextureBundleSetBuffer`/the writer (`:1120-1185`), `writeNetwork` (`:991-1012`),
`writeLatentSurface` (`:1014-1065`); the layout is documented in
`docs/programming_guide/file_format.md` of the upstream tree and summarised here:

```text
magic "TSNC" (u32 0x434e5354) | u8 version = 2 | u64 hash | u64 network offset
u32 n_latents | u64 latent_offsets[n_latents]
network:  u32 n_layers | u8 value format (1 = fp16) | u8 activation
          per layer: u32 width | u32 height | u32 weight count | u32 bias count
                     fp16 weights (column-major) | fp16 biases
latent:   u32 width | u32 height | u32 mip count | i32 shiftX | i32 shiftY
          u8 texture format | u8 sampler | BC1 bytes, mip 0 first
```

All chunks are byte-packed in order, which our reader enforces. The header's magic constant is
`TSNC_FILE_FORMAT_MAGIC` and the version is `TSNC_FILE_FORMAT_CURRENT_VERSION`
(`include/host/tsnc_shared/tsnc_file_format.h:28-33`).

**The BC1 code is 0, not 1.** `include/host/tsnc_shared/tsnc_texture.h:47` defines
`TSNC_TEXTURE_FORMAT_BC1 = 0` (and `UNCOMPRESSED = 1`), while the programming guide's table
(`docs/programming_guide/file_format.md`, section "Texture format") says BC1 is 1 and uncompressed is
0: the two enumerations are swapped against each other. The header is the one the code uses: the
mip-offset calculation asserts `textureFormat == TSNC_TEXTURE_FORMAT_BC1` with the header's value
(`source/tsnc_shared/tsnc_texture_bundle.cpp:74`), and the loader accepts either code
(`:44-52`) but then computes BC1 sizes. The shipped fixture settles it: `test1.tsnc`, 27,963,545 B,
version 2, network offset 57, first latent at 1,377, and the format byte at `1377 + 20` is **0**.
`crates/rdna-latent` writes and reads `0` for that reason, and its fixture tests round-trip that
file, identical apart from the two ignored shift fields (`crates/rdna-latent/tests/tsnc.rs`).
`shiftX`/`shiftY` are written by the editor and are garbage in the fixture; our reader ignores them.

## 4. Defects and traps found while mapping

These were already recorded at the level of the shaders in `docs/archive/TSNC-STUDY.md`; the line
numbers here are the ones to cite.

| trap | where | effect |
|---|---|---|
| export quantiser is `lrintf`, training uses `floor` | `tsnc_compress_private.cpp:1955-1961` vs `tsnc_training.hlsl:74-84` | a selector exactly on a boundary lands in a different palette slot after export |
| training filters latents trilinearly, the sampler in the guides is point | `tsnc_optimizer.hlsl:98-101` vs `docs/programming_guide/what/runtime_decoding.md` | half-resolution latents are trained for a filter the runtime does not apply |
| every latent is sampled at the same mip index in training, but decoders map mips by fraction | `tsnc_optimizer.hlsl:98-101` vs our `Tsnc::latent_mips` | only half-resolution latents differ, and only above mip 0 |
| Adam linear index can run past the row | `tsnc_optimizer.hlsl:165-168` with the host's rounded-up group count (`tsnc_compress_private.cpp:1662`) | some parameters are updated half as often, unsynchronised; the biggest share is the small last layer |
| `tsncMipPyramidGenerator` requires `startIndex > source->mipLevel` | `tsnc_prefilter.cpp:1673` | a caller cannot regenerate mip 0 in place, only levels 1..n |
| 13 channels do not fit | `tsnc_compress_private.cpp:127-133` (`packedTextureCount <= 4`) | at most 12 material channels per bundle |

## 5. The smallest prototype

The decision, stated before any number was measured: **one material, one preset, CPU training, the
repo's own writer, no D3D12.**

- **What is needed for a `.tsnc` our reader accepts**: the reader (`crates/rdna-latent/src/tsnc.rs`)
  requires 4 latents, 3 layers, 12 inputs, at most 12 outputs, fp16 weights, BC1 latents with a mip
  chain each, and chunks packed in order. Every one of those is a plate the prototype must hit; none
  of them requires D3D12, and the writer already exists in the repo (`Tsnc::to_bytes`).
- **What is not needed**: the D3D12 context, PSO compilation, the descriptor heap, readback staging,
  and the ISPC prefilter. A CPU trainer that produces the same file is a smaller and more verifiable
  artefact than a partial port of the SDK, and this machine has no D3D12 at all.
- **The one thing that must be right**: the function the score is measured on. Our measurement decodes
  the file with `rdna-latent` and the reader's own rule — point-sampled latents at texel centres, BC1
  integer thirds, the `level / mips0 * (mips - 1)` mip blend. So the prototype trains that exact
  function instead of Intel's trilinear one. This is a deviation from the SDK and it is the honest
  one: training the filter the runtime does not use was one of the traps above.

`lab/encoder-proto` therefore contains:

| part | file | what it is |
|---|---|---|
| preset | `lab/encoder-proto/src/train.rs` | `HIGH`: depth 32, window 512, 10,000 steps, SiLU, 0.1/0.01, `1 1 2 2` |
| latents | `lab/encoder-proto/src/latent.rs` | 22 parameters per block, `floor` quantiser, integer-thirds decode, BC1 pack |
| MLP | `lab/encoder-proto/src/net.rs` | `12 -> 32 -> 32 -> 12`, L1 with per-channel gain, Adam, fold, fp16 |
| writer | `lab/encoder-proto/src/tsnc_out.rs` | builds `Tsnc` and calls the repo's `to_bytes` |
| reader test | `tsnc_out.rs` tests | parses the bytes back with `Tsnc::parse` and decodes mip 0 |
| measurement | `lab/encoder-proto/src/eval.rs` | reader decode, 13-channel PSNR, normal p99, and the BC rows |

Channel order: the 12 outputs are packed as `normal_x, normal_y, roughness | base_r, base_g, base_b |
ao, metalness, displacement | thickness, mask_r, mask_g`. The two full-resolution latents carry the
normal pair (the tightest gate) and the base colour (three of twelve channels); the half-resolution
pair carries the rest. `PACK` in `train.rs` is that table.

What was deliberately not built: the prefilter family, `PREVIEW`/`LOW`/`MEDIUM`, multi-material
batches, the GPU trainer, and the D3D12 API surface. Only mip 0 is scored, so the target chain for
higher mips is a 2x2 box rather than the gaussian prefilter, and the latent mips above 0 are trained
against that chain.

## 6. Measured verdict

Rule, pre-registered before the first run: the prototype wins only if its round-trip PSNR is higher
than the BC5-full-resolution-normals layout **and** its normal p99 is no worse than that layout's
5.83 deg, at comparable bytes. One material (`polyhaven:brick_wall_09`, 2048², four maps, 13
channels of which 3 are constant), one preset, one seed.

**Verdict: LOSS, on both clauses.** Round-trip PSNR is 0.12 dB *below* the BC5 row and the normal
tail is 9.9 degrees worse. Bytes and decode cost are in the same league, so the rule is decided on
quality alone.

| representation | bytes | PSNR (dB) | normal p99 (deg) | decode ms, 1440p plane |
|---|---:|---:|---:|---:|
| this encoder, `HIGH`, 10,000 steps, point-sampled latents | 6,994,495 | 34.825 | 15.74 | 2.316 |
| BC5 normal 2048² (z rebuilt) + rest 512², same byte budget | 6,641,088 | 34.941 | 5.83 | – |
| BC1/BC4 2048², bakeoff layout | 22,369,728 | 45.282 | 2.88 | – |
| the rule | PSNR > BC5 **and** p99 <= 5.83 | | | |

Training: 3,312 s on 4 CPU threads, loss flat from about step 8,000 (L1 0.00553 -> 0.00550 by step
10,000), so the run converged rather than ran out of steps. Our bundle is 5.3% larger than the BC5
row's honest equal-budget layout, which is not what loses it.

`rdtx tsnc-quality` on the produced file, printed verbatim (point and bilinear are the command's two
latent-sampling paths; the bundle stores a group of three channels per output texture):

```text
| source  | TSNC, point latents | TSNC, bilinear latents | BC1    |
|---|---|---|---|
| ref0.bmp | 32.66 dB | 32.35 dB | 34.28 dB |
| ref1.bmp | 36.71 dB | 36.34 dB | 40.56 dB |
| ref2.bmp | 40.18 dB | 40.10 dB | 42.49 dB |
| ref3.bmp | inf dB | inf dB | inf dB |
```

Output textures are `normal_x normal_y roughness`, `base_r base_g base_b`,
`ao metalness displacement` and `thickness mask_r mask_g`; the last is constant in this material, so
its PSNR is `inf` and it costs nothing but a bias. `rdtx tsnc-bench` on the same file:

```text
| mip0 1:1      | latent fetch only  | 0.578 | 0.576 | 0.589 |
| mip0 1:1      | decode, f16 acc    | 2.144 | 2.100 | 2.209 |
| mip0 1:1      | decode, f32 acc    | 2.316 | 2.250 | 2.398 |
| mip0 random   | latent fetch only  | 1.098 | 1.080 | 1.112 |
| mip0 random   | decode, f16 acc    | 2.147 | 2.122 | 2.198 |
| mip0 random   | decode, f32 acc    | 2.296 | 2.287 | 2.419 |

4 textures of 2048x2048 with 12 mips:
| TSNC as buffers (measured here): latents + weights | 6994304 | 6.67 |
|   latent payload | 6990560 | 6.67 |
|   weights and biases | 3744 | 0.00 |
plane view, max |GPU - CPU| over all outputs: f16 0.004015, f32 0.000000
```

Per-channel PSNR of the same decode, which is where the loss sits:

| channel | dB | | channel | dB |
|---|---:|---|---|---:|
| ao | 37.258 | | metalness | 44.635 |
| base_r | 36.325 | | normal_x | 31.003 |
| base_g | 37.034 | | normal_y | 31.225 |
| base_b | 36.787 | | normal_z (rebuilt) | 27.632 |
| displacement | 41.823 | | roughness | 41.079 |
| mask_r, mask_g, thickness | constant | | | |

The normals are the whole story: the seven non-constant flat channels sit at 36.3-44.6 dB, the
two gated ones at 31 dB,
and the rebuilt z falls to 27.6 dB. Both of this run's structural changes from the earlier probe
(`docs/TSNC-PROBE.md`, 38.018 dB and 10.68 deg) point the same way and neither rescued it: the normal
pair was moved into a **full-resolution** latent slot, and it still lands at 15.74 deg, because a BC1
block is two RGB565 endpoints and a two-bit palette for sixteen texels. What is not measured here is
how much of the 9.9-degree gap is the block parameterisation and how much is the missing
thirteenth output (`normal_z`); the pre-registered rule does not ask, so the run stops here.

What this does not license: reading the result as "the recipe is wrong". It says the smallest
prototype that fits a `.tsnc` our reader accepts does not beat a BC layout that spends the same bytes on
full-resolution normals.

## 7. Reproducing

```sh
tools/fetch-bench-data.sh          # or fetch just the four brick_wall_09 maps
cargo build --release -p encoder-proto

# train, write the bundle, and write the four BMPs tsnc-quality compares against
./target/release/encoder-proto train --material brick_wall_09 \
    --out /tmp/encoder-proto/brick_wall_09.tsnc --refs /tmp/encoder-proto/refs

# our reader opens it, and scores it against the sources
./target/release/rdtx tsnc-quality --file /tmp/encoder-proto/brick_wall_09.tsnc \
    --reference /tmp/encoder-proto/refs/ref0.bmp --reference /tmp/encoder-proto/refs/ref1.bmp \
    --reference /tmp/encoder-proto/refs/ref2.bmp --reference /tmp/encoder-proto/refs/ref3.bmp

# the verdict row, with the BC rows recomputed at the same byte budget
./target/release/encoder-proto eval --file /tmp/encoder-proto/brick_wall_09.tsnc \
    --material brick_wall_09

# sample-time decode: GPU milliseconds and resident bytes
./target/release/rdtx tsnc-bench --file /tmp/encoder-proto/brick_wall_09.tsnc
```

Every command above is training, CPU measurement or a GPU decode; each one runs under
`skills/pc-resource-cap/run-capped.sh` (with `--gpu` for `tsnc-bench`).

## 8. Why these are our kernels and not Intel's on Vulkan

Intel's training kernels do compile for Vulkan here: `dxc` 1.10 produces valid SPIR-V for `adam`
(2,948 B) and `init_latent` (3,516 B), and `backward` compiles to 366,620 B with a 40-line shim for
the two `WaveMultiPrefix*` intrinsics. Their host shared code (serializer, prefilter, texture bundle,
half, BC1) compiles with `clang++` and two MSVC spellings blanked. Their D3D12 host does not: it stops
at the agility SDK header. The measured inventory that made this prototype a CPU trainer:

| item | count | where it comes from |
|---|---:|---|
| D3D12 orchestration to replace | 2,832 lines | `source/tsnc_compress/tsnc_compress_private.cpp` |
| root-signature layouts to rebuild as descriptor sets | 5 | `source/tsnc_compress/tsnc_compress_root_signature.h:30-37` |
| bindings in the backward set alone | 1 CBV + 12 SRV + 8 UAV + samplers | `tsnc_compress_root_signature.h:39-48`, `:52-60` |
| dispatches per training step | 8 (1 backward, 3 MLP Adam, 4 latent Adam) | `tsnc_compress_private.cpp:1588`, `:1677-1776` |
| dispatches for a `HIGH` run | 80,000 | 8 x 10,000 |
| a working Vulkan host | 0 lines exist | nothing in the SDK; the shim lives on branch `lab/cpp-oracle` (`0216b4e`) |

That is the number: an end-to-end Vulkan host for their kernels is a 2,832-line rewrite plus a
22-binding descriptor layout and 80,000 dispatch sites, and it depends on a shim that is not on this
branch. The CPU trainer is 1,703 lines of Rust and one 65-minute run per material, and it produces the
file that was measured here. The kernels-on-Vulkan route stays the better end state — it is their math,
verified — but it is not a prototype that fits in this work, and nothing measured in this document came
from it.

## 9. What this does not settle

- One material, one seed, one preset. Nothing here says how the numbers move on another material or
  another preset.
- The BC5 row's byte accounting in `docs/TSNC-PROBE.md` undercounts one texture at the reduced side;
  `encoder-proto eval` recomputes it honestly at the same budget, and the p99 does not move (5.83 deg
  either way), so the pre-registered bar stands.
- The SDK's own encoder was never run here: it needs Windows and D3D12. The comparison is against the
  recipe read from its source, trained on this machine.
- Nothing was filed upstream.
