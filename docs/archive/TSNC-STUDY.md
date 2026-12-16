# TSNC study (2026-12-15, kept for the record)

Superseded in part: rdna-latent reads `.tsnc` today (reader, CPU decode, Vulkan kernel, `rdtx tsnc-bench`).
Kept because the defect list and the dispatch-bug note were never written anywhere else.

# Intel TSNC SDK: what ntc-rs should port

Source: `github.com/intel/tsnc` at `36d994ae983f498a7c32dc63e65a80ea7866103b`, shallow clone, no
submodules, no build (nothing below was run; it needs Windows and DX12). Paths without a prefix are
tsnc paths. "Shown" means visible in the source or in a file's bytes. "Inferred" means my reading of
the consequence.

## Short answer

- TSNC has the encoder ntc-rs lacks. It trains BC1 latents and the MLP together, from random
  initialisation, through a BC1 emulation in the shader.
- It has no load-time BC encoder. `tsncDecompressBlockBC1` takes BC1 latent blocks and returns RGBA8
  pixels.
- ntc-rs cannot read `.tsnc` today. The weight order matches ours, but the container, network shape
  and sampling rule differ.
- The source does not show why AMD trains worse. It does show one real dispatch bug that could
  depend on GPU scheduling.
- Several parts should not be copied as they are (see "Defects to avoid").

## 1. Encoder

`tsnc_quality.h` / `tsnc_quality.cpp` only compute PSNR. The presets are in
`source/tsnc_compress/tsnc_compress_private.cpp:225-265`:

| preset | depth | activation | downscale | iterations | window |
|---|---|---|---|---|---|
| High | 32 | SiLU | 1,1,2,2 | 10,000 | 512 |
| Medium | 32 | SiLU | 1,1,2,4 | 10,000 | 512 |
| Low | 16 | ReLU | 1,2,4,8 | 10,000 | 512 |
| Preview | 16 | ReLU | 1,2,4,8 | 100 | 512 |

All presets start at learning rate 0.1 (latent) and 0.01 (MLP).

**Joint training: yes.** One dispatch runs forward, backward and gradient accumulation for the four
latents and three MLP layers (`include/gpu/tsnc_compress/tsnc_optimizer.hlsl:98-146`). Then Adam
runs over the MLP and over the latents (`tsnc_compress_private.cpp:1826-1831`).

**Against BC1-decoded latents: yes, emulated.** Each latent parameter is a logit: 16 selectors and 6
endpoint values per block. The forward pass applies a sigmoid, quantises to 2-bit selectors and
RGB565 endpoints, and decodes with integer thirds
(`include/gpu/tsnc_compress/tsnc_training.hlsl:115-133`). Four-colour mode only. The backward pass is
straight-through over both the quantiser and the sigmoid: no `s(1-s)` term (`:146-171`).

**Loss.** L1: the gradient is `sign(output - target)` times a per-channel scale
(`tsnc_optimizer.hlsl:73-76, 139`). Each channel is normalised to zero mean and unit std before
training (`tsnc_compress_private.cpp:1886-1904`). The scale is the std (`:1403`), so the loss is L1 in
source units. At export the std and mean are folded into the last layer (`:2283-2308`), so the
runtime needs no extra constants.

**Sampling.** 512 x 512 jittered UVs per step, one mip per sample drawn as `rand^4 * lodMax`, latents
filtered trilinearly (`tsnc_optimizer.hlsl:85-101`). All mips of the target are trained.

**Optimizer and schedule.** Adam, 0.9 / 0.999 / 1e-8 (`tsnc_compress_private.cpp:1605-1606`,
`tsnc_optimizer.hlsl:178-193`). Gradients are summed, not averaged. Each step
`lr = 0.99995 * lr + 0.00005 * floor`, floor 0.001 (MLP) and 0.005 (latent) (`:1814-1816`). After
10,000 steps the rates are still about 0.0065 and 0.063, so there is little decay.

**Precision.** Training is FP32 throughout, compiled as `cs_6_6`
(`source/tsnc_compress/CMakeLists.txt:67, 109`). Weights become fp16 only at export
(`tsnc_compress_private.cpp:2313`).

**Gradient accumulation.** Wave ops reduce duplicate indices inside a wave, then a
compare-exchange loop adds the float (`tsnc_training.hlsl:46-67`).

### Against our fine-tune (`data/michel/bc1_mip/README.md`)

| | TSNC High | ntc-rs fine-tune |
|---|---|---|
| trained | latents + MLP | MLP only, latents frozen |
| start | random | Intel's shipped weights |
| steps x batch | 10,000 x 262,144 (2.6e9 samples) | 5,765 x 65,536 (3.8e8 samples) |
| loss | L1, per-channel scale | MSE, linear space |
| mips | all | mip 0 |
| learning rate | 0.1 latent, 0.01 MLP, slow relax | 1e-4 constant |
| quantisation in the loop | BC1 emulated; MLP stays fp32 | MLP re-quantised to fp16 each step |

`prototypes/finetune-probe/RESULTS.md` found that training latents too did not pay off (37.44 dB held
out against 37.82 dB for MLP only). That was 1,022 steps from Intel's already-good latents. It does
not tell us how TSNC's recipe does from random initialisation.

## 2. Model and format

**Network.** Three layers, `12 -> D -> D -> out`, `D` in {16, 32, 64}, out in {6, 9, 12}
(`include/gpu/tsnc_shared/tsnc_core.hlsl:24-62`). No LOD input. Activation after layers 0 and 1: ReLU,
SiLU or a GELU approximation. The host caps input at 12 channels
(`include/host/tsnc_compress/tsnc_compress.h:50`).

**Latent pyramid.** "1 1 2 2" means four BC1 textures: two at source resolution, two at half
resolution, each with its own mip chain (`tsnc_compress_private.cpp:2072-2097`). The shipped michel
latents already have this shape (their sizes add up to our 27,985,800 bytes minus the MLP and headers).

**Container** (`docs/programming_guide/file_format.md`, `include/host/tsnc_shared/tsnc_file_format.h`):
magic `TSNC`, version 2, u64 hash, absolute offsets to a network chunk and each latent chunk,
byte-packed. Latents are 22-byte header plus BC1 mips. Layers are
`width, height, weightCount, biasCount, weights (column-major), bias`.

I fetched the LFS fixture `tests/data/test1.tsnc` and walked it by hand against the spec:
27,963,545 bytes, fp16, ReLU, `12 -> 16 -> 16 -> 9`, latents 4096, 4096, 2048, 2048. Offsets and
sizes match the document. **The `shiftX`/`shiftY` fields hold garbage** (for example 32766 and
591236320), so a reader should ignore them.

**Can ntc-rs read it with the existing decoder? No.**

| | TextureSetNeuralCompressionSample (ours) | TSNC |
|---|---|---|
| files | `mlp_0.bin` + 4 `.bc1` | one `.tsnc` |
| MLP inputs | 13 (12 latent + LOD) | 12 |
| hidden width | 64 | 16 or 32 in presets, 64 possible |
| outputs | 13 | 6, 9 or 12 |
| activation | ReLU | ReLU, SiLU, GELU |
| stored weights | f32 | fp16 or f32 |
| weight order | input-major `[in][out]` | column-major: the same memory order |
| latent sampling | bilinear with per-plane UV offsets | point, no offsets |
| BC1 palette | f32 thirds in our decoder | integer truncating thirds (`source/tsnc_shared/tsnc_block.ispc:135-142`) |

The sizes are fixed in our kernels (`crates/ntc-vk/shaders/decode.comp:29-34, 121-136`,
`decode_coopmat32.comp`). So it needs a parser, specialisation of depth, output count and activation,
and a different sampling rule. Our 13-channel michel set does not fit under the 12-channel cap.

## 3. Sample-time inference

`include/gpu/tsnc_decompress/tsnc_inference.hlsl` has two paths.

**Linear Algebra (SM 6.10), `:53-99`.** Per thread: load three matrices in `MulOptimal` layout, call
`MultiplyAdd(matrix, vector, bias)` three times with the activation between. fp16 only (`:32-35`). The
host converts weights to the optimal layout with `ConvertLinearAlgebraMatrix`
(`examples/hello_tsnc/hello_tsnc.cpp:1060-1100`).

**Fallback FMA (SM 6.2), `:101-254`.** Plain `float16_t4` multiply-adds. Layers 0 and 1 are tiled in 8
outputs; layer 2 is column-major padded to 4. `tsncNetworkLayerConvert` produces that layout
(`source/tsnc_shared/tsnc_texture_bundle.cpp:1213-1264`).

**Vulkan mapping.**

- `MultiplyAdd` is a per-thread matrix-vector product. Its direct Vulkan counterpart is
  `coopVecMatMulAddNV` from `VK_NV_cooperative_vector`. `vulkaninfo` on the RX 9060 XT does not list
  that extension.
- `VK_KHR_cooperative_matrix` is subgroup-wide matrix-matrix work, so there is no one-to-one call.
  Batch 16 pixels per subgroup and use `coopMatLoad`, `coopMatMulAdd`, `coopMatStore`, as
  `decode_coopmat32.comp` already does. There is no layout conversion call; we tile the weights on the
  CPU ourselves.
- With `D = 32`, 12 in and 12 out, a 16-pixel batch needs 2 + 4 + 2 = 8 `coopMatMulAdd` calls, against
  24 for our 64-wide network.
- SiLU is an elementwise loop over the accumulator, like our ReLU.
- For decode inside a material shader, port the fallback path with
  `GL_EXT_shader_explicit_arithmetic_types_float16` and 16-bit storage. `docs/RESULTS.md` shows our
  cooperative-matrix configuration is compute stage only.
- MLP multiply-adds per pixel: 640 (`D = 16`), 1,792 (`D = 32`), against 6,144 for our padded 64-wide
  kernel (12 outputs for TSNC).

## 4. `tsncDecompressBlockBC1` and `tsncDecompressMipLevel`

**Neither produces BC1.** The names refer to BC1 *latents*. Output is RGBA8
(`include/host/tsnc_decompress/tsnc_decompress.h`). I searched `include`, `source` and `tools` and
found no encoder for the output textures. ntc-rs would have to write one.

- `tsncDecompressBlockBC1` decodes four latent blocks and reads the same texel index from all four
  (`source/tsnc_decompress/tsnc_decompress.ispc`, `ispcDecodeBlocksFloat16`). That is only right when
  all latents have the same resolution, which no preset uses. Inferred: a caller with 1,1,2,2 gets
  wrong half-resolution latents.
- `tsncDecompressMipLevel` point-samples each latent at its own resolution, blends two latent mips,
  and calls the per-pixel MLP (`tsnc_decompress.cpp:164, 476`). Its job loop is a plain serial `for`
  (`:387`).

## 5. "Lower quality when training on AMD"

**I could not find a cause that the source proves.** The known issue is one line in `README.md`.

Ruled out (shown): SM 6.10 LinAlg and fp16 denormals. Training uses the FMA path in FP32 with
`cs_6_6`, and never runs the inference shader. Neither shader pins a wave size.

Candidates, strongest first (all **inferred** as causes):

1. **The Adam pass updates some parameters twice, racing.** The bug itself is shown. The shader
   computes `index = x + dispatchX * y` with `numthreads(32,32)`
   (`tsnc_optimizer.hlsl:165-168`), and the host rounds the group count up without bounding `x`
   (`tsnc_compress_private.cpp:1662`). Threads with `x >= dispatchX` hit the next row's elements.
   Latents use `dispatchX = sqrt(groups)` (`:1744`): about 1.6% of a 1024 latent and 0.4% of a 4096
   latent. The last MLP layer at depth 16 with 6 outputs has `dispatchX = 26`, so about a quarter of it is hit.
   The two updates are unsynchronised, so how they interleave can differ between GPUs. The affected
   share is small for High on large textures, so this may not explain the whole gap.
2. **Wave-op reduction plus float compare-exchange** (`tsnc_training.hlsl:46-67`). The logic reads
   correct. A driver or compiler difference in `WaveMatch` / `WaveMultiPrefixSum` would show up here,
   but I cannot show one.
3. **Missing state transitions after buffer copies.** MLP weights and the random state are copied and
   then used as UAVs without a barrier (`tsnc_compress_private.cpp:844, 2656`). This only matters for
   one-shot `tsncCompress`, which records setup and training in one list. The CLI and editor use the
   session API, which submits between them. It would mostly affect the first step.

The test that would settle it: on Windows, bound `x < dispatchX` in `adam`, then compare AMD PSNR
before and after. A Vulkan port gets the same test for free.

## Defects to avoid when porting

| defect | evidence | status |
|---|---|---|
| Export quantiser differs from the trained one: training uses `floor(s*4)` and `floor(v*32)`, export uses `round(s*3)` and `round(v*31)`. Selectors disagree over 1/6 of the range. | `tsnc_training.hlsl:74-84` vs `tsnc_compress_private.cpp:1955-2010` | shown; dB cost not measured |
| Trained with bilinear latent filtering, decoded with point filtering. Half-resolution latents differ at every output texel. The docs promise hardware filtering. | `tsnc_training.hlsl:189-206` vs `hello_tsnc.cpp:784`, `tsnc_decoder_gpu.cpp:479`, `docs/programming_guide/what/runtime_decoding.md:56` | shown; dB cost not measured |
| Training samples every latent at the same mip number; decoders map mips by fraction. | `tsnc_optimizer.hlsl:98-101` vs `tsnc_decoder_gpu.cpp:1035` | shown |
| Downscaled latents have fewer mips, but `lodMax` comes from the largest, so some samples read past their mip table (about 2% of samples for a factor of 2 with full chains). | `tsnc_compress_private.cpp:1377-1392`, `tsnc_training.hlsl:208-220` | shown; effect not measured |
| `tsncDecompressPixelUncompressed` converts to `uint8_t` without clamping. | `tsnc_decompress.cpp:476` onward | shown |
| fp32 to fp16 truncates and flushes subnormals, despite the "round to nearest" comment. | `source/tsnc_shared/tsnc_half.cpp:66-88` | shown |

## 6. Ranked port list

Costs are my estimates.

1. **Try TSNC's training recipe in the existing burn/ROCm probe.** Joint training from random
   initialisation, L1 with per-channel normalisation folded into the last layer, learning rates 0.1 and
   0.01, all mips, 10,000 steps, with the export quantiser identical to the training one.
   *Unlocks:* a go/no-go for an encoder of our own, before writing shaders.
   *Cost:* 2-4 days; long GPU runs, so run them under the resource cap.
   *Check:* michel (12 of 13 channels) at the same bytes: does it beat the fine-tuned MLP row on PSNR
   and normal p99, both measured on the same 12 channels and re-encoded BC1 bytes?
2. **Vulkan compute encoder.** Three passes: forward/backward, Adam, latent init, plus BC1 packing.
   `vulkaninfo` lists `shaderBufferFloat32AtomicAdd = true`, so `GL_EXT_shader_atomic_float` replaces
   both the wave reduction and the compare-exchange loop.
   *Unlocks:* encoding any texture set, not only fine-tuning Intel's.
   *Cost:* 1-2 weeks.
   *Check:* one step's gradients match a CPU reference; the packed `.bc1` decodes to the same latents
   the trainer saw; final PSNR reaches item 1's.
3. **`.tsnc` reader and writer, plus a kernel specialised on depth, outputs and activation.**
   *Unlocks:* a single-file format a game can ship, and interchange with Intel's tools. The smaller
   networks cut decode work by 3x to 10x.
   *Cost:* 3-5 days.
   *Check:* parse `test1.tsnc` (ignore the shift fields), write it back identical apart from those
   fields, and match a CPU reference within 1e-3 on GPU. Choose one sampling rule and test it: the
   fixture does not say which one it was authored for beyond the point sampler in the decoders.
4. **Load-time decode to BC7 or BC1 in compute.** TSNC has no counterpart.
   *Unlocks:* shipping on any GPU with ordinary material shaders and ordinary filtering.
   *Cost:* about 1 week (the decode exists; the work is the block encoder).
   *Check:* PSNR after transcode within 1 dB of the RGBA8 decode, and wall time for a 4096 set.
5. **Sample-time decode function for material shaders** (the fp16 fallback path).
   *Unlocks:* no transcode and no full-size textures in memory.
   *Cost:* 3-5 days after item 3.
   *Check:* matches the compute decode within 1e-3; GPU ns per pixel at 1440p for `D = 16` and 32.
   Includes a filtering decision, since filtering latents before the MLP is not the same as filtering
   decoded colours.
