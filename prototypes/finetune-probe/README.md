# finetune-probe

Throwaway prototype: can Intel's shipped NTC network be continued-trained on this AMD GPU, in
Rust, and does it get better at the same bytes? Not part of the ntc-rs build (own `[workspace]`).

Answer and numbers: [`RESULTS.md`](RESULTS.md), raw run output: [`report.md`](report.md).

## What it does

1. **Parity.** Reads the shipped `mlp_0.bin` + four `tex*_0.bc1` latent planes out of Intel's
   `TextureSetNeuralCompressionSample`, decodes them, and runs the shader's decode on the ROCm
   device (burn 0.22.1 / cubecl-hip). A second, independent f32 CPU implementation of the same
   HLSL math is the reference. Parity gate: max abs error < 1e-3 and the same PSNR vs `tex_bin`
   to within 0.01 dB over the whole mip.
2. **Training.** Adam on the latent planes and/or the MLP, MSE in linear space over the 13
   material lanes, batch of 65536 sampled texels, fixed seeds, wall-clock capped. The latent is
   round-tripped through a real BC1 encode/decode with a straight-through estimator; the MLP
   weights and biases are re-quantised to fp16 every step, like the shipped runtime does.
3. **Controls.** frozen MLP (latent only), frozen latent (MLP only, which leaves Intel's latent
   bytes untouched, so that row is directly comparable to the shipped network).
4. **Report.** PSNR per lane and mean, on all / train / held-out texels, plus steps/s, wall clock,
   peak VRAM and GPU name, written to `report.md`.

## Model, as the shader has it

Source of truth: `shaders/shader_lib/inference_utils.hlsl`,
`shaders/GBuffer/Textures/Inference.compute`, `shaders/Material/Textures/MaterialPass.compute`.

* latent: 4 planes x 3 channels, bilinear sample at `uv + planeOffset` with clamp addressing
  (offsets come from each `.bc1` header: 0, 2.5/4096, 0, 2.5/2048), lanes 0..11 in plane order;
  lane 12 = `compute_lod(uv, uvDX, uvDY)` = 0 for a mip 0 point sample (the shader computes the LOD,
  it is not thickness: feeding the real thickness there drops lane 12 from 42.1 dB to 32.0 dB).
* MLP: `13 -> 64` + ReLU, `64 -> 64` + ReLU, `64 -> 13`, no activation; weight layout `w[in][out]`
  (`_MLPWeight0Buffer[MLP0_OUT_DIM * l + x]`), fp16 at runtime.
* output lanes: 0 AO, 1-3 diffuse, 4 displacement, 5-6 mask, 7 metalness, 8-10 normal,
  11 roughness, 12 thickness.

## File formats (derived by arithmetic against the shipped files)

* `.bc1`: `u32 blocksW, u32 blocksH, u32 mipCountField, f32 uvOffsetX, f32 uvOffsetY`, then the
  block chain. Mip 0 starts at byte 20; `max(1, mipCountField - 2)` is the real mip count.
* `tex_bin`: six `u32` (`w, h, depth, mips, format, type`), then `u32 dataSize, u32 dataOffset`;
  `32 + dataSize == fileLen` (89478516 = 32 + 89478484). Mip 0 is RGBA8.
* `mlp_*.bin`: `u32 nbMlp, finalChannelCount, finalBlockWidth, mlp0Width, mlp0Height`, then per
  layer `[width, height]` (layer 0 uses the header pair) + `width*height` **f32** weights +
  `width` f32 bias. f32 on disk, converted to fp16 by `FP32toFP16.compute` at load:
  20 + (832+64)*4 + 8 + (4096+64)*4 + 8 + (832+13)*4 = 23640 = the file size.

## BC1 encoder used in the loop

Per 4x4 block: endpoints = per-channel max/min, quantised to RGB565, then one least-squares refit
of the endpoint pair against the indices the box assignment chose (blocks whose texels all land on
one palette entry keep the box pair; fitted endpoints are clamped to the box). The pair is ordered
so the packed 565 word of c0 exceeds c1, which keeps the hardware in four-colour mode. Indices are
the nearest palette entry, ties to the lowest. The decode is the hardware arithmetic: `(k<<3)|(k>>2)`
expansion on 8 bit values, `floor((2c0+c1)/3)` and `floor((c0+2c1)/3)`.

Self-check in every run: the encoder writes a real `.bc1` file (mip 0 only, 8388628 bytes for a
4096 plane), that file is read back with the *file* reader and compared against the GPU's own
decode (agrees to 1 ulp), and on plane 0 the encoded file is 40.2 dB against the plane it encoded.

## Exporting the fine-tuned weights

`--steps N` replaces the wall-clock control with a fixed-step MLP-only run (same seed, same
learning rate) and `--save-mlp PATH` writes the result in Intel's `mlp_0.bin` container, so it can
be dropped next to the shipped latents. `tools/finetune-mlp.sh` wraps both flags and writes
`data/michel/bc1_mip/mlp_0_finetuned.bin`; provenance lives in the README beside it. The container
writer round-trips the shipped `mlp_0.bin` byte for byte (`cargo test` here:
`shipped_mlp_round_trips_byte_for_byte`).

## Reproduce

```sh
git clone https://github.com/intel/TextureSetNeuralCompressionSample   # git-lfs required
NTC_DATA_ROOT=$PWD/TextureSetNeuralCompressionSample tools/run-finetune-probe.sh
```

Needs the AMD stack this box has (RX 9060 XT / gfx1200, ROCm 10.2, HIP 7.17) and
`CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`, because cubecl-hip-sys only ships HIP bindings up to
6.8.5; the flag is in `.cargo/config.toml` and in the script. Useful flags: `--minutes`,
`--ctrl-minutes`, `--lr`, `--lr-mlp`, `--bench N` (timing only), `--skip-cpu-psnr`,
`--steps N` / `--save-mlp PATH` (the fixed-step export).

The 4096x4096 latent means ~781 MB of f32 parameters (125.8 M); peak VRAM is reported per run.
