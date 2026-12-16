# mlp_0_finetuned.bin

Intel's shipped NTC decoder, continued-trained on this machine. **23,640 bytes**, the same
`mlp_0.bin` container Intel ships (little-endian f32):

```text
u32 nbMlp = 3, u32 finalChannelCount = 13, u32 finalBlockWidth = 1
layer 0: u32 width = 64, u32 height = 13, 64*13 weights + 64 bias
layer 1: u32 width = 64, u32 height = 64, 64*64 weights + 64 bias
layer 2: u32 width = 13, u32 height = 64, 64*13 weights + 13 bias
20 + (8 + 896) + (8 + 4160) + (8 + 845) f32 = 23,640 bytes
```

The format is not reverse-engineered: the writer round-trips Intel's `mlp_0.bin` byte for byte
(`cargo test` in `prototypes/finetune-probe`, `shipped_mlp_round_trips_byte_for_byte`).

NTC stores four BC1 latent planes plus one MLP. **Only the MLP is different here.** MLP-only
training freezes the latent planes at Intel's shipped BC1 bytes, so the representation is
27,985,800 bytes with either MLP, decodes through the same Vulkan kernel, and the row is a
like-for-like quality comparison.

## Provenance

Base weights: `models/michel/bc1_mip/mlp_0.bin` from Intel's MIT-licensed
[TextureSetNeuralCompressionSample](https://github.com/GameTechDev/TextureSetNeuralCompressionSample)
(sha256 `0008b16b57842983b907c7e386e0e4a070d403ba9d974229af8b23cbc8fd7a2a`,
FNV-1a `0xb93e88faafd6c40f` as `latent-texture-cli mlp-info` reports it).

The run that produced this file:

| | |
|---|---|
| optimizer | Adam, beta (0.9, 0.999), eps 1e-8, bias-corrected |
| parameters | MLP only: the six tensors above, 5,901 values; the four latent planes are frozen |
| learning rate | `1e-4` constant, every MLP parameter |
| steps | `5,765`, fixed count (no wall-clock cap) |
| batch | 65,536 texels per step, uniform over mip 0 (4096x4096) |
| split | 25 % of the 256x256 tiles held out by hash of the tile coordinates, never sampled |
| loss | MSE in linear space over the 13 material lanes at mip 0 |
| seed | `424242` (splitmix64 drives tile/texel sampling) |
| inference quantisation | weights re-quantised to fp16 every step, as the shipped runtime does |
| GPU | AMD Radeon RX 9060 XT (gfx1200), ROCm 10.2 / HIP 7.17 |
| stack | Rust, burn 0.22.1 + cubecl-hip 0.11.4 |
| wall clock | 174.9 s for the 5,765 steps (33.0 steps/s); 252.7 s for the whole command including parity |
| sha256 | `d01b1a315d915fff65eb8ca71dc868814511f54a9a1e4e071efb71c62e9dc413` |

## Result

Mean-of-lanes PSNR against `tex_bin` at mip 0 (the probe's metric):

| | all texels | held-out 25 % |
|---|---:|---:|
| shipped `mlp_0.bin` | 36.476 dB | 36.711 dB |
| this file | 37.672 dB | 37.823 dB |
| gain | **+1.196 dB** | **+1.11 dB** |

`latent-texture-cli bakeoff` on the same texels, pooled over all 13 channels through the Vulkan decode:

| row | bytes | PSNR | normal p99 | BBGR |
|---|---:|---:|---:|---:|
| Intel NTC (4 BC1 + MLP) | 27,985,800 | 33.108 dB | 21.36 deg | 0.8561 |
| Intel NTC, fine-tuned here | 27,985,800 | 33.891 dB | 19.83 deg | 0.8675 |

Both columns choose the same bytes, so the only difference a reader has to weigh is quality.
The bakeoff guards the row: if the mean-of-lanes gain falls under +1.0 dB it fails rather than
print a stale artifact.

## Regenerate

From a clean checkout:

```sh
tools/fetch-data.sh        # clones Intel's sample into data/upstream (~590 MiB, git-lfs)
tools/finetune-mlp.sh      # STEPS=5765 LR_MLP=1e-4 OUT=this file by default
sha256sum data/michel/bc1_mip/mlp_0_finetuned.bin   # expect d01b1a31...
```

`tools/finetune-mlp.sh` accepts `NTC_DATA_ROOT` to reuse an existing clone. The step count and
seed are fixed, so no wall clock enters the result: a second full regeneration on this machine
(cold process, 202.0 s for its 5,765 steps) produced a byte-identical file with the same sha256.
A different ROCm device may differ in the last bits without moving the margin.

`latent-texture-cli bakeoff` finds this file automatically: beside the shipped latents in the data root,
or here, or through `--finetuned-mlp PATH`. The latent planes are never written by the run, so
a regeneration cannot change the byte count.
