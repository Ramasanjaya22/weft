# The CPU kill gate: feature-grid NTC model

Two rounds live here. **Round 1** (below, the shared head: twelve channels per texel, measured on
floats) was a KILL. **Round 2** (at the end: BC1/BC4 block parameters, measured on packed bytes)
is DEAD: packed baseColor 26.82 dB against rgbcx's 35.98. Round 1 stays on the record in full.

## Round 1: shared head

**Verdict: KILL.** On held-out texels at 1024x1024 the quantised model reaches mean PSNR
**24.99 dB** against a bar of 30.65 (BC6H 31.65 minus 1 dB) and normal p99 **57.07 deg**
against a bar of 37.79 (BC6H 37.29 plus 0.5). Mask IoU 0.9711, BBGR 0.216 and 914,868
stored bytes (17.4% of the same-mip BC6H payload) all pass.

The shortfall is the model class at the task's grid sizes, not the byte budget, not the
storage quantisation, and not the length of the run: a plain BC1 encoder of the same twelve
channels reaches 34.62 dB and 34.89 deg on the same texels with the same output format, so
the format can carry this material; the grid + MLP does not reach it, and adding grid
capacity or training steps does not move it.

## The question

Can a multi-resolution feature grid plus a 64-wide three-hidden-layer MLP, stored in far
fewer bytes than the block-compressed material it replaces, reproduce a real 4K PBR
material to within a hair of BC quality? If not, the NTBC direction dies here rather than
after a Vulkan port.

## Setup

| | |
|---|---|
| data | `data/models/michel/uncompressed/tex{0..4}.tex_bin`, mip 2 = 1024x1024 |
| channels | 12: `ao, base_rgb, displacement, mask_rg, metalness, normal_xy, roughness, thickness` (all of `latent-texture`'s 13 except `normal_z`, which is reconstructed as `sqrt(1 - x^2 - y^2)`) |
| held out | 130,913 of 1,048,576 texels, fixed splitmix64 hash of the texel index |
| endpoint net | 7 grid levels `[4, 8, 16, 32, 64, 128, 256]`, 2 features per level, MLP `14 -> 64 -> 64 -> 64 -> 24` |
| colour net | 8 grid levels `[4, 8, ..., 512]`, 2 features per level, MLP `16 -> 64 -> 64 -> 64 -> 4` |
| output | 4 BC1 textures (one RGB triplet each), 4-colour mode |
| quantisation | 8-bit grids with a stored f32 scale per level; fp16 MLP weights; RGB565 endpoints with `c0 > c1`; 2-bit palette index. All straight through, annealed in over the first third of training |
| schedule | Adam, cosine-decayed learning rate, 1,024 random 4x4 blocks per step, 12,000 steps, progressive levels (the k-th finer level gets k units of 800 steps) |
| baseline | the shipped `.bc6` payload at the same mip, decoded by `latent-texture`: 5,242,880 bytes |

Grid sizes are AMD's shipped configuration (endpoints 7 levels 16..1024, colours 8 levels
16..2048 for a 4096 texture) scaled by `resolution / 4096`, which keeps cells per texel
constant: the finest endpoint level is the 4x4 block grid and the finest colour level is
half the texel width. The byte comparison uses the BC6H payload covering the *same mip*
(the strict, storage-for-storage comparison); the ratio against the whole 111,848,220-byte
set is printed too.

## The gate table

`tools/gate.sh`, 7m45s wall clock from a clean checkout including the build
(16-core Ryzen, CPU only; log: `gate.log`). Held-out texels, quantised model versus the
uncompressed material:

| metric | model | BC6H | bar | |
|---|---|---|---|---|
| mean PSNR | 24.988 dB | 31.653 dB | >= 30.653 | FAIL |
| normal p99 | 57.07 deg | 37.29 deg | <= 37.79 | FAIL |
| normal mean | 16.73 deg | 10.25 deg | - | |
| mask IoU @ 0.5 | 0.9711 | 0.9898 | >= 0.9700 | pass |
| BBGR | 0.2162 | 0.5017 | <= 1.0800 | pass |
| stored bytes | 914,868 | 5,242,880 | <= 30% | pass (17.4%) |

Per channel (held out, dB):

| channel | model | BC6H | | channel | model | BC6H |
|---|---|---|---|---|---|---|
| ao | 23.047 | 27.641 | | metalness | 27.422 | 39.351 |
| base_r | 23.670 | 26.117 | | normal_x | 19.453 | 23.130 |
| base_g | 26.752 | 30.850 | | normal_y | 19.424 | 23.080 |
| base_b | 28.947 | 39.320 | | roughness | 25.110 | 33.341 |
| displacement | 28.636 | 35.348 | | thickness | 26.911 | 31.477 |
| mask_r | 27.534 | 38.738 | | mask_g | 22.954 | 31.446 |

All-texel mean PSNR (training texels included) is 25.455 dB, so the split is not hiding a
memorised image. Two runs of the same command differ by about 0.1 dB because the gradient
reduction order in rayon is not fixed; the verdict is not close to the boundary.

## Why it fails, and what it is not

1. **Not the storage quantisation.** The same trained weights decoded from f32 grids and
   f32 MLP weights reach 25.002 dB and 57.07 deg, within 0.02 dB of the 8-bit/fp16 model.
   The fp32 model would be 3,577,200 bytes, so it would also fail the byte bar.
2. **Not grid capacity.** At mip 4 (256x256), doubling the grid scale (2.7x the stored
   parameters: 259,524 bytes against 95,700) moved mean PSNR from 23.603 to 23.706 dB and
   normal p99 from 41.10 to 41.91 deg.
3. **Not the training budget.** At mip 4 the loss over the last 6,000 of 20,000 steps moved
   from 0.00612 to 0.00608 (0.7%), and a 20,000-step run ended *below* an 8,000-step run
   (23.08 against 23.60 dB) because the extra steps spent the learning rate. At mip 2 the
   loss is flat over the last 2,000 steps (0.00661 to 0.00661).
4. **Not the BC1 output format.** A non-neural BC1 encode of the same twelve channels
   (principal-axis endpoints per block, loss-optimal index per texel, decoded through
   `latent-texture`'s own BC1 decoder) reaches **34.622 dB** and **34.89 deg** at the same mip,
   beating BC6H on both, in 2,097,152 bytes. A BC1 texture set can carry this material's
   quality; the model is 9.6 dB short of a per-block encoder that uses the same palette.
5. **What it is.** The model converged to a solution its parameterisation cannot improve on:
   per 4x4 block, two learned latents per grid level have to be decoded by one shared MLP
   into 24 endpoint values, and per texel a 4-way palette choice has to come out of the same
   arrangement. Measurement 2 shows more latents do not help, and measurement 1 shows the
   quantisers are not the cost, so the limit is the shared decoder's ability to turn a
   low-dimensional per-block code into this material's block endpoints and per-texel
   indices.

Caveat, stated plainly: measurements 2 and 3 were run at mip 4 (256x256) because the same
ablations at 1024x1024 cost roughly ten times as much; the gate run itself is mip 2.

## What this means for the direction

The 8x byte ratio the format decision rests on is real and was measured here: 914,868 bytes
against 5,242,880 for the same mip, 0.82% of the whole set. What is not real is BC-level
quality from this model at these grid sizes: 5.7 dB short on the mean, 20 degrees short on
the normal tail, and short of a plain per-block BC1 encoder by more than either.

The normal tail is worth calling out separately, because it is the number that stays worst
even for the non-neural reference: BC6H 37.29 deg, BC1 34.89 deg, model 57.07 deg. Normal
channels also carry the lowest per-channel PSNR in the model (19.4 dB). Any follow-up that
keeps the BC1 output format should weight the normal channels far above the luminance
weights this loss uses, and should check whether a per-block, per-channel endpoint
parameterisation (rather than a shared-MLP chart) closes that gap.

## Reproducing

```sh
tools/fetch-data.sh        # once, ~590 MiB of Git LFS
tools/gate.sh              # 1024^2, ~8 min here, prints this table
MIP=4 STEPS_PER_LEVEL=250 tools/gate.sh   # 256^2, ~2 min
cargo test -p bakeoff-cpu    # grid, quantisers, BC1 ordering, 16-texel overfit
```

`cargo run --release -p bakeoff-cpu -- gate --help` lists the knobs: `--mip`,
`--steps-per-level`, `--batch-blocks`, `--grid-scale`, `--hidden`, `--seed`, `--eval-every`.


## Round 2: block parameters, measured on packed bytes

The round-1 failure was a shared MLP mapping (u,v) to twelve channels: 24.99 dB against a 30.65 dB
bar while a plain BC1 encoder on the same channels got 34.6 dB. That says the parameterisation
failed, not the format. Round 2 changes the target to what a hardware block actually stores, and
measures only packed bytes.

**Verdict: DEAD.** Packed baseColor reaches 26.82 dB against rgbcx's 35.98, and the scalar plane
27.77 dB against rgbcx BC4's 46.71. Both are under 32 dB, so the family is dead by the round's own
rule; the byte condition is met with room (24.5% of the payload).

### What changed

* **Endpoint network** — one forward per 4x4 block at the block centre: grid + `64x3` MLP ->
  two RGB565 endpoints (6 values, straight-through 565, `c0 > c1`) and two UNORM8 endpoints
  (2 values, 8-value mode order) for the BC4 plane.
* **Colour network** — one forward per texel: grid + `64x3` MLP -> the palette position in each
  plane; the selector is the palette entry nearest that position, straight through (2-bit BC1
  index, 3-bit BC4 index).
* **Real packing** — every block is packed with a real packer (`pack_bc1`/`pack_bc4`) and decoded
  with a real decoder (`latent_texture::bc1::decode_block`; BC4 cross-checked against `bcn-decode` in
  the tests). Every reported number comes from those bytes.
* Planes: baseColor as one BC1 texture, `roughness` as one BC4 texture. Same loader, same 1/8
  held-out split, same 8-bit grids and fp16 MLPs as round 1.

### The table

`tools/gate.sh` (`bakeoff-cpu blockgate`), 7m18s including the build, mip 2 = 1024x1024, held out
(two runs differ by about 0.07 dB because the rayon gradient reduction order is not fixed):

| number | model | rgbcx | condition |
|---|---|---|---|
| baseColor PSNR | 26.815 dB | 35.978 dB | within 1 dB: MISSED (9.2 dB short) |
| scalar PSNR (`roughness`) | 27.774 dB | 46.712 dB | not worse: MISSED (18.9 dB short) |
| baseColor BBGR | 0.2433 | 0.8359 | |
| scalar BBGR | 0.2373 | 0.9732 | |
| stored bytes | 257,184 | 1,048,576 | <= 314,573 (30% of the payload): pass, 24.5% |
| encode time | 427.20 s (training, one-off) | 0.560 s | reported |
| transcode time (produce the blocks) | 0.772 s, 16 threads (7.42 s single) | 0.560 s encode | reported |
| decode blocks -> texels | 0.006 s | 0.006 s | reported |

rgbcx is `Quality::Balanced`; texpresso's BC1 encoder on the same plane takes 1.883 s, so the
model's load-time block production (0.772 s for both planes) is in the same league as the block
encoders and 4x smaller on disk. Quality is where it loses.

### Why it is dead, and where

The diagnostic packs the model's endpoints with the *encoder's* choice of selector (nearest palette
colour to the ground truth): baseColor 29.08 dB, scalar 31.36 dB. So even with perfect selectors the
endpoint network alone is 6.9 dB short on baseColor and 15.4 dB short on the scalar, and the
model's own selectors cost another 2.3 dB and 3.6 dB.

That is the same wall as round 1, one level down: 8 block parameters predicted from a block-centre
latent (two features at the finest grid level) cannot match an encoder that searches the block's own
sixteen texels. Making the selectors perfect does not help, because the endpoints are already the
binding number: 29.1 dB against a 32 dB floor.

Tuning notes, so the next round does not repeat them: 4,500 and 9,000 steps converge to the same
24.8-24.9 dB at 256x256; 12,000 steps at 1024x1024 give 26.8 dB. The loss was still falling about
0.5% per 400 steps at the end, which is not enough to reach the bar from 26.8.

### What would change the answer

The endpoint network needs the block's own texels, not a latent it must learn to encode by
backpropagation through a shared MLP: either feed the block's 16 texels' grid features to the
endpoint head, or supervise the endpoints directly from the encoder's endpoint search (distillation)
and let the colour head learn the selector pattern. The diagnostic puts the whole quality cost in the
endpoints, so that is the one thing to change.
