# rdna-latent vs Intel's SDK: what this repo does that theirs cannot

Five claims. Each one is either a command you can run here or a link into the pinned upstream
source in `corpus/manifest.tsv`. Nothing below is a benchmark quoted from a paper.

Upstream reference: `github.com/intel/tsnc` at tag `v1.0.0` (2026-12-03), and the archived
`TextureSetNeuralCompressionSample`. Intel's SDK is the ground truth for the format; this repo
is the ground truth for what the format costs on an AMD card running Vulkan.

## 1. It runs on the hardware Intel does not target

Intel's SDK builds against Visual Studio 2022, the Windows 11 SDK and Shader Model 6.10.
That is a D3D12 target. This repo is Vulkan compute only: no D3D12 renderer, no DirectX
Cooperative Vectors, `VK_KHR_cooperative_matrix` in their place.

Check: `rdtx probe` prints the device, the extensions it found and the cooperative-matrix
property table on the machine in front of you. On this box it is a Radeon RX 9060 XT.

## 2. Its default accumulator is the accurate one, and that default is gated

Same fixture, same card, measured here:

| accumulator | max abs GPU vs CPU | cost per 2560x1440 plane |
|---|---|---|
| f16 | 0.005236 | 0.737 ms |
| **f32** | **0.000001** | 0.771 ms |

f32 buys 5236x smaller error for +0.034 ms (+4.6%). The bar this repo publishes is 1e-3, so the
f16 path is a speed reference, not the default.

Intel has a related open defect of their own: issue #1 in their tracker reports
`tsncFloat32ToFloat16` truncating the mantissa despite a round-to-nearest comment, and losing
subnormals (1.000732421875 becomes `0x3c00` instead of `0x3c01`). Their conversion is not the
guard this repo's bar assumes.

Check: `tools/check-tsnc-accuracy.sh` fails if f32 ever crosses 1e-3, or if f32 stops beating
f16 by at least 100x.

## 3. It measures Intel's own bundles, on AMD

`rdtx tsnc-bench` opens a shipped `.tsnc` bundle and reports sample-time GPU milliseconds,
resident VRAM, and the accuracy table above. That is a run Intel's Windows-only tooling cannot
produce for this hardware, and their README already records a quality regression when training
on AMD.

Check: `tools/fetch-tsnc.sh && rdtx tsnc-bench --file data/tsnc/test1.tsnc`.

## 4. It ships the negative results, not just the wins

The encoder direction was built, measured and closed: the fine-tuned latent set reached
38.018 dB but lost normals to plain BC5 (p99 10.68 deg against 5.83 deg). The lossless coder is
exact and still 33.6% bigger than `zstd -19`. Both live in `docs/bible/decisions.md` with the
numbers that killed them.

What the corpus adds for a future attempt: Intel's compression API has four presets —
`PREVIEW`, `LOW`, `MEDIUM`, `HIGH` — so "write an encoder" is no longer a direction without a
shape. Whether to reopen it is an owner decision, and no experiment settles it.

## 5. Every claim here is re-derivable

- `corpus/manifest.tsv` pins each upstream document by URL and sha256, taken through Firecrawl
  Local with `engine=local-fetch` and zero credits. Re-scraping a page reproduces the same hash.
- `corpus/questions.tsv` holds 22 questions written before the crawl; `corpus/eval2.sh` scores
  retrieval over them (17/22 hit@1, 20/22 hit@3 on per-page documents).
- `docs/bible/reference/numbers.md` holds every measured number with its command and commit.
- `tools/check-docs.sh` fails on a stale CLI reference, a dead link, an unlinked number, or a
  bare "NTC" used for our own output.

## Where Intel is still ahead

The encoder exists there and not here. Their SDK covers the compress side end to end —
contexts, presets, mip generation, prefiltering — while this repo decodes what their encoder
produces. Saying otherwise would be the kind of claim this document exists to avoid.
