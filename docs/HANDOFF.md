# Handoff (2026-12-16)

> **Update 2026-12-17 (slice):** Godot 4 vertical slice works: `rdtx import` -> one `.tsncx`
> -> `rdtx godot-export` -> `slice/` compute decode to textures on a lit moving camera. Measured
> in `slice/out/metrics.json` and rows `N-slice-*`. Open: GDExtension/plugins, other backends,
> 4K quality at higher presets. See `docs/bible/decisions.md`.

> **Update 2026-12-17 (v0.2.0):** the TSNC kernel can fetch the NP03 normal in the same dispatch
> (`TsncGpu::set_normal_plane`, `rdtx tsnc-bench --normal-plane`), bit-identical to the separate
> pass, +17% GPU time on the plane view. Open: container/name for plane + bundle, packed output for
> the fused path. Rows `N-np03-fused*` in `reference/numbers.md`.

> **Update 2026-12-17 (NP03):** the extended bundle now has a full mip chain with adaptive 3-bit/4-bit
> blocks (`rdtx normal-plane --method np03`), a Vulkan decode shader verified against the CPU
> reference, and a six-material run (`tools/np03-eval.sh`): 5 of 6 materials beat the BC5 layout
> at fewer bytes; green_metal_rust loses PSNR. Open: single container/name, fusing the plane decode
> into the TSNC dispatch, default-vs-opt-in. See `docs/bible/decisions.md` and rows `N-np03-*`.

> **Update 2026-12-17 (PR #25, #26, #28):** the baseline `.tsnc` normal p99 still loses to BC5,
> but the opt-in extended bundle with a direct 4-bit-index normal plane beats the BC5 p99 floor
> on all six materials (brick 5.50 vs 5.83 deg) and beats the BC5 layout on brick on PSNR, p99
> and FLIP (8,958,220 B vs 9,087,752 B). Encoder is deterministic, accepts 1-12 varying channels
> and rectangular/non-power-of-two inputs, and has ULTRA/WIDE presets. Prototype plane is
> mip0-only; full mip chain and adaptive upgrades remain. Details: `docs/bible/decisions.md`,
> `reference/numbers.md` rows `N-ext-*`.

The state of rdna-latent after the encoder (route A) work, written for whoever picks it up next.
Read this first, then `docs/bible/decisions.md` (the last six entries) and the lab READMEs it
points to.

## What the repo is today

- **Product (`crates/`)**: a Rust + Vulkan decoder for Intel's texture-set neural compression
  (`.tsnc`), tuned for AMD RDNA. The identity is "decoder": it encodes nothing. New since the
  last handoff: `rdtx rd`, which scores any `.tsnc` against BC on a corpus material and prints
  BD-rates.
- **Lab (`lab/`)**: route A, an end-to-end encoder that hosts Intel's own training kernels
  (HLSL -> SPIR-V via dxc) with our Rust/Vulkan host. It never ships, and nothing in `crates/`
  depends on it or on dxc.

## What was measured

| result | where |
|---|---|
| Intel's three training kernels run on RADV, each checked against an oracle that is not Intel's code | `lab/spv-dispatch/README.md`, stages 1-3 |
| Adam: Intel's `lerp` moments cancel about ten bits on RDNA4; a paper-form shim fixes it | stage 2 |
| Gradient store: waterfall replaced Intel's NVIDIA-only `WaveMatch` path | stage 3 |
| Four presets trained end to end, scored, BD-rate against two BC curves | stage 4; `docs/bible/reference/numbers.md` rows `N-rd-*`, `N-rd2-*` |
| Verdict: TSNC wins PSNR clearly on both materials. Normal p99 ties BC5 on brick and loses on metal, so the identity stays "decoder" | `docs/bible/decisions.md` |
| RDNA4 tuning: training 3.1x faster (HIGH 810 -> 261 s) | stage 5; `lab/RDNA4-LEDGER.md` |

Headline numbers, brick_wall_09 2K: HIGH 37.912 dB / 11.01 deg at 6,994,363 B. BD-rate against
BC1/BC4: -61.9% (PSNR), -70.3% (p99). Against the BC5 layout: -44.1% (PSNR), p99 a tie.
On metal_plate_02 normals lose (+221.9% against the BC5 layout).

## Open items, in the order I would take them

1. **DONE.** GPU made the desktop lag during GPU tests and training. Cause: both the lab host
   (`lab/spv-dispatch/src/gpu.rs`) and the product (`crates/rdna-latent-vk/src/info.rs:114`)
   picked queue family 0, the graphics queue the compositor uses; the trainer also submitted
   100 iterations (2.6-8 s) per command buffer. Fixed in `lab/spv-dispatch/src/gpu.rs`: prefer
   a compute-only family (falls back to any compute family if none exists), request LOW
   priority through `VK_KHR_global_priority` when the driver supports it (silent no-op
   otherwise), and cut `CHUNK` in `lab/spv-dispatch/src/train.rs` from 100 to 5. Verified: one
   PREVIEW run (100 iterations, 2.5 s GPU time) on `brick_wall_09` with the owner watching the
   desktop, no lag. The duty-cycle knob was not needed and was not added. The product crate
   (`rdna-latent-vk/src/info.rs:114`) still picks family 0; that is a separate, unchanged
   decision since it affects the shipped decoder's measured benchmark numbers.
2. **DONE.** Is the new `backward` default neutral on normals? Three runs per arm on metal
   LOW (`rdtx rd`, `bw_orig_low.spv` built from `tsnc_optimizer.hlsl` without the hybrid/LDS
   defines, at d16/o12/relu): new kernel p99 {20.03, 19.01, 20.24} deg, mean 19.76, spread
   1.23; old kernel p99 {18.21, 20.10, 20.29} deg, mean 19.53, spread 2.08. The within-arm
   spread (1.2-2.1 deg) is larger than the between-arm mean gap (0.23 deg): the earlier
   +0.6..1.0 deg reading from 2 runs was noise, not a regression. PSNR matched within 0.1 dB
   in both arms (37.04-37.28 dB). Decision: keep the new `backward` as the lab default.
   Unscored leftover bundles from the stopped runs: `/tmp/rd/high_base3.tsnc` and
   `/tmp/rd/high_win3.tsnc`.
3. **DONE (2026-12-17).** The normal-p99 gap was the loss scale: Intel's per-channel rescale
   (`inverseColorTransform` = channel std) starved low-variance normal channels. `normal_*` now
   keep the standardised scale. Full four-preset sweep on both materials: TSNC beats the BC5
   layout on PSNR and normal p99 on brick and metal (`docs/bible/decisions.md`, rows `N-aw-*`,
   `N-aw2-*`). Cost: HIGH pooled PSNR drops (brick 37.9 -> 35.7 dB, metal 40.4 -> 35.9 dB).
   The encoder now ships as `crates/rdna-latent-encode` with `rdtx compress` / `rdtx decompress`.
4. **VGPR spills in `backward`: measured, no cheap lever.** 256 VGPRs, 547 scratch loads and 515
   stores; dxc flags, wave64 and a recompute shim changed nothing (`lab/RDNA4-LEDGER.md` row 7).
   Next step is structural: split backward into two dispatches, after attributing spills per block.
5. **Decoder wave32: refuted.** 2.3-3.6x slower than wave64 (`lab/RDNA4-LEDGER.md` row 8). Closed.

Update after a held-out check on four more materials (rule fixed before training, in
`docs/bible/decisions.md`): the normal fix still loses normal p99 to the BC5 layout on all four,
and FLIP on a lit render prefers Intel's scale on all four. The default is back to Intel's
recipe; the fix is opt-in (`prefer_normals`). Normal p99 against BC5 for the baseline `.tsnc` stayed open here; superseded 2026-12-17 by the extended normal-plane prototype (see the update at the top).

Next, in order: (a) MEDIUM and repeat runs on the held-out set, to firm up the 2-point curves;
(b) a normal representation change rather than a loss weight (for example normals in their own
full-resolution latent), judged on all six materials; (c) backward split for speed.

## Decisions waiting on the owner

- ~~Keep the new `backward` as the lab default now, or after item 2?~~ Settled: item 2 found it
  neutral (see above), so yes, now.
- Are non-deterministic gradients acceptable? No deterministic variant has been measured.
- ~~Which comes first, the lag fix (item 1) or the normals gap (item 3)?~~ Settled: items 1 and 2
  are done, so item 3 (the normal-p99 gap) is next.

## How to reproduce

```sh
tools/fetch-bench-data.sh                          # corpus (brick_wall_09, metal_plate_02 used)
lab/spv-dispatch/run.sh /tmp/route-a               # stages 1-3, about 50 s of GPU
lab/spv-dispatch/rd.sh /tmp/rd brick_wall_09       # 4 presets + rdtx rd, about 12 min now
./target/release/rdtx rd --tsnc NAME=FILE --channels "$(cat FILE.channels)"   # score any bundle
```

All GPU and build commands go through
`/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh` (`--gpu` for GPU), one GPU job at
a time. No Python anywhere: bash, jq, Rust.

## Environment and things that live outside git

- dxc 1.10.2611 at `~/.local/share/dxc-1.10.2611/bin/dxc`, outside `PATH`. Lab only; `run.sh`
  installs it if missing.
- Intel's sources are fetched at test time (`lab/dxc-oracle/run.sh`, pinned `36d994ae`) and are
  never vendored.
- The research corpus cache is `~/.cache/rdna-corpus`. Only manifests and scripts are in `corpus/`.
- Local branches not on the remote:
  - `Ramasanjaya22/re-encoder` (`cd7f261`): the worker's CPU trainer, superseded. Its map is
    merged as `docs/ENCODER-RE.md`, with corrections.
  - 14 unmerged remote `ntc-*` branches were kept on purpose; deleting them loses commits.
- `/tmp` holds the trained bundles (`/tmp/rd*`) and is not durable.

## State of this commit

- Last full `cargo test --workspace` (71 passed) ran before the stage 5 edits. After them, only
  CPU-side checks ran: the lab crate build, its unit tests and `tools/check-docs.sh`. GPU tests
  were skipped on purpose because of item 1.
- `lab/` changes since `1b51f49`:
  - timestamps and `--profile`;
  - `--wave`, with wave32 as the default for `backward`;
  - `--backward` to override the kernel file;
  - the backward variant shim;
  - `run.sh` building the new default;
  - an oracle switch, `SPV_WAVE`.
