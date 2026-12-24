# Studycase 2: virtual-texture page cache

**Fast enough on a quiet GPU. Not connected to Godot. Uses more VRAM than BC.**

`slice/material.weft`, 4K, 128x128 tiles with a 4-texel border, 128 MiB cache, 240 frames at
2560x1440 on an RX 9060 XT. Medians over 8 runs unless noted.

| gate | limit | measured | |
|---|---|---|---|
| Frame cost, mean | < 1 ms | 0.154 ms (one run hit 1.521) | PASS |
| Frame cost, p95, quiet GPU | < 1 ms | 0.508 ms; 18 of 22 gate runs under 1 ms | PASS |
| Frame cost, p95, GPU busy with another job | < 1 ms | 1.8–2.4 ms (3 runs per setting) | **FAIL** |
| Tile decode, GPU time | ≤ 0.1 ms | 0.016–0.017 ms | PASS |
| Tile vs CPU decoder | ≤ 1/255 | 1/255; seams 0/255 | PASS |
| DDS written to disk | none | none | PASS |
| Running inside Godot | | | **NOT DONE** |

- The busy-GPU failure is `vkQueueSubmit` (p95 1.2–4.1 ms), not the cache or the kernel.
- The 64-hidden reference network misses p95 even on a quiet GPU: 1.13–1.28 ms.
- The old path with CPU readback averaged 10.6 ms per frame.
- 914 decodes over 29,069 page requests, 96.5% hit rate.

## VRAM

| | MB |
|---|---:|
| Page cache 128 MiB + decode job | 145.8 |
| Page cache 64 MiB + decode job | 78.6 |
| Godot slice, decoded once to RGBA8 | 216.2 |
| BC1/BC5/BC4 chain | **55.9** |
| BC7/BC5/BC4 chain | 78.3 |

## Missing before an engine can use it

1. A decoder on Godot's own Vulkan device, through a GDExtension.
2. A sampleable atlas and a page table. The atlas is a storage buffer today.
3. A coarser mip to show while a page loads. Late pages are only counted.
4. Mips 1–12 and filtering across pages.
5. An 8-bit scalar path. GPUs without cooperative matrices cannot run this.

One camera path and one material were tested.

## Reproduce

```sh
cargo run --release -p weft-vk --example vt_page_cache -- --bundle slice/material.weft \
  --cache-mib 128 --atlas --frames 240 --width 2560 --height 1440 --px-per-texel 1.5 --verify
```

Data: `studycase-2-data/*.json`; GPU load and command per run in [runs.tsv](studycase-2-data/runs.tsv).
Full report: `git show 38c3d09:docs/perf/studycase-2-vt-godot.md`.
