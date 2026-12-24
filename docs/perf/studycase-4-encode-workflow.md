# Studycase 4: encode time

**Too slow for hot reload, fine for a build farm.** A 4K material at preset `low` takes 181.5 s;
the limit was 30–60 s.

bark_willow, wall time, single runs on a shared RX 9060 XT. "After" adds parallel loading and
GPU-side export compaction; the 4K output files are byte-identical.

| | before | after | base PSNR | normal p99 |
|---|---:|---:|---:|---:|
| 4K `preview` | 31.1 s | 9.8 s | 26.03 dB | 67.63 deg |
| 4K `low --iterations 1000` | 49.6 s | ~26 s | 30.60 dB | 46.33 deg |
| 4K `low` | 200.0 s | **181.5 s** | 32.07 dB | 39.69 deg |
| 2K `preview` | 8.8 s | | 26.83 dB | 66.42 deg |
| 2K `low --iterations 1000` | 29.8 s | 11.1 s | 29.99 dB | 46.11 deg |
| 2K `low` | 188.1 s | | 30.47 dB | 39.96 deg |
| 2K `medium` | 380.4 s | | 33.12 dB | 32.33 deg |

For comparison, four 4K maps take 22.9 s with bc7enc (mip 0 only) and 114.1 s with toktx UASTC,
both at much higher quality.

- Training costs 17–18 ms per iteration at 2K and 4K alike. A smaller texture does not train faster.
- Training is now nearly all of the time. Going faster needs a faster kernel or fewer iterations.
- While editing, keep the PNG or BC7 path. Run `weft import` for release builds.
- 500 materials at 4K `low` is roughly 25–28 GPU-hours.

`high`, `ultra` and `wide` were not run. Treat differences under 20% as noise.

## Reproduce

`tools/studycase4/timing_{2k,4k}.sh`, then `tools/studycase4/score_{2k,4k}.py`. Set `SC4_DIR` and
`SC4_CORPUS` to move them off `/tmp`. `weft import --profile` prints stage timings and writes no file.
Full report: `git show 38c3d09:docs/perf/studycase-4-encode-workflow.md`.
