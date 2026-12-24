<h1 align="center">weft</h1>

<p align="center"><a href="video/weft-41s.mp4"><img src="video/weft-demo.webp" alt="weft demo, 41 seconds" width="720"></a></p>

Neural texture codec for PBR materials. A folder of maps goes in, one `.weft` file comes out.
Decode it on the GPU, or bake it to ordinary BC/DDS. Rust, Vulkan compute, MIT.

| 4K material | |
|---|---|
| PNG maps → `.weft` | 106.9 MB → 14.86 MB |
| Decode, 4096² × 16 channels | 6.36 ms |
| GPU vs CPU reference | 0.000928 max abs |
| Six materials vs BC1/BC5/BC4 mip chains, both zstd -19 | 3.2× smaller, [at lower quality](docs/perf/studycase-5-oodle-rdo.md) |
| Encode, preset `low` | 3–4 minutes |

One GPU measured: RX 9060 XT, Linux, RADV. [All numbers and commands](docs/bible/reference/numbers.md).

## Use

Needs Rust and Vulkan 1.3. Training needs GPU float atomics. Decoding is fastest with cooperative matrices; there is a scalar fallback.

```sh
cargo build --release -p weft-cli
W=target/release/weft

$W import --material my_material/ --out material.weft --preset low  # train and pack
$W pack material.weft -o material.weftp                             # smaller download, lossless
$W dds-cache material.weft out/ --flip-normal-y                     # BC DDS with mips, DirectX normals
$W conformance check conformance --gpu                              # check the decoder
```

Godot 4 demo: [`slice/`](slice/README.md), run `slice/tools/run-slice.sh`.

## When not to use it

- **Quality first.** Direct 4K BC1 beats weft by 4–9 dB on base colour. BC1/BC5/BC4 at 2K also wins most metrics at equal bytes.
- **Detailed normals.** They are the weakest channel. The optional [NP03 plane](docs/perf/studycase-3-normal-np03.md) fixes them for 23 MB per 4K material.
- **Hot reload.** Encoding belongs on a [build farm](docs/perf/studycase-4-encode-workflow.md).
- **Saving VRAM over BC.** The [page cache](docs/perf/studycase-2-vt-godot.md) beats RGBA8, not BC.

## Status

- **Works:** CLI, CPU and Vulkan decoders, C ABI, Godot 4.8 slice.
- **Prototype:** virtual-texture page cache, not connected to an engine.
- **Never run in an engine:** [Unreal, Unity and FidelityFX](integrations/) code.
- **Not tested:** Intel, NVIDIA, DX12, Metal.
- **Limits:** 4096 per side, padded to a square power of two; 1–12 varying channels; OpenGL +Y normals in.

[Format spec](docs/spec/weft-v1.md) · [Guide](docs/bible/README.md) · [Decisions, including failures](docs/bible/decisions.md) · [Known issues](docs/bible/known-issues.md)

The base bundle follows Intel's open TSNC sample. Not affiliated with AMD, Intel or Epic; trademarks belong to their owners.
