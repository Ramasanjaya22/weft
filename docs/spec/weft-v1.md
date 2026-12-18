# weft specification, version 1 (2026-12-17)

Status: public specification, MIT, no royalties. Normative byte layouts for `.tsnc`, `NP03`,
`.weft` and the conformance vector are in
[docs/bible/reference/formats.md](../bible/reference/formats.md) and are part of this spec.
"Must" is a requirement for conformance; "should" is a recommendation.

## 1. Scope

1.1 `.tsnc`: neural texture bundle (four BC1 latent mips, fp16 network, 1-12 varying channels).
    Inherited from the TSNC version 2 layout; readers must accept format code 0 (and may accept 1).
1.2 `NP03`: optional direct normal plane, 3-bit BC4 blocks with the worst blocks upgraded to 4-bit
    linear blocks, full mip chain, Z rebuilt as `sqrt(1 - x^2 - y^2)` and normalised.
1.3 `.weft`: container holding a `.tsnc` (section `TSNC`), optional `NP03`, channel names (`CHAN`)
    and source dimensions (`DIMS`). Magic `WEFT`, little endian. Readers must also accept the legacy
    `.tsncx` magic `TSNX`; writers write `WEFT`.
1.4 Non-normative engine caches (not part of the wire format): `RLGK` (flat GPU cache used by the
    Godot slice) and DDS BC1/BC5/BC4/BC7 caches produced by `weft dds-cache`.
1.5 `WPKD`: opt-in lossless packed transport for `.weft` (and bare `.tsnc`), CLI `weft pack` /
    `weft unpack` (suggested extension `.weftp`). It wraps the original file with a segment table
    and split-stream BC1 btrans + zstd payloads, and carries the original file's SHA-256. It is
    not an engine wire format: engines and the normal readers read the file restored by `weft
    unpack`. Byte layout is in [docs/bible/reference/formats.md](../bible/reference/formats.md).

## 2. Versioning and compatibility

2.1 Container version is 1. A reader must reject another version; a writer must write version 1.
2.2 Readers must skip unknown `.weft` section tags, and must reject a duplicate tag, a section
    length past the end, trailing bytes, or a missing `TSNC` section.
2.3 `NP03` header is magic `NP03`, width, height, level count (u8); levels double-halve to 1x1.
2.4 Every parser must return an error, never panic or allocate without bound, on arbitrary bytes.
    `cargo test` includes a mutation test over the conformance vector and NP03.
2.5 Channel order: bundle outputs are named by `CHAN`; engines map by name (`base_r/g/b`,
    `normal_x/y/z`, `ao`, `roughness`, `metalness`, `displacement`). Unknown names must be ignored.
2.6 `WPKD` (packed form): unpack must restore the original bytes exactly or return an error; a
    SHA-256 mismatch, malformed or truncated segment table, unknown method/transform/codec, and
    lengths past the end must be rejected without panicking or allocating without bound. The
    packed form must not change how `.weft`, `.tsnc` or the conformance vector are read or written.

## 3. Normal convention

3.1 Source materials and NP03 carry OpenGL-convention normals (+Y up).
3.2 Engines that expect DirectX normals (Unreal, Unity on DX) must flip Y at import:
    `weft dds-cache --flip-normal-y` (or equivalently `y' = -y`) before BC5 encoding.

## 4. Conformance

4.1 Test vector v1: `conformance/vector.weft` (64x64, 9 channels, 4 mips, deterministic preview
    bundle) and `conformance/expected.json` (SHA-256 of CPU reference decode for mips 0..3 as f32
    little-endian and as rounded u8).
4.2 A conforming CPU decoder must reproduce the `expected.json` hashes exactly. A conforming GPU
    decoder must agree with the CPU decode within 1e-3 max absolute error on every mip.
4.3 The conformance suite is `weft conformance check conformance --gpu` (CPU hashes + GPU check),
    `cargo test --workspace` (parser and unit tests), and the GPU CI workflow
    `.github/workflows/gpu-slice.yml`. A pass on one GPU vendor does not certify another.
4.4 Conformance matrix (v1):

| platform / GPU | driver | CPU hashes | GPU <= 1e-3 | date |
|---|---|---|---|---|
| AMD Radeon RX 9060 XT (RDNA4) | Mesa RADV 26.3.1, Vulkan 1.4.363 | pass | pass (0.000000) | 2026-12-17 |
| Intel / NVIDIA / other Vulkan 1.3 | - | not run | not run | - |

## 5. Engine profiles

5.1 Unreal 5: ship `.weft`; build DDS caches with `--flip-normal-y` (BC1 base/arm, BC5 normal,
    BC4 displacement; BC7 recommended for base when VRAM allows). Unreal plugin prototype:
    `integrations/unreal/Weft` (commandlet) plus `WeftImport.py`.
5.2 Unity: runtime P/Invoke over `libweft_ffi` (`weft_decode_mip`) or DDS/PNG import;
    prototype in `integrations/unity/`.
5.3 Godot 4: GPU compute decode with `slice/decode.glsl` into `ImageTexture`; tested slice in `slice/`.
5.4 AMD FidelityFX: HLSL kernel `integrations/fidelityfx/ffx_weft_decode.hlsl` and adapter
    header; the SDK 2.4.0 backends are Windows-only and were not built here.

## 6. Known limits of v1

- No normative runtime streaming / virtual texture mapping yet.
- No KTX2 container; DDS cache is the engine interchange path.
- The opt-in `.weftp` packed form needs `weft unpack` before an engine or `.tsnc` reader can open
  it; no engine reads `WPKD` directly yet, and `weft pack` is not part of the default import path.
- Container name (`TSNX`/`.weft`) and plane name (`NP03`) are provisional until vendor review.
- Measured only on one GPU (RX 9060 XT, RADV, Linux).
