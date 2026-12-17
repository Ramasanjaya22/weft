# File formats

All fields are little-endian. Offsets are byte offsets from the start of the file.

## `.bc1` latent texture

Header 20 bytes, then BC1 (DXT1) payload, 8 bytes per 4x4 block, mip 0 first.

| offset | type | field | meaning |
|---:|---|---|---|
| 0 | u32 | `blocks_w` | block columns; width = `blocks_w * 4` |
| 4 | u32 | `blocks_h` | block rows; height = `blocks_h * 4` |
| 8 | u32 | `mip_count_field` | sample uses `max(1, field - 2)`; payload may hold more |
| 12 | f32 | `uv_offset_x` | added to u before sampling |
| 16 | f32 | `uv_offset_y` | added to v before sampling |
| 20 | bytes | payload | full BC1 mip chain, 8 bytes per block |

The parser derives the present mip levels by arithmetic (`file_len - 20 == sum(level
bytes)`), not from the header field. Shipped files: `tex0_0.bc1` / `tex1_0.bc1` are
11,184,844 bytes, 4096x4096, 11 declared mips, 13 present; `tex2_0.bc1` / `tex3_0.bc1` are
2,796,236 bytes, 2048x2048, 10 declared mips, 12 present.

BC1 block: 8 bytes = `c0` u16 (RGB565), `c1` u16 (RGB565), 32-bit little-endian index word
(16 x 2 bits). Decode uses bit-replicated 565 expansion, matching the shader.

## `.bc6` baseline

Header 12 bytes, then BC6H blocks, 16 bytes per 4x4 block, mip 0 first.

| offset | type | field |
|---:|---|---|
| 0 | u32 | `blocks_w` |
| 4 | u32 | `blocks_h` |
| 8 | u32 | `mip_count_field` |
| 12 | bytes | payload |

`tex0.bc6` is 22,369,644 bytes, 4096x4096, 10 declared levels, 12 present (down to 2x2;
the 1x1 level is absent). Decode delegates to `bcn-decode`.

## `.tex_bin` uncompressed reference

Header 32 bytes, then RGBA8 payload.

| offset | type | field | value in shipped files |
|---:|---|---|---|
| 0 | u32 | `width` | 4096 |
| 4 | u32 | `height` | 4096 |
| 8 | u32 | `depth` | 1 |
| 12 | u32 | `mip_count` | 13 |
| 16 | u32 | `format` | 9 = R8G8B8A8_UNorm |
| 20 | u32 | `texture_type` | 2 = Tex2D |
| 24 | u64 | `payload_bytes` | 89,478,484 for `tex0.tex_bin` |
| 32 | bytes | payload | RGBA8 mips, four bytes per texel |

Checked invariants: `32 + payload_bytes == file_len` and
`payload_bytes == 4 * sum(mip texels)`.

## `mlp_0.bin`

| offset | type | field | shipped value |
|---:|---|---|---|
| 0 | u32 | `nbMlp` | 3 |
| 4 | u32 | `finalChannelCount` | 13 |
| 8 | u32 | `finalBlockWidth` | 1 |
| 12 | per layer | dimensions + weights + bias | 3 layers |

Each layer: `width` u32 (outputs), `height` u32 (inputs), then
`width * height` f32 weights in input-major order (`w[input][output]`), then `width` f32
bias values. Layer dims in the shipped file: (64, 13), (64, 64), (13, 64). Total 23,640
bytes. Padding to 16 -> 64 -> 64 -> 16 is applied in memory, not on disk; `mlp-info` reports
checksum `0xb93e88faafd6c40f`.

## `.tsnc` Intel bundle (version 2)

Header fixed part 25 bytes, then four u64 latent offsets (32 bytes), so the header is 57
bytes for four latents.

| offset | type | field |
|---:|---|---|
| 0 | [u8;4] | magic `TSNC` |
| 4 | u8 | version = 2 |
| 5 | u64 | hash |
| 13 | u64 | `network_offset` (must equal 57) |
| 21 | u32 | `n_latents` (must be 4) |
| 25 | u64 x 4 | `latent_offsets[4]` |

Network chunk at `network_offset`:

| type | field |
|---|---|
| u32 | `n_layers` (must be 3) |
| u8 | `value_type` (1 = fp16; only fp16 is read) |
| u8 | `activation` (0 ReLU, 1 SiLU, 2 GELU) |
| per layer | u32 `width`, u32 `height`, u32 `weights`, u32 `bias`, then f16 weights and f16 bias |

Latent chunk at each `latent_offset`:

| type | field |
|---|---|
| u32 | `width` |
| u32 | `height` |
| u32 | `n_mips` |
| u32 | `shiftX` (ignored on read, written as 0) |
| u32 | `shiftY` (ignored on read, written as 0) |
| u8 | `format` (0 = BC1) |
| u8 | `sampler` |
| bytes | BC1 mip chain, 8 bytes per block, mip 0 first |

Chunks must be packed: each offset must equal the current byte position, and the file must
end exactly after the last latent. Intel's format document says BC1 format value is 1, but
the shipped fixture uses 0; the reader accepts 0 (`FORMAT_BC1`). See
[known-issues.md](../known-issues.md).

## `.weft` container (weft extension, not Intel's)

Formerly `.tsncx` with magic `TSNX` (rdna-latent); v1 readers accept both magics.

One file for a `.tsnc`, an optional direct normal plane and the sidecar facts. Reader and writer:
`crates/weft-core/src/tsnx.rs`; CLI: `weft container pack|info|unpack`. All integers are little endian.

| field | meaning |
|---|---|
| `"WEFT"` | magic (readers also accept the legacy `"TSNX"` magic; writers always write `"WEFT"`) |
| u16 | version, 1 |
| u16 | reserved, 0 |
| u32 | section count |
| sections | each: tag (4 bytes), u64 length, bytes |

Tags: `TSNC` (required, the `.tsnc` byte for byte), `NP03` (optional plane file), `CHAN` (UTF-8
channel names, comma separated), `DIMS` (UTF-8 `WIDTH HEIGHT` before padding). The reader skips
unknown tags and rejects a repeated tag, a length past the end, trailing bytes, another version or
a missing `TSNC`. Writing uses a fixed section order, so equal inputs give equal files. Intel's
decoder reads the `TSNC` section after extraction; it does not read `.weft`.

## `NP03` normal plane (weft extension, not Intel's)

Direct normal X and Y per texel, Z rebuilt as `sqrt(1 - x^2 - y^2)` and normalised. Written by
`weft normal-plane --method np03`.

| field | meaning |
|---|---|
| `"NP03"`, u32 width, u32 height, u8 levels | header; each next level is `ceil(size / 2)` down to 1x1 |
| per level: mask | `ceil(blocks / 8)` bytes, bit `b % 8` of byte `b / 8` set when block `b` is upgraded |
| per level: blocks | 4x4 blocks in raster order |

A plain block is 16 bytes: BC4 (3-bit) X then BC4 Y, 8 bytes each, decoded with the rgbcx palette
rules. An upgraded block is 20 bytes: X then Y, each two u8 endpoints and sixteen 4-bit indices,
value `(min * (15 - i) + max * i + 7) / 15`. Block `b` starts at `16 * b + 4 * (upgraded blocks
before b)` after the mask, so a reader needs only a popcount. Levels come from a 2x2 box filter of
unit normals, renormalised.

## `.ntc`

There is no `.ntc` container in weft. The latent-set input is four `.bc1` latent files plus
`mlp_0.bin`; the newer Intel bundle format is `.tsnc`.

## DDS cache (weft extension)

`weft dds-cache INPUT.weft OUT_DIR` decodes all mips on the GPU and writes ordinary DDS files
for engines: DX10 header, BC1_UNORM for base/arm (DXGI 71), BC5_UNORM for normal (DXGI 83, channels
X and Y; Z is reconstructed by the consumer), BC4_UNORM for displacement (DXGI 80). A
`NAME_map.dds.src` text file records the size and mip count. Not used by the decoder itself.

## Conformance vector v1

`conformance/vector.weft` is a deterministic 64x64, 9-channel, 4-mip preview bundle.
`conformance/expected.json` holds the SHA-256 of the CPU reference decode for mips 0..3 as f32
little-endian and as rounded u8. `weft conformance check conformance --gpu` verifies both hashes
and that the GPU decode is within 1e-3 of the CPU. `weft conformance gen --out DIR` regenerates
the vector; two runs give identical bytes.
