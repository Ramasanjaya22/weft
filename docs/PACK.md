# Packed `.weft`: `weft pack` / `weft unpack`

`weft pack` is an opt-in lossless transport layer for `.weft` containers (and bare `.tsnc`
bundles). It does not change the `.weft` / `.tsnc` format, readers, writers, the conformance
vector or default behavior: a packed file has its own `WPKD` magic and `weft unpack` writes the
original bytes back, verified with SHA-256. The byte layout is in
[formats.md](bible/reference/formats.md#wpkd-packed-weft--tsnc-weft-extension-opt-in) and the
normative rules are in [weft-v1.md](spec/weft-v1.md).

## Command

```sh
# Pack: .weft or .tsnc -> .weftp (default --out replaces the extension with .weftp)
target/release/weft pack material.weft --out material.weftp --level 19 --verbose

# Unpack: restores the exact original file and checks the stored SHA-256
target/release/weft unpack material.weftp --out material.weft

# The restored file is ordinary .weft: existing tooling reads it unchanged
target/release/weft container info material.weft
```

`--level` is the zstd level for every stream (1-22, default 19). `--verbose` prints one line per
segment. A stream is stored raw whenever zstd does not shrink it. Pack then unpack is byte-exact;
`weft pack` refuses input the normal parsers reject and `weft unpack` rejects malformed,
truncated or corrupted packed files without panicking or allocating without bound.

## How it packs

`.weft` lays out the TSNC header and network, then four BC1 latent payloads (one contiguous
payload per latent, all mips) with the latent chunk headers between them. `weft pack` splits
the original file into segments that tile it exactly:

- **meta** segments (container header, TSNC header, fp16 network, latent chunk headers, sidecar
  sections) are compressed as one zstd frame each;
- **btrans** segments (each BC1 latent payload) are split into five byte-transposed streams,
  `[c0_lo | c0_hi | c1_lo | c1_hi | indices]` per BC1 block, and each stream is compressed with
  zstd on its own.

Transposing the RGB565 endpoint bytes out of each block's 8-byte stride is what unlocks the
gain: plain zstd cannot see the endpoint channel structure across the interleaved 32-bit index
words, the split streams can. The same transform is the one measured in
`crates/weft-cli/examples/tsnc_planar_bench.rs`.

## Measured

Hardware: CPU only (no GPU involved). `weft` built with `cargo build --release -p weft-cli`
from this tree (base `93827b3` plus the pack layer), 2026-12-18. zstd 1.5.7 CLI (`zstd -19`),
Oodle library `liboo2corelinux64.so.9` via `/tmp/oodle-bench/oodlebench kraken 9`.
Raw `.weft` are the six 4K files in `/tmp/bench_corpus_4k/*/*.weft` (pre-RDO baseline latents);
the six `/tmp/rdo_sweep4/*_d4.tsnc` are 2K RDO-drop-4 bundles (their RGB565 endpoints have the
low two bits cleared, which is why btrans gains much more there).

| material | raw bytes | packed bytes | saved vs raw | `zstd -19` bytes | Oodle Kraken 9 bytes | packed vs `zstd -19` | packed vs Oodle |
|---|---:|---:|---:|---:|---:|---:|---:|
| **4K `.weft` (baseline, pre-RDO)** ||||||||
| bark_willow.weft | 14,856,475 | 13,674,929 | 8.0% | 14,226,713 | 14,224,971 | 3.9% smaller | 3.9% smaller |
| cobblestone_floor_08.weft | 14,856,475 | 13,838,165 | 6.9% | 14,368,898 | 14,385,245 | 3.7% smaller | 3.8% smaller |
| corrugated_iron.weft | 14,856,482 | 13,887,082 | 6.5% | 14,360,797 | 14,396,177 | 3.3% smaller | 3.5% smaller |
| fabric_pattern_07.weft | 14,856,462 | 13,568,064 | 8.7% | 14,177,703 | 14,169,232 | 4.3% smaller | 4.2% smaller |
| green_metal_rust.weft | 14,856,475 | 13,704,227 | 7.8% | 14,393,516 | 14,426,911 | 4.8% smaller | 5.0% smaller |
| metal_plate_02.weft | 14,856,587 | 13,256,976 | 10.8% | 14,145,360 | 14,112,990 | 6.3% smaller | 6.1% smaller |
| **4K `.weft` total** | **89,138,956** | **81,929,443** | **8.09%** | **85,672,987** | **85,715,526** | **4.37% smaller** | **4.42% smaller** |
| **RDO drop-4 `.tsnc` (2K)** ||||||||
| aerial_rocks_02_d4.tsnc | 3,715,225 | 2,780,507 | 25.2% | 3,263,268 | 2,959,697 | 14.8% smaller | 6.1% smaller |
| blue_painted_planks_d4.tsnc | 3,715,225 | 2,348,286 | 36.8% | 2,801,694 | 2,582,779 | 16.2% smaller | 9.1% smaller |
| brick_wall_09_d4.tsnc | 3,715,225 | 2,779,556 | 25.2% | 3,265,765 | 2,945,435 | 14.9% smaller | 5.6% smaller |
| brushed_concrete_d4.tsnc | 3,715,225 | 2,615,335 | 29.6% | 3,034,338 | 2,777,987 | 13.8% smaller | 5.9% smaller |
| green_metal_rust_d4.tsnc | 3,715,225 | 2,801,486 | 24.6% | 3,276,207 | 3,030,269 | 14.5% smaller | 7.5% smaller |
| metal_plate_02_d4.tsnc | 3,715,225 | 2,689,628 | 27.6% | 3,177,860 | 2,852,889 | 15.4% smaller | 5.7% smaller |
| **RDO drop-4 total** | **22,291,350** | **16,014,798** | **28.16%** | **18,819,132** | **17,149,056** | **14.90% smaller** | **6.61% smaller** |
| **all 12 files** | **111,430,306** | **97,944,241** | **12.10%** | **104,492,119** | **102,864,582** | **6.27% smaller** | **4.78% smaller** |

Round-trip: every packed file was unpacked and compared byte for byte with `cmp` against its
source: 12/12 identical, SHA-256 verified by `weft unpack` on every one.

Pack wall time (sum over the six files): 4K `.weft` 12.92 s vs `zstd -19` CLI 19.10 s vs Oodle
Kraken 9 30.10 s; RDO drop-4 `.tsnc` 3.99 s vs `zstd -19` 4.60 s vs Oodle 13.87 s.
`weft unpack` is the zstd decode plus SHA-256, about 0.06 s for a 4K `.weft`.

Segments on a 4K `.weft`: 9 segments (5 meta, 4 btrans). Per-latent savings for `bark_willow`
(`weft pack --verbose`): latent 0 7.2% (11,184,824 -> 10,375,955 B), latent 1 10.3%, latent 2
9.7%, latent 3 9.5%.

### Reproduce

```sh
cargo build --release -p weft-cli
mkdir -p /tmp/pack-bench
for f in /tmp/bench_corpus_4k/*/*.weft /tmp/rdo_sweep4/*_d4.tsnc; do
  name=$(basename "$f")
  target/release/weft pack "$f" --out "/tmp/pack-bench/$name.weftp" --level 19 --verbose
  target/release/weft unpack "/tmp/pack-bench/$name.weftp" --out "/tmp/pack-bench/$name.restored"
  cmp "$f" "/tmp/pack-bench/$name.restored" && echo "round-trip OK: $name"
  rm -f "/tmp/pack-bench/$name.restored"
  zstd -19 -q -c "$f" | wc -c
  LD_LIBRARY_PATH=/home/rama/.local/lib /tmp/oodle-bench/oodlebench kraken 9 "$f"
done
```

## Limits

- The packed form is a transport/file-size layer, not a sample-time format: unpack before an
  engine or the normal `.weft` / `.tsnc` readers (including `weft dds-cache`, `weft import`
  consumers and the Godot slice) can open the file.
- Only the BC1 latent payloads are transformed; the fp16 network and sidecars are only zstd
  compressed. An NP03 plane, when present, is part of a meta segment and is zstd compressed as
  a whole (its 3/4-bit block structure is not split).
- A packed file and any segment raw length are capped at 1 GiB; `WPKD` v1 allows at most 1024
  segments. Method 1 only (btrans + zstd); the header reserves a method byte for future methods.
- `weft pack` is CPU-only and single-threaded per stream. `--level 19` is the default for size;
  lower levels trade bytes for time (the level is not stored in the file, any zstd decoder reads
  every level).
