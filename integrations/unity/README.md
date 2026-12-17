# Unity integration prototype

Unity is not installed on this machine, so nothing here was compiled or run inside Unity.

Two routes, both using the same MIT C ABI (`crates/weft-ffi`, `libweft_ffi.so`,
`weft.h`):

1. **Runtime P/Invoke** (`Weft.cs` here): call `weft_decode_mip(path, 0, ...)` per map, build
   `Texture2D` with `SetPixelData`, `Apply(updateMipmaps: true)`. Ship `.weft` (14.9 MB for the 4K
   brick test) and decode once at load. The C ABI returns interleaved f32 texels; map channels from
   `weft_channels(path, ...)`. Only the CPU reference decoder is exposed by the C ABI today; GPU
   decode on Unity is the same compute shader as `integrations/fidelityfx/ffx_weft_decode.hlsl`.
2. **Editor batch**: run `weft dds-cache` (see `integrations/unreal/README.md`) and import the DDS
   or convert to PNG via `weft decompress`; Unity does not need to know about the neural format at
   runtime.

Capacity on the 4K brick test: bundle 14,856,587 B; DDS BC cache 44,739,740 B (base/normal/arm,
13 mips) vs 268,435,452 B RGBA8 mips.
