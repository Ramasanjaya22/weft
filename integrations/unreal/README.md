# Unreal Engine integration prototype (DDS cache + `.tsncx`)

## Why for Unreal

A 4K game material is huge, and the engine side needs BC textures in VRAM. The neural bundle is
the small **ship** file; `rdtx dds-cache` turns it into ordinary DDS BC textures for Unreal's
Texture2D importer with the full 13-level mip chain.

Measured on `brick_wall_001` 4096², 10 channels (RX 9060 XT, `slice/material.tsncx`):

| Artifact | Bytes |
|---|---:|
| `.tsncx` neural bundle (ship this) | 14,856,587 |
| DDS cache, 4 maps (base BC1, normal BC5, arm BC1, displacement BC4), 13 mips | 55,924,712 |
| same maps as RGBA8 mip chains (uncompressed) | 357,913,936 |
| DDS cache, the 3 maps used in the Godot slice (base/normal/arm) | 44,739,740 |
| those 3 maps as RGBA8 mip chains | 268,435,452 |
| Godot slice current VRAM (3 × 4096² RGBA8, no mips) | 201,326,592 |

So: ship 14.9 MB instead of 55.9 MB of BC DDS (3.8× smaller download); build the DDS cache on
install/import for native Unreal VRAM (44.7–55.9 MB vs 268–358 MB RGBA8 mips, 6× smaller).
`rdtx dds-cache` decoded all 13 mips on the GPU and encoded them in 5.36 s.

## Batch conversion (tested on Linux)

```sh
cargo build --release -p rdna-latent-cli
integrations/unreal/convert_library.sh /path/to/material_library /path/to/out low
# out/<material>/<material>.tsncx      ship file
# out/<material>/dds/<material>_{base,normal,arm,displacement}.dds
# out/library.tsv                      sizes for budgeting
```

Tested with `brick_wall_09` 2K at PREVIEW: `.tsncx` 3,715,467 B, DDS 13,981,672 B vs
89,478,480 B RGBA8 mips (6.4× smaller), 1.33 s.

## Unreal import steps

1. Import the four DDS files (DX10 header: BC1_UNORM base/arm, BC5_UNORM normal, BC4_UNORM
   displacement; 13 mips) into the Content Browser.
2. Texture settings: base `sRGB` + BC1; normal `Compression Settings = Normalmap` (BC5, X/Y; Unreal
   reconstructs Z), arm `Masks` (linear BC1); displacement linear BC4. For Unreal, rerun
   `rdtx dds-cache INPUT OUT --flip-normal-y`: the source and NP03 normals are OpenGL (+Y) and
   Unreal expects DirectX (-Y); the flag flips green before BC5 encoding and writes
   `<prefix>_settings.json` with the intended per-map settings.
3. Material: albedo = base, normal = normal, AO/Roughness/Metallic = arm.r/g/b.
4. Ship `.tsncx` in the game package and run `rdtx dds-cache --flip-normal-y` at install/first-run
   (or ship DDS directly if working-space budget is not an issue).
5. Batch import in the editor, two blind (uncompiled) prototypes since Unreal is not installed here:
   - C++ plugin `integrations/unreal/RdnaLatent/` (`RdnaLatent.uplugin` + commandlet
     `-run=RdnaLatent -Source=<dir> -Dest=/Game/RdnaLatent`): runs `rdtx dds-cache --flip-normal-y`,
     imports the DDS via `UAssetImportTask`, sets compression/sRGB by reflection and saves.
   - Python fallback `integrations/unreal/RdnaLatentImport.py`: imports existing DDS and applies
     settings from `<material>_settings.json`.

BC7 vs BC1 for base/arm (`bc7enc_rdo`, mip0, 4K, vs decoded reference):

| map | BC1 PSNR | BC7 PSNR | BC1 mip0 bytes | BC7 mip0 bytes |
|---|---:|---:|---:|---:|
| base (sRGB) | 43.72 dB | 51.01 dB | 11,184,972 | 16,777,364 |
| arm (linear) | 47.62 dB | 53.21 dB | 11,184,972 | 16,777,364 |

BC7 adds 5.6-7.3 dB for 1.5x the bytes; recommend BC7 for base (and optionally arm) when Unreal
VRAM allows, BC1 where it does not. The current `dds-cache` writes BC1/BC5; a BC7 cache is the next
step (Unreal encodes BC7 itself at import if you prefer).

Not verified here: Unreal Engine is not installed on this machine, so the editor import and the
material were not compiled/run. The converter, DDS files and byte counts were verified.

Optional FidelityFX: the DDS outputs are ordinary UE textures and can feed FSR/FidelityFX
upscaling passes directly. See `integrations/fidelityfx/`.
