# RdnaLatent Unreal Editor plugin (blind prototype)

Not compiled or run inside Unreal: Unreal Engine is not installed on the build machine. The code
follows UE5 C++ conventions and is provided so the importer can be built where UE exists.

## Install and build

1. Copy `RdnaLatent/` to `<Project>/Plugins/RdnaLatent/` (or `Engine/Plugins/RdnaLatent/`).
2. Regenerate project files and build the Editor target (VS/Rider or
   `UnrealBuildTool <Project>Editor Win64 Development`).
3. Enable the plugin (Editor Scripting Utilities dependency is declared automatically).

## Use

```text
UnrealEditor-Cmd.exe MyProject.uproject -run=RdnaLatent -Source=D:/rdna-out -Dest=/Game/RdnaLatent -Rdtx=C:/tools/rdtx.exe
```

- `-Source` is a folder with `rdtx import` outputs (`*.tsncx`); `-Dest` is the content path.
- `-Rdtx` or env `RDNA_LATENT_RDTX` points at the `rdtx` binary (build with
  `cargo build --release -p rdna-latent-cli`; on Windows `target/release/rdtx.exe`).
- For every bundle the commandlet runs
  `rdtx dds-cache <bundle> <Intermediate>/RdnaLatent/<name>/dds --prefix <name> --flip-normal-y`,
  imports the BC1/BC5/BC4 DDS files as `Texture2D` via `UAssetImportTask`, then sets by reflection:
  `SRGB=false/true`, `CompressionSettings=TC_Normalmap` (normal), `TC_Masks` (arm),
  `TC_Grayscale` (displacement), and saves the assets.

## Verified vs unverified

- Verified on Linux without UE: the `rdtx dds-cache --flip-normal-y` step, DDS files, sizes and
  the settings JSON (`integrations/unreal/README.md`).
- Not verified: UE plugin build, `UAssetImportTask` import path, reflection property names across
  UE 5.4-5.7, cook/DDC behaviour. Fallback if the C++ plugin fails to build:
  `integrations/unreal/RdnaLatentImport.py` (editor Python) does the same import through the
  Python API.

MIT, no royalties. "Unreal" is a trademark of Epic Games; no affiliation is implied.
