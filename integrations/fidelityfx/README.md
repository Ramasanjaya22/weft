# AMD FidelityFX integration prototype (SDK 2.4.0 "Redstone", MIT)

What is here:

- `ffx_rdna_latent_decode.hlsl` — the rdna-latent decode kernel ported to HLSL for the FidelityFX
  SDK pipeline model (same maths as `slice/decode.glsl`: nearest BC1 latent sampling, 12 -> D -> D ->
  outputs network, three RGBA8 outputs). Compiles to SPIR-V with `glslangValidator -D -V`.
- `ffx_rdna_latent.h` — portable effect adapter surface (`FfxRdnaLatentDesc`, context
  create/destroy, record decode into a command list with three RGBA8 outputs; command list and
  resources travel as `void*` so the header compiles outside the SDK build). Compiles against the
  SDK public `ffx_api_types.h`.
- `check.sh` — runs both checks on Linux.

## What was verified here (Linux, RX 9060 XT)

- `integrations/fidelityfx/check.sh`: HLSL -> SPIR-V OK; header syntax check against
  `Kits/FidelityFX/api/include/ffx_api_types.h` OK.
- The equivalent GLSL kernel is the one measured in the Godot slice (`slice/README.md`): GPU
  decode matches the CPU reference to 98–102 dB.

## What is not built here, and why

The FidelityFX SDK 2.4.0 shipped backends are Windows-targeted: `Kits/FidelityFX/backend/vk/ffx_vk.cpp`
includes `<windows.h>` and `<codecvt>`, and the internal `ffx_interface.h` uses
`__declspec(dllexport)` in `ffx_api.h`. On this Linux machine the SDK's `ffx_api` library and
`ffxGetInterfaceVK` cannot be compiled without a Windows port.

## How to finish the integration on Windows (DX12 or Vulkan)

1. Add the two files to a FidelityFX SDK fork (`Kits/FidelityFX/decoder/rdna_latent/`), register an
   effect id in `ffx_api` (or call the adapter directly from the app).
2. Compile `ffx_rdna_latent_decode.hlsl` with DXC for DX12 (`CSMain`, root signature from
   `FfxPipelineDescription`: root constants = `Params`, SRVs t0..t2, UAVs u0..u2) and with
   `glslangValidator -D -V` for the Vulkan backend; fill `FfxShaderBlob` and call
   `backendInterface.fpCreatePipeline`.
3. Upload the `RLGK` buffers as Ffx resources (`fpCreateResource`), dispatch through
   `FfxComputeJobDescription` (`fpScheduleGpuJob` + `fpExecuteGpuJobs`).
4. Output textures (BC1/BC5 DDS from `rdtx dds-cache`, or the three RGBA8 targets) feed the rest
   of the FidelityFX graph (FSR upscaling, frame generation) like any other material textures.

Neutral, MIT, no royalties. "FidelityFX" and "AMD" are trademarks of Advanced Micro Devices, Inc.;
no affiliation or endorsement is implied.
