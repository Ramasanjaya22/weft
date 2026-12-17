// FidelityFX SDK-style adapter surface for the rdna-latent neural texture decoder.
// Include with the FidelityFX SDK public headers on the include path:
//   -I <FidelityFX-SDK>/Kits/FidelityFX/api/include
// The kernel is ffx_rdna_latent_decode.hlsl (same maths as slice/decode.glsl).
#ifndef FFX_RDNA_LATENT_H
#define FFX_RDNA_LATENT_H

#include <stddef.h>
#include <stdint.h>
#include "ffx_api_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FfxRdnaLatentContext FfxRdnaLatentContext;

typedef struct FfxRdnaLatentDesc {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t outputs;
    uint32_t activation;
    const float* net;          // f32 weights/biases, layout written by `rdtx godot-export`
    size_t net_floats;
    const uint32_t* latents;   // BC1 blocks, two u32 per block
    size_t latent_words;
    const uint32_t* info;      // latent-mip table + output-mip table
    size_t info_words;
} FfxRdnaLatentDesc;

/// Create a decoder bound to a FidelityFX-style command list. Returns null on bad input.
FfxRdnaLatentContext* ffxRdnaLatentCreate(const FfxRdnaLatentDesc* desc);

void ffxRdnaLatentDestroy(FfxRdnaLatentContext* context);

/// Record the decode of `mip` into the three RGBA8 output images. `command_list` is the SDK's
/// FfxCommandList (VkCommandBuffer or ID3D12GraphicsCommandList wrapped by the backend); pass it
/// as `void*` here so this header stays portable outside the SDK build.
/// Returns 0 (FFX_OK) or a negative FfxErrorCode.
int32_t ffxRdnaLatentRecord(FfxRdnaLatentContext* context, uint32_t mip, void* command_list,
                            void* out_base, void* out_normal, void* out_arm);

#ifdef __cplusplus
}
#endif
#endif
