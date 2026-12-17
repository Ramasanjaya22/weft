#!/usr/bin/env bash
# Checks what can be built on Linux: the HLSL kernel compiles to SPIR-V with glslangValidator,
# and the adapter header compiles against the FidelityFX SDK public headers.
# Usage: FFX_SDK=/tmp/ffx-sdk integrations/fidelityfx/check.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
FFX_SDK=${FFX_SDK:?set FFX_SDK to the FidelityFX-SDK checkout}
glslangValidator -D -V -S comp -e main integrations/fidelityfx/ffx_rdna_latent_decode.hlsl -o /tmp/ffx_rdna_latent_decode.spv
printf '#include "ffx_rdna_latent.h"\nint main(){return 0;}\n' | \
  g++ -std=c++17 -x c++ - -fsyntax-only -I "$FFX_SDK/Kits/FidelityFX/api/include" -I integrations/fidelityfx
echo "FidelityFX prototype checks: OK (HLSL -> SPIR-V, header against public ffx_api_types.h)"
