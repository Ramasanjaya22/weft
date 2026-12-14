#!/usr/bin/env bash
# Regenerate the committed SPIR-V fallback. Run after editing a shader.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p crates/ntc-vk/spirv
for s in decode decode_coopmat decode_coopmat32 decode_coopmat32_wide; do
  glslc --target-env=vulkan1.3 -fshader-stage=compute \
    "crates/ntc-vk/shaders/$s.comp" -o "crates/ntc-vk/spirv/$s.spv"
  echo "wrote crates/ntc-vk/spirv/$s.spv"
done
