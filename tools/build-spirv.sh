#!/usr/bin/env bash
# Regenerate the committed SPIR-V fallback. Run after editing a shader.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p crates/ntc-vk/spirv

build() { # <source> <output> [glslc defines]
  local src=$1 dst=$2
  shift 2
  glslc --target-env=vulkan1.3 -fshader-stage=compute "$@" \
    "crates/ntc-vk/shaders/$src.comp" -o "crates/ntc-vk/spirv/$dst.spv"
  echo "wrote crates/ntc-vk/spirv/$dst.spv"
}

for s in decode decode_coopmat decode_coopmat32 decode_coopmat32_wide tsnc_decode; do
  build "$s" "$s"
done
build tsnc_decode tsnc_decode_acc32 -DACC32
