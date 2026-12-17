#!/usr/bin/env bash
# Regenerate the committed SPIR-V fallback. Run after editing a shader.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p crates/weft-vk/spirv

build() { # <source.comp> <output.spv> [glslc defines]
  local src=$1 dst=$2
  shift 2
  glslc --target-env=vulkan1.3 -fshader-stage=compute "$@" \
    "crates/weft-vk/shaders/$src" -o "crates/weft-vk/spirv/$dst"
  echo "wrote crates/weft-vk/spirv/$dst"
}

# One list shared with build.rs, so the two cannot drift.
while read -r src dst defines; do
  [[ -z "$src" || "$src" == \#* ]] && continue
  # shellcheck disable=SC2086
  build "$src" "$dst" $defines
done < crates/weft-vk/shaders.list
