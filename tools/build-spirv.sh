#!/usr/bin/env bash
# Regenerate the committed SPIR-V fallback. Run after editing a shader.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p crates/latent-texture-vk/spirv

build() { # <source.comp> <output.spv> [glslc defines]
  local src=$1 dst=$2
  shift 2
  glslc --target-env=vulkan1.3 -fshader-stage=compute "$@" \
    "crates/latent-texture-vk/shaders/$src" -o "crates/latent-texture-vk/spirv/$dst"
  echo "wrote crates/latent-texture-vk/spirv/$dst"
}

# One list shared with build.rs, so the two cannot drift.
while read -r src dst defines; do
  [[ -z "$src" || "$src" == \#* ]] && continue
  # shellcheck disable=SC2086
  build "$src" "$dst" $defines
done < crates/latent-texture-vk/shaders.list
