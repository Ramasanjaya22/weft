#!/usr/bin/env bash
# Downloads the CC0 4K brick_wall_001 maps (Poly Haven) used by the slice: ~14 MB.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p assets
base=https://dl.polyhaven.org/file/ph-assets/Textures/jpg/4k/brick_wall_001
for pair in \
  diffuse:brick_wall_001_diffuse_4k.jpg \
  nor_gl:brick_wall_001_nor_gl_4k.jpg \
  arm:brick_wall_001_arm_4k.jpg \
  disp:brick_wall_001_disp_4k.jpg; do
  map=${pair%%:*}; file=${pair#*:}
  [[ -f assets/$file ]] || curl -fsSL -A "ntc-rs-slice/1.0" "$base/$file" -o "assets/$file"
done
ls -lh assets
