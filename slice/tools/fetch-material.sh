#!/usr/bin/env bash
# Downloads the CC0 4K brick_wall_001 maps (Poly Haven) used by the slice: ~14 MB.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p assets
base=https://dl.polyhaven.org/file/ph-assets/Textures/jpg/4k/brick_wall_001
# map name on the server, local file suffix, md5
while read -r remote suffix md5; do
  file=assets/brick_wall_001_${suffix}_4k.jpg
  if [[ ! -f $file ]]; then
    curl -fsSL -A "weft-slice/1.0" "$base/brick_wall_001_${remote}_4k.jpg" -o "$file.part"
    mv "$file.part" "$file"
  fi
  echo "$md5  $file" | md5sum -c --quiet
done <<'EOF'
diffuse diffuse f7af74a75eb4e90556345061f480dcc6
nor_gl nor_gl 160685af8f872e458f46362982878182
arm arm bdb2d9bb7ef2263fe3685db575482dd0
displacement disp 2184e22d6aca54eee0131d2ff15e09e1
EOF
ls -lh assets
