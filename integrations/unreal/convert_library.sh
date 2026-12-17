#!/usr/bin/env bash
# Batch import a texture library for Unreal: every material folder -> one .tsncx (small ship file)
# and a BC DDS cache (base BC1, normal BC5, arm BC1, displacement BC4) with all mips.
# Usage: integrations/unreal/convert_library.sh LIBRARY_DIR OUT_DIR [PRESET]
# Material folder = <name>/<name>_{diffuse|nor_gl|arm|disp}_<res>.{jpg,png}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RDTX=${RDTX:-./target/release/rdtx}
LIB=${1:?library dir with one folder per material}
OUT=${2:?output dir}
PRESET=${3:-low}
[[ -x $RDTX ]] || { echo "build rdtx first: cargo build --release -p rdna-latent-cli" >&2; exit 1; }
mkdir -p "$OUT"
MAN="$OUT/library.tsv"
printf 'material\ttsncx_bytes\tdds_bytes\n' > "$MAN"
for dir in "$LIB"/*/; do
  [[ -d $dir ]] || continue
  name=$(basename "$dir")
  if ! ls "$dir"/*_diff* "$dir"/*_nor* "$dir"/*_arm* >/dev/null 2>&1; then
    echo "skip $name: no diff/nor/arm maps" >&2
    continue
  fi
  echo "== $name"
  "$RDTX" import --material "$dir" --out "$OUT/$name/$name.tsncx" --preset "$PRESET" | tail -1
  "$RDTX" dds-cache "$OUT/$name/$name.tsncx" "$OUT/$name/dds" --prefix "$name" | tail -1
  t=$(stat -c %s "$OUT/$name/$name.tsncx")
  d=$(cat "$OUT/$name/dds"/*.dds | wc -c)
  printf '%s\t%s\t%s\n' "$name" "$t" "$d" >> "$MAN"
done
echo "manifest: $MAN"
