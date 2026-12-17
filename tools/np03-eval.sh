#!/usr/bin/env bash
# Reproduce the NP03 extended-bundle evaluation (opt-in direct normal plane, full mip chain).
# For each material: train a LOW base without normals (skipped if BUNDLES/<m>_low_nn.tsnc exists),
# encode the NP03 plane twice (bit-identity check), verify GPU decode against the CPU reference,
# pack base + plane into one .tsncx, check pack/unpack round trip, and score the .tsncx against
# BC5-layout points at about the same bytes with `rdtx rd --flip`.
# Usage: tools/np03-eval.sh [BUNDLES_DIR] [FRAC] [material ...]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
BUNDLES=${1:-/tmp/np03}; FRAC=${2:-0.10}; shift 2 || true
MATS=${*:-"brick_wall_09 metal_plate_02 aerial_rocks_02 blue_painted_planks brushed_concrete green_metal_rust"}
CAP=${CAP:-/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh}
RDTX=./target/release/rdtx
BC5=${BC5:-2048:1024,2048:1088,2048:1152,2048:1288}
mkdir -p "$BUNDLES"
for m in $MATS; do
  base="$BUNDLES/${m}_low_nn.tsnc"
  [[ -f $base ]] || $CAP --gpu $RDTX compress --material "data/corpus/polyhaven/$m" --preset low \
      --no-normals --out "$base" > "$BUNDLES/${m}_low_nn.log" 2>&1
  $RDTX normal-plane --material "$m" --method np03 --upgrade-frac "$FRAC" --out "$BUNDLES/$m.a.np" | grep "np03 frac"
  $RDTX normal-plane --material "$m" --method np03 --upgrade-frac "$FRAC" --out "$BUNDLES/$m.b.np" > /dev/null
  cmp "$BUNDLES/$m.a.np" "$BUNDLES/$m.b.np" && echo "$m: two encodes bit-identical ($(sha256sum "$BUNDLES/$m.a.np" | cut -c1-12))"
  $CAP --gpu $RDTX normal-plane --verify-gpu "$BUNDLES/$m.a.np" | tail -1
  $RDTX tsnx pack --tsnc "$base" --plane "$BUNDLES/$m.a.np" --out "$BUNDLES/$m.tsncx"
  rm -rf "$BUNDLES/unpack_$m"; $RDTX tsnx unpack "$BUNDLES/$m.tsncx" --out "$BUNDLES/unpack_$m" > /dev/null
  cmp "$BUNDLES/unpack_$m/$m.tsnc" "$base" && cmp "$BUNDLES/unpack_$m/$m.np" "$BUNDLES/$m.a.np" && echo "$m: .tsncx unpacks byte-identical"
  $CAP --gpu $RDTX rd --material "$m" --tsnc "NP03X=$BUNDLES/$m.tsncx" \
      --bc-sides 2048 --bc5 "$BC5" --flip | grep -E "^\| (TSNC|BC5)"
  echo
done
