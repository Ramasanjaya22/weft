#!/usr/bin/env bash
# Train Intel's four presets with route A on one corpus material, then measure them against BC
# with `rdtx rd` (decoder-side, this repo's own reader) and print the BD-rates.
#
#   lab/spv-dispatch/rd.sh [work-dir] [material]
#
# About 35 minutes on an RX 9060 XT: PREVIEW seconds, LOW 6 min, MEDIUM 13, HIGH 14, BC 1.
# Needs the material in data/corpus (tools/fetch-bench-data.sh).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
W="${1:-/tmp/route-a-rd}"
MATERIAL="${2:-brick_wall_09}"
DIR="$ROOT/data/corpus/polyhaven/$MATERIAL"
CAP="$HOME/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh"
[ -x "$CAP" ] || CAP=""
run() { if [ -n "$CAP" ]; then "$CAP" "$@"; else "$@"; fi; }
gpu() { if [ -n "$CAP" ]; then "$CAP" --gpu "$@"; else "$@"; fi; }

[ -d "$DIR" ] || { echo "no $DIR; run tools/fetch-bench-data.sh" >&2; exit 1; }
bash "$HERE/../dxc-oracle/run.sh" "$W" >/dev/null
(cd "$HERE" && run cargo build --release -q)
(cd "$ROOT" && run cargo build --release -q -p rdna-latent-cli)

args=()
for preset in PREVIEW LOW MEDIUM HIGH; do
  out="$W/${preset,,}.tsnc"
  gpu "$HERE/target/release/spv-dispatch" train "$W" --preset "$preset" --material "$DIR" --out "$out" \
    2>&1 | grep -v WARNING
  args+=(--tsnc "$preset=$out")
done
cd "$ROOT"
run ./target/release/rdtx rd --material "$MATERIAL" "${args[@]}" --channels "$(cat "$W/high.channels")"
