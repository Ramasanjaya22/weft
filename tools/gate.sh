#!/usr/bin/env bash
# The CPU kill gate, from a clean checkout to the printed table.
#
#   tools/gate.sh                         # mip 2 (1024x1024), block-parameter gate
#   MIP=4 STEPS_PER_LEVEL=250 tools/gate.sh   # 256^2 smoke run, ~2 min
#   MODE=shared tools/gate.sh             # first round (shared head), archived
#
# The data is not vendored; if it is missing this script runs
# tools/fetch-data.sh first (Git LFS, ~590 MiB).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${MODE:-block}"
MIP="${MIP:-2}"
STEPS_PER_LEVEL="${STEPS_PER_LEVEL:-800}"
BATCH_BLOCKS="${BATCH_BLOCKS:-1024}"
GRID_SCALE="${GRID_SCALE:-0.5}"
LOG="${LOG:-$ROOT/gate.log}"

if [ -z "${RDNA_LATENT_DATA:-${NTC_DATA:-}}" ] && [ ! -d data/models/michel/uncompressed ]; then
  echo "no michel data: NTC_DATA is unset and ./data/models/michel is missing"
  "$ROOT/tools/fetch-data.sh"
fi

start=$(date +%s)
cargo build --release -p bakeoff-cpu
case "$MODE" in
  block)
    cargo run --release --quiet -p bakeoff-cpu -- blockgate \
      --mip "$MIP" \
      --steps-per-level "$STEPS_PER_LEVEL" \
      --batch-blocks "$BATCH_BLOCKS" \
      --grid-scale "$GRID_SCALE" \
      --eval-every 5000 | tee "$LOG"
    ;;
  shared)
    cargo run --release --quiet -p bakeoff-cpu -- gate \
      --mip "$MIP" \
      --steps-per-level "$STEPS_PER_LEVEL" \
      --batch-blocks "$BATCH_BLOCKS" \
      --eval-every 5000 | tee "$LOG"
    ;;
  *)
    echo "MODE must be block or shared" >&2
    exit 1
    ;;
esac
end=$(date +%s)

elapsed=$((end - start))
printf '\ngate wall clock: %dm%02ds (build included), log: %s\n' \
  $((elapsed / 60)) $((elapsed % 60)) "$LOG"
