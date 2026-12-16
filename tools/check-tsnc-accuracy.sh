#!/usr/bin/env bash
# Accuracy gate for the `.tsnc` decode path.
#
# Runs the shipped decoder on Intel's own fixture and enforces the bar this repo
# publishes: max |GPU - CPU| under 1e-3 with f32 accumulation. It also fails when
# f32 stops being meaningfully better than f16, which is what tells a reader that
# the default choice in `tsnc-bench` still holds.
#
# Usage: tools/check-tsnc-accuracy.sh [path/to/test1.tsnc]
# Needs a Vulkan device and the fixture (tools/fetch-tsnc.sh). Bash + coreutils.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA="${RDNA_LATENT_DATA:-${NTC_DATA:-$ROOT/data}}"
FILE="${1:-$DATA/tsnc/test1.tsnc}"
BAR=1e-3
MIN_GAIN=100

if [ ! -f "$FILE" ]; then
  echo "no fixture at $FILE (run tools/fetch-tsnc.sh)" >&2
  exit 2
fi

cargo build --release -q -p rdna-latent-cli >/dev/null || exit 1
out=$(./target/release/rdtx tsnc-bench --file "$FILE" 2>&1) || {
  echo "tsnc-bench failed" >&2; printf '%s\n' "$out" | tail -5 >&2; exit 1
}

f16=$(printf '%s\n' "$out" | awk '/^  f16 acc: /{print $3}')
f32=$(printf '%s\n' "$out" | awk '/^  f32 acc: /{print $3}')
[ -z "$f16" ] || [ -z "$f32" ] && { echo "cannot parse accuracy rows" >&2; exit 1; }

fail=0
if awk -v v="$f32" -v b="$BAR" 'BEGIN{exit !(v>b)}'; then
  echo "FAIL: f32 accumulation max abs $f32 over the $BAR bar" >&2
  fail=1
fi
gain=$(awk -v a="$f16" -v b="$f32" 'BEGIN{ if (b>0) printf "%.0f", a/b; else print "inf" }')
if [ "$gain" != "inf" ] && [ "$gain" -lt "$MIN_GAIN" ]; then
  echo "FAIL: f32 is only ${gain}x better than f16, below the ${MIN_GAIN}x margin" >&2
  fail=1
fi

printf 'tsnc accuracy: f16 %s, f32 %s (bar %s, gain %sx) -> %s\n' \
  "$f16" "$f32" "$BAR" "$gain" "$([ "$fail" -eq 0 ] && echo OK || echo FAIL)"
exit "$fail"
