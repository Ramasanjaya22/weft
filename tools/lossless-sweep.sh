#!/usr/bin/env bash
# One tuning round of the context-mixing codec on the tune split, appended to
# docs/perf/lossless/cm-rounds.tsv.
#
#   tools/lossless-sweep.sh LABEL [extra `lossless-exp cm` arguments]
#
# CROP (default 8) codes only the top-left 1/CROP x 1/CROP of every mip level;
# CROP=1 is the full split.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RUNNER="${RUNNER-/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh}"
read -r -a RUN <<<"$RUNNER"
label="$1"
shift

"${RUN[@]}" cargo build --release -q -p ntc-lossless-exp 2>/dev/null
"${RUN[@]}" target/release/lossless-exp cm --round "$label" --only tune \
  --crop "${CROP:-8}" --log docs/perf/lossless/cm-rounds.tsv "$@" 2>/dev/null |
  awk -F'\t' '{print $1, $4, "enc=" $9, "br=" $10, $13, "e=" $14+$15, "br_e=" $11, "i=" $16, "br_i=" $12, "MBps=" $18}'
