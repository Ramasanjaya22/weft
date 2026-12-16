#!/usr/bin/env bash
# Lossless BC experiments: cache raw BC streams, entropy audit, compressor
# benchmark, transform prototypes, neighbour-context rANS prototype, report.
#
#   tools/fetch-data.sh && tools/fetch-bench-data.sh
#   RUNNER=/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh \
#     tools/lossless-experiments.sh [cache-dir] [out-dir]
#
# Every stage is idempotent: it derives state from the files on disk, verifies
# checksums, reuses valid outputs, repairs missing/truncated/mismatched ones,
# and replaces files atomically via a temp file in the same directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CACHE="${1:-target/lossless-exp/streams}"
OUT="${2:-docs/perf/lossless/exp}"
DATA="${RDNA_LATENT_DATA:-${NTC_DATA:-data}}"
MANIFEST="${3:-tools/corpus-manifest.tsv}"
read -r -a RUN <<<"${RUNNER:-}"
BIN=target/release/lossless-exp

"${RUN[@]}" cargo build --release -p bc-lossless-exp

"${RUN[@]}" "$BIN" dump --data "$DATA" --manifest "$MANIFEST" --cache "$CACHE"
"${RUN[@]}" "$BIN" audit --cache "$CACHE" --out "$OUT"
"${RUN[@]}" "$BIN" zstd-formats --cache "$CACHE" --out "$OUT"
"${RUN[@]}" "$BIN" bench --cache "$CACHE" --out "$OUT"
"${RUN[@]}" "$BIN" transforms --cache "$CACHE" --out "$OUT"
"${RUN[@]}" "$BIN" context --cache "$CACHE" --out "$OUT"
"${RUN[@]}" "$BIN" report --out "$OUT"

# Byte accounting: every context file's columns sum to its total bytes.
awk -F'\t' 'NR>1 {
  if ($4+$5+$6+$7+$8 != $9) { print "context byte accounting mismatch: " $0 > "/dev/stderr"; exit 1 }
}' "$OUT/context.tsv"
echo "byte accounting: context.tsv columns sum to total bytes"
