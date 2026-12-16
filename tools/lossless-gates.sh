#!/usr/bin/env bash
# The lossless-mode gates, from data to the printed evidence.
#
#   tools/fetch-data.sh && tools/fetch-tsnc.sh
#   tools/lossless-gates.sh [out-dir] [tsnc-reference-dir]
#
# With a reference directory (the three default_mat_0_ref_*.bmp of intel/tsnc)
# the Intel source textures are encoded too. RUNNER may hold a command prefix,
# for example a resource cap.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT="${1:-target/lossless}"
REFS="${2:-}"
DATA="${RDNA_LATENT_DATA:-${NTC_DATA:-data}}"
read -r -a RUN <<<"${RUNNER:-}"
BIN=target/release/bc-lossless

"${RUN[@]}" cargo build --release -p bc-lossless

# G1, G2, G5 and the first half of G3: encode on 4 threads, then on 1.
for n in 4 1; do
  "${RUN[@]}" env RAYON_NUM_THREADS=$n "$BIN" encode "$DATA" "$OUT/t$n" ${REFS:+"$REFS"}
done
for f in "$OUT"/t4/*.ntcl; do
  cmp "$f" "$OUT/t1/$(basename "$f")"
done
echo "G3 encode: $(find "$OUT/t4" -name '*.ntcl' | wc -l) files byte-identical at 1 and 4 threads"

# G1 from disk in a fresh process, G3 decode side, G4 decode time.
for hashes in "$OUT"/t4/*-reference.sha256; do
  mapfile -t names < <(awk '{print $2}' "$hashes" | uniq)
  for n in 1 4; do
    "${RUN[@]}" env RAYON_NUM_THREADS=$n "$BIN" verify "$OUT/t4" "${names[@]}" >"$OUT/decoded.sha256"
    cmp "$hashes" "$OUT/decoded.sha256"
    echo "G1/G3 decode, $n thread(s): $(wc -l <"$hashes") texel hashes identical to reference"
  done
done
