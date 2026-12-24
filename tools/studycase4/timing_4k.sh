#!/bin/bash
# Time `weft import`. SC4_DIR holds the downscaled inputs and outputs, SC4_CORPUS the 4K source maps.
set -euo pipefail
W=${WEFT_BIN:-$(cd "$(dirname "$0")/../.." && pwd)/target/release/weft}
C=${SC4_CORPUS:-/tmp/bench_corpus_4k}
mkdir -p "${SC4_DIR:-/tmp/sc4}/out"; cd "${SC4_DIR:-/tmp/sc4}"
run(){ name=$1; mat=$2; shift 2; s=$(date +%s.%N); rc=0; "$W" import --material "$mat" --out "out/$name.tsncx" "$@" > "out/$name.log" 2>&1 || rc=$?; e=$(date +%s.%N); echo "$name rc=$rc wall=$(python3 -c "print(round($e-$s,2))") args=$*" | tee -a out/times4k.txt; }
run bark4k_preview "$C/bark_willow/raw" --preset preview
run bark4k_low_it1000 "$C/bark_willow/raw" --preset low --iterations 1000
run bark4k_low "$C/bark_willow/raw" --preset low
