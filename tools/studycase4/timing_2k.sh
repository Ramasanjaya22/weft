#!/bin/bash
# Time `weft import`. SC4_DIR holds the downscaled inputs and outputs.
set -euo pipefail
W=${WEFT_BIN:-$(cd "$(dirname "$0")/../.." && pwd)/target/release/weft}
mkdir -p "${SC4_DIR:-/tmp/sc4}/out"; cd "${SC4_DIR:-/tmp/sc4}"
run(){ name=$1; mat=$2; shift 2; s=$(date +%s.%N); rc=0; "$W" import --material "$mat" --out "out/$name.tsncx" "$@" > "out/$name.log" 2>&1 || rc=$?; e=$(date +%s.%N); echo "$name rc=$rc wall=$(python3 -c "print(round($e-$s,2))") args=$*" | tee -a out/times.txt; }
run bark2k_preview bark2k --preset preview
run bark2k_low_it1000 bark2k --preset low --iterations 1000
run bark2k_low_it3000 bark2k --preset low --iterations 3000
run bark2k_low bark2k --preset low
run bark2k_medium bark2k --preset medium
run metal2k_preview metal2k --preset preview
run metal2k_low metal2k --preset low
