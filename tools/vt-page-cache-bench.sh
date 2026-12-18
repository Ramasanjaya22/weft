#!/usr/bin/env bash
# Virtual Texture page-cache sweep on the reference michel set (RX 9060 XT).
# See docs/perf/vt-page-cache.md for method, numbers and limitations.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DATA="${WEFT_DATA:-$HOME/.cache/weft-data}"
if [ ! -f "$DATA/models/michel/bc1_mip/mlp_0.bin" ]; then
  echo "michel reference set missing under $DATA; run: WEFT_DATA=$DATA tools/fetch-data.sh" >&2
  exit 1
fi
cargo build --release -p weft-vk --example vt_page_cache
WEFT_DATA="$DATA" ./target/release/examples/vt_page_cache \
  --cache-mib 0 --cache-mib 8 --cache-mib 16 --cache-mib 32 --cache-mib 64 --cache-mib 128 --cache-mib 256 \
  --frames 240 --width 2560 --height 1440 --px-per-texel 1.5 --verify \
  --json "${VT_JSON:-docs/perf/vt-page-cache-sweep.json}" | tee "${VT_TXT:-docs/perf/vt-page-cache-sweep.txt}"
