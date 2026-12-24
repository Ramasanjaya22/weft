#!/usr/bin/env bash
# One-command quickstart: build, fetch the 4K material, encode it, import it in Godot, run the slice.
#   PRESET  weft preset (default low)
#   GODOT   Godot 4.8 binary (default: godot from PATH)
#   CAP     optional wrapper called as `$CAP --gpu COMMAND...` to limit resources
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GODOT=${GODOT:-godot}
command -v "$GODOT" >/dev/null || { echo "Godot not found: put it on PATH or set GODOT=/path/to/godot" >&2; exit 1; }
gpu() { if [ -n "${CAP:-}" ]; then "$CAP" --gpu "$@"; else "$@"; fi; }

cargo build --release -p weft-cli
slice/tools/fetch-material.sh
gpu ./target/release/weft import --material slice/assets --out slice/material.weft --preset "${PRESET:-low}"
gpu "$GODOT" --headless --import --path slice
gpu "$GODOT" --path slice --display-driver x11 --rendering-driver vulkan
cat slice/out/metrics.json
