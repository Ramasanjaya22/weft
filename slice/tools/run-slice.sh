#!/usr/bin/env bash
# One-command quickstart: build -> fetch 4K material -> import -> export cache -> run Godot slice.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
CAP=${CAP:-/home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh}
GODOT=${GODOT:-$HOME/.local/bin/godot}
cargo build --release -p weft-cli
slice/tools/fetch-material.sh
"$CAP" --gpu ./target/release/weft import --material slice/assets --out slice/material.tsncx --preset "${PRESET:-low}"
./target/release/weft godot-export slice/material.tsncx slice/material.rlgk
"$CAP" --gpu "$GODOT" --path slice --display-driver x11 --rendering-driver vulkan
cat slice/out/metrics.json
