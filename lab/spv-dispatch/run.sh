#!/usr/bin/env bash
# Every route A check, from nothing to a verdict. Bash only.
#
#   lab/spv-dispatch/run.sh [work-dir]
#
# 1. lab/dxc-oracle/run.sh builds Intel's kernels to SPIR-V (fetches their tree and dxc once).
# 2. glslang builds the two accumulate shaders.
# 3. The dispatcher runs init_latent, adam (Intel and paper-form moments), accumulate, and
#    backward (three gradient stores, checked against a finite-difference oracle, then timed).
# GPU work goes through the machine's resource cap when it is installed.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${1:-/tmp/intel-tsnc-oracle}"
CAP="$HOME/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh"
[ -x "$CAP" ] || CAP=""
gpu() { if [ -n "$CAP" ]; then "$CAP" --gpu "$@"; else "$@"; fi; }

bash "$HERE/../dxc-oracle/run.sh" "$W" >/dev/null || { echo "shader build failed; see $W/results.tsv" >&2; exit 1; }
for v in cas native; do
  def=(); [ "$v" = native ] && def=(-DNATIVE)
  glslangValidator -V --target-env vulkan1.1 "${def[@]}" "$HERE/shaders/accumulate.comp" -o "$W/$v.spv" >/dev/null
done
(cd "$HERE" && ${CAP:+"$CAP"} cargo build --release -q) || exit 1
BIN="$HERE/target/release/spv-dispatch"

status=0
echo "== init_latent";        gpu "$BIN" init-latent "$W/dxc_init_latent_dispatch.spv" | tail -2 || status=1
echo "== adam, Intel lerp";   gpu "$BIN" adam "$W/dxc_adam_intel_dispatch.spv" | sed -n '/fixed-sign/,$p'
echo "== adam, paper form";   gpu "$BIN" adam "$W/dxc_adam_paper_dispatch.spv" | sed -n '/fixed-sign/,$p' || status=1
echo "== accumulate";         gpu "$BIN" accumulate "$W/cas.spv" | sed -n '/slots/,$p'
echo "== backward";           gpu "$BIN" backward "$W" | sed -n '/cbuffer/,$p' || status=1
echo "== backward timing";    gpu "$BIN" backward-time "$W" | sed -n '/timing/,$p'
exit "$status"
