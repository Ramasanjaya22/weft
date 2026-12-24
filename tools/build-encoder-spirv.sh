#!/usr/bin/env bash
# Regenerate crates/weft-encode/spirv from Intel's HLSL with dxc (lab/dxc-oracle/run.sh
# fetches the pinned source and dxc). Only the kernels the presets load are
# committed. Not covered: the *_rdo kernels (source missing, see docs/bible/known-issues.md) and
# compact_values.spv (glslc, from shaders/compact_values.comp).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${1:-${TMPDIR:-/tmp}/weft-encoder-spirv}"
bash "$ROOT/lab/dxc-oracle/run.sh" "$W" >/dev/null
for f in dxc_init_latent_dispatch \
         dxc_adam_paper_fixed_dispatch \
         train_backward_d16_o6_relu_fixed train_backward_d16_o9_relu_fixed train_backward_d16_o12_relu_fixed \
         train_backward_d32_o6_silu_fixed train_backward_d32_o9_silu_fixed train_backward_d32_o12_silu_fixed \
         train_backward_d64_o6_silu_fixed train_backward_d64_o9_silu_fixed train_backward_d64_o12_silu_fixed; do
  cp "$W/$f.spv" "$ROOT/crates/weft-encode/spirv/$f.spv"
done
echo "updated crates/weft-encode/spirv from $W"
