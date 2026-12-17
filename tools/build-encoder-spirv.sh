#!/usr/bin/env bash
# Regenerate crates/rdna-latent-encode/spirv from Intel's HLSL with dxc (lab/dxc-oracle/run.sh
# fetches the pinned source and dxc). Only the kernels the four presets load are committed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${1:-${TMPDIR:-/tmp}/rdna-encoder-spirv}"
bash "$ROOT/lab/dxc-oracle/run.sh" "$W" >/dev/null
for f in dxc_init_latent_dispatch dxc_adam_paper_dispatch \
         train_backward_d16_o6_relu train_backward_d16_o9_relu train_backward_d16_o12_relu \
         train_backward_d32_o6_silu train_backward_d32_o9_silu train_backward_d32_o12_silu \
         dxc_adam_paper_fixed_dispatch \
         train_backward_d16_o6_relu_fixed train_backward_d16_o9_relu_fixed train_backward_d16_o12_relu_fixed \
         train_backward_d32_o6_silu_fixed train_backward_d32_o9_silu_fixed train_backward_d32_o12_silu_fixed \
         train_backward_d64_o6_silu_fixed train_backward_d64_o9_silu_fixed train_backward_d64_o12_silu_fixed; do
  cp "$W/$f.spv" "$ROOT/crates/rdna-latent-encode/spirv/$f.spv"
done
echo "updated crates/rdna-latent-encode/spirv from $W"
