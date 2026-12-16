#!/usr/bin/env bash
# Produce data/michel/bc1_mip/mlp_0_finetuned.bin: Intel's shipped MLP continued-trained on the
# RX 9060 XT with the four latent planes frozen, so the stored byte count does not change.
#
# The run is fixed-step and seeded (no wall-clock cap), which is what makes the artifact
# reproducible: same seed, same step count, same learning rate, same batch, same weights.
# Everything about the run is recorded in data/michel/bc1_mip/README.md.
#
# Data is Intel's MIT-licensed NTC sample (git-lfs), fetched by tools/fetch-data.sh into ./data:
#   tools/fetch-data.sh && tools/finetune-mlp.sh
# or point it at an existing clone:
#   RDNA_LATENT_DATA_ROOT=/path/to/TextureSetNeuralCompressionSample tools/finetune-mlp.sh
#
# Knobs: STEPS (default 5765), LR_MLP (default 1e-4), OUT (default the checked-in path).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
data="${RDNA_LATENT_DATA_ROOT:-${NTC_DATA_ROOT:-$here/data/upstream}}"
steps="${STEPS:-5765}"
lr_mlp="${LR_MLP:-1e-4}"
out="${OUT:-$here/data/michel/bc1_mip/mlp_0_finetuned.bin}"
report="$here/prototypes/finetune-probe/finetune-export.md"

if [ ! -f "$data/models/michel/bc1_mip/mlp_0.bin" ]; then
  echo "shipped weights not found under $data/models/michel (run tools/fetch-data.sh or set RDNA_LATENT_DATA_ROOT)" >&2
  exit 1
fi
mkdir -p "$(dirname "$out")"
export CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850
cd "$here/prototypes/finetune-probe"
exec cargo run --release -- \
  --data "$data" \
  --steps "$steps" \
  --lr-mlp "$lr_mlp" \
  --save-mlp "$out" \
  --out "$report" \
  "$@"
