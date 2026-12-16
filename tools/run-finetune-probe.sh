#!/usr/bin/env bash
# Reproduce the finetune probe. Data is Intel's MIT-licensed NTC sample (git-lfs):
#   git clone https://github.com/intel/TextureSetNeuralCompressionSample
#   RDNA_LATENT_DATA_ROOT=/path/to/TextureSetNeuralCompressionSample tools/run-finetune-probe.sh
#
# Extra arguments go straight to the probe (`--bench 20`, `--minutes 20`, `--lr 1e-4`, ...).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
data="${RDNA_LATENT_DATA_ROOT:-${NTC_DATA_ROOT:-/tmp/poteto-ntc/TextureSetNeuralCompressionSample}}"
export CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850
cd "$here/prototypes/finetune-probe"
exec cargo run --release -- --data "$data" --out "$here/prototypes/finetune-probe/report.md" "$@"
