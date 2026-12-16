#!/usr/bin/env bash
# Apply the SPIR-V shims to a fetched intel/tsnc tree, in place.
#
# Two intrinsics in the backward pass have no SPIR-V implementation in dxc:
#   WaveMultiPrefixCountBits(true, matchMask)  -> rank of this lane inside its match group
#   WaveMultiPrefixSum(value, matchMask)       -> prefix sum over that same group
# WaveMatch itself lowers to an NVIDIA-only extension, so it is emulated too. The gradient
# store only needs "am I the last lane of my group" and the group total, so
# both are emulated exactly with a lane broadcast loop. This is the smallest change that
# makes the kernel compile; it is not a rewrite of their algorithm.
#
# Usage: lab/dxc-oracle/shim/apply.sh <path-to-intel-tsnc-tree>
set -euo pipefail
SRC="${1:?usage: apply.sh <intel-tsnc tree>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$SRC/include/gpu/tsnc_compress/tsnc_training.hlsl"
[ -f "$T" ] || { echo "no tsnc_training.hlsl under $SRC" >&2; exit 1; }

cp "$HERE/tsnc_wave_shim.hlsl" "$SRC/include/gpu/tsnc_shared/tsnc_wave_shim.hlsl"

if ! grep -q 'TSNC_SPIRV_SHIM' "$T"; then
  # include the shim right before the gradient accessors
  sed -i 's|^TsncReal tsncGetGradient|#if defined(TSNC_SPIRV_SHIM)\n#include "tsnc_wave_shim.hlsl"\n#endif\n\nTsncReal tsncGetGradient|' "$T"
  sed -i 's|^\(.*\)groupRank  = WaveMultiPrefixCountBits(true, matchMask);|#if defined(TSNC_SPIRV_SHIM)\n    TsncUInt32   groupRank  = tsncGroupRankShim(index);\n#else\n\1groupRank  = WaveMultiPrefixCountBits(true, matchMask);\n#endif|' "$T"
  sed -i 's|^\(.*\)groupTotal = WaveMultiPrefixSum(value, matchMask) + value;|#if defined(TSNC_SPIRV_SHIM)\n    TsncReal     groupTotal = tsncGroupPrefixSumShim(index, value) + value;\n#else\n\1groupTotal = WaveMultiPrefixSum(value, matchMask) + value;\n#endif|' "$T"
  # WaveMatch lowers to SPV_NV_shader_subgroup_partitioned, which only NVIDIA implements. The
  # module still passes spirv-val, so this was missed at first; RADV crashed creating it.
  sed -i 's|^    TsncUInt32x4 matchMask  = WaveMatch(index);|#if defined(TSNC_SPIRV_SHIM)\n    TsncUInt32   groupCount = tsncGroupCountShim(index);\n#else\n    TsncUInt32x4 matchMask  = WaveMatch(index);|' "$T"
  sed -i 's|^\(    TsncUInt32   groupCount = countbits(matchMask.x).*\)$|\1\n#endif|' "$T"
fi
grep -c 'TSNC_SPIRV_SHIM' "$T" >/dev/null
echo "shims applied to $T"
