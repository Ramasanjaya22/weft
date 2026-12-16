#!/usr/bin/env bash
# Add two alternative bodies to Intel's `tsncStoreGradient`, selected by a define, so the
# gradient store can be priced three ways on the same kernel:
#
#   (default)               Intel's algorithm with the SPIR-V wave shim: WaveMatch groups,
#                           rank and prefix sum emulated by a loop over every lane (O(lanes)).
#   TSNC_STORE_WATERFALL    Waterfall: the first active lane's index picks a group, that group
#                           sums with WaveActiveSum and one lane adds it; repeat until every
#                           lane is done. O(distinct indices in the wave), usually 1 for weights.
#   TSNC_STORE_PER_LANE     No reduction: every lane runs its own compare-exchange loop.
#
# All three add each lane's value exactly once, so they agree up to summation order.
# Requires shim/apply.sh first (the default body needs the wave shim to compile at all).
# Usage: store-variants.sh <intel tree>
set -euo pipefail
SRC="${1:?usage: store-variants.sh <intel-tsnc tree>}"
T="$SRC/include/gpu/tsnc_compress/tsnc_training.hlsl"
grep -q 'TSNC_SPIRV_SHIM' "$T" || { echo "apply shim/apply.sh to $SRC first" >&2; exit 1; }
grep -q 'TSNC_STORE_WATERFALL' "$T" && { echo "already applied to $T"; exit 0; }

sig='void tsncStoreGradient(RWStructuredBuffer<TsncGradientData> gradientData, TsncUInt32 index, TsncReal value)'
grep -qxF "$sig" "$T" || { echo "tsncStoreGradient signature changed upstream; re-read $T" >&2; exit 1; }

awk -v sig="$sig" '
  $0 == sig { print "void tsncCasAdd(RWStructuredBuffer<TsncGradientData> gradientData, TsncUInt32 index, TsncReal value)"
              print "{"
              print "    TsncUInt32 expectedGradient = gradientData[index].gradient;"
              print "    for (;;)"
              print "    {"
              print "        TsncUInt32 originalGradient;"
              print "        InterlockedCompareExchange(gradientData[index].gradient, expectedGradient, asuint(asfloat(expectedGradient) + value), originalGradient);"
              print "        if (originalGradient == expectedGradient)"
              print "            break;"
              print "        expectedGradient = originalGradient;"
              print "    }"
              print "}"
              print ""
              print; getline; print   # signature and its opening brace
              print "#if defined(TSNC_STORE_WATERFALL)"
              print "    for (;;)"
              print "    {"
              print "        if (index == WaveReadLaneFirst(index))"
              print "        {"
              print "            TsncReal groupTotal = WaveActiveSum(value);"
              print "            if (WaveIsFirstLane())"
              print "                tsncCasAdd(gradientData, index, groupTotal);"
              print "            break;"
              print "        }"
              print "    }"
              print "    return;"
              print "#elif defined(TSNC_STORE_PER_LANE)"
              print "    tsncCasAdd(gradientData, index, value);"
              print "    return;"
              print "#endif"
              next }
  { print }
' "$T" > "$T.tmp" && mv "$T.tmp" "$T"
echo "store variants applied to $T"
