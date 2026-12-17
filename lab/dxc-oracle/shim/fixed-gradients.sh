#!/usr/bin/env bash
# Deterministic gradient accumulation: instead of float add (order-dependent), gradients are
# accumulated as fixed-point int32 with InterlockedAdd (integer add is associative and
# commutative, so the result is bit-identical whatever the thread order). The gradient word is
# decoded back to float in tsncGetGradient (backward and Adam both include this header).
# Uses a new define TSNC_GRADIENT_FIXED; scale defaults to 2^20 (resolution ~1e-6, range +-2048).
# Usage: fixed-gradients.sh <intel-tsnc tree> [scale]
set -euo pipefail
SRC="${1:?usage: fixed-gradients.sh <intel-tsnc tree> [scale]}"
SCALE="${2:-16384.0f}"
T="$SRC/include/gpu/tsnc_compress/tsnc_training.hlsl"
grep -q 'TSNC_GRADIENT_FIXED' "$T" && { echo "fixed gradients already applied to $T"; exit 0; }
awk -v scale="$SCALE" '
  /^TsncReal tsncGetGradient\(/ { print; in_get=1; next }
  in_get && /return asfloat\(gradientData\[index\]\.gradient\);/ {
    print "#if defined(TSNC_GRADIENT_FIXED)"
    print "    return (TsncReal)(int)gradientData[index].gradient * (1.0f / " scale ");"
    print "#else"
    print
    print "#endif"
    in_get=0; next }
  /^void tsncCasAdd\(/ { print; in_cas=1; next }
  in_cas && /^\{/ { print; print "#if defined(TSNC_GRADIENT_FIXED)"; print "    int delta = (int)clamp(round(value * (" scale ")), -2147000000.0f, 2147000000.0f);"; print "    InterlockedAdd(gradientData[index].gradient, (TsncUInt32)delta);"; print "    return;"; print "#endif"; in_cas=0; next }
  /^void tsncLdsAdd\(TsncUInt32 i, TsncReal v\)/ { print; in_lds=1; next }
  in_lds && /^\{/ { print; print "#if defined(TSNC_GRADIENT_FIXED)"; print "    int delta = (int)clamp(round(v * (" scale ")), -2147000000.0f, 2147000000.0f);"; print "    InterlockedAdd(tsncLdsGradient[i], (TsncUInt32)delta);"; print "    return;"; print "#endif"; in_lds=0; next }
  /^TsncReal tsncLdsRead\(TsncUInt32 i\) \{ return asfloat\(tsncLdsGradient\[i\]\); \}$/ {
    print "TsncReal tsncLdsRead(TsncUInt32 i)"
    print "{"
    print "#if defined(TSNC_GRADIENT_FIXED)"
    print "    return (TsncReal)(int)tsncLdsGradient[i] * (1.0f / (" scale "));"
    print "#else"
    print "    return asfloat(tsncLdsGradient[i]);"
    print "#endif"
    print "}"
    next }
  /#include \"\.\.\/tsnc_shared\/tsnc_core\.hlsl\"/ { print; print ""; print "#if defined(TSNC_GRADIENT_FIXED)"; print "#ifndef TSNC_GRADIENT_FIXED_SCALE"; print "#define TSNC_GRADIENT_FIXED_SCALE " scale; print "#endif"; print "#endif"; next }
  { print }
' "$T" > "$T.tmp" && mv "$T.tmp" "$T"
echo "fixed gradients applied to $T (scale $SCALE)"
# Second pass: remove every floating-point reduction from the store path. In fixed mode each
# lane adds its own quantised value with an integer atomic; integer add is exact and order-free.
T="$SRC/include/gpu/tsnc_compress/tsnc_training.hlsl"
if grep -q '^void tsncCasAdd(' "$T" && ! grep -q 'FIXED_NO_REDUCE' "$T"; then
  awk '
    /^void tsncStoreGradient\(/ { inst=1 }
    inst && /^\{/ && !done { print; print "#if defined(TSNC_GRADIENT_FIXED)"; print "    tsncCasAdd(gradientData, index, value); // FIXED_NO_REDUCE"; print "    return;"; print "#endif"; done=1; inst=0; next }
    /^void tsncStoreLds\(/ { inl=1 }
    inl && /^\{/ && !ldone { print; print "#if defined(TSNC_GRADIENT_FIXED)"; print "    tsncLdsAdd(index, value); // FIXED_NO_REDUCE"; print "    return;"; print "#endif"; ldone=1; inl=0; next }
    { print }
  ' "$T" > "$T.tmp" && mv "$T.tmp" "$T"
fi
