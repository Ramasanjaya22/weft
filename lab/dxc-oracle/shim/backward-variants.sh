#!/usr/bin/env bash
# Backward-kernel variants for the RDNA4 work, each behind a define. Apply after apply.sh and
# store-variants.sh. Without any of these defines the kernel is unchanged.
#
#   TSNC_STORE_LDS        MLP weight gradients: waterfall-reduce in the wave, add once per wave
#                         into a per-workgroup LDS array, flush once per workgroup to memory.
#                         Latent gradients keep the waterfall store.
#   TSNC_LDS_FADD         with TSNC_STORE_LDS: the LDS add is OpAtomicFAddEXT (ds_add_f32,
#                         RNE per RDNA4 ISA 13.1) instead of a compare-exchange loop on LDS.
#   TSNC_STORE_SINK       ablation: gradients are summed into a per-thread register and written
#                         once, so no gradient touches memory but none is optimized away.
#   TSNC_ABLATE_LATENT    ablation: latent sampling returns a constant and its backward is skipped.
#
# Usage: backward-variants.sh <intel tree>
set -euo pipefail
SRC="${1:?usage: backward-variants.sh <intel-tsnc tree>}"
T="$SRC/include/gpu/tsnc_compress/tsnc_training.hlsl"
O="$SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl"
grep -q 'TSNC_STORE_WATERFALL' "$T" || { echo "apply store-variants.sh to $SRC first" >&2; exit 1; }
grep -q 'TSNC_STORE_LDS' "$T" && { echo "already applied to $SRC"; exit 0; }

# 1. Store routing and the LDS array, placed after tsncStoreGradient (before tsncSigmoid).
block=$(cat <<'HLSL'
#define TSNC_LAYER0_SIZE (TSNC_MODEL_LAYER0_IN * TSNC_MODEL_LAYER0_OUT + TSNC_MODEL_LAYER0_OUT)
#define TSNC_LAYER1_SIZE (TSNC_MODEL_LAYER1_IN * TSNC_MODEL_LAYER1_OUT + TSNC_MODEL_LAYER1_OUT)
#define TSNC_LAYER2_SIZE (TSNC_MODEL_LAYER2_IN * TSNC_MODEL_LAYER2_OUT + TSNC_MODEL_LAYER2_OUT)
#define TSNC_LDS_GRADIENTS (TSNC_LAYER0_SIZE + TSNC_LAYER1_SIZE + TSNC_LAYER2_SIZE)

#if defined(TSNC_STORE_LDS)
#if defined(TSNC_LDS_FADD)
groupshared float tsncLdsGradient[TSNC_LDS_GRADIENTS];
[[vk::ext_extension("SPV_EXT_shader_atomic_float_add")]]
[[vk::ext_capability(6033)]]   // AtomicFloat32AddEXT
[[vk::ext_instruction(6035)]]  // OpAtomicFAddEXT
float tsncAtomicFAdd([[vk::ext_reference]] float pointer, uint scope, uint semantics, float value);
void tsncLdsAdd(TsncUInt32 i, TsncReal v) { tsncAtomicFAdd(tsncLdsGradient[i], 2u, 0u, v); } // scope: workgroup
TsncReal tsncLdsRead(TsncUInt32 i) { return tsncLdsGradient[i]; }
void tsncLdsZero(TsncUInt32 i) { tsncLdsGradient[i] = 0.0f; }
#else
groupshared TsncUInt32 tsncLdsGradient[TSNC_LDS_GRADIENTS];
void tsncLdsAdd(TsncUInt32 i, TsncReal v)
{
    TsncUInt32 expected = tsncLdsGradient[i];
    for (;;)
    {
        TsncUInt32 original;
        InterlockedCompareExchange(tsncLdsGradient[i], expected, asuint(asfloat(expected) + v), original);
        if (original == expected)
            break;
        expected = original;
    }
}
TsncReal tsncLdsRead(TsncUInt32 i) { return asfloat(tsncLdsGradient[i]); }
void tsncLdsZero(TsncUInt32 i) { tsncLdsGradient[i] = 0u; }
#endif
void tsncStoreLds(TsncUInt32 index, TsncReal value)
{
    for (;;)
    {
        if (index == WaveReadLaneFirst(index))
        {
            TsncReal total = WaveActiveSum(value);
            if (WaveIsFirstLane())
                tsncLdsAdd(index, total);
            break;
        }
    }
}
#define TSNC_STORE_LAYER0(buffer, index, value) tsncStoreLds((index), (value))
#define TSNC_STORE_LAYER1(buffer, index, value) tsncStoreLds(TSNC_LAYER0_SIZE + (index), (value))
#define TSNC_STORE_LAYER2(buffer, index, value) tsncStoreLds(TSNC_LAYER0_SIZE + TSNC_LAYER1_SIZE + (index), (value))
#else
#define TSNC_STORE_LAYER0(buffer, index, value) tsncStoreGradient(buffer, index, value)
#define TSNC_STORE_LAYER1(buffer, index, value) tsncStoreGradient(buffer, index, value)
#define TSNC_STORE_LAYER2(buffer, index, value) tsncStoreGradient(buffer, index, value)
#endif

HLSL
)
awk -v block="$block" '
  /^TsncReal tsncSigmoid\(TsncReal value\)/ && !done { print block; done = 1 }
  /^void tsncModelLayer[0-2]Backward\(/ { layer = substr($0, 20, 1) }
  /^}/ { layer = "" }
  layer != "" { gsub(/tsncStoreGradient\(modelLayerData,/, "TSNC_STORE_LAYER" layer "(modelLayerData,") }
  { print }
' "$T" > "$T.tmp" && mv "$T.tmp" "$T"

# 2. Sink: inside tsncStoreGradient, before any other body.
sig='void tsncStoreGradient(RWStructuredBuffer<TsncGradientData> gradientData, TsncUInt32 index, TsncReal value)'
awk -v sig="$sig" '
  $0 == sig { print "#if defined(TSNC_STORE_SINK)"; print "static TsncReal tsncSink = (TsncReal)0.0f;"; print "#endif"; print; getline; print; print "#if defined(TSNC_STORE_SINK)"; print "    tsncSink += value;"; print "    return;"; print "#endif"; next }
  { print }
' "$T" > "$T.tmp" && mv "$T.tmp" "$T"

# 3. Latent ablation: forward returns a constant, backward does nothing.
awk '
  /^TsncFloat3 tsncSampleLatentTrilinear\(/ { f = 1 }
  /^void tsncSampleLatentTrilinearBackward\(/ { b = 1 }
  f && /^\{/ { print; print "#if defined(TSNC_ABLATE_LATENT)"; print "    return TsncFloat3(0.5f, 0.5f, 0.5f);"; print "#endif"; f = 0; next }
  b && /^\{/ { print; print "#if defined(TSNC_ABLATE_LATENT)"; print "    return;"; print "#endif"; b = 0; next }
  { print }
' "$T" > "$T.tmp" && mv "$T.tmp" "$T"

# 4. backward(): group index, LDS zero at entry, flush and sink write at exit.
sed -i 's|^void backward(TsncUInt32x3 dispatchThreadId : SV_DispatchThreadID)$|void backward(TsncUInt32x3 dispatchThreadId : SV_DispatchThreadID, TsncUInt32 tsncGroupIndex : SV_GroupIndex)|' "$O"
grep -q 'tsncGroupIndex : SV_GroupIndex' "$O" || { echo "backward() signature changed upstream" >&2; exit 1; }
awk '
  /tsncGroupIndex : SV_GroupIndex/ { print; getline; print
    print "#if defined(TSNC_STORE_LDS)"
    print "    for (TsncUInt32 i = tsncGroupIndex; i < TSNC_LDS_GRADIENTS; i += 256u)"
    print "        tsncLdsZero(i);"
    print "    GroupMemoryBarrierWithGroupSync();"
    print "#endif"
    next }
  /tsncSampleLatentTrilinearBackward\(latent0GradientData/ { print
    print "#if defined(TSNC_STORE_LDS)"
    print "    GroupMemoryBarrierWithGroupSync();"
    print "    for (TsncUInt32 i = tsncGroupIndex; i < TSNC_LDS_GRADIENTS; i += 256u)"
    print "    {"
    print "        TsncReal v = tsncLdsRead(i);"
    print "        if (v == (TsncReal)0.0f)"
    print "            continue;"
    print "        if (i < TSNC_LAYER0_SIZE)"
    print "            tsncCasAdd(modelLayer0GradientData, i, v);"
    print "        else if (i < TSNC_LAYER0_SIZE + TSNC_LAYER1_SIZE)"
    print "            tsncCasAdd(modelLayer1GradientData, i - TSNC_LAYER0_SIZE, v);"
    print "        else"
    print "            tsncCasAdd(modelLayer2GradientData, i - TSNC_LAYER0_SIZE - TSNC_LAYER1_SIZE, v);"
    print "    }"
    print "#endif"
    print "#if defined(TSNC_STORE_SINK)"
    print "    randomStateBuffer[randomStateIndex] ^= asuint(tsncSink);"
    print "#endif"
    next }
  { print }
' "$O" > "$O.tmp" && mv "$O.tmp" "$O"
# 5. Hybrid store and native float atomics, for the latent stores that dominate backward.
#   TSNC_STORE_HYBRID      if every active lane stores to the same index (MLP weights), reduce in
#                          the wave and add once; otherwise (latent texels, mostly distinct) every
#                          lane adds its own value without the waterfall loop.
#   TSNC_GRADIENT_FLOAT    the gradient word is declared float and every add is
#                          OpAtomicFAddEXT (buffer_atomic_add_f32, RNE per RDNA4 ISA 13.1, no
#                          return), replacing every compare-exchange loop. Same bits in memory.
awk '
  /^    TsncUInt32 gradient;$/ { print "#if defined(TSNC_GRADIENT_FLOAT)"; print "    float      gradient;"; print "#else"; print; print "#endif"; next }
  { print }
' "$T" > "$T.tmp" && mv "$T.tmp" "$T"
fadd=$(cat <<'HLSL'
#if defined(TSNC_GRADIENT_FLOAT)
[[vk::ext_extension("SPV_EXT_shader_atomic_float_add")]]
[[vk::ext_capability(6034)]]   // AtomicFloat32AddEXT
[[vk::ext_instruction(6035)]]  // OpAtomicFAddEXT
float tsncBufferFAdd([[vk::ext_reference]] float pointer, uint scope, uint semantics, float value);
#endif
HLSL
)
awk -v fadd="$fadd" '
  /^void tsncCasAdd\(/ { print fadd; print; getline; print
    print "#if defined(TSNC_GRADIENT_FLOAT)"
    print "    tsncBufferFAdd(gradientData[index].gradient, 1u, 0u, value); // scope: device"
    print "#else"
    incas = 1; next }
  incas && /^}/ { print "#endif"; print; incas = 0; next }
  /^void tsncStoreGradient\(/ { print; getline; print; instore = 1
    print "#if defined(TSNC_STORE_HYBRID)"
    print "    if (WaveActiveAllTrue(index == WaveReadLaneFirst(index)))"
    print "    {"
    print "        TsncReal groupTotal = WaveActiveSum(value);"
    print "        if (WaveIsFirstLane())"
    print "            tsncCasAdd(gradientData, index, groupTotal);"
    print "    }"
    print "    else"
    print "    {"
    print "        tsncCasAdd(gradientData, index, value);"
    print "    }"
    print "    return;"
    print "#endif"
    print "#if !defined(TSNC_GRADIENT_FLOAT)"
    next }
  instore && /^}/ { print "#endif"; print; instore = 0; next }
  { print }
' "$T" > "$T.tmp" && mv "$T.tmp" "$T"
# The fadd capability is AtomicFloat32AddEXT = 6033; keep one source of truth.
sed -i 's|\[\[vk::ext_capability(6034)\]\]   // AtomicFloat32AddEXT|[[vk::ext_capability(6033)]]   // AtomicFloat32AddEXT|' "$T"
echo "backward variants applied to $SRC"
