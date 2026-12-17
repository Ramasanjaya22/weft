#!/usr/bin/env bash
# Per-channel loss choice for the backward kernel. Intel's loss is L1 on every output
# (tsncLossDerivative returns the sign of the error), so a pixel with a large error is pushed no
# harder than one that is almost right, and tail metrics like normal p99 are left alone.
# This reuses the cbuffer's otherwise-unused `backwardPadding` word as a bit mask: output i with
# bit i set gets the L2 derivative (the error itself); the others keep Intel's L1. Mask 0 gives
# Intel's kernel exactly, and the cbuffer layout is unchanged.
#
# Usage: loss-mask.sh <intel tree>   (after apply.sh)
set -euo pipefail
SRC="${1:?usage: loss-mask.sh <intel-tsnc tree>}"
O="$SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl"
grep -q 'tsncLossDerivativeMasked' "$O" && { echo "already applied to $SRC"; exit 0; }
old='outputGradient[outputIndex] = tsncLossDerivative(outputChannels[outputIndex] - targetChannels[outputIndex])'
new='outputGradient[outputIndex] = tsncLossDerivativeMasked(outputChannels[outputIndex] - targetChannels[outputIndex], outputIndex)'
grep -qF "$old" "$O" || { echo "loss call not found in $O" >&2; exit 1; }
sed -i "s|$old|$new|" "$O"
fn='TsncReal tsncLossDerivativeMasked(TsncReal difference, TsncUInt32 outputIndex)\
{\
    return ((backwardPadding >> outputIndex) \& 1u) != 0u ? difference : tsncLossDerivative(difference);\
}\
\
[numthreads(16, 16, 1)]'
sed -i "0,/^\[numthreads(16, 16, 1)\]/s//$fn/" "$O"
grep -c 'tsncLossDerivativeMasked' "$O"
