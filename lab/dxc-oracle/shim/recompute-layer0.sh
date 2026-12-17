#!/usr/bin/env bash
# Register-pressure lever for the training backward kernel, behind -DTSNC_RECOMPUTE_LAYER0=1.
# Apply to a copy of the Intel tree (the same tree that backward-variants.sh patched).
#
# tsncModelBackward keeps hiddenLayer0PreActivation (TSNC_MODEL_LAYER0_OUT floats) live from the
# forward pass to the very end, only for the activation derivative. This variant drops that
# array: the derivative recomputes the layer-0 pre-activation for one channel from the inputs
# and the layer-0 weights, in the same accumulation order as tsncModelLayer0Forward, so the
# value is bit-identical. Cost: TSNC_MODEL_LAYER0_IN extra weight reads per channel.
#
# Usage: recompute-layer0.sh <intel tree>   (edits tsnc_training.hlsl in place; run on a copy)
set -euo pipefail
SRC="${1:?usage: recompute-layer0.sh <intel-tsnc tree>}"
T="$SRC/include/gpu/tsnc_compress/tsnc_training.hlsl"
grep -q 'TSNC_STORE_LDS' "$T" || { echo "apply backward-variants.sh to $SRC first" >&2; exit 1; }
grep -q 'tsncModelLayer0PreActivationAt' "$T" && { echo "already applied to $SRC"; exit 0; }

new=$(mktemp)
cat > "$new" <<'HLSL'
TsncReal tsncModelLayer0PreActivationAt(RWStructuredBuffer<TsncGradientData> modelLayer0Data,
                                        TsncReal inputChannels[TSNC_MODEL_LAYER0_IN],
                                        TsncUInt32 outputIndex)
{
    TsncReal sum = modelLayer0Data[TSNC_MODEL_LAYER0_IN * TSNC_MODEL_LAYER0_OUT + outputIndex].value;
    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER0_IN; ++inputIndex)
        sum = mad(modelLayer0Data[inputIndex * TSNC_MODEL_LAYER0_OUT + outputIndex].value, inputChannels[inputIndex], sum);
    return sum;
}

void tsncModelBackward(RWStructuredBuffer<TsncGradientData> modelLayer0Data,
                       RWStructuredBuffer<TsncGradientData> modelLayer1Data,
                       RWStructuredBuffer<TsncGradientData> modelLayer2Data,
                       TsncReal inputChannels[TSNC_MODEL_LAYER0_IN],
                       TsncReal outputGradient[TSNC_MODEL_LAYER2_OUT],
                       out TsncReal inputGradient[TSNC_MODEL_LAYER0_IN])
{
    TsncReal hiddenLayer0[TSNC_MODEL_LAYER0_OUT];
    TsncReal hiddenLayer1PreActivation[TSNC_MODEL_LAYER1_OUT];
    TsncReal hiddenLayer1[TSNC_MODEL_LAYER1_OUT];
    tsncModelLayer0Forward(modelLayer0Data, inputChannels, hiddenLayer0);
    for (TsncUInt32 channelIndex = 0u; channelIndex < TSNC_MODEL_LAYER0_OUT; ++channelIndex)
        hiddenLayer0[channelIndex] = tsncActivation(hiddenLayer0[channelIndex]);
    tsncModelLayer1Forward(modelLayer1Data, hiddenLayer0, hiddenLayer1PreActivation);
    tsncApplyModelLayer1Activation(hiddenLayer1PreActivation, hiddenLayer1);

    TsncReal hiddenLayer1Gradient[TSNC_MODEL_LAYER2_IN];
    TsncReal hiddenLayer1PreActivationGradient[TSNC_MODEL_LAYER1_OUT];
    TsncReal hiddenLayer0Gradient[TSNC_MODEL_LAYER1_IN];
    tsncModelLayer2Backward(modelLayer2Data, hiddenLayer1, outputGradient, hiddenLayer1Gradient);

    for (TsncUInt32 channelIndex = 0u; channelIndex < TSNC_MODEL_LAYER1_OUT; ++channelIndex)
        hiddenLayer1PreActivationGradient[channelIndex] = hiddenLayer1Gradient[channelIndex] * tsncActivationDerivative(hiddenLayer1PreActivation[channelIndex]);

    tsncModelLayer1Backward(modelLayer1Data, hiddenLayer0, hiddenLayer1PreActivationGradient, hiddenLayer0Gradient);

    TsncReal hiddenLayer0PreActivationGradient[TSNC_MODEL_LAYER0_OUT];
    for (TsncUInt32 channelIndex = 0u; channelIndex < TSNC_MODEL_LAYER0_OUT; ++channelIndex)
        hiddenLayer0PreActivationGradient[channelIndex] = hiddenLayer0Gradient[channelIndex] * tsncActivationDerivative(tsncModelLayer0PreActivationAt(modelLayer0Data, inputChannels, channelIndex));

    tsncModelLayer0Backward(modelLayer0Data, inputChannels, hiddenLayer0PreActivationGradient, inputGradient);
}
HLSL

# Replace the whole of tsncModelBackward (from its signature to the first closing brace at column 0).
awk -v repl="$new" '
  /^void tsncModelBackward\(/ { skipping = 1; while ((getline line < repl) > 0) print line; next }
  skipping && /^}/ { skipping = 0; next }
  !skipping { print }
' "$T" > "$T.tmp" && mv "$T.tmp" "$T"
rm -f "$new"
grep -q 'tsncModelLayer0PreActivationAt' "$T" || { echo "patch did not apply" >&2; exit 1; }
echo "applied recompute-layer0 to $SRC"
