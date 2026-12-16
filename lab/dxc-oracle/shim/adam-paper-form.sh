#!/usr/bin/env bash
# Rewrite Intel's Adam moment update from lerp into the paper's form, behind a define.
#
#   firstMoment  = lerp(g,   m, beta1)   ->  beta1 * m + (1 - beta1) * g
#   secondMoment = lerp(g*g, v, beta2)   ->  beta2 * v + (1 - beta2) * g*g
#
# Why: RADV/ACO lowers SPIR-V FMix as g + beta*(m - g) (v_sub + v_fma, see
# lab/spv-dispatch/README.md). With beta2 = 0.999 the result is ~1000x smaller than the
# operands it is computed from, so about 10 bits cancel. The paper's form adds two terms of
# the same sign and loses nothing. Algebraically identical; only the rounding changes.
#
# Compile with -DTSNC_ADAM_PAPER_FORM=1 to select it. Usage: adam-paper-form.sh <intel tree>
set -euo pipefail
SRC="${1:?usage: adam-paper-form.sh <intel-tsnc tree>}"
F="$SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl"
[ -f "$F" ] || { echo "no tsnc_optimizer.hlsl under $SRC" >&2; exit 1; }
grep -q 'TSNC_ADAM_PAPER_FORM' "$F" && { echo "already applied to $F"; exit 0; }

first='        TsncReal firstMoment        = lerp(gradient, gradientData.firstMoment, beta1);'
second='        TsncReal secondMoment       = lerp(gradient * gradient, gradientData.secondMoment, beta2);'
grep -qxF "$first" "$F" && grep -qxF "$second" "$F" || {
  echo "moment lines not found verbatim in $F; upstream changed, re-read it" >&2; exit 1; }

awk -v first="$first" -v second="$second" '
  $0 == first {
    print "#if defined(TSNC_ADAM_PAPER_FORM)"
    print "        TsncReal firstMoment        = beta1 * gradientData.firstMoment + ((TsncReal)1.0f - beta1) * gradient;"
    print "        TsncReal secondMoment       = beta2 * gradientData.secondMoment + ((TsncReal)1.0f - beta2) * (gradient * gradient);"
    print "#else"
    print
    next
  }
  $0 == second { print; print "#endif"; next }
  { print }
' "$F" > "$F.tmp" && mv "$F.tmp" "$F"
echo "paper-form moments applied to $F"
