#!/usr/bin/env bash
# Can Intel's compress path be built on this machine, and with which compiler?
#
# The answer decides whether the encoder direction reuses Intel's kernels as an oracle
# or has to be reimplemented. This script only measures; it vendors nothing.
#
# It fetches intel/tsnc at the pinned commit (no LFS), gets the Linux DirectX Shader
# Compiler if it is missing, then compiles the same translation units two ways and
# prints one row per target. Bash only, no Python.
#
# Usage: lab/dxc-oracle/run.sh [work-dir]      (default /tmp/intel-tsnc-oracle)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${1:-/tmp/intel-tsnc-oracle}"
COMMIT=36d994ae983f498a7c32dc63e65a80ea7866103b
DXC_VERSION=1.10.2611
DXC_ASSET="linux_dxc_2026_11_25.x86_x64.tar.gz"
DXC_URL="https://github.com/microsoft/DirectXShaderCompiler/releases/download/v${DXC_VERSION}/${DXC_ASSET}"
DXC_ROOT="${DXC_ROOT:-$HOME/.local/share/dxc-$DXC_VERSION}"
OUT="$W/results.tsv"

mkdir -p "$W"
[ -f "$OUT" ] || printf 'target\tcompiler\tresult\tdetail\n' > "$OUT"

# 1. Upstream source at the pinned commit.
if [ ! -d "$W/src/include" ]; then
  echo "== fetching intel/tsnc $COMMIT"
  git init -q "$W/src"
  git -C "$W/src" remote add origin https://github.com/intel/tsnc.git 2>/dev/null || true
  GIT_LFS_SKIP_SMUDGE=1 git -C "$W/src" fetch -q --depth 1 origin "$COMMIT"
  git -C "$W/src" checkout -q FETCH_HEAD
fi
SRC="$W/src"

# 2. Linux DXC. The SDK's CMake insists on the Windows dxc.exe it checks in.
if [ ! -x "$DXC_ROOT/bin/dxc" ]; then
  echo "== installing dxc $DXC_VERSION into $DXC_ROOT"
  mkdir -p "$DXC_ROOT"
  curl -sL -o "$W/dxc.tar.gz" "$DXC_URL" && tar xzf "$W/dxc.tar.gz" -C "$DXC_ROOT"
fi
DXC="$DXC_ROOT/bin/dxc"
BIN="$DXC_ROOT/bin"

row() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$OUT"; }

# 3. Host C++ translation units. The headers use MSVC spellings: `__cdecl` and the SAL
#    `__success(...)` annotation. Both are empty for a compiler that does not know them.
HOST_SHIMS=('-D__cdecl=' '-D__success(x)=' -DTSNC_FP32=1)
for f in tsnc_shared/tsnc_half.cpp tsnc_shared/tsnc_bc1.cpp tsnc_shared/tsnc_serializer.cpp \
         tsnc_shared/tsnc_prefilter.cpp tsnc_shared/tsnc_texture_bundle.cpp \
         tsnc_compress/tsnc_compress.cpp tsnc_decompress/tsnc_decompress.cpp; do
  if err=$(clang++ -std=c++20 -fsyntax-only -I"$SRC/include" "${HOST_SHIMS[@]}" "$SRC/source/$f" 2>&1); then
    row "host:$f" clang++ ok "-"
  else
    row "host:$f" clang++ fail "$(printf '%s' "$err" | grep -m1 'error:')"
  fi
done

# 4. GPU kernels. The defines come from source/tsnc_compress/CMakeLists.txt, not guessed.
DEFS=(-DTSNC_FMA_IMPLEMENTATION=1 -DTSNC_FP32=1 -DTSNC_ACTIVATION_RELU=1 \
      -DTSNC_MODEL_LAYER1_IN=16 -DTSNC_MODEL_LAYER2_IN=16 -DTSNC_MODEL_LAYER2_OUT=6)
INC=(-I"$SRC/include/gpu/tsnc_shared" -I"$SRC/include/gpu/tsnc_compress")

# glslang cannot express float16_t at all, so only one row is meaningful there.
if err=$(glslangValidator -D -V -S comp -e adam --target-env vulkan1.1 \
    -DTSNC_ENTRY_ADAM=1 "${DEFS[@]}" -D__SHADER_TARGET_MAJOR=6 -D__SHADER_TARGET_MINOR=6 \
    -D__HLSL_VERSION=2021 "${INC[@]}" "$SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl" \
    -o "$W/glslang_adam.spv" 2>&1); then
  row "gpu:optimizer/adam" glslang ok "$(stat -c%s "$W/glslang_adam.spv") bytes"
else
  row "gpu:optimizer/adam" glslang fail "$(printf '%s' "$err" | grep -m1 'ERROR')"
fi

for pair in adam:TSNC_ENTRY_ADAM init_latent:TSNC_ENTRY_INIT_LATENT backward:TSNC_ENTRY_BACKWARD; do
  entry=${pair%%:*}; define=${pair##*:}
  if err=$(LD_LIBRARY_PATH="$BIN" LD_LIBRARY_PATH="$DXC_ROOT/lib" "$DXC" -E "$entry" -T cs_6_6 -HV 2021 \
      -spirv -enable-16bit-types "-D$define=1" "${DEFS[@]}" "${INC[@]}" \
      "$SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl" -Fo "$W/dxc_$entry.spv" 2>&1); then
    row "gpu:optimizer/$entry" "dxc-$DXC_VERSION" ok "$(stat -c%s "$W/dxc_$entry.spv") bytes SPIR-V"
  else
    row "gpu:optimizer/$entry" "dxc-$DXC_VERSION" fail "$(printf '%s' "$err" | grep -m1 'error:')"
  fi
done

# 4b. The same backward pass with the SPIR-V shims applied. dxc has no
#     WaveMultiPrefixCountBits or WaveMultiPrefixSum for Vulkan, so without this the
#     training pipeline cannot be built at all on Linux.
SHIM_SRC="$W/src-shim"
if [ ! -d "$SHIM_SRC/include" ]; then
  mkdir -p "$SHIM_SRC"
  cp -r "$SRC/include" "$SHIM_SRC/include"
  bash "$HERE/shim/apply.sh" "$SHIM_SRC" >/dev/null
  bash "$HERE/shim/store-variants.sh" "$SHIM_SRC" >/dev/null
  bash "$HERE/shim/backward-variants.sh" "$SHIM_SRC" >/dev/null
  bash "$HERE/shim/loss-mask.sh" "$SHIM_SRC" >/dev/null
fi
SHIM_FIXED="$W/src-shim-fixed"
if [ ! -d "$SHIM_FIXED/include" ]; then
  mkdir -p "$SHIM_FIXED"
  cp -r "$SHIM_SRC/include" "$SHIM_FIXED/include"
  bash "$HERE/shim/fixed-gradients.sh" "$SHIM_FIXED" >/dev/null
fi
if err=$(LD_LIBRARY_PATH="$DXC_ROOT/lib" "$DXC" -E backward -T cs_6_6 -HV 2021 -spirv \
    -enable-16bit-types -fspv-target-env=vulkan1.2 -DTSNC_SPIRV_SHIM=1 -DTSNC_ENTRY_BACKWARD=1 \
    "${DEFS[@]}" -I"$SHIM_SRC/include/gpu/tsnc_shared" -I"$SHIM_SRC/include/gpu/tsnc_compress" \
    "$SHIM_SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl" -Fo "$W/dxc_backward_shim.spv" 2>&1); then
  if spirv-val --target-env vulkan1.2 "$W/dxc_backward_shim.spv" 2>/dev/null; then valid="valid"; else valid="invalid"; fi
  row "gpu:optimizer/backward+shim" "dxc-$DXC_VERSION" ok "$(stat -c%s "$W/dxc_backward_shim.spv") bytes SPIR-V, $valid"
else
  row "gpu:optimizer/backward+shim" "dxc-$DXC_VERSION" fail "$(printf "%s" "$err" | grep -m1 "error:")"
fi

# 4c. The same init_latent build the dispatcher needs. dxc maps a DX cbuffer, a t-slot and a
#     u-slot onto the same set 0 binding 0 unless the register classes are shifted, and Vulkan
#     cannot express two resources on one binding. The shifts below are what makes the module
#     dispatchable; lab/spv-dispatch consumes this file.
if err=$(LD_LIBRARY_PATH="$DXC_ROOT/lib" "$DXC" -E init_latent -T cs_6_6 -HV 2021 -spirv \
    -enable-16bit-types -DTSNC_ENTRY_INIT_LATENT=1 "${DEFS[@]}" \
    -fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 20 0 "${INC[@]}" \
    "$SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl" -Fo "$W/dxc_init_latent_dispatch.spv" 2>&1); then
  row "gpu:optimizer/init_latent (dispatchable)" "dxc-$DXC_VERSION" ok "$(stat -c%s "$W/dxc_init_latent_dispatch.spv") bytes, b0/t10/t11/u20"
else
  row "gpu:optimizer/init_latent (dispatchable)" "dxc-$DXC_VERSION" fail "$(printf "%s" "$err" | grep -m1 "error:")"
fi

# 4d. adam, dispatchable, twice: Intel's lerp moments, and the paper-form moments from
#     shim/adam-paper-form.sh. lab/spv-dispatch compares both against Kingma & Ba.
PAPER_SRC="$W/src-adam-paper"
if [ ! -d "$PAPER_SRC/include" ]; then
  mkdir -p "$PAPER_SRC"
  cp -r "$SRC/include" "$PAPER_SRC/include"
  bash "$HERE/shim/adam-paper-form.sh" "$PAPER_SRC" >/dev/null
fi
bash "$HERE/shim/fixed-gradients.sh" "$PAPER_SRC" >/dev/null 2>&1 || true
for variant in intel paper; do
  tree="$SRC"; extra=()
  if [ "$variant" = paper ]; then tree="$PAPER_SRC"; extra=(-DTSNC_ADAM_PAPER_FORM=1); fi
  out="$W/dxc_adam_${variant}_dispatch.spv"
  if err=$(LD_LIBRARY_PATH="$DXC_ROOT/lib" "$DXC" -E adam -T cs_6_6 -HV 2021 -spirv \
      -enable-16bit-types -DTSNC_ENTRY_ADAM=1 "${extra[@]}" "${DEFS[@]}" \
      -fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 20 0 \
      -I"$tree/include/gpu/tsnc_shared" -I"$tree/include/gpu/tsnc_compress" \
      "$tree/include/gpu/tsnc_compress/tsnc_optimizer.hlsl" -Fo "$out" 2>&1); then
    row "gpu:optimizer/adam $variant (dispatchable)" "dxc-$DXC_VERSION" ok "$(stat -c%s "$out") bytes, b0/u20"
  else
    row "gpu:optimizer/adam $variant (dispatchable)" "dxc-$DXC_VERSION" fail "$(printf "%s" "$err" | grep -m1 "error:")"
  fi
done
if err=$(LD_LIBRARY_PATH="$DXC_ROOT/lib" "$DXC" -E adam -T cs_6_6 -HV 2021 -spirv \
    -enable-16bit-types -DTSNC_ENTRY_ADAM=1 -DTSNC_ADAM_PAPER_FORM=1 -DTSNC_GRADIENT_FIXED=1 "${DEFS[@]}" \
    -fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 20 0 \
    -I"$PAPER_SRC/include/gpu/tsnc_shared" -I"$PAPER_SRC/include/gpu/tsnc_compress" \
    "$PAPER_SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl" -Fo "$W/dxc_adam_paper_fixed_dispatch.spv" 2>&1); then
  row "gpu:optimizer/adam paper fixed (dispatchable)" "dxc-$DXC_VERSION" ok "$(stat -c%s "$W/dxc_adam_paper_fixed_dispatch.spv") bytes" "b0/u20"
else
  row "gpu:optimizer/adam paper fixed (dispatchable)" "dxc-$DXC_VERSION" fail "$(printf '%s' "$err" | grep -m1 'error:')"
fi

# 4e. backward, dispatchable, three gradient stores (shim/store-variants.sh): Intel's algorithm
#     on the full wave shim, a waterfall loop, and a plain per-lane compare-exchange.
#     lab/spv-dispatch checks all three against a finite-difference oracle and times them.
for variant in shim waterfall perlane; do
  extra=()
  [ "$variant" = waterfall ] && extra=(-DTSNC_STORE_WATERFALL=1)
  [ "$variant" = perlane ] && extra=(-DTSNC_STORE_PER_LANE=1)
  out="$W/backward_$variant.spv"
  if err=$(LD_LIBRARY_PATH="$DXC_ROOT/lib" "$DXC" -E backward -T cs_6_6 -HV 2021 -spirv \
      -enable-16bit-types -fspv-target-env=vulkan1.2 -DTSNC_SPIRV_SHIM=1 -DTSNC_ENTRY_BACKWARD=1 \
      "${extra[@]}" "${DEFS[@]}" -fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 20 0 -fvk-s-shift 30 0 \
      -I"$SHIM_SRC/include/gpu/tsnc_shared" -I"$SHIM_SRC/include/gpu/tsnc_compress" \
      "$SHIM_SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl" -Fo "$out" 2>&1); then
    nv=""; spirv-dis "$out" 2>/dev/null | grep -q PartitionedNV && nv=", USES NVIDIA-ONLY SPV_NV_shader_subgroup_partitioned"
    row "gpu:optimizer/backward $variant (dispatchable)" "dxc-$DXC_VERSION" ok "$(stat -c%s "$out") bytes$nv"
  else
    row "gpu:optimizer/backward $variant (dispatchable)" "dxc-$DXC_VERSION" fail "$(printf "%s" "$err" | grep -m1 "error:")"
  fi
done

# 4f. backward for training: the hybrid store with LDS-privatized MLP gradients (measured
#     fastest on RDNA4, see lab/spv-dispatch/README.md, stage 5), every depth and activation a preset uses,
#     every output count, and register shifts that leave room for four target textures
#     (t0..t11 -> 10..21, u0..u7 -> 30..37, s0 -> 40). lab/spv-dispatch train loads these.
for depth in 16 32 64; do
  for outputs in 6 9 12; do
    for act in relu silu; do
      out="$W/train_backward_d${depth}_o${outputs}_${act}.spv"
      tdefs=(-DTSNC_FMA_IMPLEMENTATION=1 -DTSNC_FP32=1 "-DTSNC_ACTIVATION_${act^^}=1" \
        -DTSNC_MODEL_LAYER1_IN=$depth -DTSNC_MODEL_LAYER2_IN=$depth -DTSNC_MODEL_LAYER2_OUT=$outputs)
      if err=$(LD_LIBRARY_PATH="$DXC_ROOT/lib" "$DXC" -E backward -T cs_6_6 -HV 2021 -spirv \
          -enable-16bit-types -fspv-target-env=vulkan1.2 -DTSNC_SPIRV_SHIM=1 -DTSNC_STORE_WATERFALL=1 \
          -DTSNC_STORE_HYBRID=1 -DTSNC_STORE_LDS=1 -DTSNC_ENTRY_BACKWARD=1 "${tdefs[@]}" -fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 30 0 -fvk-s-shift 40 0 \
          -I"$SHIM_SRC/include/gpu/tsnc_shared" -I"$SHIM_SRC/include/gpu/tsnc_compress" \
          "$SHIM_SRC/include/gpu/tsnc_compress/tsnc_optimizer.hlsl" -Fo "$out" 2>&1); then
        row "gpu:train backward d$depth o$outputs $act" "dxc-$DXC_VERSION" ok "$(stat -c%s "$out") bytes"
      else
        row "gpu:train backward d$depth o$outputs $act" "dxc-$DXC_VERSION" fail "$(printf "%s" "$err" | grep -m1 "error:")"
      fi
    done
  done
done

# 4g. deterministic training shaders: fixed-point int32 gradient accumulation plus the
#     FIXED_NO_REDUCE per-lane store (see shim/fixed-gradients.sh). Bit-identical runs.
for depth in 16 32 64; do
  for outputs in 6 9 12; do
    for act in relu silu; do
      out="$W/train_backward_d${depth}_o${outputs}_${act}_fixed.spv"
      tdefs=(-DTSNC_FMA_IMPLEMENTATION=1 -DTSNC_FP32=1 "-DTSNC_ACTIVATION_${act^^}=1" \
        -DTSNC_MODEL_LAYER1_IN=$depth -DTSNC_MODEL_LAYER2_IN=$depth -DTSNC_MODEL_LAYER2_OUT=$outputs)
      if err=$(LD_LIBRARY_PATH="$DXC_ROOT/lib" "$DXC" -E backward -T cs_6_6 -HV 2021 -spirv \
          -enable-16bit-types -fspv-target-env=vulkan1.2 -DTSNC_SPIRV_SHIM=1 -DTSNC_STORE_WATERFALL=1 \
          -DTSNC_STORE_HYBRID=1 -DTSNC_STORE_LDS=1 -DTSNC_GRADIENT_FIXED=1 -DTSNC_ENTRY_BACKWARD=1 "${tdefs[@]}" -fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 30 0 -fvk-s-shift 40 0 \
          -I"$SHIM_FIXED/include/gpu/tsnc_shared" -I"$SHIM_FIXED/include/gpu/tsnc_compress" \
          "$SHIM_FIXED/include/gpu/tsnc_compress/tsnc_optimizer.hlsl" -Fo "$out" 2>&1); then
        row "gpu:train backward fixed d$depth o$outputs $act" "dxc-$DXC_VERSION" ok "$(stat -c%s "$out") bytes"
      else
        row "gpu:train backward fixed d$depth o$outputs $act" "dxc-$DXC_VERSION" fail "$(printf '%s' "$err" | grep -m1 'error:')"
      fi
    done
  done
done

# 5. The decoder-side kernel is a library shader with no entry point, so it has no
#    standalone SPIR-V build. This repo already decodes in Rust, so it is recorded as
#    skipped rather than failed.
row "gpu:decompress/inference" "-" skipped "library shader, no entry point; Rust decoder covers inference"

echo
column -t -s $'\t' "$OUT"
echo
printf 'results: %s\n' "$OUT"
