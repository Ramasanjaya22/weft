#!/usr/bin/env bash
# Fetch the one .tsnc fixture from intel/tsnc (Git LFS, 28 MB).
# With --references, also the three 4096^2 source BMPs that `rdtx tsnc-quality`
# compares against (201 MB).
#
# It lands in $NTC_DATA/tsnc/test1.tsnc (./data by default) and stays out of git.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${RDNA_LATENT_DATA:-${NTC_DATA:-$ROOT/data}}"
CLONE="$DATA/upstream-tsnc"
COMMIT=36d994ae983f498a7c32dc63e65a80ea7866103b
FILE=tests/data/test1.tsnc

command -v git-lfs >/dev/null || {
  echo "git-lfs is required (Arch: sudo pacman -S git-lfs)" >&2
  exit 1
}

if [ ! -d "$CLONE/.git" ]; then
  git init -q "$CLONE"
  git -C "$CLONE" remote add origin https://github.com/intel/tsnc.git
fi
git -C "$CLONE" lfs install --local >/dev/null
GIT_LFS_SKIP_SMUDGE=1 git -C "$CLONE" fetch -q --depth 1 origin "$COMMIT"
GIT_LFS_SKIP_SMUDGE=1 git -C "$CLONE" checkout -q "$COMMIT"
INCLUDE="$FILE"
if [ "${1:-}" = "--references" ]; then
  for t in diff norm arm; do
    INCLUDE="$INCLUDE,tests/data/default_mat_0_ref_$t.bmp"
  done
fi
git -C "$CLONE" lfs pull --include "$INCLUDE"

mkdir -p "$DATA/tsnc"
for f in ${INCLUDE//,/ }; do
  cp "$CLONE/$f" "$DATA/tsnc/"
done
ls -l "$DATA/tsnc"
