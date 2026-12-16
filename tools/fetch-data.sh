#!/usr/bin/env bash
# Fetch the reference assets from Intel's archived NTC sample.
#
# The data is Git LFS and stays out of git (see .gitignore). Tests and the CLI
# resolve it from $NTC_DATA, then ./data, then <workspace>/data.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${RDNA_LATENT_DATA:-${NTC_DATA:-$ROOT/data}}"
CLONE="$DATA/upstream"
REPO="https://github.com/GameTechDev/TextureSetNeuralCompressionSample.git"

command -v git >/dev/null || { echo "git is required" >&2; exit 1; }
command -v git-lfs >/dev/null || {
  echo "git-lfs is required (Arch: sudo pacman -S git-lfs)" >&2
  exit 1
}

mkdir -p "$DATA"
if [ ! -d "$CLONE/.git" ]; then
  echo "cloning upstream into $CLONE"
  git clone --depth 1 "$REPO" "$CLONE"
else
  echo "reusing $CLONE"
fi

cd "$CLONE"
git lfs install --local >/dev/null
echo "pulling models/michel (this is ~590 MiB)"
git lfs pull --include 'models/michel/**'

# Expose the expected layout: <data>/models/michel.
mkdir -p "$DATA/models"
if [ ! -e "$DATA/models/michel" ]; then
  ln -s "$CLONE/models/michel" "$DATA/models/michel"
fi

echo "data ready:"
find -L "$DATA/models/michel" -maxdepth 2 -type f -printf '  %10s  %p\n' | sort -k2
