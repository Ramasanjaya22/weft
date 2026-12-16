#!/usr/bin/env bash
# Fetch and verify the pinned benchmark corpus into the gitignored data dir.
#
#   tools/fetch-bench-data.sh [manifest]
#
# Every download is pinned in tools/corpus-manifest.tsv (source, asset id,
# map, URL, md5/sha256, size). Data lands under ${RDNA_LATENT_DATA:-${NTC_DATA:-<repo>/data}}/corpus
# and is never committed. Poly Haven requires a unique User-Agent; ambientCG
# zips are unpacked beside their verified archive.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${RDNA_LATENT_DATA:-${NTC_DATA:-$ROOT/data}}"
CORPUS="$DATA/corpus"
MANIFEST="${1:-$ROOT/tools/corpus-manifest.tsv}"
UA="ntc-corpus-bench/0.1 (https://github.com/Ramasanjaya22/ntc-rs; local benchmark)"

command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
command -v unzip >/dev/null || { echo "unzip is required" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "manifest not found: $MANIFEST" >&2; exit 1; }

mkdir -p "$CORPUS"
fetched=0
skipped=0
total_bytes=0

verify() {
  local file="$1" checksum="$2" bytes="$3"
  local kind="${checksum%%:*}"
  local want="${checksum#*:}"
  local actual
  case "$kind" in
    md5) actual="$(md5sum "$file" | cut -d' ' -f1)" ;;
    sha256) actual="$(sha256sum "$file" | cut -d' ' -f1)" ;;
    *) echo "unknown checksum kind '$kind' in manifest" >&2; return 1 ;;
  esac
  if [ "$actual" != "$want" ]; then
    echo "checksum mismatch for $file: want $kind:$want, got $kind:$actual" >&2
    return 1
  fi
  local size
  size="$(stat -c %s "$file")"
  if [ "$size" != "$bytes" ]; then
    echo "size mismatch for $file: want $bytes, got $size" >&2
    return 1
  fi
}

download() {
  local url="$1" out="$2"
  local tmp="$out.part"
  mkdir -p "$(dirname "$out")"
  echo "fetching $url"
  curl --fail --location --retry 5 --retry-delay 2 --silent --show-error \
    -H "User-Agent: $UA" "$url" -o "$tmp"
  mv "$tmp" "$out"
}

first=1
while IFS=$'\t' read -r source asset_id category resolution map url checksum bytes dest; do
  if [ "$first" = 1 ]; then
    first=0
    if [ "$source" = "source" ]; then
      continue
    fi
  fi
  case "$source" in
    polyhaven)
      target="$CORPUS/$dest"
      if [ -f "$target" ]; then
        verify "$target" "$checksum" "$bytes"
        skipped=$((skipped + 1))
      else
        download "$url" "$target"
        verify "$target" "$checksum" "$bytes"
        fetched=$((fetched + 1))
      fi
      total_bytes=$((total_bytes + bytes))
      ;;
    ambientcg)
      dir="$CORPUS/$dest"
      zipname="$(basename "$url")"
      zip="$dir/$zipname"
      mkdir -p "$dir"
      if [ -f "$zip" ]; then
        verify "$zip" "$checksum" "$bytes"
        skipped=$((skipped + 1))
      else
        download "$url" "$zip"
        verify "$zip" "$checksum" "$bytes"
        fetched=$((fetched + 1))
      fi
      if [ ! -f "$dir/${asset_id}_${resolution^^}-JPG_Color.jpg" ]; then
        unzip -qo "$zip" -d "$dir"
      fi
      total_bytes=$((total_bytes + bytes))
      ;;
    *)
      echo "unknown source '$source' for asset '$asset_id'" >&2
      exit 1
      ;;
  esac
done < "$MANIFEST"

echo "corpus ready at $CORPUS"
echo "  manifest files: $((fetched + skipped)) ($fetched fetched, $skipped already present)"
echo "  pinned archive/file bytes: $total_bytes"
du -sh "$CORPUS"
