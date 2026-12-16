#!/usr/bin/env bash
# Build the research corpus for this repo from pinned upstream sources.
#
# Corpus layout
#   corpus/            (this directory, in git)  manifests, question set, URL lists, scripts
#   $CORPUS/raw        (outside git) one markdown file per URL + manifest.tsv
#   $CORPUS/chunked    section chunks, only for the shape comparison in eval
#
# Every fetch goes through Firecrawl Local (`firecrawl-local scrape`), which reports
# engine=local-fetch and 0 credits for all of these hosts. Nothing needs a cloud key.
#
# Usage: corpus/ingest.sh <urls.txt> [tag]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C="${CORPUS:-${XDG_CACHE_HOME:-$HOME/.cache}/rdna-corpus}"
LIST="${1:?usage: ingest.sh urls.txt [tag]}"
TAG="${2:-batch}"
OUT="$C/raw"
mkdir -p "$OUT" "$C/chunked" "$C/meta"
BATCH=8

slug() {
  printf '%s' "$1" | sed -E 's|^https?://||; s|[^A-Za-z0-9._/-]|_|g; s|/|__|g; s|\.md$||' | cut -c1-180
}

[ -f "$C/manifest.tsv" ] || printf 'url\tslug\tstatus_http\tsha256\tbytes\tfetched_at\tengine\tcredits_used\ttag\n' > "$C/manifest.tsv"

mapfile -t urls < "$LIST"
total=${#urls[@]}
i=0
while [ "$i" -lt "$total" ]; do
  batch=("${urls[@]:i:BATCH}")
  i=$((i+BATCH))
  out=$(firecrawl-local scrape --browser never -c "$BATCH" --timeout 30000 "${batch[@]}" 2>/dev/null | tail -1)
  if [ -z "$out" ]; then
    for u in "${batch[@]}"; do
      printf '%s\t%s\t0\t-\t0\t%s\t-error\t0\t%s\n' "$u" "$(slug "$u")" "$(date -Is)" "$TAG" >> "$C/manifest.tsv"
    done
    continue
  fi
  # One URL returns a bare object, many return an array. Normalise, then extract the
  # markdown with jq per record: bash strings cannot hold NUL, so no binary round-trip.
  printf '%s' "$out" | jq -c '(if type == "array" then . else [.] end) | .[]' 2>/dev/null |
  while IFS= read -r rec; do
    url=$(printf '%s' "$rec" | jq -r '.data.metadata.sourceURL // .data.metadata.url // ""')
    [ -z "$url" ] && continue
    status=$(printf '%s' "$rec" | jq -r '(.data.metadata.statusCode // 0)|tostring')
    engine=$(printf '%s' "$rec" | jq -r '.data.metadata.engine // ""')
    credits=$(printf '%s' "$rec" | jq -r '(.data.metadata.creditsUsed // 0)|tostring')
    s=$(slug "$url")
    if [ "$status" != "200" ]; then
      printf '%s\t%s\t%s\t-\t0\t%s\t%s\t%s\t%s\n' "$url" "$s" "$status" "$(date -Is)" "${engine:-error}" "${credits:-0}" "$TAG" >> "$C/manifest.tsv"
      continue
    fi
    file="$OUT/$s.md"
    printf '%s' "$rec" | jq -r '.data.markdown // ""' > "$file"
    if [ ! -s "$file" ]; then
      printf '%s\t%s\t%s\t-\t0\t%s\t%s\t%s\t%s\n' "$url" "$s" "$status" "$(date -Is)" "$engine" "$credits" "$TAG" >> "$C/manifest.tsv"
      continue
    fi
    printf '%s\t%s\t200\t%s\t%s\t%s\t%s\t%s\t%s\n' "$url" "$s" "$(sha256sum "$file" | cut -d' ' -f1)" "$(wc -c < "$file")" "$(date -Is)" "$engine" "$credits" "$TAG" >> "$C/manifest.tsv"
  done
done
printf 'ingested: %s urls from %s\n' "$total" "$LIST"
