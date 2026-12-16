#!/usr/bin/env bash
# Split raw/**/*.md into section chunks: chunked/<slug>/NN.md
# Bash + awk only.
set -euo pipefail
C="${CORPUS:-${XDG_CACHE_HOME:-$HOME/.cache}/rdna-corpus}"
rm -rf "$C/chunked"; mkdir -p "$C/chunked"
n=0
for f in "$C"/raw/*.md; do
  slug=$(basename "$f" .md)
  out="$C/chunked/$slug"
  mkdir -p "$out"
  awk -v dir="$out" '
    function flush() {
      if (buf != "" && length(buf) > 80) { f = sprintf("%s/%02d.md", dir, ++k); printf "%s", buf > f; close(f); chunks++ }
      buf = ""
    }
    /^#+ / { flush(); buf = $0 "\n"; next }
    { buf = buf $0 "\n" }
    END { flush(); print chunks+0 }
  ' "$f" > "$out/.count"
  n=$((n + $(cat "$out/.count")))
  rm -f "$out/.count"
done
printf 'chunks: %s across %s documents\n' "$n" "$(ls "$C/chunked" | wc -l)"
