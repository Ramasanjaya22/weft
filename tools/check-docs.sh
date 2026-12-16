#!/usr/bin/env bash
# Check docs/bible: relative links resolve, backticked paths under crates/ or
# tools/ exist, measured numbers link to reference/numbers.md, and
# reference/cli.md matches tools/gen-cli-ref.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
BIBLE="docs/bible"
fail=0

# 1. Relative links in markdown files.
while IFS= read -r -d '' file; do
  dir="$(dirname "$file")"
  # Extract targets of [text](target) and ![alt](target), ignoring code fences is
  # left to the caller: links in this bible do not appear in code blocks.
  while IFS= read -r target; do
    case "$target" in
      http://*|https://*|mailto:*|'#'*|'') continue ;;
    esac
    path="${target%%#*}"
    if [ ! -e "$dir/$path" ]; then
      echo "MISSING LINK: $file -> $target" >&2
      fail=1
    fi
  done < <(grep -oE '\]\([^)]+\)' "$file" | sed 's/^](//; s/)$//' | sed 's/^<//; s/>$//')
done < <(find "$BIBLE" -name '*.md' -print0)

# 2. Backticked code paths under crates/ or tools/ must exist.
while IFS= read -r -d '' file; do
  while IFS= read -r token; do
    path="${token%%:*}"
    path="${path%%#*}"
    path="${path%,}"
    path="${path%.}"
    if [ ! -e "$ROOT/$path" ]; then
      echo "MISSING CODE PATH: $file -> $path" >&2
      fail=1
    fi
  done < <(grep -oE '`(crates|tools)/[^`]+`' "$file" | tr -d '`' | sort -u)
done < <(find "$BIBLE" -name '*.md' -print0)

# 3. Every measured number must sit on a line that links reference/numbers.md.
#    Matches 1.5 or 1,500 followed by a unit; whole numbers are not checked.
unit='[0-9]+([.,][0-9]+)+ ?(%|(ms|dB|MiB|MB|B|deg)([^[:alnum:]]|$))'
while IFS= read -r hit; do
  echo "UNLINKED NUMBER: $hit" >&2
  fail=1
done < <(grep -rnE --include='*.md' --exclude=numbers.md "$unit" "$BIBLE" |
  grep -vE '\]\([^)]*numbers\.md' || true)

# 4. Generated CLI reference must be current.
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
tools/gen-cli-ref.sh "$tmp" >/dev/null
if ! cmp -s "$tmp" "$BIBLE/reference/cli.md"; then
  echo "CLI REF STALE: run tools/gen-cli-ref.sh" >&2
  fail=1
fi

if [ "$fail" -eq 0 ]; then
  echo "docs check: OK"
fi
exit "$fail"
