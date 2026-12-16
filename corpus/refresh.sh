#!/usr/bin/env bash
# Refresh the volatile half of the corpus and re-measure retrieval.
#
# Static half: docs/api at the pinned tag (corpus/urls/upstream-api.txt). Never refreshed;
# a moving branch is not ground truth.
# Volatile half: GitHub issues and releases, plus the Khronos pages we cite.
#
# Usage: corpus/refresh.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C="${CORPUS:-${XDG_CACHE_HOME:-$HOME/.cache}/rdna-corpus}"
REPO="intel/tsnc"
UA="rdna-latent-corpus/0.1"
mkdir -p "$C"/{raw,chunked,meta}
cd "$C"
[ -f manifest.tsv ] || printf 'url\tslug\tstatus_http\tsha256\tbytes\tfetched_at\tengine\tcredits_used\ttag\n' > manifest.tsv
before=$(sha256sum raw/*.md 2>/dev/null | sort -k2 | sha256sum | cut -d' ' -f1)

echo "== github api: issues and releases"
curl -s -A "$UA" "https://api.github.com/repos/$REPO/issues?state=all&per_page=30" > meta/issues.json
curl -s -A "$UA" "https://api.github.com/repos/$REPO/releases" > meta/releases.json
{ echo "# $REPO issues (GitHub API)"; echo; echo "Source: https://api.github.com/repos/$REPO/issues?state=all"; echo;
  jq -r '.[] | "## #\(.number) \(.title) [\(.state)]", "", (.body // "")' meta/issues.json; } > raw/github.com__intel__tsnc__issues.md
{ echo "# $REPO releases (GitHub API)"; echo; echo "Source: https://api.github.com/repos/$REPO/releases"; echo;
  jq -r '.[] | "- tag `\(.tag_name)` published \(.published_at)"' meta/releases.json; } > raw/github.com__intel__tsnc__releases.md
for f in issues releases; do
  p=raw/github.com__intel__tsnc__$f.md
  printf 'https://api.github.com/repos/%s/%s\t%s\t200\t%s\t%s\t%s\tgithub-api\t0\tgithub-api\n' \
    "$REPO" "$f" "github.com__intel__tsnc__$f" "$(sha256sum "$p" | cut -d' ' -f1)" "$(wc -c < "$p")" "$(date -Is)" >> manifest.tsv
done

echo "== khronos spec pages"
bash "$HERE/ingest.sh" "$HERE/urls/khronos.txt" khronos | tail -1

echo "== rebuild chunks"
bash "$HERE/chunk.sh"

after=$(sha256sum raw/*.md 2>/dev/null | sort -k2 | sha256sum | cut -d' ' -f1)
if [ "$before" = "$after" ]; then
  echo "corpus unchanged: $after"
else
  echo "corpus changed: $before -> $after"
fi

echo "== eval"
bash "$HERE/eval2.sh" raw | tail -1
bash "$HERE/eval2.sh" chunked | tail -1
