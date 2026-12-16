#!/usr/bin/env bash
# Retrieval eval v2: title-weighted idf over a flattened corpus. Bash + awk only.
# usage: eval2.sh raw|chunked [questions.tsv]
#
# One TSV row per document: docid \t title \t body.
# title = filename tokens + first heading; body = rest, breadcrumb line dropped.
set -uo pipefail
C="${CORPUS:-${XDG_CACHE_HOME:-$HOME/.cache}/rdna-corpus}"
SHAPE="${1:?usage: eval2.sh raw|chunked}"
Q="${2:-$(dirname "${BASH_SOURCE[0]}")/questions.tsv}"
flat=$(mktemp); ranked=$(mktemp); trap 'rm -f "$flat" "$ranked"' EXIT

if [ "$SHAPE" = raw ]; then
  for f in "$C"/raw/*.md; do
    id=$(basename "$f" .md)
    title="$(basename "$f" .md) $(grep -m1 '^#' "$f" | sed 's/^#*//')"
    body=$(grep -v '^\[Intel(R) TSNC SDK Documentation\]' "$f" | tr '\n' ' ')
    printf '%s\t%s\t%s\n' "$id" "$title" "$body" >> "$flat"
  done
else
  for d in "$C"/chunked/*/; do
    id=$(basename "$d")
    title="$(grep -h -m1 '^#' "$d"*.md 2>/dev/null | sed 's/^#*//' | tr '\n' ' ')"
    body=$(cat "$d"*.md 2>/dev/null | tr '\n' ' ')
    printf '%s\t%s\t%s\n' "$id" "$title" "$body" >> "$flat"
  done
fi

awk -F'\t' -v qfile="$Q" -v out="$ranked" -v shape="$SHAPE" '
function count(text, term,   copy, n) { copy = text; n = gsub(term, "X", copy); return n }
BEGIN {
  while ((getline line < qfile) > 0) {
    split(line, f, "\t")
    if (f[1] == "") continue
    nq++
    qid[nq] = f[1]; qexpect[nq] = f[3]; qterms[nq] = f[4]
    nt = split(f[4], ts, " ")
    for (i = 1; i <= nt; i++) vocab[tolower(ts[i])] = 1
  }
}
{
  nd++
  did[nd] = $1
  ttl[nd] = tolower($2)
  bdy[nd] = tolower($3)
  all[nd] = ttl[nd] " " bdy[nd]
}
END {
  for (t in vocab) {
    df = 0
    for (d = 1; d <= nd; d++) if (index(all[d], t) > 0) df++
    idf[t] = (df == 0) ? 0 : log(nd / df) + 1
    if (df == 0) print "unmatched term: " t > "/dev/stderr"
  }
  for (q = 1; q <= nq; q++) {
    delete score
    n = split(qterms[q], ts, " ")
    for (i = 1; i <= n; i++) {
      t = tolower(ts[i]); w = idf[t]
      if (w == 0) continue
      for (d = 1; d <= nd; d++) {
        bc = count(bdy[d], t); if (bc > 4) bc = 4
        tc = count(ttl[d], t)
        score[d] += w * (bc + 5 * (tc > 0 ? 1 : 0))
      }
    }
    printf "" > out
    for (d = 1; d <= nd; d++) if (score[d] > 0) printf "%.4f\t%s\n", score[d], did[d] > out
    close(out)
    k = 0; best1 = ""; in3 = 0
    cmd = "sort -rn " out " | head -3 | cut -f2"
    while ((cmd | getline r) > 0) { k++; if (k == 1) best1 = r; if (substr(r,1,180) == substr(qexpect[q],1,180)) in3 = 1 }
    close(cmd)
    if (substr(best1,1,180) == substr(qexpect[q],1,180)) hit1++
    if (in3) hit3++
    printf "%s hit1=%-3s hit3=%-3s top1=%s\n", qid[q], (substr(best1,1,180) == substr(qexpect[q],1,180) ? "yes" : "no"), (in3 ? "yes" : "no"), substr(best1, 1, 72)
  }
  printf "\nshape=%s docs=%d questions=%d hit@1=%d/%d hit@3=%d/%d\n", shape, nd, nq, hit1, nq, hit3, nq
}
' "$flat"
