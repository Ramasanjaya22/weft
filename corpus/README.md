# Research corpus

Pinned upstream material this repo is measured against, plus the retrieval harness that keeps it
honest. The point is not to hold a copy of Intel's documentation. The point is that every claim
in `docs/VS-INTEL.md` and `docs/bible/` can be traced to a URL with a sha256, and re-derived
without a cloud key.

## What is in git, and what is not

In git: the manifests, the question set, the URL lists, the scripts. About 40 KB.
Not in git: the fetched markdown (`$CORPUS/raw`, ~1.1 MB) and the section chunks used only for
the shape comparison (`$CORPUS/chunked`, ~4.2 MB). They are reproducible in seconds and their
redistribution terms are not ours to decide.

Default location: `${XDG_CACHE_HOME:-$HOME/.cache}/rdna-corpus`. Override with `CORPUS=`.

## Build it

```sh
corpus/ingest.sh corpus/urls/upstream-api.txt upstream-api   # 258 pages at tag v1.0.0
corpus/ingest.sh corpus/urls/khronos.txt khronos             # the two extensions the kernels use
corpus/refresh.sh                                            # issues, releases, re-eval
corpus/eval2.sh raw                                          # retrieval score
```

Every fetch goes through Firecrawl Local: `engine=local-fetch`, `credits=0`, no Chrome needed for
these hosts (they serve plain text and static HTML). `manifest.tsv` records URL, status, sha256,
byte count, fetch time, engine and credits per document, so a stale or failed page is visible
instead of silent.

## Retrieval, measured

`corpus/questions.tsv` holds 50 questions written *before* the crawl. `eval2.sh` ranks documents
by idf-weighted term match with a title/filename boost, then reports hit@1 and hit@3:

| corpus shape | hit@1 | hit@3 |
|---|---|---|
| one document per URL | 44/50 | 48/50 |
| sections split per heading | 35/50 | 39/50 |

Chunking loses here. These documents are one concept per page, so splitting them separates a
heading from the text that gives it meaning.

The three remaining misses are upstream quirks, not ranking bugs: `TsncActiviationFunction` is
misspelled in Intel's own docs, and `tsncCompressAsync` and the `*ContextCreate` pages are nearly
identical to their siblings.

## Refresh policy

Static material is pinned to tag `v1.0.0` and never refreshed: a moving branch is not ground
truth. Only issues, releases and the Khronos pages are volatile, and `refresh.sh` reports whether
the corpus hash moved. A refresh that reports "corpus unchanged" is the expected outcome.

## Rules this harness follows

- Local routes only (`scrape`, `map`, `parse`). No cloud search, no agent, no credits.
- `robots.txt` respected; nothing private is fetched.
- No Python anywhere. Bash and jq only, so the numbers can be re-derived on a machine without a
  Python toolchain.
