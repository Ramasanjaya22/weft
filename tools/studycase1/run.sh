#!/usr/bin/env bash
# Studycase 1 asset-pack summary regenerator.
#
#   tools/studycase1/run.sh --quick   # reuse cached codec sizes, seconds
#   tools/studycase1/run.sh           # re-measure the weft family (~5 min, CPU only)
#   tools/studycase1/run.sh --dds-codec   # also re-compress the DDS caches (long)
#
# Needs: zstd, Oodle (`/tmp/oodle-bench/oodlebench`, override with OODLEBENCH),
# a built `weft` binary (target/release/weft or $WEFT_BIN), python3 + numpy.
# The 4K corpus and the pre-trained RDO-4 bundles are read from /tmp/bench_corpus_4k
# and ~/.cache/weft-bench/rdo4 (override with --corpus / --work).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python3 tools/studycase1/regen.py "$@"
