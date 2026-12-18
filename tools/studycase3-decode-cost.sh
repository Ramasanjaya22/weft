#!/usr/bin/env bash
# Studycase 3 decode cost: same material (metal_plate_02 2K polyhaven corpus), LOW with MLP normals vs LOW --no-normals + fused NP03. 300 training iterations on purpose: decode time does not depend on trained weights, only on shapes.
set -euo pipefail
cd "$(dirname "$0")/.."
W=$PWD/target/release/weft; M=/mnt/karya/@workspace/ntc-rs/data/corpus/polyhaven/metal_plate_02; O=${O:-/tmp/sc3/dc}; mkdir -p $O
time $W compress --material $M --preset low --iterations 300 --out $O/mp02_low_nrm.tsnc > $O/nrm.log 2>&1
time $W compress --material $M --preset low --iterations 300 --no-normals --out $O/mp02_low_nn.tsnc > $O/nn.log 2>&1
$W normal-plane --data /mnt/karya/@workspace/ntc-rs/data --material metal_plate_02 --method np03 --upgrade-frac 0.10 --out $O/mp02.np | tail -3
$W container pack --tsnc $O/mp02_low_nn.tsnc --plane $O/mp02.np --out $O/mp02.tsncx
ls -l $O
for i in 1 2 3; do
 echo "== nrm run $i"; $W tsnc-bench --file $O/mp02_low_nrm.tsnc --runs 15 2>&1 | grep -E "^\| (plane|mip0)"
 echo "== nn run $i"; $W tsnc-bench --file $O/mp02_low_nn.tsnc --runs 15 2>&1 | grep -E "^\| (plane|mip0)"
 echo "== nn+np03 fused run $i"; $W tsnc-bench --file $O/mp02.tsncx --runs 15 2>&1 | grep -E "^\| (plane|mip0)|NP03|normal"
done
