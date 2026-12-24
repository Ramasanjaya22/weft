#!/bin/bash
W=/mnt/karya/@workspace/ntc-rs/target/release/weft
cd /tmp/sc4
run(){ name=$1; mat=$2; shift 2; s=$(date +%s.%N); $W import --material $mat --out out/$name.tsncx "$@" > out/$name.log 2>&1; rc=$?; e=$(date +%s.%N); echo "$name rc=$rc wall=$(python3 -c "print(round($e-$s,2))") args=$*" | tee -a out/times.txt; }
run bark2k_preview bark2k --preset preview
run bark2k_low_it1000 bark2k --preset low --iterations 1000
run bark2k_low_it3000 bark2k --preset low --iterations 3000
run bark2k_low bark2k --preset low
run bark2k_medium bark2k --preset medium
run metal2k_preview metal2k --preset preview
run metal2k_low metal2k --preset low
