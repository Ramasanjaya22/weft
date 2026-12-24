#!/bin/bash
W=/mnt/karya/@workspace/ntc-rs/target/release/weft
cd /tmp/sc4
run(){ name=$1; mat=$2; shift 2; s=$(date +%s.%N); $W import --material $mat --out out/$name.tsncx "$@" > out/$name.log 2>&1; rc=$?; e=$(date +%s.%N); echo "$name rc=$rc wall=$(python3 -c "print(round($e-$s,2))") args=$*" | tee -a out/times4k.txt; }
run bark4k_preview /tmp/bench_corpus_4k/bark_willow/raw --preset preview
run bark4k_low_it1000 /tmp/bench_corpus_4k/bark_willow/raw --preset low --iterations 1000
run bark4k_low /tmp/bench_corpus_4k/bark_willow/raw --preset low
