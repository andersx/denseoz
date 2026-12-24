#!/usr/bin/env bash
# The table in the README: ./run_bench.sh [bench_denseoz binary] > results.csv     (about 4 minutes)
B=${1:-$(dirname "$0")/../build/bench_denseoz}
echo "routine,n,k,decades,method,seconds,tflops,extra_gb,err_median,err_max,note"
for n in 4096 8192 16384 24576; do
  for r in symm syr2k trmm potrf potrs trtri potri; do
    "$B" $r $n 4096 native,nvidia,0,63,55 3 || true
  done
done
