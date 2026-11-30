#!/usr/bin/env bash
set -e
P=${OPENFHE:-/usr/local}
g++ -O2 -std=c++17 -fopenmp bench_threshold.cpp -o bench \
  -I$P/include/openfhe -I$P/include/openfhe/core -I$P/include/openfhe/pke \
  -I$P/include/openfhe/binfhe -I$P/include/openfhe/cereal \
  -L$P/lib -lOPENFHEpke -lOPENFHEcore -lOPENFHEbinfhe -Wl,-rpath,$P/lib
export LD_LIBRARY_PATH=$P/lib:$LD_LIBRARY_PATH
for N in 4 7 13 31; do ./bench $N 5 32768; done | tee ../results/threshold_tau_vs_n.log
