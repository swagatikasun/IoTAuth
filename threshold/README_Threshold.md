# Threshold decryption benchmark

`bench_threshold.cpp` measures tau-out-of-n and n-out-of-n threshold decryption
of one masked batch with OpenFHE 1.3.1. It confirms that the per-party partial
decryption is the same in both settings and reports the one-time Shamir
reconstruction cost. See Supplementary Section S-X (Table S18) of the paper.

Build and run (OpenFHE 1.3.1 installed at $OPENFHE, default /usr/local):

    OPENFHE=/opt/openfhe ./run.sh

Or one committee size at a time:

    g++ -O2 -std=c++17 -fopenmp bench_threshold.cpp -o bench \
      -I$OPENFHE/include/openfhe -I$OPENFHE/include/openfhe/core \
      -I$OPENFHE/include/openfhe/pke -I$OPENFHE/include/openfhe/binfhe \
      -I$OPENFHE/include/openfhe/cereal \
      -L$OPENFHE/lib -lOPENFHEpke -lOPENFHEcore -lOPENFHEbinfhe -Wl,-rpath,$OPENFHE/lib
    LD_LIBRARY_PATH=$OPENFHE/lib ./bench <n> <reps> <ring>   # e.g. ./bench 7 5 32768
