#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hexed-env.sh"; need GGML_SRC
# builds test/sc3_quasar (host tool)
cd "$(dirname "$0")/.."; G=$GGML_SRC
gcc -O2 -fopenmp -Wall -Wno-unused-function -Wno-unused-variable -Wno-unused-const-variable -I $G/include -I $G/src -I candidate/engine/sc2 -o test/sc3_quasar candidate/engine/sc2/{sc3_quasar_main,sc3_repack,sc2_loader}.c m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread
