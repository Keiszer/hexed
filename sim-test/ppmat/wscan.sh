#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need GGML_SRC HEXED_LLAMA_ROOT
# wscan.sh OUT NAME [STEP]: how exact a matrix of all blocks is with weights as bytes, by several ways to round them (wscan.c). CPU only.
H=$(cd "$(dirname "$0")" && pwd); O=${1:?}; mkdir -p $O; W=$H/../../candidate/engine; T=$HEXED_LLAMA_ROOT; G=$GGML_SRC
sed "s/^int main(/static int ref_main(/" $H/../moeq/moeq_ref.c > $O/ref_body.c; gcc -O2 -march=native -w -fopenmp -I $O -I $G/include -I $G/src -I $W/sc2 -o $O/wscan $H/wscan.c $W/sc2/{sc3_repack,sc2_loader}.c $H/../../m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread && $O/wscan ${FILE:-$T/models/quasar-swift-iq3s/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf} $2 ${3:-16}
