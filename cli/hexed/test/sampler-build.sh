#!/bin/bash
# sampler-build.sh OUT: sampler_test against a static build of llama.cpp (LLAMA: its sources, LLAMA_BUILD: its build folder)
set -euo pipefail; cd "$(dirname "$0")/../../.."; O=${1:?}; mkdir -p "$O"; : "${LLAMA:?sources of llama.cpp}" "${LLAMA_BUILD:?a static build of it}"
g++ -std=c++17 -O2 -Wall -I"$LLAMA/include" -I"$LLAMA/ggml/include" cli/hexed/test/sampler_test.cpp cli/hexed/sampler.cpp -Wl,--start-group "$LLAMA_BUILD"/src/libllama.a "$LLAMA_BUILD"/ggml/src/libggml*.a -Wl,--end-group -fopenmp -ldl -lpthread -lm -o "$O/sampler_test"
