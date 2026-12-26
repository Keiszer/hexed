#!/bin/bash
# build-brew.sh OUT LLAMA LLAMA_BUILD: hexed-brew, after build.sh OUT. LLAMA: source of llama.cpp b12977, LLAMA_BUILD: a static build of it (not position-independent, so neither is this program).
set -euo pipefail; cd "$(dirname "$0")/../.."; O=$(realpath "$1"); L=$(realpath "$2"); B=$(realpath "$3")
g++ -std=c++17 -O2 -Wall -Wextra -Wno-misleading-indentation -fstack-protector-strong -D_GLIBCXX_ASSERTIONS -Icli/hexed -isystem cli/quasar/vendor-jinja -isystem "$L/include" -isystem "$L/ggml/include" -isystem "$L/common" -c cli/hexed/brew.cpp -o "$O/brew.o"
g++ -no-pie -Wl,-z,relro,-z,now -o "$O/hexed-brew" "$O"/{brew,settings,sandbox,model_info}.o "$B/common/libllama-common.a" "$B/common/libllama-common-base.a" "$B/src/libllama.a" "$B/ggml/src/libggml.a" "$B/ggml/src/libggml-cpu.a" "$B/ggml/src/libggml-base.a" -fopenmp -ldl -lpthread -lm
