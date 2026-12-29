#!/bin/bash
# build-steps.sh OUT ENGINE_BUILD: steps_gen against an engine build made with SC3_STEPS=1. The switches and paths are those of build-quasar.sh, taken from there.
# For development and tests; hexed-engine, hexed's program for all models, comes from HEXED=1 build-quasar.sh.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT CDSPRPC_DIR LLAMA_BUILD
set -euo pipefail; [[ ${HEXED:-} != 1 ]] || { echo "build: hexed-engine is one program for all models: HEXED=1 cli/quasar/build-quasar.sh OUT ENGINE_BUILD"; exit 2; }; mkdir -p "$1"; O=$(realpath "$1"); B=$(realpath "$2"); cd "$(dirname "$0")/../.."; : "${SDK:=$HEXAGON_SDK_ROOT}" "${RPC:=$CDSPRPC_DIR}" "${G:=$LLAMA_BUILD}"
grep -qE '^SC3_STEPS:BOOL=(ON|1)$' "$B/dsp/CMakeCache.txt" || { echo "build: needs an engine build with SC3_STEPS=1"; exit 2; }
q=cli/quasar/build-quasar.sh; for k in '^has\(\)' '^: "\$\{TWO_TOK' '^QSA=' '^D=candidate' '^F=\(' '^I=\('; do [ "$(grep -cE "$k" $q)" = 1 ] || { echo "build: $q has changed: $k"; exit 2; }; l=$(grep -E "$k" $q); eval "$l"; done
V=(-Icli/shim -Icli/vendor -Icli/vendor/include -Icli/quasar); p=()
g++ -std=c++17 -O2 -w "${V[@]}" -c cli/quasar/he_vocab.cpp -o "$O/he_vocab.o" & p+=($!); for f in llama-vocab unicode unicode-data; do [ -s "$O/$f.o" ] || { g++ -std=c++17 -O2 -w "${V[@]}" -c cli/vendor/$f.cpp -o "$O/$f.o" & p+=($!); }; done
OPT="-O3 -march=armv8.2-a -fno-math-errno" UNIT=sc3_quasar_load KEEP="sc3_ql_*" bash $D/build_fmt_host.sh "$O/quasar_load.o" "${F[@]}" & p+=($!)
for f in $D/sc3_repack $D/sc2_loader cli/model_info cli/model_steps; do gcc -std=gnu11 -O2 -w -c $f.c -o "$O/$(basename $f).o" & p+=($!); done
gcc -std=gnu11 -O2 -Wall -Wextra -Wno-unused-parameter "${F[@]}" -DSC3_STEPS=1 "${I[@]}" -c cli/steps/steps_gen.c -o "$O/steps_gen.o" & p+=($!); for x in "${p[@]}"; do wait "$x"; done
cp "$B"/libsc3session-v*.so "$O/"; g++ -o "$O/steps_gen" "$O"/{steps_gen,quasar_load,sc3_repack,sc2_loader,model_info,model_steps,he_vocab,llama-vocab,unicode,unicode-data}.o "$B/sc3session_iface_stub.o" -L"$RPC" -l:libcdsprpc.so -Wl,-rpath,"${RUN_LIBS:-$RPC}" -L"$G/lib" -Wl,-rpath,"${RUN_LIBS:-$G/lib}" -lggml-cpu -lggml-base -ldl -lpthread -lm
