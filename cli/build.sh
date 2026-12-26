#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT CDSPRPC_DIR
# build.sh OUT [mock]: host_engine for both attention caches (q8, bf16). Without mock it links the pinned libcdsprpc 1.0.10.
# IFACE = folder with the generated sc3session_iface.h and engine_iface_stub.c of an engine build.
set -euo pipefail; cd "$(dirname "$0")/.."; O=$1; mkdir -p "$O"; : "${SDK:=$HEXAGON_SDK_ROOT}" "${RPC:=$CDSPRPC_DIR}"
: "${IFACE:=${HEXED_IFACE:?set IFACE or HEXED_IFACE, see local.env.example}}"
[[ $(sha256sum < "$RPC/libcdsprpc.so") == 6523ac7d* ]] || { echo "build: libcdsprpc is not the pinned 1.0.10"; exit 2; }
I=(-I"$IFACE" -Icandidate/engine/sc2 -I"$SDK/incs" -I"$SDK/incs/stddef" -Icli); V=(-Icli/shim -Icli/vendor -Icli/vendor/include -Icli)
A=(); FO=(); if [[ ${ALLFMT:-0} == 1 ]]; then A=(-DSC3_ALL_FORMATS=1); fi
p=(); g++ -std=c++17 -O2 -Wall -Wextra "${V[@]}" -c cli/he_vocab.cpp -o "$O/he_vocab.o" & p+=($!)
for f in llama-vocab unicode unicode-data; do g++ -std=c++17 -O2 -w "${V[@]}" -c cli/vendor/$f.cpp -o "$O/$f.o" & p+=($!); done
for x in "${p[@]}"; do wait "$x"; done
gcc -O2 -w "${I[@]}" -c "$IFACE/engine_iface_stub.c" -o "$O/iface.o"
if [[ ${2:-} == mock ]]; then gcc -O2 -Wall "${I[@]}" -DSC3_ACTB_B=1 -DSC3_LIVE_SEQ1024=1 -DSC3_P3_LIVE=1 ${UDEFS:-} -c cli/test/mock_dsp.c -o "$O/mock.o"; L=("$O/mock.o"); else L=("$O/iface.o" -L"$RPC" -l:libcdsprpc.so -Wl,-rpath,"$RPC"); fi
K="q8 bf16"; U=(); if [[ ${UNIVERSAL:-0} == 1 ]]; then K=q8; read -ra U <<< "${UDEFS:?the defines of the combined library}"; fi # same header layout as the library
for k in $K; do Q=(-DSC3_ACTB_B=1 -DSC3_P3_LIVE=1 -DSC3_LIVE_SEQ1024=1 -DSC3_M5_PREFILL=1); [[ $k == q8 ]] && Q+=(-DSC3_M6_KV_Q8=1); Q+=("${A[@]}" "${U[@]}")
  if [[ ${ALLFMT:-0} == 1 ]]; then bash candidate/engine/sc2/build_fmt_host.sh "$O/fmt-$k.o" "${Q[@]}"; FO=("$O/fmt-$k.o"); fi
  if [[ ${UNIVERSAL:-0} == 1 ]]; then for f in sc3_repack sc2_loader; do gcc -std=gnu11 -O2 -w -c candidate/engine/sc2/$f.c -o "$O/$f.o"; FO+=("$O/$f.o"); done; fi
  gcc -std=gnu11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter "${Q[@]}" "${I[@]}" -c cli/host_engine.c -o "$O/host_engine-$k.o"
  g++ -o "$O/host_engine-$k" "$O/host_engine-$k.o" "${FO[@]}" "$O"/{he_vocab,llama-vocab,unicode,unicode-data}.o "${L[@]}" -ldl -lpthread -lm; done
! ldd "$O/host_engine-q8" | grep -i libllama
