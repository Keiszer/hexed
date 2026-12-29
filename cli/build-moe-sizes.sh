#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT CDSPRPC_DIR LLAMA_BUILD
# build-moe-sizes.sh OUT ENGINE_BUILD [mock]: the DSP test for MoE layers of other sizes; the engine must have SC3_MOE_ANY
set -euo pipefail; O=$(realpath "$1"); B=$(realpath "$2"); cd "$(dirname "$0")/.."; SDK=$HEXAGON_SDK_ROOT; RPC=$CDSPRPC_DIR; G=$LLAMA_BUILD; D=candidate/engine/sc2
[[ $(sha256sum < "$RPC/libcdsprpc.so") == 6523ac7d* ]]; . "$HEXED_ROOT/cli/quasar/common-switches.sh"
F=(); for x in $COMMON SC3_MULTI_ARENA=1 SC3_MULTI_PD_EXTVA=1 SC3_SESSION_YIELD=1 $(printf 'SC3_QWEN4_%s=1 ' GDN GDN_TOKENLOOP GDN_OPT MOE MOE_TOKENLOOP MOE_POOL FA QSA QSA_HVX MIXED LEAN_CACHE HC CHAIN QUASAR PLE) SC3_ALL_FORMATS=1 $(grep -qE '^SC3_STEPS:BOOL=(ON|1)$' "$B/dsp/CMakeCache.txt" && echo SC3_STEPS=1); do F+=("-D$x"); done
if [[ ${3:-} == mock ]]; then L=("$O/mock.o" -fopenmp); F+=(-DMOCK_QUASAR=1); else L=("$B/sc3session_iface_stub.o" -L"$RPC" -l:libcdsprpc.so -Wl,-rpath,"$RPC"); fi
gcc -std=gnu11 -O2 -w "${F[@]}" -I"$B/dsp" -I$D -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$G/include" -o "$O/moe_sizes" $D/sc3_moe_sizes_main.c "$O"/{sc3_repack,sc2_loader}.o "${L[@]}" -L"$G/lib" -Wl,-rpath,"$G/lib" -lggml-cpu -lggml-base -lm -lpthread
