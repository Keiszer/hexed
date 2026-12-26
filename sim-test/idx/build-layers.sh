#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT CDSPRPC_DIR LLAMA_BUILD
# build-layers.sh ENGINE_BUILD OUT: the layer test program with a 4,096-token cache, from the repository root
set -e; B=$(realpath $1); SDK=$HEXAGON_SDK_ROOT; RPC=$CDSPRPC_DIR; G=$LLAMA_BUILD; D=candidate/engine/sc2
D=candidate/engine/sc2; . "$HEXED_ROOT/cli/quasar/common-switches.sh"
F=(); for x in $COMMON SC3_MULTI_ARENA=1 SC3_MULTI_PD_EXTVA=1 SC3_SESSION_YIELD=1 $(printf 'SC3_QWEN4_%s=1 ' GDN GDN_TOKENLOOP GDN_OPT MOE MOE_TOKENLOOP MOE_POOL FA QSA QSA_HVX MIXED LEAN_CACHE HC CHAIN QUASAR PLE) SC3_ALL_FORMATS=1 ${PROF:+SC3_QK_PROF=1}; do F+=("-D$x"); done
I=(-I"$B/dsp" -I$D -Icli/quasar -Icli/ssd-awake -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$G/include"); X=()
gcc -std=gnu11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter "${F[@]}" -DKV_CAP=4096u "${I[@]}" $D/sc3_quasar_dev_main.c $B/sc3session_iface_stub.o $B/sc3_repack.o $B/sc2_loader.o -L$G/lib -Wl,-rpath,$G/lib -lggml-cpu -lggml-base -L$RPC -l:libcdsprpc.so -Wl,-rpath,$RPC -ldl -lpthread -lm -o $2
