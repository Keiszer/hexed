#!/bin/bash
# build-quasar.sh OUT ENGINE_BUILD [mock]: quasar_gen against an engine build made with SC3_QWEN4_PLE=1 and SC3_MULTI_PD_EXTVA=1. mock: the CPU stand-in, not the DSP library.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT CDSPRPC_DIR LLAMA_BUILD
set -euo pipefail; mkdir -p "$1"; O=$(realpath "$1"); B=$(realpath "$2"); cd "$(dirname "$0")/../.."; : "${SDK:=$HEXAGON_SDK_ROOT}" "${RPC:=$CDSPRPC_DIR}" "${G:=$LLAMA_BUILD}"
[[ $(sha256sum < "$RPC/libcdsprpc.so") == 6523ac7d* ]] || { echo "build: libcdsprpc is not the pinned 1.0.10"; exit 2; }
# two tokens a request and prompt batches: as the engine was built, unless TWO_TOK or PP_BATCH is given (1, or empty for without)
has() { grep -qE "^SC3_$1:BOOL=(ON|1)$" "$B/dsp/CMakeCache.txt"; }
: "${TWO_TOK=$(has TWO_TOK && echo 1)}"; : "${PP_BATCH=$([[ -n $TWO_TOK ]] && has PP_BATCH && echo 1)}"
# an engine without the switch would silently skip every second token
[[ -z ${TWO_TOK:-} ]] || grep -qE '^SC3_TWO_TOK:BOOL=(ON|1)$' "$B/dsp/CMakeCache.txt" || { echo "build: TWO_TOK=1 needs an engine build with SC3_TWO_TOK=1"; exit 2; }
[[ -z ${PP_BATCH:-} ]] || { [[ -n ${TWO_TOK:-} ]] && grep -qE '^SC3_PP_BATCH:BOOL=(ON|1)$' "$B/dsp/CMakeCache.txt"; } || { echo "build: PP_BATCH=1 needs TWO_TOK=1 and an engine build with SC3_PP_BATCH=1"; exit 2; }
QSA=; grep -qE '^SC3_QWEN4_QSA_ATTN:BOOL=(ON|1)$' "$B/dsp/CMakeCache.txt" && QSA=1 # TEST_DEFS="ST_MAX=5000000ull PRE_WIN=4u": limits small enough to test; contexts above 2,048 tokens only with the engine's sparse attention
V=(-Icli/shim -Icli/vendor -Icli/vendor/include -Icli/quasar); J=(-Icli/quasar/vendor-jinja -Icli/quasar -Icli/vendor/include); p=()
cc() { [ "$O/$1" -nt "$2" ] && [ "$O/$1" -nt cli/quasar/he_vocab.h ] && [ "$O/$1" -nt cli/quasar/he_chat.h ] && return; local o=$1 f=$2; shift 2; "$@" -c "$f" -o "$O/$o" & p+=($!); if ((${#p[@]} >= 4)); then wait "${p[0]}"; p=("${p[@]:1}"); fi; }
cc he_vocab.o cli/quasar/he_vocab.cpp g++ -std=c++17 -O2 -Wall -Wextra "${V[@]}"; cc he_chat.o cli/quasar/he_chat.cpp g++ -std=c++17 -O2 -Wall -Wextra "${J[@]}"
for f in llama-vocab unicode unicode-data; do cc $f.o cli/vendor/$f.cpp g++ -std=c++17 -O2 -w "${V[@]}"; done
for f in json unicode; do cc j-$f.o cli/quasar/vendor-jinja/$f.cpp g++ -std=c++17 -O2 -w "${J[@]}"; done
for f in lexer parser runtime string value; do cc j-jinja-$f.o cli/quasar/vendor-jinja/jinja/$f.cpp g++ -std=c++17 -O2 -w "${J[@]}"; done
for x in "${p[@]}"; do wait "$x"; done
D=candidate/engine/sc2; . "$HEXED_ROOT/cli/quasar/common-switches.sh"
F=(); for x in $COMMON SC3_MULTI_ARENA=1 SC3_MULTI_PD_EXTVA=1 SC3_SESSION_YIELD=1 $(printf 'SC3_QWEN4_%s=1 ' GDN GDN_TOKENLOOP GDN_OPT MOE MOE_TOKENLOOP MOE_POOL FA QSA QSA_HVX MIXED LEAN_CACHE HC CHAIN QUASAR PLE) SC3_ALL_FORMATS=1 ${PROF:+SC3_QK_PROF=1} ${QSA:+SC3_QWEN4_QSA_ATTN=1} ${TEST_DEFS:-} ${TWO_TOK:+SC3_TWO_TOK=1} ${PP_BATCH:+SC3_PP_BATCH=1} ${PP_PROF:+SC3_PP_PROF=1} $(has STEPS && echo SC3_STEPS=1) $(has DFLASH2 && echo SC3_DFLASH2=1) $({ [[ ${S_LEAN:-} == 1 ]] || has S_LEAN; } && echo SC3_S_LEAN=1) $({ [[ ${DF2_OWN:-} == 1 ]] || has DF2_OWN; } && echo SC3_DF2_OWN=1); do F+=("-D$x"); done # TWO_TOK=1: allows QUASAR_PAIRS, needs an engine build with SC3_TWO_TOK=1
I=(-I"$B/dsp" -I$D -Icli/quasar -Icli/ssd-awake -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$G/include"); X=()
gcc -std=gnu11 -O2 -w -c $D/sc3_repack.c -o "$O/sc3_repack.o"; gcc -std=gnu11 -O2 -w -c $D/sc2_loader.c -o "$O/sc2_loader.o" # the engine build may predate the newer weight types
OPT="-O3 -march=armv8.2-a -fno-math-errno" UNIT=sc3_quasar_load KEEP="sc3_ql_*" bash $D/build_fmt_host.sh "$O/quasar_load.o" "${F[@]}"
gcc -std=gnu11 -O2 -Wall -Wextra -c $D/sc3_ple_host.c -o "$O/ple_host.o"
gcc -std=gnu11 -O2 -Wall -Wextra -Wno-misleading-indentation -c cli/model_info.c -o "$O/model_info.o"
if [[ ${3:-} == mock ]]; then W=(-w -DMOCK_QUASAR=1); L=("$MOCK_OBJ"); X=(-fopenmp); else W=(-Wall -Wextra -Werror -Wno-misleading-indentation -Wno-unused-parameter); L=("$B/sc3session_iface_stub.o" -L"$RPC" -l:libcdsprpc.so -Wl,-rpath,"${RUN_LIBS:-$RPC}"); cp "$B"/libsc3session-v*.so "$O/"; fi
gcc -std=gnu11 -O2 "${W[@]}" "${F[@]}" "${I[@]}" -c cli/quasar/quasar_gen.c -o "$O/quasar_gen.o"
P=("$O"/{quasar_load,ple_host,he_vocab,he_chat,llama-vocab,unicode,unicode-data,j-json,j-unicode,j-jinja-lexer,j-jinja-parser,j-jinja-runtime,j-jinja-string,j-jinja-value}.o "$O"/{sc3_repack,sc2_loader,model_info}.o "${L[@]}" -L"$G/lib" -Wl,-rpath,"${RUN_LIBS:-$G/lib}" -lggml-cpu -lggml-base -ldl -lpthread -lm)
# HEXED=1: also hexed-engine, the engine program of hexed (he_serve.h). RUN_LIBS: where the programs look for their libraries later, for example $ORIGIN/lib
# It runs every model: the general loader (../steps/steps_gen.c) is its second driver, and ../engine/engine_main.c picks one by the model file. Only with the stand-in, or an engine built with SC3_STEPS=0, it has Quasar's driver alone.
if [[ ${HEXED:-} == 1 ]]; then
    gcc -std=gnu11 -O2 "${W[@]}" "${F[@]}" "${I[@]}" -Icli/hexed -DHEXED_ENGINE=1 -Wno-unused-variable -Wno-unused-but-set-variable -Wno-implicit-fallthrough -c cli/quasar/quasar_gen.c -o "$O/hexed_engine.o"
    for f in sampler engine_sampler; do g++ -std=c++17 -O2 -Wall -Wextra -Icli/hexed -Icli/quasar/vendor-jinja -c cli/hexed/$f.cpp -o "$O/hx-$f.o"; done
    E=("$O/hexed_engine.o")
    if has STEPS && [[ ${3:-} != mock ]]; then
        gcc -std=gnu11 -O2 -fno-math-errno -Wall -Wextra -Wno-unused-parameter "${F[@]}" "${I[@]}" -Icli/hexed -DHEXED_ENGINE=1 -c cli/steps/steps_gen.c -o "$O/hexed_steps.o"
        gcc -std=gnu11 -O2 -w -c cli/model_steps.c -o "$O/model_steps.o"; gcc -std=gnu11 -O2 -Wall -Wextra -Werror -c cli/engine/engine_main.c -o "$O/engine_main.o"
        for x in quasar:hexed_engine steps:hexed_steps; do objcopy --redefine-sym "main=${x%%:*}_main" "$O/${x#*:}.o" "$O/one-${x%%:*}.o"; objcopy --keep-global-symbol="${x%%:*}_main" "$O/one-${x%%:*}.o"; done
        E=("$O"/{engine_main,one-quasar,one-steps,model_steps}.o)
    fi
    g++ "${X[@]}" -o "$O/hexed-engine" "${E[@]}" "$O"/{hx-sampler,hx-engine_sampler}.o "${P[@]}"
fi
g++ "${X[@]}" -o "$O/quasar_gen" "$O"/{quasar_gen,quasar_load,ple_host,he_vocab,he_chat,llama-vocab,unicode,unicode-data,j-json,j-unicode,j-jinja-lexer,j-jinja-parser,j-jinja-runtime,j-jinja-string,j-jinja-value}.o "$O"/{sc3_repack,sc2_loader,model_info}.o "${L[@]}" -L"$G/lib" -Wl,-rpath,"$G/lib" -lggml-cpu -lggml-base -ldl -lpthread -lm
