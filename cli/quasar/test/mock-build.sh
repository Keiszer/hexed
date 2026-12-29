#!/bin/bash
# mock-build.sh OUT ENGINE_BUILD: quasar_gen on the CPU stand-in for the DSP
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT LLAMA_BUILD GGML_SRC
set -euo pipefail; O=$1; B=$(realpath "$2"); cd "$(dirname "$0")/../../.."; mkdir -p $O; T=$HEXED_LLAMA_ROOT; SDK=$HEXAGON_SDK_ROOT; G=$LLAMA_BUILD; GG=$GGML_SRC; L=$PWD # this tree: the stand-in must know the newest layouts
/usr/bin/python3 -B sim-test/mock/extract.py $O/real_checks.h quasar ${ANY:+any} # ANY=1: an engine with SC3_MOE_ANY
gcc -O2 -march=native -w -I $GG/include -I $GG/src -I $L/candidate/engine/sc2 -c sim-test/mock/unpack.c -o $O/unpack.o & gcc -O2 -w -I $GG/include -I $GG/src -c $L/m2/ggml_stubs.c -o $O/stubs.o & gcc -O2 -march=native -w -I $GG/include -I $GG/src -c $GG/src/ggml-quants.c -o $O/quants.o & wait
ld -r -o $O/up.o $O/unpack.o $O/stubs.o $O/quants.o; objcopy --keep-global-symbol=q_unpack_init --keep-global-symbol=q_unpack_row $O/up.o
F=$(sed -n '/^FL=\|FL=\$/p' sim-test/mock/run-pair.sh | head -1 | grep -oE 'SC3_[A-Z0-9_]+=1' | sort -u); . "$HEXED_ROOT/cli/quasar/common-switches.sh"; D=(); for x in $COMMON $F SC3_QWEN4_PLE=1 SC3_QWEN4_FA_OPT=1 SC3_QWEN4_FA_ROWS=1 SC3_QWEN4_AHEAD=1 SC3_MULTI_PD_EXTVA=1 SC3_SESSION_YIELD=1 SC3_ALL_FORMATS=1 ${ANY:+SC3_MOE_ANY=1} ${TWO_TOK:+SC3_TWO_TOK=1} ${PP_BATCH:+SC3_PP_BATCH=1} ${S_LEAN:+SC3_S_LEAN=1} ${DF2_OWN:+SC3_DFLASH2=1 SC3_DF2_OWN=1}; do D+=("-D$x"); done
grep -qsE '^SC3_STEPS:BOOL=(ON|1)$' "$B/dsp/CMakeCache.txt" && D+=(-DSC3_STEPS=1) || true # the program takes the longer table of matrices from the engine build; the stand-in must have the same
gcc -std=gnu11 -O3 -march=native -ffast-math -ftrapping-math -fno-finite-math-only -fopenmp -w "${D[@]}" -DMOCK_QUASAR=1 -D__HVX_ARCH__=79 -I$O -I$B/dsp -Isim-test/mock -Icandidate/engine/sc2 -I$SDK/incs -I$SDK/incs/stddef -I$G/include -c sim-test/mock/mock.c -o $O/mock1.o
ld -r -o $O/mock.o $O/mock1.o $O/up.o
MOCK_OBJ=$O/mock.o bash cli/quasar/build-quasar.sh $O $B mock
