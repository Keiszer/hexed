#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT LLAMA_BUILD GGML_SRC HEXED_LOADER
# sim-test/mock/run-quasar.sh with a 4,096-token cache; CASES="clean:0:LONG_AT=20" for a short long-run
# run-quasar.sh OUT BUILD_DIR PACK REF [HEAD_PACK HEAD_REF]; EMB=file adds the engram step: the Quasar session harness on the CPU stand-in, clean, table sizes, and with planted faults
O=$1; B5=$(cd "$2" && pwd); PACK=$3; REF=$4; HP=$5; HR=$6; mkdir -p $O; D=candidate/engine/sc2; SDK=$HEXAGON_SDK_ROOT; G=$LLAMA_BUILD; GG=$GGML_SRC; L=$HEXED_LOADER
/usr/bin/python3 -B sim-test/mock/extract.py $O/real_checks.h quasar || exit 1
. "$HEXED_ROOT/cli/quasar/common-switches.sh"; FL=$(for x in $COMMON SC3_MULTI_ARENA=1 SC3_QWEN4_GDN=1 SC3_QWEN4_GDN_TOKENLOOP=1 SC3_QWEN4_MOE=1 SC3_QWEN4_MOE_TOKENLOOP=1 SC3_QWEN4_FA=1 SC3_QWEN4_QSA=1 SC3_QWEN4_HC=1 SC3_QWEN4_CHAIN=1 SC3_QWEN4_MOE_POOL=1 SC3_QWEN4_GDN_OPT=1 SC3_QWEN4_LEAN_CACHE=1 SC3_QWEN4_MIXED=1 SC3_QWEN4_QUASAR=1 $([ -n "$EMB$PLE" ] && echo SC3_QWEN4_PLE=1); do echo -D$x; done)
gcc -O2 -march=native -w -I $GG/include -I $GG/src -I $L/candidate/engine/sc2 -c sim-test/mock/unpack.c -o $O/unpack.o || exit 1
gcc -O2 -w -I $GG/include -I $GG/src -c $L/m2/ggml_stubs.c -o $O/stubs.o; gcc -O2 -march=native -w -I $GG/include -I $GG/src -c $GG/src/ggml-quants.c -o $O/quants.o || exit 1
ld -r -o $O/up.o $O/unpack.o $O/stubs.o $O/quants.o && objcopy --keep-global-symbol=q_unpack_init --keep-global-symbol=q_unpack_row $O/up.o || exit 1
gcc -std=gnu11 -O3 -march=native -ffast-math -ftrapping-math -fno-finite-math-only -fopenmp -w $FL -DMOCK_QUASAR=1 -DKV_CAP=4096u -I$O -I$B5/dsp -Isim-test/mock -I$D -I$SDK/incs -I$SDK/incs/stddef -I$G/include $D/sc3_quasar_dev_main.c sim-test/mock/mock.c $O/up.o $B5/sc3_repack.o $B5/sc2_loader.o -L$G/lib -Wl,-rpath,$G/lib -lggml-cpu -lggml-base -lm -o $O/q || exit 1
run() { mkdir -p $O/$1; env MOCK_BUG=$2 $3 QUASAR_NT=2 timeout 250 nice -n 10 $O/q x $PACK $REF $O/$1 $([[ $3 == *NOHEAD* ]] || echo $HP $HR) $EMB > $O/$1.log 2>&1; echo "== $1 (planted fault $2) rc=$?"; grep -E 'ENGINE|MOCK|SESSION|STAGES worst|CHAIN|HEAD|ENGRAM|engram|FAIL|OVERALL|missing|other' $O/$1.log | head -${LINES_MAX:-14} | cut -c1-200; }
export -f run; export O PACK REF HP HR LINES_MAX EMB
printf '%s\n' ${CASES:-"cap:0:CAP_TEST=1" "clean:0:X=1" "weight:1:X=1" "indexer:7:X=1" "carry:8:X=1" "nan:9:X=1"} | tr : ' ' | xargs -P ${JOBS:-2} -L 1 bash -c 'x=$(run $0 $1 $2); echo "$x"'
