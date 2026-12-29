#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT LLAMA_BUILD GGML_SRC HEXED_LOADER
# run-half.sh OUT BUILD_DIR: one full-size session at a time on the CPU stand-in, every stage of its 20 layers for one token
export PLE=1; O=$1; B5=$(cd "$2" && pwd); mkdir -p $O; D=candidate/engine/sc2; SDK=$HEXAGON_SDK_ROOT; G=$LLAMA_BUILD; GG=$GGML_SRC; L=$HEXED_LOADER
/usr/bin/python3 -B sim-test/mock/extract.py $O/real_checks.h quasar || exit 1
. "$HEXED_ROOT/cli/quasar/common-switches.sh"; FL=$(for x in $COMMON SC3_MULTI_ARENA=1 SC3_QWEN4_GDN=1 SC3_QWEN4_GDN_TOKENLOOP=1 SC3_QWEN4_MOE=1 SC3_QWEN4_MOE_TOKENLOOP=1 SC3_QWEN4_FA=1 SC3_QWEN4_QSA=1 SC3_QWEN4_HC=1 SC3_QWEN4_CHAIN=1 SC3_QWEN4_MOE_POOL=1 SC3_QWEN4_GDN_OPT=1 SC3_QWEN4_LEAN_CACHE=1 SC3_QWEN4_MIXED=1 SC3_QWEN4_QUASAR=1 $([ -n "$EMB$PLE" ] && echo SC3_QWEN4_PLE=1 SC3_MULTI_PD_EXTVA=1); do echo -D$x; done)
gcc -O2 -march=native -w -I $GG/include -I $GG/src -I $L/candidate/engine/sc2 -c sim-test/mock/unpack.c -o $O/unpack.o || exit 1
gcc -O2 -w -I $GG/include -I $GG/src -c $L/m2/ggml_stubs.c -o $O/stubs.o; gcc -O2 -march=native -w -I $GG/include -I $GG/src -c $GG/src/ggml-quants.c -o $O/quants.o || exit 1
ld -r -o $O/up.o $O/unpack.o $O/stubs.o $O/quants.o && objcopy --keep-global-symbol=q_unpack_init --keep-global-symbol=q_unpack_row $O/up.o || exit 1
gcc -std=gnu11 -O3 -march=native -ffast-math -ftrapping-math -fno-finite-math-only -fopenmp -w $FL -DMOCK_QUASAR=1 -I$O -I$B5/dsp -Isim-test/mock -I$D -I$SDK/incs -I$SDK/incs/stddef -I$G/include $D/sc3_quasar_dev_main.c sim-test/mock/mock.c $O/up.o $B5/sc3_repack.o $B5/sc2_loader.o -L$G/lib -Wl,-rpath,$G/lib -lggml-cpu -lggml-base -lm -o $O/q || exit 1
d=quasar-data; rc=0
one() { n=$1; shift; mkdir -p $O/$n; EXT=1 STAGES_ONLY=1 MOCK_CACHE=700000000 OMP_NUM_THREADS=4 timeout 130 nice -n 10 $O/q x "$@" > $O/$n.log 2>&1 || rc=1; grep -E 'ENGINE|MOCK|SESSION|STAGES worst|FAIL|OVERALL|missing|alloc|arenas' $O/$n.log | cut -c1-200; }
case ${HALF:-both} in second) ;; *) one first $d/b0-19 resume/ref1-0.bin $O/first resume/emb1.bin;; esac
case ${HALF:-both} in first) ;; *) one second $d/b20-39 resume/ref1-20.bin $O/second $d/head $d/head-ref-20-39.bin;; esac
exit $rc
