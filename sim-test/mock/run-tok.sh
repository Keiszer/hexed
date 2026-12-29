#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT LLAMA_BUILD GGML_SRC HEXED_LOADER
# run-tok.sh OUT BUILD_DIR PACK REF: sc3_gdn_tok_main on the CPU stand-in, clean and with planted faults
# MAIN=sc3_moe_tok_main CASES="clean:0 result:33 weights:34 refusal:35": the MoE test instead
# MAIN=sc3_hc_tok_main CASES="clean:0 result:40 weights:41 refusal:42": the hyper-connection test
# MAIN=sc3_head_tok_main HEAD=<head pack> CASES="clean:0 score:43 top:44 refusal:45": the output layer test
# MAIN=sc3_attn_tok_main CASES="clean:0 output:46 state:47 refusal:48" MOCK_STATE_CACHE=1: the attention test, with the DSP's cache of the saved state modelled
# MAIN=sc3_ple_tok_main HEAD=<table rows> PLE=1 CASES="clean:0 result:49 rows:50 refusal:51" MOCK_STATE_CACHE=1: the engram test, on blocks 0 to 3
# MAIN=sc3_chain_tok_main HEAD="<table rows or -> <head pack or ->" PLE=1 CASES="clean:0 result:52 position:53 refusal:54" MOCK_STATE_CACHE=1 CHAIN_LATE=8 CHAIN_T=6 CHAIN_NB=2: whole layers (slow: every matrix in double precision)
# MAIN=sc3_pp_moe_main PP=1 TAIL=<batch_ref file of 512 tokens> CASES="clean:0 result:55 bits:56 refusal:57 expert:58": batches of prompt tokens through the MoE block (result and expert are for the gates to find)
O=$1; B5=$(cd "$2" && pwd); PACK=$3; REF=$4; mkdir -p $O; D=candidate/engine/sc2; SDK=$HEXAGON_SDK_ROOT; G=$LLAMA_BUILD; GG=$GGML_SRC; L=$HEXED_LOADER
/usr/bin/python3 -B sim-test/mock/extract.py $O/real_checks.h quasar || exit 1
. "$HEXED_ROOT/cli/quasar/common-switches.sh"; FL=$(for x in $COMMON SC3_MULTI_ARENA=1 SC3_QWEN4_GDN=1 SC3_QWEN4_GDN_TOKENLOOP=1 SC3_QWEN4_MOE=1 SC3_QWEN4_MOE_TOKENLOOP=1 SC3_QWEN4_FA=1 SC3_QWEN4_QSA=1 SC3_QWEN4_HC=1 SC3_QWEN4_CHAIN=1 SC3_QWEN4_MOE_POOL=1 SC3_QWEN4_GDN_OPT=1 SC3_QWEN4_LEAN_CACHE=1 SC3_QWEN4_MIXED=1 SC3_QWEN4_QUASAR=1 SC3_TWO_TOK=1 SC3_ALL_FORMATS=1 SC3_QWEN4_GDN_OPT2=1 $([ -n "$EMB$PLE" ] && echo SC3_QWEN4_PLE=1) $([ -n "$PP" ] && echo SC3_PP_BATCH=1); do echo -D$x; done)
gcc -O2 -march=native -w -I $GG/include -I $GG/src -I $D -c sim-test/mock/unpack.c -o $O/unpack.o || exit 1
gcc -O2 -w -I $GG/include -I $GG/src -c $L/m2/ggml_stubs.c -o $O/stubs.o; gcc -O2 -march=native -w -I $GG/include -I $GG/src -c $GG/src/ggml-quants.c -o $O/quants.o || exit 1
ld -r -o $O/up.o $O/unpack.o $O/stubs.o $O/quants.o && objcopy --keep-global-symbol=q_unpack_init --keep-global-symbol=q_unpack_row $O/up.o || exit 1
gcc -std=gnu11 -O3 -march=native -ffast-math -ftrapping-math -fno-finite-math-only -fopenmp -w $FL -DMOCK_QUASAR=1 -I$O -I$B5/dsp -Isim-test/mock -I$D -I$SDK/incs -I$SDK/incs/stddef -I$G/include $D/${MAIN:-sc3_gdn_tok_main}.c sim-test/mock/mock.c $O/up.o $B5/sc3_repack.o $B5/sc2_loader.o -L$G/lib -Wl,-rpath,$G/lib -lggml-cpu -lggml-base -lm -o $O/q || exit 1
run() { mkdir -p $O/$1; env MOCK_BUG=$2 OMP_NUM_THREADS=2 timeout 250 nice -n 5 $O/q x $PACK $REF $HEAD ${N:-1} $TAIL > $O/$1.log 2>&1; echo "== $1 (planted fault $2) rc=$?"; grep -E 'ENGINE|MOCK|SESSION|SAME|BATCH|^ONE|REFUSALS|TIMING|PAIRS|FAIL|OVERALL|missing|other' $O/$1.log | head -${LINES_MAX:-22} | cut -c1-200; }
export -f run; export O PACK REF HEAD LINES_MAX N TAIL
printf '%s\n' ${CASES:-clean:0 copy:30 second:31 refusal:32} | tr : ' ' | xargs -P ${JOBS:-3} -L 1 bash -c 'x=$(run $0 $1); echo "$x"'
