#!/bin/bash
# run.sh: the layer sequence for two tokens against one at a time, engine control code with stand-in blocks, on the CPU (a few seconds); then planted faults that must fail. Uses SIMDIR.
W=$(cd "$(dirname "$0")/../.." && pwd); cd $W; export S=${SIMDIR:?} T=sim-test/chain-two; mkdir -p "$S"
export L="-DSC3_TWO_TOK=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_HC=1 -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_FA=1 -DSC3_QWEN4_QSA=1 -DSC3_QWEN4_LEAN_CACHE=1 -DSC3_QWEN4_MOE=1 -DSC3_QWEN4_CHAIN=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_MIXED=1 -DSC3_QWEN4_PLE=1"
one() { f=; [ $1 = good ] || f=$1; /usr/bin/python3 -B $T/extract.py $S/$1.h $f && mkdir -p $S/$1 && mv $S/$1.h $S/$1/engine_chain.h && gcc -std=gnu11 -O2 -ffp-contract=off -fsanitize=address,undefined -fno-sanitize=alignment -w $L -I$S/$1 -Icandidate/engine/sc2 $T/main.c -lm -o $S/$1/t 2> $S/$1/build.log || { echo "$1 build failed: $(grep -m3 error $S/$1/build.log)"; exit 1; }; ASAN_OPTIONS=detect_leaks=0 timeout 100 $S/$1/t > $S/$1/out.log 2>&1; echo "$1 $(tail -n 1 $S/$1/out.log | cut -c1-120) | $(grep -m1 '^FAIL ' $S/$1/out.log)"; }
export -f one; printf '%s\n' good position input overlap combine engram copy check range | xargs -P 6 -I{} bash -c 'one {}' | tee $S/res.txt
echo "CHAIN TWO good $(grep -c '^good PASS' $S/res.txt) of 1, planted faults caught $(grep -cE '^[a-z]+ FAIL fails' $S/res.txt) of 8"
