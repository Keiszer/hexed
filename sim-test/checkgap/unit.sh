#!/bin/bash
# checkgap/unit.sh OUT: unit.c with 12 orders, then 13 planted faults, which must all be seen. Seconds; waits for QUIET
cd "$(dirname "$0")/../.."; O=${1:?}; mkdir -p $O; O=$(cd $O && pwd); C="taskset -c ${CPUS:-8,9} nice -n 5"; H=$PWD/sim-test/checkgap; P=$PWD/candidate/engine/sc2
bld() { mkdir -p $O/$1; python3 -B $H/unit.py $O/$1/unit_code.inc $([ $1 = good ] || echo $1) && $C gcc -std=gnu11 -O1 -g -w -pthread -fsanitize=address,undefined -fno-sanitize=alignment -DSC3_PP_BATCH=1 -DSC3_PP_SMALL=1 -DSC3_PP_INT=1 -DSC3_PP_SMALL_SWITCH=1 -DSC3_TWO_TOK=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_MOE=1 -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_HC=1 -DSC3_QWEN4_CHAIN=1 -I$O/$1 -I$P -I$P/sc3_session_dsp -o $O/$1/t $H/unit.c > $O/$1/cc.log 2>&1; }
run() { ASAN_OPTIONS=detect_leaks=0 $C timeout 60 $O/$1/t $2 2>&1 | grep -m1 -E '^(PASS|FAIL)|ERROR|runtime error' || echo "FAIL ended"; }
bld good || { grep -m8 error $O/good/cc.log; exit 6; }; n=0; for s in $(seq 12); do x=$(run good $s); [ "$x" = PASS ] && n=$((n+1)) || echo "order $s: $x"; done; echo "$n of 12 right"; b=0
for f in never-back only-if-good every-step given-early held-after-refusal for-all stays-asked unknown-bits code-always near-always moe-mode moe-wide no-drain; do bld $f || { echo "$f NOT BUILT"; continue; }; x=$(run $f 1); echo "$f: $x"; [ "$x" = PASS ] || b=$((b+1)); done
[ "$n $b" = "12 13" ] && echo "UNIT TEST PASS" || { echo "UNIT TEST FAIL"; exit 1; }
