#!/bin/bash
# ppgdn/engine.sh OUT: the engine's own thread and request code around a GDN batch with real threads; then planted faults. Under a minute, no simulator, no DSP.
cd "$(dirname "$0")/../.."; export H=$PWD/sim-test/ppgdn O=${1:?} P=$PWD/candidate/engine/sc2/sc3_session_dsp PART=gdn; mkdir -p $O; O=$(cd $O && pwd)
one() { mkdir -p $O/$1; /usr/bin/python3 -B sim-test/ppmoe/engine_extract.py $O/$1/engine_code.inc $([ $1 = good ] || echo $1) && gcc -std=gnu11 -O1 -g -w -pthread -fsanitize=address,undefined -DENGINE -DSC3_PPL_CTL -DSC3_PP_BATCH=1 -DSC3_TWO_TOK=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_GDN_OPT2=1 -DSC3_QWEN4_LEAN_CACHE=1 -I$O/$1 -I$H -I$P -Icandidate/engine/sc2 "-DSRC=\"$P/sc3_pp_gdn_layer.c\"" -o $O/$1/t $H/engine.c || { echo "$1 NOT BUILT"; return; }
  ASAN_OPTIONS=detect_leaks=0 timeout 40 $O/$1/t > $O/$1/log 2>&1; rc=$?; echo "$1: $(grep -m1 -E '^(PASS|FAIL)|ERROR|runtime error' $O/$1/log || echo "FAIL rc $rc")"; }
export -f one; one good | tee $O/res.txt; printf '%s\n' no-wake no-sleep no-drain keeps-lock lock-ignored not-taken size no-writeback no-clean | xargs -P ${JOBS:-4} -I{} bash -c 'one {}' | tee -a $O/res.txt
g=$(grep -c '^good: PASS' $O/res.txt) n=$(grep -vc '^good' $O/res.txt) b=$(grep -v '^good' $O/res.txt | grep -c ': FAIL'); [ "$g $n $b" = "1 9 9" ] && echo "ENGINE TEST PASS" || { echo "ENGINE TEST FAIL"; exit 1; }
