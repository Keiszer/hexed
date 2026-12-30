#!/bin/bash
# engine.sh OUT: the engine's own thread and request code around the batched MoE block, eight real threads, workers asleep at first as on the DSP; then planted faults. Under a minute, no simulator, no DSP.
cd "$(dirname "$0")/../.."; H=sim-test/ppmoe; export H O=${1:?} P=candidate/engine/sc2/sc3_session_dsp; mkdir -p $O; sed 's/#include "sc3_quasar_kern.h"//' $P/sc3_pp_moe.h > $O/pp_moe_h.h; /usr/bin/python3 -B $H/extract.py $O/ctl_body.inc || exit 1
# faults in the order of the sorting, in the shares' code: the plan before the last count, a thread's places before the plan, passes before the last place
plant() { /usr/bin/python3 - $O/ctl_body.inc $O/$1/ctl_body.inc $1 <<'P'
import sys
s=open(sys.argv[1]).read(); a,b={'plan-early':('if (get(&o->sort[0]) != SC3_PPM_HVX) return 0;',''),'place-early':('else if (!get(&o->sort[1])) return 0;',''),'placed-early':('return get(&o->sort[2]) == SC3_PPM_HVX;','return 1;')}[sys.argv[3]]
assert s.count(a)==1,a; open(sys.argv[2],'w').write(s.replace(a,b))
P
}; export -f plant
one() { mkdir -p $O/$1; local x=$1; case $1 in plan-early|place-early|placed-early) plant $1 || { echo "$1 NOT PLANTED"; return; }; x=good;; esac; /usr/bin/python3 -B $H/engine_extract.py $O/$1/engine_code.inc $([ $x = good ] || echo $1) && gcc -std=gnu11 -O1 -g -w -fsanitize=address,undefined -DENGINE -DSC3_PP_BATCH=1 -DSC3_TWO_TOK=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_MOE=1 -DSC3_QWEN4_LEAN_CACHE=1 -I$O/$1 -I$O -I$H -I$P -Icandidate/engine/sc2 -o $O/$1/t $H/ctl.c -lpthread || { echo "$1 NOT BUILT"; return; }
  ASAN_OPTIONS=detect_leaks=0 timeout 50 $O/$1/t > $O/$1/log 2>&1; rc=$?; echo "$1: $(grep -m1 -E '^(PASS|FAIL)|ERROR|runtime error' $O/$1/log || echo "FAIL rc $rc")"; }
export -f one; one good | tee $O/res.txt; printf '%s\n' no-wake no-sleep no-drain keeps-lock lock-ignored not-taken size no-flush plan-early place-early placed-early | xargs -P ${JOBS:-3} -I{} bash -c 'one {}' | tee -a $O/res.txt
g=$(grep -c '^good: PASS' $O/res.txt) n=$(grep -vc '^good' $O/res.txt) b=$(grep -v '^good' $O/res.txt | grep -c ': FAIL'); [ "$g $n $b" = "1 11 11" ] && echo "ENGINE TEST PASS" || { echo "ENGINE TEST FAIL"; exit 1; }
