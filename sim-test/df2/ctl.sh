#!/bin/bash
# df2/ctl.sh OUT: the drafter's phases, its stream of weights and the order of its transfers with real threads on the processor (a minute, no simulator); then planted faults, which must be seen.
cd "$(dirname "$0")/../.."; H=$PWD/sim-test/df2; O=${1:?}; mkdir -p $O; O=$(cd $O && pwd); sed 's/#include "sc3_quasar_kern.h"//' candidate/engine/sc2/sc3_session_dsp/sc3_dflash2.h > $O/sc3_dflash2.h
bld() { mkdir -p $O/$1; python3 -I $H/ctl.py $O/$1/ctl_body.inc $2 && gcc -std=gnu11 -O2 -w -pthread -I$O/$1 -I$O -I$H -Icandidate/engine/sc2/sc3_session_dsp -o $O/$1/t $H/ctl.c || { echo "$1 NOT BUILT"; return 1; }; }
C="3,8,300 0,5,200 8,5,2100 1,2,1 16,0,3000 5,0,30 2,7,2049 0,8,2048"; bld good || exit 1; n=0; all=0
for s in $(seq 1 ${N:-12}); do for c in $C; do all=$((all + 1)); timeout 60 $O/good/t $s ${c//,/ } > $O/good/log 2>&1 && n=$((n + 1)) || { echo "seed $s $c: $(head -2 $O/good/log | tr '\n' ' ')"; }; done; done; echo "$n of $all right"
n=0; all=0; for s in $(seq 1 ${N:-12}); do for c in $C; do all=$((all + 1)); FOUR=1 timeout 60 $O/good/t $s ${c//,/ } > $O/good/log 2>&1 && n=$((n + 1)) || echo "4 bits, seed $s $c: $(head -1 $O/good/log)"; done; done; echo "4 bits: $n of $all right"
for f in free here params stored group overlay unit vectors; do bld $f $f || continue; m=; for s in 1 2 3 4 5 6; do for c in $C; do timeout 60 $O/$f/t $s ${c//,/ } > $O/$f/log 2>&1 || { m="$(head -1 $O/$f/log)"; [ -n "$m" ] || m="no end"; break 2; }; done; done; echo "$f ${m:+seen: }${m:-NOT SEEN}"; done
