#!/bin/bash
# ppgdn/heads.sh OUT: any free thread takes the next head of the state step: order and exclusion with real threads (seconds, needs several cores), then planted faults.
H=$(cd "$(dirname "$0")" && pwd); O=${1:?}; mkdir -p $O; fail=0
bld() { python3 $H/heads.py $O/$1.inc $2 && gcc -std=gnu11 -O2 -w -pthread -DSC3_PPG_CTL -I$H/../../candidate/engine/sc2/sc3_session_dsp "-DSRC=\"$O/$1.inc\"" -o $O/$1 $H/heads.c; }
bld good || exit 1; n=0; for s in $(seq 1 100); do timeout 20 $O/good $s | grep -qx PASS && n=$((n+1)); done; echo "$n of 100 right"; [ $n = 100 ] || fail=1
# no-check alone is harmless: the second check covers it, so it is planted together with recheck
for f in no-lock recheck no-check+recheck scale fin early half reuse stay ask-early no-poll; do bld $f "${f//+/ }" || { echo "$f NOT PLANTED"; fail=1; continue; }; r=MISSED; for s in $(seq 1 ${TRIES:-300}); do x=$(timeout 20 $O/$f $s || true); case $x in *FAIL*) r="caught: $(head -1 <<< "$x")"; break;; esac; done; echo "$f $r"; [ "$r" = MISSED ] && fail=1; done
[ $fail = 0 ] && echo "HEADS TEST PASS" || { echo "HEADS TEST FAIL"; exit 1; }
