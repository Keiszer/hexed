#!/bin/bash
# ppgdn/ctl.sh OUT: the order of a GDN layer's phases with real threads (seconds, no simulator), then planted faults, which must all be caught
H=$(cd "$(dirname "$0")" && pwd); P=$(cd $H/../../candidate/engine/sc2/sc3_session_dsp && pwd); O=${1:?}; mkdir -p $O; cd $O; fail=0
bld() { gcc -std=gnu11 -O2 -w -pthread -DSC3_PPL_CTL -DSC3_STEPS_MULTI=1 -I$H -I$P "-DSRC=\"$2\"" -o $1 $H/ctl.c; }
bld good $P/sc3_pp_gdn_layer.c || exit 1; n=0; for s in $(seq 1 40); do ./good $s | grep -qx PASS && n=$((n+1)); done; for a in "f 0" "f 1" "f 4" "f 5" "r 1" "r 4" "r 5"; do for s in 1 2 3; do timeout 20 ./good $s $a | grep -q '^PASS' && n=$((n+1)) || echo "not right: $a"; done; done; echo "$n of 61 right"; [ $n = 61 ] || fail=1
bug() { python3 - $P/sc3_pp_gdn_layer.c $1.c "$2" "$3" <<'Y' || { echo "$1 NOT PLANTED"; return; }
import sys
s=open(sys.argv[1]).read(); assert s.count(sys.argv[3])==1; open(sys.argv[2],'w').write(s.replace(sys.argv[3],sys.argv[4]))
Y
  bld $1 $O/$1.c; for s in $(seq 1 30); do x=$(timeout 20 ./$1 $s || echo "FAIL ended"); grep -q FAIL <<< "$x" && { echo "$1 caught: $(head -1 <<< "$x")"; return; }; done; echo "$1 MISSED"; }
r=$(bug no-flush 'if (now + 1u == SC3_PPL_STATE) sc3_ppl_flush();' ''; bug no-wait 'memory_order_acq_rel) == SC3_PPL_HVX) {' 'memory_order_acq_rel) >= 0u) {'; bug early 'memory_order_acq_rel) == SC3_PPL_HVX) {' 'memory_order_acq_rel) == SC3_PPL_HVX - 1u) {'; bug count 'atomic_store_explicit(&o->here, 0u, memory_order_relaxed); ' ''; bug check 'o->in_mode, 1u);' 'o->in_mode, 0u);'; bug skipped 'if (now == *p) return 0; *p = now;' 'if (now == *p) return 0; *p = now + (now == 2u);'; bug no-second 'm->w2 = o->vtcm + SC3_PPL_BW; ' ''; bug cached 'o->u.mat.dma = 1u; ' ''; bug left-over 's->own = 0u; s->every = 0u;' ''; bug left-lists 's->n_past = 0u; s->hold = 0u;' ''); echo "$r"; [ $(grep -c " caught" <<< "$r") = 10 ] || fail=1
[ $fail = 0 ] && echo "PHASE TEST PASS" || { echo "PHASE TEST FAIL"; exit 1; }
