#!/bin/bash
# ppfa/ctl.sh OUT: the order of batched attention's steps with real threads (no simulator), then planted faults, which must all be caught
H=$(cd "$(dirname "$0")" && pwd); P=$(cd $H/../../candidate/engine/sc2/sc3_session_dsp && pwd); O=${1:?}; mkdir -p $O; cd $O; fail=0; n=0; t=0
bld() { gcc -DSC3_PP_DMA_ONE=1 -std=gnu11 -O2 -w -pthread -DSC3_PPA_CTL -I$H -I$P "-DSRC=\"$2\"" -o $1 $H/ctl.c; }
bld good $P/sc3_pp_fa.c || exit 1; gcc -DSC3_PP_DMA_ONE=1 -std=gnu11 -O2 -w -pthread -DSC3_PPA_CTL -DSC3_QWEN4_QSA_BLOCKS=1 -I$H -I$P "-DSRC=\"$P/sc3_pp_fa.c\"" -o goodkv $H/ctl.c || exit 1
for a in "1 0" "1 2047" "2 3" "5 30" "31 1" "32 0" "33 7" "64 64" "200 5" "513 511" "1024 1024" "2048 0" "2046 2" "7 0 f 3" "300 0 f 299" "300 0 f 4000" "300 0 f 4080" "90 0 f 3000" "90 0 f 3002" "90 0 f 3006" "9 0 r 0" "9 0 r 1" "9 0 r 2" "9 0 r 3"; do for s in 1 2 3; do t=$((t+1)); x=$(timeout 60 ./good $s $a); [ "$x" = PASS ] && n=$((n+1)) || echo "$a seed $s: $x"; done; done; echo "$n of $t right"; [ $n = $t ] || fail=1
bug() { python3 - $P/sc3_pp_fa.c $1.c "$2" "$3" <<'Y' || { echo "$1 NOT PLANTED"; fail=1; return; }
import sys
s=open(sys.argv[1]).read(); assert s.count(sys.argv[3])==1; open(sys.argv[2],'w').write(s.replace(sys.argv[3],sys.argv[4]))
Y
  bld $1 $O/$1.c; for s in $(seq 1 25); do x=$(timeout 30 ./$1 $s 300 5 || echo "FAIL ended"); grep -q FAIL <<< "$x" && { echo "$1 caught: $(head -1 <<< "$x")"; return; }; done; echo "$1 MISSED"; fail=1; }
bug ring 'if (u >= SC3_PPA_RING && get(&o->out[u % SC3_PPA_RING]) != u - SC3_PPA_RING + 1u) return 0; ' ''; bug scores 'if (get(&o->in[j % SC3_PPA_RING]) != j + 1u) return 0; ' ''; bug softmax 'if (get(&o->scored) <= a) return 0; ' ''; bug sums '!= 16u) return 0; unit_sums' '< 12u) return 0; unit_sums'; bug results 'if (get(&o->summed) <= a) return 0; ' ''; bug count 'atomic_store_explicit(&o->soft[a % SC3_PPA_RING].v, 0u, memory_order_relaxed); ' ''; bug groups '(o->pos / 4u + g) * 4u - o->pos : 0u' '(o->pos / 4u + g) * 4u - o->pos - 1u : 0u'; bug barrier '== SC3_PPA_HVX) {
        const uint32_t then' '== 6u) {
        const uint32_t then'; bug end 'U + 2u * L) {' 'U + L) {'
# only keys and values: from any position, no other matrix, no attention; then faults: it must end behind the norms and begin with the keys
k=0; for a in "1 0" "33 7" "64 81000" "1024 2047" "2048 0" "300 5 f 299" "9 0 r 1" "9 0 r 2"; do for q in 1 2 3; do x=$(KV=1 timeout 60 ./goodkv $q $a || echo "FAIL ended"); [ "$x" = PASS ] && k=$((k+1)) || { echo "KV $q $a: $x"; fail=1; }; done; done; echo "$k of 24 runs for keys and values only"
kv() { python3 - $P/sc3_pp_fa.c $1.c "$2" "$3" <<'Y' || { echo "$1 NOT PLANTED"; fail=1; return; }
import sys
s=open(sys.argv[1]).read(); assert s.count(sys.argv[3])==1; open(sys.argv[2],'w').write(s.replace(sys.argv[3],sys.argv[4]))
Y
  bld $1 $O/$1.c; for q in $(seq 1 25); do x=$(KV=1 timeout 30 ./$1 $q 300 5 || echo "FAIL ended"); grep -q FAIL <<< "$x" && { echo "$1 caught: $(head -1 <<< "$x")"; return; }; done; echo "$1 MISSED"; fail=1; }
kv kv-on 'o->only_kv && now == SC3_PPA_NORM ? (uint32_t)SC3_PPA_N : now + 1u' 'now + 1u'; kv kv-from 'atomic_store(&o->phase.v, (uint32_t)SC3_PPA_K); for (uint32_t t = 0; t <= SC3_PPA_HVX; t++) o->th[t].phase = SC3_PPA_K;' ';'; kv kv-check 'o->k, 512u, o->only_kv)' 'o->k, 512u, 0u)'
[ $fail = 0 ] && echo "ATTENTION ORDER PASS" || { echo "ATTENTION ORDER FAIL"; exit 1; }
