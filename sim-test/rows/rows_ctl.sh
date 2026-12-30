#!/bin/bash
# rows_ctl.sh OUT: needs clang (gcc's thread checker is not installed here); the order of FSCORE's steps with real threads (rows_ctl.c), SEEDS of them; planted faults must FAIL
H=$(cd "$(dirname "$0")" && pwd); P=$H/../../candidate/engine/sc2; O=${1:?}; mkdir -p $O; export H P O
one() { n=$1; d=$O/$n; mkdir -p $d; /usr/bin/python3 -I - $P/sc3_session_dsp/sc3_pp_rows_fast.inc $d "${@:2}" <<'E' || { echo "$n NOT PLANTED"; return; }
import sys
s=open(sys.argv[1]).read()
if len(sys.argv)>3: assert s.count(sys.argv[3])==1,s.count(sys.argv[3]); s=s.replace(sys.argv[3],sys.argv[4])
L=s.split('\n'); open(sys.argv[2]+'/order_defs.h','w').write('\n'.join([l for l in L if l.startswith('#define F_') or l.startswith('INL uint32_t f_get') or l.startswith('INL void f_put') or l.startswith('INL uint32_t f_seen')]+[s[s.index('static int fast_reset('):s.index('/* ---- phase 0')]])); open(sys.argv[2]+'/order.h','w').write(s[s.index('static int f_landed('):s.index('/* ---- the choice')])
E
  clang -std=gnu11 -O1 -g -fsanitize=thread -w -I$d -I$P/sc3_session_dsp -I$P $H/rows_ctl.c -lpthread -o $d/t 2> $d/cc.log || { echo "$n BUILD FAILED $(grep -m1 error $d/cc.log)"; return; }
  TSAN_OPTIONS=halt_on_error=1 timeout 100 $d/t ${SEEDS:-400} > $d/log 2>&1; echo "$n $(grep -E '^PASS' $d/log || echo "FAIL $(grep -m1 -vE '^(=+|)$' $d/log | cut -c1-110)")"; }
export -f one; J=${JOBS:-4}; go() { while [ "$(jobs -rp | wc -l)" -ge $J ]; do wait -n; done; one "$@" & }
r=$(go good
go keys-early 'if (!run) { if (o->th[tid].ahead != c + 1u && f_load(o, r, tid, c)) return -41; return f_landed(o, r, tid, o->th[tid].in) ? -41 : 2; }' 'if (!run) { if (o->th[tid].ahead != c + 1u && f_load(o, r, tid, c)) return -41; return 2; }'
go one-half '+ (c & 1u) * F_KEYS_B(o); if' '+ 0u * F_KEYS_B(o); if'
go early-scores 'uint8_t *w = F_PLACE(o, u); hmx_mul(' 'uint8_t *w = F_PLACE(o, u); f_put(&o->ring[u % o->ring_n].v, u / o->ring_n * 3u + 2u); hmx_mul('
go free-early 'if ((rc = f_give(o, r, tid, u)) < 0) return rc; f_put(' 'f_put(&o->ring[u % o->ring_n].v, (u / o->ring_n + 1u) * 3u); if ((rc = f_give(o, r, tid, u)) < 0) return rc; f_put('
go seven '== SC3_PP_VEC) { const uint32_t q' '== SC3_PP_VEC - 1u) { const uint32_t q'
go out-early 'if (i >= SC3_PPR_D && f_landed(o, r, tid, *upto)) return -41;' ''
go claim-twice 'if (atomic_compare_exchange_weak_explicit(c, &n, n + 1u, memory_order_acq_rel, memory_order_relaxed)) {' 'if (atomic_store(c, n + 1u), 1) {'
go left 'if (p == o->last) return f_landed(o, r, tid, o->th[tid].in) ? -41 : 2;' 'if (p == o->last) return 2;'
wait); echo "$r"; [ "$(grep -c ' PASS' <<< "$r")" = 1 ] && grep -q '^good PASS' <<< "$r" && ! grep -qE 'PLANTED|BUILD' <<< "$r" && [ "$(wc -l <<< "$r")" = 9 ] && echo "ROWS CTL PASS" || { echo "ROWS CTL FAIL"; exit 1; }
