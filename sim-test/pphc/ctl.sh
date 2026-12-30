#!/bin/bash
# SMALL=1: in six of seven runs one step is late by design (LAG in ctl_hc.h).
# INT=1: the mix in one phase with integer products. SMALL=1 with it: only the way for up to 8 tokens (sc3_pp_hc_few.inc), and its faults.
# pphc/ctl.sh OUT: the order of a batched mix's steps with real threads (seconds, no simulator), then planted faults, which must all be caught
H=$(cd "$(dirname "$0")" && pwd); P=$(cd $H/../../candidate/engine/sc2/sc3_session_dsp && pwd); O=${1:?}; mkdir -p $O; cd $O; fail=0; n=0; t=0
bld() { gcc -std=gnu11 -O2 -w -pthread -DSC3_PPH_CTL ${INT:+-DSC3_PP_INT=1} ${SMALL:+-DSC3_PP_SMALL=1} -I$H -I$P "-DSRC=\"$2\"" -o $1 $H/ctl.c; }
bld good $P/sc3_pp_hc.c || exit 1
if [ -n "$SMALL" ]; then
export FEW=1; for m in 1 2 3 4 5 6 7 8; do for s in $(seq 1 60); do for a in "" "f $((s % m & ~1))" c l; do t=$((t+1)); x=$([ "$a" = c ] && { export CARRY=1; a=; }; [ "$a" = l ] && { export CARRY=1 LATE=1; a=; }; LAG=$((s % 8)) timeout 60 ./good $s $m $a); [ "$x" = PASS ] && n=$((n+1)) || echo "M=$m seed=$s $a: $x"; done; done; done; echo "$n of $t right"; [ $n = $t ] || fail=1
bug() { python3 - $P $1.c "$2" "$3" <<'Y' || { echo "$1 NOT PLANTED"; fail=1; return; }
import sys
c=open(sys.argv[1]+'/sc3_pp_hc.c').read(); f=open(sys.argv[1]+'/sc3_pp_hc_few.inc').read(); i='#include "sc3_pp_hc_few.inc"'; assert c.count(i)==1 and f.count(sys.argv[3])==1; open(sys.argv[2],'w').write(c.replace(i,f.replace(sys.argv[3],sys.argv[4])))
Y
  bld $1 $O/$1.c; for s in $(seq 1 60); do for m in 8 5; do x=$(LAG=$((s % ${LAGS:-7})) timeout 30 ./$1 $s $m || echo "FAIL ended"); grep -q FAIL <<< "$x" && { echo "$1 caught: $(head -1 <<< "$x")"; return; }; done; done; echo "$1 MISSED"; fail=1; }
bug unit-early 'SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD, rc = pop_to(o, r, tid, f->in[b])); if (rc) return rc;' ''; bug factors-early 'if (f->held && (there & 1u))' 'if (f->held)'; bug gamma-early 'if (f->fill && (there & 2u))' 'if (f->fill)'; bug pair-early 'SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD, rc = pop_to(o, r, tid, f->fill)); if (rc) return rc;' ''
bug first-units 'get(&o->cols) != FEW_U1' 'get(&o->cols) < FEW_U1 - 1u'; bug first-pairs 'get(&o->filled) != (o->M + 1u) / 2u' 'get(&o->filled) + 1u < (o->M + 1u) / 2u'; bug second-silu '!get(&o->fmid) || ' ''; bug second-units 'while (g % 4u && get(&o->strips[g]))' 'while (g % 4u)'
bug sums-early 'lim = get(&o->gates) / 4u;' 'lim = (get(&o->gates) + 3u) / 4u;'; export CARRY=1; bug c-over ' if (u >= FEW_U1 && get(&o->turned) != o->carried) return 0;' ''; bug c-factors '(there & 1u) && atomic_load' 'atomic_load'; bug c-early 'get(&o->turned) != o->carried) return 0;' 'get(&o->turned) + 1u < o->carried) return 0;'
export LATE=1 LAGS=8; bug l-early 'uint32_t n = o->carried; if (o->late)' 'uint32_t n = o->carried; if (0)'; bug l-count 'get(&o->land[t].v) * SC3_PPH_HVX + t)' 'get(&o->land[t].v) * SC3_PPH_HVX + t + 1u)'; bug l-ring 'f->begun = 1u; *pushed = due;' 'f->begun = 1u;'; bug l-share '(o->carried + SC3_PPH_HVX - 1u - tid) / SC3_PPH_HVX' '(o->carried + SC3_PPH_HVX - 1u - tid) / SC3_PPH_HVX - (tid == 2u)'; unset CARRY LATE LAGS
bug silu-early 'if (get(&o->low) && claim' 'if (claim'; bug no-drain 'SC3_PPH_PART(o, tid, SC3_PPH_D_LAST, rc = pop_to(o, r, tid, *pushed)); return rc ? rc : 2;' 'return 2;'; bug buffers 'b = (f->cur + f->held) % 2u;' 'b = f->cur;'; bug leave ' < FEW_E) return 0;' ' < FEW_E - 1u) return 0;'
[ $fail = 0 ] && echo "MIX ORDER PASS" || { echo "MIX ORDER FAIL"; exit 1; }; exit 0; fi
for m in 1 2 31 32 33 64 65 97 200 511 1024 2047 2048 2049 2100 4095 4096 8190 8192; do for s in 1 2 3; do for a in "" a d "f $((m - 1 & ~1))"; do t=$((t+1)); x=$(timeout 60 ./good $s $m $a); [ "$x" = PASS ] && n=$((n+1)) || echo "M=$m seed=$s $a: $x"; done; done; done; echo "$n of $t right"; [ $n = $t ] || fail=1
bug() { python3 - $P/sc3_pp_hc.c $1.c "$2" "$3" "${4:-1 0}" <<'Y' || { echo "$1 NOT PLANTED"; fail=1; return; }
import sys
s=open(sys.argv[1]).read(); n,k=map(int,sys.argv[5].split()); p=s.split(sys.argv[3]); assert len(p)==n+1; open(sys.argv[2],'w').write(sys.argv[3].join(p[:k+1])+sys.argv[4]+sys.argv[3].join(p[k+1:])) # occurrence k of n
Y
  bld $1 $O/$1.c; for s in $(seq 1 20); do for m in 2100 700; do x=$(timeout 30 ./$1 $s $m $ARG || echo "FAIL ended"); grep -q FAIL <<< "$x" && { echo "$1 caught: $(head -1 <<< "$x")"; return; }; done; done; echo "$1 MISSED"; fail=1; }
ARG=d bug add-early '(rc = pop_to(o, r, tid, h->in[s]))' '(rc = 0)'; ARG=d bug add-reuse '(rc = pop_to(o, r, tid, h->out[s])) || ' ''; ARG=d bug add-drain 'return (rc = pop_to(o, r, tid, h->pushed)) ? rc : 2;' 'return 2;'; ARG=d bug add-slot 's = (h->cur + h->held) % SC3_PPH_SLOTS;' 's = h->cur;'
if [ -z "$INT" ]; then
bug tiles-lost 'if (rc == TILES_DUE) { up_tiles(o, tid); rc = 2; }' 'if (rc == TILES_DUE) rc = 2;'; bug tiles-open 'up_tiles(o, tid); rc = 2; }' 'up_tiles(o, tid); }'; bug input-slot 'down ? in_use(p, done) :' 'down ? 0 :'; bug input-lag 'done < p - 1u; }' 'done + 1u < p - 1u; }'; bug product-early 'if (get(&o->full[p].v) != 16u) return 0;' 'if (get(&o->full[p].v) < 8u) return 0;'; bug gate-slot 'if (m >= SC3_PPH_NG && get(&o->full[m - SC3_PPH_NG].v) != 16u) return 0;' ''; bug gate-early ': done <= p) return 0;' ': done < p) return 0;'; bug no-barrier '== SC3_PPH_HVX) { /* the last' '== 5u) { /* the last'; bug counter 'atomic_store_explicit(&o->next, 0u, memory_order_relaxed); ' ''
bug lost-pair 'if (q >= 16u * np) {' 'if (q == 9u && *held) break; if (q >= 16u * np) {'; bug slot-reuse 'SC3_PPH_PART(o, tid, SC3_PPH_D_FREE, rc = pop_to(o, r, tid, out[s])); if (rc) return rc;' '' '2 0'; bug load-early 'SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD + !down, rc = pop_to(o, r, tid, in[s])); if (rc) return rc;' ''; bug no-drain 'if (!*held) { SC3_PPH_PART(o, tid, SC3_PPH_D_LAST, rc = pop_to(o, r, tid, *pushed)); if (rc) return rc;' 'if (!*held) {'
bug y-early 'pl = y && !in_use(q / 16u, get(&o->hmx));' 'pl = y;'; bug y-lost 'o->th[tid].placed[s] = pl;' 'o->th[tid].placed[s] = 1u;'
c=$(for s in 1 2 3 4; do CT=1 ./good $s 2048 2>&1 > /dev/null; done | awk '{a+=$1; b+=$2} END {print a, b}'); echo "y by DMA / through the cache: $c"; [ "${c#* }" -gt 0 ] || { echo "the way through the cache was not used"; fail=1; }
else
bug lines 'if (q >= 32u && get(&o->out[q % 32u]) != q - 31u) return 0;' ''; bug lines-early 'emit_int(o, k)); set(&o->out[k % 32u], k + 1u);' 'set(&o->out[k % 32u], k + 1u); emit_int(o, k));'; bug second-early 'get(&o->pass[g % 4u].mid) == g + 1u' '1'; bug first-early '== 16u * (l / 4u + 1u)' '>= 16u * (l / 4u) + 9u'
bug sum-early 'lim = 16u * get(&o->gates);' 'lim = 16u * (get(&o->gates) + 1u);'; bug values-early 'lim = get(&o->low);' 'lim = get(&o->low) + 1u; if (lim > np) lim = np;'; bug values-flag 'mid_int(o, k)); set(&o->pass[k % 4u].mid, k + 1u);' 'set(&o->pass[k % 4u].mid, k + 1u); mid_int(o, k));'; bug load-early 'SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD, rc = pop_to(o, r, tid, in[s])); if (rc) return rc;' ''
bug slot-reuse 'SC3_PPH_PART(o, tid, SC3_PPH_D_FREE, rc = pop_to(o, r, tid, out[s])); if (rc) return rc;' '' '2 1'; bug slots 'tid + 1u == SC3_PPH_HVX ? 2u : 3u' '3u'; bug leave 'if (atomic_load_explicit(&o->nemit, memory_order_relaxed) < all) return 0;' ''; bug no-drain 'SC3_PPH_PART(o, tid, SC3_PPH_D_LAST, rc = pop_to(o, r, tid, *pushed)); return rc ? rc : 2; }' 'return 2; }'
bug no-barrier '== SC3_PPH_HVX) { /* the last' '== 5u) { /* the last'; bug counter 'atomic_store_explicit(&o->next, 0u, memory_order_relaxed); ' ''; bug lost-pair 'if (q == all) {' 'if (q == 9u && *held) continue; if (q == all) {'; bug two-counters 'claim(&o->nemit, lim)' 'claim(&o->nmid, lim)'
fi
[ $fail = 0 ] && echo "MIX ORDER PASS" || { echo "MIX ORDER FAIL"; exit 1; }
