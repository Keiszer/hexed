#!/bin/bash
# INT=1: with integers.
# ppfa/ctl-lists.sh OUT: as ctl.sh, for attention over lists (SC3_QWEN4_QSA_BLOCKS)
H=$(cd "$(dirname "$0")" && pwd); P=$(cd $H/../../candidate/engine/sc2/sc3_session_dsp && pwd); O=${1:?}; mkdir -p $O; cd $O; fail=0; n=0; t=0
bld() { gcc -DSC3_PP_DMA_ONE=1 -std=gnu11 -O2 -w -pthread -DSC3_PPA_CTL -DSC3_QWEN4_QSA_BLOCKS=1 ${INT:+-DSC3_PP_INT=1} -I$H -I$P "-DSRC=\"$2\"" -o $1 $H/ctl.c; }
bld good $P/sc3_pp_fa.c || exit 1
for a in "1 2050" "2 2051" "31 2048" "32 5000" "33 2047" "64 3000" "100 81820" "200 2051" "1024 2048" "300 3000 f 299" "300 3000 f 4000" "300 3000 f 4064" "300 3000 f 5000" "90 3000 f 3000" "90 3000 f 3002" "90 3000 f 3006" "9 3000 r 0" "9 3000 r 3"; do for s in 1 2 3; do t=$((t+1)); x=$(timeout 60 ./good $s $a || echo "FAIL ended"); [ "$x" = PASS ] && n=$((n+1)) || { echo "$s $a: $x"; fail=1; }; done; done; echo "$n of $t pass"
bug() { python3 - $P/sc3_pp_fa.c $1.c "$2" "$3" <<'Y' || { echo "$1 NOT PLANTED"; fail=1; return; }
import sys
s=open(sys.argv[1]).read(); assert s.count(sys.argv[3])==1; open(sys.argv[2],'w').write(s.replace(sys.argv[3],sys.argv[4]))
Y
  bld $1 $O/$1.c; for s in $(seq 1 ${SEEDS:-25}); do x=$(timeout 30 ./$1 $s 300 3000 || echo "FAIL ended"); grep -q FAIL <<< "$x" && { echo "$1 caught: $(head -1 <<< "$x")"; return; }; done; echo "$1 MISSED"; fail=1; }
J=(); go() { ( fail=0; bug "$@"; exit $fail ) > $1.res 2>&1 & J+=($!); [ $((${#J[@]} % ${JOBS:-3})) != 0 ] || wait "${J[@]: -${JOBS:-3}}" || true; }
go softmax 'if (get(&o->scored) <= u) return 0; ' ''; go gate 'if (get(&o->summed) <= h) return 0; ' ''; go sums 'if (get(&o->soft[j - L]) != 16u) return o->help ? list_help(o, tid) : 0; ' ''; go count 'atomic_store_explicit(&o->soft[j - L].v, 0u, memory_order_relaxed);' ''; go ring 'have: the scores of step j are done */' '*/ const uint32_t L = 4u;'
L='rows slots wait'; if [ -n "$INT" ]; then L='rows masks banks slots wait'; go rows 'if (k >= 24u + G + first)' 'if (k >= 23u + G + first)'; go masks 'if (k < 8u) ai_query(o, k); else ai_masks(o, k - 8u);' 'if (k < 8u) ai_query(o, k); else if (k < 23u) ai_masks(o, k - 8u);'; go banks 'first = !o->bt && !o->kv;' 'first = 0u;'
  go slots 'const uint32_t k = take(o), s = (*cur + *held) % SC3_PPL_LD;
        if (k >= 24u' 'const uint32_t k = take(o), s = *held % SC3_PPL_LD;
        if (k >= 24u'; go wait 'const uint32_t s = *cur; PROF_STEP(o, tid, SC3_PPA_P_VALUES);
    PROF_ROWS(o, tid, rc = list_wait(r, o->th[tid].sent[s])); if (rc < 0) return rc;' 'const uint32_t s = *cur; if (o->th[tid].tile[s] % 9u && (rc = list_wait(r, o->th[tid].sent[s])) < 0) return rc;'
else go rows 'if (k >= 8u + 2u * G)' 'if (k >= 7u + 2u * G)'; go slots 'const uint32_t k = take(o), s = (*cur + *held) % SC3_PPL_LD;
        if (k >= 8u' 'const uint32_t k = take(o), s = *held % SC3_PPL_LD;
        if (k >= 8u'; go wait 'g = o->th[tid].tile[s]; PROF_STEP(o, tid, g < G ? SC3_PPA_P_KEYS : SC3_PPA_P_VALUES);
    PROF_ROWS(o, tid, rc = list_wait(r, o->th[tid].sent[s])); if (rc < 0) return rc;' 'g = o->th[tid].tile[s]; if (o->th[tid].tile[s] % 9u && (rc = list_wait(r, o->th[tid].sent[s])) < 0) return rc;'; fi; go flush 'else list_flush(o, k - n);' 'else if (k > n) list_flush(o, k - n);'
go end 'o->th[tid].q = o->th[tid].end = 0u;' 'o->th[tid].q = 0u;'; go head 'if (o->bt >= o->M && !o->kv) {' 'if (0) {'; go stale 'const uint32_t k = o->kind; atomic_store_explicit(&o->scored.v, 0u, memory_order_relaxed);' 'const uint32_t k = o->kind;'; go barrier '== SC3_PPA_HVX) {
        if ((rc = list_next' '== 6u) {
        if ((rc = list_next'
# HELP=1: the thread of the matrix unit takes tasks, too. Faults: before they can be done; without being the only one who takes a task; counted twice
if [ -n "${HELP:-}" ]; then go help-soon 'if (u >= 8u + SC3_PPL_LAG || (k < 16u ? u < 8u && get(&o->scored) <= u : u >= SC3_PPL_LAG && get(&o->summed) <= u - SC3_PPL_LAG)) return 0;' 'if (u >= 8u + SC3_PPL_LAG) return 0;'
  go help-race 'if (!atomic_compare_exchange_strong_explicit(&o->next.v, &v, v + 1u, memory_order_relaxed, memory_order_relaxed)) return 0;' 'nap(); atomic_store_explicit(&o->next.v, v + 1u, memory_order_relaxed);'; go help-lost 'if ((rc = SOFT(o, tid, u, k)) < 0) return rc; SYNC(); atomic_fetch_add_explicit(&o->soft[u].v, 1u, memory_order_release); } }
    else if (u >= SC3_PPL_LAG)' 'if ((rc = SOFT(o, tid, u, k)) < 0) return rc; } }
    else if (u >= SC3_PPL_LAG)'; H_='help-soon help-race help-lost'; fi
for x in "${J[@]}"; do wait $x || fail=1; done
for f in ${H_:-} softmax gate sums count ring $L flush end head stale barrier; do cat $f.res; done
[ $fail = 0 ] && echo "LIST ORDER PASS" || { echo "LIST ORDER FAIL"; exit 1; }
