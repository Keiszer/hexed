#!/bin/bash
# ppfew/ctl.sh OUT: the order of the steps of sc3_pp_mat_few.inc with eight real threads (no simulator) and a check of the order of all accesses, then planted faults, which must all be caught Give it several cores: on a single one unit-twice is missed, two threads never take a unit at the same moment (2026-12-30).
H=$(cd "$(dirname "$0")" && pwd); P=$(cd $H/../../candidate/engine/sc2/sc3_session_dsp && pwd); O=${1:?}; mkdir -p $O; cd $O; export P H O
bld() { gcc -std=gnu11 -O2 -w -pthread -DSC3_PPX_CTL -DSC3_PP_INT=1 -DSC3_PP_SMALL=1 -I$H -I$P -I$H/../ppmat "-DSRC=\"$2\"" -o $1 $H/ctl.c; }; export -f bld; fail=0
bld good $P/sc3_pp_mat.c || exit 1;
cases() { for m in 1 2 3 4 5 6 7 8; do for f in 408 456 472 552 720 840 1088; do echo "$m 2048 12288 $f 0x750800"; echo "$m 4096 2048 $f 0x7F0000"; done; done; echo "6 4096 2048 1088 0x620000"; for m in 1 2 5 8; do for f in 408 720 840 1088; do echo "$m 2048 36864 $f 0x800000"; done; done; echo "5 2048 27136 720 0x800000"; }
n=0; x=$(cases | awk '{print $0, NR}' | xargs -P ${JOBS:-4} -I{} bash -c 'echo "{}: $(${CALM:-} timeout 100 ./good {} || echo "FAIL ended")"'); echo "$x" | grep -v PASS; n=$(grep -c PASS <<< "$x"); echo "$n of 130 right"; [ $n = 130 ] || fail=1
g=$(for f in 408 456 552 720 840 1088; do for m in 1 2 5 8; do for s in 1 2 3 4; do echo "$m 4096 2048 $f 0x7F0000 $s"; done; done; done | xargs -P ${JOBS:-4} -I{} bash -c 'echo "{}: $(GAP=1 timeout 100 ./good {} || echo "FAIL ended")"'); grep -v 'PASS.*a gap' <<< "$g"; n=$(grep -c 'PASS.*a gap' <<< "$g"); echo "with a gap: $n of 96 right"; [ $n = 96 ] || fail=1
for t in 0 3 7; do x=$(timeout 60 ./good 6 2048 12288 720 0x750800 $t $t); echo "transfer of thread $t lost: $x"; grep -q PASS <<< "$x" || fail=1; done
x=$(./good 6 4096 2048 1088 0x500000 1); [ "$x" = REFUSED ] && echo "too little room: refused" || { echo "too little room: $x"; fail=1; }
bug() { IFS='~' read -r n a b <<< "$1"; mkdir -p $n; cp $P/sc3_pp_mat.c $n/; python3 - "$P/sc3_pp_mat_few.inc" $n/sc3_pp_mat_few.inc "$a" "$b" <<'Y' || { echo "$n NOT PLANTED"; return; }
import sys
s=open(sys.argv[1]).read(); assert s.count(sys.argv[3])==1; open(sys.argv[2],'w').write(s.replace(sys.argv[3],sys.argv[4]))
Y
  bld $n/t $O/$n/sc3_pp_mat.c || { echo "$n DOES NOT BUILD"; return; }
  for s in $(seq 1 12); do for c in "5 2048 12288 720 0x750800" "6 4096 2048 1088 ${GAP:+0x7F0000}${GAP:-0x620000}"; do c=${c/%0x7F00001/0x7F0000}; x=$(${CALM:-} timeout 30 $n/t $c $s || echo "FAIL ended"); grep -q FAIL <<< "$x" && { echo "$n caught: $(head -1 <<< "$x")"; return; }; done; done; echo "$n MISSED"; }; export -f bug
r=$(cat <<'L' | tr '\n' '\0' | xargs -0 -P 4 -I{} bash -c 'bug "$1"' _ {}
place~GETF(&o->mul) >= few_free(o, s / o->q)~1
place-one~GETF(&o->mul) >= few_free(o, s / o->q)~GETF(&o->mul) + 1u >= few_free(o, s / o->q)
half~GETF(&o->ready[p + n]) == o->q~GETF(&o->ready[p + n]) >= 1u
inputs~ || GETF(&o->acts) < o->na) return 0;~) return 0;
unmultiplied~u >= o->nu || GETF(&o->mul) < le(o->np, (u + 1u) * o->ps)~u >= o->nu || GETF(&o->mul) < le(o->np, u * o->ps)
unloaded~if ((rc = few_to(o, r, tid, o->th[tid].wq[b]))) return rc;~
side-early~GETF(&o->loaded) == SC3_PXF_T && ~
wrap~(!n || few_place(o, p + n) == few_place(o, p) + n) && ~
early-count~few_unpack(o, tid, b, s); few_add(&o->ready[s / o->q]);~few_add(&o->ready[s / o->q]); few_unpack(o, tid, b, s);
no-acquire~GETF(&o->ready[p + n]) == o->q~atomic_load_explicit(&o->ready[p + n], memory_order_relaxed) == o->q
no-acquire-2~u >= o->nu || GETF(&o->mul)~u >= o->nu || atomic_load_explicit(&o->mul, memory_order_relaxed)
no-acquire-3~GETF(&o->mul) >= few_free~atomic_load_explicit(&o->mul, memory_order_relaxed) >= few_free
buffer~k = o->th[tid].nload % SC3_PXF_NRAW;~k = o->th[tid].nload & 1u;
unit-twice~while (!atomic_compare_exchange_weak_explicit(&o->unit, &u, u + 1u, memory_order_relaxed, memory_order_relaxed));~while (0); atomic_store(&o->unit, u + 1u);
ends-early~return atomic_load_explicit(&o->unit, memory_order_relaxed) < o->nu || ~return 
L
); echo "$r"; [ $(grep -c ' caught' <<< "$r") = 15 ] || fail=1
# in half precision a strip stands alone (the general engine's attention and GDN), inputs by DMA or through the cache
h=$(for m in 1 2 3 5 8; do for f in 408 552 720 1088; do for s in 1 2 3; do echo "$m 2048 12288 $f 0x800000 $s"; echo "$m 4096 2048 $f 0x800000 $s"; done; done; done | xargs -P ${JOBS:-4} -I{} bash -c 'echo "{}: $(HALF=1 timeout 100 ./good {} || echo "FAIL ended")"'); grep -v PASS <<< "$h"; n=$(grep -c PASS <<< "$h"); echo "in half precision: $n of 120 right"; [ $n = 120 ] || fail=1
export HALF=1; r=$(cat <<'L' | tr '\n' '\0' | xargs -0 -P 4 -I{} bash -c 'bug "$1"' _ {}
h-ready~GETF(&o->ready[p + n]) == o->q~1
h-place~GETF(&o->mul) >= few_free(o, s / o->q)~1
h-ones~if (!tid && o->q == 1u) few_ones(o);~
h-rest~GETF(&o->acts) < o->na) return 0;~GETF(&o->acts) < (o->m->M + 1u) / 2u) return 0;
h-unloaded~if ((rc = few_to(o, r, tid, o->th[tid].wq[b]))) return rc;~
L
); echo "$r"; [ $(grep -c ' caught' <<< "$r") = 5 ] || fail=1; unset HALF
export GAP=1; r=$(cat <<'L' | tr '\n' '\0' | xargs -0 -P 4 -I{} bash -c 'bug "$1"' _ {}
g-early~ && GETF(&o->mul) >= o->ns) { o->th[tid].sent~) { o->th[tid].sent
g-almost~GETF(&o->mul) >= o->ns) { o->th[tid].sent~GETF(&o->mul) + 1u >= o->ns) { o->th[tid].sent
g-order~GETF(&o->mul) >= o->ns) { o->th[tid].sent~atomic_load_explicit(&o->mul, memory_order_relaxed) >= o->ns) { o->th[tid].sent
g-again~(p - o->ns) % o->nf) + o->rot~(p - o->ns) % o->ns) + o->rot
g-forgotten~    if (o->after && !o->th[tid].sent) return 0;~
g-twice~o->th[tid].sent = 1u;~
g-rot~o->rot = hi % ns;~o->rot = (hi + 1u) % ns;
L
); echo "$r"; [ $(grep -c ' caught' <<< "$r") = 7 ] || fail=1; unset GAP
[ $fail = 0 ] && echo "FEW CONTROL TEST PASS" || { echo "FEW CONTROL TEST FAIL"; exit 1; }
