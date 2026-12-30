#!/bin/bash
# twins/run.sh OUT: the thread tests with two shares on one thread (twins.h), as on an NPU with six vector units: attention, GDN layers, mixes, matrices and experts of prompt batches, the engine's own worker loop with its sleep,
# and the experts of single tokens, pairs and a few. With six and with five threads, SEEDS orders each. Then planted hangs: a wait without SC3_YIELD, which must stop it. One test at a time (each has eight threads); no simulator, no NPU.
cd "$(dirname "$0")/../.."; T=$PWD/sim-test; P=$PWD/candidate/engine/sc2/sc3_session_dsp; mkdir -p ${1:?}; O=$(cd $1 && pwd); bad=0; ran=0; : > $O/res.txt
CC="gcc -std=gnu11 -O2 -w -pthread -include $T/twins/twins.h"
say() { echo "$*" | tee -a $O/res.txt; }
plant() { python3 -I -c '
import sys
s=open(sys.argv[1]).read(); a,b=sys.argv[3:5]; assert s.count(a)>=1,a; open(sys.argv[2],"w").write(s.replace(a,b))' "$@" || { say "NOT PLANTED $2"; bad=1; return 1; }; }
first() { grep -m1 -E '^(PASS|FAIL)|ERROR|runtime error'; }
# name, time limit, command with SEED
ok() { ran=$((ran+1)); local n=$1 l=$2 t=0 k=0 x w s; shift 2; for w in 6 5; do for s in $(seq 1 ${SEEDS:-3}); do t=$((t+1)); x=$(TWINS_=$w timeout $l ${@//SEED/$s} 2>&1 | first); [[ $x == PASS* ]] && k=$((k+1)) || say "  $n, threads=$w seed=$s: ${x:-STOPPED}"; done; done; say "$n: $k of $t right"; [ $k = $t ] || bad=1; }
# name, threads, command: right with eight threads, stands still with fewer
hang() { ran=$((ran+1)); local n=$1 w=$2 x s; shift 2; x=$(TWINS_=8 timeout 400 ${@//SEED/1} 2>&1 | first); [[ $x == PASS* ]] || { say "planted $n: not right even with eight threads: ${x:-STOPPED}"; bad=1; return; }
  for s in 1 2 3 4; do x=$(TWINS_=$w timeout 15 ${@//SEED/$s} 2>&1 | first); [[ $x == PASS* ]] || { say "planted $n: seen with $w threads (${x:-stopped}); right with eight"; return; }; done; say "planted $n: MISSED"; bad=1; }
$CC -DSC3_PP_DMA_ONE=1 -DSC3_PPA_CTL -I$T/ppfa -I$P "-DSRC=\"$P/sc3_pp_fa.c\"" -o $O/fa $T/ppfa/ctl.c && $CC -DSC3_PP_DMA_ONE=1 -DSC3_PPA_CTL -DSC3_QWEN4_QSA_BLOCKS=1 -I$T/ppfa -I$P "-DSRC=\"$P/sc3_pp_fa.c\"" -o $O/fakv $T/ppfa/ctl.c && $CC -DSC3_PPL_CTL -I$T/ppgdn -I$P "-DSRC=\"$P/sc3_pp_gdn_layer.c\"" -o $O/gdn $T/ppgdn/ctl.c \
  && $CC -DSC3_PPH_CTL -DSC3_PP_INT=1 -I$T/pphc -I$P "-DSRC=\"$P/sc3_pp_hc.c\"" -o $O/hc $T/pphc/ctl.c && $CC -DSC3_PPX_CTL -I$T/ppmat -I$P "-DSRC=\"$P/sc3_pp_mat.c\"" -o $O/mat $T/ppmat/ctl.c || exit 1
sed 's/#include "sc3_quasar_kern.h"//' $P/sc3_pp_moe.h > $O/pp_moe_h.h; python3 -B $T/ppmoe/extract.py $O/ctl_body.inc && $CC -DSC3_PP_INT=1 -I$O -I$P -o $O/moe $T/ppmoe/ctl.c || exit 1
# the engine's own worker loop, sleep and share loops
eng() { mkdir -p $O/$1; if [ $2 = gdn ]; then PART=gdn python3 -B $T/ppmoe/engine_extract.py $O/$1/engine_code.inc; else python3 -B $T/ppmoe/engine_extract.py $O/$1/engine_code.inc; fi || return 1; [ -z "$3" ] || { mv $O/$1/engine_code.inc $O/$1/was; plant $O/$1/was $O/$1/engine_code.inc "$3" "$4" || return 1; }
  local D="-DENGINE -DSC3_TWINS=1 -DSC3_PP_BATCH=1 -DSC3_TWO_TOK=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_LEAN_CACHE=1 -I$O/$1 -I$O -Icandidate/engine/sc2"
  if [ $2 = moe ]; then $CC $D -DSC3_QWEN4_MOE=1 -I$T/ppmoe -I$P -o $O/$1/t $T/ppmoe/ctl.c; else $CC $D -DSC3_PPL_CTL -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_GDN_OPT2=1 -I$T/ppgdn -I$P "-DSRC=\"$P/sc3_pp_gdn_layer.c\"" -o $O/$1/t $T/ppgdn/engine.c; fi; }
if [[ ${PARTS:-all} == all ]]; then # PARTS=waits: only from the waits of 1, 2 and a few tokens on
for a in "1 0" "33 7" "513 511" "2048 0" "300 0 f 4000"; do ok "attention $a" 60 $O/fa SEED $a; done; export KV=1; ok "attention, keys and values only" 60 $O/fakv SEED 1024 2047; unset KV; ok "GDN layer" 60 $O/gdn SEED
for m in 1 33 512 2048; do ok "mix $m" 60 $O/hc SEED $m; ok "experts $m" 100 $O/moe $m 1 SEED; ok "matrix $m" 60 $O/mat $m 2048 12288 552 SEED; done
for k in moe gdn; do if eng engine-$k $k; then ok "engine's loops, $k" 100 $O/engine-$k/t; else say "engine-$k NOT BUILT"; bad=1; fi; done
fi
# experts of 1, 2 and a few tokens
waits() { mkdir -p $O/$1; python3 -I $T/twins/waits.py $P $O/$1 "$2" && $CC $3 -I$O/$1 -o $O/$1/t $T/twins/moe_waits.c || { say "$1 NOT BUILT"; bad=1; return 1; }; }
waits waits "" && ok "experts of 1, 2 and a few tokens" 100 $O/waits/t SEED 400; waits calm "" -DSC3_CALM_WAITS=1 && ok "the same with CALM_WAITS" 100 $O/calm/t SEED 400
# planted hangs
eng h-worker moe 'if (gen == my_gen) { SC3_YIELD(); ' 'if (gen == my_gen) { ' && hang "worker loop" 6 $O/h-worker/t; eng h-share moe 'SC3_YIELD(); sched_yield();
    }' 'sched_yield();
    }' && hang "loop of a batch's experts" 6 $O/h-share/t
plant $P/sc3_pp_fa.c $O/h-fa.c 'if (get(&o->scored) <= a) return 0; ' 'while (get(&o->scored) <= a) ; ' && $CC -DSC3_PP_DMA_ONE=1 -DSC3_PPA_CTL -I$T/ppfa -I$P "-DSRC=\"$O/h-fa.c\"" -o $O/h-fa $T/ppfa/ctl.c && hang "wait inside attention" 6 $O/h-fa SEED 300 5
plant $P/sc3_pp_mat.c $O/h-mat.c 'if (get(&o->raw[c % SC3_PPX_NRAW]) != c + 1u) return 0;' 'while (get(&o->raw[c % SC3_PPX_NRAW]) != c + 1u) ;' && $CC -DSC3_PPX_CTL -I$T/ppmat -I$P "-DSRC=\"$O/h-mat.c\"" -o $O/h-mat $T/ppmat/ctl.c && hang "wait inside a matrix" 6 $O/h-mat 2048 2048 12288 552 SEED
plant $P/sc3_pp_gdn_layer.c $O/h-gdn.c 'if (now == *p) return 0;' 'if (now == *p) { while (atomic_load_explicit(&o->phase, memory_order_acquire) == *p) ; return 0; }' && $CC -DSC3_PPL_CTL -I$T/ppgdn -I$P "-DSRC=\"$O/h-gdn.c\"" -o $O/h-gdn $T/ppgdn/ctl.c && hang "wait inside a GDN layer" 6 $O/h-gdn SEED
# No planted hang for the mixes: the only wait there to plant is for lines the same share reads, so it stands still with eight threads, too
# Of the waits of the experts only these two can stand still. one-routed, few-routed, few-chosen and two-second end without a hand-over, too: thread 7 is alone and needs nothing from a share that has not begun. Theirs is there for later changes; loops.sh checks that all have one
for k in meet:6 two-routed:5; do waits h-${k%:*} ${k%:*} && hang "${k%:*}" ${k#*:} $O/h-${k%:*}/t SEED 30; done
want=9; [[ ${PARTS:-all} == all ]] && want=$((want+21)); [ $ran = $want ] || { say "ONLY $ran OF $want CASES RAN"; bad=1; }
[ $bad = 0 ] && say "TWINS TEST PASS" || { say "TWINS TEST FAIL"; exit 1; }
