#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need 
# df2/own.sh OUT: own_test.c with the engine's code; then planted faults, each must FAIL. No simulator, a few seconds
cd "$(dirname "$0")/../.."; O=${1:?}; mkdir -p $O; P=candidate/engine/sc2/sc3_session_dsp; . "$HEXED_ROOT/cli/quasar/common-switches.sh"; bad=0
D=(); for x in $COMMON SC3_MULTI_ARENA=1 SC3_MULTI_PD_EXTVA=1 $(printf 'SC3_QWEN4_%s=1 ' GDN MOE FA QSA MIXED HC CHAIN QUASAR PLE) SC3_ALL_FORMATS=1 SC3_TWO_TOK=1 SC3_PP_BATCH=1 SC3_DFLASH2=1 SC3_DF2_OWN=1; do D+=("-D$x"); done
one() { local k=$1 a=$2 b=$3; mkdir -p $O/$k; echo 'typedef struct { int x; } dma_ring; typedef unsigned long dma_addr_t; typedef struct { _Alignas(128) char b[128]; } HVX_Vector;
#define SC3_YIELD() ((void)0)' > $O/$k/gemv_kernels.h; cp $P/sc3_dflash2_req.inc $P/sc3_dflash2.h candidate/engine/sc2/sc3_session_layout.h $O/$k/; [ $k = none ] || python3 -I -c '
import sys; d, a, b = sys.argv[1:]; n = 0
for f in ("sc3_dflash2_req.inc", "sc3_session_layout.h"):
    s = open(d + "/" + f).read(); n += s.count(a); open(d + "/" + f, "w").write(s.replace(a, b))
assert n == 1, n' $O/$k "$a" "$b" || { echo "$k: not planted"; bad=1; return; }
  gcc -O1 -march=armv8.2-a+fp16 -w "${D[@]}" -I$O/$k -I$P -o $O/$k/t sim-test/df2/own_test.c 2> $O/$k/cc.log || { echo "$k: does not compile"; grep -m5 error $O/$k/cc.log; bad=1; return; }
  r=$(timeout 30 $O/$k/t | tail -n 1); if [ $k = none ]; then echo "as it is: $r"; [ "$r" = PASS ] || { bad=1; $O/$k/t | head; }; elif [ "$r" = PASS ]; then echo "$k: NOT NOTICED"; bad=1; else echo "$k: noticed"; fi; }
one none; one io "SC3_DF2_PTR(c, SC3_DF2_IO_OFF(hdr))" "SC3_S_PTR(c, SC3_DF2_IO_OFF(hdr))"; one taps "SC3_DF2_PTR(c, SC3_DF2_TAP_OFF(hdr))" "SC3_S_PTR(c, SC3_DF2_TAP_OFF(hdr))"; one kv "SC3_DF2_PTR(c, SC3_DF2_KV_OFF(hdr))" "SC3_S_PTR(c, SC3_DF2_KV_OFF(hdr))"
one area "(c)->arena_base[(c)->n_w_arenas - 1u]" "(c)->arena_base[(c)->n_w_arenas - 2u]"; one size "|| (c)->arena_size[(c)->n_w_arenas - 1u] < SC3_DF2_AREA" ""; one end "== SC3_MA_FLAG_DF2)" "!= 0u)"
echo "DF2 OWN $([ $bad = 0 ] && echo PASS || echo FAIL)"; exit $bad
