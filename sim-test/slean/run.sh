#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need 
# run.sh OUT: the lean work area's regions (SC3_S_LEAN); the planted faults must fail
O=$1; mkdir -p "$O"; O=$(realpath "$O"); cd "$(dirname "$0")/../.."; . "$HEXED_ROOT/cli/quasar/common-switches.sh"
D=(); for x in $COMMON SC3_MULTI_ARENA=1 SC3_MULTI_PD_EXTVA=1 SC3_SESSION_YIELD=1 $(printf 'SC3_QWEN4_%s=1 ' GDN GDN_TOKENLOOP GDN_OPT MOE MOE_TOKENLOOP MOE_POOL FA QSA QSA_HVX MIXED LEAN_CACHE HC CHAIN QUASAR PLE QSA_ATTN) SC3_ALL_FORMATS=1 SC3_TWO_TOK=1 SC3_PP_BATCH=1 SC3_S_LEAN=1; do D+=("-D$x"); done; bad=0
c() { gcc -w "${D[@]}" "${@:2}" -Icandidate/engine/sc2 -o $O/$1 sim-test/slean/main.c && $O/$1 > $O/$1.txt; }
c good && cat $O/good.txt || { cat $O/good.txt; bad=1; }
for f in 400000 2000000 6291456; do if c less$f -DLESS=$f; then echo "FAIL: $f bytes fewer not noticed"; bad=1; else echo "ok: $f bytes fewer are noticed"; fi; done
echo "SLEAN $([ $bad = 0 ] && echo PASS || echo FAIL)"; exit $bad
