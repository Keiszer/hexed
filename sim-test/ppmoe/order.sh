#!/bin/bash
# order.sh OUT: the packed order of the experts' results for up to 8,192 tokens against a plain sort; then with one bit less, which must FAIL at 8,192. A few seconds, no simulator, no DSP.
H=$(cd "$(dirname "$0")" && pwd); O=${1:?}; mkdir -p $O; P=$H/../../candidate/engine/sc2/sc3_session_dsp; sed 's/#include "sc3_quasar_kern.h"//' $P/sc3_pp_moe.h > $O/order_h.h
/usr/bin/python3 -I - $P/sc3_pp_moe.c $O/order_body.inc <<'E' || exit 1
import sys
s=open(sys.argv[1]).read()
def cut(a,b): i=s.index(a); return s[i:s.index(b,i)+len(b)]
open(sys.argv[2],'w').write(cut('static uint32_t sort_at[','/* for tests */\n')+cut('#define ORD ','\n')+cut('static uint32_t *order_rows(','\n}\n'))
E
b() { gcc -DSC3_PP_INT=1 -std=gnu11 -O1 -g -w -fsanitize=address,undefined -I$O/$1 -I$O -o $O/order-$1 $H/order.c || exit 1; }
mkdir -p $O/good $O/less; b good; sed 's/^#define ORD 14u/#define ORD 13u/' $O/order_body.inc > $O/less/order_body.inc; cmp -s $O/order_body.inc $O/less/order_body.inc && { echo "NOT PLANTED"; exit 1; }; b less; bad=0
for a in "1 1 0" "8 2 0" "4096 3 0" "4096 4 1" "8190 5 1" "8192 6 0" "8192 7 1"; do x=$(ASAN_OPTIONS=detect_leaks=0 $O/order-good $a 2>&1 | grep -m1 -E '^(PASS|FAIL)|ERROR|error'); echo "$x"; [[ $x == PASS* ]] || bad=1; done
x=$(ASAN_OPTIONS=detect_leaks=0 $O/order-less 4096 3 0 2>&1 | grep -m1 -E '^(PASS|FAIL)|ERROR|error'); echo "13 bits: $x"; [[ $x == PASS* ]] || bad=1; x=$(ASAN_OPTIONS=detect_leaks=0 $O/order-less 8192 6 0 2>&1 | grep -m1 -E '^(PASS|FAIL)|ERROR|error'); echo "13 bits: $x"; [[ $x == PASS* ]] && bad=1
[ $bad = 0 ] && echo "ORDER TEST PASS" || echo "ORDER TEST FAIL"; exit $bad
