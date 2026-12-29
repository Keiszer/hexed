#!/bin/bash
# ppmoe/order.sh: order_rows() of sc3_pp_moe.c for up to 16,384 tokens and 7 and 6 vector units against qsort; then with a bit less, which must fail. TMPDIR=scratch; seconds, no simulator, no DSP
H=$(cd "$(dirname "$0")" && pwd); O=$(mktemp -d) || exit 8; trap 'rm -rf -- "${O:?}"' EXIT; sed -n '/^#define ORD /,/^}/p' $H/../../candidate/engine/sc2/sc3_session_dsp/sc3_pp_moe.c > $O/order.inc
for h in 7u 6u; do gcc -O1 -g -fsanitize=address,undefined -DSC3_PPM_HVX=$h -w -I$O -o $O/t $H/order.c && $O/t || { echo "ORDER TEST FAIL"; exit 1; }; done
sed -i 's/#define ORD [0-9]*u/#define ORD 14u/; /_Static_assert/d' $O/order.inc; gcc -O1 -w -I$O -o $O/t $H/order.c && $O/t && { echo "ORDER TEST FAIL: the fault was not found"; exit 1; }; echo "ORDER TEST PASS"
