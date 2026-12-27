#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXED_LLAMA_ROOT
# load/rate.sh OUT MODEL [LAYER]: rate_test.c (RATE in MB/s must be well below what two threads pack), then planted faults that must FAIL. MODEL: a small one (cli/quasar/test/noise_model.sh)
set -uo pipefail; O=$1; mkdir -p $O; O=$(realpath $O); M=$(realpath $2); l=${3:-0}; cd "$(dirname "$0")/../.."; H=candidate/engine/sc2; bad=0
one() { local k=$1; mkdir -p $O/$k; cp $H/*.[ch] $O/$k/; mkdir -p $O/cli $O/$k/../../cli 2>/dev/null; [ $k = none ] || python3 -I -c '
import sys; p, a, b = sys.argv[1:]; s = open(p).read(); assert s.count(a) == 1, s.count(a); open(p, "w").write(s.replace(a, b))' $O/$k/sc3_quasar_load.c "$2" "$3" || { echo "$k: not planted"; bad=1; return; }
  sed -i "s#\"../../../cli/gguf_part.h\"#\"$PWD/cli/gguf_part.h\"#" $O/$k/sc3_gguf_set.h
  [ -s $O/q.o ] || { gcc -O2 -w -I$G/include -I$G/src -c $G/src/ggml-quants.c -o $O/q.o && gcc -O2 -w -I$G/include -I$G/src -c m2/ggml_stubs.c -o $O/s.o; }
  gcc -O2 -w -DSC3_ALL_FORMATS=1 -I$G/include -I$G/src -I$O/$k -o $O/$k/t sim-test/load/rate_test.c $O/$k/{sc3_quasar_load,sc3_repack,sc2_loader}.c $O/q.o $O/s.o -lm -lpthread 2> $O/$k/cc.log || { echo "$k: does not compile"; head -3 $O/$k/cc.log; bad=1; return; }
  r=$(timeout 120 $O/$k/t $M $l ${RATE:-60} 2 | tail -n 1); rm -f $O/$k/*.[ch]; if [ $k = none ]; then echo "as it is: $r"; [[ $r == PASS* ]] || bad=1; elif [[ $r == PASS* ]]; then echo "$k: NOT NOTICED: $r"; bad=1; else echo "$k: noticed: $r"; fi; }
G=$HEXED_LLAMA_ROOT/src-b12977/ggml
one none; one ignored "if (g_rate > 0) pace(j);" ""; one double "(double)n / g_rate * 1e9" "(double)n / g_rate * 5e8"; one unpaid "&g_due, &t, at + d" "&g_due, &t, at"; one lost "if (g_rate > 0) pace(j);" "if (g_rate > 0) { pace(j); if (i == 7) continue; }"
echo "LOAD RATE $([ $bad = 0 ] && echo PASS || echo FAIL)"; exit $bad
