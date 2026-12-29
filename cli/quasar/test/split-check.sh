#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/hexed-env.sh"; need HEXED_LLAMA_ROOT
# split-check.sh MOCK_BIN OUT: he_plan.h, then all 40 layers on the CPU stand-in as an NPU before v81 would get them: every session is set up by the engine's own code with areas of the real
# sizes, which pass the engine's own checks, and takes no more than was planned. The weights are not packed (MOCK_NOFILL), so it needs about 1 GB, whatever the program thinks (QUASAR_GEN_TEST_FREE); the tokens it says mean nothing.
# MORE: options for the program, for example --cache-type-v q4_0. MOCK_BIN: from mock-build.sh with PP_BATCH=1, or the cases with a batch are refused.
Q=$(realpath "$1"); mkdir -p "$2"; O=$(realpath "$2"); cd "$(dirname "$0")/../../.."; T=$HEXED_LLAMA_ROOT; bad=0
M=${MODEL:-$T/models/quasar-swift-iq3s/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf}; TB=${TABLE:-$T/models/unbound-engram/Qwen4-35B-A3B-Unbound-engram-BF16.gguf}
gcc -O2 -Wall -Wextra -Werror -Icli/quasar -o $O/split_test cli/quasar/test/split_test.c && $O/split_test || bad=1
export QUASAR_GEN_TEST_NEAR=1 MOCK_NOFILL=1 OMP_NUM_THREADS=2 MOCK_LOCK=$O/lock MOCK_CACHE=100000000
for c in ${CASES:-4096:4096 8192:0 131072:512}; do ctx=${c%:*}; b=${c#*:}; rm -f $O/log*
    QUASAR_GEN_TEST_FREE=30000000000 QUASAR_BATCH=$b timeout 300 $Q --model $M --table $TB --engine $Q --context $ctx --prompt-ids 760 --gen-tokens 1 ${MORE:-} --log $O/log > $O/out 2> $O/err
    cat $O/log $O/log.* 2>/dev/null | python3 -I -c '
import re,sys
t=sys.stdin.read(); s=[(int(a),int(b),int(x),int(y)) for x,y,a,b in re.findall(r"SESSION rc=(\d+) stage=(\d+) .*?\(blk (\d+)-(\d+)\)",t)]; got=[float(x) for x in re.findall(r"ordinary memory ([\d.]+) GB",t)]; most=[float(x) for x in re.findall(r"PLANNED at most ([\d.]+) GB",t)]
s.sort(); ok=bool(s) and all(x==0 and y==8 for _,_,x,y in s) and [b for a,e,_,_ in s for b in range(a,e+1)]==list(range(40)) and all(a!=1 for a,*_ in s) and len(got)==len(most)==len(s) and all(g<=m<=g+.1 for g,m in zip(got,most)) and t.count("ENGINE_CHECKS_OK")==len(s)
print("context '$ctx' batch '$b': %d sessions, layers %s; GB taken / planned at most: %s: %s"%(len(s)," ".join("%d-%d"%x[:2] for x in s)," ".join("%.2f/%.2f"%x for x in zip(got,most)),"ok" if ok else "FAIL")); sys.exit(not ok)' || { bad=1; tail -5 $O/err; [ $b = 0 ] || ! cat $O/log* 2>/dev/null | grep -q 'stage=48 arena_rc=2000' || echo 'the stand-in knows no batches: build it with PP_BATCH=1'; }
done
# what is chosen for the memory there is (QUASAR_GEN_TEST_FREE): stops before anything is loaded, because the log cannot be written. An IQ2_XXS file is imitated by its header
I=$(printf '760,%.0s' {1..3000})760; pick() { local n=$1 m=$2 f=$3 w; shift 3; local e; e=$(QUASAR_GEN_TEST_FREE=$f timeout 60 $Q --model $m --table $TB --engine $Q --context 4096 --prompt-ids $I --log /nowhere/x 2>&1 >/dev/null)
    for w in "$@"; do case "$w" in !*) [[ $e != *"${w#!}"* ]];; *) [[ $e == *"$w"* ]];; esac || { echo "FAIL $n: '$w' in: ${e:0:700}"; bad=1; return; }; done; echo "ok   $n"; }
export QUASAR_S_LEAN=0 # as without SC3_S_LEAN; with it: below
python3 -I cli/quasar/test/fake_quant.py $M $O/low.gguf 11860000000 IQ2_XXS Q2_K
pick "room for all" $M 25000000000 "8 DSP sessions" "batch of 4096" "!little memory" "cannot write there"; pick "smaller batches" $M 18100000000 "7 DSP sessions" "batches of 2048 tokens, not 4096" "!smallest kernels"
pick "no smaller kernels in this file" $M 12000000000 "not enough free memory" "GB missing" "smaller file of this model" "!--compact"; pick "fast kernels fit" $O/low.gguf 16000000000 "6 DSP sessions" "!little memory"
pick "smallest kernels" $O/low.gguf 14000000000 "smallest kernels, as with --compact: 11.6 GB of weights instead of 14.0" "batch of 4096" "!one token at a time"; pick "smallest kernels, small batches" $O/low.gguf 12900000000 "smallest kernels" "batches of 1024 tokens"
pick "too little for either" $O/low.gguf 11000000000 "not enough free memory" "closing other programs"
if grep -q QUASAR_S_LEAN $Q; then # 64 MB less in every session
    export QUASAR_TEST_LINKS=4; pick "four connections, whole work area" $O/low.gguf 14500000000 "5 connections to the NPU needed"
    export QUASAR_S_LEAN=1; pick "four connections, lean work area" $O/low.gguf 14500000000 "4 DSP sessions" "smallest kernels"; unset QUASAR_TEST_LINKS
    pick "lean: one part less" $M 25000000000 "7 DSP sessions" "batch of 4096"; fi
unset QUASAR_S_LEAN
python3 -I cli/quasar/test/fake_quant.py $M $O/few.gguf 11200000000 IQ2_XXS Q2_K
# connections, not memory, are what is short. A batch that was asked for is taken or refused; without one the largest that fits, never none
few() { local n=$1 c=$2 b=$3 w; shift 3; local e; e=$(QUASAR_TEST_LINKS=4 QUASAR_GEN_TEST_FREE=20000000000 ${b:+env QUASAR_BATCH=$b} timeout 60 $Q --model $O/few.gguf --table $TB --engine $Q --context $c --compact --cache-type-k q4_0 --cache-type-v q4_0 --prompt-ids $I --log /nowhere/x 2>&1 >/dev/null)
    for w in "$@"; do case "$w" in !*) [[ $e != *"${w#!}"* ]];; *) [[ $e == *"$w"* ]];; esac || { echo "FAIL $n: '$w' in: ${e:0:700}"; bad=1; return; }; done; echo "ok   $n"; }
few "four connections, chosen" 32768 "" "only 4 safe NPU connections are free" "4 DSP sessions" "in batches of" "!little memory"
few "four connections, asked for and fits" 32768 256 "4 DSP sessions" "batch of 256" "cannot write there"
few "four connections, asked for and too large" 32768 768 "batches of 768 tokens do not fit beside a context of 32768" "it takes 5 connections" "What fits: a batch of" "with batches of 768" "!DSP sessions;"
# the longest context that goes without a batch: no batch beside it, so no start unless single tokens are asked for
bare() { [[ $(QUASAR_TEST_LINKS=4 QUASAR_GEN_TEST_FREE=20000000000 QUASAR_BATCH=0 timeout 60 $Q --model $O/few.gguf --table $TB --engine $Q --context $1 --compact --cache-type-k q4_0 --cache-type-v q4_0 --prompt-ids $I --log /nowhere/x 2>&1 >/dev/null) == *"4 DSP sessions"* ]]; }
c=32768; h=65536; while ((h - c > 256)); do m=$(((c + h) / 512 * 256)); if bare $m; then c=$m; else h=$m; fi; done
few "four connections, $c tokens, no batch fits" $c "" "no prompt batch fits beside a context of $c" "with batches of 512" "-b 0" "!DSP sessions;"
few "four connections, $c tokens, one at a time asked for" $c 0 "4 DSP sessions" "!in batches of"
few "four connections, too much even without batches" 100000 "" "connections to the NPU needed" "!-b 0"
echo "SPLIT CHECK $([ $bad == 0 ] && echo PASS || echo FAIL)"; exit $bad
