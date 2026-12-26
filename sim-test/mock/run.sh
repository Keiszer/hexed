#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT LLAMA_BUILD HEXED_LLAMA_ROOT HEXED_MOCK_DATA
# mock/run.sh OUT [harness.c]: run the mixed test on the CPU, clean and with four planted faults
O=$1; H=${2:-candidate/engine/sc2/sc3_q4mix_main.c}; mkdir -p $O; D=candidate/engine/sc2; T=$HEXED_LLAMA_ROOT; SDK=$HEXAGON_SDK_ROOT; G=$LLAMA_BUILD
B5=${BUILD:-${HEXED_MOCK_BUILD:?set BUILD or HEXED_MOCK_BUILD, see local.env.example}}
/usr/bin/python3 -B sim-test/mock/extract.py $O/real_checks.h || exit 1
. "$HEXED_ROOT/cli/quasar/common-switches.sh"; FL=$(for x in $COMMON SC3_MULTI_ARENA=1 SC3_QWEN4_GDN=1 SC3_QWEN4_GDN_TOKENLOOP=1 SC3_QWEN4_MOE=1 SC3_QWEN4_MOE_TOKENLOOP=1 SC3_QWEN4_FA=1 SC3_QWEN4_QSA=1 ${HCDATA:+SC3_QWEN4_HC=1} ${CHAIN:+SC3_QWEN4_CHAIN=1}; do printf -- '-D%s ' $x; done)
gcc -std=gnu11 -O2 -w $FL -DSC3_QWEN4_MIXED=1 -I$O -I$B5/dsp -I$D -I$SDK/incs -I$SDK/incs/stddef -I$G/include $H sim-test/mock/mock.c $B5/sc3_repack.o $B5/sc2_loader.o -L$G/lib -Wl,-rpath,$G/lib -lggml-cpu -lggml-base -lm -o $O/mix || exit 1
Q=$HEXED_MOCK_DATA; M=$T/models/Qwen4-35B-A3B-Unbound-iq4nl-20gbfit
run() { mkdir -p $O/$1; MOCK_BUG=$2 timeout 100 $O/mix x $M/*00006-of*.gguf $Q/plan-moe $Q/pack-probeb/pack.bin $O/$1 1 $3 $HCDATA 2>&1 | grep -E 'ENGINE|MIXED|LAYER0|HC|CHAIN|OVERALL|FAIL|OVERW' | head -9 | tr '\n' ';'; echo; }
export -f run; export O M Q HCDATA
{ for b in ${BUGS:-0 1 2 3 4 5 ${HCDATA:+6} ${CHAIN:+7 8}}; do echo "r$b $b all"; done; for k in moe gdn fa; do echo "$k 0 $k"; done; } | xargs -P 4 -L 1 bash -c 'x=$(run $0 $1 $2); echo "== $0 (planted fault $1, blocks $2): $x"' | sort
echo "== alone vs mixed"; /usr/bin/python3 -B sim-test/subset.py $O/r0 $O/moe $O/gdn $O/fa; echo "== planted mix-up (must report gdn)"; /usr/bin/python3 -B sim-test/subset.py $O/r5 $O/moe $O/gdn $O/fa
