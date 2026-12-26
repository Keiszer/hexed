#!/bin/bash
# qsab/real.sh OUT XDIR WDIR N [LAYERS]: real.c on llama.cpp's own inputs, JOBS layers at a time, then a planted fault
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine/sc2; O=$1; mkdir -p "$O"
gcc -O3 -march=native -ffp-contract=off -fassociative-math -fno-signed-zeros -fno-trapping-math -Wall -Wno-unused -DSC3_QWEN4_FA=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_QSA=1 -I$W/sc3_session_dsp -I$W -I$W/../dsp $H/real.c $W/sc3_session_dsp/sc3_qwen4_indexer.c -o "$O/real" -lm || exit 7
export O X=$2 WD=$3 N=$4; printf '%s\n' ${5:-3 7 11 15 19 23 27 31 35 39} | xargs -P ${JOBS:-3} -I{} nice -n 5 "$O/real" "$X" "$WD" {} "$N"
echo "planted: $(SHIFT=1 "$O/real" "$X" "$WD" 3 2300)"
