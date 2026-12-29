#!/bin/bash
# ppshare/run.sh OUT WDIR ROPE X...: how much attention has to load behind each choice of rows (share.c), all ten attention layers, without a simulator or the NPU; 25 s on six cores.
# WDIR: w-LAYER.bin (sim-test/qsa-sel/weights.py); X: folders with x-LAYER.bin from llama.cpp, one text behind the other; FROM: the batch's first token
H=$(cd "$(dirname "$0")" && pwd); C=$H/../../candidate/engine/sc2; O=${1:?}; export WD=${2:?} ROPE=${3:?} O; shift 3; mkdir -p "$O"
gcc -O3 -march=native -ffast-math -w -DSC3_QWEN4_FA=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_QSA=1 -I$C/sc3_session_dsp -I$C -I$C/../dsp $H/share.c $C/sc3_session_dsp/sc3_qwen4_indexer.c -o "$O/share" -lm || exit 7
one() { l=$1; shift; a=(); for d in "$@"; do a+=("$d/x-$l.bin"); done; nice -n 10 "$O/share" "$WD" $l ${FROM:-5472} "${a[@]}"; }; export -f one; export FROM
printf '%s\n' 3 7 11 15 19 23 27 31 35 39 | xargs -P ${JOBS:-6} -I{} bash -c 'one "$@"' _ {} "$@" > "$O/share.txt"; /usr/bin/python3 -I $H/table.py "$O/share.txt" 'best,960/380 of every second block,960/256,960/190,960/128,960/380 of two blocks in three,960/256,960/190,1200/256,960/380 of all' ${TOKENS:-3840}
