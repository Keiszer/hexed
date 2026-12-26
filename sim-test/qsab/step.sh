#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# qsab/step.sh: simulator check of whole indexer steps with pooled keys in blocks. SIMDIR=scratch; IDX=changed copy for a planted fault; DEFS=-DNO_CLEAN; PARTS, JOBS
[ -z "$EIGHT" ] || Q8=-DSC3_QWEN4_QSA_Q8=1 # EIGHT=1: 8-bit keys first
[ -z "$THEN" ] || Q8="$Q8 -DSC3_QWEN4_AHEAD=1" # THEN=1: the next step's transfers queued behind the indexer's weights
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; S=${SIMDIR:?}; mkdir -p $S; P=$W/sc2/sc3_session_dsp; cd $S
export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S || exit 6
I="-I$S -DSC3_QWEN4_FA=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_QSA=1 -DSC3_QWEN4_QSA_HVX=1 -DSC3_QWEN4_QSA_OPT=1 -I$P -I$W/sc2 -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -mllvm -enable-xqf-gen=true -O2 -fPIC -fno-lto"
{ echo '#undef SC3_QWEN4_QSA_OPT'; for x in begin:hvx_begin proj:hvx_proj_worker commit:hvx_commit score:hvx_score_worker finish:hvx_finish; do echo "#define sc3_qsa_${x#*:} old_${x%:*}"; done; echo "#include \"$P/sc3_qwen4_indexer_hvx.c\""; } > old.c
# the objects do not depend on one another: all five side by side
p=()
${X86-/usr/bin/FEX} $B/hexagon-clang $F -Wall -Wno-unused $I -DSC3_QWEN4_QSA_BLOCKS=1 $Q8 -c ${IDX:-$P/sc3_qwen4_indexer_hvx.c} -o idx.o & p+=($!)
${X86-/usr/bin/FEX} $B/hexagon-clang $F -Wall $I -c $P/sc3_qsa_blocks.c -o blk.o & p+=($!)
${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $P/sc3_qsa_q8.c -o q8.o & p+=($!)
${X86-/usr/bin/FEX} $B/hexagon-clang $F -w $I -DSC3_QSA_OLD_LAYOUT=1 -c old.c -o old.o & p+=($!)
${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O2 -w $I -DSC3_QWEN4_QSA_BLOCKS=1 $Q8 $DEFS -c $H/step.c -o step.o & p+=($!)
rc=(7 7 7 7 8); for i in "${!p[@]}"; do wait ${p[i]} || exit ${rc[i]}; done
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -G0 -w -Wl,--no-threads step.o idx.o blk.o q8.o old.o -lhexagon -lm -o step.elf || exit 8
one() { local p=$1 t=$SECONDS; timeout ${LIMIT:-100} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval step.elf -- $p > part$p.out 2>&1; echo "part $p rc=$? $((SECONDS - t)) s $(grep -E 'FAIL|PASS|steps|xcept|rror' part$p.out | head -5 | tr '\n' ';')"; }
export -f one; export B; printf '%s\n' ${PARTS:-0 1 3 2 4} | xargs -P ${JOBS:-3} -I{} bash -c 'one {}'
