#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# run.sh DATA_DIR FIRST_WRITTEN N [LAYERS...]: build sel.c for the simulator in DATA_DIR/sim and run it there for every layer.
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; D=$(realpath $1); S=$D/sim; mkdir -p $S; P=$W/sc2/sc3_session_dsp; from=$2 n=$3; shift 3
export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S || exit 6
I="-I$S -DSC3_QWEN4_FA=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_QSA=1 -DSC3_QWEN4_QSA_HVX=1 -DSC3_QWEN4_QSA_OPT=1 -I$P -I$W/sc2 -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -mllvm -enable-xqf-gen=true -O2 -fPIC -fno-lto -w $I -c $P/sc3_qwen4_indexer_hvx.c -o $S/idx.o || exit 7
${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O2 -w $I -c $H/sel.c -o $S/sel.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -G0 -w -Wl,--no-threads $S/sel.o $S/idx.o -lhexagon -lm -o $S/sel.elf || exit 8
cd $D; export B S from n
one() { local t=$SECONDS; timeout 3000 nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $S/sel.elf -- $1 $from $n > $S/$1.out 2>&1; echo "layer $1 rc=$? $((SECONDS - t)) s $(grep -E 'start|finish|PASS|xcept|rror' $S/$1.out | tr '\n' ';')"; }
export -f one; printf '%s\n' "${@:-3 7 11 15 19 23 27 31 35 39}" | tr ' ' '\n' | xargs -P ${JOBS:-6} -I{} bash -c 'one {}'
