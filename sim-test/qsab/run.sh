#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# qsab/run.sh: simulator check of the pooled keys in blocks. SIMDIR=scratch; SRC=changed copy of the source for a planted fault
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; S=${SIMDIR:?}; mkdir -p $S; P=$W/sc2/sc3_session_dsp; cd $S
export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
I="-DSC3_QWEN4_FA=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_QSA=1 -DSC3_QWEN4_QSA_HVX=1 -DSC3_QWEN4_QSA_OPT=1 -I$P -I$W/sc2 -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -mllvm -enable-xqf-gen=true -O2 -fPIC -fno-lto -Wall -Wno-unused"
${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -ffunction-sections -c $P/sc3_qwen4_indexer_hvx.c -o idx.o && ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c ${SRC:-$P/sc3_qsa_blocks.c} -o blk.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O2 -w $I -c $H/main.c -o main.o || exit 7
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -G0 -w -Wl,--no-threads -Wl,--gc-sections main.o blk.o idx.o -lhexagon -lm -o t.elf || exit 8
one() { local s=$SECONDS; timeout ${LIMIT:-100} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval t.elf -- $1 > out$1 2>&1; echo "seed $1 rc=$? $((SECONDS - s)) s: $(grep -E 'FAIL|PASS|cycles|xcept|rror' out$1 | tr '\n' ';')"; }
export -f one; export B; printf '%s\n' ${SEEDS:-0 1 2} | xargs -P ${JOBS:-3} -I{} bash -c 'one {}'
