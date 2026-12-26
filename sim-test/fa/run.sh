#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# run.sh [extra compiler flags]: simulator check of the faster attention. Uses SIMDIR.
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; mkdir -p ${SIMDIR:?} && cd ${SIMDIR:?} || exit 9; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin
F="-DSC3_QWEN4_FA=1 -DSC3_QWEN4_FA_OPT=1 -mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -G0 -O2 -fPIC -mllvm -enable-xqf-gen=true -Wall -Wno-unused $*"; I="-I$W/sc2/sc3_session_dsp -I$W/dsp -I$SDK/incs -I$SDK/incs/stddef"
for f in $W/sc2/sc3_session_dsp/sc3_qwen4_fa.c $W/sc2/sc3_session_dsp/sc3_qwen4_fa_opt.c $W/dsp/elem_hvx.c $H/fa_main.c; do taskset -c 12-14 ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $f -o $(basename $f .c).o || exit 6 & done; wait
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -G0 -Wl,--no-threads sc3_qwen4_fa.o sc3_qwen4_fa_opt.o elem_hvx.o fa_main.o -lhexagon -lm -o fa.elf || exit 7
one() { local t=; [[ $1 != *time* ]] || t=--timing; timeout ${LIMIT:-170} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 $t --simulated_returnval fa.elf -- $1 > "out.${1// /-}" 2>&1; echo "== cases $1 rc=$?"; grep -vE '^\s*$|INFO|Done|Insns|Pcycles|Ratio|packets' "out.${1// /-}"; }
export -f one; export B; printf '%s\n' ${CASES:-0:4 5:5 6:6 1:1:time 4:4:time 6:6:time} | tr ':' ' ' | taskset -c 12-14 xargs -P ${JOBS:-3} -I{} bash -c 'one "{}"'
$B/hexagon-llvm-objdump -d --mattr=+hvxv81,+hvx-length128b sc3_qwen4_fa_opt.o > opt.dis; /usr/bin/python3 -B $H/../spill.py opt.dis
