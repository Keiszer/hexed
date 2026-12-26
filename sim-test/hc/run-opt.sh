#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# run-opt.sh DATA_DIR [old]: the integer hyper-connection kernels (or the float ones) against hc_ref's exact results, in the simulator. Uses SIMDIR.
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; DATA=$(realpath "$1"); V=${2:-opt}; cd "${SIMDIR:?}" || exit 2; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; X=; [ $V = old ] || X=-DSC3_QWEN4_HC_OPT=1
F="-DSC3_QWEN4_QUASAR=1 $X -mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -fvectorize -fno-lto -G0 -fpic -mllvm -enable-xqf-gen=true -O2 -w"; P="taskset -c ${CPUS:-6-9}"
for f in $W/sc2/sc3_session_dsp/sc3_qwen4_hc.c $W/sc2/sc3_session_dsp/sc3_qwen4_hc_opt.c $W/dsp/elem_hvx.c; do $P ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $f -o $V.$(basename $f .c).o & p+=($!); done; for x in "${p[@]}"; do wait $x || exit 6; done
for k in ${SITES:-0 1 2}; do cat $DATA/case${k}_?.bin > cases$k.bin; ${X86-/usr/bin/FEX} $B/hexagon-clang ${F/-O2/-O1} $I "-DSITE=\"$DATA/site$k.bin\"" "-DCASES=\"cases$k.bin\"" -c $H/hc_main.c -o $V.m$k.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $V.m$k.o $V.sc3_qwen4_hc.o $V.sc3_qwen4_hc_opt.o $V.elem_hvx.o -lhexagon -lm -o $V$k.elf || exit 7; done
one() { IFS=: read -r k p a b t <<< "$1"; L=$V.$1.log; timeout ${LIMIT:-200} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 ${t:+--timing} --simulated_returnval $V$k.elf -- $p $a $b > $L 2>&1; echo "== $V site$k part$p cases $a-$b ${t} rc=$?"; grep -E '^(case|FAIL|PASS|packets)|rror:|xception' $L | cut -c1-170; }
export -f one; export V B; printf '%s\n' ${CASES:-0:0:0:2 0:0:2:4 0:0:4:6 1:0:0:3 1:0:3:6 2:0:0:3 0:1:0:0} | $P xargs -P ${JOBS:-3} -I{} bash -c 'one {}'
[ $V = old ] || { $B/hexagon-llvm-objdump -d --mattr=+hvxv81,+hvx-length128b opt.sc3_qwen4_hc_opt.o > opt.dis; echo "lossy saves: $(/usr/bin/python3 -B $H/../spill.py opt.dis)"; }
