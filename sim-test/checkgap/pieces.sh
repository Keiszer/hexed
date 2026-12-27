#!/bin/bash
# checkgap/pieces.sh OUT ["-DSC3_QK_SCALAR=1 ..."]: cycles of pieces.c. No NPU. Core: CPUS (default 8).
. "$(dirname "$0")/../chip/env.sh"; H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; O=${1:?}; mkdir -p $O; cd $O || exit 2; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); S="taskset -c ${CPUS:-8} nice -n 5"
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef -DSC3_ALL_FORMATS=1 -DSC3_TWO_TOK=1 $2"; F="$(chip_flags v81) -fvectorize -fno-lto -G0 -fdata-sections -fpic $(xqf v81) -O2 -fPIC -w"
for f in $W/sc2/sc3_session_dsp/sc3_quasar_kern.c $W/dsp/gemv_kernels.c $W/dsp/elem_hvx.c; do $S $X86 $B/hexagon-clang $F $I -c $f -o $(basename $f .c).o > cc.log 2>&1 < /dev/null || { grep error cc.log | head -5; exit 6; }; done
$S $X86 $B/hexagon-clang $(chip_flags v81) -G0 -O1 -w $I $H/pieces.c sc3_quasar_kern.o gemv_kernels.o elem_hvx.o -lhexagon -lm -o p.elf > cc.log 2>&1 < /dev/null || { grep -E rror cc.log | head -5; exit 6; }
$S timeout 280 $X86 $B/hexagon-sim --timing --mv81 --simulated_returnval p.elf > p.log 2>&1 < /dev/null; grep -E '^[0-9]+:|clearing' p.log || tail -5 p.log
