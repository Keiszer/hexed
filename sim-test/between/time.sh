#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# between/time.sh OUT: cycles of time.c, cycle-accurate simulator with its caches, one thread. No DSP.
H=$(cd "$(dirname "$0")" && pwd); O=${1:?}; W=$(cd $H/../.. && pwd)/candidate/engine; mkdir -p $O; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -O2 -w -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_MOE_POOL=1 -DSC3_QWEN4_MOE_OPT=1 -DSC3_TWO_TOK=1 -DSC3_QWEN4_MOE_LEAN=1 -DSC3_PP_INT=1 -DSC3_PP_SMALL=1 -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_GDN_OPT=1 -DSC3_QWEN4_GDN_OPT2=1 -DSC3_QWEN4_GDN_EARLY=1 -DSC3_QWEN4_GDN_LATE_Z=1 -DSC3_QWEN4_GDN_LAZY=1"
/usr/bin/FEX $B/hexagon-clang $F $I $H/time.c -lhexagon -lm -o $O/time.elf > $O/build.log 2>&1 < /dev/null; grep -E 'error|undefined' $O/build.log && exit 1
timeout ${LIMIT:-300} /usr/bin/FEX $B/hexagon-sim --mv81 --timing --simulated_returnval $O/time.elf > $O/time.log 2>&1 < /dev/null; grep -E '^(PART|DONE)' $O/time.log || tail -5 $O/time.log
