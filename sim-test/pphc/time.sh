#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# DEFS="-DSC3_PP_INT=1 -DSC3_PP_SMALL=1" adds the parts for a few tokens. time.sh OUT [TREE]: cycles of the parts of a mix (time_main.c) with TREE's sources; about 20 seconds. X86= runs it under qemu: same cycles, twice the time. Output goes to files: a pipe would wait for the FEX server.
H=$(cd "$(dirname "$0")" && pwd); O=${1:?}; W=$(cd "${2:-$H/../..}" && pwd)/candidate/engine; mkdir -p $O; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-lto -G0 -mllvm -enable-xqf-gen=true -O2 -w -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 $DEFS"
${X86-/usr/bin/FEX} $B/hexagon-clang $F $I $H/time_main.c $W/sc2/sc3_session_dsp/sc3_quasar_kern.c $W/dsp/elem_hvx.c -lhexagon -lm -Wl,--no-threads -Wl,--unresolved-symbols=ignore-all -o $O/time.elf > $O/build.log 2>&1 < /dev/null; grep -E 'error|undefined' $O/build.log && exit 1
timeout ${LIMIT:-60} ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --timing --simulated_returnval $O/time.elf > $O/time.log 2>&1 < /dev/null; grep -E '^(PART|DONE)' $O/time.log
