#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# moefew/router_time.sh OUT: cycles of router_time.c, cycle-accurate simulator, one thread. No DSP.
H=$(cd "$(dirname "$0")" && pwd); O=${1:?}; P=$H/../../candidate/engine/sc2/sc3_session_dsp; mkdir -p $O; export QEMU_LD_PREFIX=$FEX_MNT; B=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04/Tools/bin
/usr/bin/FEX $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -G0 -O2 -w -mllvm -enable-xqf-gen=true -I$P $H/router_time.c -lhexagon -o $O/r.elf > $O/r.build 2>&1 < /dev/null; grep -E 'error|undefined' $O/r.build && exit 1
timeout 100 /usr/bin/FEX $B/hexagon-sim --mv81 --timing --simulated_returnval $O/r.elf > $O/r.log 2>&1 < /dev/null; grep -E '^(PART|PASS|FAIL)' $O/r.log || tail -5 $O/r.log
