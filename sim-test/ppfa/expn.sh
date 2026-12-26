#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# ppfa/expn.sh OUT: the exponential of the softmax alone against exact values, in the simulator; a few seconds. No DSP. A constant that is off must FAIL.
H=$(cd "$(dirname "$0")" && pwd); O=${1:?}; W=$(cd $H/../../candidate/engine && pwd); P=$W/sc2/sc3_session_dsp; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); X=${X86-/usr/bin/FEX}
for f in "" planted; do d=$O/e$f; mkdir -p $d; sed -n '/^INL HVX_Vector expn(/,/^}/p' $P/sc3_pp_fa.c > $d/expn.inc; [ -z "$f" ] || sed -i 's/15126/15926/' $d/expn.inc
  $X $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -mllvm -enable-xqf-gen=true -O2 -w -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -I$d -I$P -I$W/sc2 -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef $H/expn_main.c -lhexagon -lm -Wl,--no-threads -o $d/e.elf > $d/build.log 2>&1 < /dev/null; grep -E 'error|undef' $d/build.log | head -5
  timeout ${LIMIT:-60} $X $B/hexagon-sim --mv81 --simulated_returnval $d/e.elf > $d/log 2>&1 < /dev/null; echo "${f:-as it is}: $(grep -E '^(PASS|FAIL)' $d/log)"; [ -n "$f" ] || grep -E '^(top|hidden)' $d/log; done
