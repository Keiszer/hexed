#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# ppfew/bytes.sh: sc3_qk_bytes_few against sc3_qk_bytes on the matrices that run.sh has made in SIMDIR (*.bin there; run it first). STEP: every so many strips. TIMING=1: cycle-accurate.
H=$(cd "$(dirname "$0")" && pwd); cd ${SIMDIR:?}; W=$(cd $H/../../candidate/engine && pwd); P=$W/sc2/sc3_session_dsp; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
export H B P F="-I$PWD -mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-lto -fno-zero-initialized-in-bss -G0 -fdata-sections -mllvm -enable-xqf-gen=true -O2 -w -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_PP_INT=1 -DSC3_PP_SMALL=1 -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
/usr/bin/FEX $B/hexagon-clang $F -c ${KERN:-$P/sc3_quasar_kern.c} -o qkb.o < /dev/null || exit 1
one() { n=bytes-${1%.bin}; /usr/bin/FEX $B/hexagon-clang $F -DSTEP=${STEP:-1} "-DCASE=\"$1\"" $H/bytes.c qkb.o gk.o el.o -lhexagon -lm -Wl,--no-threads -o $n.elf 2>&1 | grep -E 'error|undefined'; timeout ${LIMIT:-900} /usr/bin/FEX $B/hexagon-sim ${TIMING:+--timing} --mv81 --simulated_returnval $n.elf > $n.log 2>&1 < /dev/null; echo "$1: $(grep -E '^(FAIL |format)' $n.log | tr '\n' ' ') $(grep -xE 'PASS|FAIL' $n.log || echo 'FAIL no verdict')"; rm -f $n.elf; }; export -f one
printf '%s\n' ${CASES:-$(ls *.bin)} | xargs -P ${JOBS:-4} -I{} bash -c 'one {}'
