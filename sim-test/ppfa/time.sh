#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# INT=1: the integer steps, too. NEW_ROWS=1: and rows in 5 and 4 bits, both ways
# ppfa/time.sh OUT [TREE]: cycles of the softmax, the gate and the arranging of new pools of attention over lists with TREE's sources, one thread, stalls counted; about 20 seconds. Output goes to files: the first FEX call may start a server that keeps a pipe open.
H=$(cd "$(dirname "$0")" && pwd); O=${1:?}; L=$(cd "${2:-$H/../..}" && pwd); W=$L/candidate/engine; P=$W/sc2/sc3_session_dsp; mkdir -p $O; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); X=${X86-/usr/bin/FEX}
run() {
$X $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -G0 -mllvm -enable-xqf-gen=true -O2 -w $1 -DSC3_PPM_SOFT_HMX=1 ${NEW_ROWS:+-DNEW_ROWS=1} ${INT:+-DSC3_PP_INT=1} -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_FA=1 -DSC3_QWEN4_FA_OPT=1 -DSC3_QWEN4_QSA_BLOCKS=1 -I$P -I$W/sc2 -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef $H/time_main.c ${NEW_ROWS:+$P/sc3_kv_rows.c} $W/dsp/elem_hvx.c -lhexagon -lm -Wl,--no-threads -Wl,--unresolved-symbols=ignore-all -o $O/$2.elf > $O/$2.build 2>&1 < /dev/null; grep -E 'error|undef' $O/$2.build | head -5
timeout ${LIMIT:-80} $X $B/hexagon-sim --mv81 --timing --simulated_returnval $O/$2.elf > $O/$2.log 2>&1 < /dev/null; grep -E '^(PART|DONE)' $O/$2.log || tail -3 $O/$2.log
}
for n in ${ROWS_OF:-1 3 8}; do run -DROWS=$n rows$n & done; run "" soft & wait
