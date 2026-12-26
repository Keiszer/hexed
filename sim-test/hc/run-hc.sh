#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# run-hc.sh [BUILD_DIR]: 4 simulator checks. With BUILD_DIR, uses that library build's own sc3_qwen4_hc object.
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; S=${SIMDIR:?}; T0=${TAG:-iq4nl}; mkdir -p $S $H/logs; [ -n "$1" ] && OBJ=$(cd "$1" && pwd)/dsp/CMakeFiles/sc3session-v81.dir/sc3_qwen4_hc.c.obj
cd $S; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
F="-DSC3_QWEN4_QUASAR=1 -mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-lto -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w"
[ -n "$OBJ" ] || { ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/sc2/sc3_session_dsp/sc3_qwen4_hc.c -o hc.o || exit 6; OBJ=$PWD/hc.o; }
${X86-/usr/bin/FEX} $B/hexagon-clang ${F/-fno-lto/-flto} $I -c $W/dsp/elem_hvx.c -o el.o || exit 6
[ -s data/site2.bin ] || { echo "run hc_ref first"; exit 3; }
for k in 0 1 2; do cat data/case${k}_?.bin > cases$k.bin; ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w -DSC3_QWEN4_QUASAR=1 $I "-DSITE=\"data/site$k.bin\"" "-DCASES=\"cases$k.bin\"" -c $H/hc_main.c -o m$k.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads m$k.o el.o $OBJ -lhexagon -lm -o hc$k.elf 2>&1 | grep -E 'error|undefined'; [ -e hc$k.elf ] || exit 7; done
SRC=$(cat $OBJ $H/hc_main.c | sha256sum | cut -c1-12)
one() { IFS=: read -r k p a b <<< "$1"; L=$H/logs/$T0.site$k.part$p.$a-$b.$SRC.log; timeout 300 nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval hc$k.elf -- $p $a $b > $L 2>&1; echo "== site$k part$p cases $a-$b: $(grep -E '^(PASS|FAIL)|rror:|xception' $L | tr '\n' ' ') $(grep -oE 'x [0-9.e-]+ res' $L | awk '{if($2>m)m=$2} END{if(m)print "worst x " m}') $(grep packets $L)"; }
export -f one; export B H SRC T0
printf '%s\n' {0,1,2}:0:{0:2,2:4,4:6} 0:1:0:0 | nice -n 10 xargs -P ${JOBS:-2} -I{} bash -c 'one {}'
$B/hexagon-llvm-objdump -d $OBJ > hc.dis; /usr/bin/python3 -B $H/../spill.py hc.dis; echo "obj $(sha256sum $OBJ | cut -c1-12)"
