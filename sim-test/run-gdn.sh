#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# run-gdn.sh BUILD_DIR [part:seed ...]  JOBS (default 4). Links the library build's own sc3_gdn_opt object.
H=$(cd "$(dirname "$0")" && pwd); W=$H/../candidate/engine; OBJ=$(cd "$1" && pwd)/dsp/CMakeFiles/sc3session-v81.dir/sc3_gdn_opt.c.obj; shift; JOBS=${JOBS:-4}
S=${SIMDIR:?}; mkdir -p $S $H/logs; cd $S; export QEMU_LD_PREFIX=$FEX_MNT
SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
[ -s real.bin ] || /usr/bin/python3 -B $H/prep_gdn.py real.bin || exit 3
F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -flto -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_GDN_OPT=1 ${X:-} -DSC3_P3_OPT=1 -DSC3_P3_W2=1 -DSC3_ACTB_B=1"
${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/sc2/sc3_session_dsp/sc3_gdn.c -o ref.o && ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/dsp/elem_hvx.c -o el.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B ${X:-} -G0 -O1 -w $I -c $H/gdn_main.c -o main.o || exit 6
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads main.o ref.o el.o $OBJ -lhexagon -lm -o gdn.elf 2>&1 | grep -E 'error|undefined'; [ -e gdn.elf ] || exit 7
[ -n "$NORUN" ] && exit 0; SRC=$(cat $OBJ ref.o $H/gdn_main.c | sha256sum | cut -c1-12); [ $# -gt 0 ] || set -- 0:1 1:1 2:1 3:1 4:1 5:1 6:1 7:1 8:1 0:2 1:2 2:2 3:2 4:2 5:2 6:2
one(){ L=$H/logs/gdn.${1//:/.}.$SRC.log; timeout ${LIMIT:-100} nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 $SIMOPT --simulated_returnval gdn.elf -- ${1//:/ } > $L 2>&1; echo "$1 $(grep -E '^(PASS|FAIL|scale|busiest)|rror|xception' $L | head -6 | tr '\n' ';')"; }; export -f one; export LIMIT B H SRC SIMOPT
printf '%s\n' "$@" | xargs -P $JOBS -I{} bash -c 'one {}' | tee summary.txt; echo "runs=$(wc -l < summary.txt) pass=$(grep -c 'PASS part' summary.txt) obj=$(sha256sum $OBJ | cut -c1-12)"
