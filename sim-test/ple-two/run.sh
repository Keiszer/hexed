#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# run.sh: the engram step for two tokens against one at a time, in the simulator, with the engine's control code; then planted faults that must fail. Uses SIMDIR, no DSP.
W=$(cd "$(dirname "$0")/../.." && pwd); cd $W; export S=${SIMDIR:?} QEMU_LD_PREFIX=$FEX_MNT; mkdir -p "$S"
export T=sim-test/ple-two D=$W/candidate/engine SDK=$HEXAGON_SDK_ROOT; export X=$D/sc2/sc3_session_dsp B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin
export I="-I$D/sc2 -I$X -I$D/dsp -I$SDK/incs -I$SDK/incs/stddef" F="-mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -fno-lto -G0 -mllvm -enable-xqf-gen=true -O2 -fPIC -w" L="-DSC3_TWO_TOK=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_HC=1 -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_FA=1 -DSC3_QWEN4_QSA=1 -DSC3_QWEN4_LEAN_CACHE=1 -DSC3_QWEN4_MOE=1 -DSC3_QWEN4_CHAIN=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_MIXED=1 -DSC3_QWEN4_PLE=1"
for u in $X/sc3_qwen4_ple.c $D/dsp/elem_hvx.c; do ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $u -o $S/$(basename $u .c).o || exit 6; done
one() { O=$S/$1; mkdir -p $O; f=; [ $1 = good ] || f=$1
  /usr/bin/python3 -B $T/extract.py $O/engine_ple.h $f && ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $L -I$O $I -c $T/main.c -o $O/main.o > $O/build.log 2>&1 && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $O/main.o $S/sc3_qwen4_ple.o $S/elem_hvx.o -lhexagon -lm -o $O/t.elf >> $O/build.log 2>&1 || { echo "$1: build failed"; grep -m5 -i error $O/build.log; exit 1; }
  timeout ${LIMIT:-600} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $O/t.elf > $O/out.log 2>&1; echo "$1 $(grep -E '^(PASS|FAIL) fails' $O/out.log || echo "no verdict: $(tail -n 1 $O/out.log | cut -c1-120)") | $(grep -E '^cycles' $O/out.log) $(grep -m2 '^FAIL ' $O/out.log | tr '\n' ';')"; }
export -f one; printf '%s\n' ${CASES:-good slot count input check} | xargs -P 5 -I{} bash -c 'one {}' | tee $S/res.txt
$B/hexagon-llvm-objdump -d --mattr=+hvxv81,+hvx-length128b $S/sc3_qwen4_ple.o > $S/ple.dis; /usr/bin/python3 -B sim-test/spill.py $S/ple.dis | tail -1 | cut -c1-200
[ -n "${CASES:-}" ] || echo "ENGRAM TWO good $(grep -c '^good PASS' $S/res.txt) of 1, planted faults caught $(grep -cE '^(slot|count|input|check) FAIL' $S/res.txt) of 4"
