#!/bin/bash
# run.sh NEW_BUILD CURRENT_BUILD: the engine's GDN control code in the simulator with each build's own kernels, plus two planted faults in the new one; four runs side by side.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
W=$(cd "$(dirname "$0")/../.." && pwd); cd $W; N=$(cd $1 && pwd); C=$(cd $2 && pwd); S=${SIMDIR:?}; export QEMU_LD_PREFIX=$FEX_MNT W N C S
one() { t=$1; O=$S/$t; mkdir -p $O; [ $t = cur ] && b=$C || b=$N; x=-DSC3_QWEN4_GDN_OPT2=1 # both alike: OPT2 has been the default for long and gives other last bits than the way before it (2026-12-28)
  k=0; case $t in nodrain) k=1;; short) k=2;; esac
  D=$W/candidate/engine; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); I="-I$O -I$D/sc2 -I$D/sc2/sc3_session_dsp -I$D/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; J=$b/dsp/CMakeFiles/sc3session-v81.dir
  F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -flto -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w"; L="-DSC3_QWEN4_GDN=1 -DSC3_QWEN4_GDN_OPT=1 -DSC3_P3_OPT=1 -DSC3_P3_W2=1 -DSC3_P3_W5_8T=1 -DSC3_ACTB_B=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_HC=1 $x"
  /usr/bin/python3 -B sim-test/gdn-engine/extract.py $O/engine_gdn.h $k && ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/sc2/sc3_session_dsp/sc3_gdn.c -o $O/ref.o && ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/dsp/elem_hvx.c -o $O/el.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $L $I -c sim-test/gdn-engine/main.c -o $O/main.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $O/main.o $O/ref.o $O/el.o $J/sc3_gdn_opt.c.obj -lhexagon -lm -o $O/t.elf > $O/build.log 2>&1 || { echo "$t: build failed"; tail -5 $O/build.log; exit 1; }
  timeout ${LIMIT:-280} nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $O/t.elf > $O/out.log 2>&1; grep -E '^(token|PASS|FAIL)|xception' $O/out.log > $O/res.txt; }
export -f one; printf '%s\n' new cur nodrain short | xargs -P 4 -I{} bash -c 'one {}'
for t in new cur nodrain short; do echo "== $t"; head -12 $S/$t/res.txt; done
ok=1; grep -q '^PASS' $S/new/res.txt && grep -q '^PASS' $S/cur/res.txt && cmp $S/new/res.txt $S/cur/res.txt || ok=0; for t in nodrain short; do grep -q '^FAIL' $S/$t/res.txt || ok=0; done; [ $ok = 1 ] && echo "ENGINE GDN PASS: same results as the current version, planted faults caught" || { echo "ENGINE GDN FAIL"; exit 1; }
