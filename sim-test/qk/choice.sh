#!/bin/bash
# choice.sh OUT: a library with steps chooses 8 bits for the same matrices as one without, unless its session is one of steps (sc3_qk_more). In the simulator, under a minute. DSP=v79: that chip
H=$(cd "$(dirname "$0")" && pwd); . "$H/../../hexed-env.sh"; need HEXAGON_SDK_ROOT; V=${DSP:-v81}; . $H/../chip/env.sh; CF=$(chip_flags $V); W=$H/../../candidate/engine; O=${1:?}; mkdir -p $O; cd $O || exit 1; export QEMU_LD_PREFIX=$FEX_MNT
SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/compute$V*/include/qurt | head -1); X=/usr/bin/FEX
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; F="$CF -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic $(xqf $V) -O2 -w -DSC3_ALL_FORMATS=1 -DSC3_PP_INT=1"
for x in gemv_kernels elem_hvx; do $X $B/hexagon-clang $F $I -c $W/dsp/$x.c -o $x.o & done; for s in 0 1; do $X $B/hexagon-clang $F $([ $s = 0 ] || echo -DSC3_STEPS=1) $I -c $W/sc2/sc3_session_dsp/sc3_quasar_kern.c -o qk$s.o & done; wait
one() { $X $B/hexagon-clang $CF -G0 -O1 -w -DSC3_ALL_FORMATS=1 -DSC3_PP_INT=1 $3 $I $H/choice_main.c qk$2.o gemv_kernels.o elem_hvx.o -lhexagon -lm -Wl,--no-threads -o $1.elf 2>&1 | grep -E 'error|undefined'; timeout 100 $X $B/hexagon-sim --m$V --simulated_returnval $1.elf 2>&1 | grep -E '^[0-9]+ order|^END' > $1.txt; tail -1 $1.txt | grep -qx END || { echo "$1: did not run"; exit 1; }; }
(one without 0 "") & (one quasar 1 -DSC3_STEPS=1\ -DMORE=0) & (one steps 1 -DSC3_STEPS=1\ -DMORE=1) & (one unset 1 -DSC3_STEPS=1) & wait
bad=0; for x in quasar unset; do cmp without.txt $x.txt || bad=1; done; echo "without steps: $(grep -c order without.txt) kinds"; diff without.txt steps.txt | grep '^>' | cut -c1-80
[ "$(diff <(cut -d: -f1 without.txt) <(cut -d: -f1 steps.txt) | grep '^[<>]' | tr -d '\n')" = "> 628 order 0> 733 order 0" ] || { echo "not just Q4_0 and Q4_K more"; bad=1; }
grep order without.txt | grep -v 'up to 4096$' && bad=1; grep order steps.txt | grep -v 'up to 8192$' && bad=1
[ $bad = 0 ] && echo "CHOICE PASS" || { echo "CHOICE FAIL"; exit 1; }
