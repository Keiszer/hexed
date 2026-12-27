#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT GGML_SRC
# run.sh [BUILD_DIR]: every kernel at three shapes, 4 at a time, on the library build's own object when BUILD_DIR is given; then planted errors.
# DSP=v79 or v73: for another DSP version (then without BUILD_DIR).
. "$(dirname "$0")/../chip/env.sh"; V=${DSP:-v81}; export V
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; S=${SIMDIR:?}; mkdir -p $S; [ -n "$1" ] && OBJ=$(cd "$1" && pwd)/dsp/CMakeFiles/sc3session-$V.dir/sc3_quasar_kern.c.obj
cd $S; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/compute$V*/include/qurt | head -1); L=$H/../..; G=$GGML_SRC
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
F="$(chip_flags $V) -fvectorize -fno-lto -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic $(xqf $V) -O2 -fPIC -w ${DEFS--DSC3_ALL_FORMATS=1}"
new() { [ ! -s "$1" ] || [ -n "$(find "${@:2}" -newer "$1" 2>/dev/null | head -1)" ]; } # out of date?
D="$W/sc2/sc3_session_dsp"; LOGS=${LOGS:-$H/logs}; [ $V = v81 ] || LOGS=$S/logs; export LOGS; mkdir -p $LOGS
{ ! new ref $H/qk_ref.c $L/candidate/engine/sc2 || gcc -O2 -w -I $G/include -I $G/src -I $L/candidate/engine/sc2 -o ref $H/qk_ref.c $L/candidate/engine/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread || rm -f ref; } &
if [ -z "$OBJ" ]; then OBJ=$PWD/qk.o; { ! new qk.o $D/sc3_quasar_kern.c $D/sc3_quasar_kern.h $D/sc3_fmt_kern.inc $D/sc3_iq3_loops.inc $D/sc3_iq2_loops.inc $D/sc3_fmt_tiles.inc $W/dsp/sc3_chip_old.h || ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $D/sc3_quasar_kern.c -o qk.o || rm -f qk.o; } & fi
{ ! new gk.o ${GK:=$W/dsp/gemv_kernels.c} $W/dsp/gemv_kernels.h $W/dsp/sc3_chip_old.h || ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $GK -o gk.o; } & { ! new el.o $W/dsp/elem_hvx.c $W/dsp/sc3_chip_old.h || ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/dsp/elem_hvx.c -o el.o; } & wait
[ -s ref ] && [ -s $OBJ ] && [ -s gk.o ] && [ -s el.o ] || exit 6
one() { IFS=: read -r m r k b <<< "$1"; n=$m-$r-$k${b:+-bug$b}; rm -f $n.elf; ./ref $n.bin $m $r $k 7 $b > $n.ref || { echo "$n REF FAILED"; return; }
  ${X86-/usr/bin/FEX} $B/hexagon-clang $(chip_flags $V) -G0 -O1 -w ${DEFS--DSC3_ALL_FORMATS=1} $I "-DCASE=\"$n.bin\"" $H/qk_main.c $OBJ gk.o el.o -lhexagon -lm -Wl,--no-threads -o $n.elf 2>&1 | grep -E 'error|undefined'
  timeout 280 nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim --m$V --simulated_returnval $n.elf > $LOGS/$n.log 2>&1; echo "$n $(grep -E '^(PASS|FAIL)' $LOGS/$n.log | tail -1) $(grep -oE 'worst [0-9.e+naf-]+' $LOGS/$n.log | head -1) $(grep -oE 'per tile.*' $LOGS/$n.log) | $(cut -d' ' -f3- $n.ref)"; rm -f $n.elf $n.bin; }
export -f one; export B H I OBJ
{ [ -n "$CASES" ] && printf '%s\n' $CASES || { for m in 646 649 733 740 745 748 750 751 752 753 756 757; do printf '%s\n' $m:512:2048 $m:2048:512 $m:256:4096; done; echo 701:512:2048; echo 702:256:2048; for m in 646 733 740 745 749 751 753 757; do [ $m = 749 ] || echo $m:512:2048:104001; done; }; } | nice -n 10 xargs -P ${JOBS:-2} -I{} bash -c 'one {}'
