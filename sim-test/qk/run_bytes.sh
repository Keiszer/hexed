#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT GGML_SRC HEXED_LOADER
# run_bytes.sh: the prompt path's weights as signed bytes (sc3_qk_bytes). SIMDIR: scratch, TIMING=1: cycle-accurate.
H=$(cd "$(dirname "$0")" && pwd); V=${DSP:-v81}; . $H/../chip/env.sh; CF=$(chip_flags $V); W=$H/../../candidate/engine; S=${SIMDIR:?}; mkdir -p $S; [ -n "$1" ] && OBJ=$(cd "$1" && pwd)/dsp/CMakeFiles/sc3session-$V.dir/sc3_quasar_kern.c.obj
mkdir -p $H/logs; cd $S; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/compute$V*/include/qurt | head -1); L=$H/../..; M=${HEXED_LOADER:-$L}; G=$GGML_SRC
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
F="$CF -fvectorize -fno-lto -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic $(xqf $V) -O2 -fPIC -w ${DEFS--DSC3_ALL_FORMATS=1 -DSC3_PP_INT=1}"
new() { [ ! -s "$1" ] || [ -n "$(find "${@:2}" -newer "$1" 2>/dev/null | head -1)" ]; } # out of date?
D="$W/sc2/sc3_session_dsp"
{ ! new ref $H/qk_ref.c $L/candidate/engine/sc2 || gcc -O2 -w -I $G/include -I $G/src -I $L/candidate/engine/sc2 -o ref $H/qk_ref.c $L/candidate/engine/sc2/{sc3_repack,sc2_loader}.c $M/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread || rm -f ref; } &
if [ -z "$OBJ" ]; then OBJ=$PWD/qk.o; { ! new qk.o $D/sc3_quasar_kern.c $D/sc3_quasar_kern.h $D/sc3_fmt_kern.inc $D/sc3_fmt_tiles.inc $D/sc3_fmt_bytes.inc $D/sc3_ib_loops.inc $D/sc3_ib_q4.inc || ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $D/sc3_quasar_kern.c -o qk.o || rm -f qk.o; } & fi
{ ! new gk.o ${GK:=$W/dsp/gemv_kernels.c} $W/dsp/gemv_kernels.h || ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $GK -o gk.o; } & { ! new el.o $W/dsp/elem_hvx.c || ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/dsp/elem_hvx.c -o el.o; } & wait
[ -s ref ] && [ -s $OBJ ] && [ -s gk.o ] && [ -s el.o ] || exit 6
one() { IFS=: read -r m r k b <<< "$1"; n=$m-$r-$k${b:+-bug$b}; rm -f $n.elf; TILES=1 ./ref $n.bin $m $r $k 7 $b > $n.ref || { echo "$n REF FAILED"; return; }
  ${X86-/usr/bin/FEX} $B/hexagon-clang $CF -G0 -O1 -w ${DEFS--DSC3_ALL_FORMATS=1 -DSC3_PP_INT=1} $I "-DCASE=\"$n.bin\"" $H/${MAIN:-bytes_main}.c $OBJ gk.o el.o -lhexagon -lm -Wl,--no-threads -o $n.elf 2>&1 | grep -E 'error|undefined'
  timeout 280 nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim ${TIMING:+--timing} --m$V --simulated_returnval $n.elf > $H/logs/bytes-$V-$n.log 2>&1; echo "$n $(grep -E '^(PASS|FAIL)' $H/logs/bytes-$V-$n.log | tail -1) $(grep -E 'order|FAIL |cycles a tile' $H/logs/bytes-$V-$n.log | head -4 | tr '\n' '|' | cut -c1-330)"; rm -f $n.elf $n.bin; }
export -f one; export B H I OBJ V CF
printf '%s\n' ${CASES:-762:256:2048 762:512:512 761:256:2048 740:256:2048 740:512:512 646:256:2048 753:256:2048} | nice -n 10 xargs -P ${JOBS:-2} -I{} bash -c 'one {}'
