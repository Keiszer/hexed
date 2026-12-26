#!/bin/bash
# run.sh: CASES of ROWS[:FAULT] through sc3_qwen4_fa_tiles.c in the simulator, the matrix unit replaced by plain loops. Faults: swap (rows of a pair not exchanged), mask (rows past the end count), top (each thread its own largest), order (words of two rows not sorted), scale (the sums' 2^-e forgotten), rows (two neighbours of a tile exchanged), scales (of two parts of a row). Uses SIMDIR, no DSP.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
W=$HEXED_ROOT; cd $W; export W S=${SIMDIR:?} QEMU_LD_PREFIX=$FEX_MNT; mkdir -p $S
one() { IFS=: read -r n k <<< "$1"; O=$S/n$n-${k:=good}; mkdir -p $O; D=$W/candidate/engine; X=$D/sc2/sc3_session_dsp; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; I="-I$X -I$D/sc2 -I$D/dsp"
  cp $X/sc3_qwen4_fa_tiles.c $O/tiles.c; case $k in
    swap) sed -i 's/swap_b\[8\] = { 0, 0, 0, 0, 2, 2, 2, 2 }/swap_b[8] = { 0 }/' $O/tiles.c;; mask) sed -i 's/if (r + 8u > n) {/if (0) {/' $O/tiles.c;; order) sed -i 's/z\[4\] = { LO(e), LO(o), HI(e), HI(o) }/z[4] = { LO(e), HI(e), LO(o), HI(o) }/' $O/tiles.c;;
    rows) sed -i 's/Q6_W_vshuff_VVR(b\[j\], a\[j\], -2)/Q6_W_vshuff_VVR(a[j], b[j], -2)/' $O/tiles.c;; scales) sed -i 's/{ LO(a), HI(a), LO(b), HI(b) }/{ HI(a), LO(a), LO(b), HI(b) }/' $O/tiles.c;;
    scale) sed -i 's/0x3C00u - (e << 10)/0x3C00u/' $O/tiles.c;; esac
  [ $k = good ] || ! cmp -s $O/tiles.c $X/sc3_qwen4_fa_tiles.c || { echo "$1: fault not planted"; exit 1; }
  F="-mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -G0 -mllvm -enable-xqf-gen=true -O2 -w"; ${X86-/usr/bin/FEX} $B/hexagon-clang $F -DSC3_QWEN4_FA_TILES=1 -DSC3_PPM_SOFT_HMX=1 $I -c $O/tiles.c -o $O/tiles.o < /dev/null > $O/build.log 2>&1 && ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $D/dsp/elem_hvx.c -o $O/el.o < /dev/null >> $O/build.log 2>&1 && ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -DNROWS=${n}u -DSEED=77u -DLIMIT=${LIMIT_E:-2e-3} -Wl,--no-threads sim-test/fa-tiles/main.c $O/tiles.o $O/el.o -lhexagon -lm -o $O/t.elf < /dev/null >> $O/build.log 2>&1 || { echo "$1: build failed"; command grep error $O/build.log | head -5; exit 1; }
  timeout ${LIMIT:-300} ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $O/t.elf > $O/out.log 2>&1 < /dev/null; echo "$1: $(command grep -E '^(PASS|FAIL)' $O/out.log | tail -${TAILN:-1} | tr '\n' ';' | cut -c1-260)"; }
export -f one; printf '%s\n' ${CASES:-5 64 227 5:swap 227:mask 64:order 227:scale 64:rows 64:scales} | xargs -P ${JOBS:-3} -I{} bash -c 'one {}'
