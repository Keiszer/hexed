#!/bin/bash
# run.sh: the scheduled IQ2 kernels against the plain ones, bit for bit, one program at a time (JOBS=1). SIMDIR = scratch folder; DSP=v81|v79; PAIRS="747:765"; CASES="rows:columns:seed ..."; FAULTS=1: planted errors in every part of a strip, all must FAIL; TWO=1: two inputs, too (its last line, with a planted error, must FAIL)
. "$(dirname "$0")/../chip/env.sh"; V=${DSP:-v81}; H=$(cd "$(dirname "$0")" && pwd); L=$H/../..; W=$L/candidate/engine; G=$(dirname $SDK)/src-b12977/ggml; mkdir -p ${SIMDIR:?}; cd $SIMDIR || exit 2; D=$W/sc2/sc3_session_dsp
Q=$(ls -d $SDK/rtos/qurt/compute$V*/include/qurt | head -1); I="-I$W/sc2 -I$D -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
F="$(chip_flags $V) -fvectorize -fno-lto -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic $(xqf $V) -O2 -fPIC -w -DSC3_ALL_FORMATS=1 -DSC3_TWO_TOK=1"
new() { [ ! -s "$1" ] || [ -n "$(find "${@:2}" -newer "$1" 2>/dev/null | head -1)" ]; }
! new ref $L/sim-test/qk/qk_ref.c $W/sc2 || gcc -O2 -w -I $G/include -I $G/src -I $W/sc2 -o ref $L/sim-test/qk/qk_ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread || exit 6
for x in qk:$D/sc3_quasar_kern.c gk:$W/dsp/gemv_kernels.c el:$W/dsp/elem_hvx.c; do o=${x%%:*}-$V.o; c=${x#*:}; ! new $o $c $D/*.inc $D/*.h $W/dsp/*.h || $X86 $B/hexagon-clang $F $I -c $c -o $o < /dev/null || { rm -f $o; exit 6; }; done
one() { # OLD NEW R K SEED [FLIP BIT]
  n=$1-$2-$3-$4-$5; for m in $1 $2; do ! new $m-$3-$4-$5.bin ref || ./ref $m-$3-$4-$5.bin $m $3 $4 $5 > /dev/null || { echo "$n REF FAILED"; return 1; }; done
  $X86 $B/hexagon-clang $(chip_flags $V) -G0 -O2 -w -DSC3_ALL_FORMATS=1 $I -DOLD=$1 -DNEW=$2 "-DBO=\"$1-$3-$4-$5.bin\"" "-DBN=\"$2-$3-$4-$5.bin\"" ${6:+-DFLIP=$6 -DFBIT=$7} $H/eq_main.c qk-$V.o gk-$V.o el-$V.o -lhexagon -lm -Wl,--no-threads -o eq.elf 2>&1 < /dev/null | grep -E 'error|undefined'
  timeout 280 $X86 $B/hexagon-sim --m$V --simulated_returnval ${TIMING:+--timing} eq.elf > eq.log 2>&1 < /dev/null; echo "$V $n${6:+ flip $6.$7}: $(grep -E '^(PASS|FAIL|CYCLES|[0-9]+ of|first)' eq.log | tr '\n' ' ')"; }
two() { # NEW R K SEED [BUG]
  ! new $1-$2-$3-$4.bin ref || ./ref $1-$2-$3-$4.bin $1 $2 $3 $4 > /dev/null; $X86 $B/hexagon-clang $(chip_flags $V) -G0 -O2 -w -DSC3_ALL_FORMATS=1 $I -DNEW=$1 "-DBN=\"$1-$2-$3-$4.bin\"" ${5:+-DBUG=1} $H/two_main.c qk-$V.o gk-$V.o el-$V.o -lhexagon -lm -Wl,--no-threads -o eq.elf 2>&1 < /dev/null | grep -E 'error|undefined'
  timeout 280 $X86 $B/hexagon-sim --m$V --simulated_returnval ${TIMING:+--timing} eq.elf > eq.log 2>&1 < /dev/null; echo "$V two inputs $1-$2-$3-$4${5:+ bug}: $(grep -E '^(PASS|FAIL|CYCLES|[0-9]+ of)' eq.log | tr '\n' ' ')"; }
for p in ${PAIRS:-747:765}; do o=${p%:*}; w=${p#*:}
  if [ -n "$FAULTS" ]; then case $w in 765) f="0:0 131:7 300:3 4099:5 4353:1";; 766) f="0:0 131:7 300:3 4099:5 4227:1 4609:2";; 767) f="0:0 131:1 260:3 4611:5 4739:1 5121:2";; 769) f="0:1 131:1 260:3 5123:5 5251:1 5633:2";; 768) f="0:0 131:7 300:3 4097:1";; esac # strips of 512 columns, 2 blocks: label, sign, scale, d
    for x in $f; do one $o $w 64 512 7 ${x%:*} ${x#*:}; done
  else for c in ${CASES:-256:2048:7 32:256:3 128:512:5 32:8192:11}; do IFS=: read -r r k s <<< "$c"; one $o $w $r $k $s; [ -z "$TWO" ] || two $w $r $k $s; done; [ -z "$TWO" ] || two $w 64 512 5 bug; fi; done
