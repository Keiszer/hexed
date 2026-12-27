#!/bin/bash
# WHAT=few: strips to bytes the way small batches do it (SC3_PP_BYTES_FAST, few_main.c). XDEFS="-DSC3_QK_SWITCH=1 -DSC3_QK_ACT_FAST=1": both ways in one library, five faults.
# WHAT=act: the inputs prepared with vectors (SC3_QK_ACT_FAST, act_main.c) instead. ARGS: for the test program.
# many.sh OUT: kernel 740 with scalar inputs (SC3_QK_SCALAR) against the ordinary one, then four planted faults that must fail. DSP=v79: for that version. TIMING=1: cycles with stalls (slower).
# BEFORE: a command run before every step, for example one that waits. CPUS: cores.
. "$(dirname "$0")/../chip/env.sh"; V=${DSP:-v81}; H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; O=${1:?folder}; mkdir -p "$O"; cd "$O" || exit 2; Q=$(ls -d $SDK/rtos/qurt/compute$V*/include/qurt | head -1)
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; D="-DSC3_ALL_FORMATS=1 -DSC3_TWO_TOK=1"; F="$(chip_flags $V) -fvectorize -fno-lto -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic $(xqf $V) -O2 -fPIC -w $D"
WHAT=${WHAT:-many}; SW="-DSC3_QK_SCALAR=1"; BUG=SCA_BUG; [ $WHAT = many ] || { SW="-DSC3_QK_ACT_FAST=1"; BUG=ACT_BUG; }; [ $WHAT = few ] && { SW="-DSC3_PP_BYTES_FAST=1 -DSC3_PP_INT=1 -DSC3_PP_SMALL=1"; BUG=FEW_BUG; }; SW="$SW $XDEFS"
do_() { ${BEFORE:-true} || exit 5; taskset -c ${CPUS:-6-17} nice -n 5 "$@"; }
cc() { do_ $X86 $B/hexagon-clang $F $I "$@" > cc.log 2>&1 < /dev/null || { grep -E 'error' cc.log | head; exit 6; }; }
ln_() { do_ $X86 $B/hexagon-clang $(chip_flags $V) -G0 -O1 -w $D $I "$@" > cc.log 2>&1 < /dev/null || { grep -E 'rror' cc.log | head; exit 6; }; }
[ $WHAT != act ] || { python3 -I $H/act_list.py > act_list.h || exit 6; I="$I -I."; }; cc -c $W/sc2/sc3_session_dsp/sc3_quasar_kern.c -o old.o; cc -c $W/dsp/gemv_kernels.c -o gk.o; cc -c $W/dsp/elem_hvx.c -o el.o
do_ $X86 $B/hexagon-nm old.o > nm.txt 2> /dev/null < /dev/null; awk '$2 ~ /^[TDRBC]$/ {print $3 " old_" $3}' nm.txt > names; [ -s names ] || { echo 'no names'; exit 6; }; do_ $X86 $B/hexagon-llvm-objcopy --redefine-syms=names old.o old2.o > /dev/null 2>&1 < /dev/null
[[ $WHAT$XDEFS = many*SC3_QK_SWITCH* ]] && MORE=5; [ $WHAT = many ] && MORE="$MORE 6"; [ $WHAT = act ] && MORE=5; # act, 5: as before 2026-12-27, the inputs of 757 (758, 763, 764, 766, 767) and 765 (768) in the wrong order
 for b in 0 1 2 3 4 $MORE; do [ -z "$ONLY" ] || [ $b = "$ONLY" ] || continue; cc $SW -D$BUG=$b -c $W/sc2/sc3_session_dsp/sc3_quasar_kern.c -o new$b.o; ln_ $SW -D$BUG=$b $H/${WHAT}_main.c new$b.o old2.o gk.o el.o -lhexagon -lm -o many$b.elf
  do_ timeout ${LIMIT:-280} $X86 $B/hexagon-sim ${TIMING:+--timing} --m$V --simulated_returnval many$b.elf -- $ARGS > many$b.log 2>&1 < /dev/null; p=$(grep -E '^(PASS|FAIL)$' many$b.log | tail -1)
  if [ $b = 0 ]; then grep -E '^K |^near|cases|^FAIL |^bytes' many$b.log | head -${LINES_:-14}; echo "$V: ${p:-NO RESULT}"; [ "$p" = PASS ] || exit 1; else echo "fault $b: ${p:-NO RESULT}, $(grep -cE '^FAIL |refused, [1-9]' many$b.log) places"; [ "$p" = FAIL ] || rc=1; fi; done; exit ${rc:-0}
