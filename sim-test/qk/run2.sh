#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT GGML_SRC
# run2.sh: the two-token kernels against the one-token ones, 6 at a time on CPUS. SIMDIR = scratch folder; CASES = "mode:rows:columns ..."; XDEFS = more switches; SERIAL=1 JOBS=1: one program at a time
H=$(cd "$(dirname "$0")" && pwd); L=$(cd $H/../.. && pwd); W=$L/candidate/engine; cd ${SIMDIR:?} || exit 2; export QEMU_LD_PREFIX=$FEX_MNT; T=$HEXED_LLAMA_ROOT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); G=$T/src-b12977/ggml
I="-I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef -I$H"; DEFS="-DSC3_ALL_FORMATS=1 -DSC3_TWO_TOK=1 $XDEFS"; mkdir -p $H/logs
F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-lto -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w $DEFS"
if [ -n "$SERIAL" ]; then # one program at a time
  gcc -O2 -w -I $G/include -I $G/src -I $W/sc2 -o ref $H/qk_ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread
  ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/sc2/sc3_session_dsp/sc3_quasar_kern.c -o qk.o 2>&1 | grep -E 'error'
  ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/dsp/gemv_kernels.c -o gk.o
  ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/dsp/elem_hvx.c -o el.o
else
  gcc -O2 -w -I $G/include -I $G/src -I $W/sc2 -o ref $H/qk_ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/sc2/sc3_session_dsp/sc3_quasar_kern.c -o qk.o 2>&1 | grep -E 'error' & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/dsp/gemv_kernels.c -o gk.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/dsp/elem_hvx.c -o el.o & wait
fi
[ -s ref ] && [ -s qk.o ] && [ -s gk.o ] && [ -s el.o ] || exit 6
one() { IFS=: read -r m r k <<< "$1"; n=$m-$r-$k; ./ref $n.bin $m $r $k 7 > $n.ref || { echo "$n REF FAILED"; return; }
  ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -O1 -w $DEFS $I "-DCASE=\"$n.bin\"" $H/two_main.c qk.o gk.o el.o -lhexagon -lm -Wl,--no-threads -o $n.elf 2>&1 | grep -E 'error|undefined'
  timeout 280 nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $n.elf > $H/logs/two-$n.log 2>&1; echo "$n $(grep -E '^(PASS|FAIL)' $H/logs/two-$n.log | head -2 | tr '\n' ' ') $(grep -oE 'worst.*' $H/logs/two-$n.log)"; rm -f $n.elf; }
export -f one; export B H I DEFS; printf '%s\n' $CASES | xargs -P ${JOBS:-6} -I{} bash -c 'one {}'
