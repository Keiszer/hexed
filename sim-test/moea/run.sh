#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT GGML_SRC HEXED_LOADER
# moea/run.sh: the MoE block for any size on made-up layers, JOBS at a time. SIMDIR=scratch. CASES overrides the list below:
# name:EXPERTS:USED:D:FF:SHARED:VEC:TROUTER:TGATE:TUP:TDOWN:TSHARED[:compact[:REFUSE]]
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; S=${SIMDIR:?}; mkdir -p $S $H/logs; P=$W/sc2/sc3_session_dsp
cd $S; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); L=$HEXED_LOADER; G=$GGML_SRC
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S || exit 6
I="-I$S -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_MOE_POOL=1 -DSC3_MOE_ANY=1 -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w"
gcc -O2 -w -fopenmp -I $G/include -I $G/src -I $W/sc2 -o ref $H/any_ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread || exit 7 &
${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c gemv_kernels.c -o gk.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c $P/sc3_quasar_kern.c -o qk.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $W/dsp/elem_hvx.c -o el.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $P/sc3_moe_route.c -o rt.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto -Wall $I -c ${ANYC:-$P/sc3_moe_any.c} -o an.o & wait
one() { IFS=: read -r n a b c d e f g h i j k co re <<< "$1"; OMP_NUM_THREADS=2 ./ref $n.bin 7 $a $b $c $d $e $f $g $h $i $j $k $co > $n.ref || { echo "$n REF FAILED $(cat $n.ref)"; return; }
  ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $I -DREFUSE=${re:-0} "-DCASE=\"$n.bin\"" -c $H/any_main.c -o $n.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $n.o an.o gk.o el.o rt.o qk.o -lhexagon -lm -o $n.elf 2>&1 | grep -E 'error|undefined'
  timeout ${LIMIT:-580} nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $n.elf > $H/logs/$n.log 2>&1; echo "$n $(grep -E '^(PASS|FAIL|refused)' $H/logs/$n.log | tr '\n' ' ') $(cat $n.ref) | $(grep -oE 'rc .*' $H/logs/$n.log | head -1) | $(grep cycles $H/logs/$n.log)"; rm -f $n.elf $n.bin $n.o; }
export -f one; export B H I
: "${CASES:=q30b:128:8:2048:768:0:0:30:12:12:12:0 olmoe:64:8:2048:1024:0:0:30:11:11:11:0 odd:5:3:1024:256:256:1:1:8:14:13:12 wide:32:2:4096:1024:1536:0:30:12:12:12:12:compact many:512:32:768:256:0:0:0:23:23:23:0 few:60:2:1536:1280:512:1:12:21:21:14:8 quasar:256:8:2048:512:512:1:30:21:21:12:14}"
printf '%s\n' $CASES | nice -n 10 xargs -P ${JOBS:-2} -I{} bash -c 'one {}'
