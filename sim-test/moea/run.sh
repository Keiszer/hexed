#!/bin/bash
# moea/run.sh: the MoE block for any size on made-up layers, JOBS at a time. SIMDIR=scratch. CASES overrides the list below:
# STEPS=1: as in a library with SC3_STEPS (experts up to 8,192 wide), with the feed-forward layers of the LFM models: l8 experts, l24 experts, l24wide a layer in halves, dense one layer alone; short, short2 strips that end inside a vector, up to four a transfer; and with a router the threads can take in the same hand-off: gem (padding, too), l24h, l8h, many, r96, q8r
# name:EXPERTS:USED:D:FF:SHARED:VEC:TROUTER:TGATE:TUP:TDOWN:TSHARED[:compact[:REFUSE[:OWN]]]   OWN: rows of gates and ups that are more than zeros
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT GGML_SRC HEXED_LOADER
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; S=${SIMDIR:?}; mkdir -p $S; LG=$S/logs; mkdir -p $LG; export LG; P=$W/sc2/sc3_session_dsp
cd $S; export QEMU_LD_PREFIX=$FEX_MNT; T=$HEXED_LLAMA_ROOT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); L=$H/../..; G=$GGML_SRC
[ -z "$STEPS" ] || XDEFS=${XDEFS--DSC3_QK_SCALAR=1 -DSC3_QK_ACT_FAST=1 -DSC3_QK_SWITCH=1} # as the library is built; XDEFS= : without
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S || exit 6
sed -i 's/^static inline bool gg_push2d(/bool sim_push2d(dma_ring *r, dma_addr_t dst, dma_addr_t src, size_t row_size, size_t src_stride, size_t dst_stride, size_t nrows);\n#define gg_push2d sim_push2d\nstatic inline bool real_push2d(/' gemv_kernels.h
I="-I$S -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_MOE_POOL=1 -DSC3_MOE_ANY=1 ${XDEFS} ${STEPS:+-DSC3_STEPS=1} ${AHEAD:+-DSC3_STEPS_AHEAD=1} ${GELU:+-DGELU=1} ${BARE:+-DBARE=1 -DSC3_STEPS_MULTI=1} -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w"
gcc -O2 -w -fopenmp ${GELU:+-DGELU=1} ${BARE:+-DBARE=1} -I $G/include -I $G/src -I $W/sc2 -o ref $H/any_ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread || exit 7 &
# XDEFS: further build switches; the shared library has "-DSC3_QK_SCALAR=1 -DSC3_QK_ACT_FAST=1 -DSC3_QK_SWITCH=1", and with them other code for Q3_K
# GELU=1: GELU instead of SiLU (with STEPS). BARE=1: layers without a gate (SC3_STEPS_MULTI)
# AHEAD=1: weights of the next matrices loaded ahead (SC3_STEPS_AHEAD, with STEPS)
# ONLY_MATS=1, with AHEAD: only sc3_mats, a quarter of the time
# EAGER=1: data lands at once, not when it is waited for: a slot asked for again too early is seen only so
# STEPS: the threads of SC3_MOEA_PH_ALL switch where they wait. FAULT="OLD => NEW": planted in sc3_moe_any.c, must FAIL
[ -z "$STEPS" ] || { /usr/bin/python3 -I - ${ANYC:-$P/sc3_moe_any.c} any.c "$FAULT" <<'Y' || exit 9
import sys
s=open(sys.argv[1]).read(); a='SC3_YIELD();'; assert s.count(a)==1; s=s.replace(a,'{ extern void co_yield(void); co_yield(); }'); a='SC3_MATS_YIELD(); '; assert s.count(a)==1; s=s.replace(a,'{ extern void co_yield(void); co_yield(); } '); a='        k--;\n        const uint32_t sh ='; assert s.count(a)==1; s=s.replace(a,'        { extern void co_yield(void); co_yield(); }\n'+a) # a unit of the products is taken, and the others go on first
a='        popped++; FILL();'; assert s.count(a)==1; s=s.replace(a,'        { extern void co_yield(void); for (uint32_t y = 0; y < tid; y++) co_yield(); }\n'+a) # and threads of different speed: 0 is far ahead of 7
if sys.argv[3]: o,n=sys.argv[3].split(' => '); assert s.count(o)==1,(o,s.count(o)); s=s.replace(o,n)
open(sys.argv[2],'w').write(s)
Y
ANYC=any.c; I="-I$P $I"; }
${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c gemv_kernels.c -o gk.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c $P/sc3_quasar_kern.c -o qk.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $W/dsp/elem_hvx.c -o el.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $P/sc3_moe_route.c -o rt.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto -Wall $I -c ${ANYC:-$P/sc3_moe_any.c} -o an.o & [ -z "$STEPS" ] || ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c $P/sc3_pp_elem.c -o pe.o & wait
PE=${STEPS:+pe.o}; export PE # rows of halves to floats
one() { IFS=: read -r n a b c d e f g h i j k co re own <<< "$1"; OWN=${own:-0} OMP_NUM_THREADS=2 ./ref $n.bin 7 $a $b $c $d $e $f $g $h $i $j $k $co > $n.ref || { echo "$n REF FAILED $(cat $n.ref)"; return; }
  ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $I -DREFUSE=${re:-0} ${ONLY_MATS:+-DONLY_MATS=1} ${EAGER:+-DEAGER=1} "-DCASE=\"$n.bin\"" -c $H/any_main.c -o $n.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $n.o an.o $PE gk.o el.o rt.o qk.o -lhexagon -lm -o $n.elf 2>&1 | grep -E 'error|undefined'
  timeout ${LIMIT:-580} nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $n.elf > $LG/$n.log 2>&1; echo "$n $(grep -E '^(PASS|FAIL|refused)' $LG/$n.log | tr '\n' ' ') $(cat $n.ref) | $(grep -oE 'rc .*' $LG/$n.log | head -1) | $(grep cycles $LG/$n.log)"; rm -f $n.elf $n.bin $n.o; }
export -f one; export B H I
[ -z "$STEPS" ] || : "${CASES:=l8:64:4:2048:1792:0:0:30:12:12:14:0 l24:64:4:2048:1536:0:0:30:21:21:13:0 l24wide:2:2:2048:5888:0:0:30:13:13:8:0 dense:1:1:2048:7680:0:0:30:12:12:14:0 q3k:4:2:1024:1280:0:0:30:11:18:11:0 gem:128:8:2816:768:0:0:1:2:2:2:0:::704 l24h:64:4:2048:1536:0:0:1:21:21:13:0 l8h:32:4:2048:1792:0:0:1:12:12:14:0 many:512:4:1024:256:0:0:1:12:12:12:0 r96:96:3:1024:512:0:0:1:12:12:12:0 q8r:64:4:2048:1536:0:0:8:12:12:14:0 short:8:3:768:1280:0:0:30:18:21:22:0 short2:8:3:1024:768:0:0:30:17:17:17:0}"
: "${CASES:=q30b:128:8:2048:768:0:0:30:12:12:12:0 olmoe:64:8:2048:1024:0:0:30:11:11:11:0 odd:5:3:1024:256:256:1:1:8:14:13:12 wide:32:2:4096:1024:1536:0:30:12:12:12:12:compact many:512:32:768:256:0:0:0:23:23:23:0 few:60:2:1536:1280:512:1:12:21:21:14:8 quasar:256:8:2048:512:512:1:30:21:21:12:14}"
printf '%s\n' $CASES | nice -n 10 xargs -P ${JOBS:-2} -I{} bash -c 'one {}'
