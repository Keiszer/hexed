#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT GGML_SRC HEXED_LLAMA_ROOT
# moe2/run.sh: two tokens per pass through whole MoE layers of a local Quasar file against one at a time, in the simulator. No DSP.
# CASES = "BLOCK:SEED:MIX:PART[:compact] ..." (MIX: how alike the two inputs are, 0..1; PART: see main.c). FAULT = order | rank | weights plants a fault that must FAIL. FILE = another GGUF.
H=$(cd "$(dirname "$0")" && pwd); L=$(cd $H/../.. && pwd); W=$L/candidate/engine; P=$W/sc2/sc3_session_dsp; S=${SIMDIR:?}; mkdir -p $S; cd $S; export QEMU_LD_PREFIX=$FEX_MNT; T=$HEXED_LLAMA_ROOT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); G=$GGML_SRC
M=${FILE:-$T/models/quasar-swift-iq3xxs/Swift-Qwen4-35B-A3B-QUASAR-IQ3_XXS-00001-of-00002.gguf}
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S || exit 6
I="-I$S -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_MOE_POOL=1 -DSC3_QWEN4_MOE_OPT=1 -DSC3_TWO_TOK=1 -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w"
cp $P/sc3_moe_two.inc $S/; case ${FAULT:-} in
  order) sed -i 's/\*v = dn2(o, tid, t \* 8u + k);/*v = dn2(o, tid, t * 8u + (k ^ 1u));/' $S/sc3_moe_two.inc;; rank) sed -i 's/if (k != SC3_MOEQ_DOWN \&\& act_role2(o, k) == k) rc = sc3_qk_act(o->mode\[k\], o->x\[t\]/if (k != SC3_MOEQ_DOWN \&\& act_role2(o, k) == k) rc = sc3_qk_act(o->mode[k], o->x[0]/' $S/sc3_moe_two.inc;; weights) sed -i 's/splat_sf(o->wgt\[t\]\[k\])/splat_sf(o->wgt[0][k])/' $S/sc3_moe_two.inc;; esac
[ -z "${FAULT:-}" ] || ! cmp -s $P/sc3_moe_two.inc $S/sc3_moe_two.inc || { echo "fault not planted"; exit 7; }
sed "s#\"sc3_moe_two.inc\"#\"$S/sc3_moe_two.inc\"#" $P/sc3_qwen4_moe_opt.c > $S/opt.c
sed "s/^int main(/static int ref_main(/" $H/../moeq/moeq_ref.c > ref_body.c; gcc -O2 -w -fopenmp -I $S -I $G/include -I $G/src -I $W/sc2 -o ref $H/pair_ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread &
${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c gemv_kernels.c -o gk.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c $P/sc3_quasar_kern.c -o qk.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $W/dsp/elem_hvx.c -o el.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $P/sc3_moe_route.c -o rt.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $P/sc3_qwen4_moe_pool.c -o pl.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c opt.c -o opt.o & wait
for x in ref gk.o qk.o el.o rt.o pl.o opt.o; do [ -s $x ] || { echo "build failed: $x"; exit 8; }; done
one() { IFS=: read -r b s m q c <<< "$1"; n=blk$b-s$s-m$m-p$q${c:+-$c}; ./ref $M $b $s $m $n.bin $c > $n.ref || { echo "$n REF FAILED $(cat $n.ref)"; return; }
  ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $I -DPART=$q "-DCASE=\"$n.bin\"" -c $H/main.c -o $n.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $n.o pl.o opt.o gk.o el.o rt.o qk.o -lhexagon -lm -o $n.elf 2>&1 | grep -E 'error|undefined'
  timeout ${LIMIT:-600} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $n.elf > $n.log 2>&1; r=$(grep -E '^(PASS|FAIL)' $n.log | tr '\n' ' '); echo "$n ${r:-no verdict} | $(cat $n.ref) | $(grep -E '^(experts|refusals)' $n.log)"; rm -f $n.elf $n.bin $n.o; }
export -f one; export B H I M; printf '%s\n' ${CASES:-36:1:0:0 36:2:0.5:1 36:3:1:2 36:1:0.5:3 36:4:0.7:4} | xargs -P ${JOBS:-5} -I{} bash -c 'one {}'
