#!/bin/bash
# moefew/run.sh: a few tokens per pass through whole MoE layers of a local Quasar file against one at a time, in the simulator. No DSP.
# XDEFS: further build switches; with "-DSC3_QK_SCALAR=1 -DSC3_QK_ACT_FAST=1 -DSC3_QK_SWITCH=1" and OFF 524288 the code of the kernels is asked for ahead (SC3_FEW_CODE); with -DSC3_IQ3_SCALAR=1 as well and OFF 33554432 the IQ3 kernels with scalar inputs against those before, byte by byte (FILE: the IQ3_S file has 762 too).
# CASES = "BLOCK:SEED:MIX:PART:TOKENS[:ORDER[:OFF]] ..." (MIX: how alike the inputs are, 0..1; PART, ORDER: see main.c; OFF: parts of sc3_pp_small.h that are switched off, 128: the shared expert multiplied
# directly, too, and the bits of single tokens; 4194304: the closer map may be used, with 8 tokens in layers 3, 8, 9, 23, 26 and 33 of the IQ3_S file; together with 128 in 19 and 36, and refused in those six). FAULT = order | input | weights | late plants a fault that must FAIL (with OFF = 128); so do, with the shared expert on the matrix unit, u-*. FILE = another GGUF. TIMING=1: cycle-accurate.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT HEXED_LLAMA_ROOT
H=$(cd "$(dirname "$0")" && pwd); L=$(cd $H/../.. && pwd); W=$L/candidate/engine; P=$W/sc2/sc3_session_dsp; S=${SIMDIR:?}; mkdir -p $S; cd $S; export QEMU_LD_PREFIX=$FEX_MNT; T=$HEXED_LLAMA_ROOT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); G=$GGML_SRC
M=${FILE:-$T/models/quasar-swift-iq3xxs/Swift-Qwen4-35B-A3B-QUASAR-IQ3_XXS-00001-of-00002.gguf}
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S || exit 6
I="-I$S -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_MOE_POOL=1 -DSC3_QWEN4_MOE_OPT=1 -DSC3_TWO_TOK=1 -DSC3_QWEN4_MOE_LEAN=1 -DSC3_PP_SMALL=1 -DSC3_PP_INT=1 -DSC3_PPM_SOFT_HMX=1 -DSC3_PP_SMALL_SWITCH=1 $XDEFS -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w"
cp $P/{sc3_moe_few,sc3_moe_unit}.inc $S/; case ${FAULT:-} in
  order) sed -i 's/k < SC3_MOEP_TOPK ? t \* SC3_MOEP_TOPK + k : SHF(o) + t); for/k < SC3_MOEP_TOPK ? t * SC3_MOEP_TOPK + (k ^ 1u) : SHF(o) + t); for/' $S/sc3_moe_few.inc;; input) sed -i 's/act\[u\] = act_xf(o, SC3_MOEQ_GATE + k, o->user\[e\]\[u\] \/ SC3_MOEP_TOPK)/act[u] = act_xf(o, SC3_MOEQ_GATE + k, 0u)/' $S/sc3_moe_few.inc;; weights) sed -i 's/? o->wgt\[t\]\[k\]/? o->wgt[0][k]/' $S/sc3_moe_few.inc;; late) sed -i 's/if (push_few(o, r, tid, i + DEPTH)) return -41;/if (push_few(o, r, tid, i + DEPTH + 1u)) return -41;/' $S/sc3_moe_few.inc;; u-*|x3-*) IFS='~' read -r _ f a b < <(grep "^$FAULT~" <<'L'
u-place~sc3_moe_unit.inc~return up && t < 7u ?~return up ?
u-early~sc3_moe_few.inc~SEEN(&o->us[w].bytes) != all)~SEEN(&o->us[w].bytes) < all - 2u)
u-factor~sc3_moe_unit.inc~o->u_kx[t], (HVX_Vector *)d~o->u_kx[t ^ 1u], (HVX_Vector *)d
u-wait~sc3_moe_few.inc~if (!SEEN(&o->us[1].done)) return 0;~
u-turn~sc3_moe_few.inc~i == (o->ne < DEPTH ? o->ne : DEPTH)~i == 0u
u-there~sc3_moe_few.inc~ || !SEEN(&o->us[w].there)) return 0;~) return 0;
u-bank~sc3_moe_unit.inc~o->u_bank + at * 256u~o->u_bank + (at ^ 1u) * 256u
u-half~sc3_moe_unit.inc~if (r & 1u) { Q6_vmem~if (r & 2u) { Q6_vmem
u-r-token~sc3_moe_few.inc~act_rf(o, t), act_rf(o, t + 1u)~act_rf(o, t), act_rf(o, t)
u-c-place~sc3_moe_few.inc~o->carry + tid * n, n);~o->carry + (tid ^ (tid > 5u)) * n, n);
u-c-pop~sc3_moe_few.inc~if (i < o->ne) { o->ut[tid][1].i++; if (i == DEPTH && carry_pop(o, r, tid)) return -41;~if (i < o->ne) { o->ut[tid][1].i++;
u-c-gap~sc3_moe_few.inc~o->o_h = UP(end, 4096u);~o->o_h = UP(end - 65536u, 4096u);
u-c-early~sc3_moe_few.inc~if (step == SC3_MOEO_SWIGLU && carry_push~if (step == SC3_MOEO_ROUTER && carry_push
u-c-direct~sc3_moe_few.inc~n = s ? o->M : o->users[i]; if (i == DEPTH && carry_pop(o, r, tid)) return -41;~n = s ? o->M : o->users[i];
u-m-hidden~sc3_moe_few.inc~o->o_gu = o->o_dn; if (o->o_gu < low || ~o->o_gu = o->o_dn - 0x80000u; if (
u-m-early~sc3_moe_few.inc~case SC3_MOEO_SWIGLU: return~case SC3_MOEO_SWIGLU: if (o->tight && !atomic_load(&o->next)) memset(dnf(o, 0u, 0u), 0, 4096u); return
u-m-router~sc3_moe_few.inc~return -41; router_few(o, tid);~return -41; if (o->tight) memset(guf(o, 0u, 0u), 17, SHF(o) * 4096u); router_few(o, tid);
x3-token~sc3_moe_few.inc~in[u] = act_x3(o, o->user[e][i + u] / SC3_MOEP_TOPK)~in[u] = act_x3(o, o->user[e][i] / SC3_MOEP_TOPK)
x3-place~sc3_moe_few.inc~o->o_x3 + t * X3_B; }~o->o_x3 + t * X3_B / 2u; }
u-m-always~sc3_moe_few.inc~    if (plain_map(o, unit, 0u)) return x3_map(o, unit);~
u-m-never~sc3_moe_few.inc~return FEW_ASKED(SC3_FEW_TIGHT) && plain_map(o, unit, 1u);~return 0;
u-m-over~sc3_moe_few.inc~return o->need <= o->vtcm_size;~return tight || o->need <= o->vtcm_size;
u-m-room~sc3_moe_few.inc~own = tight ? 0u : gu;~own = gu;
u-m-short~sc3_moe_few.inc~return o->need <= o->vtcm_size;~return o->need < o->vtcm_size;
u-m-loose~sc3_moe_few.inc~return o->need <= o->vtcm_size;~return o->need <= o->vtcm_size + 128u;
u-m-need~sc3_moe_few.inc~    return o->need <= o->vtcm_size;~    if (tight) o->need -= 4096u; return o->need <= o->vtcm_size;
u-share~sc3_moe_few.inc~sc3_moeu_dn(o, t, tid, dnf~sc3_moeu_dn(o, t, tid ^ 1u, dnf
L
); python3 -c "
import sys
f,a,b=sys.argv[1:]; s=open(f).read(); assert s.count(a)==1; open(f,'w').write(s.replace(a,b))" $S/$f "$a" "$b" || exit 7;; esac
[ -z "${FAULT:-}" ] || ! cmp -s $P/sc3_moe_few.inc $S/sc3_moe_few.inc || ! cmp -s $P/sc3_moe_unit.inc $S/sc3_moe_unit.inc || { echo "fault not planted"; exit 7; }
sed "s#\"sc3_moe_few.inc\"#\"$S/sc3_moe_few.inc\"#" $P/sc3_qwen4_moe_opt.c > $S/opt.c; sed "s#\"sc3_moe_unit.inc\"#\"$S/sc3_moe_unit.inc\"#" $P/sc3_pp_moe.c > $S/un.c
sed "s/^int main(/static int ref_main(/" $H/../moeq/moeq_ref.c > ref_body.c; gcc -O2 -w -fopenmp -I $S -I $G/include -I $G/src -I $W/sc2 -o ref $H/few_ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread
${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c gemv_kernels.c -o gk.o; ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c $P/sc3_quasar_kern.c -o qk.o; ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $W/dsp/elem_hvx.c -o el.o; ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $P/sc3_moe_route.c -o rt.o; ${X86-/usr/bin/FEX} $B/hexagon-clang $F -flto $I -c $P/sc3_qwen4_moe_pool.c -o pl.o; ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c opt.c -o opt.o; ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c un.c -o un.o
for x in ref un.o gk.o qk.o el.o rt.o pl.o opt.o; do [ -s $x ] || { echo "build failed: $x"; exit 8; }; done
one() { IFS=: read -r b s m q c d off <<< "$1"; n=blk$b-s$s-m$m-p$q-t$c${d:+-o$d}${off:+-off$off}; ./ref $M $b $s $m $n.bin $c > $n.ref || { echo "$n REF FAILED $(cat $n.ref)"; return; }
  ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $I -DPART=$q -DORDER=${d:-0} -DOFF=${off:-0}u "-DCASE=\"$n.bin\"" -c $H/main.c -o $n.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $n.o un.o pl.o opt.o gk.o el.o rt.o qk.o -lhexagon -lm -o $n.elf 2>&1 | grep -E 'error|undefined'
  timeout ${LIMIT:-600} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 ${TIMING:+--timing} --simulated_returnval $n.elf > $n.log 2>&1; r=$(grep -E '^(PASS|FAIL)' $n.log | tr '\n' ' '); echo "$n ${r:-no verdict} | $(cat $n.ref) | $(grep -E '^(experts|refusals|pass|the next|closer map|scalar inputs)' $n.log | tr '\n' ' ')"; rm -f $n.elf $n.bin $n.o; }
export -f one; export B H I M; printf '%s\n' ${CASES:-36:1:0.5:0:6:0:128 36:2:0.9:1:5:0:128 36:3:0.8:2:7:0:128 36:4:0.7:3:6:0:128 36:5:0.8:4:3:0:128 20:6:0.9:0:1 36:1:0.5:0:6:0 36:2:0.9:0:5:2 36:3:0.8:2:7:1 36:5:0.8:0:3:3 20:6:0.7:0:4:4 20:7:0.7:3:8:5 5:8:0.8:0:8:6 36:9:0.8:4:6:2} | xargs -P ${JOBS:-5} -I{} bash -c 'one {}'
