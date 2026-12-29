#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT GGML_SRC HEXED_LLAMA_ROOT
# ppmoe/run.sh: the batched MoE block on a layer of a local Quasar file against the exact result, in the simulator, which cannot multiply on the matrix unit: that step is software. No DSP.
# LEAN=1: results where the inputs were (SC3_MA_FLAG_PP_LEAN); the sum of the results must be the same as without
# DEEP=1 (with INT=1): 7 slots a thread for results on their way out (SC3_PP_DEEP)
# INT=1: with integer products (sc3_pp_moe_int.inc). ROWSI=32: passes of 32 tokens (whole tiles only), so that with 40 tokens the shared expert needs two.
# REF_DSP=79: the weights as the loader packs them for that NPU with --compact.
# CASES = "BLOCK:SEED:MIX:TOKENS:ORDER[:FAULT] ..." FAULT: list | slot | where | hidden | gate | turn | oslot | sums | early | share must FAIL (slot and hidden show only at ORDER 4), inf must be refused; tail (old values in rows without a token) changes nothing here, shares.sh catches it.
H=$(cd "$(dirname "$0")" && pwd); L=$(cd $H/../.. && pwd); W=$L/candidate/engine; P=$W/sc2/sc3_session_dsp; S=${SIMDIR:?}; mkdir -p $S; cd $S; export QEMU_LD_PREFIX=$FEX_MNT; T=$HEXED_LLAMA_ROOT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); G=$GGML_SRC
M=${FILE:-$T/models/quasar-swift-iq3s/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf}
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S && /usr/bin/python3 - $S/gemv_kernels.h <<'P' || exit 6
import sys
f=sys.argv[1]; h=open(f).read(); i=h.index('static inline bool gg_push2d('); j=h.index('\n}\n',i)+3
open(f,'w').write(h[:i]+'bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n);\n#define gg_push2d sim_push2\nint sim_landed(dma_ring *r, uint32_t k);\n#define SC3_PPM_NEXT(r) ((r)->push_idx)\n#define SC3_PPM_LANDED sim_landed\n'+h[j:])
P
export I="${FIVE:+-DSC3_PP_FIVE=1} -I$S -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_MOE_POOL=1 -DSC3_QWEN4_MOE_OPT=1 -DSC3_PPM_SOFT_HMX=1 ${INT:+-DSC3_PP_INT=1} ${DEEP:+-DDEEP=1} ${LEAN:+-DLEAN=1} ${ROWSI:+-DSC3_PPM_ROWSI=${ROWSI}u} -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef" F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w"
sed "s/^int main(/static int ref_main(/" $H/../moeq/moeq_ref.c > ref_body.c; gcc -O2 -w -fopenmp -I $S -I $G/include -I $G/src -I $W/sc2 -o ref $H/ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread &
${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c gemv_kernels.c -o gk.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c $P/sc3_quasar_kern.c -o qk.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/dsp/elem_hvx.c -o el.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $P/sc3_moe_route.c -o rt.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $P/sc3_qwen4_moe_pool.c -o pl.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F -fno-lto $I -c $P/sc3_qwen4_moe_opt.c -o op.o & wait
for x in ref gk.o qk.o el.o rt.o pl.o op.o; do [ -s $x ] || { echo "build failed: $x"; exit 8; }; done
one() { IFS=: read -r b s m t q f <<< "$1"; n=b$b-s$s-m$m-t$t-o$q${f:+-$f}; cp $P/sc3_pp_moe.c $n.c; X=; case $f in "") ;;
    list) sed -i 's/o->list\[q\] = t;/o->list[q] = t ^ (e == 7u || e == E);/' $n.c;; slot) sed -i 's/hm + NDEC(o) <= c) return 0/0) return 0/' $n.c;; where) sed -i 's/ENT + k\] = q; }/ENT + (k ^ 1u) % 9u] = q; }/' $n.c;;
    early) sed -i 's/ \&\& SC3_PPM_LANDED(o->load\[z\].r, o->load\[z\].k))/)/' $n.c;; share) sed -i 's/32u \* (u + 1u) \/ SC3_PPM_HVX,/32u * (u + 1u) \/ SC3_PPM_HVX - (u == 3u),/' $n.c;;
    hidden) sed -i 's/if (hm < p \* NCH + 8u) return 0;$//' $n.c;; turn) sed -i 's/g.t\[528\] = Q6_V_hi_W(w\[1\]);/g.t[528] = Q6_V_lo_W(w[1]);/' $n.c;; tail) sed -i 's/j = k; j < 2u; j++) for (int c = 0; c < 32; c++)/j = k; j < 1u; j++) for (int c = 0; c < 32; c++)/' $n.c;; oslot) sed -i 's/if ((rc = pop_to(o, r, tid, o->th\[tid\].out\[sl\]))) return rc;//' $n.c;; sums) sed -i 's/end\[g \& 1u\])))/end[g \& 1u] - 1u)))/' $n.c;; gate) sed -i 's/k < 8u ? o->wgt\[t \* 8u + k\] : o->shw\[t\]/k < 8u ? o->wgt[t * 8u + k] : 1.0f/' $n.c;; inf) X=-DBADX=1;; nan) X="-DBADX=1 -DBADV=NAN";; nocheck) X=-DBADX=1; sed -i "s/ >= 0x7C00) return 0;/ >= 0x7FFF + 1) return 0;/" $n.c;; esac
  [ -z "$f" ] || [ "$f" = inf ] || [ "$f" = nan ] || ! cmp -s $n.c $P/sc3_pp_moe.c || { echo "$n fault not planted"; return; }
  k=b$b-s$s-m$m-t$t; ( flock 9; [ -s $k.bin ] || ./ref $M $b $s $m $t $k.bin > $k.ref ) 9> $k.lock || { echo "$n REF FAILED $(cat $k.ref)"; return; }
  ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $n.c -o $n.k.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O2 -w $I $X -DMT=$t -DORDER=$q "-DCASE=\"$k.bin\"" -c $H/main.c -o $n.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $n.o $n.k.o pl.o op.o gk.o el.o rt.o qk.o -lhexagon -lm -o $n.elf 2>&1 | grep -E 'error|undefined'
  timeout ${LIMIT:-280} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $n.elf > $n.log 2>&1; r=$(grep -E '^(PASS|FAIL)' $n.log | tr '\n' ' '); echo "$n ${r:-no verdict} | $(cat $k.ref) | $(grep -E '^(passes|rc|integers)' $n.log | tr '\n' ' ')"; rm -f $n.elf $n.o $n.k.o; }
export -f one; export B H P M; printf '%s\n' ${CASES:-36:1:0.9:40:0} | xargs -P ${JOBS:-5} -I{} bash -c 'one {}'
