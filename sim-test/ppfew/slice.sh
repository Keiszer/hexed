#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXED_LLAMA_ROOT
# ppfew/slice.sh OUT: the output layer of a draft in large slices (SC3_FEW_SLICE) against small ones, byte for byte, in the simulator; then planted faults, which must FAIL. No NPU. Weights: GDN's input
# matrix of blocks 1 (752, as the output layer) and 22 (753) of a local GGUF. ONLY="NAME ...": these alone. JOBS (default 3), CPUS (default 12-15).
H=$(cd "$(dirname "$0")" && pwd); L=$(cd $H/../.. && pwd); W=$L/candidate/engine; P=$W/sc2/sc3_session_dsp; O=${1:?}; mkdir -p $O; cd $O; O=$PWD; . $H/../chip/env.sh; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); G=$HEXED_LLAMA_ROOT/src-b12977/ggml; M=$HEXED_LLAMA_ROOT/models/quasar-swift-iq3s/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf
export SLOT="taskset -c ${CPUS:-8,9} nice -n 5" H P O W B X86
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $O && /usr/bin/python3 - $O/gemv_kernels.h <<'Y' || exit 6
import sys
f=sys.argv[1]; h=open(f).read(); i=h.index('static inline bool gg_push2d('); j=h.index('\n}\n',i)+3
open(f,'w').write(h[:i]+'bool sim_push2(dma_ring *, dma_addr_t, dma_addr_t, size_t, size_t, size_t, size_t);\n#define gg_push2d sim_push2\n'+h[j:])
Y
export I="-I$O -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_PPM_SOFT_HMX=1 -DSC3_PP_INT=1 -DSC3_PP_SMALL=1 -DSC3_PP_SMALL_SWITCH=1 -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_GDN_OPT=1 -DSC3_QWEN4_GDN_OPT2=1 -DSC3_QWEN4_GDN_EARLY=1 -DSC3_QWEN4_GDN_LATE_Z=1 -DSC3_QWEN4_GDN_LAZY=1 -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef" F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -mllvm -enable-xqf-gen=true -O2 -w"
cc() { $SLOT $X86 $B/hexagon-clang $F $I "$@" > cc.log 2>&1 < /dev/null || { grep -E "rror" cc.log | head -5; return 1; }; }; export -f cc
[ -s ref ] || { sed "s/^int main(/static int ref_main(/" $H/../moeq/moeq_ref.c > ref_body.c; $SLOT gcc -O2 -w -I $O -I $G/include -I $G/src -I $W/sc2 -o ref $H/ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread || exit 6; }
for x in "752 1" "753 22"; do set -- $x; [ -s k$1.bin ] || $SLOT ./ref $M k$1.bin 5 $2:attn_qkv_gate $2:ssm_out > k$1.ref 2>/dev/null; echo "$(cat k$1.ref)"; done
cc -c gemv_kernels.c -o gk.o && cc -fno-lto -c $P/sc3_quasar_kern.c -o qk.o && cc -c $W/dsp/elem_hvx.c -o el.o || exit 6; for f in sc3_pp_gdn sc3_pp_gdn_in sc3_pp_gdn_layer sc3_pp_mat; do cc -include $H/sim.h -c $P/$f.c -o $f.o || exit 6; done
sed '/^static uint32_t early_n;/,$d' $H/main.c > front.c; grep -q '^static int pick' front.c || exit 6
one() { IFS='~' read -r n k sb todo a b <<< "$1"; mkdir -p $O/$n; cd $O/$n; o=../sc3_pp_mat.o; cp $P/sc3_pp_head.inc $P/sc3_pp_mat_few.inc $P/sc3_pp_mat.c .
  [ -z "$a" ] || python3 -c "
import sys
a,b=sys.argv[1:]; n=0
for f in ('sc3_pp_head.inc','sc3_pp_mat_few.inc'):
    s=open(f).read(); n+=s.count(a); open(f,'w').write(s.replace(a,b))
assert n==1" "$a" "$b" || { echo "$n: FAULT NOT PLANTED"; return; }
  sed 's/&c->ppx\b/\&ppx_/g; s/&c->pxf\b/\&pxf_/g; s/c->pxf\.ns/pxf_.ns/g; s/sc3_pp_to_hf(/my_to_hf(/g' sc3_pp_head.inc > head_code.inc; cat ../front.c $H/slice_main.c > t.c; cmp -s sc3_pp_mat_few.inc $P/sc3_pp_mat_few.inc || { cc -include $H/sim.h -c sc3_pp_mat.c -o m.o || return; o=m.o; }
  cc -I. -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_CHAIN=1 -DSC3_QWEN4_HC=1 -DLATE=2 -DDRAFT=0 -DPAST=3 -DOFF=0u -DOLD_IN=0 -DOLD_OUT=0 -DSB=$sb "-DTODO=$(sed 's/\([0-9]\)o\([0-9]\)/{\1,\2}/g' <<< "$todo")" "-DCASE=\"../$k.bin\"" -c t.c -o t.o || { echo "$n: NOT BUILT"; return; }
  $SLOT $X86 $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads t.o $o ../sc3_pp_gdn_in.o ../sc3_pp_gdn_layer.o ../sc3_pp_gdn.o ../gk.o ../el.o ../qk.o -lhexagon -lm -o t.elf > ln.log 2>&1 < /dev/null || { echo "$n: NOT LINKED $(grep -m2 -E 'rror|undefined' ln.log)"; return; }
  $SLOT timeout ${LIMIT:-900} $X86 $B/hexagon-sim --mv81 --simulated_returnval t.elf > ../$n.log 2>&1 < /dev/null; r=$?; echo "$n: $(grep -E '^FAIL ' ../$n.log | head -1) $(grep -xE 'PASS|FAIL' ../$n.log || echo "no verdict, rc $r"), $(grep -c ': same' ../$n.log) runs the same"; rm -f t.elf t.o; }
export -f one
cat > list <<'L'
q5~k752~46080~1o0,3o2,5o4
q5b~k752~46080~2o3,8o2
q8~k753~69632~5o2
f-place~k752~46080~3o2~r += o->R)~r += o->R + 256u * (o->R == 36864u))
f-weights~k752~46080~3o2~w + (uint64_t)(r / 32u) * 64u~w + (uint64_t)(r / 32u + (r != 0u)) * 64u
f-scores~k752~46080~3o2~sc3_pp_head_off(h, cap)) + r;~sc3_pp_head_off(h, cap)) + (r && most > SC3_HEAD_SLICE ? r - 64u : r);
f-wrap~k752~46080~3o2~s / 2u < GETF(&o->mul) + o->ns~1
f-bank~k752~46080~3o2~int_bank(m->vtcm + o->o_bank + s * 256u,~int_bank(m->vtcm + o->o_bank + (s < 768u ? s : s ^ 1u) * 256u,
f-clear~k752~46080~3o2~m->R / 64u * sizeof o->ready[0]~0u
L
[ -z "$ONLY" ] || { grep -E "^($(tr ' ' '|' <<< "$ONLY"))~" list > l2; mv l2 list; }; xargs -a list -d '\n' -P ${JOBS:-3} -I{} bash -c 'one "$1"' _ {} | tee res.txt
g=$(grep -c '^q.* PASS' res.txt); b=$(grep -cE '^f-.*: *FAIL[ ,]' res.txt); echo "$g right, $b faults seen"; [ -n "$ONLY" ] || { [ "$g $b" = "3 6" ] && echo "SLICE TEST PASS" || { echo "SLICE TEST FAIL"; exit 1; }; }
