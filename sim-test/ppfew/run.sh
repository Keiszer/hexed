#!/bin/bash
# ppfew/run.sh: the two big matrices of a GDN layer for 1 to 8 tokens (sc3_pp_mat_few.h) against the way for whole batches, byte for byte, in the simulator (products of the matrix unit in software). No DSP.
# CASES = "NAME~IN~OUT~TODO[~FAULT] ..."; without CASES: the formats: IN and OUT are BLOCK:TENSOR of a local GGUF, TODO is TOKENSoORDER,... FAULT names a planted one, which must FAIL. OFF = parts that are switched off (sc3_pp_small.h). DRAFT=1: a draft, whose updates go to a list and whose output matrix comes early (SC3_FEW_OUT_EARLY); PAST = tokens in the list before. Faults e-*: with DRAFT. OFF=0x20000u: a structure full of junk where the engine does not clear it (SC3_FEW_QUICK); its fault: q-state. TOPS=1: the largest weights of the input matrix are kept from run to run (SC3_FEW_TOPS); faults t-*: with it. AHEAD=1: the first units of the next mix load behind the output matrix (SC3_FEW_AHEAD); faults a-*: with it.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT HEXED_LLAMA_ROOT
H=$(cd "$(dirname "$0")" && pwd); L=$(cd $H/../.. && pwd); W=$L/candidate/engine; P=$W/sc2/sc3_session_dsp; S=${SIMDIR:?}; mkdir -p $S; cd $S; export QEMU_LD_PREFIX=$FEX_MNT; T=$HEXED_LLAMA_ROOT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); G=$GGML_SRC
M=${FILE:-$T/models/quasar-swift-iq3s/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf}
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S && /usr/bin/python3 - $S/gemv_kernels.h <<'Y' || exit 6
import sys
f=sys.argv[1]; h=open(f).read(); i=h.index('static inline bool gg_push2d('); j=h.index('\n}\n',i)+3
open(f,'w').write(h[:i]+'bool sim_push2(dma_ring *, dma_addr_t, dma_addr_t, size_t, size_t, size_t, size_t);\n#define gg_push2d sim_push2\n'+h[j:])
Y
export B H M P I="-I$S -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_PPM_SOFT_HMX=1 -DSC3_PP_INT=1 -DSC3_PP_SMALL=1 -DSC3_PP_SMALL_SWITCH=1 -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_GDN_OPT=1 -DSC3_QWEN4_GDN_OPT2=1 -DSC3_QWEN4_GDN_EARLY=1 -DSC3_QWEN4_GDN_LATE_Z=1 -DSC3_QWEN4_GDN_LAZY=1 -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef" F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -mllvm -enable-xqf-gen=true -O2 -w"
new() { [ ! -s "$1" ] || [ -n "$(find "${@:2}" -newer "$1" | head -1)" ]; } # out of date?
! new ref $H/ref.c || { sed "s/^int main(/static int ref_main(/" $H/../moeq/moeq_ref.c > ref_body.c; gcc -O2 -march=native -w -I $S -I $G/include -I $G/src -I $W/sc2 -o ref $H/ref.c $W/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread; } # one compiler at a time: the laptop crashed five times under load
cc() { ${X86-/usr/bin/FEX} $B/hexagon-clang $F $I "$@" 2>&1 | grep -E 'error|undefined'; }; export -f cc
! new gk.o $W/dsp/gemv_kernels.c || cc -c gemv_kernels.c -o gk.o; ! new qk.o $P || cc -fno-lto -c $P/sc3_quasar_kern.c -o qk.o; ! new el.o $W/dsp/elem_hvx.c || cc -c $W/dsp/elem_hvx.c -o el.o
for f in sc3_pp_gdn sc3_pp_gdn_in sc3_pp_gdn_layer sc3_pp_mat; do ! new $f.o $P $H/sim.h || cc -include $H/sim.h -c $P/$f.c -o $f.o; done
for x in ref gk.o qk.o el.o sc3_pp_gdn.o sc3_pp_gdn_in.o sc3_pp_gdn_layer.o sc3_pp_mat.o; do [ -s $x ] || { echo "build failed: $x"; exit 8; }; done
fault() { # name file old new
cat <<'L'
place~sc3_pp_mat_few.inc~GETF(&o->mul) >= few_free(o, s / 2u)~1
other-strip~sc3_pp_mat_few.inc~int_bank(m->vtcm + o->o_bank + s * 256u,~int_bank(m->vtcm + o->o_bank + (s ^ 1u) * 256u,
unloaded~sc3_pp_mat_few.inc~if ((rc = few_to(o, r, tid, o->th[tid].wq[b]))) return rc;~
half~sc3_pp_mat_few.inc~GETF(&o->ready[p + n]) == 2u~GETF(&o->ready[p + n]) >= 1u
inputs~sc3_pp_mat_few.inc~ || GETF(&o->acts) < (o->m->M + 1u) / 2u) return 0;~) return 0;
unmultiplied~sc3_pp_mat_few.inc~u >= o->nu || GETF(&o->mul) < le(o->np, (u + 1u) * o->ps)~u >= o->nu || GETF(&o->mul) < le(o->np, u * o->ps)
side-early~sc3_pp_mat_few.inc~GETF(&o->loaded) == SC3_PXF_T && ~
factor~sc3_pp_mat_few.inc~Q6_Vh_vsplat_R(m->kf[0][r + 1u])~Q6_Vh_vsplat_R(m->kf[0][r])
wrap~sc3_pp_mat_few.inc~(!n || few_place(o, p + n) == few_place(o, p) + n) && ~
a-early~sc3_pp_mat_few.inc~ && GETF(&o->mul) >= o->ns) { o->th[tid].sent~) { o->th[tid].sent
a-places~sc3_pp_mat_few.inc~o->rot = hi % ns;~o->rot = (hi + 1u) % ns;
t-neighbour~sc3_pp_mat_few.inc~- h * 128u), o->top + s * 128u, o->top_have);~- h * 128u), o->top + (s ^ (s == 10u)) * 128u, o->top_have);
t-stale~sc3_pp_tops.inc~ || t->gen != c->arena_gen~
t-refused~sc3_pp_tops.inc~if (!have) t->ok = 0u; return; }~if (have) return; }
a-last~sc3_pp_gdn_layer.c~SC3_PPL_NEXT_AT + SC3_PPL_NEXT_U * SC3_PPL_NEXT_B)))~SC3_PPL_NEXT_AT + (SC3_PPL_NEXT_U - 6u) * SC3_PPL_NEXT_B)))
a-again~sc3_pp_mat_few.inc~(p - o->ns) % o->nf) + o->rot~(p - o->ns) % o->ns) + o->rot
a-unit~sc3_pp_gdn_layer.c~(dma_addr_t)(o->carry + (uint64_t)u * SC3_PPL_NEXT_B)~(dma_addr_t)(o->carry + (uint64_t)(u ^ (u == 14u)) * SC3_PPL_NEXT_B)
history~sc3_pp_gdn_in.c~o->ring + i * 8192u + j * 128u) + 2u * v~o->ring + (2u - i) * 8192u + j * 128u) + 2u * v
scales~sc3_pp_gdn_in.c~f->o_scl) + 4u * j~f->o_scl) + 2u * j
no-history~sc3_pp_gdn_layer.c~if (HAS_HISTORY(o)) ;~if (0) ;
waits~sc3_pp_mat_few.inc~if (!place || unit) return 0;~if (!place) return 0;
e-buffer~sc3_pp_gdn_layer.c~(tid * SC3_PXF_NRAW + k) * sb), (dma_addr_t)(o->out_w~(tid * SC3_PXF_NRAW + (k ^ (tid == 3u && k < 2u))) * sb), (dma_addr_t)(o->out_w
e-landed~sc3_pp_gdn_layer.c~f->th[t].popped = t == SC3_PPL_HVX ? 0u : n;~f->th[t].popped = n;
e-again~sc3_pp_gdn_layer.c~    atomic_store_explicit(&f->strip, atomic_load_explicit(&o->early.strip, memory_order_relaxed), memory_order_relaxed);~
e-strip~sc3_pp_gdn_layer.c~o->early.th[tid].strip[k] = s;~o->early.th[tid].strip[k] = s ^ (s == 9u);
q-state~sc3_pp_gdn_layer.c~    o->dry = 0u;~
e-place~sc3_pp_gdn_layer.c~o->early.raw = f->o_raw;~o->early.raw = SC3_PPG_TIGHT_B - 4u * f->sb;
L
}; export -f fault
one() { IFS='~' read -r n i u todo f <<< "$1"; k=${i/:/-}-${u/:/-}; n=$n${f:+-$f}; ( flock 9; [ -s $k.bin ] || ./ref $M $k.bin 5 $i $u > $k.ref 2> /dev/null ) 9> $k.lock || { echo "$n REF FAILED $(cat $k.ref)"; return; }
  o="sc3_pp_mat.o sc3_pp_gdn_in.o sc3_pp_gdn_layer.o"; if [ -n "$f" ]; then mkdir -p $n; IFS='~' read -r _ file old new < <(fault | grep "^$f~"); [ -n "$file" ] || { echo "$n: no such fault"; return; }; cp $P/$file $n/; /usr/bin/python3 -c "
import sys
f,a,b=sys.argv[1:]; a=a.replace(chr(92)+'n',chr(10)); s=open(f).read(); assert s.count(a)==1; open(f,'w').write(s.replace(a,b))" $n/$file "$old" "$new" || { echo "$n: FAULT NOT PLANTED"; return; }
    src=$file; [ $file = sc3_pp_mat_few.inc ] && { src=sc3_pp_mat.c; cp $P/$src $n/; }; [ $file = sc3_pp_tops.inc ] && src=; [ -z "$src" ] || cc -include $H/sim.h -c $n/$src -o $n/f.o; [ -z "$src" ] || o=${o/${src%.c}.o/$n/f.o}; fi
  read -r a b < <(sed 's/formats \([0-9]*\) and \([0-9]*\)/\1 \2/' $k.ref); cc -O1 -DLATE=${LATE:-2} -DAHEAD=${AHEAD:-0} -DTOPS=${TOPS:-0} -DDRAFT=${DRAFT:-0} -DPAST=${PAST:-3} -DOFF=${OFF:-0u} -DOLD_IN=${OLD_IN:-0} -DOLD_OUT=${OLD_OUT:-0} "-DTODO=$(sed 's/\([0-9]\)o\([0-9]\)/{\1,\2}/g' <<< "$todo")" "-DCASE=\"$k.bin\"" ${f:+-iquote $n} -c $H/main.c -o $n.o; ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $n.o $o sc3_pp_gdn.o gk.o el.o qk.o -lhexagon -lm -o $n.elf 2>&1 | grep -E 'error|undefined'
  timeout ${LIMIT:-280} ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $n.elf > $n.log 2>&1; r=$?; echo "$n ($a, $b): $(grep -E '^FAIL ' $n.log | head -1) $(grep -xE 'PASS|FAIL' $n.log || echo "FAIL no verdict, rc $r"), $(grep -c ': same' $n.log) runs the same | $(grep -E '^transfers' $n.log)"; rm -rf $n.elf $n.o; [ -z "$f" ] || rm -rf $n; }
export -f one; G_=attn_qkv_gate; O_=ssm_out; X=ffn_gate_exps; ALL=1o0,2o1,3o2,4o3,5o4,6o5,7o6,8o2 # formats of both matrices: a to d as in the file (752 756, 753 753, 646 753, 756 756), e to i put together (761, 762, 740 twice; 753 and 752, 753 and 646)
printf '%s\n' ${CASES:-a~1:$G_~1:$O_~$ALL b~22:$G_~22:$O_~1o2,6o3,8o1 c~36:$G_~36:$O_~2o2,5o6 d~5:$G_~5:$O_~4o5,7o0 e~0:$X~0:$X~3o2,6o1 f~20:$X~20:$X~6o2,8o3 g~10:$X~10:$X~5o2,6o4 h~22:$G_~1:$G_~6o2 i~22:$G_~36:$G_~6o2} | xargs -P ${JOBS:-4} -I{} bash -c 'one {}'
