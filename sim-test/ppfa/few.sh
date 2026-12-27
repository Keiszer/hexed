#!/bin/bash
# ppfa/few.sh: an attention layer for up to 8 tokens with SC3_FEW_ATT on and off, byte for byte (few.c), with the real matrices of block 39. Needs sc3_pp_mat_few.h (arm GDNMAT); TREE: a source tree that has it. No DSP.
# KIND="K V": the cache in 8 (0), 5 (1) or 4 (2) bits.
# CASES = "TOKENS:POS:LISTS[:FAULT] ..." TOKENS a list, LISTS 0: all rows; faults must FAIL, nan must be refused (PASS). SIMDIR, PACK as in sim-test/pphc/run.sh.
H=$(cd "$(dirname "$0")" && pwd); L=$(cd ${TREE:-$H/../..} && pwd); W=$L/candidate/engine; P=$W/sc2/sc3_session_dsp; [ -s $P/sc3_pp_mat_few.h ] || { echo "no sc3_pp_mat_few.h in $L: SC3_FEW_ATT does nothing there"; exit 3; }
S=${SIMDIR:?}; mkdir -p $S; cd $S; . $H/../../hexed-env.sh; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S && /usr/bin/python3 - $S/gemv_kernels.h ${PACK:?} <<'Y' || exit 6
import sys
f,k=sys.argv[1:]; h=open(f).read(); i=h.index('static inline bool gg_push2d('); j=h.index('\n}\n',i)+3
open(f,'w').write(h[:i]+'bool sim_push2(dma_ring *, dma_addr_t, dma_addr_t, size_t, size_t, size_t, size_t);\n#define gg_push2d sim_push2\n'+h[j:])
w=open(k+'/weights.bin','rb')
for l in open(k+'/manifest.tsv'):
    c=l.split('\t'); n={'blk.39.attn_q.weight':('q','752'),'blk.39.attn_k.weight':('k','701'),'blk.39.attn_v.weight':('v','701'),'blk.39.attn_output.weight':('o','753')}.get(c[0])
    if n: assert c[2]==n[1]; w.seek(int(c[6])); open(f'att-{n[0]}.bin','wb').write(w.read(int(c[7])))
Y
export I="-I$S -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_PP_DMA_ONE=1 -DSC3_QWEN4_MOE_POOL=1 -DSC3_QWEN4_MOE_OPT=1 -DSC3_PPM_SOFT_HMX=1 -DSC3_PP_INT=1 -DSC3_PP_SMALL=1 -DSC3_PP_SMALL_SWITCH=1 -DSC3_QWEN4_FA=1 -DSC3_QWEN4_FA_OPT=1 -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef" F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -mllvm -enable-xqf-gen=true -O2 -w"
cc() { /usr/bin/FEX $B/hexagon-clang $F $I "$@" 2>&1 < /dev/null | grep -E 'error|undefined'; }; export -f cc; export B H P
cc -c gemv_kernels.c -o gk.o & cc -fno-lto -c $P/sc3_quasar_kern.c -o qk.o & cc -c $W/dsp/elem_hvx.c -o el.o & cc -fno-lto -c $P/sc3_qwen4_fa_opt.c -o fa.o & cc -fno-lto -c $P/sc3_kv_rows.c -o kv.o & cc -include $H/few.h -c $P/sc3_pp_mat.c -o mat.o & wait
for x in gk.o qk.o el.o fa.o kv.o mat.o; do [ -s $x ] || { echo "build failed: $x"; exit 8; }; done
cat > plant.py <<'P'
import sys
src,out,fault=sys.argv[1:4]; c=open(src+'/sc3_pp_fa.c').read()
faults={
'x-cached': ('from_memory(o, o->x, M * 4096u);',''),                                                              # the inputs of Q still in the cache
'gated-cached': ('if (now + 1u == SC3_PPA_OUT) from_memory(o, o->gated, (size_t)o->M * 8192u);',''),               # those of the output matrix
'lists-cached': ('if (o->kind == SC3_PPA_OUT) from_memory(o, o->gated, (size_t)o->M * 8192u);',''),                # the same past 2,048 positions
'half-back': ('(qurt_size_t)n, QURT_MEM_CACHE_FLUSH_INVALIDATE','(qurt_size_t)(n / 2u), QURT_MEM_CACHE_FLUSH_INVALIDATE'), # only half of the tokens
'matrix': ('m->dma = o->few_on; return 0;','m->dma = o->few_on; if (i == 3u && o->few_on) m->w += o->few.sb; return 0;'), # the output matrix a strip further on
}
if fault: a,b=faults[fault]; assert c.count(a)==1,(fault,c.count(a)); c=c.replace(a,b)
open(out,'w').write(c)
P
one() { IFS=: read -r t p l f <<< "$1"; n=att-${t//,/_}-p$p-l$l${f:+-$f}; g=$f; X=; [ "$f" = nan ] && X=-DBADX=NAN g=; D="-DLISTS=$l"; [ -z "${KIND:-}" ] || D="$D -DKIND=$((${KIND% *} + ${KIND#* } * 65536))u"; [ $l = 0 ] || D="$D -DSC3_PPA_ALL=${l}u -DSC3_PPA_SLOTS=24u -DSC3_QWEN4_QSA_BLOCKS=1"; /usr/bin/python3 plant.py $P $n.c "$g" || { echo "$n fault not planted"; return; }
  cc $D -include $H/few.h -c $n.c -o $n.k.o; cc -O1 $D $X -DPOS=$p "-DTOKENS=$t" -c $H/few.c -o $n.o; /usr/bin/FEX $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $n.o $n.k.o mat.o fa.o kv.o gk.o el.o qk.o -lhexagon -lm -o $n.elf 2>&1 < /dev/null | grep -E 'error|undefined'
  timeout ${LIMIT:-600} nice -n 5 /usr/bin/FEX $B/hexagon-sim --mv81 --simulated_returnval $n.elf > $n.log 2>&1 < /dev/null; v=$(grep -E '^(PASS|FAIL)' $n.log | sort -u | head -3 | tr '\n' ' '); echo "$n: ${v:-no verdict: $(tail -1 $n.log | cut -c1-100)}"; grep -E '^PART' $n.log; rm -f $n.elf $n.o $n.k.o; }
export -f one; printf '%s\n' ${CASES:-1,2,3:21:0 4,5,6:21:0 7,8:33:0 1,4:60:8 5,8:60:8 4:21:0:nan 4:21:0:x-cached 4:21:0:gated-cached 4:60:8:lists-cached 4:21:0:half-back 4:21:0:matrix} | xargs -P ${JOBS:-4} -I{} bash -c 'one {}'
