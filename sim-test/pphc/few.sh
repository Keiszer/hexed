#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT HEXED_LLAMA_ROOT
# pphc/few.sh: the mix for up to 8 tokens (sc3_pp_hc_few.inc, SC3_FEW_MIX2) against the way for whole batches, byte for byte, and against the exact result; four orders of the threads (few.c). No DSP.
# QUICK=1: a structure full of junk where the engine does not clear it (SC3_FEW_QUICK); faults q-*.
# CASES = "BLOCK:attn|ffn:TOKENS[:FAULT] ..." TOKENS: a list like 1,4,5. Faults must FAIL (that the second matrix waits for the units it is turned over only shows with real threads: ctl.sh, c-over); inf and nan must be refused (PASS). SIMDIR, PACK as in run.sh, whose reference it uses. First runs sync_dma and compiles the kernels once.
H=$(cd "$(dirname "$0")" && pwd); L=$(cd $H/../.. && pwd); W=$L/candidate/engine; P=$W/sc2/sc3_session_dsp; S=${SIMDIR:?}; mkdir -p $S; cd $S; . $L/hexed-env.sh; need HEXAGON_SDK_ROOT HEXED_LLAMA_ROOT; T=$HEXED_LLAMA_ROOT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S && /usr/bin/python3 - $S/gemv_kernels.h <<'P' || exit 6
import sys
f=sys.argv[1]; h=open(f).read(); i=h.index('static inline bool gg_push2d('); j=h.index('\n}\n',i)+3
open(f,'w').write(h[:i]+'static inline bool gg_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) { bool sim_push2(dma_ring *, dma_addr_t, dma_addr_t, size_t, size_t, size_t, size_t); return row == ss && row == ds ? sim_push(r, d, s, row * n) : sim_push2(r, d, s, row, ss, ds, n); }\n'+h[j:])
P
export I="-I$S -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_MOE_POOL=1 -DSC3_QWEN4_MOE_OPT=1 -DSC3_PPM_SOFT_HMX=1 -DSC3_PP_INT=1 -DSC3_PP_SMALL=1 ${QUICK:+-DSC3_PP_SMALL_SWITCH=1 -DQUICK=1} -I$W/sc2 -I$P -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef" F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w" X86=${X86-/usr/bin/FEX}
{ $X86 $B/hexagon-clang $F $I -c gemv_kernels.c -o gk.o; $X86 $B/hexagon-clang $F -fno-lto $I -c $P/sc3_quasar_kern.c -o qk.o; $X86 $B/hexagon-clang $F $I -c $W/dsp/elem_hvx.c -o el.o; } > kern.log 2>&1 < /dev/null
for x in gk.o qk.o el.o; do [ -s $x ] || { echo "build failed: $x"; exit 8; }; done; gcc -O3 -march=native -w -o ref $H/ref.c -lm || exit 8
cat > plant.py <<'P'
import sys
src,out,fault=sys.argv[1:4]; c=open(src+'/sc3_pp_hc.c').read(); f=open(src+'/sc3_pp_hc_few.inc').read()
faults={ # one text of sc3_pp_hc_few.inc and what stands there instead
'early': ('SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD, rc = pop_to(o, r, tid, f->in[b])); if (rc) return rc;','if (u != 70u) rc = pop_to(o, r, tid, f->in[b]);'),   # a unit turned before it has arrived
'order': ('return 64u * (u % 4u) + 4u * (u / 4u);','return 64u * (u % 4u ^ (u == 5u)) + 4u * (u / 4u);'),                                                # a unit of the second matrix twice
'factor': ('few_factor(a[17], inv[g + 1u])','few_factor(a[17], inv[g + 1u + (g == 3u && k == 9u)])'),                                                            # another output's factor in one column
'digits': ('sc[8u * 32u + 4u + i] = sc[8u * 32u + i] / 128.0f;','sc[8u * 32u + 4u + i] = sc[8u * 32u + i] / 64.0f;'),                                # the scatter weights' second digits
'kept': ('part[4][3] = { { H1_INV, KEEP_I, KEEP_I_B }','part[4][3] = { { H1_INV, KEEP_I, KEEP_I_B - 256u }'),                                       # the last factors never come
'first': ("get(&o->cols) != FEW_U1 ||","get(&o->cols) < FEW_U1 - 8u ||"),                                                                            # the first product without the last units
'second': ('while (g % 4u && get(&o->strips[g]))','while (g % 4u)'),                                                                                  # the second before its weights
'sums': ('lim = get(&o->gates) / 4u;','lim = (get(&o->gates) + 3u) / 4u;'),                                                                          # sums before all four streams
'drain': ('SC3_PPH_PART(o, tid, SC3_PPH_D_LAST, rc = pop_to(o, r, tid, *pushed)); return rc ? rc : 2;','return 2;'),                                # residuals still on their way
'q-threads': ('    memset(o->th, 0, sizeof o->th); return 0;','    return 0;'), # QUICK=1: what nobody else clears
'q-err': ('    atomic_store(&o->err, 0); atomic_store(&o->phase, 0u);','    atomic_store(&o->phase, 0u);'),
'c-unit': ('few_down(o, u, o->vtcm + SC3_PPH_CARRY_AT + (size_t)u * FEW_COLS)','few_down(o, u, o->vtcm + SC3_PPH_CARRY_AT + (size_t)(u ^ (u == 7u)) * FEW_COLS)'),
'c-turned': ('< lim) { SC3_PPH_PART(o, tid, SC3_PPH_D_FREE, few_carried(o, k));','< lim) { if (k != 30u) few_carried(o, k);'),
'l-early': ('uint32_t n = o->carried; if (o->late)','uint32_t n = o->carried; if (0)'), # units used before they have landed
'l-count': ('get(&o->land[t].v) * SC3_PPH_HVX + t)','get(&o->land[t].v) * SC3_PPH_HVX + t + 1u)'), # one too many
'l-ring': ('f->begun = 1u; *pushed = due;','f->begun = 1u;'), # the thread forgets what its ring holds already
'l-share': ('(o->carried + SC3_PPH_HVX - 1u - tid) / SC3_PPH_HVX','(o->carried + SC3_PPH_HVX - 1u - tid) / SC3_PPH_HVX - (tid == 2u)'), # one unit of thread 2 is not waited for
'past': ('*restrict x1 = two ? x0 + 32 :','*restrict x1 = 1 ? x0 + 32 :'),                                                                             # a missing token's x written
}
if fault:
    a,b=faults[fault]; assert f.count(a)+c.count(a)==1,(fault,f.count(a)); f=f.replace(a,b); c=c.replace(a,b)
i='#include "sc3_pp_hc_few.inc"'; assert c.count(i)==1; open(out,'w').write(c.replace(i,f))
P
one() { IFS=: read -r b k t f <<< "$1"; n=few-b$b-$k-${t//,/_}${f:+-$f}; m=0; for v in ${t//,/ }; do [ $v -gt $m ] && m=$v; done; r=b$b-$k-t$m; X=; g=$f; case $f in inf) X=-DBADX=INFINITY g=;; nan) X=-DBADX=NAN g=;; esac
  /usr/bin/python3 plant.py $P $n.c "$g" || { echo "$n fault not planted"; return; }
  ( flock 9; [ -s $r.bin ] || ./ref $K/weights.bin $K/manifest.tsv $b $k $m $r.bin ) 9> $r.lock > /dev/null || { echo "$n REF FAILED"; return; }
  { $X86 $B/hexagon-clang $F $I -include $H/late.h -c $n.c -o $n.k.o && $X86 $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O2 -w $I $X -DMM=$m "-DTOKENS=$t" "-DCASE=\"$r.bin\"" -c $H/few.c -o $n.o && $X86 $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $n.o $n.k.o gk.o el.o qk.o -lhexagon -lm -o $n.elf; } > $n.log 2>&1 < /dev/null; grep -E 'error|undefined' $n.log
  timeout ${LIMIT:-600} nice -n 5 $X86 $B/hexagon-sim --mv81 --simulated_returnval $n.elf > $n.log 2>&1 < /dev/null; v=$(grep -E '^(PASS|FAIL)' $n.log | sort -u | head -4 | tr '\n' ' '); echo "$n: ${v:-no verdict}"; grep -E '^PART' $n.log; rm -f $n.elf $n.o $n.k.o; }
export K=${PACK:?}; export -f one; export B H P; printf '%s\n' ${CASES:-36:attn:1,2,3 36:attn:4,5 37:ffn:6,7,8 38:attn:1,5,8 36:attn:4:inf 36:attn:3:nan 36:attn:4:early 36:attn:4:order 36:attn:4:factor 36:attn:4:digits 36:attn:4:kept 36:attn:4:first 36:attn:4:second 36:attn:4:sums 36:attn:4:drain 36:attn:3:past 36:attn:4:c-unit 36:attn:4:c-turned 36:attn:4:l-early 36:attn:4:l-count 36:attn:4:l-ring 36:attn:4:l-share} | xargs -P ${JOBS:-4} -I{} bash -c 'one {}'
