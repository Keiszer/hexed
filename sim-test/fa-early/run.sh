#!/bin/bash
# PACK: a folder with weights.bin and manifest.tsv that has the layer (blocks 36 to 39 for 39).
# run.sh BUILD: CASES of LAYER[:FAULT[:TOKENS[:FROM[:FIRST]]]] (FIRST: the token to begin with) through both paths of the full attention, with the real packed matrices. JOBS side by side.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT QUASAR_DATA
W=$(cd "$(dirname "$0")/../.." && pwd); cd $W; N=$(cd $1 && pwd); S=${SIMDIR:?}; mkdir -p $S; export QEMU_LD_PREFIX=$FEX_MNT W N S
SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); D=$W/candidate/engine; J=$N/dsp/CMakeFiles/sc3session-v81.dir
I="-I$D/sc2 -I$D/sc2/sc3_session_dsp -I$D/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; L="-DSC3_QWEN4_GDN=1 -DSC3_QWEN4_GDN_OPT=1 -DSC3_QWEN4_GDN_OPT2=1 -DSC3_QWEN4_GDN_EARLY=1 -DSC3_ALL_FORMATS=1 -DSC3_P3_OPT=1 -DSC3_P3_W2=1 -DSC3_P3_W5_8T=1 -DSC3_ACTB_B=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_HC=1"
L="$L -DSC3_QK_RUN=1 -DSC3_QWEN4_FA=1 -DSC3_QWEN4_FA_OPT=1 -DSC3_QWEN4_FA_EARLY=1 -DSC3_QWEN4_MIXED=1"
[ "${SPARSE:-0}" = 1 ] && L="$L -DSC3_QWEN4_QSA=1 -DSC3_QWEN4_QSA_ATTN=1" # attention over the indexer's rows; BUILD must have SC3_QWEN4_QSA_ATTN, FROM lies past 2,051
[ "${AHEAD:-0}" = 1 ] && L="$L -DSC3_QWEN4_AHEAD=1 -DSC3_QWEN4_QSA_OPT=1 -DSC3_QWEN4_QSA_BLOCKS=1 -DSC3_QWEN4_HC_EARLY=1 -DSC3_QWEN4_HC_OPT=1" # the query matrix's first strips are queued before (faults a, c)
[ "${ROWS:-0}" = 1 ] && L="$L -DSC3_QWEN4_FA_ROWS=1" # rows shared out among the threads; with AHEAD=1 they come by transfer (faults d, e)
[ "${KEEP:-0}" = 1 ] && L="$L -DKEEP=1 -DSC3_FAK_DMA=${DMA:-3}u" # with ROWS=1 AHEAD=1 SPARSE=1: the selected rows side by side (faults g to l; DMA=0..3: SC3_FAK_DMA); TOKENS follow one another
[ "${TILES:-0}" = 1 ] && L="$L -DSC3_QWEN4_FA_TILES=1 -DSC3_PPM_SOFT_HMX=1" # with ROWS=1 AHEAD=1: the rows as tiles on the matrix unit, here plain loops (faults J W R Z H N B l); DUMP=1 writes what halves.py checks
[ -z "${KIND:-}" ] || L="$L -DKIND=$((${KIND% *} + ${KIND#* } * 65536))u" # "K V": cached keys and values in 8 (0), 5 (1) or 4 (2) bits; needs AHEAD=1 ROWS=1. TILES=0 without KEEP: the vector way
[ "${ORD:-0}" = 1 ] && L="$L -DORD=1" # with KIND, without AHEAD and ROWS: the ordinary path over a cache in 5 or 4 bits against itself over 8 bits
export P0=$([ "${SPARSE:-0}" = 1 ] && echo 2500 || echo 14)
F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w"; export B D J I L F
# at most three side by side
${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/sc2/sc3_session_dsp/sc3_qwen4_fa.c -o $S/ref.o < /dev/null > $S/ref.log 2>&1 & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/dsp/elem_hvx.c -o $S/el.o < /dev/null > $S/el.log 2>&1 & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L -DSC3_MULTI_PD_EXTVA=1 $I -c $D/sc2/sc3_session_dsp/sc3_ext_gemv_kernels.c -o $S/gk.o < /dev/null > $S/gk.log 2>&1 & wait
${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/sc2/sc3_session_dsp/sc3_qwen4_fa_rows.c -o $S/rows.o < /dev/null > $S/rows.log 2>&1 & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/sc2/sc3_session_dsp/sc3_qwen4_fa_tiles.c -o $S/tiles.o < /dev/null > $S/tiles.log 2>&1 & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/sc2/sc3_session_dsp/sc3_kv_rows.c -o $S/kv.o < /dev/null > $S/kv.log 2>&1 & [ "${SPARSE:-0}" = 1 ] || ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/sc2/sc3_session_dsp/sc3_qwen4_fa_opt.c -o $S/opt.o < /dev/null > $S/opt.log 2>&1 & wait
one() { IFS=: read -r l k n0 p0 a0 <<< "$1"; n=l$l-f${k:=0}-t${n0:=1}-p${p0:=$P0}-a${a0:=0}; O=$S/$n; mkdir -p $O; [ -s $S/$l.bin ] || /usr/bin/python3 -I -B - $l $S/$l.bin <<'E2'
import os, struct, sys
l, p = sys.argv[1:]; Q = os.environ['QUASAR_DATA'] + '/'; d = os.environ.get('PACK') or Q + ('b0-19' if int(l) < 20 else 'b20-39'); T = {}
for r in open(d + '/manifest.tsv').read().split('\n')[1:]:
    f = r.split('\t')
    if len(f) > 7: T[f[0]] = f
f = open(d + '/weights.bin', 'rb')
def rd(n): t = T[f'blk.{l}.{n}.weight']; f.seek(int(t[6])); return t[2], f.read(int(t[7]))
m = [rd(n) for n in ('attn_q', 'attn_k', 'attn_v', 'attn_output')]
open(p + str(os.getpid()), 'wb').write(struct.pack('<8I', *(int(t[0]) for t in m), *(len(t[1]) for t in m)).ljust(4096, b'\0') + b''.join(t[1] for t in m)); os.replace(p + str(os.getpid()), p)
E2
  /usr/bin/python3 -B sim-test/fa-early/extract.py $O/engine_fa.h $k && ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $L -I$O $I -DTOKS=$n0 -DFROM=$p0 -DFIRST=$a0 "-DCASE=\"$S/$l.bin\"" ${DUMP:+"-DDUMP=\"$O/dump\""} -c sim-test/fa-early/main.c -o $O/main.o < /dev/null > $O/main.log 2>&1 && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $O/main.o $S/ref.o $S/el.o $S/gk.o $S/rows.o $S/kv.o $S/tiles.o $([ "${SPARSE:-0}" = 1 ] && echo $J/sc3_qwen4_fa_opt.c.obj || echo $S/opt.o) $J/sc3_quasar_kern.c.obj -lhexagon -lm -o $O/t.elf < /dev/null > $O/build.log 2>&1 || { echo "$n: build failed"; cat $S/*.log $O/main.log $O/build.log 2> /dev/null | tail -5; exit 1; }
  t0=$SECONDS; timeout ${LIMIT:-560} nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $O/t.elf < /dev/null > $O/out.log 2>&1; echo "$n $(od -An -tu4 -N16 $S/$l.bin | tr -s ' ') $((SECONDS-t0)) s $(grep -E '^(PASS|FAIL)|xception' $O/out.log | tail -${TAILN:-2} | tr '\n' ';' | cut -c1-260)"; }
export -f one; printf '%s\n' ${CASES:?LAYER, LAYER:FAULT or LAYER:FAULT:TOKENS} | xargs -P ${JOBS:-6} -I{} bash -c 'one {}'
