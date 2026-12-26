#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT QUASAR_DATA
# run.sh BUILD: real layers LAYERS (default: one per pair of formats in the IQ3_S file) through both GDN paths, then planted faults on one of them. JOBS side by side.
W=$(cd "$(dirname "$0")/../.." && pwd); cd $W; N=$(cd $1 && pwd); S=${SIMDIR:?}; mkdir -p $S; export QEMU_LD_PREFIX=$FEX_MNT W N S
SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); D=$W/candidate/engine; J=$N/dsp/CMakeFiles/sc3session-v81.dir
I="-I$D/sc2 -I$D/sc2/sc3_session_dsp -I$D/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; L="-DSC3_QWEN4_GDN=1 -DSC3_QWEN4_GDN_OPT=1 -DSC3_QWEN4_GDN_OPT2=1 -DSC3_QWEN4_GDN_EARLY=1 -DSC3_ALL_FORMATS=1 -DSC3_P3_OPT=1 -DSC3_P3_W2=1 -DSC3_P3_W5_8T=1 -DSC3_ACTB_B=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_HC=1"
[ "${LATE:-0}" = 1 ] && L="$L -DSC3_QWEN4_GDN_LATE_Z=1 -DSC3_QK_RUN=1" # BUILD must have SC3_QWEN4_GDN_LATE_Z
[ "${LAZY:-0}" = 1 ] && L="$L -DSC3_QWEN4_GDN_LAZY=1" # with LATE=1, BUILD with SC3_QWEN4_GDN_LAZY: outputs and settled state within 1e-5 of the ordinary path
[ "${AHEAD:-0}" = 1 ] && L="$L -DSC3_QWEN4_AHEAD=1 -DSC3_QWEN4_HC_EARLY=1 -DSC3_QWEN4_HC_OPT=1" # with LAZY=1: the mix before has queued the first strips, and the next mix's chunks are queued
F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2 -fPIC -w"; export B D J I L F
${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/sc2/sc3_session_dsp/sc3_gdn.c -o $S/ref.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/dsp/elem_hvx.c -o $S/el.o & ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $D/dsp/gemv_kernels.c -o $S/gk.o & wait
one() { IFS=: read -r l k n0 <<< "$1"; n=l$l-f${k:=0}-t${n0:=1}; O=$S/$n; mkdir -p $O; [ -s $S/$l.bin ] || /usr/bin/python3 -I -B - $l $S/$l.bin <<'E2'
import os, struct, sys
l, p = sys.argv[1:]; Q = __import__('os').environ['QUASAR_DATA'] + '/'; d = Q + ('b0-19' if int(l) < 20 else 'b20-39'); T = {}
for r in open(d + '/manifest.tsv').read().split('\n')[1:]:
    f = r.split('\t')
    if len(f) > 7: T[f[0]] = f
f = open(d + '/weights.bin', 'rb')
def rd(n): t = T[f'blk.{l}.{n}.weight']; f.seek(int(t[6])); return t[2], f.read(int(t[7]))
q, o, b = rd('attn_qkv_gate'), rd('ssm_out'), rd('ssm_beta_alpha'); assert len(b[1]) == 262144
open(p + str(os.getpid()), 'wb').write(struct.pack('<4I', int(q[0]), int(o[0]), len(q[1]), len(o[1])).ljust(4096, b'\0') + q[1] + o[1] + b[1]); os.replace(p + str(os.getpid()), p)
E2
  /usr/bin/python3 -B sim-test/gdn-early/extract.py $O/engine_gdn.h $k && ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $L -I$O $I -DTOKS=$n0 "-DCASE=\"$S/$l.bin\"" -c sim-test/gdn-early/main.c -o $O/main.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $O/main.o $S/ref.o $S/el.o $S/gk.o $J/sc3_gdn_opt.c.obj $J/sc3_quasar_kern.c.obj -lhexagon -lm -o $O/t.elf > $O/build.log 2>&1 || { echo "$n: build failed"; tail -5 $O/build.log; exit 1; }
  t0=$SECONDS; timeout ${LIMIT:-560} nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $O/t.elf > $O/out.log 2>&1; echo "$n $(od -An -tu4 -N8 $S/$l.bin | tr -s ' ') $((SECONDS-t0)) s $(grep -E '^(PASS|FAIL)|xception' $O/out.log | tail -${TAILN:-2} | tr '\n' ';' | cut -c1-260)"; }
export -f one; printf '%s\n' ${CASES:?LAYER, LAYER:FAULT or LAYER:FAULT:TOKENS} | xargs -P ${JOBS:-6} -I{} bash -c 'one {}'
