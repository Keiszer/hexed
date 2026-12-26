#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# run.sh BUILD_DIR DUMP: the engram step from that build's own object in the simulator, clean and with a planted error
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; OBJ=$(cd "$1" && pwd)/dsp/CMakeFiles/sc3session-v81.dir/sc3_qwen4_ple.c.obj; D=$(readlink -f "$2"); O=${SIMDIR:?}; mkdir -p $O; cd $O
export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; I="-I$W/sc2/sc3_session_dsp -I$W/dsp -I$SDK/incs -I$SDK/incs/stddef"
/usr/bin/python3 -B - $W/../../quasar-data/b0-3 <<'P' || exit 3
import numpy as np,sys
W=sys.argv[1]; M={l.split('\t')[0]:l.split('\t') for l in open(W+'/manifest.tsv')}
def raw(n,t): e=M['blk.1.'+n]; return np.fromfile(W+'/weights.bin',t,count=int(e[7])//np.dtype(t).itemsize,offset=int(e[6]))
np.concatenate([raw('ple_norm_%s.weight'%k,'f4') for k in ('key','query','conv')]+[raw('ple_conv1d.weight','f2').reshape(8192,4).T.astype('f4').ravel()]).astype('f4').tofile('wts.bin')
P
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -O2 -fPIC -G0 -w -flto $I -c $W/dsp/elem_hvx.c -o el.o
one() { ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $I "-DWTS=\"$2\"" "-DCASES=\"$D\"" -c $H/step_main.c -o $1.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $1.o el.o $OBJ -lhexagon -lm -o $1.elf && timeout 250 nice -n 10 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $1.elf 2>&1 | grep -E '^(PASS|FAIL)|xception|rror:' | tail -${3:-4} | sed "s/^/$1: /"; }
/usr/bin/python3 -c "
import numpy as np; w=np.fromfile('wts.bin','f4'); w[24576+8192+100]*=-40; w.tofile('bad.bin')"
one clean wts.bin 6 & one planted bad.bin 1 & wait
$B/hexagon-llvm-objdump -d $OBJ > ple.dis; /usr/bin/python3 -B $H/../spill.py ple.dis; sha256sum $OBJ | cut -c1-12
