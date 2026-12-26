#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# time.sh OUT: cycles of the pieces of the one-token MoE block (time_main.c) in the simulator's timing mode; first the vector route against the original (pick_main.c). No DSP.
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; S=${1:?}; mkdir -p "$S/t" && cd "$S" || exit 9; P=$W/sc2/sc3_session_dsp; export TMPDIR=$S/t QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); X=${X86-/usr/bin/FEX}
I="-I$P -I$W/sc2 -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"; F="-mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -fvectorize -fno-lto -fno-zero-initialized-in-bss -G0 -fdata-sections -mllvm -enable-xqf-gen=true -O2 -w -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_MOE_POOL=1 -DSC3_QWEN4_MOE_OPT=1 -DSC3_QWEN4_MOE_LEAN=1"
c() { $X $B/hexagon-clang $F $I -c "$1" -o "$2" > "$2.log" 2>&1 < /dev/null || { grep -E 'error' "$2.log" | head; return 1; }; }
c $H/time_main.c main.o & a=$!; c $P/sc3_quasar_kern.c qk.o & b=$!; c $W/dsp/elem_hvx.c el.o & d=$!; c $W/dsp/gemv_kernels.c gk.o & e=$!; c $P/sc3_moe_route.c rt.o & g=$!; c $H/pick_main.c pick.o & h=$!; for p in $a $b $d $e $g $h; do wait $p || exit 6; done
$X $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -Wl,--no-threads main.o qk.o el.o gk.o rt.o -lhexagon -lm -o t.elf > link.log 2>&1 < /dev/null || { grep -E 'undefined|error' link.log | head; exit 7; }
$X $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -Wl,--no-threads pick.o qk.o el.o gk.o rt.o -lhexagon -lm -o p.elf > link2.log 2>&1 < /dev/null || { grep -E 'undefined|error' link2.log | head; exit 7; }
timeout ${LIMIT:-120} $X $B/hexagon-sim --mv81 --simulated_returnval p.elf > out.pick 2>&1 < /dev/null; grep -E 'PASS|FAIL|xception' out.pick
timeout ${LIMIT:-120} $X $B/hexagon-sim --mv81 --timing --simulated_returnval t.elf > out 2>&1 < /dev/null; grep -E 'CYC|DONE|xception' out
