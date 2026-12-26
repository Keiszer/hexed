#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# asm.sh FILE.S: assemble, and print the packets that are refused
B=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04/Tools/bin; export QEMU_LD_PREFIX=$FEX_MNT
taskset -c 12-17 ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -mhvx-ieee-fp -c $1 -o ${1%.*}.o 2>&1 | grep error | sed -E 's/^[^:]*:([0-9]+):[0-9]+: error: (.*)/\1 \2/' | sort -un | while read l e; do echo "$e |$(sed -n "${l}p" $1)"; done
