#!/bin/bash
# ops.sh [ARCH]: the instructions that a DSP before v79 lacks, replaced by dsp/sc3_chip_old.h, against the real ones of v81, on the same numbers. SIMDIR: where to work.
H=$(cd "$(dirname "$0")" && pwd); . "$H/env.sh"; A=${1:-v73}; mkdir -p "${SIMDIR:?}"; cd "$SIMDIR" || exit 6
b() { $X86 $B/hexagon-clang $(chip_flags $1) $(xqf $1) -G0 -O2 -w ${DEFS:-} "${@:2}" $H/ops.c -lhexagon -lm -Wl,--no-threads -o ops-$1.elf && timeout 100 $X86 $B/hexagon-sim --m$1 --simulated_returnval ops-$1.elf > ops-$1.txt 2>&1; }
b v81 & b $A & wait; python3 -I $H/ops.py ops-v81.txt ops-$A.txt
