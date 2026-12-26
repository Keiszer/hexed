#!/bin/bash
# usage: pk_time.sh kern.c MODES...   cycles per 32x32 tile from the simulator's timing mode (S, B, QEMU_LD_PREFIX set)
k=$1; shift; e=$S/t-$(basename $k .c); /usr/bin/python3 -B sim-test/kern/pk_gen.py $k $e.c
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -fno-zero-initialized-in-bss -G0 -fdata-sections -mllvm -enable-xqf-gen=true -O2 -w $e.c -lhexagon -o $e.elf 2>&1 | grep -E error | head -8
export e; t(){ timeout 60 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --timing --simulated_returnval $e.elf -- t $1 2>&1 | grep -E 'RES|rror|xception' || echo "$1 none"; }; export -f t
printf '%s\n' "$@" | xargs -P4 -I{} bash -c 't {}' | sort
