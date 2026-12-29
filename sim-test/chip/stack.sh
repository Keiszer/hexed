#!/bin/bash
# stack.sh LIBRARY: the threads on the DSP have 16 KB of stack. No kernel may take more than 10,240 bytes itself, and no path from a thread's start more than 14 KB. The simulator's stack is larger, so its tests cannot see this.
# v73 (SC3_TWIN_SESSION): 64 KB a thread's half, as the session's code runs on one, too, and frames are larger there (sc3_chip_old.h): 16 KB a kernel, 56 KB a path.
. "$(dirname "$0")/env.sh"; D=$(mktemp); trap 'rm -f -- "$D"' EXIT; $X86 $B/hexagon-llvm-objdump -d --no-show-raw-insn "$1" 2>/dev/null > $D
w=$(awk '/^[0-9a-f]+ <.*>:$/{f=$2} /allocframe\(#0x[0-9a-f]+\)/{match($0,/allocframe\(#0x[0-9a-f]+/); n=strtonum(substr($0,RSTART+12,RLENGTH-12)); if (n > m) {m=n; k=f}} END{print m+0, k}' $D); F=10240 P=14336; [[ $1 != *-v73.so ]] || { F=16384 P=57344; }; p=$(python3 -B "$(dirname "$0")/../stack.py" $D sc3_ $P 2>/dev/null | head -1)
[ "${w%% *}" -gt 0 ] || { echo "STACK FAIL: nothing read from $1"; exit 1; }; b=$(awk '{print $1}' <<< "$p"); [ "${w%% *}" -le $F ] && [ "${b:-99999}" -le $P ] && r=PASS || r=FAIL; echo "STACK $r $(basename "$1"): largest frame $w; deepest path $p"; [ $r = PASS ]
