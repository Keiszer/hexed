#!/bin/bash
# loads.sh LIBRARY V81-LIBRARY: for v79 and v73 the functions are looked up in known-v79.txt and known-v73.txt, what the NPUs of a real Snapdragon 8 Elite and X Elite (first generation) have. A function that the NPU does not have stops the library from loading there, and no build step says so. Compares what both ask for.
. "$(dirname "$0")/env.sh"; u() { $X86 $B/hexagon-llvm-readelf --dyn-syms "$1" 2>/dev/null | awk '$7=="UND" && $8{print $8}' | sort; }
a=$(u "$1"); r=$(u "$2"); [ "$(wc -l <<< "$r")" -gt 20 ] && [ "$(wc -l <<< "$a")" -gt 20 ] || { echo "LOADS FAIL: nothing read"; exit 1; }
for v in 79 73; do [[ $1 != *-v$v.so ]] || r=$(grep -v "^#" "$(dirname "$0")/known-v$v.txt" | sort -u); done
python3 -I "$(dirname "$0")/relocs.py" "$1" || exit 1
x=$(comm -23 <(echo "$a") <(echo "$r") | tr '\n' ' '); [ -z "$x" ] && echo "LOADS PASS $(basename "$1")" || { echo "LOADS FAIL $(basename "$1"): not on the NPU: $x"; exit 1; }
