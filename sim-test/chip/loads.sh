#!/bin/bash
# loads.sh LIBRARY V81-LIBRARY: a function that the NPU does not have stops the library from loading there, and no build step says so. Compares what both ask for.
. "$(dirname "$0")/env.sh"; u() { $X86 $B/hexagon-llvm-readelf --dyn-syms "$1" 2>/dev/null | awk '$7=="UND" && $8{print $8}' | sort; }
a=$(u "$1"); r=$(u "$2"); [ "$(wc -l <<< "$r")" -gt 20 ] && [ "$(wc -l <<< "$a")" -gt 20 ] || { echo "LOADS FAIL: nothing read"; exit 1; }
x=$(comm -23 <(echo "$a") <(echo "$r") | tr '\n' ' '); [ -z "$x" ] && echo "LOADS PASS $(basename "$1")" || { echo "LOADS FAIL $(basename "$1"): not on the NPU: $x"; exit 1; }
