#!/bin/bash
# mem_table.sh OUT MODEL COMPACT(0|1) [DSP]: the tables of docs/memory.md for a model; reads its header and the F32 matrices only. OUT: a folder for the program
set -euo pipefail; O=$1; mkdir -p "$O"; O=$(realpath "$O"); M=$(realpath "$2"); cd "$(dirname "$0")/../../.."; H=candidate/engine/sc2
[ "$O/mem_load.o" -nt $H/sc3_kern_pairs.h ] || UNIT=sc3_quasar_load KEEP="sc3_ql_*" bash $H/build_fmt_host.sh "$O/mem_load.o" -DSC3_ALL_FORMATS=1
gcc -O2 -w -I$H -Icli/quasar -o "$O/mem_table" cli/quasar/test/mem_table.c "$O/mem_load.o" $H/sc3_repack.c $H/sc2_loader.c -lm -lpthread
"$O/mem_table" "$M" "$3" "${4:-81}"
