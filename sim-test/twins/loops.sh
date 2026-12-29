#!/bin/bash
# loops.sh ENGINE_BUILD OUT ["-DSC3_X=1 ..."]: loops.py on the sources of a finished v79 build (or any other: SC3_TWINS is added), preprocessed with exactly its switches. A minute, one process
cd "$(dirname "$0")/../.."; . ./hexed-env.sh; need HEXAGON_SDK_ROOT; F=$(ls ${1:?}/dsp/CMakeFiles/sc3session-v*.dir/flags.make); O=${2:?}; mkdir -p $O; rm -f $O/*.i; g() { grep "^$1 " $F | cut -d= -f2-; }
for o in $(dirname $F)/*.c.obj; do n=$(basename $o .c.obj); s=candidate/engine/sc2/sc3_session_dsp/$n.c; [ -e $s ] || continue; ${X86:-/usr/bin/FEX} $(grep -oE '/[^ ]*hexagon-clang' $F | head -1) $(g C_DEFINES) -DSC3_TWINS=1 $3 $(g C_INCLUDES) $(g C_FLAGS) -w -E $s -o $O/$n.i < /dev/null || { echo "$n: not preprocessed"; exit 1; }; done
python3 -I sim-test/twins/loops.py $O/*.i
