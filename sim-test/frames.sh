#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# frames.sh FILE.c [DEFINES...]: stack frames of the largest functions of one DSP source, seconds instead of a whole build
H=$(cd "$(dirname "$0")/.." && pwd); W=$H/candidate/engine; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1); f=$1; shift
/usr/bin/FEX $SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang -I$W/sc2 -I$W/sc2/sc3_session_dsp -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef -mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -G0 -mllvm -enable-xqf-gen=true -O2 -fPIC -w -DSC3_QWEN4_QUASAR=1 -DSC3_ALL_FORMATS=1 "$@" -S -o - $f | awk '/^[a-zA-Z_0-9]+:/{n=$1} /allocframe\(/{match($0,/#[0-9]+/); print substr($0,RSTART+1,RLENGTH-1), n} /r29 = add\(r29,#+-[0-9]+/{match($0,/-[0-9]+/); print substr($0,RSTART+1,RLENGTH-1), n}' | sort -rn | head -${TOP:-8}
