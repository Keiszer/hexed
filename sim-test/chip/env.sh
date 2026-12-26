# env.sh: where the tools are, and the compiler's flags for one DSP version (chip_flags v81|v79|v73)
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT; export QEMU_LD_PREFIX=${QEMU_LD_PREFIX:-$FEX_MNT}; X86=${X86-/usr/bin/FEX}; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin
CHIP_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
chip_flags() { echo "-mcpu=$1 -m$1 -mhvx=$1 -mhmx $([[ $1 == v7[0-9] ]] && echo "-include $CHIP_ROOT/candidate/engine/dsp/sc3_chip_old.h")"; }
xqf() { [[ $1 == v7[0-8] ]] || echo "-mllvm -enable-xqf-gen=true"; } # as in the SDK: before v79 it makes sums inexact
export X86 SDK B CHIP_ROOT; export -f chip_flags xqf
