#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# build.sh OUT DSPBUILD: kbench-fake, the real kbench.c and kb_impl.c on the fake DSP
set -euo pipefail; H=$(cd "$(dirname "$0")" && pwd); I=$HEXAGON_SDK_ROOT/incs; F=(-O1 -g -w -DSC3_ALL_FORMATS=1 -I "$H" -I "$2" -I "$H/../../candidate/engine/sc2/sc3_session_dsp" -I $I -I $I/stddef)
gcc "${F[@]}" -Dkb_iface_open=impl_open -Dkb_iface_close=impl_close -c "$H/../kb_impl.c" -o "$1/fi.o"; gcc "${F[@]}" "$H/../kbench.c" "$H/fake.c" "$1/fi.o" -o "$1/kbench-fake" -lpthread -lm
gcc "${F[@]}" -DSC3_TWO_TOK=1 -Dkb_iface_open=impl_open -Dkb_iface_close=impl_close -c "$H/../kb_impl.c" -o "$1/fi2.o"; gcc "${F[@]}" -DSC3_TWO_TOK=1 "$H/../kbench2.c" "$H/fake.c" "$1/fi2.o" -o "$1/kbench2-fake" -lpthread -lm
gcc "${F[@]}" -DSC3_TWO_TOK=1 "$H/../kbench3.c" "$H/fake.c" "$1/fi2.o" -o "$1/kbench3-fake" -lpthread -lm
