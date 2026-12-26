#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# speed.sh DIR NAME=SOURCE CASE ...: cycles of attention over a list (speed.c) for versions of sc3_qwen4_fa_opt.c, one simulator per case. DIR holds rows.bin.
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; P=$W/sc2/sc3_session_dsp; cd "${1:?}" || exit 2; shift; export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; export B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin
F="-DSC3_QWEN4_FA=1 -DSC3_QWEN4_FA_OPT=1 -mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -G0 -O2 -fPIC -mllvm -enable-xqf-gen=true -w -I$P -I$W/sc2 -I$W/dsp -I$SDK/incs -I$SDK/incs/stddef"
${X86-/usr/bin/FEX} $B/hexagon-clang $F -Dsc3_fa_opt_decode_worker=old_decode -Dsc3_fa_opt_append=old_append -c $P/sc3_qwen4_fa_opt.c -o old.o && ${X86-/usr/bin/FEX} $B/hexagon-clang $F -c $W/dsp/elem_hvx.c -o elem.o && ${X86-/usr/bin/FEX} $B/hexagon-clang $F -c $H/speed.c -o main.o || exit 6
L=(); SEEN=" "
while [ $# -gt 1 ]; do n=${1%%=*}; s=${1#*=}
  if [[ $SEEN != *" $n "* ]]; then SEEN+="$n "
    ${X86-/usr/bin/FEX} $B/hexagon-clang $F -DSC3_QWEN4_QSA_ATTN=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QSA=1 -Dsc3_fa_opt_decode_worker=new_decode -Dsc3_fa_opt_append=new_append -c $s -o $n.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -G0 -Wl,--no-threads main.o $n.o old.o elem.o -lhexagon -lm -o $n.elf || exit 7; fi
  L+=("$n $2"); shift 2; done
one() { mkdir -p t-$1-$2 && cp rows.bin t-$1-$2/ && cd t-$1-$2 && timeout 500 nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --timing --simulated_returnval ../$1.elf -- $2 > out 2>&1; echo "$1 rc=$? $(grep CYC out)"; }; export -f one
printf '%s\n' "${L[@]}" | xargs -P 6 -L1 bash -c 'one $0 $1' | sort; grep -h 'blocks in a row' t-*/out | head -1
