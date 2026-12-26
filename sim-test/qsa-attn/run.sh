#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# qsa-attn/run.sh: simulator check of attention over selected rows. SIMDIR=scratch; FAULT=values|block|dense|near|rule for a run that must fail; REF=the source the dense reference is built from (default: this one, without the switch)
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; S=${SIMDIR:?}; mkdir -p $S; P=$W/sc2/sc3_session_dsp; cd $S
export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin
F="-DSC3_QWEN4_FA=1 -DSC3_QWEN4_FA_OPT=1 -mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -G0 -O2 -fPIC -mllvm -enable-xqf-gen=true -Wall -Wno-unused"
rm -rf src && mkdir src && cp $P/sc3_qwen4_fa_opt.c $P/sc3_qwen4_qsa_attn.h src/
case ${FAULT:-none} in
  none) ;;
  values) sed -i 's/row_sf(vb + (size_t)(r ? r\[t\] : t) \* ROW, v);/row_sf(vb + t * ROW, v);/' src/sc3_qwen4_fa_opt.c;;
  block) sed -i 's/r = sel + b \* BLK;/r = sel + b;/' src/sc3_qwen4_fa_opt.c;;
  dense) sed -i 's/row_sf(kb + (size_t)(r ? r\[t\] : t) \* ROW, k);/row_sf(kb + t * ROW, k);/' src/sc3_qwen4_fa_opt.c;;
  near) sed -i 's/r\[n - 1u\] - r\[0\] == n - 1u/r[n - 1u] - r[0] <= 400u/' src/sc3_qwen4_fa_opt.c;;
  rule) sed -i 's/return pos + 1u > SC3_QSA_MAX_SEL ? -65 : 0;/return 0;/' src/sc3_qwen4_qsa_attn.h;;
  *) echo "unknown FAULT"; exit 2;;
esac
if [ "${FAULT:-none}" != none ]; then cmp -s src/sc3_qwen4_fa_opt.c $P/sc3_qwen4_fa_opt.c && cmp -s src/sc3_qwen4_qsa_attn.h $P/sc3_qwen4_qsa_attn.h && { echo "FAULT=$FAULT changed nothing"; exit 2; }; fi
sed -i "s|\"../sc3_session_layout.h\"|\"$W/sc2/sc3_session_layout.h\"|" src/sc3_qwen4_qsa_attn.h
I="-I$S/src -I$P -I$W/sc2 -I$W/dsp -I$SDK/incs -I$SDK/incs/stddef"
${X86-/usr/bin/FEX} $B/hexagon-clang $F -DSC3_QWEN4_QSA_ATTN=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QSA=1 -Wno-format $I -c src/sc3_qwen4_fa_opt.c -o new.o || exit 6
${X86-/usr/bin/FEX} $B/hexagon-clang $F -Dsc3_fa_opt_decode_worker=old_decode -Dsc3_fa_opt_append=old_append $I -c ${REF:-$P/sc3_qwen4_fa_opt.c} -o old.o || exit 6
${X86-/usr/bin/FEX} $B/hexagon-clang $F $I -c $W/dsp/elem_hvx.c -o elem.o || exit 6
${X86-/usr/bin/FEX} $B/hexagon-clang $F -DSC3_QWEN4_QSA_ATTN=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QSA=1 -Wno-format $I -c $H/attn_main.c -o main.o || exit 6
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -G0 -Wl,--no-threads main.o new.o old.o elem.o -lhexagon -lm -o attn.elf || exit 7
one() { local t=$SECONDS; timeout ${LIMIT:-600} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval attn.elf -- $1 > part$1.out 2>&1; local rc=$?; echo "== part $1 rc=$rc $((SECONDS - t)) s"; grep -E 'rows|rule|FAIL|PASS|xcept|rror' part$1.out; return $rc; }
export -f one; export B; printf '%s\n' ${PARTS:-0 1 2 3 4 5 6} | xargs -P ${JOBS:-5} -I{} bash -c 'one {}'; rc=$?
$B/hexagon-llvm-objdump -d --mattr=+hvxv81,+hvx-length128b new.o > new.dis; /usr/bin/python3 -B $H/../spill.py new.dis
echo "run rc=$rc"; exit $rc
