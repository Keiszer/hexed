#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# idx/run.sh: simulator check of the indexer with direct transfers. SIMDIR=scratch; IDX=changed copy of the source for a planted fault
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../candidate/engine; S=${SIMDIR:?}; mkdir -p $S; P=$W/sc2/sc3_session_dsp; cd $S
export QEMU_LD_PREFIX=$FEX_MNT; SDK=$HEXAGON_SDK_ROOT; B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
/usr/bin/python3 -B $H/../moeq/sync_dma.py $W/dsp $S || exit 6
I="-I$S -DSC3_QWEN4_FA=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_QSA=1 -DSC3_QWEN4_QSA_HVX=1 -DSC3_QWEN4_QSA_OPT=1 -I$P -I$W/sc2 -I$W/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef"
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -mllvm -enable-xqf-gen=true -O2 -fPIC -fno-lto -Wall -Wno-unused $I -c ${IDX:-$P/sc3_qwen4_indexer_hvx.c} -o idx.o || exit 7
{ echo '#undef SC3_QWEN4_QSA_OPT'; for x in begin:hvx_begin proj:hvx_proj_worker commit:hvx_commit score:hvx_score_worker finish:hvx_finish; do echo "#define sc3_qsa_${x#*:} old_${x%:*}"; done; echo "#include \"$P/sc3_qwen4_indexer_hvx.c\""; echo 'uint16_t old_f16(float x) { return qsa_f32_to_f16_rne(x); } float old_f32(uint16_t h) { return qsa_f16_to_f32(h); }'; } > old.c
${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -mllvm -enable-xqf-gen=true -O2 -fPIC -fno-lto -w $I -DSC3_QSA_OLD_LAYOUT=1 -c old.c -o old.o || exit 7
${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O2 -w $I -c $H/idx_main.c -o main.o && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -G0 -w -Wl,--no-threads main.o idx.o old.o -lhexagon -lm -o idx.elf || exit 8
one() { local p=$1 t=$SECONDS; timeout ${LIMIT:-150} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval idx.elf -- $p > part$p.out 2>&1; echo "part $p rc=$? $((SECONDS - t)) s $(grep -E 'FAIL|PASS|cycles at|xcept|rror' part$p.out | tr '\n' ';')"; }
export -f one; export B; printf '%s\n' ${PARTS:-32 4 64 16 1 2 8 128} | xargs -P ${JOBS:-6} -I{} bash -c 'one {}'
$B/hexagon-llvm-objdump -d --mattr=+hvxv81,+hvx-length128b idx.o > idx.dis; /usr/bin/python3 -B $H/../spill.py idx.dis
