#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT
# ppie/pick.sh: rows chosen in portions of PICK (512) pools against one choice from all, 1,700 pools with many ties; then planted faults that must fail. SIMDIR=scratch, no DSP.
W=$(cd "$(dirname "$0")/../.." && pwd); cd $W; export S=${SIMDIR:?} QEMU_LD_PREFIX=$FEX_MNT T=$W/sim-test/ppie; mkdir -p $S; D=$W/candidate/engine SDK=$HEXAGON_SDK_ROOT; export X=$D/sc2/sc3_session_dsp B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
/usr/bin/python3 -B sim-test/moeq/sync_dma.py $D/dsp $S || exit 6
export I="-I$S -I$D/sc2 -I$X -I$D/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef" F="-mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -fno-lto -G0 -mllvm -enable-xqf-gen=true -O2 -fPIC -w ${JUNK:+-DJUNK=$JUNK} -ffunction-sections" L="-DSC3_PP_BATCH=1 -DSC3_TWO_TOK=1 -DSC3_ALL_FORMATS=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_FA=1 -DSC3_QWEN4_FA_OPT=1 -DSC3_QWEN4_QSA=1 -DSC3_QWEN4_QSA_HVX=1 -DSC3_QWEN4_QSA_OPT=1 -DSC3_QWEN4_QSA_ATTN=1 -DSC3_QWEN4_LEAN_CACHE=1 -DSC3_QWEN4_PLE=1 -DSC3_QWEN4_QSA_BLOCKS=1 -DSC3_PPE_PICK_POOLS=${PICK:-512}u ${EIGHT:+-DSC3_QWEN4_QSA_Q8=1}" EIGHT # EIGHT=1: 8-bit keys first
# Compiled once, side by side: the blocks, the three mains, and the three sources as they are (a case uses these
# for every source its fault leaves alone). The pristine copies sit in a folder of their own, so that their
# includes are found as for a case's copies.
O=$S/same; mkdir -p $O; rm -f $S/blk.o $S/main[012].o $O/*.o; cp $X/sc3_pp_ie.c $O/ie.c; cp $X/sc3_qwen4_indexer_hvx.c $O/idx.c; cp $X/sc3_qsa_q8.c $O/q8.c
p=(); ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $X/sc3_qsa_blocks.c -o $S/blk.o & p+=($!)
for w in 0 1 2; do ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -mhmx -G0 -O2 -w ${JUNK:+-DJUNK=$JUNK} $L $I -DWHERE=$w -c $T/pick.c -o $S/main$w.o & p+=($!); done
for u in ie idx q8; do ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $O/$u.c -o $O/$u.o > $O/$u.log 2>&1 & done
for x in "${p[@]}"; do wait $x || exit 7; done
wait
one() { IFS=: read -r n w <<< "$1"; set -- $n; w=${w:-0}; O=$S/$1$w; mkdir -p $O; cp $X/sc3_pp_ie.c $O/ie.c; cp $X/sc3_qwen4_indexer_hvx.c $O/idx.c; cp $X/sc3_qsa_q8.c $O/q8.c
  case $1 in good) ;; carry) sed -i 's/ best\[k\] = mine\[at\[k\]\];/;/; s/if (more) memcpy(best, keep, (size_t)got \* 4u);//' $O/ie.c;; map) sed -i 's/(i) < had ? map\[i\] : (i) - had + base/(i) + base/' $O/q8.c;; base) sed -i 's/at\[k\] - had + o->base/at[k] - had/' $O/ie.c;; ties) sed -i '/^uint32_t sc3_qsa_pp_best/,/^}/s/if (!ties) continue; ties--;/if (n - p > 400u) continue;/' $O/idx.c; sed -i 's/(c == b \&\& !ties)) continue; if (c == b) ties--; }$/(c == b \&\& (!ties || k < 40u))) continue; if (c == b) ties--; }/' $O/q8.c;; future) sed -i 's/const uint32_t np = (o->pos + t + 1u) \/ 4u;/const uint32_t np = (o->pos + t + 1u) \/ 4u + 1u;/' $O/ie.c;; esac
  [ $1 = good ] || ! { cmp -s $O/ie.c $X/sc3_pp_ie.c && cmp -s $O/idx.c $X/sc3_qwen4_indexer_hvx.c && cmp -s $O/q8.c $X/sc3_qsa_q8.c; } || { echo "$1 not planted"; return; }
  obj() { if cmp -s $O/$1.c $S/same/$1.c; then cp $S/same/$1.o $O/$1.o || { cat $S/same/$1.log; return 1; }; else ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $I -c $O/$1.c -o $O/$1.o; fi; }
  { rm -f $O/ie.o $O/idx.o $O/q8.o; obj ie && obj idx && obj q8 && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads -Wl,--gc-sections -Wl,--unresolved-symbols=ignore-all $S/main$w.o $O/ie.o $O/idx.o $O/q8.o $S/blk.o -lhexagon -lm -o $O/t.elf; } > $O/build.log 2>&1 || { echo "$1 build failed: $(grep -m2 -E 'error|undefined' $O/build.log | cut -c1-240)"; return; }
  timeout ${LIMIT:-100} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $O/t.elf > $O/out.log 2>&1; echo "$1:$w $(grep -E 'FAIL|PASS|cycles' $O/out.log | tail -n 5 | tr '\n' ';' | cut -c1-260)"; rm -f $O/t.elf; }
export -f one; printf '%s\n' ${CASES:-good good:1 good:2 carry base ties future} | xargs -P ${JOBS:-3} -I{} bash -c 'one {}'
