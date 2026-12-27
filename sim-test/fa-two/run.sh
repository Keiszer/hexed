#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT GGML_SRC
# run.sh: attention and indexer for two tokens against one at a time, in the simulator, with the engine's control code. Case NAME:PART:SPARSE,
# SPARSE 1 = attention over the indexer's rows (SC3_QWEN4_QSA_ATTN). Good cases, then planted faults that must fail. Uses SIMDIR, no DSP.
# Case good:PART:SPARSE:full uses real packed matrices instead of the quick stand-in; it takes many minutes.
# Part 2 and fault list:2:1 go past 2,051 rows and take about 20 minutes.
# The engine's files are compiled once per SPARSE value and shared by the cases; delete SIMDIR after changing them.
W=$(cd "$(dirname "$0")/../.." && pwd); cd $W; export S=${SIMDIR:?} W QEMU_LD_PREFIX=$FEX_MNT; mkdir -p "$S"
all=${CASES:-good:0:0 good:1:0 good:3:0 good:0:1 good:1:1 good:3:1 good:2:1 sees:0:0 key:1:0 rope:1:0 list:2:1}
export T=sim-test/fa-two D=$W/candidate/engine; export X=$D/sc2/sc3_session_dsp SDK=$HEXAGON_SDK_ROOT; export B=$SDK/tools/HEXAGON_Tools/21.0.04/Tools/bin; Q=$(ls -d $SDK/rtos/qurt/computev81*/include/qurt | head -1)
export I="-I$D/sc2 -I$X -I$D/dsp -I$Q -I$Q/.. -I$SDK/incs -I$SDK/incs/stddef" F="-mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -fno-lto -G0 -mllvm -enable-xqf-gen=true -O2 -fPIC -w"
export L="-DSC3_TWO_TOK=1 -DSC3_FA_PAIR=1 -DSC3_ALL_FORMATS=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_HC=1 -DSC3_QWEN4_GDN=1 -DSC3_QWEN4_FA=1 -DSC3_QWEN4_FA_OPT=1 -DSC3_QWEN4_QSA=1 -DSC3_QWEN4_QSA_HVX=1 -DSC3_QWEN4_QSA_OPT=1 -DSC3_QWEN4_LEAN_CACHE=1 -DSC3_QWEN4_MOE=1 -DSC3_QWEN4_CHAIN=1 -DSC3_MULTI_ARENA=1 -DSC3_QWEN4_MIXED=1"
if [[ "$all" == *full* && ! -s $S/o.bin ]]; then G=$GGML_SRC
  gcc -O2 -w -I $G/include -I $G/src -I candidate/engine/sc2 -o $S/ref sim-test/qk/qk_ref.c candidate/engine/sc2/{sc3_repack,sc2_loader}.c m2/ggml_stubs.c $G/src/ggml-quants.c -lm -lpthread || exit 6
  for r in q:752:8192:2048:11 k:701:512:2048:12 v:701:512:2048:13 o:756:2048:4096:14; do IFS=: read -r n m R K s <<< $r; $S/ref $S/$n.bin $m $R $K $s > /dev/null || exit 6; done; fi
part_of() { IFS=: read -r a u <<< "$1"; mkdir -p $S/obj$a; n=$S/obj$a/$(basename $u .c).o; [ -s $n ] && exit 0; s=; [ $a = 1 ] && s=-DSC3_QWEN4_QSA_ATTN=1; ${X86-/usr/bin/FEX} $B/hexagon-clang $F $L $s $I -c $u -o $n.tmp > $n.log 2>&1 && mv $n.tmp $n || { echo "$u: build failed"; grep -m5 error $n.log; exit 1; }; }
[ -z "${KIND:-}" ] || export L="$L -DKIND=$((${KIND% *} + ${KIND#* } * 65536))u" # "K V": the cache in 8 (0), 5 (1) or 4 (2) bits
export -f part_of; for a in $(tr ' ' '\n' <<< "$all" | cut -d: -f3 | sort -u); do for u in $X/{sc3_quasar_kern,sc3_qwen4_fa,sc3_qwen4_fa_opt,sc3_kv_rows,sc3_qwen4_indexer_hvx}.c $D/dsp/{gemv_kernels,elem_hvx}.c; do echo "$a:$u"; done; done | xargs -P 6 -I{} bash -c 'part_of {}' || exit 7
one() { IFS=: read -r t p a big <<< "$1"; O=$S/$t-$p-$a$big; rm -rf $O; mkdir -p $O; [ $a = 1 ] && L="$L -DSC3_QWEN4_QSA_ATTN=1"; [ "$big" = full ] || L="$L -DCHEAP=1"; [ $p = 2 ] && L="$L -DCAP=2064u"; f=; [ $t = good ] || f=$t
  /usr/bin/python3 -B $T/extract.py $O/engine_fa.h $f && ${X86-/usr/bin/FEX} $B/hexagon-clang -mv81 -mhvx -mhvx-length=128B -G0 -O1 -w $L -I$O $I "-DDIR=\"$S\"" -c $T/main.c -o $O/main.o >> $O/build.log 2>&1 && ${X86-/usr/bin/FEX} $B/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhmx -G0 -w -Wl,--no-threads $O/main.o $S/obj$a/*.o -lhexagon -lm -o $O/t.elf >> $O/build.log 2>&1 || { echo "$1: build failed"; grep -m5 -i error $O/build.log; exit 1; }
  timeout ${LIMIT:-3000} nice -n 5 ${X86-/usr/bin/FEX} $B/hexagon-sim --mv81 --simulated_returnval $O/t.elf -- $p > $O/out.log 2>&1; v=$(grep -E '^(PASS|FAIL) part' $O/out.log || echo "no verdict: $(tail -n 1 $O/out.log | cut -c1-120)"); echo "$1 $v | $(grep -E '^(packets|refusals|rows)' $O/out.log | tr '\n' ';') $(grep -m3 '^FAIL ' $O/out.log | tr '\n' ';')"; }
export -f one; printf '%s\n' $all | xargs -P ${JOBS:-6} -I{} bash -c 'one {}' | tee $S/res.txt
[ -n "${CASES:-}" ] || { g=$(grep -cE '^good:[0-9]:[01] PASS' $S/res.txt); f=$(grep -cE '^(sees|key|rope|list):[0-9]:[01] FAIL' $S/res.txt); echo "ATTENTION TWO good $g of 7, planted faults caught $f of 4"; }
