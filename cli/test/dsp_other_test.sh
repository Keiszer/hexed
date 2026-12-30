#!/bin/bash
# dsp_other_test.sh OUT: which program of a package runs on which NPU (dsp_engine_other in cli/dsp_chip.h), with a stand-in for the driver's answer (HEXED_TEST_DSP). HEADER=folder: with the dsp_chip.h in it; the one before 2026-12-27 07:21 must FAIL
set -uo pipefail; O=$1; mkdir -p "$O"; O=$(realpath "$O"); cd "$(dirname "$0")/../.."; I=${HEXAGON_SDK_ROOT:?}/incs; bad=0; P=$O/p; rm -rf "$O/p"; mkdir -p $P/v79
printf '%s\n' '#include "remote.h"' '#include "dsp_chip.h"' 'int main(int c, char **v) { if (c > 1 && !strcmp(v[1], "--check")) dsp_engine_named(c, v, 0); else if (c > 1 && !strcmp(v[1], "--repack")) dsp_engine_named(c, v, 1); else dsp_engine_other(c, v); puts(NAME); return 0; }' > $O/t.c
for n in main v79; do d=$P/hexed-engine; [ $n = v79 ] && d=$P/v79/hexed-engine; gcc -O1 -w -DNAME="\"$n\"" -I${HEADER:-cli} -I$I -I$I/stddef -o $d $O/t.c || exit 2; done
ask() { local want=$1 dsp=$2; shift 2; got=$(HEXED_TEST_DSP=$dsp timeout 10 $P/hexed-engine "$@"); [ "$got" = "$want" ] && echo "ok   $dsp $* [$(cd $P; ls -d *.so 2>/dev/null | paste -sd' ')]: $got" || { echo "FAIL $dsp $* [$(cd $P; ls -d *.so | paste -sd' ')]: $got, not $want"; bad=1; }; }
touch $P/libsc3session-v81.so $P/v79/libsc3session-v79.so; ask main 81:8:8; ask v79 79:6:8; ask main 79:6:8 --engine x.so; ask main 75:6:8
touch $P/libsc3session-v79.so; ask v79 79:6:8; ask main 81:8:8 # left over from an older package
mv $P/v79/hexed-engine $O/v79-engine; ask main 79:6:8 # a package with one program
# every safe connection taken: the NPU must not be asked (an Odin went down, 2026-12-27). Made-up folders: eight protected connections, then one without; cdsprpcd 1, FSR 4 3, and programs with one each
L=$(mktemp -d "$O/links.XXXXXX"); for i in 1 2 3 4 5 6 7 8 12; do d="$L/bus/32300000.remoteproc:glink-edge:fastrpc:compute-cb@$i"; mkdir -p "$d"; ln -s x "$d/driver"; [ $i = 12 ] || ln -s x "$d/iommu_group"; done
mkdir -p "$L"/proc/{11,12}; echo cdsprpcd > "$L/proc/11/comm"; echo fsr4npud > "$L/proc/12/comm"; prog() { mkdir -p "$L/proc/$1/fd"; echo other > "$L/proc/$1/comm"; ln -s /dev/fastrpc-cdsp "$L/proc/$1/fd/7"; }; cp $P/hexed-engine $P/v79/
full() { got=$(env -u HEXED_TEST_DSP HEXED_TEST_LINKS_ROOT="$L/bus" HEXED_TEST_LINKS_PROC="$L/proc" timeout 10 $P/hexed-engine --npu 2>&1); rc=$?; case "$rc $got" in $2) echo "ok   $1";; *) echo "FAIL $1: rc=$rc $got"; bad=1;; esac; }
# what only plans or writes a file goes by the machine's name and asks no NPU: with every connection taken, too
tree() { local want=$1 names=$2; shift 2; printf '%b' "$names" > "$O/tree"; got=$(env -u HEXED_TEST_DSP HEXED_TEST_TREE="$O/tree" HEXED_TEST_LINKS_ROOT="$L/bus" HEXED_TEST_LINKS_PROC="$L/proc" timeout 10 $P/hexed-engine "$@" 2>&1); case $got in $want) echo "ok   tree $names $*: ${got:0:40}";; *) echo "FAIL tree $names $*: $got, not $want"; bad=1;; esac; }
cp $O/v79-engine $P/v79/hexed-engine; for a in --check --repack; do ask v79 79:6:8 $a; ask main 81:8:8 $a; ask main 75:6:8 $a; ask main 79:6:8 $a --engine x.so; done
for i in 21 22 23 24; do prog $i; done; for a in --check --repack; do tree v79 'ayn,odin3portal\0qcom,cq8725s\0qcom,sm8750\0' $a; tree main 'vendor,laptop\0qcom,glymur\0' $a; done
tree main 'x,qcom,sm8750-like\0qcom,sm87501\0' --check; tree main '' --check; tree 'hexed: every safe connection*' 'other,board\0' --repack # unnamed: a question goes on, a file is not made by guessing
rm -r "$L"/proc/2[1-4]; cp $P/hexed-engine $P/v79/
for i in 21 22 23; do prog $i; done; full "seven of eight taken: goes on" "0 main"; prog 24; full "all eight taken: refused" "1 hexed: every safe connection*"
[ $bad = 0 ] && echo "DSP OTHER PASS" || { echo "DSP OTHER FAIL"; exit 1; }
