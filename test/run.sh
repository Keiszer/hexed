#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT GGML_SRC HEXED_REF_HEADERS HEXED_REF_TREE HEXED_REF_TREE_688
# run.sh SCRATCH REAL.gguf IQ4NL_GLOB : pairs table, then every fast and compact kernel in it, plus real weights. 4 at a time; test/results.txt
set -uo pipefail; cd "$(dirname "$0")"; export T=$1 R=$2; NL=$(ls $3 | head -1); export NL; mkdir -p "$T"
/usr/bin/python3 -B kern_pairs.py > "$T/pairs" || { grep STALE "$T/pairs"; exit 1; }
G=$GGML_SRC; SDK=$HEXAGON_SDK_ROOT
ref() { gcc -O2 -w -I $G/include -I $G/src -I $HEXED_REF_HEADERS -I $SDK/incs -I $SDK/incs/stddef -I $1/m2 -o "$T/$2" $1/m2/host_main.c $1/m2/ggml_stubs.c $G/src/ggml-quants.c ref_dump.c -lpthread -lm; }
ref $HEXED_REF_TREE ref & ref $HEXED_REF_TREE_688 ref688 & wait; [ -x "$T/ref" ] && [ -x "$T/ref688" ] || { echo "no reference packers"; exit 1; }
A="sparse/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf sparse/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00002-of-00002.gguf"; export A
blob() { local d=$T/b$2 h=$T/ref; [ $2 = 688 ] && h=$T/ref688; rm -rf "$d"; mkdir -p "$d"; # the kernel test program's own packing is the reference
  ( flock 9; cd "$d" && DUMP=$d/dump "$h" x.so $2 512 2048 1 8 0 > log 2>&1; cp /tmp/m2-synth-512-2048.gguf "$d/s.gguf" ) 9>"$T/lock"
  /usr/bin/python3 -B wrap_synth.py "$d/s.gguf" "$d/ok.gguf" $3 && ./sc3_quasar $1 blob "$d/ok.gguf" $2 "$d/dump" && ./sc3_quasar $1 check $4 "$d/ok.gguf"; }; export -f blob
{ for v in "" --compact; do echo "./sc3_quasar $v plan $A"; done
  for t in 0 8 11 12 13 14 18 21 22 23 30; do echo "./sc3_quasar check $t $R"; done; echo "./sc3_quasar check 20 $NL"
  sed -nE 's/^ *\{([0-9]+), "([^"]+)", ([0-9]+), ([0-9]+),.*/\1 \2 \3 \4/p' ../candidate/engine/sc2/sc3_kern_pairs.h | while read -r ty n f c; do
    case $f in 761|762) continue;; esac # only the engine has these two: the check of real weights above covers them
    [ $f = 510 ] || echo "blob '' $f $n $ty"; [ $c = $f ] || echo "blob --compact $c $n $ty"; done
  echo "./sc3_quasar --with 22:757 check 22 $R"; echo "blob '--with 22:757' 757 IQ2_S 22"; echo "blob '--with 17:758' 758 IQ2_XS 17"
  for m in 18:748 18:750 21:649 21:751; do echo "./sc3_quasar --with $m check ${m%:*} $R"; done # --with: layouts that are in no pair
  echo "blob '--with 18:748' 748 IQ3_XXS 18"; echo "blob '--with 18:750' 750 IQ3_XXS 18"; echo "blob '--with 21:649' 649 IQ3_S 21"; echo "blob '--with 21:751' 751 IQ3_S 21"
} > "$T/list"; rm -f "$T"/rc* "$T"/o[0-9]*; k=0; while read -r l; do k=$((k+1)); printf '%s\0%s\0' $k "$l"; done < "$T/list" | xargs -0 -P4 -n2 bash -c 'bash -c "$1" > $T/o$0 2>&1; echo $? > $T/rc$0'
i=$(wc -l < "$T/list"); [ "$i" -gt 0 ] || { echo "no checks"; exit 2; }
cp "$T/pairs" results.txt; bad=0; for ((k=1;k<=i;k++)); do cat "$T/o$k" >> results.txt; [ "$(cat "$T/rc$k" 2>&1)" = 0 ] || { echo "FAILED: $(sed -n ${k}p "$T/list")" | tee -a results.txt; bad=$((bad+1)); }; done
echo "$i checks, $bad failed" | tee -a results.txt; exit $((bad!=0))
