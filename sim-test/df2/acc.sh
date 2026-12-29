#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need HEXED_LLAMA_ROOT
# df2/acc.sh NAME FEATURES [VARIABLE=VALUE ...]: acceptance of the drafter over the six texts of FEATURES, a process of one core each (first core: B, default 6). Processor only. SIMDIR: scratch.
# The rule for a variant: at most 1 % fewer tokens a step with 4 drafted than without variables, and at most 0.5 points at the first proposal.
H=$(cd "$(dirname "$0")" && pwd); S=${SIMDIR:?}; mkdir -p $S; cd $S; n=$1; f=$2; shift 2; T=$HEXED_LLAMA_ROOT; L=$T/llama-b12977-dflash2tap-opt-promoteA1/lib
G=${MODEL:-$T/models/quasar-swift-iq3s/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf}
[ ref -nt $H/ref.cpp ] || g++ -O3 -march=native -ffast-math -ftrapping-math -fopenmp -w -I$T/src-b12977/ggml/include -o ref $H/ref.cpp -L$L -lggml-cpu -lggml-base -lggml -Wl,-rpath,$L || exit 8
for i in 0 1 2 3 4 5; do env "$@" ${DX:+XD=$n.x$i} TEXT=$i OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive taskset -c $((${B:-6} + i)) nice -n 5 ./ref ${DRAFTER:-$HOME/Downloads/swift_dflash2.safetensors} "$G" $f 1 ${STEP:-1} 2>/dev/null | grep '^text' > $n.r$i & done; wait
cut -d'|' -f1,3 $n.r?; python3 -I -c '
import sys,re
c=[0]*8; s=[0]*4
for i in range(6):
    m=re.search(r"counts ([\d ]+?) steps ([\d ]+)",open("%s.r%d"%(sys.argv[1],i)).read()); c=[x+int(y) for x,y in zip(c,m[1].split())]; s=[x+int(y) for x,y in zip(s,m[2].split())]
print(sys.argv[1],c[0],"places:"," ".join("%.1f"%(100*x/c[0]) for x in c[1:]),"%; tokens a step with 7: {:.3f}, with 4: {:.3f}".format(s[1]/max(s[0],1),s[3]/max(s[2],1)))' $n
