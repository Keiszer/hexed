#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/hexed-env.sh"; need GGML_SRC HEXED_LLAMA_ROOT
# mock-check.sh BIN OUT: quasar_gen on the stand-in with 4 + 4 real layers against the exact reference, then generation, sampling and failures
Q=$1; O=$2; mkdir -p $O; cd "$(dirname "$0")/../../.."; T=$HEXED_LLAMA_ROOT; GG=$GGML_SRC; L=$PWD
M=${MODEL:-$T/models/quasar-swift-iq3xxs/Swift-Qwen4-35B-A3B-QUASAR-IQ3_XXS-00001-of-00002.gguf}; TB=$T/models/unbound-engram/Qwen4-35B-A3B-Unbound-engram-BF16.gguf; PK="--pack quasar-data"; [ -z "$LIVE" ] || PK="--load-threads 4"; export QUASAR_GEN_TEST_PACKS="b0-3 0 3 b36-39 36 39" MOCK_CACHE=1500000000 OMP_NUM_THREADS=3 MOCK_LOCK=$O/lock
IDS=$($Q --model $M --tokenize --prompt "${PROMPT:-The capital of France is Paris.<|endoftext|>Water boils at}"); N=$(tr , '\n' <<< $IDS | wc -l); echo "prompt $IDS ($N tokens)"
r() { gcc -O3 -march=native -fopenmp -w -I $GG/include -I $GG/src -I $L/candidate/engine/sc2 -o $O/$1 ref/$1.c $L/candidate/engine/sc2/{sc3_repack,sc2_loader}.c $L/m2/ggml_stubs.c $GG/src/ggml-quants.c -lm -lpthread; }
r quasar_ref & r head_ref & wait
/usr/bin/python3 -B cli/quasar/test/ple_emb.py $TB $IDS $O/emb.bin || exit 1
# the exact result jumps where an expert or a rounding step is tied, so three more references start 1e-7 away
ref() { NUDGE=$1 IDS=$IDS $O/quasar_ref $M 0 4 $N $O/r1.$1 $O/emb.bin && NUDGE=0 START=$O/r1.$1 $O/quasar_ref $M 36 4 $N $O/r2.$1 && $O/head_ref $M $O/r2.$1 $O/h.$1; }
for x in 0 1 2 3; do ref $x > $O/ref$x.log 2>&1 & (( x % 2 )) && { wait || exit 1; }; done; wait
g() { timeout 200 $Q --model $M --table $TB $PK --engine $Q "$@"; }
rm -f $O/s.bin $O/s2.bin; g --prompt-ids $IDS --scores $O/s.bin --log $O/log; echo "scores rc=$?"
g --prompt-ids $IDS --gen-tokens 5 --ignore-eos --show-ids > $O/g.txt 2> $O/g.err; echo "generate rc=$?"; tail -1 $O/g.err; G=$(sed -n 's/^ids=//p' $O/g.err)
g --prompt-ids $IDS,$G --scores $O/s2.bin --quiet; echo "replay rc=$?"
/usr/bin/python3 -B - $O $N $G <<'P'
import sys,array,math
o,n,g=sys.argv[1],int(sys.argv[2]),[int(x) for x in sys.argv[3].split(',')]; V=248320; bad=0
def rd(p,at,k): f=open(p,'rb'); f.seek(at); a=array.array('f'); a.frombytes(f.read(4*k)); assert len(a)==k; return a
w=0; top=0; near=0
for t in range(n):
    a=rd(o+'/s.bin',16+4*n+4*V*t,V); R=[rd(o+'/h.%d'%k,16+4*t*(V+2048)+8192,V) for k in (0,1,2,3)]; E=[math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/sum(y*y for y in b)) for b in R]; e=min(E); near+=E[0]>1e-5; w=max(w,e); b=R[E.index(e)]; top+=a.index(max(a))==b.index(max(b))
print('SCORES %d tokens against the exact reference: worst %.1e, top token %d/%d (%d tokens follow the reference started 1e-7 away)'%(n,w,top,n,near)); bad+=w>1e-5 or top<n
m=n+len(g); same=all(rd(o+'/s.bin',16+4*n,V*n)==rd(o+'/s2.bin',16+4*m,V*n) for _ in (0,)); print('REPLAY prompt part identical:',same); bad+=not same
pick=[]
for i in range(len(g)): a=rd(o+'/s2.bin',16+4*m+4*V*(n-1+i),V); pick.append(a.index(max(a)))
print('GENERATED',g,'likeliest in the replay',pick); bad+=pick!=g
print('MOCK CHECK','FAIL' if bad else 'PASS'); sys.exit(bad>0)
P
