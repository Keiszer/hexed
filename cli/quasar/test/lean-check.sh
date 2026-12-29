#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/hexed-env.sh"; need HEXED_LLAMA_ROOT
# lean-check.sh BIN OUT MODEL: the three ways to take less memory (docs/memory.md) change no byte of the scores. BIN: mock-build.sh with HEXED=1 TWO_TOK=1 PP_BATCH=1 S_LEAN=1
# TEST_DEFS="HS_FAULTS=1 HX_FIRST=8u"; MODEL from noise_model.sh with layers 0, 1 and 39. VARIANTS: some of lean share packed all near two join start; REF=file: scores of an earlier reference run with one of the BATCHES
# RESUME=1: what has run already in OUT with this program is not run again. PAUSE=file: ends with 77 before a run while the file exists; GAP=s: so long nothing runs before each
Q=$(realpath "$1")/quasar_gen; O=$2; M=$(realpath "$3"); mkdir -p "$O"; O=$(realpath "$O"); cd "$(dirname "$0")/../../.."; TB=${TABLE:-$HEXED_LLAMA_ROOT/models/unbound-engram/Qwen4-35B-A3B-Unbound-engram-BF16.gguf}; bad=0
export QUASAR_GEN_TEST_PACKS="b0-1 0 1 b39-39 39 39" MOCK_CACHE=${CACHE:-150000000} OMP_NUM_THREADS=${THREADS:-2} MOCK_LOCK=$O/lock QUASAR_SCORES_FROM=16
IDS=785,6722,315,9625,374,12095,13,785,3974,13876,39935,34208,916,279,15678,5562,13,8420,9104,374,6623,311,1191
g() { local n=$1; shift; [ -n "${RESUME:-}" ] && [ "$(cat $O/$n.rc 2>/dev/null)" = 0 ] && [ -s $O/$n.bin ] && [ $O/$n.bin -nt $Q ] && return; sleep ${GAP:-0}; [ -n "${PAUSE:-}" ] && [ -e "$PAUSE" ] && exit 77; rm -f $O/$n.rc $O/$n.bin; env "$@" timeout ${LIMIT:-280} $Q --model $M --table $TB --compact --context 512 --load-threads 2 --engine $Q --prompt-ids $IDS --quiet --ssd-awake off --scores $O/$n.bin --log $O/$n.log > $O/$n.txt 2> $O/$n.err; echo $? > $O/$n.rc; }
eq() { if [ "$(cat $O/$2.rc)" = 0 ] && [ -s $O/$1.bin ] && cmp -s $O/$1.bin $O/$2.bin; then echo "ok   $2 equals $1"; else echo "FAIL $2 (rc $(cat $O/$2.rc)) differs from $1: $(tail -1 $O/$2.err | cut -c1-160)"; bad=1; fi; }
v() { local x=$1 n=$2; [[ " ${VARIANTS:-lean share packed all near two join start} " == *" $x "* ]] || return; g $n-$x "${@:3}"; eq $n $n-$x; }
for b in ${BATCHES:-0 8}; do n=b$b; B="QUASAR_BATCH=$b"
    if [ -n "${REF:-}" ]; then cp $REF $O/$n.bin; else g $n $B QUASAR_S_LEAN=0 QUASAR_SHARE=0 QUASAR_ALIGN=0 QUASAR_ALIGN_WORK=0; [ "$(cat $O/$n.rc)" = 0 ] || { echo "FAIL $n does not run"; tail -n 3 $O/$n.err; exit 1; }; fi
    v lean $n $B QUASAR_SHARE=0; v share $n $B QUASAR_S_LEAN=0 QUASAR_SHARE=1; v packed $n $B QUASAR_S_LEAN=0 QUASAR_SHARE=0 QUASAR_ROWS_PACKED=1; v all $n $B QUASAR_SHARE=1 QUASAR_ROWS_PACKED=1; v near $n $B QUASAR_GEN_TEST_NEAR=1 QUASAR_ROWS_PACKED=1
    # all defaults against the plain reference; areas of weights asked for first and by one process at a time (sc3_heap_2mb.h, QUASAR_ALIGN), which the reference does not; the stand-in's memory does not come from the heap, so none begins on 2 MB here
    v two $n $B; [[ " ${VARIANTS:-two} " != *" two "* ]] || { k=$(cat $O/$n-two.log* | grep -c '^ALIGN 1: 0 of [1-9]'); [ "$k" = 2 ] && echo "ok   $n-two: both processes asked in the new order" || { echo "FAIL $n-two: $k of 2 processes asked in the new order"; bad=1; }; }
    # weights in pieces of 2 MB that the kernel joins (sc3_area_join.h, QUASAR_JOIN); here on this computer's real memory
    v join $n $B QUASAR_JOIN=2000; [[ " ${VARIANTS:-join} " != *" join "* ]] || { k=$(cat $O/$n-join.log* | grep -cE '^JOIN: [1-9][0-9]* of [1-9]'); [ "$k" = 2 ] && echo "ok   $n-join: areas in joined pieces in both processes" || { echo "FAIL $n-join: joined areas in $k of 2 processes"; bad=1; }; }
    # a gentle start (he_start.h) with everything on, and what its trace says
    [[ " ${VARIANTS:-start} " == *" start "* ]] && { [ -n "${RESUME:-}" ] || rm -f $O/$n.trace; [ -s $O/$n-start.bin ] || rm -f $O/$n.trace; }
    v start $n $B QUASAR_START_TRACE=$O/$n.trace QUASAR_START_PAUSE=2 QUASAR_START_REST=1 QUASAR_LOAD_RATE=300 QUASAR_TOUCH_RATE=1000
    [[ " ${VARIANTS:-start} " == *" start "* ]] && { python3 -I cli/quasar/test/start_trace.py $O/$n.trace 2 1 1000 || bad=1; }
done
# equal files say nothing if the scores are all alike, not numbers or the same for every token
L=${BATCHES:-8}; python3 -I -c '
import sys, struct, math
f = open(sys.argv[1], "rb"); _, n, v, _ = struct.unpack("4I", f.read(16)); f.read(4 * n); r = [struct.unpack("%df" % v, f.read(4 * v)) for _ in range(n)]
ok = n > 2 and all(math.isfinite(x) for x in r[0] + r[-1]) and len(set(r[-1])) > v // 4 and sum(a != b for a, b in zip(r[-1], r[-2])) > v // 2
print("ok   the scores differ from token to token" if ok else "FAIL the scores say nothing"); sys.exit(not ok)' $O/b${L##* }.bin 2>&1 || bad=1
echo "LEAN CHECK $([ $bad = 0 ] && echo PASS || echo FAIL)"; exit $bad
