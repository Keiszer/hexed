#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/hexed-env.sh"; need HEXED_LLAMA_ROOT
# pairs-check.sh BIN OUT: QUASAR_PAIRS on the CPU stand-in, 4 + 4 real layers (BIN from TWO_TOK=1 mock-build.sh). Scores and generated tokens must equal
# one token at a time, and planted faults must show. One run after the other: each needs about 5 GB of memory.
set -uo pipefail; Q=$1; O=$2; mkdir -p $O; T=$HEXED_LLAMA_ROOT
M=${MODEL:-$T/models/quasar-swift-iq3s/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf}; TB=$T/models/unbound-engram/Qwen4-35B-A3B-Unbound-engram-BF16.gguf
export QUASAR_GEN_TEST_PACKS="b0-3 0 3 b36-39 36 39" MOCK_CACHE=1500000000 OMP_NUM_THREADS=${THREADS:-3} MOCK_LOCK=$O/lock; IDS=${IDS:-785,6722,315,9625,374,12095,13}; bad=0
g() { local n=$1 p=$2 b=$3; shift 3; rm -f $O/$n.bin; env ${p:+QUASAR_PAIRS=$p} MOCK_BUG=$b timeout ${LIMIT:-280} $Q --model $M --table $TB --load-threads 4 --engine $Q --prompt-ids $IDS --quiet --ssd-awake off "$@" > $O/$n.txt 2> $O/$n.err; echo "$n rc=$?" | tee $O/$n.rc; }
ok() { if "${@:2}"; then echo "ok: $1"; else echo "FAIL: $1"; bad=1; fi; }
same() { cmp -s $O/one.bin $O/$1.bin; }; differs() { [ -s $O/$1.bin ] && [ $(stat -c %s $O/$1.bin) = $(stat -c %s $O/one.bin) ] && ! same $1; }; clean() { grep -q 'rc=0$' $O/$1.rc; }
for c in ${CASES:-one pairs odd gen-one gen-pairs result position}; do case $c in
    one) g one '' 0 --scores $O/one.bin; ok "one token at a time" clean one;;
    pairs) g pairs 1 0 --scores $O/pairs.bin; ok "pairs from the first token equal it" same pairs; ok "clean end" clean pairs;;
    odd) g odd 2 0 --scores $O/odd.bin; ok "pairs from the second token equal it" same odd; ok "clean end" clean odd;;
    gen-one) g gen-one '' 0 --gen-tokens 3 --ignore-eos --show-ids;;
    gen-pairs) for p in 1 2; do g gen-$p $p 0 --gen-tokens 3 --ignore-eos --show-ids; ok "generated tokens equal after pairs ($p)" cmp $O/gen-one.err $O/gen-$p.err; done;;
    result) g result 1 52 --scores $O/result.bin; ok "a wrong second residual is caught" differs result;;
    position) g position 1 53 --scores $O/position.bin; ok "a second token at the first one's position is caught" differs position;;
esac; done
[ $bad = 0 ] && echo "PAIRS CHECK PASS" || echo "PAIRS CHECK FAIL"; exit $bad
