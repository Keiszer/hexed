#!/bin/bash
# state-check.sh BIN OUT: --save-state and --load-state on the CPU stand-in, 4 + 4 real layers (BIN from TWO_TOK=1 PP_BATCH=1 TEST_DEFS=HS_FAULTS=1 mock-build.sh).
# CASES picks parts; AT the positions of "odd" (1 also reads batches after it, 7 also tries an engine that postpones updates); "exists" is the end of "files".
# The indexer's keys, pools, positions and list (15 to 18) do not matter here, the stand-in picks no rows; on the DSP they do.
# What follows a loaded state must equal, byte for byte, what follows the same tokens read; every piece left out, and every wrong file, must show. One run after the other: about 5 GB each.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/hexed-env.sh"; need HEXED_LLAMA_ROOT
set -uo pipefail; Q=$1; O=$2; mkdir -p $O; T=$HEXED_LLAMA_ROOT
M=${MODEL:-$T/models/quasar-swift-iq3s/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf}; TB=$T/models/unbound-engram/Qwen4-35B-A3B-Unbound-engram-BF16.gguf
export QUASAR_GEN_TEST_PACKS="b0-3 0 3 b36-39 36 39" MOCK_CACHE=1500000000 OMP_NUM_THREADS=${THREADS:-3} MOCK_LOCK=$O/lock MOCK_ROWS=1; IDS=${IDS:-785,6722,315,9625,374,12095,13,785,6722,315,9625}; bad=0 # 11 tokens
g() { local n=$1 v=$2; shift 2; rm -f $O/$n.bin; env $v timeout ${LIMIT:-280} $Q --model $M --table $TB --load-threads 4 --engine ${ENGINE:-$Q} --prompt-ids $IDS --quiet --ssd-awake off "$@" > $O/$n.txt 2> $O/$n.err; echo "$n rc=$?" > $O/$n.rc; }
rc() { grep -q "rc=$2\$" $O/$1.rc; }; ok() { if "${@:2}"; then echo "ok: $1"; else echo "FAIL: $1"; bad=1; fi; }; no() { ! "$@"; }
tail_of() { local n=$(( $(stat -c %s $O/$1.bin) - 16 )); tail -c $(( 248320 * 4 * $2 )) $O/$1.bin; } # scores of the last tokens
same() { [ -s $O/$1.bin ] && [ -s $O/$2.bin ] && cmp -s <(tail_of $1 $3) <(tail_of $2 $3); }
refused() { rc $1 2 || rc $1 1; }; says() { grep -q -- "$2" $O/$1.err; }
for c in ${CASES:-save load odd gen faults files}; do case $c in
    window) for f in 98 99; do h=$([ $f = 99 ] && echo old || echo new); g w0$f "QUASAR_SCORES_FROM=8 QUASAR_GEN_HOP=$h" --scores $O/w0$f.bin --load-state $O/f8; ok "path $h: loaded equals read" same full w0$f 3; g f$f "HS_FAULT=$f QUASAR_SCORES_FROM=8 QUASAR_GEN_HOP=$h" --scores $O/f$f.bin --load-state $O/f8; ok "piece $f left out is caught" no same full f$f 3; done;;
    save) rm -f $O/f8; g full "QUASAR_BATCH=4 QUASAR_SCORES_FROM=8" --scores $O/full.bin; g saved "QUASAR_BATCH=4 QUASAR_SCORES_FROM=8" --scores $O/saved.bin --save-state $O/f8; ok "saving after two batches changes nothing" same full saved 3; ok "clean end" rc saved 0; ok "only the owner may read it" [ "$(stat -c %a $O/f8 2>/dev/null)" = 600 ];;
    load) g loaded "QUASAR_SCORES_FROM=8" --scores $O/loaded.bin --load-state $O/f8; ok "scores after loading 8 tokens equal them" same full loaded 3; ok "clean end" rc loaded 0
        g wide "QUASAR_SCORES_FROM=8" --scores $O/wide.bin --load-state $O/f8 --context 4096; ok "the same with another context length" same full wide 3;;
    odd) g ones "QUASAR_BATCH=0 QUASAR_SCORES_FROM=7" --scores $O/ones.bin
        for k in ${AT:-1 3 5 7}; do rm -f $O/o$k; g s$k "QUASAR_BATCH=0 QUASAR_SCORES_FROM=7 QUASAR_STATE_SAVE_AT=$k" --scores $O/s$k.bin --save-state $O/o$k; g l$k "QUASAR_SCORES_FROM=7" --scores $O/l$k.bin --load-state $O/o$k; ok "saved in between, after $k tokens" same ones s$k 4; ok "loaded with $k tokens" same ones l$k 4; done
        [[ " ${AT:-1 7} " != *" 1 "* ]] || { g b1 "QUASAR_BATCH=4 QUASAR_SCORES_FROM=9" --scores $O/b1.bin --load-state $O/o1; ok "batches from position 1 on" same ones b1 2; }
        [[ " ${AT:-1 7} " == *" 7 "* ]] || continue; rm -f $O/x; g old "MOCK_BUG=70 QUASAR_BATCH=0 QUASAR_SCORES_FROM=7 QUASAR_STATE_SAVE_AT=5" --scores $O/old.bin --save-state $O/x; ok "an engine that postpones updates is refused after single tokens" says old "postponed"; ok "and leaves no file" [ ! -e $O/x -a ! -e $O/x.part ];;
    gen) rm -f $O/p; g gen "QUASAR_BATCH=4" --gen-tokens 3 --ignore-eos --show-ids --save-state $O/p; g gen2 "A=1" --gen-tokens 3 --ignore-eos --show-ids --load-state $O/p; ok "the same tokens generated" cmp -s <(grep ^ids= $O/gen.err) <(grep ^ids= $O/gen2.err); ok "something was generated" grep -qE '^ids=[0-9]+,' $O/gen.err;;
    faults) for f in 10 11 12 13 14 20 21 30 98 99; do g f$f "HS_FAULT=$f QUASAR_SCORES_FROM=8 QUASAR_GEN_HOP=$([ $f = 99 ] && echo old || echo new)" --scores $O/f$f.bin --load-state $O/f8; if rc f$f 0; then ok "piece $f left out is caught" no same full f$f 3; else ok "piece $f left out is refused" refused f$f; fi; done;;
    files) t() { cp $O/f8 $O/w; python3 -I -c "
import sys; f=open(sys.argv[1],'r+b'); $2" $O/w; g w$1 "QUASAR_SCORES_FROM=8" --scores $O/w$1.bin --load-state $O/w; ok "file: $3" refused w$1; echo "    $(grep -m1 load-state $O/w$1.err | cut -c1-150 | sed "s#$O/##")"; }
        t 1 "f.seek(40); b=f.read(1); f.seek(40); f.write(bytes([b[0]^1]))" "a changed byte in the first page"; t 2 "f.seek(4096); f.write(b'\\x01')" "another token"; t 3 "f.seek(0,2); f.truncate(f.tell()-4096)" "cut off"; t 4 "f.seek(9000); b=f.read(1); f.seek(9000); f.write(bytes([b[0]^1]))" "a changed byte in the first layer"
        IDS=785,6722,315,9625,374,12095,14,785,6722 g wp "QUASAR_SCORES_FROM=8" --scores $O/wp.bin --load-state $O/f8; ok "another prompt" says wp "does not begin"; IDS=785,6722,315,9625,374,12095,13,785 g ws "A=1" --load-state $O/f8; ok "nothing left to read" says ws "longer"
        cp $Q $O/other; echo x >> $O/other; ENGINE=$O/other g we "QUASAR_SCORES_FROM=8" --scores $O/we.bin --load-state $O/f8; ok "another engine" says we "another engine build"; ENGINE=$O/other g wv "QUASAR_SCORES_FROM=8 QUASAR_STATE_ANY_ENGINE=1" --scores $O/wv.bin --load-state $O/f8; ok "allowed for tests" same full wv 3
        ;;&
    files|exists) g wx "QUASAR_BATCH=4 QUASAR_SCORES_FROM=8" --scores $O/wx.bin --save-state $O/f8; ok "an existing file is not replaced" says wx "exists";;
esac; done
[ $bad = 0 ] && echo "STATE CHECK PASS" || echo "STATE CHECK FAIL"; exit $bad
