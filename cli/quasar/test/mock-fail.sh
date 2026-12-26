#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/hexed-env.sh"; need HEXED_LLAMA_ROOT
# mock-fail.sh BIN OUT: refusals, sampling, interruption and lost processes on the stand-in
Q=$1; O=$2; mkdir -p $O; cd "$(dirname "$0")/../../.."; T=$HEXED_LLAMA_ROOT; bad=0
M=${MODEL:-$T/models/quasar-swift-iq3xxs/Swift-Qwen4-35B-A3B-QUASAR-IQ3_XXS-00001-of-00002.gguf}; TB=$T/models/unbound-engram/Qwen4-35B-A3B-Unbound-engram-BF16.gguf; PK="--pack quasar-data"; [ -z "$LIVE" ] || PK="--load-threads 4"; export QUASAR_GEN_TEST_PACKS="b0-3 0 3 b36-39 36 39" MOCK_CACHE=1500000000 OMP_NUM_THREADS=2
G=($Q --model $M --table $TB $PK --engine $Q); is() { if [ "$2" == "$3" ]; then echo "ok   $1 ($3)"; else echo "FAIL $1: want $2, got $3"; bad=1; fi; }
no() { local n=$1 w=$2; shift 2; local e; e=$("$@" 2>&1 >/dev/null); local r=$?; is "refuse $n" 2 $r; [[ $e == *"$w"* ]] || { echo "FAIL $n message: ${e:0:200}"; bad=1; }; }
no "no prompt" "exactly one" "${G[@]}"; no "two prompts" "exactly one" "${G[@]}" --prompt a --prompt-ids 1; no "bad id" "not a token" "${G[@]}" --prompt-ids 999999; no "image marker" "text only" "${G[@]}" --prompt '<|image_pad|>'
no "too long" "too long" "${G[@]}" --prompt "$(printf 'word %.0s' {1..1100})"; no "table of nothing" "engram" $Q --model $M --table $M --pack quasar-data --engine $Q --prompt a; [ -n "$LIVE" ] || no "missing pack" "cannot open" $Q --model $M --table $TB --pack /nope --engine $Q --prompt a
[ -n "$LIVE" ] || no "swapped packs" "does not belong" env QUASAR_GEN_TEST_PACKS="b36-39 0 3 b0-3 36 39" "${G[@]}" --prompt a
if [ -z "$LIVE" ]; then
mkdir -p $O/other/{b0-3,b36-39,head}; for d in b0-3 b36-39 head; do cp quasar-data/$d/manifest.tsv $O/other/$d/; done; no "cut-short weights" "cut short" $Q --model $M --table $TB --pack $O/other --engine $Q --prompt a
sed -i 's/IQ3_XXS/IQ4_XS/' $O/other/b0-3/manifest.tsv; no "pack of another file" "another file" $Q --model $M --table $TB --pack $O/other --engine $Q --prompt a
else # weights packed while loading, and more than two sessions
no "options of the other way" "does not go with --pack" $Q --model $M --table $TB --pack quasar-data --compact --prompt a; no "threads" "from 1 to 64" "${G[@]}" --load-threads 0 --prompt a; no "sessions" "from 2 to 8" "${G[@]}" --sessions 9 --prompt a; no "ssd" "always or off" "${G[@]}" --ssd-awake soon --prompt a
head -c 3000000000 $M > $O/cut.gguf; no "cut-short model" "past_eof" $Q --model $O/cut.gguf --table $TB --engine $Q --prompt a; rm $O/cut.gguf
no "profile of four" "exactly two" env QUASAR_GEN_TEST_PACKS="a 0 1 b 2 3 c 36 37 d 38 39" "${G[@]}" --prompt a --profile $O/p
for v in 1 3; do rm -f $O/k4.log*; QUASAR_GEN_TEST_PACKS="a 0 1 b 2 2 c 38 38 d 39 39" MOCK_CACHE=300000000 "${G[@]}" --log $O/k4.log --prompt-ids 760 --gen-tokens 500 --ignore-eos > /dev/null 2> $O/k4.err & p=$!; for i in {1..160}; do sleep .25; [ "$(cat $O/k4.log $O/k4.log.[234] 2>/dev/null | grep -c ^PACKED)" == 4 ] && break; done; is "all four loaded" 4 "$(cat $O/k4.log $O/k4.log.[234] | grep -c ^PACKED)"; sleep 3; k=($(pgrep -P $p)); kill -9 ${k[v-1]}; wait $p; is "session $((v+1)) of 4 killed" 1 $?; grep -q "another session stopped" $O/k4.err || { echo "FAIL message"; tail -3 $O/k4.err; bad=1; }; sleep .5; left=0; for x in ${k[@]}; do kill -0 $x 2>/dev/null && left=1; done; is "  no process left" 0 $left; done
fi
up() { local i; [ -n "$LIVE" ] || { sleep $2; return; }; for i in {1..200}; do sleep .25; [ "$(cat $1 $1.2 2>/dev/null | grep -c ^PACKED)" == 2 ] && break; done; is "  both loaded" 2 "$(cat $1 $1.2 | grep -c ^PACKED)"; sleep 3; } # wait for both sessions, not for a fixed time
s() { "${G[@]}" --prompt-ids 760,6511 --gen-tokens 4 --ignore-eos --temp 1 --top-p 0.9 --show-ids --quiet "$@" 2>&1 >/dev/null | grep ^ids=; }
s --seed 7 > $O/a & s --seed 7 > $O/b & wait; s --seed 8 > $O/c &
( "${G[@]}" --prompt-ids 760,6511 --gen-tokens 500 --log $O/i.log --ignore-eos --quiet > /dev/null 2> $O/int.err & p=$!; up $O/i.log 9; kill -INT $p; wait $p; echo $? > $O/int.rc ) & wait
is "same seed, same tokens" "$(cat $O/a)" "$(cat $O/b)"; [ "$(cat $O/a)" != "$(cat $O/c)" ] && echo "ok   other seed differs" || { echo "FAIL seeds"; bad=1; }; is "interrupt" 130 "$(cat $O/int.rc)"
"${G[@]}" --prompt-ids 760 --log $O/k.log --gen-tokens 500 --ignore-eos > /dev/null 2> $O/k.err & p=$!; up $O/k.log 6; c=$(pgrep -P $p); kill -9 $c; wait $p; is "second process killed" 1 $?; grep -q "another session stopped" $O/k.err && echo "ok   says which" || { echo "FAIL message"; tail -3 $O/k.err; bad=1; }
"${G[@]}" --prompt-ids 760 --log $O/l.log --gen-tokens 500 --ignore-eos > /dev/null 2>&1 & p=$!; up $O/l.log 6; c=$(pgrep -P $p); kill -9 $p; for i in {1..40}; do sleep .25; kill -0 $c 2>/dev/null || break; done; kill -0 $c 2>/dev/null && { echo "FAIL second process left behind"; kill -9 $c; bad=1; } || echo "ok   first process killed: the second closes itself"
echo "MOCK FAILURES $([ $bad == 0 ] && echo PASS || echo FAIL)"; exit $bad
