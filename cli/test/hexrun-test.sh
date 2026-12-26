#!/bin/bash
# hexrun-test.sh BIN QWEN3.gguf QUASAR.gguf SPLIT.gguf: the launcher's choices and refusals; the DSP is not used
H=$1/hexrun; Q3=$2; QS=$3; SP=$4; bad=0; T=$(mktemp -d); trap 'rm -r "${T:?}"' EXIT
t() { local n=$1 rc=$2 want=$3; shift 3; "$@" > $T/o 2>&1; local r=$?; if [ $r == $rc ] && grep -qF -- "$want" $T/o; then echo "ok   $n"; else echo "FAIL $n: rc=$r $(head -c 300 $T/o)"; bad=1; fi; }
t 'Qwen3 described' 0 'runs with  the Qwen3 layer sequence' $H --model $Q3 --describe
t 'Quasar described' 0 'runs with  the Qwen4 layer sequence' $H --model $QS --describe
t 'Qwen3 program chosen' 0 host_engine-q8 $H --model $Q3 --prompt hi --show-command
t 'Qwen3 gets its setup files' 0 setup-qwen3-1.7b $H --prompt hi --model $Q3 --show-command
t 'Quasar program chosen' 0 quasar_gen $H --model $QS --table x --prompt hi --show-command
t 'a prompt that looks like an option' 0 '--describe' $H --model $Q3 --prompt --describe --show-command
t 'spaces and quotes kept' 0 "a  'b' \$c" $H --model $Q3 --prompt "a  'b' \$c" --show-command
t 'Qwen3 text tokenized' 0 , $H --model $Q3 --tokenize --prompt 'Hello world, this is it'
t 'Quasar text tokenized' 0 , $H --model $QS --tokenize --prompt 'Hello world, this is it'
t 'Qwen3 options' 0 --no-think $H --model $Q3 --help
t 'Quasar options' 0 --sessions $H --model $QS --help
t 'general help' 0 'Exit codes' $H --help
t 'option of the other model' 2 'unknown option --sessions' $H --model $Q3 --prompt hi --sessions 4
t 'Quasar without its table' 2 '--table is required' $H --model $QS --prompt hi
t 'split weights' 3 'spread over several files' $H --model $SP --prompt hi
t 'no model' 2 '--model is required' $H --prompt hi
t 'model twice' 2 'given twice' $H --model $Q3 --gguf $QS --prompt hi
t 'missing file' 2 'cannot open' $H --model /nope --prompt hi
t 'not a GGUF' 2 'not a GGUF' $H --model $H --describe
head -c 3000000 $Q3 > $T/cut.gguf; t 'damaged file' 2 'cut short or damaged' $H --model $T/cut.gguf --prompt hi
cmp $1/libsc3session-v81.so <(cat $1/libsc3session-v81.so) && [ "$(ls $1/*.so | wc -l)" == 1 ] && echo 'ok   one library' || { echo FAIL library; bad=1; }
echo "HEXRUN $([ $bad == 0 ] && echo PASS || echo FAIL)"; exit $bad
