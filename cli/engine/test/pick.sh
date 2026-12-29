#!/bin/bash
# pick.sh OUT QUASAR.gguf MODEL...: which driver hexed-engine hands over to (../engine_main.c), with two stand-ins that only say their name and what they got. The first file is a Quasar model, the others are not. Seconds, no NPU.
set -uo pipefail; mkdir -p "$1"; O=$(realpath "$1"); Q=$2; shift 2; cd "$(dirname "$0")/../../.."; bad=0
printf '%s\n' '#include <stdio.h>' 'int helper(void) { return 0; } int unused_main(void) { return 9; }' 'int main(int c, char **v) { printf("%s", NAME); for (int i = 1; i < c; i++) printf(" %s", v[i]); puts(""); return helper(); }' > "$O/d.c"
gcc -std=gnu11 -O2 -w -c cli/model_info.c -o "$O/model_info.o"
for x in quasar steps; do gcc -std=gnu11 -O2 -DNAME="\"$x\"" -c "$O/d.c" -o "$O/$x.o"; objcopy --redefine-sym main=${x}_main "$O/$x.o" "$O/one-$x.o"; objcopy --keep-global-symbol=${x}_main "$O/one-$x.o"; done # as build-quasar.sh does it; the same names in both must not meet
gcc -std=gnu11 -O2 -Wall -Wextra -Werror cli/engine/engine_main.c "$O"/{one-quasar,one-steps,model_info}.o -lm -o "$O/engine" || exit 2
t() { local want=$1; shift; got=$("$O/engine" "$@" 2>&1); [[ $got == "$want" ]] && echo "ok   ${got:0:90}" || { echo "FAIL $*: $got, not $want"; bad=1; }; }
t "quasar --model $Q --ctx-size 4096" --model "$Q" --ctx-size 4096; t "quasar --ctx-size 4096 --model $Q" --ctx-size 4096 --model "$Q"; t runs --model "$Q" --check
for m in "$@"; do t "steps --model $m --check" --model "$m" --check; t "steps --model $m --ctx-size 4096" --model "$m" --ctx-size 4096; done
t "steps --model /none.gguf" --model /none.gguf; t "steps /x/lib.so /m.gguf --parts 2" /x/lib.so /m.gguf --parts 2; t "quasar --npu" --npu; t quasar; t "quasar --model" --model
[ $bad = 0 ] && echo "ENGINE PICK PASS" || { echo "ENGINE PICK FAIL"; exit 1; }
