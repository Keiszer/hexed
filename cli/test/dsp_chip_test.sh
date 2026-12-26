#!/bin/bash
# dsp_chip_test.sh: which library is taken on which NPU, and what is said when none fits. Without an NPU and its driver.
cd "$(dirname "$0")/../.." || exit 6; [ ! -f local.env ] || . ./local.env; K=${HEXAGON_SDK_ROOT:-$(. sim-test/chip/env.sh; echo "$SDK")}; T=$(mktemp -d); trap 'rm -rf -- "${T:?}"' EXIT; n=0; bad=0
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fsanitize=address,undefined -isystem $K/incs -isystem $K/incs/stddef cli/test/dsp_chip_test.c -o $T/t || exit 6
for d in one:81 all:81,79,73 old:79,73 none:; do mkdir $T/${d%%:*}; cp $T/t $T/${d%%:*}/; for v in $(tr , ' ' <<< "${d#*:}"); do : > $T/${d%%:*}/libsc3session-v$v.so; done; done
t() { local want=$1 o; shift; o=$(HEXED_TEST_DSP=$1 "$T/$2/t" "${@:3}" 2>&1); n=$((n+1)); [[ $o == $want ]] || { bad=$((bad+1)); echo "FAIL $*: $o"; }; } # want is a pattern
t 'libsc3session-v81.so for v81' 81:8:8 one big; t 'libsc3session-v81.so for v81' 81:8:8 all small; t 'libsc3session-v79.so for v79' 79:8:8 all small; t 'libsc3session-v73.so for v73' 73:4:8 all small; t 'libsc3session-v73.so for v73' 73:4:8 old small
t 'REFUSED the NPU of this machine is a Hexagon v73 (Snapdragon X, first generation*; this build has libraries only for v81' 73:4:8 one small; t 'REFUSED *v79 (Snapdragon 8 Elite); this build has libraries only for v81' 79:8:8 one big; t 'REFUSED *v81 (Snapdragon X2); this build has libraries only for v79, v73' 81:8:8 old big
t 'REFUSED *v81*; this build has no library for any' 81:8:8 none big; t 'REFUSED *v85 (a chip this program does not know); this build has libraries only for v81, v79, v73' 85:8:8 all small; t 'REFUSED *v75 (Snapdragon 8 Gen 3); this build has*' 75:6:8 all small
t 'libsc3session-v79.so for v79' 79:8:8 all big; t 'REFUSED *v73*Qwen4 models need v79*' 73:4:8 all big
t 'REFUSED *with 4 vector units and 8 MB of fast memory; this library needs 8 and 8 MB' 81:4:8 all big; t 'REFUSED *with 8 vector units and 4 MB*' 79:8:4 all small; t 'REFUSED *with 2 vector units*needs 4*' 73:2:8 all small
t 'libsc3session-v73.so for v73' 81:8:8 one small /x/libsc3session-v73.so; t 'libsc3session-v79.so for v79' 81:8:8 one small /x/libsc3session-v79.so; t 'REFUSED *cannot run a library for v81' 73:4:8 one small /x/libsc3session-v81.so; t 'my.so for v81' 81:8:8 one big /x/my.so; t 'libsc3session-v79.so for v79' 81:8:8 one big /x/libsc3session-v79.so; t 'REFUSED *Qwen4 models need v79*' 81:8:8 one big /x/libsc3session-v73.so
o=$(env -u HEXED_TEST_DSP $T/one/t); n=$((n+1)); [[ $o == 'v81, 8 units, 8 MB, not asked' ]] || { bad=$((bad+1)); echo "FAIL without a driver: $o"; }; t 'libsc3session-v81.so for v81' '' one big; t 'libsc3session-v81.so for v81' nonsense one big
echo "chip and library: $((n-bad)) of $n checks pass"; exit $((bad > 0))
