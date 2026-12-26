#!/bin/bash
# df2/pack.sh SHORT: converter of the drafter's weights: a file must pass its check, and with every planted fault it must FAIL. SIMDIR: scratch (needs 0.4 GB). Processor only.
H=$(cd "$(dirname "$0")" && pwd); L=$(cd $H/../.. && pwd); S=${SIMDIR:?}; mkdir -p $S; cd $S; I=$L/candidate/engine/sc2/sc3_session_dsp; D=${DRAFTER:-$HOME/Downloads/swift_dflash2.safetensors}; X=${1:?short matrix}
cc() { gcc -O2 -fopenmp -w -I$I -o $1 $2 -lm; }; cc pk $L/cli/quasar/df2_pack.c || exit 8; bad=0
one() { rm -f pk.df2; ./$1 $D $X pk.df2 > $1.log 2>&1 && ./pk --check $D $X pk.df2 >> $1.log 2>&1; }
one pk && echo "right: $(tail -1 pk.log)" || { echo "FAIL the right one: $(tail -1 pk.log)"; bad=1; }
fault() { sed "$2" $L/cli/quasar/df2_pack.c > f.c; cmp -s f.c $L/cli/quasar/df2_pack.c && { echo "FAIL $1: fault not planted"; bad=1; return; }; cc f f.c || { bad=1; return; }; one f && { echo "FAIL $1 not seen"; bad=1; } || echo "$1: seen ($(grep -c ^FAIL f.log) lines, $(grep ^FAIL f.log | head -1))"; }
fault order 's/k % 32u \/ 4u \* 128u + 4u \* j + k % 4u\]/k % 4u * 128u + 4u * j + k % 32u \/ 8u]/'
fault pair 's/+ strip % 2u \* 1024u; *$/+ (strip + 1u) % 2u * 1024u;/'
fault sums 's/- sum \* 128;/- sum * 127;/'
fault scale 's/const float g = d \*/const float g = 1.01f * d */'
fault exponent 's/const int sh = exponent(sq); b/const int sh = exponent(sq) > 10 ? exponent(sq) - 1 : 10; b/'
fault group 's/blk += g + 1u;/blk += g;/'
fault mix_up 's/"mlp.up_proj", "mlp.gate_proj", "mlp.down_proj" };/"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };/'
fault cut 's/top = fmaxf(top, fabsf(x\[k\])); }/top = fmaxf(top, 0.9f * fabsf(x[k])); }/'
rm -f pk.df2 f f.c pk; [ $bad = 0 ] && echo "ALL PASS" || echo "NOT ALL PASS"
