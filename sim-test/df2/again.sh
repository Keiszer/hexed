#!/bin/bash
# again.sh: drafts from the text itself (he_draft.h, dc_*): against a plain search, then planted faults, which must FAIL. SIMDIR: scratch. No DSP
H=$(cd "$(dirname "$0")" && pwd); S=${SIMDIR:?}/again-t; mkdir -p $S; P=$S/again_part.h; bad=0
run() { sed -n '/^enum { DC_N/,/^static void dc_learn/p' $H/../../cli/quasar/he_draft.h > $S/o.h; sed "$3" $S/o.h > $P; [ "$1" = right ] || ! cmp -s $S/o.h $P || { echo "$1: NOT PLANTED"; bad=1; return; }
  gcc -O2 -w -fsanitize=address,undefined -I$S -o $S/t $H/again_test.c -lm && r=$(QUASAR_DRAFT_RULE=${R:-0} $S/t 2>&1 | tail -1 | cut -c1-60); echo "$1, rule ${R:-0}: $r"; case "$2:$r" in PASS:PASS) ;; FAIL:PASS|PASS:*) bad=1;; esac; }
run right PASS ''; R=1 run right PASS ''; R=1 run go FAIL 's/DC_MS\[m + 1u\] - DC_MS\[k + 1u\]/DC_MS[m] - DC_MS[k]/'; R=1 run next FAIL 's/dc.was + 12 \* .7/dc.thought + 12 * .7/'; R=1 run sure FAIL 's/dc.thought + c\[i\]/dc.thought + 1/'; run first FAIL 's/if (n > best)/if (n >= best)/'; run off FAIL 's/\*at = e + 1u/*at = e/'; run past FAIL 's/const uint32_t x = at + k == pos ? known :/const uint32_t x =/'; run len FAIL 's/txt\[e - n\] == txt\[pos - n\]/txt[e - n] == txt[pos - n - 1u]/'; run most FAIL 's/k < most \&\&/k <= most \&\&/'; run learn FAIL 's/+ (i < kept)/+ 2 * (i < kept)/'
[ $bad = 0 ] && echo "AGAIN PASS" || { echo "AGAIN FAIL"; exit 1; }
