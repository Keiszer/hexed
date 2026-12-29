#!/bin/bash
# rows.sh: which rows a check asks for ahead (he_draft.h, dr_rows): the same three tokens rows_in uses, for every place, at the text's beginning, too; then planted faults, which must FAIL. SIMDIR: scratch. No DSP
H=$(cd "$(dirname "$0")" && pwd); S=${SIMDIR:?}/rows-t; mkdir -p $S; bad=0
cat > $S/t.c <<'C'
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int rows_early = 1, asked; static int32_t got[3]; static void rows_ask(const int32_t w[3]) { memcpy(got, w, 12); asked++; }
#include "last.h"
#include "part.h"
int main(void) { uint32_t t[64], d[8], a[80]; int bad = 0; for (int i = 0; i < 64; i++) t[i] = 1000u + (uint32_t)i; for (int i = 0; i < 8; i++) d[i] = 2000u + (uint32_t)i;
    for (uint32_t pos = 0; pos < 40u; pos++) for (uint32_t i = 0; i < 8u; i++) { memcpy(a, t, pos * 4u); a[pos] = 5u; memcpy(a + pos + 1u, d, 32); int32_t win[3]; last_three(win, a, pos + i); win[2] = win[1]; win[1] = win[0]; win[0] = (int32_t)a[pos + i]; /* as rows_in */
        memset(got, 0xEE, 12); dr_rows(t, pos, 5u, d, i); bad += memcmp(got, win, 12) != 0; }
    rows_early = 0; asked = 0; dr_rows(t, 9, 5u, d, 1); bad += asked != 0; puts(bad ? "FAIL" : "PASS"); return bad > 0; }
C
grep '^static void last_three(' $H/../../cli/quasar/quasar_gen.c > $S/last.h
run() { sed -n '/^static void dr_rows(const/,/^}/p' $H/../../cli/quasar/he_draft.h > $S/o.h; sed "$3" $S/o.h > $S/part.h; [ "$1" = right ] || ! cmp -s $S/o.h $S/part.h || { echo "$1: NOT PLANTED"; bad=1; return; }
  gcc -O2 -w -fsanitize=address,undefined -I$S -o $S/t $S/t.c && r=$($S/t 2>&1 | tail -1 | cut -c1-40); echo "$1: $r"; case "$2:$r" in PASS:PASS) ;; FAIL:PASS|PASS:*) bad=1;; esac; } # an abort of the sanitizer counts as seen
run right PASS ''; run known FAIL 's/i == j ? (int32_t)known/i == j ? (int32_t)known + 1/'; run draft FAIL 's/d\[i - j - 1u\]/d[i - j]/'; run text FAIL 's/txt\[pos - (j - i)\]/txt[pos - j]/'; run start FAIL 's/pos >= j - i ?/pos > j - i ?/'; run off FAIL 's/if (!rows_early) return;//'
rm -rf $S; [ $bad = 0 ] && echo "ROWS PASS" || { echo "ROWS FAIL"; exit 1; }
