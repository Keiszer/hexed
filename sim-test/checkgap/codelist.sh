#!/bin/bash
# codelist.sh OUT: which code the threads ask for (code_list, sc3_moef_code in sc3_moe_few.inc): for every mix of formats each function that will run exactly once, nothing else; then three planted faults. On the processor, no simulator.
cd "$(dirname "$0")/../.."; O=${1:?}; mkdir -p "$O"; python3 -I - "$O" <<'P'
import sys
s=open('candidate/engine/sc2/sc3_session_dsp/sc3_moe_few.inc').read(); a=s.index('#define CODE_MOST'); c=s[a:s.index('void sc3_moef_reset(struct',a)]
F={'good':('',''),'no-pairs':('1u + ((i - 3u) & 1u)','1u'),'twice':('at[j] != p','0'),'down-lost':('i < CODE_MOST; i++','i < 7u; i++')}
for k,(x,y) in F.items(): assert k=='good' or c.count(x)==1,k; open(sys.argv[1]+'/'+k+'.c','w').write('#include "list_main.h"\n'+(c.replace(x,y) if x else c)+'#include "list_run.h"\n')
P
cat > "$O/list_main.h" <<'C'
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define SC3_QK_SWITCH 1
enum { SC3_MOEQ_GATE = 1 }; struct sc3_moef { uint32_t mode[7]; };
#define NEAR(o, r) (near_on && (o)->mode[r] == 740u)
static int near_on; static uint8_t mem[128][128 * 64] __attribute__((aligned(128))); static int act(uint32_t m) { return m == 740u ? 0 : 1; } /* two functions prepare inputs */
static uint32_t sc3_qk_code(uint32_t m, uint32_t w, const void **at) { if (m == 999u || (m == 646u && w == 2u)) return 0; if (w > 2u && m != 740u) return 0; *at = w ? mem[2 + (m % 20u) * 4 + w - 1] + 32 : mem[act(m)] + 32; return 10u + w; }
static const void *seen[16]; static int ns; static void Q6_l2fetch_AP(void *p, uint64_t c) { if ((uintptr_t)p % 128 || c >> 32 != 128 || (c >> 16 & 0xFFFF) != 128 || !(c & 0xFF)) { printf("FAIL request\n"); } seen[ns++] = p; }
C
cat > "$O/list_run.h" <<'C'
int main(void) { static const uint32_t f[5] = { 740, 761, 762, 646, 999 }; for (near_on = 0; near_on < 2; near_on++) for (int a = 0; a < 5; a++) for (int b = 0; b < 5; b++) for (int c = 0; c < 5; c++) { struct sc3_moef o; memset(&o, 0, sizeof o); o.mode[1] = f[a]; o.mode[2] = f[b]; o.mode[3] = f[c]; ns = 0;
    for (uint32_t p = 0; p < 9u; p++) { const int n0 = ns; sc3_moef_code(&o, p); if (ns > n0 + 1) { printf("FAIL two requests by one thread\n"); return 1; } }
    int want = 0; const void *w[9]; for (int k = 0; k < 3; k++) for (uint32_t i = 0; i < 3u; i++) { const void *p; if (!sc3_qk_code(o.mode[1 + k], i && near_on && o.mode[1 + k] == 740u ? i + 2u : i, &p)) continue; p = (const void *)((uintptr_t)p & ~127ul); int j = 0; while (j < want && w[j] != p) j++; if (j == want) w[want++] = p; }
    int got = 0; for (int j = 0; j < want; j++) { int t = 0; for (int i = 0; i < ns; i++) t += seen[i] == w[j]; got += t == 1; } if (got != want || ns != want) { printf("FAIL %u %u %u: %d of %d, %d requests\n", f[a], f[b], f[c], got, want, ns); return 1; } }
    printf("PASS 250 mixes\n"); return 0; }
C
b=0; for k in good no-pairs twice down-lost; do gcc -std=gnu11 -O1 -w -I"$O" -o "$O/$k" "$O/$k.c" || exit 6; x=$("$O/$k" | tail -1); echo "$k: $x"; case $k:$x in good:PASS*) ;; good:*) exit 1;; *:FAIL*) b=$((b+1));; esac; done; [ $b = 3 ] && echo "LIST TEST PASS" || { echo "LIST TEST FAIL"; exit 1; }
