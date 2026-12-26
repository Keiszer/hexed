#!/bin/bash
# ppfa/plan.sh OUT: the plans of attention over lists up to 1,048,576 tokens: the new pools are put into a model of the slots, then every token must see exactly its rows there. No simulator.
H=$(cd "$(dirname "$0")" && pwd); P=$(cd $H/../../candidate/engine/sc2/sc3_session_dsp && pwd); O=${1:?}; mkdir -p $O; cd $O
cat > plan.c <<'E2'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sc3_pp_fa.h"
#define INL static inline
static inline uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
#include "body.h"
static uint32_t rnd(void) { static unsigned long long x = 88172645463325252ull; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t)(x >> 20); }
static int cmp(const void *a, const void *b) { const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return (x > y) - (x < y); }
#define MM 300
int main(void) {
    static uint8_t vt[SC3_PPL_SEGS * SC3_PPL_TAB_B] __attribute__((aligned(128))), y[MM * 4096] __attribute__((aligned(128))), gated[MM * 8192] __attribute__((aligned(128))), seen[262145]; static uint32_t list[MM * 512]; long blocks = 0, cut = 0, one = 0, far = 0;
    static const uint32_t P[] = { 0, 2000, 2040, 2051, 9000, 262100, 262144, 400000, 524280, 786400, 1048576 }, N[] = { MM, 129, 2, 1, MM - 3, 33, 256 }; long read[3] = { 0 }, news[3] = { 0 }, tokens[3] = { 0 };
    for (int c = 0; c < 11 * 3 * 7; c++) { struct sc3_ppa o; memset(&o, 0, sizeof o); INTS_ON o.M = N[c % 7]; o.pos = P[c % 11]; if (o.pos == 1048576) o.pos -= o.M; o.vtcm = vt; o.y = (void *)y; o.gated = (void *)gated; o.list = list; o.blocks = (o.M + 31) / 32; const int near = c / 77; /* 0: neighbours pick alike, 1: half, 2: at random */
        for (uint32_t t = 0; t < o.M; t++) { const uint32_t np = (o.pos + t + 1) / 4; if (np <= 512) continue; uint32_t *l = list + t * 512, n = 0; memset(seen, 0, np); if (t && near < 2) for (uint32_t k = 0; k < 512; k++) if (rnd() % 100 > (near ? 45u : 4u) && (o.pos + t) / 4 > 512) { l[n] = l[(int)k - 512]; seen[l[n++]] = 1; }
            while (n < 512) { const uint32_t p = rnd() % np; if (!seen[p]) { seen[p] = 1; l[n++] = p; } } qsort(l, 512, 4, cmp); }
        const uint32_t seg = plan_seg(&o), S = (o.M + seg - 1) / seg; if (seg % 32 || S > SC3_PPL_SEGS) return printf("FAIL %u segments of %u\n", S, seg);
        for (uint32_t b = S; b--;) plan_blocks(&o, b);
        for (uint32_t i = 0; i < sizeof vt && !far; i += 4096) far = vt[i] != 0;
        static uint8_t taken[MM]; memset(taken, 0, sizeof taken); static uint32_t slot[SC3_PPA_SLOTS_I]; uint32_t filled = 0; enum { ZERO = ~0u - 1u, OLD = ~0u };
        for (uint32_t t = 0; t < o.M;) { struct plan *p = plan_at(&o, t); const uint32_t *w = plan_news(p); if (t % seg == 0) { for (uint32_t s = 0; s < SC3_PPA_SLOTS_I; s++) slot[s] = OLD; }
            blocks++; cut += p->n < 32; one += p->n == 1; if (!p->n || p->n > 32 || t % seg + p->n > seg || p->words * 8 > SC3_PPA_SLOTS_I || p->bits + p->n * p->words * 4 > p->n * 4096) return printf("FAIL plan at %u: %u tokens %u tiles\n", t, p->n, p->words);
            if (p->group[0] || p->group[p->groups] != p->news) return printf("FAIL groups at %u\n", t);
            for (uint32_t g = 0; g < p->groups; g++) for (uint32_t k = p->group[g]; k < p->group[g + 1]; k++) if (p->group[g + 1] - p->group[g] > 8 || PLAN_SLOT(w[k]) / 8 != PLAN_SLOT(w[p->group[g]]) / 8 || (g && PLAN_SLOT(w[k]) / 8 <= PLAN_SLOT(w[p->group[g] - 1]) / 8) || (k > p->group[g] && w[k] << 1 >> 19 <= w[k - 1] << 1 >> 19)) return printf("FAIL group %u at %u\n", g, t);
            for (uint32_t k = 0; k < p->news; k++) slot[PLAN_SLOT(w[k])] = w[k] & PLAN_ZERO ? ZERO : PLAN_POOL(w[k]);
            for (uint32_t s = 0; s < p->words * 8; s++) if (slot[s] == OLD) return printf("FAIL slot %u at %u was never filled\n", s, t);
            news[near] += p->news; tokens[near] += p->n; static uint8_t hit[SC3_PPA_SLOTS_I]; memset(hit, 0, sizeof hit);
            for (uint32_t i = 0; i < p->n; i++) { const uint32_t tk = p->tok[i]; if (tk >= o.M || tk / seg != t / seg || taken[tk]++) return printf("FAIL token %u in the block at %u\n", tk, t); const uint32_t v = o.pos + tk + 1, np = v / 4; const uint32_t *b = plan_bits(p, i), *l = list + tk * 512; const uint32_t m = np < 512 ? np : 512; uint32_t k = 0, open = 0; memset(seen, 0, np + 1);
                for (uint32_t s = 0; s < p->words * 8; s++) { const uint32_t f = b[s / 8] >> s % 8 * 4 & 15; if (!f) continue; hit[s] = 1; const uint32_t q = slot[s]; if (q > np || seen[q]) return printf("FAIL position %u: slot %u holds pool %u\n", v - 1, s, q); seen[q] = 1;
                    if (q == np) { if (!(v % 4) || f != (1u << v % 4) - 1) return printf("FAIL position %u: open pool, bits %u\n", v - 1, f); open = 1; } else if (f != 15) return printf("FAIL position %u: pool %u, bits %u\n", v - 1, q, f); else k++; }
                for (uint32_t j = 0; j < m; j++) if (!seen[np <= 512 ? j : l[j]]) return printf("FAIL position %u misses pool %u\n", v - 1, np <= 512 ? j : l[j]);
                if (k != m || open != (v % 4 > 0)) return printf("FAIL position %u sees %u pools\n", v - 1, k); }
            for (uint32_t s = 0; s < SC3_PPA_SLOTS_I; s++) read[near] += hit[s];
            t += p->n; } }
    if (!far) return puts("FAIL no table went to fast memory"); /* few tokens far along */
    printf("PASS %ld blocks, %ld cut, %ld of one token; pools a token, all and new: alike %.0f %.0f, half %.0f %.0f, random %.0f %.0f\n", blocks, cut, one, (double)read[0] / tokens[0], (double)news[0] / tokens[0], (double)read[1] / tokens[1], (double)news[1] / tokens[1], (double)read[2] / tokens[2], (double)news[2] / tokens[2]); return 0; }
E2
one() { mkdir -p $1; python3 - $P/sc3_pp_fa.c $1/body.h "$2" "$3" <<'Y' || { echo "$1 not planted"; return; }
import sys
s=open(sys.argv[1]).read(); a,b=sys.argv[3:5]; assert not a or s.count(a)==1; s=s.replace(a,b) if a else s; i=s.index('struct plan {'); j=s.index('/* for rows in VTCM',i); open(sys.argv[2],'w').write(s[i:j])
Y
  gcc -std=gnu11 -O2 -w -fsanitize=address,undefined -DSC3_PPA_CTL ${INT:+-DSC3_PP_INT=1 '-DINTS_ON=o.ints=1;'} $([ -n "${INT:-}" ] || echo -DINTS_ON=) -DSC3_QWEN4_QSA_BLOCKS=1 -I$1 -I$P -o $1/plan plan.c && echo "$1: $($1/plan 2>&1 | grep -E 'PASS|FAIL|ERROR|runtime' | head -1 | cut -c1-200)"; }
export P; J=(); go() { one "$@" > $1.res & J+=($!); }
go good '' ''; go open '((1u << (v % 4u)) - 1u) << (c % 8u' '15u << (c % 8u'; go evict 'if (old != ~0u) where[old] = (uint16_t)NONE;' ''; go pads 'if (top > filled) {' 'if (0) {'
go undo 'while (nn > n0) where[news[--nn]] = (uint16_t)NONE;' 'nn = n0;'; go used 'count = c0; memcpy(used, was, sizeof used);' 'count = c0;'; go table 'need <= (size_t)(e - a) * 8192u' '1'; go twice 'r->skip[i] = ORDER_NO; if (i == r->next)' 'if (i == r->next)'; go lost 'p->tok[n] = (uint16_t)(a + i0);' 'p->tok[n] = (uint16_t)(t + n);'; go group '!= PLAN_SLOT(news[j - 1u]) / 8u)' '> PLAN_SLOT(news[j - 1u]) / 8u + 1u)'
wait "${J[@]}"; cat good.res; ok=1; grep -q '^good: PASS' good.res || ok=0
for f in open evict pads undo used table group twice lost; do cat $f.res; grep -qE "^$f: .*(FAIL|ERROR|runtime)" $f.res || ok=0; done
[ $ok = 1 ] && echo "PLAN TEST PASS" || { echo "PLAN TEST FAIL"; exit 1; }
