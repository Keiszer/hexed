/* again_test.c: dc_find, dc_take and dc_learn of cli/quasar/he_draft.h against a plain search, on random texts with repeats. gcc -O2 -DTEST -o t sim-test/df2/again_test.c && ./t [FAULT] */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { DR_M = 8 };
static struct { uint32_t most; } dr = { 5 }; static struct { void *v; } he; static int he_vocab_is_eog(void *v, uint32_t x) { (void)v; return x == 9999; }
#include "again_part.h"
static uint32_t plain(const uint32_t *t, uint32_t pos, uint32_t known, uint32_t *at) { /* every place, every length, from the first on; the text with known at its end */
    static uint32_t a[4096]; memcpy(a, t, pos * 4u); a[pos] = known; uint32_t best = 0;
    for (uint32_t e = 1; e < pos; e++) { uint32_t n = 0; while (n < DC_MOST && n <= e && a[e - n] == a[pos - n]) n++; if (n >= 2 && n >= best) { best = n; *at = e + 1u; } } return best; }
int main(void) {
    static uint32_t t[4096]; int bad = 0; srand(5); dc_reset();
    for (int r = 0; r < 4000; r++) { const uint32_t pos = 1u + (uint32_t)rand() % 600u, v = r & 1 ? 4 : 60; for (uint32_t i = 0; i < pos; i++) t[i] = (uint32_t)rand() % v; if (pos > 40 && r % 3) { const uint32_t n = 2u + (uint32_t)rand() % (pos / 2u - 2u); memcpy(t + pos - n, t + (uint32_t)rand() % (pos - 2u * n + 1u), n * 4u); }
        const uint32_t known = r % 5 ? t[rand() % pos] : (uint32_t)rand() % v; uint32_t x = 0, y = 0; for (uint32_t i = pos; i < 4096; i++) t[i] = 7777; const uint32_t a = dc_find(t, pos, known, &x), b = plain(t, pos, known, &y); if (a != b || (a && x != y)) { if (!bad++) printf("find: %u at %u, should be %u at %u, text %u\n", a, x, b, y, pos); }
        uint32_t d[DR_M], like = 0; memset(d, 0xEE, sizeof d); if (r % 4 == 1) for (int c = 0; c < DC_N; c++) dc.hit[c] = dc.all[c]; /* sure of everything: guesses run up to the end of the text and past it */ const uint32_t k = dc_take(t, pos, known, 7, d, &like); for (uint32_t i = 0; i < k; i++) if (y + i > pos || d[i] != (y + i == pos ? known : t[y + i])) { if (!bad++) printf("take: token %u of %u\n", i, k); } if (k > 7) bad++;
        if (d[7] != 0xEEEEEEEE && !bad++) puts("take: wrote past the end"); if (!a && k) bad++; if (k) dc_learn(like, k, (uint32_t)rand() % (k + 1u)); for (int c = 0; c < DC_N; c++) if (!(dc.hit[c] >= 0 && dc.hit[c] <= dc.all[c] * (1 + 1e-12) && dc.all[c] < 40)) bad++; }
    printf(bad ? "FAIL %d\n" : "PASS\n", bad); return bad > 0;
}
