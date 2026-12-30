/* again_test.c: dc_find, dc_take and dc_learn of cli/quasar/he_draft.h against a plain search, on random texts with repeats. gcc -O2 -DTEST -o t sim-test/df2/again_test.c && ./t [FAULT] */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
enum { DR_M = 8 };
static struct { uint32_t most; } dr = { 5 }; static struct { void *v; } he; static int he_vocab_is_eog(void *v, uint32_t x) { (void)v; return x == 9999; }
static int g_near_dsp = 81; /* the prices of the X2 Elite */
#include "again_part.h"
static uint32_t plain(const uint32_t *t, uint32_t pos, uint32_t known, uint32_t *at) { /* every place, every length, from the first on; the text with known at its end */
    static uint32_t a[4096]; memcpy(a, t, pos * 4u); a[pos] = known; uint32_t best = 0;
    for (uint32_t e = 1; e < pos; e++) { uint32_t n = 0; while (n < DC_MOST && n <= e && a[e - n] == a[pos - n]) n++; if (n >= 2 && n >= best) { best = n; *at = e + 1u; } } return best; }
/* dc_go in plain words: with j more guesses behind the k there are, tokens gained f, f g, f g g ... (g: how often guesses stay in this answer), paid in the ms a token takes lately; is there a j that pays? */
static int plain_go(double f, int k, int most, double ms, double g) {
    static const double T[] = { 0, 22.6, 31.6, 35.0, 38.3, 42.2, 45.2, 49.6, 56. };
    for (int j = 1; k + j <= most; j++) { double gain = 0, x = f; for (int i = 0; i < j; i++) { gain += x; x *= g; } if (gain * ms >= T[k + j + 1] - T[k + 1] + .1 * j) return 1; } return 0; }
int main(void) {
    static uint32_t t[4096]; int bad = 0; srand(5); dc_reset();
    { const char *e = getenv("QUASAR_DRAFT_RULE"); if (dc_rule != (e ? atoi(e) : 0) && !bad++) printf("rule %d\n", dc_rule); }
    int yes = 0, all = 0; for (int r = 0; r < 20000; r++) { const double ms = 8 + rand() % 200 / 10., f = rand() % 1001 / 1000.; const int most = 1 + rand() % 7, k = rand() % most; dc.sgot = 1 + rand() % 50; dc.scost = ms * dc.sgot; dc.tried = rand() % 34; dc.was = dc.tried * (rand() % 101) / 100.; const double g = (dc.was + 8.4) / (dc.tried + 12);
        const int a = dc_go(f, (uint32_t)k, (uint32_t)most), b = plain_go(f, k, most, ms * (1 - 1e-12), g), c = plain_go(f, k, most, ms * (1 + 1e-12), g); all++; yes += a; if (a != b && a != c && !bad++) printf("go: %d after %d of %d, f %.3f, %.1f ms a token\n", a, k, most, f, ms); }
    if ((yes < all / 10 || yes > all * 9 / 10) && !bad++) printf("go: %d of %d, no test\n", yes, all);
    dc_reset(); { const double c[3] = { .5, .5, .5 }; for (int i = 0; i < 400; i++) dc_judged(c, 3, 3); const double up = dc_sure(.4); for (int i = 0; i < 400; i++) dc_judged(c, 3, 0); const double down = dc_sure(.4); /* all stayed, then none; 1/.03 guesses count, and 12 more as they were thought */
      const double n = 1 / .03, x = .4 * (n + 12) / (.5 * n + 12); if ((fabs(up - x) > .01 || down > .2) && !bad++) printf("sure: %.3f %.3f, should be %.3f\n", up, down, x); }
    dc_reset();
    for (int r = 0; r < 4000; r++) { const uint32_t pos = 1u + (uint32_t)rand() % 600u, v = r & 1 ? 4 : 60; for (uint32_t i = 0; i < pos; i++) t[i] = (uint32_t)rand() % v; if (pos > 40 && r % 3) { const uint32_t n = 2u + (uint32_t)rand() % (pos / 2u - 2u); memcpy(t + pos - n, t + (uint32_t)rand() % (pos - 2u * n + 1u), n * 4u); }
        const uint32_t known = r % 5 ? t[rand() % pos] : (uint32_t)rand() % v; uint32_t x = 0, y = 0; for (uint32_t i = pos; i < 4096; i++) t[i] = 7777; const uint32_t a = dc_find(t, pos, known, &x), b = plain(t, pos, known, &y); if (a != b || (a && x != y)) { if (!bad++) printf("find: %u at %u, should be %u at %u, text %u\n", a, x, b, y, pos); }
        uint32_t d[DR_M], like = 0; memset(d, 0xEE, sizeof d); if (r % 4 == 1) for (int c = 0; c < DC_N; c++) dc.hit[c] = dc.all[c]; /* sure of everything: guesses run up to the end of the text and past it */ const uint32_t k = dc_take(t, pos, known, 7, d, &like); for (uint32_t i = 0; i < k; i++) if (y + i > pos || d[i] != (y + i == pos ? known : t[y + i])) { if (!bad++) printf("take: token %u of %u\n", i, k); } if (k > 7) bad++;
        if (d[7] != 0xEEEEEEEE && !bad++) puts("take: wrote past the end"); if (!a && k) bad++; if (k) dc_learn(like, k, (uint32_t)rand() % (k + 1u)); for (int c = 0; c < DC_N; c++) if (!(dc.hit[c] >= 0 && dc.hit[c] <= dc.all[c] * (1 + 1e-12) && dc.all[c] < 40)) bad++; }
    printf(bad ? "FAIL %d\n" : "PASS\n", bad); return bad > 0;
}
