/* split_test.c: he_plan.h. Every layer in exactly one session, every session within its limits, the engram step's layer never first, no split with fewer sessions or a smaller
 * fullest session left out; the memory needed adds up. Build and run: gcc -O2 -Wall -Wextra -Icli/quasar -o T cli/quasar/test/split_test.c && ./T */
#include <stdio.h>
#include "he_plan.h"
static uint64_t seed = 7; static uint64_t rnd(uint64_t n) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed % n; }
static int bad; static long cuts, none;
#define OK(x) do { if (!(x)) { if (bad++ < 10) printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)
/* can n sessions hold layers from `a` on with at most z bytes each? By trying every cut, independent of hp_split */
static int fits(const struct hp_model *m, int a, int n, uint64_t rope, uint64_t batch, uint64_t z, int most) {
    static signed char seen[HP_LAYERS + 1][HP_SESSIONS + 1]; static int depth; if (!depth) memset(seen, 0, sizeof seen);
    if (a == HP_LAYERS) return n == 0;
    if (!n || (a && a == m->engram)) return 0;
    if (seen[a][n]) return seen[a][n] > 0;
    int r = 0; depth++; for (int e = a; e < HP_LAYERS && e < a + most && !r; e++) if (hp_session(m, a, e, rope, batch) <= z) r = fits(m, e + 1, n - 1, rope, batch, z, most);
    depth--; seen[a][n] = r ? 1 : -1; return r;
}
static void one(const struct hp_model *m, int want, uint64_t rope, uint64_t batch, uint64_t limit, int most) {
    int lo[HP_SESSIONS], hi[HP_SESSIONS]; uint64_t full = 0; const int n = hp_split(m, want, rope, batch, limit, most, lo, hi, &full); cuts++;
    if (!n) { none++; OK(full > limit); for (int k = want ? want : 2; k <= (want ? want : HP_SESSIONS); k++) OK(!fits(m, 0, k, rope, batch, limit, most)); return; }
    OK(n >= 2 && n <= HP_SESSIONS && (!want || n == want)); int next = 0; uint64_t top = 0;
    for (int k = 0; k < n; k++) { OK(lo[k] == next && hi[k] >= lo[k] && hi[k] - lo[k] < most); OK(!lo[k] || lo[k] != m->engram); const uint64_t z = hp_session(m, lo[k], hi[k], rope, batch); OK(z <= limit); if (z > top) top = z; next = hi[k] + 1; }
    OK(next == HP_LAYERS && top == full && !fits(m, 0, n, rope, batch, full - 1, most)); if (!want) for (int k = 2; k < n; k++) OK(!fits(m, 0, k, rope, batch, limit, most));
    for (int s = 0; s < 2; s++) { const struct hp_need q = hp_need(m, n, lo, hi, rope, 75000000, batch, s, 1000, 2000, 3000); uint64_t w = m->head, z = 0, all = 0; for (int b = 0; b < HP_LAYERS; b++) { w += m->w[b]; z += m->s[b]; }
        for (int k = 0; k < n; k++) all += hp_session(m, lo[k], hi[k], rope, 0);
        OK(q.weights == w && q.state == z + n * rope && q.batch == (s ? batch : n * batch + 1000) && q.weights + q.state + q.work == all + (s ? 1u : (unsigned)n) * 75000000ull && q.all == q.weights + q.state + q.work + q.batch + q.programs + q.spare + 5000); }
}
int main(void) {
    for (int t = 0; t < 4000; t++) {
        struct hp_model m = { .head = 200000000u + rnd(300000000), .big = 60000000u + rnd(80000000), .engram = t % 5 ? 1 : (int)rnd(41) - 1, .attention = 10 }; if (!m.engram) m.engram = -1;
        const uint64_t mid = 150000000u + rnd(450000000), ctx = rnd(3) ? 6000000 : rnd(400000000); for (int b = 0; b < HP_LAYERS; b++) { m.w[b] = mid + rnd(mid / (1 + rnd(8))); m.s[b] = b % 4 == 3 ? ctx : 2200000; }
        one(&m, t % 3 ? 0 : 2 + (int)rnd(9), rnd(2) ? 1048576 : 30000000, rnd(4) * 180000000, 2850000000ull, t % 7 ? 20 : 4 + (int)rnd(4));
    }
    printf("SPLIT %ld plans, %ld of them impossible: %s\n", cuts, none, bad ? "FAIL" : "PASS"); return bad != 0;
}
