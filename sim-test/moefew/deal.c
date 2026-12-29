/* Host test of sc3_moe_few_deal.h: every piece once, in rising order for each share, never fewer than the four transfers that a share has under way, and even among the threads. gcc -O1 -Icandidate/engine/sc2/sc3_session_dsp sim-test/moefew/deal.c */
#include "sc3_moe_few_deal.h"
#include <stdio.h>
#include <string.h>
int main(void) {
    static const uint8_t on[3][8] = { { 0, 1, 2, 3, 2, 3, 1, 4 }, { 0, 1, 2, 3, 2, 3, 4, 5 }, { 0, 1, 2, 3, 4, 5, 6, 7 } }; int bad = 0; /* as sc3_p3_pool_init makes them, for five, six and eight threads */
    for (int c = 0; c < 4; c++) { struct sc3_few_deal d; const uint8_t *t = c < 3 ? on[c] : 0; few_deal_set(&d, t); uint32_t worst = 0, least = ~0u;
        if ((c >= 2) != !d.nt) { printf("FAIL threads, case %d\n", c); bad++; }
        for (uint32_t ne = 8; ne <= 64u; ne++) { uint8_t got[512] = { 0 }; uint32_t load[8] = { 0 }, n = 8u * ne, hi = 0, lo = ~0u;
            for (uint32_t s = 0; s < 8u; s++) { const uint32_t k = few_pieces(&d, s, n); if (k < 4u) { printf("FAIL %u pieces, share %u of %u\n", k, s, ne); bad++; } if (k < least) least = k;
                for (uint32_t i = 0; i < k; i++) { const uint32_t p = few_piece(&d, s, i); if (p >= n || got[p]++ || (i && p <= few_piece(&d, s, i - 1u))) { printf("FAIL piece %u of share %u, %u experts\n", i, s, ne); bad++; break; } if (!d.nt && (p & 7u) != s) bad++; }
                if (few_piece(&d, s, k) < n) { printf("FAIL share %u stops early, %u experts\n", s, ne); bad++; } if (t) load[t[s]] += k; }
            for (uint32_t p = 0; p < n; p++) bad += got[p] != 1u;
            for (uint32_t i = 0; i < 8u; i++) if (load[i]) { if (load[i] > hi) hi = load[i]; if (load[i] < lo) lo = load[i]; }
            if (t && hi - lo > worst) worst = hi - lo; }
        printf("case %d: threads %u, alone %u; pieces between the threads differ by at most %u, a share has at least %u\n", c, d.nt, d.ns, worst, least); if (worst > 2u) bad++; }
    puts(bad ? "FAIL" : "PASS"); return bad != 0; }
