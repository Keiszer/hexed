/* order.c: sort_all and order_rows of sc3_pp_moe.c (cut out by order.sh) for random choices of experts, every thread's part against a plain sort. */
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define DIE(...) do { printf("FAIL "); printf(__VA_ARGS__); printf("\n"); exit(1); } while (0)
#define HVX_Vector int
typedef struct dma_ring dma_ring;
#define __fp16 uint16_t
#include "order_h.h"
static inline uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
#define INTS(o) 1
#define INL static inline
#include "order_body.inc"
/* the same by one thread, plainly: the engine must give exactly these lists and passes */
static void plain(const struct sc3_ppm *o, uint32_t *list, uint32_t *where, struct sc3_ppm_pass *ps, uint32_t *np) {
    const uint32_t E = o->n_exp; uint32_t at[SC3_PPM_MAX_E + 2u] = { 0 }, set = 0; for (uint32_t i = 0; i < o->M * 8u; i++) at[o->ids[i] + 1u]++;
    at[E + 1u] = o->M; for (uint32_t e = 0; e <= E; e++) at[e + 1u] += at[e]; *np = 0;
    for (uint32_t e = 0; e <= E; set += at[e + 1u] > at[e], e++) for (uint32_t f = at[e]; f < at[e + 1u]; f += SC3_PPM_ROWSI) ps[(*np)++] = (struct sc3_ppm_pass){ e, f, le(SC3_PPM_ROWSI, at[e + 1u] - f), set };
    for (uint32_t t = 0; t < o->M; t++) for (uint32_t k = 0; k < SC3_PPM_ENT; k++) { const uint32_t e = k < 8u ? o->ids[t * 8u + k] : E, q = at[e]++; list[q] = t; where[t * SC3_PPM_ENT + k] = q; }
}
static int up(const void *a, const void *b) { const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return x < y ? -1 : x > y; }
int main(int ac, char **av) {
    const uint32_t M = (uint32_t)atoi(av[1]), E = 256; static struct sc3_ppm o; srand((unsigned)atoi(av[2])); const int kind = atoi(av[3]);
    o.M = M; o.n_exp = E; o.ids = malloc(M * 32u); o.list = malloc(M * 36u); o.where = malloc(M * 36u); o.pass = malloc(SC3_PPM_MAX_PASS(M) * sizeof *o.pass);
    for (uint32_t t = 0; t < M; t++) for (int k = 0; k < 8; k++) { again:; const uint32_t e = kind && rand() % 4 ? (uint32_t)rand() % 12u : (uint32_t)rand() % E; for (int q = 0; q < k; q++) if (((uint32_t *)o.ids)[t * 8 + q] == e) goto again; ((uint32_t *)o.ids)[t * 8 + k] = e; }
    if (sort_all(&o)) DIE("sort"); if (o.np > SC3_PPM_MAX_PASS(M)) DIE("%u passes", o.np); uint32_t *truth = malloc(M * 36u), *li = malloc(M * 36u), np = 0, sum = 0; struct sc3_ppm_pass *ps = calloc(SC3_PPM_MAX_PASS(M), sizeof *ps); plain(&o, li, truth, ps, &np);
    if (np != o.np) DIE("%u passes, not %u", o.np, np); if (memcmp(li, o.list, M * 36u) || memcmp(truth, o.where, M * 36u)) DIE("another order"); for (uint32_t p = 0; p < np; p++) if (ps[p].e != o.pass[p].e || ps[p].first != o.pass[p].first || ps[p].n != o.pass[p].n || ps[p].set != o.pass[p].set) DIE("pass %u differs", p);
    for (uint32_t p = 0; p < o.np; p++) sum += o.pass[p].n; if (sum != M * 9u) DIE("%u results", sum);
    for (uint32_t tid = 0; tid < SC3_PPM_HVX; tid++) { const uint32_t t0 = M * tid / SC3_PPM_HVX, m = M * (tid + 1u) / SC3_PPM_HVX - t0; if (!m) continue; const uint32_t *w = order_rows(&o, t0, m);
        for (uint32_t g = 0; g * SC3_PPM_SUMS < m; g++) { const uint32_t f = g * SC3_PPM_SUMS, n = le(SC3_PPM_SUMS, m - f); uint32_t want[64]; for (uint32_t i = 0; i < n * 8u; i++) want[i] = truth[(t0 + f + i / 8u) * 9u + i % 8u] << 6 | i; qsort(want, n * 8u, 4, up);
            if (memcmp(want, w + g * SC3_PPM_SUMS * 8u, n * 32u)) DIE("%u tokens, thread %u, group %u in another order", M, tid, g); } }
    printf("PASS %u tokens, %u passes\n", M, o.np); return 0; }
