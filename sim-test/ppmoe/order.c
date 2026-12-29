/* the experts' order of results for up to 16,384 tokens, against qsort; as in sort_count, sort_plan and sort_place */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef SC3_PPM_HVX
#define SC3_PPM_HVX 7u
#endif
#define SC3_PPM_MAX_M 16384u
#define SC3_PPM_ENT 9u
#define SC3_PPM_TOPK 8u
#define SC3_PPM_MAX_E 256u
#define SC3_PPM_SUMS 8u
struct sc3_ppm { uint32_t M, *ids, *list, *where; };
#include "order.inc"
static uint32_t ids[16384 * 8], list[16384 * 9], where[16384 * 9], ref[16384 * 9];
static int cmp(const void *a, const void *b) { const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return (x > y) - (x < y); }
int main(void) { uint32_t top = 0, bad = 0; const uint32_t Ms[] = { 16384, 16383, 16382, 12290, 8192, 8191, 4096, 40, 9 };
    for (int k = 0; k < 3; k++) for (unsigned c = 0; c < sizeof Ms / sizeof *Ms; c++) { const uint32_t M = Ms[c]; srand(c + 100 * k);
        for (uint32_t t = 0; t < M; t++) for (uint32_t i = 0; i < 8; i++) { uint32_t e, j; do { e = k == 0 ? rand() % 256 : k == 1 ? 248 + rand() % 8 : rand() % 16 * (rand() % 17); for (j = 0; j < i && ids[t * 8 + j] != e; j++); } while (e > 255 || j < i); ids[t * 8 + i] = e; }
        uint32_t at[257] = { 0 }; for (uint32_t i = 0; i < M * 8; i++) at[ids[i] + 1]++; for (int e = 0; e < 256; e++) at[e + 1] += at[e];
        for (uint32_t t = 0; t < M; t++) { for (uint32_t i = 0; i < 8; i++) where[t * 9 + i] = at[ids[t * 8 + i]]++; where[t * 9 + 8] = M * 8 + t; }
        memcpy(ref, where, sizeof ref); struct sc3_ppm o = { M, ids, list, where };
        for (uint32_t tid = 0; tid < SC3_PPM_HVX; tid++) { const uint32_t t0 = M * tid / SC3_PPM_HVX, m = M * (tid + 1) / SC3_PPM_HVX - t0; if (!m) continue; const uint32_t *w = order_rows(&o, t0, m);
            for (uint32_t g = 0; g * 8 < m; g++) { const uint32_t n = m - g * 8 < 8 ? m - g * 8 : 8; uint32_t want[64]; for (uint32_t i = 0; i < n; i++) for (uint32_t r = 0; r < 8; r++) { const uint32_t p = ref[(t0 + g * 8 + i) * 9 + r]; if (p > top) top = p; want[i * 8 + r] = p << 6 | (i * 8 + r); }
                qsort(want, n * 8, 4, cmp); bad += memcmp(want, w + g * 64, n * 32) != 0; } } }
    printf("%u vector units: highest place %u, groups in a wrong order %u: %s\n", SC3_PPM_HVX, top, bad, bad ? "FAIL" : "PASS"); return bad != 0; }
