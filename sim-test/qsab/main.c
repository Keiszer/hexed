/* Pooled keys in blocks: scores against the exact ones in double precision and against today's worker, cycles of both, choice of 512. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_indexer_hvx.h"
#include "sc3_qsa_blocks.h"
#define A __attribute__((aligned(4096)))
#define P 263u /* the last block holds 7; small, since the exact sums are slow in the simulator */
#define RANK 64
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
static uint16_t rows[P * 128] A, back[128] A, blk[(P + 31) / 32 * 4096] A; static float q[512] A, deal[512] A, so[P + 32] A, sn[P + 64] A; static uint8_t qs[SC3_QSAB_Q] A;
static uint32_t S = 12345; static float u(void) { S ^= S << 13; S ^= S >> 17; S ^= S << 5; return (int32_t)S / 2147483648.0f; }
static double hf(uint16_t h) { const int e = h >> 10 & 31, m = h & 1023; const double v = e ? ldexp(1024 + m, e - 25) : ldexp(m, -24); return h >> 15 ? -v : v; }
static int cmp(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x < y) - (x > y); }
int main(int ac, char **av) {
    int bad = 0; S += 7919u * (uint32_t)(ac > 1 ? atoi(av[1]) : 0); SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    static float f[128] A; for (uint32_t p = 0; p < P; p++) { for (int i = 0; i < 128; i++) f[i] = u() * 1.7f; sc3_qsa_opt_f32_to_f16(f, rows + p * 128); sc3_qsab_put(blk, p, rows + p * 128); }
    for (uint32_t p = 0; p < P; p += 19) { sc3_qsab_get(blk, p, back); if (memcmp(back, rows + p * 128, 256)) { printf("FAIL stored pool %u\n", (unsigned)p); bad = 1; } }
    for (int i = 0; i < 512; i++) q[i] = u() * 1.7f;
    for (int h = 0; h < 4; h++) for (int i = 0; i < 128; i += 64) for (int k = 0; k < 32; k++) { deal[h * 128 + i + k] = q[h * 128 + i + 2 * k]; deal[h * 128 + i + 32 + k] = q[h * 128 + i + 2 * k + 1]; }
    struct sc3_qsa_job j = { .pools = rows, .n_pools = P, .q_deal = deal, .scores = so }; unsigned long long t0 = hexagon_sim_read_pcycles(); if (sc3_qsa_hvx_score_worker(&j, 0, 1)) { printf("FAIL old worker\n"); bad = 1; } const unsigned long long t1 = hexagon_sim_read_pcycles();
    sc3_qsab_query(q, qs); const unsigned long long t2 = hexagon_sim_read_pcycles(); if (sc3_qsab_score((uint8_t *)blk, (P + 31) / 32, P, qs, sn)) { printf("FAIL new worker\n"); bad = 1; } const unsigned long long t3 = hexagon_sim_read_pcycles();
    double eo = 0, en = 0; for (uint32_t p = 0; p < P; p++) { double s = 0; for (int h = 0; h < 4; h++) { double d = 0; for (int i = 0; i < 128; i++) d += (double)q[h * 128 + i] * hf(rows[p * 128 + i]); if (d > 0) s += d; } s /= sqrt(128.0); eo = fmax(eo, fabs(so[p] - s)); en = fmax(en, fabs(sn[p] - s)); }
    static float a[P], b[P]; memcpy(a, so, sizeof a); memcpy(b, sn, sizeof b); qsort(a, P, 4, cmp); qsort(b, P, 4, cmp); int other = 0; for (uint32_t p = 0; p < P; p++) other += (so[p] >= a[RANK - 1]) != (sn[p] >= b[RANK - 1]);
    printf("cycles a pool: old %.1f, new %.1f, preparing a query %llu | largest error old %.2g, new %.2g, score at the rank %.3f | choice differs at %d of %u\n", (double)(t1 - t0) / P, (double)(t3 - t2) / P, t2 - t1, eo, en, a[RANK - 1], other, (unsigned)P);
    if (en > 2e-3 || other > 2) { printf("FAIL scores\n"); bad = 1; }
    uint32_t keep = ((uint32_t *)blk)[5]; ((uint32_t *)blk)[5] = 0x7E007E00u; if (sc3_qsab_score((uint8_t *)blk, (P + 31) / 32, P, qs, sn) != -55) { printf("FAIL NaN accepted\n"); bad = 1; } ((uint32_t *)blk)[5] = keep;
    ((uint32_t *)blk)[(P / 32) * 2048 + 31] = 0x7E007E00u; if (sc3_qsab_score((uint8_t *)blk, (P + 31) / 32, P, qs, sn)) { printf("FAIL unused pool looked at\n"); bad = 1; }
    printf("%s\n", bad ? "FAIL" : "PASS"); return bad;
}
