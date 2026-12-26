/* The choice with 8-bit keys (sc3_qsa_q8) against the exact one of prep.py (in.bin), on real keys and queries. */
#include <stdio.h>
#include <string.h>
#include "sc3_qsa_q8.h"
#include "sc3_qsa_blocks.h"
unsigned long long hexagon_sim_read_pcycles(void);
#define NP 6784
#define A __attribute__((aligned(128)))
static float q[2][512] A, sc[NP] A, ex[2][NP] A; static uint16_t rows[NP][128] A; static uint8_t bl[NP / 32 * SC3_QSA8_BYTES] A, mine[2 * SC3_QSA8_BYTES] A, qp[SC3_QSA8_Q] A, qo[SC3_QSAB_Q] A; static uint16_t old[8 * 4096] A; static uint32_t near[SC3_QSA8_WORK] A, want[2][512], at[512], h[2];
#define RD(p, n) (fread(p, 1, n, f) == (n))
int main(void) {
    FILE *f = fopen("in.bin", "rb"); if (!f || !RD(h, 8) || h[0] > NP || !RD(rows, h[0] * 256u) || !RD(bl, h[1] * SC3_QSA8_BYTES) || !RD(q, 4096) || !RD(want, 4096)) return puts("FAIL no input"), 0; const uint32_t np = h[0]; for (int i = 0; i < 2; i++) if (!RD(ex[i], np * 4u)) return puts("FAIL short"), 0;
    int bad = 0; unsigned long long t0 = hexagon_sim_read_pcycles(); for (uint32_t p = 0; p < 40; p++) if (sc3_qsa8_put(mine, p, rows[p])) return puts("FAIL put"), 0; const unsigned long long cw = (hexagon_sim_read_pcycles() - t0) / 40;
    for (int k = 0; k < 33; k++) if (memcmp(mine + k * 128, bl + k * 128, 128) || memcmp(mine + SC3_QSA8_BYTES + k * 128, bl + SC3_QSA8_BYTES + k * 128, 32)) { printf("FAIL block vector %d differs\n", k); bad++; break; }
    uint16_t nan[128]; memcpy(nan, rows[0], 256); nan[77] = 0x7E00; if (sc3_qsa8_put(mine, 1, nan) != -55) { puts("FAIL NaN taken"); bad++; }
    for (uint32_t p = 0; p < 256; p++) sc3_qsab_put(old, p, rows[p]);
    for (int t = 0; t < 2; t++) { uint32_t d = 0, w = 0, r = 0; t0 = hexagon_sim_read_pcycles(); if (sc3_qsa8_query(q[t], qp)) return puts("FAIL query"), 0; unsigned long long t1 = hexagon_sim_read_pcycles(); sc3_qsa8_score(bl, h[1], qp, sc); unsigned long long t2 = hexagon_sim_read_pcycles(); 
        float off = 0; for (uint32_t p = 0; p < np; p++) { const float g = __builtin_fabsf(sc[p] - ex[t][p]); if (g > off) off = g; } const unsigned long long t4 = hexagon_sim_read_pcycles(); const int rc = sc3_qsa8_pick(sc, np, rows[0], 0, 0, 0, q[t], near, at, &d); unsigned long long t3 = hexagon_sim_read_pcycles();
        if (rc != 512) { printf("FAIL pick %d\n", rc); return 0; }
        for (int k = 0; k < 512; k++) { while (r < 512 && want[t][r] < at[k]) r++; if (r == 512 || want[t][r] != at[k]) w++; if (k && at[k] <= at[k - 1]) w += 1000; }
        printf("TIME query %llu, score %llu for 100 pools, choice %llu with %u exact, put %llu; off by %.3f\n", t1 - t0, (t2 - t1) * 100 / np, t3 - t4, d, cw, off); if (w || off > SC3_QSA8_BAND) { bad++; printf("FAIL query %d: %u other pools\n", t, w); } }
    { uint32_t sc3_qsa_pp_best(const float *, uint32_t, uint32_t *); t0 = hexagon_sim_read_pcycles(); const uint32_t g = sc3_qsa_pp_best(ex[0], np, at); printf("OLD choice %llu\n", hexagon_sim_read_pcycles() - t0); if (g != (np < 512 ? np : 512)) bad++; }
    sc3_qsab_query(q[0], qo); t0 = hexagon_sim_read_pcycles(); sc3_qsab_score((uint8_t *)old, 8, 256, qo, sc); printf("16-bit blocks %llu for 100 pools\n", (hexagon_sim_read_pcycles() - t0) * 100 / 256);
    puts(bad ? "FAIL" : "PASS"); return 0; }
