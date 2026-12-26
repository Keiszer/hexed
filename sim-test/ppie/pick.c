/* The choice in portions (IDX_PW, IDX_PICK) against one score of all pools and the one-token step's choice. Keys from few different rows: many exact ties */
#include <stdio.h>
#include <string.h>
#include "sc3_pp_ie.h"
#include "sc3_qsa_blocks.h"
#include "sc3_qsa_q8.h"
#include "sc3_qwen4_indexer_hvx.h"
unsigned long long hexagon_sim_read_pcycles(void);
#define NP 1700
#define MT 3
#define A __attribute__((aligned(128)))
void sc3_qsa_opt_f32_to_f16(const float *in, uint16_t *out);
#ifndef JUNK
#define JUNK 0xA5 /* what an earlier step or another program left in fast memory */
#endif
static uint8_t vt[SC3_PPE_PICK_VTCM] __attribute__((aligned(65536))); static uint16_t pools[(NP / 32 + 1) * 4096] A, rows[300][128] A;
#ifdef SC3_QWEN4_QSA_Q8
static uint16_t plain[NP][128] A; static uint8_t k8[(NP / 32 + 1) * SC3_QSA8_BYTES] A;
#endif
static uint8_t pad_ A; static float q[2 * MT * 512] A, all[NP + 32] A; static uint32_t list[MT * 512] A, meta[NP * 8 + 32] A, sel[2100] A; static uint8_t pq[SC3_QSAB_Q] A;
static unsigned long long x = 88172645463325252ull; static uint32_t rnd(void) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t)(x >> 20); } static float rf(void) { return (float)(int32_t)(rnd() << 4) * 0x1p-31f; }
static struct sc3_ppe o;
static int phase(uint32_t p) { o.phase = p; atomic_store(&o.next, 0u); atomic_store(&o.err, 0); int rc = 0; for (uint32_t t = 0; t < 8 && !rc; t++) rc = sc3_ppe_share(&o, 7 - t); return rc; }
int main(void) {
    int bad = 0, lists = 0; static float f[128] A; for (int i = 0; i < 300; i++) { for (int k = 0; k < 128; k++) f[k] = 1.7f * rf(); sc3_qsa_opt_f32_to_f16(f, rows[i]); }
    for (uint32_t p = 0; p < NP; p++) { const uint32_t w = rnd() % 300; sc3_qsab_put(pools, p, rows[w]);
#ifdef SC3_QWEN4_QSA_Q8
        memcpy(plain[p], rows[w], 256); if (sc3_qsa8_put(k8, p, rows[w])) return puts("FAIL put"), 0;
#endif
    }
    for (uint32_t i = 0; i < NP * 4; i++) meta[2 * i] = meta[2 * i + 1] = i;
    static const uint32_t at[] = { 4 * NP - MT, 4 * 2 * SC3_PPE_PICK_POOLS + 1, 2050 }; /* in the last portion; over a border; the first choice */
    for (int c = WHERE; c <= WHERE; c++) {
        memset(vt, JUNK, sizeof vt); memset(&o, 0, sizeof o); o.vtcm = vt; o.M = MT; o.pos = at[c]; o.pools = pools;
#ifdef SC3_QWEN4_QSA_Q8
        o.pools = plain[0]; o.k8 = k8;
#endif
        o.meta = meta; o.q = q; o.list = list; o.t0 = o.pos < 2051 ? 2051 - o.pos : 0; for (int i = 0; i < MT * 512; i++) q[i] = rf(); memset(list, 255, sizeof list);
        const uint32_t np = (o.pos + MT) / 4; int rc = 0; const unsigned long long t0 = hexagon_sim_read_pcycles();
        for (o.base = 0; o.base < np && !rc; o.base += SC3_PPE_PICK_POOLS) if (!(rc = phase(SC3_PPE_IDX_PW))) rc = phase(SC3_PPE_IDX_PICK);
        printf("cycles %llu a token\n", (hexagon_sim_read_pcycles() - t0) / MT); if (rc) { printf("FAIL rc %d\n", rc); return 0; }
        for (uint32_t t = o.t0; t < MT; t++) { const uint32_t v = o.pos + t + 1, n = v / 4; struct sc3_qsa_state st = { .valid = v }; sc3_qsab_query(q + t * 512, pq); if (sc3_qsab_score((uint8_t *)pools, (n + 31) / 32, n, pq, all)) { printf("FAIL score\n"); return 0; }
            const struct sc3_qsa_job j = { .n_pools = n, .st = &st, .capacity = NP * 4, .meta = meta, .scores = all, .sel = sel }; if ((rc = sc3_qsa_hvx_finish(&j))) { printf("FAIL finish %d\n", rc); return 0; }
            int d = 0; for (int k = 0; k < 512; k++) d += list[t * 512 + k] * 4 != sel[4 * k]; lists++; if (d) { bad++; printf("FAIL position %u: %d of 512 differ\n", v - 1, d); } } }
    printf("%s %d lists\n", bad ? "FAIL" : "PASS", lists); return 0; }
