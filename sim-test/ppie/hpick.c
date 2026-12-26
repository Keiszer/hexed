/* The choice with scores from HMX (sc3_pp_pick.inc; HMX in software) against the one-token step's choice (sc3_qsa8_pick). NP pools of DIST different rows (few: many exact
 * ties), MT tokens up to the last pool or from position AT on; the eight threads take turns in a random order. CAND65: too many ties, -65 is wanted */
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include "sc3_pp_ie.h"
#include "sc3_qsa_blocks.h"
#include "sc3_qsa_q8.h"
#include "sc3_qwen4_indexer_hvx.h"
unsigned long long hexagon_sim_read_pcycles(void);
#define A __attribute__((aligned(128)))
void sc3_qsa_opt_f32_to_f16(const float *in, uint16_t *out);
static uint8_t *vt, cand[MT + 1][SC3_PPE_HP_CAND_B] A; static uint16_t rows[DIST][128] A, plain[NP][128] A;
static float q[MT * 512] A, all[NP + 32] A; static uint32_t list[MT * 512] A, meta[NP * 8 + 32] A; static struct sc3_ppe o; static unsigned long long hmx, busy;
static unsigned long long x = 88172645463325252ull + SEED; static uint32_t rnd(void) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t)(x >> 20); } static float rf(void) { return (float)(int32_t)(rnd() << 4) * 0x1p-31f; }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (*(const uint32_t *)scl != 0x3C00u || mt != 1 || kt != 4) { printf("FAIL product\n"); __builtin_trap(); }
    for (uint32_t r = 0; r < 32; r++) { const uint16_t *a = (const uint16_t *)act + r / 2 * 64 + (r & 1);
        for (uint32_t n = 0; n < nt; n++) { HVX_Vector s = Q6_V_vzero(); const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s = Q6_Vsf_vdmpyacc_VsfVhfVhf(s, v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16));
            float f[32] A; *(HVX_Vector *)f = s; __fp16 *d = (__fp16 *)(out + n * 2048) + r / 2 * 64 + (r & 1); for (int j = 0; j < 32; j++) d[2 * j] = (__fp16)f[j]; } }
    hmx += hexagon_sim_read_pcycles() - t0; }
/* transfers of a thread are done when it asks for them, not before */
static struct { uint8_t *d; const uint8_t *s; size_t n, ss, ds, rows; } mv[8][256]; static unsigned mi[8], mo[8];
bool sim_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t rows) { const unsigned t = (unsigned)(uintptr_t)r - 1; if (mi[t] - mo[t] >= 255) return false; const unsigned k = mi[t]++ % 256; mv[t][k].d = (uint8_t *)(uintptr_t)d; mv[t][k].s = (const uint8_t *)(uintptr_t)s; mv[t][k].n = n; mv[t][k].ss = ss; mv[t][k].ds = ds; mv[t][k].rows = rows; if (ss >= 1u << 24) printf("FAIL stride\n"); memset((void *)(uintptr_t)d, 0x55, n); return true; }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { return sim_push2d(r, d, s, n, n, n, 1); }
int sim_pop(dma_ring *r, uint64_t us) { const unsigned t = (unsigned)(uintptr_t)r - 1; if (mi[t] == mo[t]) return 0; const unsigned k = mo[t]++ % 256; for (size_t i = 0; i < mv[t][k].rows; i++) memcpy(mv[t][k].d + i * mv[t][k].ds, mv[t][k].s + i * mv[t][k].ss, mv[t][k].n); return 1; }
unsigned int sim_dmpoll(void) { return 0; }
static int phase(uint32_t p) { o.phase = p; atomic_store(&o.next, 0u); atomic_store(&o.err, 0); int rc = 0; if (p != SC3_PPE_IDX_HSCORE) { for (uint32_t t = 0; t < 8 && !rc; t++) rc = sc3_ppe_share(&o, 7 - t); return rc; }
    sc3_ppe_score_reset(&o); uint32_t left = 255, idle = 0, slow = 7, hold = rnd() >> 5 & 127; const unsigned long long t0 = hexagon_sim_read_pcycles(), h0 = hmx;
    while (left) { if (!hold--) { slow = rnd() >> 9 & 7; hold = rnd() >> 5 & 127; } /* one thread falls behind for a while */ const uint32_t t = rnd() >> 7 & 7; if (!(left >> t & 1) || (t == slow && left != 1u << t)) continue; const int r = sc3_ppe_score_poll(&o, (dma_ring *)(uintptr_t)(t + 1), t); if (r < 0) return r; if (r == 2) left &= ~(1u << t); if (r) idle = 0; else if (++idle > 4000) { printf("FAIL stands still\n"); return -38; } }
    busy += hexagon_sim_read_pcycles() - t0 - (hmx - h0); return atomic_load(&o.err); }
int main(void) { { unsigned int vb; asm volatile("r0 = cfgbase\n r0 = asl(r0, #5)\n r1 = #0x38\n r0 = memw_phys(r1, r0)\n %0 = asl(r0, #16)" : "=r"(vb) :: "r0", "r1"); vt = (uint8_t *)(uintptr_t)vb; for (int i = 0; i < 2; i++) add_translation_fixed(1 + i, (void *)(uintptr_t)(vb + i * 0x400000u), (void *)(uintptr_t)(vb + i * 0x400000u), 6, 7); } /* the simulator's VTCM: gather works nowhere else, and it has only 2 MB: portions of up to 1,024 pools, or all scores come out as 0 */
    int bad = 0, lists = 0; static float f[128] A; for (int i = 0; i < DIST; i++) { for (int k = 0; k < 128; k++) f[k] = 1.7f * rf(); sc3_qsa_opt_f32_to_f16(f, rows[i]); }
    for (uint32_t p = 0; p < NP; p++) { const uint32_t w = DIST < NP ? rnd() % DIST : p; memcpy(plain[p], rows[w], 256); }
    for (uint32_t i = 0; i < NP * 4; i++) meta[2 * i] = meta[2 * i + 1] = i;
    memset(vt, 0xFF, SC3_PPE_HP_VTCM + 128); memset(cand, 0xA5, sizeof cand); o.vtcm = vt; o.M = MT; o.pos = AT; o.pools = plain[0]; o.cand = cand; o.meta = meta; o.q = q; o.list = list; o.t0 = o.pos < 2051 ? 2051 - o.pos : 0; for (int i = 0; i < MT * 512; i++) q[i] = rf(); memset(list, 255, sizeof list);
    const uint32_t np = (o.pos + MT) / 4; int rc = 0;
    o.ways = (np + SC3_PPE_HP_POOLS - 1) / SC3_PPE_HP_POOLS; for (o.round = 0; !rc && (!o.round || (o.round == 1 && atomic_load(&o.again))); o.round++) for (o.base = 0; o.base < np && !rc; o.base += SC3_PPE_HP_POOLS) if (!(rc = phase(SC3_PPE_IDX_HK))) rc = phase(SC3_PPE_IDX_HSCORE);
    for (int t = 0; t < 8 && !rc; t++) if (mi[t] != mo[t]) printf("FAIL %u transfers left\n", mi[t] - mo[t]);
    printf("ways %u, %u tokens again\n", o.ways, atomic_load(&o.again));
    for (uint32_t t = o.t0; t < MT; t++) { uint32_t *l = list + t * 512; for (int i = 1; i < 512; i++) { const uint32_t v = l[i]; int k = i; for (; k && l[k - 1] > v; k--) l[k] = l[k - 1]; l[k] = v; } } /* a set */
    for (int i = 0; i < 128; i++) if (vt[SC3_PPE_HP_VTCM + i] != 0xFF || cand[MT][i] != 0xA5) { printf("FAIL wrote past the end\n"); return 0; }
#ifdef CAND65
    printf(rc == -65 ? "PASS refused\n" : "FAIL rc %d\n", rc); return 0;
#endif
    if (rc) { printf("FAIL rc %d\n", rc); return 0; } printf("cycles %llu a token on vector threads\n", busy / (MT - o.t0));
    static uint8_t k8[(NP / 32 + 1) * SC3_QSA8_BYTES] A, q8[SC3_QSA8_Q] A; static uint32_t near[SC3_QSA8_WORK] A, at[512]; for (uint32_t p = 0; p < NP; p++) if (sc3_qsa8_put(k8, p, plain[p])) return puts("FAIL put"), 0;
    for (uint32_t t = o.t0; t < MT; t++) { const uint32_t v = o.pos + t + 1, n = v / 4; uint32_t exact; if (sc3_qsa8_query(q + t * 512, q8)) return puts("FAIL query"), 0; sc3_qsa8_score(k8, (n + 31) / 32, q8, all); /* the one-token step */
        if (sc3_qsa8_pick(all, n, plain[0], 0, 0, 0, q + t * 512, near, at, &exact) != 512) return puts("FAIL one token"), 0;
        int d = 0; for (int k = 0; k < 512; k++) d += list[t * 512 + k] != at[k]; lists++; if (d && bad++ < 3) printf("FAIL position %u: %d of 512 differ\n", v - 1, d); }
    printf("%s %d lists, %d wrong\n", bad ? "FAIL" : "PASS", lists, bad); return 0; }
