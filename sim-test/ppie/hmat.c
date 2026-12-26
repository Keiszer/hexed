/* Keys and queries of a batch from HMX (IDX_HW, IDX_HMAT; HMX in software) against sc3_qsa_pp_key and sc3_qsa_pp_query. MT tokens from AT on; INFTY: token MT / 2 has an infinity, -55 is wanted */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "sc3_pp_ie.h"
#include "sc3_qwen4_indexer_hvx.h"
unsigned long long hexagon_sim_read_pcycles(void);
#define A __attribute__((aligned(128)))
void sc3_pp_to_sf(float *to, const __fp16 *from);
static uint8_t vt[SC3_PPE_HP_VTCM + 128] __attribute__((aligned(65536))); static uint16_t wk[128 * 2048] A, wq[512 * 2048] A, raw[(AT + MT + 1) * 128] A, one[128] A; static __fp16 in[MT * 2048] A; static float q[MT * 512 + 32] A, q1[512] A, f[2048] A, qn[128] A, rope[(AT + MT) * 64] A;
static uint16_t raw0[sizeof raw / 2] A; static float q0[sizeof q / 4] A; static uint32_t dummy[32] A; static struct sc3_ppe o; static int quick = MT > 60; /* long cases test the order only */ static unsigned long long hmx, busy; static unsigned long long x = 88172645463325252ull; static uint32_t rnd(void) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t)(x >> 20); } static float rf(void) { return (float)(int32_t)(rnd() << 4) * 0x1p-31f; }
static uint16_t bf(float v) { uint32_t u; memcpy(&u, &v, 4); return (uint16_t)(u >> 16); }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (*(const uint32_t *)scl != 0x3C00u || mt != 1 || kt != 64) { printf("FAIL product\n"); __builtin_trap(); }
    if (quick) { memcpy(out, act, nt * 2048); return; } /* for the order: results that depend on the inputs only */
    for (uint32_t r = 0; r < 32; r++) { const uint16_t *a = (const uint16_t *)act + r / 2 * 64 + (r & 1);
        for (uint32_t n = 0; n < nt; n++) { HVX_Vector s = Q6_V_vzero(); const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s = Q6_Vsf_vdmpyacc_VsfVhfVhf(s, v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16));
            float g[32] A; *(HVX_Vector *)g = s; __fp16 *d = (__fp16 *)(out + n * 2048) + r / 2 * 64 + (r & 1); for (int j = 0; j < 32; j++) d[2 * j] = (__fp16)g[j]; } }
    hmx += hexagon_sim_read_pcycles() - t0; }
/* the phase once. PASS 0: threads by turns; others: in a random order, and one of them, HMX first, falls far behind for a while */
static int run(int pass) {
    atomic_store(&o.next, 0u); atomic_store(&o.err, 0); sc3_ppe_score_reset(&o); o.phase = SC3_PPE_IDX_HMAT; uint32_t left = 255, idle = 0, slow = 7, hold = pass * 37 % 300, turn = 0; hmx = 0; const unsigned long long t0 = hexagon_sim_read_pcycles();
    while (left) { uint32_t t = turn++ & 7; if (pass) { if (!hold) { slow = rnd() >> 9 & 7; hold = rnd() >> 5 & 127; } else hold--; t = rnd() >> 7 & 7; if (t == slow && left != 1u << t && idle < 2000) { idle++; continue; } } if (!(left >> t & 1)) continue;
        const int r = sc3_ppe_mat_poll(&o, t); if (r < 0) return r; if (r == 2) left &= ~(1u << t); if (r) idle = 0; else if (++idle > 9000) return -38; }
    busy = hexagon_sim_read_pcycles() - t0 - hmx; return 0; }
int main(void) {
    for (int i = 0; i < 128 * 2048; i++) wk[i] = bf(.05f * rf()); for (int i = 0; i < 512 * 2048; i++) wq[i] = bf(.05f * rf()); for (int i = 0; i < MT * 2048; i++) in[i] = (__fp16)(2.f * rf()); for (int i = 0; i < 128; i++) qn[i] = 1.f + .3f * rf();
    for (int p = AT; p < AT + MT; p++) for (int i = 0; i < 32; i++) { const float a = p * powf(1e-4f, i / 32.f); rope[p * 64 + i] = cosf(a); rope[p * 64 + 32 + i] = sinf(a); }
#ifdef INFTY
    ((uint16_t *)in)[MT / 2 * 2048 + 77] = 0x7C00;
#endif
    memset(vt, 0xFF, sizeof vt); memset(raw, 0xA5, sizeof raw); memset(q, 0xA5, sizeof q); o.vtcm = vt; o.M = MT; o.pos = AT; o.x = in; o.wk = wk; o.wq = wq; o.raw = raw; o.q = q; o.q_norm = qn; o.eps = 1e-6f; o.rope = rope; o.list = AT + MT > 2050 ? dummy : 0; o.t0 = AT < 2051 ? 2051 - AT : 0; int rc = 0;
    o.phase = SC3_PPE_IDX_HW; const unsigned long long t1 = hexagon_sim_read_pcycles(); for (uint32_t t = 0; t < 8 && !rc; t++) rc = sc3_ppe_share(&o, t); printf("weights %llu cycles, rc %d\n", hexagon_sim_read_pcycles() - t1, rc);
    if (!rc) rc = run(0);
#ifdef INFTY
    printf(rc == -55 ? "PASS refused\n" : "FAIL rc %d\n", rc); return 0;
#endif
    if (rc) { printf("FAIL rc %d\n", rc); return 0; } printf("cycles %llu a token on vector threads\n", busy / MT);
    for (int i = 0; i < 128; i++) if (vt[SC3_PPE_HP_VTCM + i] != 0xFF || raw[(AT + MT) * 128 + i] != 0xA5A5 || (AT && raw[i] != 0xA5A5)) { printf("FAIL wrote elsewhere\n"); return 0; }
    double ek = 0, eq = 0, sk = 0, sq = 0; int nq = 0; unsigned long long old = 0;
    for (uint32_t t = 0; t < MT; t++) { if (MT > 60) break; sc3_pp_to_sf(f, in + t * 2048); const unsigned long long a = hexagon_sim_read_pcycles(); if (sc3_qsa_pp_key(wk, f, one)) { printf("FAIL key\n"); return 0; }
        for (int i = 0; i < 128; i++) { const double b = ((__fp16 *)one)[i], d = ((__fp16 *)raw)[(AT + t) * 128 + i] - b; ek = fmax(ek, fabs(d)); sk += b * b; }
        if (!o.list || t < o.t0) { if (o.q[t * 512] == 0) { printf("FAIL query of a token that does not choose\n"); return 0; } continue; }
        sc3_qsa_pp_query(wq, f, qn, 1e-6f, rope + (AT + t) * 64, q1); old += hexagon_sim_read_pcycles() - a; nq++; for (int i = 0; i < 512; i++) { const double d = q[t * 512 + i] - q1[i]; eq = fmax(eq, fabs(d)); sq += (double)q1[i] * q1[i]; } }
    sk = MT > 60 ? 1 : sqrt(sk / MT / 128); sq = nq ? sqrt(sq / nq / 512) : 1; printf("cycles %llu a token before (one thread)\n", nq ? old / nq : 0);
    quick = 1; if (run(0)) { printf("FAIL quick\n"); return 0; } memcpy(raw0, raw, sizeof raw); memcpy(q0, q, sizeof q); /* the same whatever the order */
    for (int p = 1; p <= 24; p++) { memset(vt + SC3_PPE_HM_UNIT, 0xFF, SC3_PPE_HP_BIAS - SC3_PPE_HM_UNIT); const int r = run(p); if (r || memcmp(raw0, raw, sizeof raw) || memcmp(q0, q, sizeof q)) { printf("FAIL pass %d in another order: rc %d, results %s\n", p, r, r ? "missing" : "differ"); return 0; } }
    printf("%s keys off by at most %.2e, queries by %.2e of their usual size (%d queries)\n", ek / sk < 3e-3 && eq / sq < 3e-3 ? "PASS" : "FAIL", ek / sk, eq / sq, nq); return 0; }
