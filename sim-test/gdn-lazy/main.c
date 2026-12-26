/* The GDN state step with postponed updates (sc3_gdn_lazy_*) and the present one (step_head) against the recurrence in double: outputs of every token and the state after a settle. usage: 0 accuracy, 9 cycles */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "opt_src.c"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
#define AL __attribute__((aligned(4096)))
static float M0[16384] AL, M1[16384] AL, q[2048] AL, k[2048] AL, v[4096] AL, g[32], be[32], o0[4096] AL, o1[4096] AL; static double S[128][128], y[128]; static struct sc3_gdn_lazy Z AL;
static uint32_t sd = 7; static float rnd(void) { sd = sd * 1664525u + 1013904223u; return ((int32_t)sd) / 2147483648.0f; }
static void token(uint32_t h) { double a = 0, b = 0; const uint32_t f = (h & 15u) * 128u; for (int i = 0; i < 2048; i++) { q[i] = rnd(); k[i] = rnd(); } for (int i = 0; i < 128; i++) { a += q[f + i] * (double)q[f + i]; b += k[f + i] * (double)k[f + i]; } for (int i = 0; i < 128; i++) { q[f + i] /= sqrt(a); k[f + i] /= sqrt(b); } for (int i = 0; i < 4096; i++) v[i] = rnd() * 3; for (int i = 0; i < 32; i++) { be[i] = .5f + .49f * rnd(); const float e = rnd(); g[i] = -(e > .6f ? 2.f : e > 0 ? .2f : 1e-3f) * (1.1f + rnd()); } }
static double err(const float *a, const double *r, int n) { double e = 0, w = 0; for (int i = 0; i < n; i++) { e += (a[i] - r[i]) * (a[i] - r[i]); w += r[i] * r[i]; } return sqrt(e / (w + 1e-300)); }
int main(int ac, char **av) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; int fails = 0;
    if (atoi(av[1]) == 9) { sc3_gdn_lazy_init(&Z, 0); token(3); for (int i = 0; i < 16384; i++) M0[i] = M1[i] = rnd(); unsigned long long t0, a[10]; for (int j = 0; j < 2; j++) { t0 = hexagon_sim_read_pcycles(); step_head((HVX_Vector *)M0, q + 384, k + 384, v + 384, g[3], be[3], o0); a[0] = hexagon_sim_read_pcycles() - t0; }
        for (uint32_t n = 0; n < 8u; n++) { Z.n = n; t0 = hexagon_sim_read_pcycles(); sc3_gdn_lazy_step((HVX_Vector *)M1, &Z, q + 384, k + 384, v + 384, g[3], be[3], o1 + 384, 3); a[1 + n] = hexagon_sim_read_pcycles() - t0; } t0 = hexagon_sim_read_pcycles(); sc3_gdn_lazy_fold((HVX_Vector *)M1, &Z, 3, 7, Z.del[7] + 384, k + 384); a[9] = hexagon_sim_read_pcycles() - t0;
        printf("CYC a head and token: present %llu, postponed with 0, 1, 3, 7 in the list %llu %llu %llu %llu, folding 8 %llu\n", a[0], a[1], a[2], a[4], a[8], a[9]); return 0; }
    static const uint32_t H[2] = { 5, 30 }; double wo = 0, wn = 0, so = 0, sn = 0;
    for (int c = 0; c < 2; c++) { const uint32_t h = H[c]; sc3_gdn_lazy_init(&Z, (uint32_t)c * 3u); memset(M0, 0, sizeof M0); memset(M1, 0, sizeof M1); memset(S, 0, sizeof S);
        for (int t = 0; t < 19; t++) { token(h); const float *qh = q + (h & 15) * 128, *kh = k + (h & 15) * 128, *vh = v + h * 128; const double d = exp((double)g[h]);
            for (int i = 0; i < 128; i++) { double p = 0; for (int j = 0; j < 128; j++) { S[i][j] *= d; p += S[i][j] * kh[j]; } p = be[h] * (vh[i] - p); y[i] = 0; for (int j = 0; j < 128; j++) { S[i][j] += p * kh[j]; y[i] += S[i][j] * qh[j]; } y[i] *= 0.08838834764831845; }
            step_head((HVX_Vector *)M0, qh, kh, vh, g[h], be[h], o0 + h * 128);
            Z.fold = Z.n + 1u >= Z.cap; if (h >= 16u) memcpy(Z.k[Z.n] + (h - 16u) * 128u, kh, 512); /* the thread with head h - 16 does that */
            sc3_gdn_lazy_step((HVX_Vector *)M1, &Z, qh, kh, vh, g[h], be[h], o1 + h * 128, h); if (Z.fold) { sc3_gdn_lazy_fold((HVX_Vector *)M1, &Z, h, Z.n, Z.del[Z.n] + h * 128, kh); Z.n = 0; Z.cap = SC3_GDN_LAZY_T; } else Z.n++;
            wo = fmax(wo, err(o0 + h * 128, y, 128)); wn = fmax(wn, err(o1 + h * 128, y, 128)); }
        if (Z.n) sc3_gdn_lazy_fold((HVX_Vector *)M1, &Z, h, Z.n, NULL, NULL); so = fmax(so, err(M0, S[0], 16384)); sn = fmax(sn, err(M1, S[0], 16384)); }
    fails = !(wn < 2e-5) || !(sn < 1e-6); printf("%s 2 heads, 19 tokens each: worst output error %.2e (present code %.2e), state %.2e (%.2e)\n", fails ? "FAIL" : "PASS", wn, wo, sn, so); return fails; }
