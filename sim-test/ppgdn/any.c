/* sc3_pp_gdn_any.h for VH value heads and M tokens. On the simulator: runs it on made-up numbers and writes the results; with -DHOST: makes the same numbers, computes in doubles and compares. any.sh */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define C ((32 + VH) * 128)
#define XS (C + 64)            /* rows may be farther apart than they are long */
#define BS ((2 * VH + 63) / 64 * 64 + 64)
#define NB ((VH + 31) / 32)
#define NC ((MM + 31) / 32)
#define A __attribute__((aligned(4096)))
static uint32_t X = 2463534242u; static float u(void) { X ^= X << 13; X ^= X >> 17; X ^= X << 5; return (float)((int32_t)X >> 8) / 8388608.0f; } /* -1 to 1 */
#define GS (VH * 128 + 64)
static __fp16 gx[MM][GS] A, gz[MM][GS] A; static __fp16 x[MM][XS] A, ba[MM][BS] A; static float taps[4][C] A, ring[3][C] A, dt[96] A, sa[96] A, bt[NB][NC][32][32] A, d[NB][NC][32][32] A;
static void make(void) { for (int t = 0; t < MM; t++) for (int i = 0; i < GS; i++) { gx[t][i] = (__fp16)(u() * 3); gz[t][i] = (__fp16)(u() * (t % 2 ? 20 : 2)); } for (int k = 0; k < 4; k++) for (int i = 0; i < C; i++) taps[k][i] = u() * (k == 3 ? 1.5f : .4f); for (int k = 0; k < 3; k++) for (int i = 0; i < C; i++) ring[k][i] = (float)(__fp16)(u() * 4);
    for (int t = 0; t < MM; t++) for (int i = 0; i < XS; i++) x[t][i] = (__fp16)(u() * 4); for (int h = 0; h < 96; h++) { dt[h] = -4 + 4 * u(); sa[h] = -.05f - 2 * fabsf(u()); }
    for (int t = 0; t < MM; t++) for (int i = 0; i < BS; i++) ba[t][i] = (__fp16)(i < VH ? u() * 6 : i < 2 * VH ? u() * (t % 3 ? 8 : 40) : NAN); }
#define EPS 1e-6f
#ifndef HOST
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_gdn_layer.h"
#include "sc3_pp_gdn_any.h"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; } int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t o_, qurt_mem_cache_type_t t) { return 0; }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) {}
static uint8_t vt[4096] A; static struct sc3_ppd o;
static unsigned long long run(uint32_t what) { o.what = what; const int rc = sc3_ppd_reset(&o); if (rc) { printf("FAIL reset %d\n", rc); exit(1); } const unsigned long long t0 = hexagon_sim_read_pcycles(); int over[7] = { 0 }; for (uint32_t left = 7, t = 0; left; t = (t + 1) % 7) { if (!over[t] && sc3_ppd_poll(&o, t) == 2) { over[t] = 1; left--; } } return hexagon_sim_read_pcycles() - t0; }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; make(); memset(vt, 0x7E, sizeof vt);
    o = (struct sc3_ppd){ .vtcm = vt, .M = MM, .V = VH, .x = x[0], .xs = XS, .taps = taps[0], .ring = ring[0], .eps = EPS, .ba = ba[0], .bs = BS, .dt = dt, .a = sa, .beta = bt[0][0][0], .d = d[0][0][0] };
    { struct sc3_ppd k = o; int bad = 0; o.what = 0; bad += sc3_ppd_reset(&o) != -77; o.what = SC3_PPD_CONV; o.xs = C - 64; bad += sc3_ppd_reset(&o) != -77; o = k; o.what = SC3_PPD_COEF; sa[VH - 1] = -sa[VH - 1]; bad += sc3_ppd_reset(&o) != -56; sa[VH - 1] = NAN; bad += sc3_ppd_reset(&o) != -56; X = 2463534242u; make(); o = k; o.V = 97; o.what = SC3_PPD_COEF; bad += sc3_ppd_reset(&o) != -77; o = k; if (bad) { printf("FAIL %d refusals\n", bad); return 1; } }
#ifdef KEEP /* a check of all tokens of which KEEP are the text's, a second one behind it of which K2 are, then the rest: as if there had been none */
#define K2 (KEEP + 2 < MM ? 2 : 0)
    { static __fp16 x0[MM][XS] A, x2[MM][XS] A, kept[3 + MM][C] A; static float r0[3][C]; memcpy(x0, x, sizeof x); memcpy(r0, ring, sizeof ring); for (int go = 0, at = 0; go < 2; go++) { const int stay = go ? K2 : KEEP; for (int t = 0; t < MM; t++) for (int i = 0; i < XS; i++) x2[t][i] = t < stay ? x0[at + t][i] : (__fp16)(-x0[(at + 3 * t + 1) % MM][i]);
          o.x = x2[0]; o.hist = go ? kept[KEEP] : NULL; o.keep = kept[0]; run(SC3_PPD_CONV); if (memcmp(ring, r0, sizeof ring)) { printf("FAIL a check changed the history\n"); return 1; } memcpy(x[at], x2[0], stay * sizeof x[0]); at += stay; }
      o.x = x[KEEP + K2]; o.M = MM - KEEP - K2; o.hist = kept[K2]; o.keep = NULL; }
#endif
    const unsigned long long a = run(SC3_PPD_CONV), b = (o.x = x[0], o.M = MM, run(SC3_PPD_COEF)); o.x = gx[0]; o.xs = GS; o.z = gz[0]; o.zs = GS; const unsigned long long g = run(SC3_PPD_GATE); FILE *f = fopen(OUT, "wb"); if (!f) { printf("FAIL no file\n"); return 1; } fwrite(x, 1, sizeof x, f); fwrite(ring, 1, sizeof ring, f); fwrite(bt, 1, sizeof bt, f); fwrite(d, 1, sizeof d, f); fwrite(gx, 1, sizeof gx, f); fclose(f); printf("DONE cycles a token: convolution %llu, decay %llu, gate %llu\n", a / MM, b / MM, g / MM); return 0; }
#else
static __fp16 y[MM][XS], g2[MM][GS]; static float r2[3][C], b2[NB][NC][32][32], d2[NB][NC][32][32]; static double hist[MM + 3][C]; static double worst(double a, double b) { return b != b || b > a ? (b != b ? INFINITY : b) : a; }
int main(int n, char **a) { make(); FILE *f = fopen(a[1], "rb"); if (!f || fread(y, 1, sizeof y, f) != sizeof y || fread(r2, 1, sizeof r2, f) != sizeof r2 || fread(b2, 1, sizeof b2, f) != sizeof b2 || fread(d2, 1, sizeof d2, f) != sizeof d2 || fread(g2, 1, sizeof g2, f) != sizeof g2) { puts("FAIL no results"); return 1; }
    double wc = 0, wr = 0, wb = 0, wd = 0, wz = 0; for (int i = 0; i < C; i++) { for (int k = 0; k < 3; k++) hist[k][i] = ring[k][i]; for (int t = 0; t < MM; t++) hist[t + 3][i] = x[t][i]; }
    for (int t = 0; t < MM; t++) { for (int h = 0; h < 32 + VH; h++) { double o[128], s = 0, e = 0, m = 0; for (int i = 0; i < 128; i++) { double v = 0; for (int k = 0; k < 4; k++) v += hist[t + k][h * 128 + i] * (double)(__fp16)taps[k][h * 128 + i]; o[i] = v / (1 + exp(-v)); s += o[i] * o[i]; } s = h < 32 ? 1 / sqrt(s + EPS) : 1;
            for (int i = 0; i < 128; i++) { e += pow(y[t][h * 128 + i] - o[i] * s, 2); m += o[i] * s * o[i] * s; } wc = worst(wc, sqrt(e / m)); }
        for (int i = C; i < XS; i++) wz = worst(wz, fabs((double)y[t][i] - x[t][i])); }
    for (int k = 0; k < 3; k++) for (int i = 0; i < C; i++) wr = worst(wr, fabs(r2[k][i] - hist[MM + k][i]));
    for (int h = 0; h < VH; h++) for (int t = 0; t < NC * 32; t++) { const double gb = b2[h / 32][t / 32][h % 32][t % 32], gd = d2[h / 32][t / 32][h % 32][t % 32]; if (t >= MM) { wb = worst(wb, fabs(gb)); wd = worst(wd, fabs(gd)); continue; }
        const double b = 1 / (1 + exp(-(double)ba[t][h])), z = (double)ba[t][VH + h] + dt[h], q = exp(sa[h] * (z > 30 ? z : log1p(exp(z)))); wb = worst(wb, fabs(gb - b)); wd = worst(wd, fabs(gd - q)); }
    double wg = 0; for (int t = 0; t < MM; t++) for (int i = 0; i < GS; i++) { const double w = i < VH * 128 ? (double)gx[t][i] * gz[t][i] : gx[t][i]; wg = worst(wg, fabs(g2[t][i] - w) / (fabs(w) + 1e-3)); }
    const int ok = wg < 1.1e-3 && wc < 1.5e-3 && wr == 0 && wb < 1e-5 && wd < 1e-5 && wz == 0; printf("%s convolution %.1e, history %.1e, beta %.1e, decay %.1e, gate %.1e, beside the rows %.0e\n", ok ? "PASS" : "FAIL", wc, wr, wb, wd, wg, wz); return !ok; }
#endif
