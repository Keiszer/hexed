/* Old and new attention decode against a double-precision reference, plus the cache rows byte for byte. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_fa.h"
int sc3_fa_opt_decode_worker(const float*, const float*, const uint8_t*, const uint8_t*, uint32_t, uint32_t, float, float*, float*, uint32_t, uint32_t);
void sc3_fa_opt_append(const float*, const float*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
enum { CAP = 128 };
static float q[4096] __attribute__((aligned(128))), gate[8192] __attribute__((aligned(128))), kn[512] __attribute__((aligned(128))), vn[512] __attribute__((aligned(128)));
static uint8_t K[2*CAP*288] __attribute__((aligned(128))), V[2*CAP*288] __attribute__((aligned(128))), K2[2*CAP*288] __attribute__((aligned(128))), V2[2*CAP*288] __attribute__((aligned(128)));
static float p0[4096] __attribute__((aligned(128))), g0[4096] __attribute__((aligned(128))), p1[4096] __attribute__((aligned(128))), g1[4096] __attribute__((aligned(128)));
static uint32_t sd = 7; static float rnd(void) { sd = sd * 1664525u + 1013904223u; return ((int32_t)sd) / 2147483648.0f; }
static float gs(void) { return (rnd() + rnd() + rnd()) * 0.9f; }
static const uint8_t *row(const uint8_t *c, int kv, int t) { return c + ((size_t)kv * (CAP/16) + t/16) * 4608 + (t%16) * 288; }
static void exact(int h, int n, float sc, double *o) {
    static double s[CAP]; double m = -1e300, l = 0; for (int i = 0; i < 256; i++) o[i] = 0;
    for (int t = 0; t < n; t++) { const uint8_t *r = row(K, h/8, t); const float *z = (const float *)(r + 256); double d = 0; for (int i = 0; i < 256; i++) d += (double)q[h*256+i] * ((const int8_t *)r)[i] * z[i/32]; s[t] = d * sc; if (s[t] > m) m = s[t]; }
    for (int t = 0; t < n; t++) { const uint8_t *r = row(V, h/8, t); const float *z = (const float *)(r + 256); const double p = exp(s[t] - m); l += p; for (int i = 0; i < 256; i++) o[i] += p * ((const int8_t *)r)[i] * z[i/32]; }
    for (int i = 0; i < 256; i++) o[i] /= l; }
/* arguments: first and last case; "time" skips the reference */
int main(int ac, char **av) { setvbuf(stdout, NULL, _IONBF, 0); const int c0_ = atoi(av[1]), c1_ = atoi(av[2]), timing = ac > 3;
    int bad = 0; const float sharp[3] = { 1.0f, 6.0f, 25.0f };
    const int ns[7] = { 1, 2, 15, 16, 17, 100, 128 };
    const int fast = ns[c1_] > 17 || timing; /* longer cases: random cache bytes, as the append is slow to simulate */
    if (fast) for (int t = 0; t < ns[c1_]; t++) for (int k = 0; k < 4; k++) { uint8_t *w = (uint8_t *)row(k & 2 ? V : K, k & 1, t); for (int i = 0; i < 64; i++) { rnd(); ((uint32_t *)w)[i] = (sd ^ sd >> 15) & 0x7F7F7F7Fu; } for (int i = 0; i < 256; i += 3) w[i] = (uint8_t)-(int8_t)w[i]; for (int g = 0; g < 8; g++) ((float *)(w + 256))[g] = 0.02f * (1.1f + rnd()); }
    if (!fast) for (int t = 0; t < ns[c1_]; t++) { for (int i = 0; i < 512; i++) { kn[i] = gs(); vn[i] = gs() * (i % 64 < 32 ? 1.0f : 0.01f); }
        if (t == 3) memset(kn, 0, 128); if (t == 4) for (int i = 0; i < 32; i++) kn[i] = (i - 16) * 0.5f, kn[31] = 127.0f; /* a zero group; exact ties */
        sc3_fa_kv_append_q80(kn, vn, K, V, t, CAP); sc3_fa_opt_append(kn, vn, K2, V2, t, CAP, 0); sc3_fa_opt_append(kn, vn, K2, V2, t, CAP, 1); }
    int dk = 0; for (int i = 0; i < (int)sizeof K; i++) dk += (K[i] != K2[i]) + (V[i] != V2[i]);
    if (fast) printf("cache rows: not written in this case\n"); else { printf("cache rows: %d bytes differ\n", dk); bad |= dk != 0; }
    for (int i = 0; i < 8192; i++) gate[i] = gs() * 3;
    for (int c = c0_; c <= c1_; c++) for (int a = 0; a < 3; a++) { const int n = ns[c]; if (a && (timing || (n != 17 && n != 128))) continue;
        for (int i = 0; i < 4096; i++) q[i] = gs() * sharp[a]; double e0 = 0, e1 = 0, eg = 0; unsigned long long c0 = 0, c1 = 0;
        for (int ti = n == 128 ? 7 : 0; ti < (n == 100 ? 1 : 8); ti += 7) { unsigned long long x = hexagon_sim_read_pcycles(); int r0 = sc3_fa_dense_decode_worker(q, gate, K, V, n, CAP, 0.0625f, p0, g0, ti, 8); unsigned long long y = hexagon_sim_read_pcycles(); int r1 = sc3_fa_opt_decode_worker(q, gate, K, V, n, CAP, 0.0625f, p1, g1, ti, 8); c1 += hexagon_sim_read_pcycles() - y; c0 += y - x; if (r0 || r1) { printf("rc %d %d\n", r0, r1); bad = 1; }
            if (!timing) for (int h = 2*ti; h < 2*ti + 2; h++) { static double o[256]; exact(h, n, 0.0625f, o); double ss = 0, a0 = 0, a1 = 0, gg = 0, ag = 0; for (int i = 0; i < 256; i++) { const double w = o[i] / (1 + exp(-(double)gate[h*512+256+i])); ss += o[i]*o[i]; a0 += pow(p0[h*256+i]-o[i], 2); a1 += pow(p1[h*256+i]-o[i], 2); gg += w*w; ag += pow(g1[h*256+i]-w, 2); } e0 = fmax(e0, sqrt(a0/ss)); e1 = fmax(e1, sqrt(a1/ss)); eg = fmax(eg, sqrt(ag/gg)); } }
        printf("tokens %3d sharpness %4.0f: error old %.2e new %.2e gated %.2e | cycles old %llu new %llu (x%.2f)\n", n, sharp[a], e0, e1, eg, c0 / (n < 100 ? 2 : 1), c1 / (n < 100 ? 2 : 1), (double)c0/c1); bad |= !(e1 < 3e-6) || !(eg < 3e-6); }
    q[5] = NAN; if (sc3_fa_opt_decode_worker(q, gate, K, V, 20, CAP, 0.0625f, p1, g1, 0, 8) != -55) { printf("NaN not refused\n"); bad = 1; }
    printf("%s\n", bad ? "FAIL" : "PASS"); return bad; }
