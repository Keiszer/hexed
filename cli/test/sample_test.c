/* he_sample against a plain reference (sort everything, fp64), and its long-run frequencies. */
#define HE_NO_MAIN 1
#include "../host_engine.c"
static int rc(const void *a, const void *b) { const double *x = a, *y = b; return x[0] != y[0] ? (x[0] < y[0] ? 1 : -1) : (x[1] > y[1]) - (x[1] < y[1]); }
int main(void) {
    static float l[SC3_VOCAB]; static double r[SC3_VOCAB][2]; int bad = 0, n = 0; double t = 0; he_seed(5);
    for (int c = 0; c < 60; c++) { const double T = (double[]){0.2, 0.7, 1, 3}[c % 4], P = (double[]){0.1, 0.5, 0.9, 0.95, 1}[c % 5]; const float spread = (float[]){0.5f, 4, 15}[c % 3];
        for (uint32_t i = 0; i < SC3_VOCAB; i++) l[i] = ((float)(he_rand() >> 40) / 8388608.f - 1) * spread + (he_rand() % 50000 == 0 ? spread : 0);
        double mx = -1e9, z = 0; for (uint32_t i = 0; i < SC3_VOCAB; i++) mx = fmax(mx, l[i]); for (uint32_t i = 0; i < SC3_VOCAB; i++) { r[i][0] = exp((l[i] - mx) / T); r[i][1] = i; z += r[i][0]; }
        qsort(r, SC3_VOCAB, sizeof *r, rc); double k = 0; uint32_t m = 0; while (m < SC3_VOCAB && k < P * z) k += r[m++][0];
        for (int j = 0; j < 40; j++) { const double u = j == 0 ? 0 : j == 1 ? 1 - 0x1p-53 : (double)(he_rand() >> 11) * 0x1p-53; uint32_t got; const uint64_t a = now_ns(); const int e = he_sample(l, SC3_VOCAB, T, P, u, &got); t += (double)(now_ns() - a); n++;
            /* must be a token inside the reference set; the boundary may shift by float rounding */
            const double p = exp((l[got] - mx) / T); if (e || p < r[m ? m - 1 : 0][0] * (1 - 1e-4)) bad++; } }
    static float q[SC3_VOCAB]; for (uint32_t i = 0; i < SC3_VOCAB; i++) q[i] = -50; const double pr[4] = {.5, .25, .15, .1}; for (int i = 0; i < 4; i++) q[1000 * i + 7] = (float)log(pr[i]);
    double worst = 0; for (int w = 0; w < 2; w++) { int h[4] = {0}; const double keep = w ? .9 : 1; for (int j = 0; j < 4000; j++) { uint32_t g; he_sample(q, SC3_VOCAB, 1, w ? .85 : 1, (double)(he_rand() >> 11) * 0x1p-53, &g); if (g % 1000 != 7 || g > 3007) { bad++; continue; } h[g / 1000]++; }
        for (int i = 0; i < 4; i++) { const double want = i == 3 && w ? 0 : pr[i] / keep; worst = fmax(worst, fabs(h[i] / 4000. - want)); } }
    if (worst > 0.035) bad++;
    l[3] = NAN; uint32_t g; if (!he_sample(l, SC3_VOCAB, 1, 1, .5, &g)) bad++;
    printf("sampler: %d draws, %d bad, frequency error %.3f, %.2f ms each\n", n, bad, worst, t / n / 1e6); return bad != 0;
}
