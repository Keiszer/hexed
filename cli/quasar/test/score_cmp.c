/* Two score files of the same text: how well each predicts the real next token, and how far apart they are. usage: REF OTHER [LIMIT_KLD LIMIT_NLL MIN_TOP1]
 * With limits: mean KLD at most LIMIT_KLD, mean loss no more than LIMIT_NLL worse, top token equal at least MIN_TOP1 of the time; else exit 1. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double logsum(const float *v, uint32_t n) { float m = v[0]; for (uint32_t i = 1; i < n; i++) if (v[i] > m) m = v[i]; double s = 0; for (uint32_t i = 0; i < n; i++) s += exp((double)v[i] - m); return m + log(s); }
static uint32_t top(const float *v, uint32_t n) { uint32_t b = 0; for (uint32_t i = 1; i < n; i++) if (v[i] > v[b]) b = i; return b; }
int main(int c, char **a) {
    if (c != 3 && c != 6) return 2;
    FILE *f[2]; uint32_t h[2][4], *id[2]; for (int k = 0; k < 2; k++) { f[k] = fopen(a[1+k], "rb"); if (!f[k] || fread(h[k], 4, 4, f[k]) != 4 || h[k][0] != 0x52435351u || !h[k][1]) { printf("bad file %s\n", a[1+k]); return 2; } id[k] = malloc(h[k][1] * 4ul); if (fread(id[k], 4, h[k][1], f[k]) != h[k][1]) return 2; }
    const uint32_t n = h[0][1], V = h[0][2]; if (memcmp(h[0], h[1], 16) || memcmp(id[0], id[1], n * 4ul)) { printf("files are for different text\n"); return 2; }
    float *v[2] = { malloc(V * 4ul), malloc(V * 4ul) }; double *kl = malloc(n * 8ul), nll[2] = {0}, ks = 0; uint32_t same = 0, in5 = 0, hit[2] = {0};
    for (uint32_t t = 0; t < n; t++) { double z[2]; uint32_t p[2]; for (int k = 0; k < 2; k++) { if (fread(v[k], 4, V, f[k]) != V) { printf("short file\n"); return 2; } for (uint32_t i = 0; i < V; i++) if (!isfinite(v[k][i])) { printf("token %u: score not finite\n", t); return 1; } z[k] = logsum(v[k], V); p[k] = top(v[k], V); if (t + 1 < n) { nll[k] += z[k] - v[k][id[k][t+1]]; hit[k] += p[k] == id[k][t+1]; } }
        double d = 0; for (uint32_t i = 0; i < V; i++) { const double lp = v[0][i] - z[0]; d += exp(lp) * (lp - (v[1][i] - z[1])); } kl[t] = d; ks += d; same += p[0] == p[1]; uint32_t r = 0; for (uint32_t i = 0; i < V; i++) r += v[1][i] > v[1][p[0]]; in5 += r < 5; }
    qsort(kl, n, 8, cmp); const double k_ = ks / n, dn = (nll[1] - nll[0]) / (n - 1), s1 = (double)same / n;
    printf("COMPARE %u tokens: mean loss %.4f vs %.4f (perplexity %.3f vs %.3f), real next token first %.1f%% vs %.1f%%\n", n, nll[0] / (n-1), nll[1] / (n-1), exp(nll[0] / (n-1)), exp(nll[1] / (n-1)), 100. * hit[0] / (n-1), 100. * hit[1] / (n-1));
    printf("COMPARE KLD mean %.5f median %.5f p95 %.5f max %.4f | same top token %.1f%%, in the other's top five %.1f%%\n", k_, kl[n/2], kl[n*95/100], kl[n-1], 100 * s1, 100. * in5 / n);
    if (c == 6) { const int ok = k_ <= atof(a[3]) && dn <= atof(a[4]) && s1 >= atof(a[5]); printf("COMPARE limits (KLD %s, loss +%s, top %s): %s\n", a[3], a[4], a[5], ok ? "PASS" : "FAIL"); return !ok; }
    return 0;
}
