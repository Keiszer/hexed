/* Per-token KLD of several score files against one: REF FILE... ; one line per token, one column per file. Then use kld_stats.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static double ls(const float *v, uint32_t n) { float m = v[0]; for (uint32_t i = 1; i < n; i++) if (v[i] > m) m = v[i]; double s = 0; for (uint32_t i = 0; i < n; i++) s += exp((double)v[i] - m); return m + log(s); }
int main(int c, char **a) { FILE *f[16]; uint32_t h[4], n = 0, V = 0; float *v[16]; if (c < 3 || c > 17) return 2;
    for (int k = 1; k < c; k++) { f[k-1] = fopen(a[k], "rb"); if (!f[k-1] || fread(h, 4, 4, f[k-1]) != 4 || h[0] != 0x52435351u || (k > 1 && (h[1] != n || h[2] != V))) return 2; n = h[1]; V = h[2]; fseek(f[k-1], 16 + 4l * n, SEEK_SET); v[k-1] = malloc(V * 4ul); }
    for (uint32_t t = 0; t < n; t++) { double z[16]; for (int k = 0; k < c - 1; k++) { if (fread(v[k], 4, V, f[k]) != V) return 2; z[k] = ls(v[k], V); }
        for (int k = 1; k < c - 1; k++) { double d = 0; for (uint32_t i = 0; i < V; i++) { const double p = v[0][i] - z[0]; d += exp(p) * (p - (v[k][i] - z[k])); } printf("%s%.6f", k > 1 ? "\t" : "", d); } puts(""); }
    return 0; }
