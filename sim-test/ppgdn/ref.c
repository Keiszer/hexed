/* ref M SEED OUT: inputs of the recurrent step and the exact results, token by token in double. ref CASE RESULT HEADS: compares */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
enum { N = 128 }; static unsigned long long X; static double u(void) { X ^= X << 13; X ^= X >> 7; X ^= X << 17; return (X >> 11) / 9007199254740992.0; } static double rn(void) { return sqrt(-2 * log(u() + 1e-300)) * cos(6.283185307179586 * u()); }
static int check(char **a) { FILE *f = fopen(a[1], "rb"), *r = fopen(a[2], "rb"); const int H = atoi(a[3]); int M; if (!f || !r) return printf("FAIL no result\n"); fread(&M, 4, 1, f); float *S = malloc(2097152), *s = malloc(2097152), *y = malloc(M * 16384l); __fp16 *o = malloc(M * 8192l); double wo = 0, ws = 0;
    fseek(f, 640 + 2097152, 0); fread(S, 65536, 32, f); fseek(f, 640 + 2 * 2097152 + M * 24576l, 0); fread(y, 16384, M, f); if (fread(o, 8192, M, r) != M || fread(s, 65536, H, r) != H) return printf("FAIL short result\n");
    for (int t = 0; t < M; t++) for (int h = 0; h < H; h++) { double n = 0, d = 0; for (int i = 0; i < 128; i++) { const double e = y[t * 4096 + h * 128 + i], q = o[t * 4096 + h * 128 + i] - e; n += q * q; d += e * e; } n = sqrt(n / d); wo = n < 1e9 ? fmax(wo, n) : 1e9; }
    for (int h = 0; h < H; h++) { double n = 0, d = 0; for (int i = 0; i < 16384; i++) { const double e = S[h * 16384 + i], q = s[h * 16384 + i] - e; n += q * q; d += e * e; } n = sqrt(n / d); ws = n < 1e9 ? fmax(ws, n) : 1e9; }
    printf("%s worst head and token %.2e, worst state %.2e\n", wo < 5e-3 && ws < 3e-3 ? "PASS" : "FAIL", wo, ws); return 0; }
int main(int c, char **a) { if (c == 4 && atoi(a[1]) == 0) return check(a);  const int M = atoi(a[1]); X = atoll(a[2]) * 2654435761u + 99; __fp16 *qk = calloc(M, 8192), *v = calloc(M, 8192), *z = calloc(M, 8192); float *b = calloc(M, 128), *g = calloc(M, 128), *y = calloc(M, 16384), nm[N], *S0 = calloc(32 * N * N, 4), *S1 = calloc(32 * N * N, 4); const float eps = 1e-6f; static double S[N][N];
    double base[32][N]; for (int h = 0; h < 32; h++) for (int i = 0; i < N; i++) base[h][i] = rn(); for (int i = 0; i < N; i++) nm[i] = 0.7 + 0.2 * rn();
    for (int t = 0; t < M; t++) { for (int h = 0; h < 32; h++) { double s = 0, r[N]; for (int i = 0; i < N; i++) { r[i] = rn() + (h % 3) * .7 * base[h][i]; s += r[i] * r[i]; v[t * 4096 + h * N + i] = rn() * (h % 5 ? .3 : 4); z[t * 4096 + h * N + i] = 2 * rn(); } for (int i = 0; i < N; i++) qk[t * 4096 + h * N + i] = r[i] / sqrt(s); b[t * 32 + h] = 1 / (1 + exp(-2 * rn())); g[t * 32 + h] = -exp(rn() * .5) * pow(10, h % 4 - 3.); } }
    for (int h = 0; h < 32; h++) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) S[i][j] = S0[(h * N + i) * N + j] = (float)(rn() * .2);
        for (int t = 0; t < M; t++) { const double d = exp(g[t * 32 + h]), be = b[t * 32 + h]; const __fp16 *q = qk + t * 4096 + (h & 15) * N, *k = q + 2048; double o[N], ss = 0;
            for (int i = 0; i < N; i++) { double s = 0; for (int j = 0; j < N; j++) s += (S[i][j] *= d) * k[j]; s = be * (v[t * 4096 + h * N + i] - s); double w = 0; for (int j = 0; j < N; j++) w += (S[i][j] += s * k[j]) * q[j]; o[i] = w * 0.08838834764831845; ss += o[i] * o[i]; }
            for (int i = 0; i < N; i++) y[t * 4096 + h * N + i] = o[i] / sqrt(ss / N + eps) * nm[i] / (1 + exp(-(double)z[t * 4096 + h * N + i])); }
        for (int i = 0; i < N * N; i++) S1[h * N * N + i] = S[0][i]; }
    FILE *f = fopen(a[3], "wb"); int hd[32] = { M }; fwrite(hd, 4, 32, f); fwrite(nm, 4, N, f); fwrite(S0, 4, 32 * N * N, f); fwrite(S1, 4, 32 * N * N, f); fwrite(qk, 8192, M, f); fwrite(v, 8192, M, f); fwrite(z, 8192, M, f); fwrite(y, 16384, M, f); fwrite(b, 128, M, f); fwrite(g, 128, M, f); fclose(f); return 0; }
