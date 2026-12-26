/* ref PACK MANIFEST BLOCK KIND M OUT: a mix of the pack, M random tokens, and the exact result. OUT: u32 M; at 4096: down, gamma, up, res, y (f32), old inj; then exact res, inj, x (f32) */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned long long X = 88172645463325252ull; static double u(void) { X ^= X << 13; X ^= X >> 7; X ^= X << 17; return (X >> 11) / 9007199254740992.0; } static double rn(void) { return sqrt(-2 * log(u() + 1e-300)) * cos(6.283185307179586 * u()); } static double sig(double a) { return 1 / (1 + exp(-a)); }
static float hf(uint16_t h) { __fp16 f; memcpy(&f, &h, 2); return f; }
int main(int c, char **a) { char l[512], want[3][64], n[128], f1[32], f2[32]; long K, R, s, off, b, o[3] = {-1, -1, -1}; const int M = atoi(a[5]); const char *nm[3] = { "down_inject", "norm", "up" }; const long z[3] = { 2654208, 32768, 2228224 }; uint8_t *w[3];
    for (int i = 0; i < 3; i++) sprintf(want[i], "blk.%s.hc_%s_%s.weight", a[3], a[4], nm[i]); FILE *m = fopen(a[2], "r"), *p = fopen(a[1], "rb"), *g = fopen(a[6], "wb");
    while (fgets(l, 512, m)) if (sscanf(l, "%127s %31s %31s %ld %ld %ld %ld %ld", n, f1, f2, &K, &R, &s, &off, &b) == 8) for (int i = 0; i < 3; i++) if (!strcmp(n, want[i]) && b == z[i]) o[i] = off;
    for (int i = 0; i < 3; i++) { w[i] = malloc(z[i]); if (o[i] < 0 || fseek(p, o[i], 0) || fread(w[i], 1, z[i], p) != z[i]) return printf("no %s\n", want[i]), 1; }
    float *D = malloc(260l * 8192 * 4), *U = malloc(8192l * 256 * 4), *ga = (float *)w[1];
    for (int k = 0; k < 8192; k++) for (int r = 0; r < 260; r++) { const uint8_t *t = w[0] + (k / 32 * 9 + r / 32) * 1152l; D[r * 8192l + k] = ((int8_t *)t)[k % 32 * 32 + r % 32] * ((float *)(t + 1024))[r % 32]; }
    /* strip of 32 outputs: 8 tiles of 1,024 B, four inputs a word; then fp16 scales of the 8 tiles, order as in sc3_hc_opt_up_worker */
    for (int r = 0; r < 8192; r++) for (int k = 0; k < 256; k++) { const uint8_t *t = w[2] + r / 32 * 8704l, *d = t + 8192 + k / 32 * 64; const int kc = k % 32, wd = kc / 4, v = wd % 4 * 2 + wd / 4; uint16_t h; const int rr = r % 32; memcpy(&h, d + (rr < 16 ? 2 * rr : 2 * rr - 31) * 2, 2); U[r * 256l + k] = ((int8_t *)t)[k / 32 * 1024 + v * 128 + r % 32 * 4 + kc % 4] * hf(h); }
    float *res = malloc(M * 32768l), *y = malloc(M * 8192l), *inj = calloc(M, 128), *x = malloc(M * 8192l); for (long i = 0; i < M * 8192l; i++) res[i] = (.2 + i / 2048 % 4) * rn(); for (long i = 0; i < M * 2048l; i++) y[i] = (__fp16)(.5 * rn()); for (int t = 0; t < M; t++) for (int i = 0; i < 4; i++) inj[t * 32 + i] = 2 * u();
    const uint32_t h[1024] = { M }; fwrite(h, 4096, 1, g); for (int i = 0; i < 3; i++) fwrite(w[i], z[i], 1, g); fwrite(res, 32768, M, g); fwrite(y, 8192, M, g); fwrite(inj, 128, M, g);
    for (int t = 0; t < M; t++) { static double xn[8192], lo[260]; float *r = res + t * 8192l, *in = inj + t * 32; for (int s = 0; s < 4; s++) { double q = 0; for (int i = 0; i < 2048; i++) { r[s * 2048 + i] += (double)in[s] * y[t * 2048l + i]; q += (double)r[s * 2048 + i] * r[s * 2048 + i]; } q = 1 / sqrt(q / 2048 + 1e-6); for (int i = 0; i < 2048; i++) xn[s * 2048 + i] = r[s * 2048 + i] * q * ga[s * 2048 + i]; }
        for (int j = 0; j < 260; j++) { double v = 0; for (int k = 0; k < 8192; k++) v += (double)D[j * 8192l + k] * xn[k]; lo[j] = v / 4; } for (int s = 0; s < 4; s++) in[s] = 2 * sig(lo[256 + s]); for (int j = 0; j < 256; j++) lo[j] *= sig(lo[j]);
        for (int i = 0; i < 2048; i++) { double m = 0; for (int s = 0; s < 4; s++) { double v = 0; for (int k = 0; k < 256; k++) v += (double)U[(s * 2048 + i) * 256l + k] * lo[k]; m += xn[s * 2048 + i] * sig(v); } x[t * 2048l + i] = m / 4; } }
    fwrite(res, 32768, M, g); fwrite(inj, 128, M, g); fwrite(x, 8192, M, g); return fclose(g); }
