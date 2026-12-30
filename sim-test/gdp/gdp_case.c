/* gdp_case M H FILE: made-up inputs of a DeltaProduct layer; UPDATES a token, 3 without it. gdp_case M H FILE RESULT: what the simulator made of them (gdp_main.c) against gdp_ref.h */
#include <stdio.h>
#include "gdp_ref.h"
static uint32_t X = 2463534242u; static float u(void) { X ^= X << 13; X ^= X >> 17; X ^= X << 5; return (float)((int32_t)X >> 8) / 8388608.0f; }
static size_t up(size_t n) { return (n + 127u) & ~(size_t)127u; } static FILE *f;
static void put(const void *p, size_t n) { static const char z[128]; fwrite(p, 1, n, f); fwrite(z, 1, up(n) - n, f); }
static double far(const float *a, const float *b, size_t n, size_t row) { double w = 0; for (size_t i = 0; i < n; i += row) { double e = 0, s = 0; for (size_t j = i; j < i + row; j++) { e += pow((double)a[j] - b[j], 2); s += (double)b[j] * b[j]; } e = sqrt(e / (s + 1e-20)); if (!(e <= w)) w = e; } return w; }
int main(int c, char **a) {
    const uint32_t M = (uint32_t)atoi(a[1]), H = (uint32_t)atoi(a[2]), D = 128, V = 64, r = getenv("UPDATES") ? (uint32_t)atoi(getenv("UPDATES")) : 3u, C = H * (D + r * (D + V)), bs = 128; const float dmin = H == 24 ? -1.2f : 0.f;
    __fp16 *x = malloc((size_t)M * C * 2u), *ba = calloc((size_t)M * bs, 2), *z = malloc((size_t)M * H * V * 2u); float *taps = malloc(C * 16u), *ring = malloc(C * 12u), *sa = calloc(32, 4), *dt = calloc(32, 4), *nm = malloc(H * V * 4u), *st = calloc((size_t)H * V * D + 32u, 4);
    for (uint32_t i = 0; i < 4u * C; i++) taps[i] = (float)(__fp16)(u() * (i >= 3u * C ? 1.5f : .4f)); for (uint32_t i = 0; i < 3u * C; i++) ring[i] = (float)(__fp16)(u() * 4); for (uint32_t h = 0; h < 32; h++) { dt[h] = -3 + 3 * u(); sa[h] = -.05f - fabsf(u()); }
    for (uint32_t i = 0; i < H * V; i++) nm[i] = .2f + fabsf(u()) * (float)(1 + i % 3); for (uint32_t h = 0; h < H; h++) for (uint32_t i = 0; i < V * D; i++) st[(size_t)h * V * D + i] = .3f * u(); for (uint32_t i = 0; i < 32u; i++) st[(size_t)H * V * D + i] = 7;
    for (size_t i = 0; i < (size_t)M * C; i++) x[i] = (__fp16)(u() * 4); for (size_t i = 0; i < (size_t)M * H * V; i++) z[i] = (__fp16)(u() * 5); for (uint32_t t = 0; t < M; t++) for (uint32_t i = 0; i < bs; i++) ba[t * bs + i] = (__fp16)(u() * (i < 96 ? 4 : t % 5 ? 3 : 9));
    if (c < 5) { f = fopen(a[3], "wb"); if (!f) return 2; put(x, (size_t)M * C * 2u); put(ba, (size_t)M * bs * 2u); put(z, (size_t)M * H * V * 2u); put(taps, C * 16u); put(ring, C * 12u); put(sa, 128); put(dt, 128); put(nm, H * V * 4u); put(st, (size_t)H * V * D * 4u + 128u); return fclose(f) != 0; }
    float *q = malloc((size_t)M * C * 4u), *b = malloc((size_t)M * r * H * 4u), *al = malloc((size_t)M * H * 4u), *g = malloc((size_t)M * H * V * 4u), *out = malloc((size_t)M * H * V * 4u), *s = malloc((size_t)H * V * D * 4u); for (size_t i = 0; i < (size_t)M * C; i++) q[i] = x[i]; for (size_t i = 0; i < (size_t)M * H * V; i++) g[i] = z[i];
    for (uint32_t t = 0; t < M; t++) { for (uint32_t i = 0; i < r * H; i++) b[t * r * H + i] = ba[t * bs + i]; for (uint32_t h = 0; h < H; h++) al[t * H + h] = ba[t * bs + 96 + h]; } memcpy(s, st, (size_t)H * V * D * 4u);
    const struct gdp k = { H, D, V, r, taps, sa, dt, nm, 1e-5f, dmin }; gdp_run(&k, M, q, b, al, g, ring, s, out);
    __fp16 *o2 = malloc((size_t)M * H * V * 2u); float *o3 = malloc((size_t)M * H * V * 4u), *r2 = malloc(C * 12u), *s3 = malloc((size_t)H * V * D * 4u + 128u); f = fopen(a[4], "rb"); if (!f || fread(o2, 2, (size_t)M * H * V, f) != (size_t)M * H * V || fread(r2, 4, C * 3u, f) != C * 3u || fread(s3, 4, (size_t)H * V * D + 32u, f) != (size_t)H * V * D + 32u) { puts("FAIL no results"); return 1; }
    for (size_t i = 0; i < (size_t)M * H * V; i++) o3[i] = o2[i]; double rest = 0; for (uint32_t i = 0; i < 32u; i++) rest += fabs(s3[(size_t)H * V * D + i] - 7);
    const double eo = far(o3, out, (size_t)M * H * V, V), es = far(s3, s, (size_t)H * V * D, V * D), er = far(r2, ring, C * 3u, C * 3u), all = far(o3, out, (size_t)M * H * V, (size_t)M * H * V); const int ok = eo < 6e-3 && all < 2e-3 && es < 2e-3 && er == 0 && rest == 0;
    printf("%s result %.1e (worst head %.1e), state %.1e, history %.0e, behind the state %.0e\n", ok ? "PASS" : "FAIL", all, eo, es, er, rest); return !ok;
}
