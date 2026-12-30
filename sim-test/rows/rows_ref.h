/* The choice of rows in plain C (llama.cpp's build_indexer_top_k): what sc3_pp_rows.h is compared with. ref_ggml.cpp compares this with ggml's own operators */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
/* LayerNorm: less the mean, over the root of the mean square, times w, plus b */
static void ref_norm(const float *x, const float *w, const float *b, uint32_t n, float eps, float *y) {
    double m = 0, s = 0; for (uint32_t i = 0; i < n; i++) m += x[i]; m /= n; for (uint32_t i = 0; i < n; i++) s += (x[i] - m) * (x[i] - m);
    const double f = 1.0 / sqrt(s / n + eps); for (uint32_t i = 0; i < n; i++) y[i] = (float)((x[i] - m) * f * w[i] + b[i]);
}
/* one token: q [H][d], keys [n][d], weights [H], scaled already */
static void ref_scores(const float *q, const float *k, const float *w, uint32_t H, uint32_t d, uint32_t n, float *s) {
    for (uint32_t r = 0; r < n; r++) { double a = 0; for (uint32_t h = 0; h < H; h++) { double p = 0; for (uint32_t i = 0; i < d; i++) p += (double)q[h * d + i] * k[r * d + i]; a += (p > 0 ? p : 0) * w[h]; } s[r] = (float)a; }
}
/* the top best of rows 0 to n - 1 as bits; of equal ones the lower rows. Returns the last one's score */
static const float *ref_s; static int ref_cmp(const void *a, const void *b) { const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return ref_s[x] > ref_s[y] ? -1 : ref_s[x] < ref_s[y] ? 1 : x < y ? -1 : x > y; }
static float ref_pick(const float *s, uint32_t n, uint32_t top, uint32_t *bits, uint32_t words) {
    memset(bits, 0, words * 4u); if (n <= top) { for (uint32_t i = 0; i < n; i++) bits[i / 32u] |= 1u << i % 32u; return -INFINITY; }
    uint32_t *o = (uint32_t *)malloc(n * 4u); for (uint32_t i = 0; i < n; i++) o[i] = i; ref_s = s; qsort(o, n, 4, ref_cmp); for (uint32_t i = 0; i < top; i++) bits[o[i] / 32u] |= 1u << o[i] % 32u; const float t = s[o[top - 1u]]; free(o); return t;
}
