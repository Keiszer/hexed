/* DeltaProduct (GDN with several updates of the state a token), streams mixed by fixed numbers, and the dense part without a gate, in plain C: what the engine's steps are measured against.
 * gdp_cmp.c holds it against ggml on a model's own weights. H heads, keys and queries of D numbers, values of V, r updates a token, a convolution over 4 tokens. */
#ifndef GDP_REF_H
#define GDP_REF_H
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
struct gdp { uint32_t H, D, V, r; const float *taps /* [4][C], oldest first */, *a, *dt /* [H] */, *norm /* [H V] */; float eps_out, decay_min; };
#define GDP_EPS 1e-6f /* under the root with the squares of a head's queries, or keys */
static uint32_t gdp_c(const struct gdp *g) { return g->H * (g->D + g->r * (g->D + g->V)); } /* channels: q [H][D], k [r][H][D], v [r][H][V] */
static float gdp_silu(float x) { return x / (1.0f + expf(-x)); }
/* rows of the matrices for M tokens: qkv [M][C], beta [M][r][H], alpha [M][H], gate [M][H V]. ring [3][C], state [H][V][D]: from call to call. out [M][H V] */
static void gdp_run(const struct gdp *g, uint32_t M, const float *qkv, const float *beta, const float *alpha, const float *gate, float *ring, float *state, float *out) {
    const uint32_t C = gdp_c(g), H = g->H, D = g->D, V = g->V, r = g->r; float *y = malloc(C * 4u), *e = malloc(V * 4u);
    for (uint32_t t = 0; t < M; t++) {
        const float *x = qkv + (size_t)t * C; for (uint32_t c = 0; c < C; c++) { y[c] = gdp_silu(g->taps[c] * ring[c] + g->taps[C + c] * ring[C + c] + g->taps[2u * C + c] * ring[2u * C + c] + g->taps[3u * C + c] * x[c]); }
        memmove(ring, ring + C, C * 8u); memcpy(ring + 2u * C, x, C * 4u);
        for (uint32_t i = 0; i < (1u + r) * H; i++) { float *k = y + i * D, s = GDP_EPS; for (uint32_t j = 0; j < D; j++) s += k[j] * k[j]; s = 1.0f / sqrtf(s); for (uint32_t j = 0; j < D; j++) k[j] *= s; }
        for (uint32_t h = 0; h < H; h++) { float *S = state + (size_t)h * V * D; const float *q = y + h * D; float *o = out + ((size_t)t * H + h) * V, d = g->a[h] * log1pf(expf(alpha[t * H + h] + g->dt[h])); if (g->decay_min < 0 && d < g->decay_min) d = g->decay_min; d = expf(d);
            for (uint32_t i = 0; i < V * D; i++) S[i] *= d; /* before the first update only */
            for (uint32_t u = 0; u < r; u++) { const float *k = y + (H + u * H + h) * D, *v = y + H * (1u + r) * D + (u * H + h) * V, b = 1.0f / (1.0f + expf(-beta[(t * r + u) * H + h]));
                for (uint32_t j = 0; j < V; j++) { float s = 0; for (uint32_t i = 0; i < D; i++) s += S[j * D + i] * k[i]; e[j] = b * (v[j] - s); }
                for (uint32_t j = 0; j < V; j++) for (uint32_t i = 0; i < D; i++) S[j * D + i] += e[j] * k[i]; }
            float m = 0; for (uint32_t j = 0; j < V; j++) { float s = 0; for (uint32_t i = 0; i < D; i++) s += S[j * D + i] * q[i]; o[j] = s / sqrtf((float)D) * gdp_silu(gate[((size_t)t * H + h) * V + j]); m += o[j] * o[j]; }
            m = 1.0f / sqrtf(m / (float)V + g->eps_out); for (uint32_t j = 0; j < V; j++) o[j] *= m * g->norm[h * V + j]; }
    }
    free(y); free(e);
}
/* streams [M][n][W]: x = norm(read . streams) */
static void hc3_read(uint32_t M, uint32_t n, uint32_t W, const float *s, const float *read, const float *norm, float eps, float *x) {
    for (uint32_t t = 0; t < M; t++, s += n * W, x += W) { double m = 0; for (uint32_t i = 0; i < W; i++) { float a = 0; for (uint32_t j = 0; j < n; j++) a += read[j] * s[j * W + i]; x[i] = a; m += (double)a * a; } const float f = 1.0f / sqrtf((float)(m / W) + eps); for (uint32_t i = 0; i < W; i++) x[i] *= f * norm[i]; }
}
/* streams = mix streams + write y^T; mix [n][n], row j makes stream j. n up to 8 */
static void hc3_write(uint32_t M, uint32_t n, uint32_t W, float *s, const float *mix, const float *write, const float *y) {
    for (uint32_t t = 0; t < M; t++, s += n * W, y += W) for (uint32_t i = 0; i < W; i++) { float a[8]; for (uint32_t j = 0; j < n; j++) { a[j] = write[j] * y[i]; for (uint32_t k = 0; k < n; k++) a[j] += mix[j * n + k] * s[k * W + i]; } for (uint32_t j = 0; j < n; j++) s[j * W + i] = a[j]; }
}
static float relu2(float x) { x = 16.0f * tanhf(x / 16.0f); return x > 0 ? x * x : 0; }
#endif
