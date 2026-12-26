/* Host or simulator: how far the engine's attention output of one head is from a plain recomputation in double,
 * from the normalized query and the Q8_0 cache of one key/value head (288 bytes a row: 256 int8, then 8 float scales).
 * rows: the n rows to attend to, NULL for 0 .. n-1. Returns |out - reference| / |reference|. */
#ifndef SC3_QUASAR_ATTN_REF_H
#define SC3_QUASAR_ATTN_REF_H
#include <math.h>
#include <stddef.h>
#include <stdint.h>
static double sc3_attn_ref_err(const float *q, const uint8_t *k, const uint8_t *v, const uint32_t *rows, uint32_t n, double scale, const float *out) {
    static double s[4096]; double m = -1e300, l = 0, o[256] = {0};
    if (n == 0u || n > 4096u) return 1e9;
    for (uint32_t t = 0; t < n; t++) {
        const uint8_t *r = k + (size_t)(rows ? rows[t] : t) * 288u; const float *z = (const float *)(const void *)(r + 256);
        double d = 0; for (int i = 0; i < 256; i++) d += (double)q[i] * ((const int8_t *)r)[i] * z[i / 32];
        s[t] = d * scale; if (s[t] > m) m = s[t];
    }
    for (uint32_t t = 0; t < n; t++) {
        const uint8_t *r = v + (size_t)(rows ? rows[t] : t) * 288u; const float *z = (const float *)(const void *)(r + 256);
        const double p = exp(s[t] - m); l += p;
        for (int i = 0; i < 256; i++) o[i] += p * ((const int8_t *)r)[i] * z[i / 32];
    }
    double e = 0, w = 0; for (int i = 0; i < 256; i++) { o[i] /= l; w += o[i] * o[i]; e += (out[i] - o[i]) * (out[i] - o[i]); }
    return w > 0 && isfinite(e) ? sqrt(e / w) : 1e9;
}
#endif
