#ifndef SC3_EXP_ROUTE_H
#define SC3_EXP_ROUTE_H
/* Which experts a token uses, for any number of them (SC3_STEPS). As llama.cpp's build_moe_ffn with norm_w: p = softmax or sigmoid of the scores; the k largest of p + bias, the lower number first
 * among equals; their weights are p without the bias, divided by their sum, which counts as 2^-14 at least. sc3_moe_route.h is the same without bias and sigmoid. Plain C, for the host's tests, too. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#define SC3_EXP_MAX_N 1024u
#define SC3_EXP_MAX_K 32u
#define SC3_EXP_SOFTMAX 1u /* as in the GGUF: expert_gating_func */
#define SC3_EXP_SIGMOID 2u
static inline float sc3_exp_p(float s, float top, uint32_t gating) { return gating == SC3_EXP_SOFTMAX ? expf(s - top) : s >= 0.0f ? 1.0f / (1.0f + expf(-s)) : expf(s) / (1.0f + expf(s)); }
/* s: n scores, overwritten; bias: NULL or n. 0; -46 sizes; -45 a score that is not finite */
static __attribute__((noinline)) int sc3_exp_route(float *restrict s, const float *restrict bias, uint32_t n, uint32_t k, uint32_t gating, uint32_t *restrict ids, float *restrict wgt) {
    if (!n || n > SC3_EXP_MAX_N || !k || k > SC3_EXP_MAX_K || k > n || (gating != SC3_EXP_SOFTMAX && gating != SC3_EXP_SIGMOID)) return -46;
    float top = s[0], all = 0.0f, sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) { uint32_t b; memcpy(&b, s + i, 4); if ((b & 0x7F800000u) == 0x7F800000u) return -45; if (s[i] > top) top = s[i]; }
    if (bias) { for (uint32_t i = 0; i < n; i++) all += s[i] = sc3_exp_p(s[i], top, gating); if (gating == SC3_EXP_SOFTMAX) for (uint32_t i = 0; i < n; i++) s[i] /= all; }
    /* without a bias p grows with the score: the scores themselves say which are the largest, and only those k need p. A softmax' sum over all experts then cancels out; of 1,024 the largest alone has more than 2^-14 */
    float key[SC3_EXP_MAX_K]; uint32_t m = 0; /* the best so far, best first */
    for (uint32_t i = 0; i < n; i++) {
        const float v = bias ? s[i] + bias[i] : s[i]; if (m == k && !(v > key[k - 1u])) continue;
        uint32_t at = m < k ? m++ : k - 1u; while (at && v > key[at - 1u]) { key[at] = key[at - 1u]; ids[at] = ids[at - 1u]; at--; }
        key[at] = v; ids[at] = i;
    }
    for (uint32_t j = 0; j < k; j++) sum += wgt[j] = bias ? s[ids[j]] : sc3_exp_p(s[ids[j]], top, gating);
    if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
    for (uint32_t j = 0; j < k; j++) wgt[j] /= sum;
    return 0;
}
#endif
