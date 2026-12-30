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
#define SC3_EXP_EVERY 0x100u /* beside it, for tests: every value worked out, also those that cannot matter */
static inline float sc3_exp_p(float s, float top, uint32_t gating) { if (gating == SC3_EXP_SOFTMAX) return expf(s - top); const float e = expf(s >= 0.0f ? -s : s); return (s >= 0.0f ? 1.0f : e) / (1.0f + e); }
/* What the sigmoid is at most: for scores from -16 on in steps of a quarter, its value at the step's end times 1 + 2^-14, more than expf and the division can be off by */
static const float sc3_exp_most[128] = {
    1.4450682e-07f, 1.8555043e-07f, 2.3825145e-07f, 3.0592090e-07f, 3.9281017e-07f, 5.0437819e-07f, 6.4763432e-07f, 8.3157878e-07f, 1.0677680e-06f, 1.3710409e-06f, 1.7604507e-06f, 2.2604623e-06f, 2.9024891e-06f, 3.7268667e-06f, 4.7853866e-06f, 6.1445496e-06f,
    7.8897441e-06f, 1.0130609e-05f, 1.3007922e-05f, 1.6702441e-05f, 2.1446257e-05f, 2.7537372e-05f, 3.5358409e-05f, 4.5400640e-05f, 5.8294823e-05f, 7.4850796e-05f, 9.6108281e-05f, 1.2340211e-04f, 1.5844589e-04f, 2.0343939e-04f, 2.6120626e-04f, 3.3537060e-04f,
    4.3058336e-04f, 5.5281238e-04f, 7.0971371e-04f, 9.1110680e-04f, 1.1695816e-03f, 1.5012739e-03f, 1.9268523e-03f, 2.4727741e-03f, 3.1728765e-03f, 4.0703861e-03f, 5.2204443e-03f, 6.6932594e-03f, 8.5780089e-03f, 1.0987613e-02f, 1.4064485e-02f, 1.7987308e-02f,
    2.2978772e-02f, 2.9314020e-02f, 3.7329166e-02f, 4.7428768e-02f, 6.0090318e-02f, 7.5862810e-02f, 9.5355285e-02f, 1.1921020e-01f, 1.4805623e-01f, 1.8243666e-01f, 2.2271373e-01f, 2.6895784e-01f, 3.2084088e-01f, 3.7756371e-01f, 4.3785022e-01f, 5.0003052e-01f,
    5.6221081e-01f, 6.2249732e-01f, 6.7922015e-01f, 7.3110320e-01f, 7.7734730e-01f, 8.1762438e-01f, 8.5200480e-01f, 8.8085084e-01f, 9.0470575e-01f, 9.2419823e-01f, 9.3997072e-01f, 9.5263227e-01f, 9.6273187e-01f, 9.7074702e-01f, 9.7708226e-01f, 9.8207373e-01f,
    9.8599655e-01f, 9.8907342e-01f, 9.9148303e-01f, 9.9336778e-01f, 9.9484059e-01f, 9.9599065e-01f, 9.9688816e-01f, 9.9758826e-01f, 9.9813418e-01f, 9.9855976e-01f, 9.9889145e-01f, 9.9914993e-01f, 9.9935132e-01f, 9.9950822e-01f, 9.9963045e-01f, 9.9972566e-01f,
    9.9979983e-01f, 9.9985760e-01f, 9.9990259e-01f, 9.9993763e-01f, 9.9996493e-01f, 9.9998618e-01f, 1.0000027e+00f, 1.0000156e+00f, 1.0000257e+00f, 1.0000335e+00f, 1.0000396e+00f, 1.0000443e+00f, 1.0000480e+00f, 1.0000509e+00f, 1.0000531e+00f, 1.0000549e+00f,
    1.0000562e+00f, 1.0000573e+00f, 1.0000581e+00f, 1.0000588e+00f, 1.0000593e+00f, 1.0000597e+00f, 1.0000600e+00f, 1.0000602e+00f, 1.0000604e+00f, 1.0000605e+00f, 1.0000606e+00f, 1.0000607e+00f, 1.0000608e+00f, 1.0000608e+00f, 1.0000609e+00f, 1.0000609e+00f,
};
/* from 15.75 on without the table: s + 16 may be rounded up to 32 */
static inline float sc3_exp_bound(float s) { return s >= 15.75f ? 1.0001f : s < -16.0f ? sc3_exp_most[0] : sc3_exp_most[(uint32_t)((s + 16.0f) * 4.0f)]; }
/* n halves as floats, in whole numbers and one product: the DSP's scalar side has no instruction for it. What is not finite stays so */
static inline void sc3_exp_wide(float *restrict s, const __fp16 *restrict z, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) { uint16_t h; memcpy(&h, z + i, 2); const uint32_t a = h & 0x7FFFu; uint32_t b = a << 13; float f; memcpy(&f, &b, 4); f *= 0x1p112f; memcpy(&b, &f, 4); b |= (uint32_t)(h & 0x8000u) << 16 | (a >= 0x7C00u ? 0x7F800000u : 0u); memcpy(s + i, &b, 4); }
}
/* s: n scores, overwritten; bias: NULL or n. 0; -46 sizes; -45 a score that is not finite */
static __attribute__((noinline)) int sc3_exp_route(float *restrict s, const float *restrict bias, uint32_t n, uint32_t k, uint32_t gating, uint32_t *restrict ids, float *restrict wgt) {
    const int every = (gating & SC3_EXP_EVERY) != 0; gating &= ~SC3_EXP_EVERY;
    if (!n || n > SC3_EXP_MAX_N || !k || k > SC3_EXP_MAX_K || k > n || (gating != SC3_EXP_SOFTMAX && gating != SC3_EXP_SIGMOID)) return -46;
    float top = s[0], all = 0.0f, sum = 0.0f; uint32_t big = 0u;
    for (uint32_t i = 0; i < n; i++) { uint32_t b; memcpy(&b, s + i, 4); b &= 0x7FFFFFFFu; big = b > big ? b : big; top = __builtin_fmaxf(top, s[i]); }
    if (big >= 0x7F800000u) return -45;
    /* A sigmoid with a bias: whoever cannot get among the best even with the bound of its p is passed over without p, as it would be with it. A softmax needs every value for its sum */
    const int lazy = bias && gating == SC3_EXP_SIGMOID && !every; float least = -INFINITY, high = lazy ? bias[0] : 0.0f; uint32_t step = 0u; /* below the score `least` nobody gets in, not even with the largest bias; it only grows */
    if (lazy) for (uint32_t i = 1; i < n; i++) high = __builtin_fmaxf(high, bias[i]);
    if (bias && !lazy) { for (uint32_t i = 0; i < n; i++) all += s[i] = sc3_exp_p(s[i], top, gating); if (gating == SC3_EXP_SOFTMAX) for (uint32_t i = 0; i < n; i++) s[i] /= all; }
    /* without a bias p grows with the score: the scores themselves say which are the largest, and only those k need p. A softmax' sum over all experts then cancels out; of 1,024 the largest alone has more than 2^-14 */
    float key[SC3_EXP_MAX_K]; uint32_t m = 0; /* the best so far, best first */
    for (uint32_t i = 0; i < n; i++) {
        if (lazy) { while (i < n && s[i] < least) i++; if (i == n) break; if (m == k && sc3_exp_bound(s[i]) + bias[i] <= key[k - 1u]) continue; s[i] = sc3_exp_p(s[i], top, gating); }
        const float v = bias ? s[i] + bias[i] : s[i]; if (m == k && !(v > key[k - 1u])) continue;
        uint32_t at = m < k ? m++ : k - 1u; while (at && v > key[at - 1u]) { key[at] = key[at - 1u]; ids[at] = ids[at - 1u]; at--; }
        key[at] = v; ids[at] = i;
        if (lazy && m == k) { while (step < 127u && sc3_exp_most[step] + high <= key[k - 1u]) step++; if (step) least = (float)step * 0.25f - 16.0f; }
    }
    for (uint32_t j = 0; j < k; j++) sum += wgt[j] = bias ? s[ids[j]] : sc3_exp_p(s[ids[j]], top, gating);
    if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
    for (uint32_t j = 0; j < k; j++) wgt[j] /= sum;
    return 0;
}
#endif
