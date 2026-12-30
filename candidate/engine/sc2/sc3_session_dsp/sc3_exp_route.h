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
#define SC3_EXP_ONES 0x200u /* likewise: one score after the other, as without vector units */
#define SC3_EXP_ROOM(n) (2u * (((n) + 31u) & ~31u)) /* floats at the scores: they, and room for as many keys */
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
/* one more expert for the k best so far, best first; of equal ones the first stays before */
static inline void sc3_exp_put(float *restrict key, uint32_t *restrict ids, uint32_t *restrict m, uint32_t k, float v, uint32_t i) {
    if (*m == k && !(v > key[k - 1u])) return;
    uint32_t at = *m < k ? (*m)++ : k - 1u; while (at && v > key[at - 1u]) { key[at] = key[at - 1u]; ids[at] = ids[at - 1u]; at--; }
    key[at] = v; ids[at] = i;
}
#ifdef __HVX__
#include "elem_hvx.h"
#define SC3_EXP_FOLD(op, v) do { for (uint32_t b_ = 64u; b_ >= 4u; b_ >>= 1) (v) = op((v), Q6_V_vror_VR((v), b_)); } while (0) /* all lanes into each */
#define SC3_EXP_OFF 0x37000000 /* 2^-17: more than elem_sigmoid_hvx and sc3_exp_p are apart */
/* The choice by vectors: first who can be among the k best at all, by keys close to the right ones, then those few in their order as below, so the results are the same. The largest keys of the 32 lanes are those of 32
 * experts, so the k-th largest of them is no more than the k-th largest of all. Without a bias the scores are the keys, and right. The thread has a vector unit. 1 done, ids and key are there; 0 not for this: below; -45 */
static inline int sc3_exp_fast(float *restrict s, const float *restrict bias, uint32_t n, uint32_t k, uint32_t gating, uint32_t *restrict ids, float *restrict key, float *top) {
    if (n < 64u || (((uintptr_t)s | (uintptr_t)bias) & 127u) || (bias && gating != SC3_EXP_SIGMOID)) return 0; /* a softmax with a bias needs every value */
    const HVX_Vector *const x = (const HVX_Vector *)s, *const by = (const HVX_Vector *)bias; HVX_Vector *const near = (HVX_Vector *)s + (n + 31u) / 32u;
    const uint32_t nv = (n + 31u) / 32u, odd = n & 31u; const HVX_VectorPred last = Q6_Q_vsetq2_R(odd ? (int)(odd * 4u) : 128); const HVX_Vector mag = Q6_V_vsplat_R(0x7FFFFFFF), low = Q6_V_vsplat_R((int)0xFF800000u), one = Q6_V_vsplat_R(1);
    HVX_Vector big = Q6_V_vand_QV(last, Q6_V_vand_VV(x[nv - 1u], mag)), most = Q6_V_vmux_QVV(last, x[nv - 1u], low);
    for (uint32_t i = 0; i + 1u < nv; i++) { big = Q6_Vw_vmax_VwVw(big, Q6_V_vand_VV(x[i], mag)); most = Q6_Vsf_vfmax_VsfVsf(most, x[i]); }
    SC3_EXP_FOLD(Q6_Vw_vmax_VwVw, big); if ((uint32_t)Q6_R_vextract_VR(big, 0) >= 0x7F800000u) return -45;
    HVX_Vector less = Q6_V_vzero(); const HVX_Vector *keys = x;
    if (bias) {
        for (uint32_t i = 0; i < nv; i++) near[i] = elem_sigmoid_hvx(x[i]); /* a call: nothing in registers meanwhile */
        big = Q6_V_vand_QV(last, Q6_V_vand_VV(by[nv - 1u], mag)); near[nv - 1u] = Q6_Vsf_vadd_VsfVsf(near[nv - 1u], by[nv - 1u]); most = Q6_V_vmux_QVV(last, near[nv - 1u], low);
        for (uint32_t i = 0; i + 1u < nv; i++) { const HVX_Vector v = Q6_Vsf_vadd_VsfVsf(near[i], by[i]); near[i] = v; big = Q6_Vw_vmax_VwVw(big, Q6_V_vand_VV(by[i], mag)); most = Q6_Vsf_vfmax_VsfVsf(most, v); }
        SC3_EXP_FOLD(Q6_Vw_vmax_VwVw, big); if ((uint32_t)Q6_R_vextract_VR(big, 0) >= 0x7F800000u) return 0;
        less = Q6_Vsf_vadd_VsfVsf(Q6_V_vsplat_R(SC3_EXP_OFF + 0x800000), Q6_Vsf_vmpy_VsfVsf(big, Q6_V_vsplat_R(0x35000000))); keys = near; /* twice that, and 2^-21 of the largest bias for the rounding of the sums */
    } else if (gating == SC3_EXP_SOFTMAX) { HVX_Vector t = most; SC3_EXP_FOLD(Q6_Vsf_vfmax_VsfVsf, t); const uint32_t b = (uint32_t)Q6_R_vextract_VR(t, 0); memcpy(top, &b, 4); }
    /* how many of the lanes have more than each: fewer than k have the k largest, the least of those is the bar */
    HVX_Vector r = most, more = Q6_V_vzero(); for (uint32_t i = 1; i < 32u; i++) { r = Q6_V_vror_VR(r, 4); more = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VsfVsf(r, most), more, one); }
    HVX_Vector bar = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int)k), more), most, Q6_V_vsplat_R(0x7F800000)); SC3_EXP_FOLD(Q6_Vsf_vfmin_VsfVsf, bar); bar = Q6_Vsf_vsub_VsfVsf(bar, less);
    uint32_t in[SC3_EXP_MAX_N / 32u], m = 0; const HVX_Vector bit = Q6_Vw_vasl_VwVw(one, Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(Q6_Vw_prefixsum_Q(Q6_Q_vsetq2_R(128)), 2), one)); /* lane i: 1 << i; the sum counts bytes */
    for (uint32_t i = 0; i < nv; i++) { HVX_Vector v = Q6_V_vand_QnV(Q6_Q_vcmp_gt_VsfVsf(bar, keys[i]), bit); SC3_EXP_FOLD(Q6_V_vor_VV, v); in[i] = (uint32_t)Q6_R_vextract_VR(v, 0); }
    if (odd) in[nv - 1u] &= (1u << odd) - 1u;
    for (uint32_t i = 0; i < nv; i++) for (uint32_t w = in[i]; w; w &= w - 1u) { const uint32_t e = i * 32u + (uint32_t)__builtin_ctz(w); if (bias) s[e] = sc3_exp_p(s[e], 0.0f, gating); sc3_exp_put(key, ids, &m, k, bias ? s[e] + bias[e] : s[e], e); }
    return 1;
}
#endif
/* s: n scores, overwritten, with room for SC3_EXP_ROOM(n), 128-byte aligned for the vectors; bias: NULL or n. 0; -46 sizes; -45 a score that is not finite */
static __attribute__((noinline)) int sc3_exp_route(float *restrict s, const float *restrict bias, uint32_t n, uint32_t k, uint32_t gating, uint32_t *restrict ids, float *restrict wgt) {
    const int every = (gating & SC3_EXP_EVERY) != 0, ones = (gating & (SC3_EXP_EVERY | SC3_EXP_ONES)) != 0; gating &= ~(SC3_EXP_EVERY | SC3_EXP_ONES);
    if (!n || n > SC3_EXP_MAX_N || !k || k > SC3_EXP_MAX_K || k > n || (gating != SC3_EXP_SOFTMAX && gating != SC3_EXP_SIGMOID)) return -46;
    float key[SC3_EXP_MAX_K], top = s[0], all = 0.0f, sum = 0.0f; uint32_t big = 0u, m = 0u; /* the best so far, best first */
#ifdef __HVX__
    const int fast = ones ? 0 : sc3_exp_fast(s, bias, n, k, gating, ids, key, &top); if (fast < 0) return fast; if (fast) goto weights;
#else
    (void)ones;
#endif
    for (uint32_t i = 0; i < n; i++) { uint32_t b; memcpy(&b, s + i, 4); b &= 0x7FFFFFFFu; big = b > big ? b : big; top = __builtin_fmaxf(top, s[i]); }
    if (big >= 0x7F800000u) return -45;
    /* A sigmoid with a bias: whoever cannot get among the best even with the bound of its p is passed over without p, as it would be with it. A softmax needs every value for its sum */
    const int lazy = bias && gating == SC3_EXP_SIGMOID && !every; float least = -INFINITY, high = lazy ? bias[0] : 0.0f; uint32_t step = 0u; /* below the score `least` nobody gets in, not even with the largest bias; it only grows */
    if (lazy) for (uint32_t i = 1; i < n; i++) high = __builtin_fmaxf(high, bias[i]);
    if (bias && !lazy) { for (uint32_t i = 0; i < n; i++) all += s[i] = sc3_exp_p(s[i], top, gating); if (gating == SC3_EXP_SOFTMAX) for (uint32_t i = 0; i < n; i++) s[i] /= all; }
    /* without a bias p grows with the score: the scores themselves say which are the largest, and only those k need p. A softmax' sum over all experts then cancels out; of 1,024 the largest alone has more than 2^-14 */
    for (uint32_t i = 0; i < n; i++) {
        if (lazy) { while (i < n && s[i] < least) i++; if (i == n) break; if (m == k && sc3_exp_bound(s[i]) + bias[i] <= key[k - 1u]) continue; s[i] = sc3_exp_p(s[i], top, gating); }
        sc3_exp_put(key, ids, &m, k, bias ? s[i] + bias[i] : s[i], i);
        if (lazy && m == k) { while (step < 127u && sc3_exp_most[step] + high <= key[k - 1u]) step++; if (step) least = (float)step * 0.25f - 16.0f; }
    }
#ifdef __HVX__
weights:
#endif
    for (uint32_t j = 0; j < k; j++) sum += wgt[j] = bias ? s[ids[j]] : sc3_exp_p(s[ids[j]], top, gating);
    if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
    for (uint32_t j = 0; j < k; j++) wgt[j] /= sum;
    return 0;
}
#endif
