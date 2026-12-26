#if defined(SC3_QWEN4_FA) && defined(SC3_QWEN4_QSA)
#include "sc3_qwen4_indexer.h"
#include <math.h>
#include <string.h>

static inline int qsa_bad_f32(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}
static inline float qsa_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3FFu; f = s | ((e + 112u) << 23) | (m << 13); }
    } else if (e == 31u) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}
static inline uint16_t qsa_f32_to_f16_rne(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= -15) return (uint16_t)s;
    if (e >= 16) return (uint16_t)(s | 0x7C00u);
    uint32_t mant = m >> 13;
    uint32_t rem = m & 0x1FFFu;
    uint32_t halfway = 0x1000u;
    if (rem > halfway || (rem == halfway && (mant & 1u))) {
        mant++;
        if (mant == 0x400u) { mant = 0; e++; if (e >= 16) return (uint16_t)(s | 0x7C00u); }
    }
    return (uint16_t)(s | ((uint32_t)(e + 15) << 10) | mant);
}
static inline float qsa_bf16_dot(const uint16_t *row, const float *x, uint32_t K) {
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        uint32_t bits = ((uint32_t)row[k]) << 16;
        float w; memcpy(&w, &bits, 4);
        acc += w * x[k];
    }
    return acc;
}
static void qsa_gemv(const uint16_t *w, const float *x, float *y, uint32_t R, uint32_t K) {
    for (uint32_t r = 0; r < R; r++) y[r] = qsa_bf16_dot(w + (uint64_t)r * K, x, K);
}
static void qsa_rmsnorm_rope128(const float *in, const float *w, float eps,
                                const float *rope_cos, const float *rope_sin, float *out) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < 128u; i++) ss += in[i] * in[i];
    float inv = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);
    for (uint32_t i = 0; i < 128u; i++) out[i] = in[i] * inv * w[i];
    for (uint32_t i = 0; i < 32u; i++) {
        float x0 = out[i], x1 = out[i + 32u];
        out[i]       = x0 * rope_cos[i] - x1 * rope_sin[i];
        out[i + 32u] = x0 * rope_sin[i] + x1 * rope_cos[i];
    }
}
static void qsa_build_pool(uint32_t pj, const uint16_t *raw, const uint32_t *meta,
                           const float *k_norm, float eps, const float *rope_tab,
                           uint16_t *pools) {
    float mean[128];
    for (uint32_t i = 0; i < 128u; i++) {
        float s = 0.0f;
        for (uint32_t m = 0; m < 4u; m++)
            s += qsa_f16_to_f32(raw[((uint64_t)pj * 4u + m) * 128u + i]);
        mean[i] = s * 0.25f;
    }
    uint32_t p0 = meta[(uint64_t)(pj * 4u) * 2u];
    float y[128];
    qsa_rmsnorm_rope128(mean, k_norm, eps, rope_tab + (uint64_t)p0 * 64u,
                        rope_tab + (uint64_t)p0 * 64u + 32u, y);
    for (uint32_t i = 0; i < 128u; i++)
        pools[(uint64_t)pj * 128u + i] = qsa_f32_to_f16_rne(y[i]);
}
static inline int qsa_better(int ai, float av, int bi, float bv) {
    return (av > bv) || (av == bv && ai < bi);
}
static inline int qsa_worse(int ai, float av, int bi, float bv) {
    return (av < bv) || (av == bv && ai > bi);
}
static void qsa_sift_down(int *h, int n, int i, const float *sc) {
    for (;;) {
        int l = 2*i + 1, r = l + 1, w = i;
        if (l < n && qsa_worse(h[l], sc[h[l]], h[w], sc[h[w]])) w = l;
        if (r < n && qsa_worse(h[r], sc[h[r]], h[w], sc[h[w]])) w = r;
        if (w == i) break;
        int t = h[i]; h[i] = h[w]; h[w] = t; i = w;
    }
}

int sc3_qsa_decode_step(const uint16_t *wq_bf16, const uint16_t *wk_bf16,
                        const float *q_norm, const float *k_norm,
                        const float *x, const float *rope_tab, uint32_t pos,
                        float eps, uint32_t capacity, uint32_t replace,
                        struct sc3_qsa_state *st,
                        uint16_t *raw, uint16_t *pools, uint32_t *meta,
                        float *scores, uint32_t *sel, float *q_normed_out) {
    static int heap[512];
    static uint32_t rows[SC3_QSA_MAX_SEL];
    if (st->magic != SC3_QSA_STATE_MAGIC || st->version != 1u) return -60;
    if (pos >= capacity || capacity < 4u || (capacity & 3u) != 0u) return -61;
    if (!replace && pos != st->valid) return -62;
    if (replace && pos > st->valid) return -62;
    if (st->valid > capacity || st->pools != st->valid / 4u) return -63;
    for (uint32_t i = 0; i < 2048u; i++) if (qsa_bad_f32(x[i])) return -55;

    float kproj[128];
    qsa_gemv(wk_bf16, x, kproj, 128u, 2048u);
    qsa_gemv(wq_bf16, x, q_normed_out, 512u, 2048u);
    const float *rtab = rope_tab + (uint64_t)pos * 64u;
    for (uint32_t h = 0; h < 4u; h++) {
        float qh[128], qn[128];
        memcpy(qh, q_normed_out + (uint64_t)h * 128u, sizeof qh);
        qsa_rmsnorm_rope128(qh, q_norm, eps, rtab, rtab + 32u, qn);
        memcpy(q_normed_out + (uint64_t)h * 128u, qn, sizeof qn);
    }
    for (uint32_t i = 0; i < 128u; i++) {
        if (qsa_bad_f32(kproj[i])) return -55;
        raw[(uint64_t)pos * 128u + i] = qsa_f32_to_f16_rne(kproj[i]);
    }
    meta[(uint64_t)pos * 2u] = pos;
    meta[(uint64_t)pos * 2u + 1u] = pos;
    uint32_t new_valid = pos + 1u;
    uint32_t new_pools = new_valid / 4u;
    if (replace || (new_valid & 3u) == 0u) {
        if (replace) {
            /* rebuild every pool that can depend on the replaced suffix */
            for (uint32_t pj = 0; pj < new_pools; pj++)
                qsa_build_pool(pj, raw, meta, k_norm, eps, rope_tab, pools);
        } else {
            qsa_build_pool(new_pools - 1u, raw, meta, k_norm, eps, rope_tab, pools);
        }
    }
    st->valid = new_valid;
    st->pools = new_pools;
    if (replace) st->generation++;

    const float scale = 1.0f / sqrtf(128.0f);
    for (uint32_t pj = 0; pj < new_pools; pj++) {
        float sc = 0.0f;
        for (uint32_t h = 0; h < 4u; h++) {
            float d = 0.0f;
            const float *qh = q_normed_out + (uint64_t)h * 128u;
            const uint16_t *kp = pools + (uint64_t)pj * 128u;
            for (uint32_t i = 0; i < 128u; i++) d += qh[i] * qsa_f16_to_f32(kp[i]);
            if (d > 0.0f) sc += d;
        }
        sc *= scale;
        if (qsa_bad_f32(sc)) return -55;
        scores[pj] = sc;
    }
    int k = (new_pools < 512u) ? (int)new_pools : 512;
    for (int i = 0; i < k; i++) heap[i] = i;
    for (int i = k / 2 - 1; i >= 0; i--) qsa_sift_down(heap, k, i, scores);
    for (uint32_t pj = (uint32_t)k; pj < new_pools; pj++) {
        if (qsa_better((int)pj, scores[pj], heap[0], scores[heap[0]])) {
            heap[0] = (int)pj;
            qsa_sift_down(heap, k, 0, scores);
        }
    }
    uint32_t nrows = 0;
    for (int i = 0; i < k; i++) {
        uint32_t pj = (uint32_t)heap[i];
        for (uint32_t m = 0; m < 4u; m++)
            rows[nrows++] = meta[(uint64_t)(pj * 4u + m) * 2u + 1u];
    }
    for (uint32_t r = new_pools * 4u; r < new_valid; r++)
        rows[nrows++] = meta[(uint64_t)r * 2u + 1u];
    for (uint32_t i = 1; i < nrows; i++) {
        uint32_t v = rows[i]; uint32_t j = i;
        while (j > 0 && rows[j - 1] > v) { rows[j] = rows[j - 1]; j--; }
        rows[j] = v;
    }
    for (uint32_t i = 0; i < nrows; i++) {
        if (rows[i] >= capacity) return -64;
        sel[i] = rows[i];
    }
    st->sel_count = nrows;
    return 0;
}
#endif
