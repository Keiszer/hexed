#if defined(SC3_QWEN4_FA) && defined(SC3_QWEN4_QSA) && defined(SC3_QWEN4_QSA_HVX)
#include "sc3_qwen4_indexer_hvx.h"
#ifdef SC3_QWEN4_QSA_BLOCKS
#include <qurt.h>
#include "sc3_qsa_blocks.h"
#ifdef SC3_QWEN4_QSA_Q8
#include "sc3_qsa_q8.h"
#endif
#endif
#include <math.h>
#include <string.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

/* Scalar conversions and pool build are kept identical to
 * sc3_qwen4_indexer.c, so one raw key gives the same pooled key bits. */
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
#ifdef SC3_QWEN4_QSA_OPT
typedef HVX_Vector qsa_hvec __attribute__((aligned(2), may_alias));
typedef HVX_Vector qsa_fvec __attribute__((aligned(4), may_alias));
/* qsa_f32_to_f16_rne on 64 values: nearest even; what is below 2^-14 before rounding becomes a zero with its sign; what
 * rounds past the largest number, infinity (also for NaN). Integer steps, so that no bit depends on a rounding mode. */
static inline HVX_Vector qsa_hf_words(HVX_Vector u) {
    const HVX_Vector sign = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(u, 16), Q6_V_vsplat_R(0x8000)), a = Q6_V_vand_VV(u, Q6_V_vsplat_R(0x7FFFFFFF));
    const HVX_Vector odd = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a, 13), Q6_V_vsplat_R(1));
    HVX_Vector h = Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(a, odd), Q6_V_vsplat_R(0x0FFF - 0x38000000)), 13);
    h = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x38800000), a), Q6_V_vzero(), h);
    h = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(a, Q6_V_vsplat_R(0x477FEFFF)), Q6_V_vsplat_R(0x7C00), h);
    return Q6_V_vor_VV(h, sign);
}
void sc3_qsa_opt_f32_to_f16(const float *in, uint16_t *out) { /* 128 values */
    for (uint32_t i = 0; i < 128u; i += 64u)
        *(qsa_hvec *)(out + i) = Q6_Vh_vpacke_VwVw(qsa_hf_words(*(const qsa_fvec *)(in + i + 32u)), qsa_hf_words(*(const qsa_fvec *)(in + i)));
}
/* Mean of four rows, summed in qsa_build_pool's order. Widening is exact. */
void sc3_qsa_opt_mean4(const uint16_t *raw, float *mean) {
    const HVX_Vector quarter = Q6_V_vsplat_R(0x3E800000);
    for (uint32_t i = 0; i < 128u; i += 64u) {
        HVX_Vector lo = Q6_V_vzero(), hi = Q6_V_vzero();
        for (uint32_t m = 0; m < 4u; m++) {
            const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(*(const qsa_hvec *)(raw + m * 128u + i));
            const HVX_VectorPair q = Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4); /* even and odd values back in order */
            lo = Q6_Vsf_vadd_VsfVsf(lo, Q6_V_lo_W(q)); hi = Q6_Vsf_vadd_VsfVsf(hi, Q6_V_hi_W(q));
        }
        *(qsa_fvec *)(mean + i) = Q6_Vsf_vmpy_VsfVsf(lo, quarter); *(qsa_fvec *)(mean + i + 32u) = Q6_Vsf_vmpy_VsfVsf(hi, quarter);
    }
}
#endif
static void qsa_build_pool(uint32_t pj, const uint16_t *raw, const uint32_t *meta,
                           const float *k_norm, float eps, const float *rope_tab,
                           uint16_t *pools) {
    float mean[128];
#ifdef SC3_QWEN4_QSA_OPT
    sc3_qsa_opt_mean4(raw + (uint64_t)pj * 512u, mean);
#else
    for (uint32_t i = 0; i < 128u; i++) {
        float s = 0.0f;
        for (uint32_t m = 0; m < 4u; m++)
            s += qsa_f16_to_f32(raw[((uint64_t)pj * 4u + m) * 128u + i]);
        mean[i] = s * 0.25f;
    }
#endif
    uint32_t p0 = meta[(uint64_t)(pj * 4u) * 2u];
    float y[128];
    qsa_rmsnorm_rope128(mean, k_norm, eps, rope_tab + (uint64_t)p0 * 64u,
                        rope_tab + (uint64_t)p0 * 64u + 32u, y);
#ifdef SC3_QWEN4_QSA_OPT
#if defined(SC3_QWEN4_QSA_BLOCKS) && !defined(SC3_QWEN4_QSA_Q8)
    uint16_t row[128] __attribute__((aligned(128)));
    sc3_qsa_opt_f32_to_f16(y, row);
    sc3_qsab_put(pools, pj, row);
#else
    sc3_qsa_opt_f32_to_f16(y, pools + (uint64_t)pj * 128u);
#endif
#else
    for (uint32_t i = 0; i < 128u; i++)
        pools[(uint64_t)pj * 128u + i] = qsa_f32_to_f16_rne(y[i]);
#endif
}
typedef HVX_Vector qsa_uvec __attribute__((aligned(4), may_alias));
static inline HVX_Vector qsa_load(const void *p) { return *(const qsa_uvec *)p; }

/* [sum(a), sum(b), sum(c), sum(d)] repeated across the vector. */
static inline HVX_Vector qsa_hsum4(HVX_Vector a, HVX_Vector b, HVX_Vector c, HVX_Vector d) {
    HVX_VectorPair ab = Q6_W_vshuff_VVR(b, a, -4), cd = Q6_W_vshuff_VVR(d, c, -4);
    HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(ab), Q6_V_hi_W(ab));
    HVX_Vector s1 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(cd), Q6_V_hi_W(cd));
    HVX_VectorPair q = Q6_W_vshuff_VVR(s1, s0, -8);
    HVX_Vector s = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(q), Q6_V_hi_W(q));
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s, 64));
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s, 32));
    return Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s, 16));
}
static inline void qsa_l2fetch(const void *p, uint32_t width, uint32_t height) {
    uint64_t ctl = (1ull << 48) | ((uint64_t)width << 32) | ((uint64_t)width << 16) | height;
    Q6_l2fetch_AP((void *)p, (long long)ctl);
}

int sc3_qsa_hvx_begin(const struct sc3_qsa_job *j) {
    const struct sc3_qsa_state *st = j->st;
    if (st->magic != SC3_QSA_STATE_MAGIC || st->version != 1u) return -60;
    if (j->pos >= j->capacity || j->capacity < 4u || (j->capacity & 3u) != 0u) return -61;
    if (!j->replace && j->pos != st->valid) return -62;
    if (j->replace && j->pos > st->valid) return -62;
    if (st->valid > j->capacity || st->pools != st->valid / 4u) return -63;
    const HVX_Vector emask = Q6_V_vsplat_R(0x7F800000);
    HVX_Vector bad = Q6_V_vzero();
    for (uint32_t i = 0; i < 2048u; i += 32u) {
        HVX_VectorPred p = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(qsa_load(j->x + i), emask), emask);
        bad = Q6_V_vor_VV(bad, Q6_V_vand_QR(p, -1));
    }
    uint32_t b[32] __attribute__((aligned(128)));
    *(HVX_Vector *)b = bad;
    for (uint32_t i = 0; i < 32u; i++) if (b[i]) return -55;
    return 0;
}

/* Rows 0..127 are the key projection, 128..639 the query projection.
 * Threads take whole groups of four rows. */
void sc3_qsa_hvx_proj_worker(const struct sc3_qsa_job *j, uint32_t tid, uint32_t nth) {
    const uint32_t g0 = 160u * tid / nth, g1 = 160u * (tid + 1u) / nth;
    const HVX_Vector zero = Q6_V_vzero();
    for (uint32_t g = g0; g < g1; g++) {
        const uint32_t r = g * 4u;
        const uint16_t *w = r < 128u ? j->wk + (size_t)r * 2048u
                                     : j->wq + (size_t)(r - 128u) * 2048u;
        float *y = r < 128u ? j->kproj + r : j->q_out + (r - 128u);
        if (g == g0) qsa_l2fetch(w, 4096u, 4u);
        if (g + 1u < g1 && g + 1u != 32u) qsa_l2fetch(w + 4u * 2048u, 4096u, 4u);
        else if (g + 1u < g1) qsa_l2fetch(j->wq, 4096u, 4u);
        HVX_Vector a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        HVX_Vector b0 = zero, b1 = zero, b2 = zero, b3 = zero;
        for (uint32_t k = 0; k < 2048u; k += 64u) {
            HVX_Vector x0 = qsa_load(j->x + k), x1 = qsa_load(j->x + k + 32u);
            /* BF16 -> F32: place each halfword above a zero halfword. */
            HVX_VectorPair p0 = Q6_W_vshuff_VVR(qsa_load(w + k), zero, -2);
            HVX_VectorPair p1 = Q6_W_vshuff_VVR(qsa_load(w + 2048u + k), zero, -2);
            HVX_VectorPair p2 = Q6_W_vshuff_VVR(qsa_load(w + 4096u + k), zero, -2);
            HVX_VectorPair p3 = Q6_W_vshuff_VVR(qsa_load(w + 6144u + k), zero, -2);
            a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p0), x0));
            b0 = Q6_Vsf_vadd_VsfVsf(b0, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p0), x1));
            a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p1), x0));
            b1 = Q6_Vsf_vadd_VsfVsf(b1, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p1), x1));
            a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p2), x0));
            b2 = Q6_Vsf_vadd_VsfVsf(b2, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p2), x1));
            a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p3), x0));
            b3 = Q6_Vsf_vadd_VsfVsf(b3, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p3), x1));
        }
        float t[32] __attribute__((aligned(128)));
        *(HVX_Vector *)t = qsa_hsum4(Q6_Vsf_vadd_VsfVsf(a0, b0), Q6_Vsf_vadd_VsfVsf(a1, b1),
                                     Q6_Vsf_vadd_VsfVsf(a2, b2), Q6_Vsf_vadd_VsfVsf(a3, b3));
        for (uint32_t i = 0; i < 4u; i++) y[i] = t[i];
    }
}

int sc3_qsa_hvx_commit(struct sc3_qsa_job *j) {
    struct sc3_qsa_state *st = j->st;
    const uint32_t pos = j->pos;
    for (uint32_t i = 0; i < 128u; i++) if (qsa_bad_f32(j->kproj[i])) return -55;
    const float *rtab = j->rope_tab + (uint64_t)pos * 64u;
#ifdef SC3_QWEN4_QSA_OPT
    if (!j->keys_only)
#endif
    for (uint32_t h = 0; h < 4u; h++) {
        float qn[128], *q = j->q_out + (uint64_t)h * 128u, *d = j->q_deal + (uint64_t)h * 128u;
        qsa_rmsnorm_rope128(q, j->q_norm, j->eps, rtab, rtab + 32u, qn);
        memcpy(q, qn, sizeof qn);
#ifndef SC3_QWEN4_QSA_Q8 /* the 8-bit blocks have a query of their own */
        /* vcvt(hf) returns even lanes then odd lanes; store q the same way. */
        for (uint32_t i = 0; i < 128u; i += 64u)
            for (uint32_t k = 0; k < 32u; k++) {
                d[i + k] = qn[i + 2u * k];
                d[i + 32u + k] = qn[i + 2u * k + 1u];
            }
#else
        (void)d;
#endif
    }
#ifdef SC3_QWEN4_QSA_OPT
    sc3_qsa_opt_f32_to_f16(j->kproj, j->raw + (uint64_t)pos * 128u);
#else
    for (uint32_t i = 0; i < 128u; i++)
        j->raw[(uint64_t)pos * 128u + i] = qsa_f32_to_f16_rne(j->kproj[i]);
#endif
    j->meta[(uint64_t)pos * 2u] = pos;
    j->meta[(uint64_t)pos * 2u + 1u] = pos;
    st->valid = pos + 1u;
    st->pools = j->n_pools = st->valid / 4u;
    /* A pool depends only on its own four rows. Every earlier pool was built
     * from rows before pos, which neither append nor replace changes. */
    if ((st->valid & 3u) == 0u)
#ifdef SC3_QWEN4_QSA_BLOCKS
    {
        qsa_build_pool(st->pools - 1u, j->raw, j->meta, j->k_norm, j->eps, j->rope_tab, j->pools);
#ifdef SC3_QWEN4_QSA_Q8
        uint8_t *k8 = SC3_QSA8_OF(j->pools, j->capacity);
        if (sc3_qsa8_put(k8, st->pools - 1u, j->pools + (size_t)(st->pools - 1u) * 128u)) return -55;
        sc3_qsa_blk_clean((const uint16_t *)k8, st->pools - 1u, st->pools);
#else
        sc3_qsa_blk_clean(j->pools, st->pools - 1u, st->pools);
#endif
    }
#ifdef SC3_QWEN4_QSA_Q8
    if (!j->keys_only && sc3_qsa8_query(j->q_out, j->vtcm + SC3_QSA_BLK_Q)) return -55;
#else
    if (!j->keys_only) sc3_qsab_query(j->q_out, j->vtcm + SC3_QSA_BLK_Q);
#endif
#else
        qsa_build_pool(st->pools - 1u, j->raw, j->meta, j->k_norm, j->eps, j->rope_tab, j->pools);
#endif
    if (j->replace) st->generation++;
    return 0;
}

int sc3_qsa_hvx_score_worker(const struct sc3_qsa_job *j, uint32_t tid, uint32_t nth) {
    const uint32_t p0 = (uint32_t)((uint64_t)j->n_pools * tid / nth);
    const uint32_t p1 = (uint32_t)((uint64_t)j->n_pools * (tid + 1u) / nth);
    const HVX_Vector *q = (const HVX_Vector *)j->q_deal;
    const HVX_Vector zero = Q6_V_vzero();
    const float scale = 1.0f / sqrtf(128.0f);
    int bad = 0;
    for (uint32_t p = p0; p < p1; p++) {
        const uint16_t *kp = j->pools + (uint64_t)p * 128u;
        if (((p - p0) & 31u) == 0u) {
            uint32_t n = p1 - p;
            qsa_l2fetch(kp, 256u, n < 64u ? n : 64u);
        }
        HVX_VectorPair k0 = Q6_Wsf_vcvt_Vhf(qsa_load(kp));
        HVX_VectorPair k1 = Q6_Wsf_vcvt_Vhf(qsa_load(kp + 64u));
        HVX_Vector s[4];
        for (uint32_t h = 0; h < 4u; h++) {
            HVX_Vector u = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q[h * 4u], Q6_V_lo_W(k0)),
                                              Q6_Vsf_vmpy_VsfVsf(q[h * 4u + 1u], Q6_V_hi_W(k0)));
            HVX_Vector v = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q[h * 4u + 2u], Q6_V_lo_W(k1)),
                                              Q6_Vsf_vmpy_VsfVsf(q[h * 4u + 3u], Q6_V_hi_W(k1)));
            s[h] = Q6_Vsf_vadd_VsfVsf(u, v);
        }
        float t[32] __attribute__((aligned(128)));
        *(HVX_Vector *)t = Q6_Vsf_vmax_VsfVsf(qsa_hsum4(s[0], s[1], s[2], s[3]), zero);
        float sc = (t[0] + t[1] + t[2] + t[3]) * scale + 0.0f; /* +0.0f: never -0 */
        bad |= qsa_bad_f32(sc);
        j->scores[p] = sc;
    }
    return bad ? -55 : 0;
}

/* Scores are finite and >= +0, so their bit patterns order like integers.
 * Count the scores whose bits exceed t. */
static uint32_t qsa_count_gt(const HVX_Vector *v, uint32_t np, int32_t t) {
    const HVX_Vector vt = Q6_V_vsplat_R(t), one = Q6_V_vsplat_R(1);
    HVX_Vector acc = Q6_V_vzero();
    uint32_t full = np / 32u, tail = np & 31u;
    for (uint32_t i = 0; i < full; i++)
        acc = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VwVw(v[i], vt), acc, one);
    if (tail) {
        HVX_VectorPred q = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(v[full], vt), Q6_Q_vsetq_R((int)(tail * 4u)));
        acc = Q6_Vw_condacc_QVwVw(q, acc, one);
    }
    for (int r = 64; r >= 4; r >>= 1) acc = Q6_Vw_vadd_VwVw(acc, Q6_V_vror_VR(acc, r));
    uint32_t o[32] __attribute__((aligned(128)));
    *(HVX_Vector *)o = acc;
    return o[0];
}

static void qsa_heapsort(uint32_t *a, uint32_t n) {
    for (uint32_t start = n / 2u, end = n; end > 1u;) {
        uint32_t x, i, k;
        if (start > 0u) { i = --start; x = a[i]; }
        else { x = a[--end]; a[end] = a[0]; i = 0u; }
        while ((k = 2u * i + 1u) < end) {
            if (k + 1u < end && a[k + 1u] > a[k]) k++;
            if (a[k] <= x) break;
            a[i] = a[k]; i = k;
        }
        a[i] = x;
    }
}

#ifdef SC3_QWEN4_QSA_BLOCKS
/* the choice of sc3_qsa_hvx_finish without cells: the numbers of the best 512 of n scores (all, if fewer), rising; ties go to the lower ones */
uint32_t sc3_qsa_pp_best(const float *scores, uint32_t n, uint32_t *at) {
    const HVX_Vector *v = (const HVX_Vector *)scores; int32_t thr = -1; uint32_t ties = 0, got = 0;
    if (n > 512u) {
        int32_t lo = 0, hi = 0x7F800000;
        while (lo < hi) { const int32_t mid = lo + (hi - lo) / 2; if (qsa_count_gt(v, n, mid) < 512u) hi = mid; else lo = mid + 1; }
        thr = lo; ties = 512u - qsa_count_gt(v, n, thr);
    }
    const HVX_Vector vt = Q6_V_vsplat_R(thr);
    for (uint32_t p = 0; p < n; p += 32u) {
        uint32_t f[32] __attribute__((aligned(128))); const HVX_Vector s = v[p / 32u];
        HVX_Vector m = Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(s, vt), 0x02020202), Q6_V_vsplat_R(2)), Q6_V_vand_VV(Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(s, vt), 0x01010101), Q6_V_vsplat_R(1)));
        *(HVX_Vector *)f = m; for (int r = 64; r >= 4; r >>= 1) m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, r));
        if (!Q6_R_vextract_VR(m, 0)) continue;
        for (uint32_t i = 0, e = n - p < 32u ? n - p : 32u; i < e; i++) { if (!f[i]) continue; if (f[i] == 1u) { if (!ties) continue; ties--; } if (got == 512u) return 513u; at[got++] = p + i; }
    }
    return got;
}
#endif
int sc3_qsa_hvx_finish(const struct sc3_qsa_job *j) {
    const HVX_Vector *v = (const HVX_Vector *)j->scores;   /* 128-byte aligned by layout */
    const uint32_t np = j->n_pools, valid = j->st->valid, cap = j->capacity;
    uint32_t *sel = j->sel, n = 0, bad = 0, unordered = 0;
    int32_t prev = -1, thr = -1;         /* thr -1: every pool is above it */
    uint32_t ties = 0;
    if ((np < 512u ? np : 512u) * 4u + (valid - np * 4u) > SC3_QSA_MAX_SEL) return -64;
    if (np > 512u) {
        /* thr = score of rank 512: the smallest t with count(> t) < 512. */
        int32_t lo = 0, hi = 0x7F800000;
        while (lo < hi) {
            int32_t mid = lo + (hi - lo) / 2;
            if (qsa_count_gt(v, np, mid) < 512u) hi = mid; else lo = mid + 1;
        }
        thr = lo;
        ties = 512u - qsa_count_gt(v, np, thr);   /* lowest indices win ties */
    }
    const uint64_t *cell = (const uint64_t *)j->meta;     /* high word: physical cell */
    const HVX_Vector vt = Q6_V_vsplat_R(thr), two = Q6_V_vsplat_R(2), one = Q6_V_vsplat_R(1);
    /* Walking pools in order emits rows already sorted, so no sort is needed. */
    for (uint32_t p = 0; p < np; p += 32u) {
        uint32_t f[32] __attribute__((aligned(128))), any[32] __attribute__((aligned(128)));
        HVX_Vector s = v[p / 32u];
        HVX_Vector m = Q6_V_vor_VV(Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(s, vt), 0x02020202),
                                   Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(s, vt), 0x01010101));
        m = Q6_V_vand_VV(m, Q6_V_vor_VV(two, one));
        *(HVX_Vector *)f = m;
        for (int r = 64; r >= 4; r >>= 1) m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, r));
        *(HVX_Vector *)any = m;
        if (any[0] == 0u) continue;
        const uint32_t e = np - p < 32u ? np - p : 32u;
        for (uint32_t i = 0; i < e; i++) {
            if (f[i] == 0u) continue;
            if (f[i] == 1u) { if (ties == 0u) continue; ties--; }
            const uint64_t *r = cell + (uint64_t)(p + i) * 4u;
            uint32_t c0 = (uint32_t)(r[0] >> 32), c1 = (uint32_t)(r[1] >> 32);
            uint32_t c2 = (uint32_t)(r[2] >> 32), c3 = (uint32_t)(r[3] >> 32);
            bad |= (c0 >= cap) | (c1 >= cap) | (c2 >= cap) | (c3 >= cap);
            unordered |= ((int32_t)c0 <= prev) | (c1 <= c0) | (c2 <= c1) | (c3 <= c2);
            prev = (int32_t)c3;
            sel[n] = c0; sel[n + 1u] = c1; sel[n + 2u] = c2; sel[n + 3u] = c3;
            n += 4u;
        }
    }
    for (uint32_t r = np * 4u; r < valid; r++) {
        uint32_t c = (uint32_t)(cell[r] >> 32);
        bad |= c >= cap;
        unordered |= (int32_t)c <= prev;
        prev = (int32_t)c;
        sel[n++] = c;
    }
    if (bad) return -64;
    /* Only reached once physical cells stop following sequence order. */
    if (unordered)
        qsa_heapsort(sel, n);
    j->st->sel_count = n;
    return 0;
}
#ifdef SC3_QWEN4_QSA_OPT
#ifdef SC3_QWEN4_QSA_BLOCKS
#ifdef SC3_QWEN4_QSA_Q8
#define BLK_BYTES SC3_QSA8_BYTES
#define BLK_SLOT  3u /* blocks a slot */
#define BLK_KEYS(j) SC3_QSA8_OF((j)->pools, (j)->capacity)
#define BLK_SCORE(k, n, np, q, s) (sc3_qsa8_score(k, n, q, s), 0)
#else
#define BLK_BYTES SC3_QSAB_BYTES
#define BLK_SLOT  2u
#define BLK_KEYS(j) ((const uint8_t *)(j)->pools)
#define BLK_SCORE(k, n, np, q, s) sc3_qsab_score(k, n, np, q, s)
#endif
#endif
int sc3_qsa_opt_start(struct sc3_qsa_job *j, uint32_t want_scores) {
    const int rc = sc3_qsa_hvx_begin(j);
    if (rc) return rc;
    HVX_Vector *x = (HVX_Vector *)j->vtcm;
    for (uint32_t i = 0; i < 64u; i++) x[i] = qsa_load(j->x + i * 32u);
    j->had = j->st->valid;
    j->keys_only = !want_scores && (j->pos + 1u) / 4u <= 512u;
#ifdef SC3_QWEN4_AHEAD
    { /* small things of this position that the main thread will wait for otherwise */
        const float *rope = j->rope_tab + (uint64_t)j->pos * 64u; const uint8_t *k = BLK_KEYS(j) + (size_t)(j->pos / 128u) * BLK_BYTES;
#define AHEAD(p, n) Q6_l2fetch_AP((void *)((uintptr_t)(p) & ~(uintptr_t)127), (128ull << 32) | (128u << 16) | ((n) + 1u))
        AHEAD(rope, 2u); AHEAD(j->q_norm, 4u); AHEAD(j->raw + (uint64_t)(j->pos & ~3u) * 128u, 8u); AHEAD(j->meta + (uint64_t)j->pos * 2u, 1u); if (!j->keys_only) AHEAD(k, BLK_BYTES / 128u);
#undef AHEAD
        const uint32_t full = (j->pos < j->had ? j->pos : j->had) / 128u; /* blocks this token does not change */
        j->n_ahead = j->then && j->ahead && !j->keys_only && (full + 7u) / 8u * BLK_BYTES <= SC3_QSA_AHEAD_T ? full : 0u;
    }
#endif
    return 0;
}
/* sc3_qsa_hvx_proj_worker's sums, in the same order, on weights in VTCM. */
static void qsa_rows4(const HVX_Vector *w, const HVX_Vector *x, float *y) {
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector a0 = zero, a1 = zero, a2 = zero, a3 = zero, b0 = zero, b1 = zero, b2 = zero, b3 = zero;
    for (uint32_t k = 0; k < 32u; k++) {
        const HVX_Vector x0 = x[2u * k], x1 = x[2u * k + 1u];
        const HVX_VectorPair p0 = Q6_W_vshuff_VVR(w[k], zero, -2), p1 = Q6_W_vshuff_VVR(w[32u + k], zero, -2);
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(w[64u + k], zero, -2), p3 = Q6_W_vshuff_VVR(w[96u + k], zero, -2);
        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p0), x0));
        b0 = Q6_Vsf_vadd_VsfVsf(b0, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p0), x1));
        a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p1), x0));
        b1 = Q6_Vsf_vadd_VsfVsf(b1, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p1), x1));
        a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p2), x0));
        b2 = Q6_Vsf_vadd_VsfVsf(b2, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p2), x1));
        a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p3), x0));
        b3 = Q6_Vsf_vadd_VsfVsf(b3, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p3), x1));
    }
    float t[32] __attribute__((aligned(128)));
    *(HVX_Vector *)t = qsa_hsum4(Q6_Vsf_vadd_VsfVsf(a0, b0), Q6_Vsf_vadd_VsfVsf(a1, b1),
                                 Q6_Vsf_vadd_VsfVsf(a2, b2), Q6_Vsf_vadd_VsfVsf(a3, b3));
    for (uint32_t i = 0; i < 4u; i++) y[i] = t[i];
}
int sc3_qsa_opt_proj_worker(const struct sc3_qsa_job *j, dma_ring *r, uint32_t tid, uint32_t nth) {
    const uint32_t n = j->keys_only ? 32u : 160u, g0 = n * tid / nth, g1 = n * (tid + 1u) / nth;
    uint8_t *slots = j->vtcm + 8192u + tid * 4u * SC3_QSA_OPT_SLOT;
    uint32_t in = g0;
#ifdef SC3_QWEN4_AHEAD
    uint32_t asked = 0u;
#endif
    for (uint32_t g = g0; g < g1; g++) {
        for (; in < g1 && in < g + 4u; in++) {
            const uint16_t *w = in < 32u ? j->wk + (size_t)in * 8192u : j->wq + (size_t)(in - 32u) * 8192u;
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(slots + (in & 3u) * SC3_QSA_OPT_SLOT), (dma_addr_t)(uintptr_t)w, SC3_QSA_OPT_SLOT)) goto lost;
        }
#ifdef SC3_QWEN4_AHEAD
        if (in == g1 && j->then && (j->keys_only || j->n_ahead) && !asked) { /* behind the last own transfer */
            const uint32_t a0 = j->n_ahead * tid / nth, a1 = j->n_ahead * (tid + 1u) / nth; asked = 1u;
            if (a1 > a0 && !gg_push(r, (dma_addr_t)(uintptr_t)(j->ahead + tid * SC3_QSA_AHEAD_T), (dma_addr_t)(uintptr_t)(BLK_KEYS(j) + (size_t)a0 * BLK_BYTES), (a1 - a0) * BLK_BYTES)) goto lost;
            if (j->then(j->then_arg, r, tid) != 0) goto lost;
        }
#endif
        if (gg_pop_timeout(r, 20000000ull) <= 0) goto lost;
        qsa_rows4((const HVX_Vector *)(slots + (g & 3u) * SC3_QSA_OPT_SLOT), (const HVX_Vector *)j->vtcm,
                  g < 32u ? j->kproj + g * 4u : j->q_out + (g - 32u) * 4u);
    }
    return 0;
lost: /* leave no transfer behind for the next user of the ring */
    while (r->push_idx != r->pop_idx) if (gg_pop_timeout(r, 20000000ull) <= 0) break;
    return -41;
}
#ifdef SC3_QWEN4_QSA_BLOCKS
void sc3_qsa_blk_clean(const uint16_t *pools, uint32_t p0, uint32_t p1) {
    const uint32_t b0 = p0 / 32u, b1 = p1 / 32u; /* full ones only: the last is read through the cache */
    if (b1 > b0) qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)pools + (size_t)b0 * BLK_BYTES), (qurt_size_t)((b1 - b0) * BLK_BYTES), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
}
#ifdef SC3_QWEN4_QSA_Q8
static struct sc3_qsa8_choice blk_choice; /* of the one-token step, between sc3_qsa_blk_list and sc3_qsa_opt_finish */
static uint32_t blk_listed;
/* The search for the limit, the list of what lies above it and the exact scores near it, shared out (one-token step, more than SC3_QSA_SHARE pools; j->mark). The limit moves less than an octave
 * from one token to the next (3 to 10 on real inputs, 99.95 % of 2,000 steps), so:
 *   behind its own scores every thread counts them against 16 marks, an eighth of an octave apart, around the last token's limit; the limit lies between two of them;
 *   every thread counts against 16 marks between those two, which leaves less than 0.1;
 *   every thread lists its pools above that, less the band, and scores its own within the band exactly. Its list, exact scores and what they belong to go into its own room;
 *   sc3_qsa_blk_list puts the lists together, sc3_qsa8_end chooses.
 * Whatever goes wrong with the marks, sc3_qsa8_list does it as before. The choice is the same either way: the best 512 by exact score, and every score within the band is an exact one. */
#define MARKS  16u
#define MARK_STEP 0x100000 /* of a float's bits: an eighth of an octave */
#define MARK_FROM(j) ((int32_t)*(j)->mark - (int32_t)(MARKS / 2u) * MARK_STEP)
static uint32_t blk_above[8][32] __attribute__((aligned(128))); /* by thread and mark */
static struct { uint32_t n, sure, k, pad[29]; } blk_part[8] __attribute__((aligned(128))); /* of each thread's list */
static uint32_t blk_counted; /* 1, 2: the last scores were counted against the first, the second marks; 3: listed */
static int32_t blk_low;      /* bits of the mark the limit is above; the next one is at blk_low + MARK_STEP / 16 when listed */
static inline int32_t fbits(float f) { int32_t b; memcpy(&b, &f, 4); return b; }
static inline float ffrom(int32_t b) { float f; memcpy(&f, &b, 4); return f; }
static inline uint32_t lanes(HVX_Vector v) { for (int r = 64; r >= 4; r >>= 1) v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, r)); return (uint32_t)Q6_R_vextract_VR(v, 0); }
_Static_assert(SC3_QSA_SHARE >= 512u, "up to 512 pools nothing is chosen");
/* What only j->mark needs stays out of the way of the tokens without it: as part of the common functions it cost them 24 us a token (more code to fetch, a counter to clear in every thread). */
#define ASIDE __attribute__((noinline)) /* not cold, which would compile for size */
/* Is there a mark to count against? Its lowest neighbour has to be a positive number, its highest a finite one. */
static inline int blk_marks(const struct sc3_qsa_job *j) { return j->n_pools > SC3_QSA_SHARE && *j->mark > MARKS * (uint32_t)MARK_STEP && *j->mark < 0x7F800000u - MARKS * (uint32_t)MARK_STEP; }
/* how many of scores p0 .. p1 (p0 a multiple of 32) lie above each mark, added to to. Scores are finite and >= +0: their bits order like whole numbers */
static ASIDE void blk_count(const struct sc3_qsa_job *j, uint32_t p0, uint32_t p1, int32_t from, int32_t step, uint32_t *to) {
    const HVX_Vector *v = (const HVX_Vector *)j->scores, one = Q6_V_vsplat_R(1);
    for (uint32_t h = 0; h < MARKS && p0 < p1; h += 8u) {
        HVX_Vector a[8], t[8];
        #pragma unroll
        for (uint32_t i = 0; i < 8u; i++) { a[i] = Q6_V_vzero(); t[i] = Q6_V_vsplat_R(from + (int32_t)(h + i) * step); }
        for (uint32_t p = p0; p < p1; p += 32u) { HVX_Vector s = v[p / 32u]; if (p1 - p < 32u) s = Q6_V_vand_QV(Q6_Q_vsetq_R((int)((p1 - p) * 4u)), s); /* 0 lies above none */
            #pragma unroll
            for (uint32_t i = 0; i < 8u; i++) a[i] = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VwVw(s, t[i]), a[i], one); }
        for (uint32_t i = 0; i < 8u; i++) to[h + i] += lanes(a[i]);
    }
}
ASIDE uint32_t sc3_qsa_blk_look(const struct sc3_qsa_job *j) {
    const uint32_t was = blk_counted; uint32_t i = MARKS; blk_counted = 0u;
    if ((was != 1u && was != 2u) || j->keys_only || !blk_marks(j)) { if (was == 3u) blk_counted = 3u; return 0u; }
    while (i > 0u) { uint32_t n = 0; for (uint32_t t = 0; t < 8u; t++) n += blk_above[t][i - 1u]; if (n >= 512u) break; i--; }
    if (i == 0u || (i == MARKS && was == 1u)) return 0u; /* the limit is not between two marks */
    blk_low = was == 1u ? MARK_FROM(j) + (int32_t)(i - 1u) * MARK_STEP : blk_low + (int32_t)(i - 1u) * (MARK_STEP / 16); blk_counted = was + 1u; return was + 1u;
}
static ASIDE void blk_share(const struct sc3_qsa_job *j, uint32_t tid, uint32_t nth) {
    static const uint32_t one_bit[32] __attribute__((aligned(128))) = { 1u, 1u << 1, 1u << 2, 1u << 3, 1u << 4, 1u << 5, 1u << 6, 1u << 7, 1u << 8, 1u << 9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
        1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23, 1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31 };
    const uint32_t np = j->n_pools, nb = (np + 31u) / 32u, b0 = nb * tid / nth, b1 = nb * (tid + 1u) / nth;
    if (j->exact == 2u) { memset(blk_above[tid], 0, sizeof blk_above[0]); blk_count(j, b0 * 32u, b1 * 32u < np ? b1 * 32u : np, blk_low, MARK_STEP / 16, blk_above[tid]); return; }
    const float down = ffrom(blk_low) - SC3_QSA8_BAND, up = ffrom(blk_low + MARK_STEP / 16) + SC3_QSA8_BAND; uint32_t *const near = sc3_qsa8_room[tid], *const todo = near + 2u * (SC3_QSA8_NEAR + 32u), n = 0, sure = 0, k = 0; /* TODO of sc3_qsa_q8.c */
    const HVX_Vector *v = (const HVX_Vector *)j->scores, vd = Q6_V_vsplat_R(down > 0 ? fbits(down) : -1), vu = Q6_V_vsplat_R(fbits(up)), bit = *(const HVX_Vector *)one_bit;
    for (uint32_t b = b0; b < b1; b++) { /* as sc3_qsa8_list */
        const HVX_Vector s = v[b]; HVX_VectorPred y = Q6_Q_vcmp_gt_VwVw(s, vd); if (np - b * 32u < 32u) y = Q6_Q_and_QQ(y, Q6_Q_vsetq_R((int)((np - b * 32u) * 4u)));
        const HVX_VectorPair o = Q6_W_vdeal_VVR(Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(s, vu), bit), Q6_V_vand_QV(y, bit), -4); HVX_Vector w = Q6_V_vor_VV(Q6_V_lo_W(o), Q6_V_hi_W(o));
        for (int r = 32; r >= 4; r >>= 1) w = Q6_V_vor_VV(w, Q6_V_vror_VR(w, r));
        uint32_t c = (uint32_t)Q6_R_vextract_VR(w, 0); if (!c) continue;
        const uint32_t e = (uint32_t)Q6_R_vextract_VR(w, 64) & c; if (n + 32u > SC3_QSA8_NEAR) { n = SC3_QSA8_NEAR + 1u; k = 0u; break; } /* no room */
        for (; c; c &= c - 1u) { const uint32_t i = (uint32_t)__builtin_ctz(c), yes = e >> i & 1u; near[n++] = (b * 32u + i) | yes << 31; todo[k] = b * 32u + i; k += yes ^ 1u; sure += yes; }
    }
    const struct sc3_qsa8_choice mine = { .np = np, .n = n, .sure = sure, .k = k };
    if (k) sc3_qsa8_exact(&mine, j->pools, 0, 0u, 0u, j->q_out, near, 0u, k);
    blk_part[tid].n = n; blk_part[tid].sure = sure; blk_part[tid].k = k;
}
/* the lists one after another in the first room, their exact scores too. 1: there was no room */
static int blk_join(const struct sc3_qsa_job *j, struct sc3_qsa8_choice *ch) {
    uint32_t *const near = sc3_qsa8_room[0], *const x = near + SC3_QSA8_NEAR + 32u, n = 0, sure = 0, k = 0; /* X_OF of sc3_qsa_q8.c */
    for (uint32_t t = 0; t < 8u; t++) { const uint32_t m = blk_part[t].n, e = blk_part[t].k; if (n + m > SC3_QSA8_NEAR) return 1;
        if (t) { memcpy(near + n, sc3_qsa8_room[t], m * 4u); memcpy(x + k, sc3_qsa8_room[t] + SC3_QSA8_NEAR + 32u, e * 4u); }
        n += m; k += e; sure += blk_part[t].sure; }
    if (sure > 512u || n < 512u) return -64;
    *ch = (struct sc3_qsa8_choice){ .np = j->n_pools, .n = n, .sure = sure, .k = sure < 512u ? k : 0u }; *j->mark = (uint32_t)blk_low;
    return ch->k < 512u - sure ? -64 : 0;
}
static ASIDE int blk_list_marks(const struct sc3_qsa_job *j) { /* sc3_qsa_blk_list with j->mark */
    const uint32_t shared = blk_counted == 3u; int rc = 1; blk_listed = blk_counted = 0u; if (j->keys_only || j->n_pools <= 512u) return 0;
    if (shared) { if ((rc = blk_join(j, &blk_choice)) < 0) return rc; if (rc == 0) { blk_listed = 1u; return 0; } } /* its exact scores are there */
    {
        if ((rc = sc3_qsa8_list(j->scores, j->n_pools, sc3_qsa8_room[0], &blk_choice)) != 0) return rc;
        *j->mark = blk_choice.all || !blk_choice.k ? 0u : (uint32_t)fbits(j->scores[sc3_qsa8_room[0][2u * (SC3_QSA8_NEAR + 32u)]]); /* the first one within the band: near enough */
    }
    blk_listed = 1u; return blk_choice.k != 0u;
}
int sc3_qsa_blk_list(const struct sc3_qsa_job *j) { /* past 512 pools, after the scores: 1: every thread then calls sc3_qsa_blk_exact_worker; 0: nothing to share; below 0: failed */
    if (j->mark) return blk_list_marks(j);
    blk_listed = 0u; if (j->keys_only || j->n_pools <= 512u) return 0;
    const int rc = sc3_qsa8_list(j->scores, j->n_pools, sc3_qsa8_room[0], &blk_choice); if (rc) return rc;
    blk_listed = 1u; return blk_choice.k != 0u;
}
void sc3_qsa_blk_exact_worker(const struct sc3_qsa_job *j, uint32_t tid, uint32_t nth) {
    const uint32_t g = (blk_choice.k + 3u) / 4u; sc3_qsa8_exact(&blk_choice, j->pools, 0, 0u, 0u, j->q_out, sc3_qsa8_room[0], g * tid / nth * 4u, g * (tid + 1u) / nth * 4u);
}
#endif
/* marks, a constant: count the scores against j->mark's marks, too */
static inline __attribute__((always_inline)) int blk_score(const struct sc3_qsa_job *j, dma_ring *r, uint32_t tid, uint32_t nth, const int marks) {
#ifdef SC3_QWEN4_QSA_Q8
#define BLK_COUNT(p0, p1) do { const uint32_t e_ = (p1); if (marks) blk_count(j, p0, e_ < j->n_pools ? e_ : j->n_pools, MARK_FROM(j), MARK_STEP, blk_above[tid & 7u]); } while (0)
#else
    (void)marks;
#define BLK_COUNT(p0, p1) do { } while (0)
#endif
    const uint32_t nb = (j->n_pools + 31u) / 32u, full = j->n_pools / 32u, b0 = nb * tid / nth, b1 = nb * (tid + 1u) / nth, end = b1 < full ? b1 : full;
    uint8_t *slots = j->vtcm + 8192u + tid * 4u * SC3_QSA_OPT_SLOT; const uint8_t *q = j->vtcm + SC3_QSA_BLK_Q, *k = BLK_KEYS(j); int rc = 0;
#ifdef SC3_QWEN4_AHEAD
    if (j->n_ahead) { /* they are there; what this token has changed comes through the cache */
        const uint32_t a0 = j->n_ahead * tid / nth, a1 = j->n_ahead * (tid + 1u) / nth;
        if (a1 > a0) { if (gg_pop_timeout(r, 20000000ull) <= 0) return -41; rc |= BLK_SCORE(j->ahead + tid * SC3_QSA_AHEAD_T, a1 - a0, (a1 - a0) * 32u, q, j->scores + (size_t)a0 * 32u); BLK_COUNT(a0 * 32u, a1 * 32u); }
        if (tid == 0u) for (uint32_t b = j->n_ahead; b < nb; b++) rc |= BLK_SCORE(k + (size_t)b * BLK_BYTES, 1u, j->n_pools - b * 32u < 32u ? j->n_pools - b * 32u : 32u, q, j->scores + (size_t)b * 32u);
        if (tid == 0u) BLK_COUNT(j->n_ahead * 32u, nb * 32u);
        return rc ? -55 : 0;
    }
#endif
    for (uint32_t b = b0, in = b0; b < end; b += BLK_SLOT) { /* four slots */
        for (; in < end && in < b + 4u * BLK_SLOT; in += BLK_SLOT)
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(slots + ((in - b0) / BLK_SLOT & 3u) * SC3_QSA_OPT_SLOT), (dma_addr_t)(uintptr_t)(k + (size_t)in * BLK_BYTES), (end - in < BLK_SLOT ? end - in : BLK_SLOT) * BLK_BYTES)) goto lost;
#ifdef SC3_QWEN4_AHEAD
        if (in >= end && j->then && j->then(j->then_arg, r, tid) != 0) goto lost; /* does nothing the second time */
#endif
        if (gg_pop_timeout(r, 20000000ull) <= 0) goto lost;
        const uint32_t n = end - b < BLK_SLOT ? end - b : BLK_SLOT;
        rc |= BLK_SCORE(slots + ((b - b0) / BLK_SLOT & 3u) * SC3_QSA_OPT_SLOT, n, n * 32u, q, j->scores + (size_t)b * 32u);
    }
#ifdef SC3_QWEN4_AHEAD
    if (b0 >= end && j->then && j->then(j->then_arg, r, tid) != 0) goto lost;
#endif
    if (b1 > full) rc |= BLK_SCORE(k + (size_t)full * BLK_BYTES, 1u, j->n_pools % 32u, q, j->scores + (size_t)full * 32u);
    BLK_COUNT(b0 * 32u, b1 * 32u);
    return rc ? -55 : 0;
lost: /* leave no transfer behind for the next user of the ring */
    while (r->push_idx != r->pop_idx) if (gg_pop_timeout(r, 20000000ull) <= 0) break;
    return -41;
}
#ifdef SC3_QWEN4_QSA_Q8
static ASIDE int blk_score_marks(const struct sc3_qsa_job *j, dma_ring *r, uint32_t tid, uint32_t nth) { /* sc3_qsa_blk_score_worker with j->mark */
    if (j->exact > 1u) { blk_share(j, tid, nth); return 0; }
    if (j->exact) { sc3_qsa_blk_exact_worker(j, tid, nth); return 0; }
    const int marks = nth == 8u && blk_marks(j); memset(blk_above[tid & 7u], 0, sizeof blk_above[0]); if (tid == 0u) blk_counted = (uint32_t)marks;
    return marks ? blk_score(j, r, tid, nth, 1) : blk_score(j, r, tid, nth, 0);
}
#endif
int sc3_qsa_blk_score_worker(const struct sc3_qsa_job *j, dma_ring *r, uint32_t tid, uint32_t nth) {
#ifdef SC3_QWEN4_QSA_Q8
    if (j->mark) return blk_score_marks(j, r, tid, nth);
    if (j->exact) { sc3_qsa_blk_exact_worker(j, tid, nth); return 0; }
#endif
    return blk_score(j, r, tid, nth, 0);
}
#endif
#ifdef SC3_QWEN4_QSA_Q8
/* sc3_qsa_hvx_finish past 512 pools, with the choice of sc3_qsa_q8.h */
#ifdef SC3_QWEN4_AHEAD
/* 1: every row's cell is the row itself, as this engine always writes them. Rows checked before are not read again. */
static int qsa_plain(const struct sc3_qsa_job *j) {
    uint32_t r = j->plain ? *j->plain : 0u; const uint32_t valid = j->st->valid, *m = j->meta; if (!j->plain) return 0;
    if (r > valid) r = valid;
    if (valid - r >= 64u) { static const uint32_t two[32] __attribute__((aligned(128))) = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15 };
        HVX_Vector bad = Q6_V_vzero(); r &= ~15u; /* whole vectors of 16 rows; the table is aligned */
        for (; r + 16u <= valid; r += 16u) { if (r % 512u == 0u) Q6_l2fetch_AP((void *)(uintptr_t)(m + (size_t)r * 2u + 1024u), (128ull << 32) | (128u << 16) | 32u); bad = Q6_V_vor_VV(bad, Q6_V_vxor_VV(*(const HVX_Vector *)(m + (size_t)r * 2u), Q6_Vw_vadd_VwVw(*(const HVX_Vector *)two, Q6_V_vsplat_R((int)r)))); }
        for (int n = 64; n >= 4; n >>= 1) bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, n));
        if (Q6_R_vextract_VR(bad, 0)) { *j->plain = 0u; return 0; } }
    for (; r < valid; r++) if (m[(size_t)r * 2u] != r || m[(size_t)r * 2u + 1u] != r) { *j->plain = 0u; return 0; }
    *j->plain = valid; return 1;
}
/* the four rows of each of 512 pools, in order */
static void qsa_pool_rows(const uint32_t *at, uint32_t *sel) {
    static const uint32_t four[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 };
    const HVX_Vector f = *(const HVX_Vector *)four; HVX_Vector *o = (HVX_Vector *)sel;
    for (uint32_t i = 0; i < 16u; i++, o += 4) { const HVX_Vector p = Q6_Vw_vasl_VwR(((const HVX_Vector *)at)[i], 2); const HVX_VectorPair a = Q6_W_vshuff_VVR(p, p, -4), b = Q6_W_vshuff_VVR(Q6_V_lo_W(a), Q6_V_lo_W(a), -8), c = Q6_W_vshuff_VVR(Q6_V_hi_W(a), Q6_V_hi_W(a), -8);
        o[0] = Q6_V_vor_VV(Q6_V_lo_W(b), f); o[1] = Q6_V_vor_VV(Q6_V_hi_W(b), f); o[2] = Q6_V_vor_VV(Q6_V_lo_W(c), f); o[3] = Q6_V_vor_VV(Q6_V_hi_W(c), f); }
}
#endif
static int qsa8_finish(const struct sc3_qsa_job *j) {
    const uint32_t np = j->n_pools, valid = j->st->valid, cap = j->capacity; const uint64_t *cell = (const uint64_t *)j->meta; uint32_t at[512] __attribute__((aligned(128))), n = 0, bad = 0, unordered = 0, exact; int32_t prev = -1;
    if (2048u + valid - np * 4u > SC3_QSA_MAX_SEL) return -64;
    const uint32_t listed = blk_listed; blk_listed = 0u; if (listed && blk_choice.np != np) return -64;
    const int got = listed ? sc3_qsa8_end(&blk_choice, j->scores, j->pools, 0, 0u, 0u, j->q_out, sc3_qsa8_room[0], at, &exact)
                           : sc3_qsa8_pick(j->scores, np, j->pools, 0, 0u, 0u, j->q_out, sc3_qsa8_room[0], at, &exact);
    if (got != 512) return got < 0 ? got : -64;
#ifdef SC3_QWEN4_AHEAD
    if (((uintptr_t)j->sel & 127u) == 0u && ((uintptr_t)j->meta & 127u) == 0u && qsa_plain(j)) { /* the pools rise, so the rows do; all are below valid <= cap */
        qsa_pool_rows(at, j->sel); n = 2048u; for (uint32_t r = np * 4u; r < valid; r++) j->sel[n++] = r;
        j->st->sel_count = n; return 0; }
#endif
    for (uint32_t k = 0; k < 512u + (valid - np * 4u); k++) { const uint32_t r = k < 512u ? at[k] * 4u : np * 4u + k - 512u, e = k < 512u ? 4u : 1u;
        for (uint32_t i = 0; i < e; i++) { const uint32_t c = (uint32_t)(cell[r + i] >> 32); bad |= c >= cap; unordered |= (int32_t)c <= prev; prev = (int32_t)c; j->sel[n++] = c; } }
    if (bad) return -64;
    if (unordered) qsa_heapsort(j->sel, n);
    j->st->sel_count = n; return 0;
}
#endif
int sc3_qsa_opt_finish(const struct sc3_qsa_job *j) {
#ifdef SC3_QWEN4_QSA_Q8
    if (j->n_pools > 512u) return qsa8_finish(j); /* keys_only ends at 512 */
#endif
    if (!j->keys_only) return sc3_qsa_hvx_finish(j);
    /* The list held every earlier row, in order: add this one. */
    if (j->st->sel_count == j->had && (j->pos == 0u || j->sel[j->pos - 1u] < j->pos)) {
        j->sel[j->pos] = j->pos;
        j->st->sel_count = j->pos + 1u;
        return 0;
    }
    memset(j->scores, 0, (size_t)j->n_pools * 4u); /* any scores select every pool */
    return sc3_qsa_hvx_finish(j);
}
#ifdef SC3_PP_BATCH
int sc3_qsa_pp_key(const uint16_t *wk, const float *x, uint16_t *row) {
    float k[128] __attribute__((aligned(128)));
    for (uint32_t g = 0; g < 32u; g++) qsa_rows4((const HVX_Vector *)(wk + (size_t)g * 8192u), (const HVX_Vector *)x, k + g * 4u);
    for (uint32_t i = 0; i < 128u; i++) if (qsa_bad_f32(k[i])) return -55;
    sc3_qsa_opt_f32_to_f16(k, row);
    return 0;
}
void sc3_qsa_pp_query(const uint16_t *wq, const float *x, const float *q_norm, float eps, const float *rope_row, float *q) {
    float n[128];
    for (uint32_t g = 0; g < 128u; g++) qsa_rows4((const HVX_Vector *)(wq + (size_t)g * 8192u), (const HVX_Vector *)x, q + g * 4u);
    for (uint32_t h = 0; h < 4u; h++) { qsa_rmsnorm_rope128(q + h * 128u, q_norm, eps, rope_row, rope_row + 32u, n); memcpy(q + h * 128u, n, sizeof n); }
}
void sc3_qsa_pp_norm(float *q, const float *q_norm, float eps, const float *rope_row) { float n[128]; for (uint32_t h = 0; h < 4u; h++) { qsa_rmsnorm_rope128(q + h * 128u, q_norm, eps, rope_row, rope_row + 32u, n); memcpy(q + h * 128u, n, sizeof n); } }
void sc3_qsa_pp_pool(uint32_t pool, const uint16_t *raw, const uint32_t *meta, const float *k_norm, float eps, const float *rope_tab, uint16_t *pools) { qsa_build_pool(pool, raw, meta, k_norm, eps, rope_tab, pools); }
#endif
#endif
#endif
