/* See sc3_gdn_opt.h. DSP-only. */
#ifndef SC3_LOOP_SHIFT /* with SC3_ALIGN128 every function begins on a 128-byte line; 32 bytes of nop then keep the ends of these functions' long loops off such lines (sim-test/loop-starts.py --128) */
#ifdef SC3_ALIGN128
#define SC3_LOOP_SHIFT __asm__ __volatile__(".rept 8\n{ nop }\n.endr");
#else
#define SC3_LOOP_SHIFT
#endif
#endif
#include "sc3_gdn_opt.h"
#include <string.h>

#define SF(q)       Q6_Vsf_equals_Vqf32(q)
#define MUL(a, b)   Q6_Vqf32_vmpy_VsfVsf(a, b)
#define ADDQ(a, b)  Q6_Vqf32_vadd_Vqf32Vqf32(a, b)
#define ADDQS(a, b) Q6_Vqf32_vadd_Vqf32Vsf(a, b)

/* The original scales with scalar IEEE sfmpy/sfsub. qf32 products differ from
 * those in the last bit about half the time, so these stay scalar. Intrinsics
 * keep the auto-vectorizer from turning them into qf32 after all. */
#define FMUL(a, b) Q6_R_sfmpy_RR(a, b)
#define FSUB(a, b) Q6_R_sfsub_RR(a, b)
static inline HVX_Vector splat_sf(float f) { int32_t b; memcpy(&b, &f, 4); return Q6_V_vsplat_R(b); }
static inline HVX_Vector ld(const float *p) { return *(const HVX_UVector *)p; }

/* Horizontal sum of a qf32 vector; the result is lane 0 (sf). Each level adds
 * the rotated sf value to the unrounded qf32 one, as gdn_vhsum compiles. */
static inline HVX_Vector hsum_from(HVX_Vector t) {
    t = ADDQS(t, Q6_V_vror_VR(SF(t), 32));
    t = ADDQS(t, Q6_V_vror_VR(SF(t), 16));
    t = ADDQS(t, Q6_V_vror_VR(SF(t), 8));
    t = ADDQS(t, Q6_V_vror_VR(SF(t), 4));
    return SF(t);
}
static inline HVX_Vector hsum_qf(HVX_Vector t) { return hsum_from(ADDQS(t, Q6_V_vror_VR(SF(t), 64))); }
/* Append lane 0 of v: after 32 appends lane i holds value i. */
static inline HVX_Vector push_lane(HVX_Vector acc, HVX_Vector v) { return Q6_V_valign_VVR(v, acc, 4); }

void sc3_gdn_opt_scale(float *p, uint32_t n, float a) {
    float t[256] __attribute__((aligned(128))); /* p is VTCM: no scalar access there */
    HVX_Vector *vt = (HVX_Vector *)t, *vp = (HVX_Vector *)p;
    for (uint32_t i = 0; i < n; i += 256u, vp += 8) {
        const uint32_t m = n - i < 256u ? n - i : 256u;
        for (uint32_t v = 0; v < m / 32u; v++) vt[v] = vp[v];
        for (uint32_t e = 0; e < m; e += 4u) {
            float t0 = FMUL(a, t[e]), t1 = FMUL(a, t[e + 1u]), t2 = FMUL(a, t[e + 2u]), t3 = FMUL(a, t[e + 3u]);
            t[e] = t0; t[e + 1u] = t1; t[e + 2u] = t2; t[e + 3u] = t3;
        }
        for (uint32_t v = 0; v < m / 32u; v++) vp[v] = vt[v];
    }
}

/* ---- beta/alpha projection + gate prep ---- */
#define BA_K 2048u
#define BA_NB (BA_K / 32u)
#define BA_ROW (BA_NB * 34u)

/* The 64 fp16 block scales of a row as f32. */
static void row_scales(const uint8_t *rp, float *d) {
    uint16_t h[BA_NB] __attribute__((aligned(128)));
    uint32_t odd = 0;
    for (uint32_t b = 0; b < BA_NB; b++) {
        uint32_t u = *(const uint16_t *)(rp + b * 34u), e = u & 0x7C00u;
        h[b] = (uint16_t)u;
        odd |= (uint32_t)(e == 0x7C00u) | (uint32_t)(e == 0u);
    }
    if (odd) { /* zero, subnormal, Inf or NaN scale in this row */
        for (uint32_t b = 0; b < BA_NB; b++) {
            uint32_t s = (uint32_t)(h[b] & 0x8000u) << 16, e = (h[b] >> 10) & 31u, m = h[b] & 0x3FFu, f;
            if (e == 0u) {
                float v = (float)m * 5.9604644775390625e-8f; /* m * 2^-24, exact */
                memcpy(&f, &v, 4); f |= s;
            } else f = e == 31u ? (s | 0x7F800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
            memcpy(d + b, &f, 4);
        }
        return;
    }
    HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(*(const HVX_Vector *)h);
    const HVX_Vector sgn = Q6_V_vsplat_R(0x8000), mag = Q6_V_vsplat_R(0x7FFF), bias = Q6_V_vsplat_R(112 << 23);
    for (int i = 0; i < 2; i++) {
        HVX_Vector v = i ? Q6_V_hi_W(w) : Q6_V_lo_W(w);
        HVX_Vector m = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_V_vand_VV(v, mag), 13), bias);
        ((HVX_Vector *)d)[i] = Q6_V_vor_VV(m, Q6_Vw_vasl_VwR(Q6_V_vand_VV(v, sgn), 16));
    }
}
/* The 32 int8 weights of block b as f32, never reading outside the row. */
static inline HVX_Vector blk_sf(const uint8_t *rp, uint32_t b) {
    const uint8_t *p = rp + b * 34u;
    HVX_Vector v = b < 4u ? *(const HVX_UVector *)(p + 2) : Q6_V_vror_VR(*(const HVX_UVector *)(p + 34 - 128), 96);
    return Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(v)))));
}
/* Four consecutive Q8_0 rows; same step order per row as the one-row kernel. */
static void q80_rows4(const uint8_t *w, const float *x, float *y) {
    float d[4][BA_NB] __attribute__((aligned(128)));
    float t[32] __attribute__((aligned(128)));
    HVX_Vector a0 = Q6_V_vzero(), a1 = a0, a2 = a0, a3 = a0;
    for (uint32_t i = 0; i < 4u; i++) row_scales(w + i * BA_ROW, d[i]);
    for (uint32_t b = 0; b < BA_NB; b++) {
        const HVX_Vector vx = ld(x + b * 32u);
        HVX_Vector p0 = SF(MUL(blk_sf(w, b), vx)), p1 = SF(MUL(blk_sf(w + BA_ROW, b), vx));
        HVX_Vector p2 = SF(MUL(blk_sf(w + 2u * BA_ROW, b), vx)), p3 = SF(MUL(blk_sf(w + 3u * BA_ROW, b), vx));
        p0 = SF(MUL(p0, splat_sf(d[0][b]))); p1 = SF(MUL(p1, splat_sf(d[1][b])));
        p2 = SF(MUL(p2, splat_sf(d[2][b]))); p3 = SF(MUL(p3, splat_sf(d[3][b])));
        a0 = SF(Q6_Vqf32_vadd_VsfVsf(a0, p0)); a1 = SF(Q6_Vqf32_vadd_VsfVsf(a1, p1));
        a2 = SF(Q6_Vqf32_vadd_VsfVsf(a2, p2)); a3 = SF(Q6_Vqf32_vadd_VsfVsf(a3, p3));
    }
    HVX_Vector acc = Q6_V_vzero();
#define ROW_SUM(a) acc = push_lane(acc, hsum_from(Q6_Vqf32_vadd_VsfVsf(a, Q6_V_vror_VR(a, 64))))
    ROW_SUM(a0); ROW_SUM(a1); ROW_SUM(a2); ROW_SUM(a3);
#undef ROW_SUM
    *(HVX_Vector *)t = acc;
    for (uint32_t i = 0; i < 4u; i++) y[i] = t[28u + i];
}
#ifdef SC3_QWEN4_GDN_OPT2
/* Four BF16 rows at once (rp[i] = row i); per row the same order as
 * sc3_gdn_bf16_gemv_worker. Widening with zeros and shifting left by 16 is
 * exactly the scalar conversion. */
static void bf16_rows4(const uint16_t *const rp[4], const float *x, float y[4]) { SC3_LOOP_SHIFT
    float t[32] __attribute__((aligned(128)));
    HVX_Vector a0 = Q6_V_vzero(), a1 = a0, a2 = a0, a3 = a0;
    for (uint32_t k = 0; k < BA_K; k += 64u) {
        const HVX_Vector x0 = ld(x + k), x1 = ld(x + k + 32u);
#define BF_ROW(i, a) do { \
        HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(*(const HVX_UVector *)(rp[i] + k)); \
        a = SF(Q6_Vqf32_vadd_VsfVsf(a, SF(MUL(Q6_Vw_vasl_VwR(Q6_V_lo_W(w), 16), x0)))); \
        a = SF(Q6_Vqf32_vadd_VsfVsf(a, SF(MUL(Q6_Vw_vasl_VwR(Q6_V_hi_W(w), 16), x1)))); } while (0)
        BF_ROW(0, a0); BF_ROW(1, a1); BF_ROW(2, a2); BF_ROW(3, a3);
#undef BF_ROW
    }
    HVX_Vector acc = Q6_V_vzero();
#define ROW_SUM(a) acc = push_lane(acc, hsum_from(Q6_Vqf32_vadd_VsfVsf(a, Q6_V_vror_VR(a, 64))))
    ROW_SUM(a0); ROW_SUM(a1); ROW_SUM(a2); ROW_SUM(a3);
#undef ROW_SUM
    *(HVX_Vector *)t = acc;
    for (uint32_t i = 0; i < 4u; i++) y[i] = t[28u + i];
}
static inline void l2f(const void *p, uint32_t stride, uint32_t width, uint32_t height) {
    Q6_l2fetch_AP((void *)p, (long long)(((uint64_t)stride << 32) | (width << 16) | height));
}
void sc3_gdn_opt2_prefetch(const uint8_t *ba_w, int bf16, const float *conv_w, uint32_t tid, uint32_t nth) {
    const uint32_t row = bf16 ? BA_K * 2u : BA_ROW, n = 32u / nth;
    l2f(ba_w + tid * n * row, row, row, n);
    l2f(ba_w + (32u + tid * n) * row, row, row, n);
    l2f(conv_w + tid * (8192u / nth), 32768u, 32768u / nth, 4u);
}
void sc3_gdn_opt2_prefetch_ring(const float *ring, uint32_t tid, uint32_t nth) {
    l2f(ring + tid * (8192u / nth), 32768u, 32768u / nth, 3u);
}
int sc3_gdn_opt2_load_state(dma_ring *r, uint8_t *vtcm, const float *state, uint32_t tid, uint32_t nth) {
    for (uint32_t i = 0, h = tid; h < 32u; h += nth, i++)
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(vtcm + i * 65536u), (dma_addr_t)(uintptr_t)(state + h * 16384u),
                       512u, 512u, 512u, 128u)) return -41;
    return 0;
}
int sc3_gdn_opt2_drain(dma_ring *r, uint32_t nth) {
    for (uint32_t i = 0; i < 32u / nth; i++) if (gg_pop_timeout(r, 2000000ull) < 0) return -41;
    return 0;
}
#endif
static inline int bad_f32(float x) { uint32_t u; memcpy(&u, &x, 4); return (u & 0x7F800000u) == 0x7F800000u; }

void sc3_gdn_opt_ba_gate_worker(const uint8_t *w, int bf16, const float *x, float *ba,
                                const float *dt_bias, const float *ssm_a,
                                float *beta_out, float *g_out, int32_t *err,
                                uint32_t tid, uint32_t nth) {
    const uint32_t n = 32u / nth, h0 = tid * n;
    for (uint32_t h = h0; h < h0 + n; h += 4u) {
        if (bf16) {
#ifdef SC3_QWEN4_GDN_OPT2
            const uint16_t *b = (const uint16_t *)w + h * BA_K, *a = b + 32u * BA_K;
            bf16_rows4((const uint16_t *const[4]){ b, b + BA_K, b + 2u * BA_K, b + 3u * BA_K }, x, ba + h);
            bf16_rows4((const uint16_t *const[4]){ a, a + BA_K, a + 2u * BA_K, a + 3u * BA_K }, x, ba + 32u + h);
#else
            for (uint32_t i = 0; i < 4u; i++) {
                sc3_gdn_bf16_gemv_worker((const uint16_t *)w, x, ba, 64u, BA_K, h + i, 64u);
                sc3_gdn_bf16_gemv_worker((const uint16_t *)w, x, ba, 64u, BA_K, 32u + h + i, 64u);
            }
#endif
        } else {
            q80_rows4(w + h * BA_ROW, x, ba + h);
            q80_rows4(w + (32u + h) * BA_ROW, x, ba + 32u + h);
        }
    }
    for (uint32_t h = h0; h < h0 + n; h++) {
        const float br = ba[h], ar = ba[32u + h], dt = dt_bias[h], sa = ssm_a[h];
        if (bad_f32(br) || bad_f32(ar) || bad_f32(dt) || bad_f32(sa)) { err[h] = -55; continue; }
        if (!(sa < 0.0f)) { err[h] = -56; continue; }
        beta_out[h] = elem_sigmoid_f32(br);
        g_out[h] = sc3_gdn_softplus_f32(ar + dt) * sa;
        err[h] = 0;
    }
}

void sc3_gdn_opt_conv_norm_worker(float *ring, const float *qkv, const float *conv_w,
                                  float *conv_out, float eps, uint32_t tid, uint32_t nth) {
    const uint32_t n = 64u / nth; /* heads of 128 channels: 16 q, 16 k, 32 v */
    sc3_gdn_conv_silu_worker(ring, qkv, conv_w, conv_out, tid, nth);
    for (uint32_t h = tid * n; h < (tid + 1u) * n && h < 32u; h++)
        sc3_gdn_l2norm_qk_worker(conv_out, conv_out + 2048u, eps, h, 32u);
}

/* ---- recurrent step ---- */
struct vec4 { HVX_Vector a, b, c, d; };

/* qf32 sum over one row of sf(row * decay) * k */
static inline HVX_Vector dot_k(const HVX_Vector *m, HVX_Vector dec, const struct vec4 *k) {
    HVX_Vector p0 = MUL(SF(MUL(m[0], dec)), k->a), p1 = MUL(SF(MUL(m[1], dec)), k->b);
    HVX_Vector p2 = MUL(SF(MUL(m[2], dec)), k->c), p3 = MUL(SF(MUL(m[3], dec)), k->d);
    return ADDQ(ADDQ(p0, p1), ADDQ(p2, p3));
}
/* row = sf(row * decay + delta * k); returns the qf32 sum of row * q */
static inline HVX_Vector update_dot_q(HVX_Vector *m, HVX_Vector dec, HVX_Vector del,
                                      const struct vec4 *k, const struct vec4 *q) {
    HVX_Vector m0 = SF(ADDQ(MUL(m[0], dec), MUL(del, k->a))), m1 = SF(ADDQ(MUL(m[1], dec), MUL(del, k->b)));
    HVX_Vector m2 = SF(ADDQ(MUL(m[2], dec), MUL(del, k->c))), m3 = SF(ADDQ(MUL(m[3], dec), MUL(del, k->d)));
    m[0] = m0; m[1] = m1; m[2] = m2; m[3] = m3;
    return ADDQ(ADDQ(MUL(m0, q->a), MUL(m1, q->b)), ADDQ(MUL(m2, q->c), MUL(m3, q->d)));
}
/* One 128x128 head, 32 rows at a time: all k-dots, then all deltas, then the
 * update and q-dots. Rows are independent, so only the order changes. */
static void step_head(HVX_Vector *M, const float *qh, const float *kh, const float *vh,
                      float g, float beta, float *oh) {
    const HVX_Vector dec = splat_sf(elem_exp2_f32(g * 1.4426950408889634f));
    const struct vec4 k = { ld(kh), ld(kh + 32), ld(kh + 64), ld(kh + 96) };
    const struct vec4 q = { ld(qh), ld(qh + 32), ld(qh + 64), ld(qh + 96) };
    float dot[32] __attribute__((aligned(128)));
    int32_t del[32];
    for (uint32_t j = 0; j < 128u; j += 32u, M += 128) {
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t i = 0; i < 32u; i += 4u) {
            HVX_Vector *m = M + i * 4u;
            HVX_Vector t0 = hsum_qf(dot_k(m, dec, &k)), t1 = hsum_qf(dot_k(m + 4, dec, &k));
            HVX_Vector t2 = hsum_qf(dot_k(m + 8, dec, &k)), t3 = hsum_qf(dot_k(m + 12, dec, &k));
            acc = push_lane(push_lane(push_lane(push_lane(acc, t0), t1), t2), t3);
        }
        *(HVX_Vector *)dot = acc;
        for (uint32_t i = 0; i < 32u; i++) {
            float f = FMUL(beta, FSUB(vh[j + i], dot[i]));
            memcpy(del + i, &f, 4);
        }
        for (uint32_t i = 0; i < 32u; i += 4u) {
            HVX_Vector *m = M + i * 4u;
            HVX_Vector t0 = hsum_qf(update_dot_q(m, dec, Q6_V_vsplat_R(del[i]), &k, &q));
            HVX_Vector t1 = hsum_qf(update_dot_q(m + 4, dec, Q6_V_vsplat_R(del[i + 1u]), &k, &q));
            HVX_Vector t2 = hsum_qf(update_dot_q(m + 8, dec, Q6_V_vsplat_R(del[i + 2u]), &k, &q));
            HVX_Vector t3 = hsum_qf(update_dot_q(m + 12, dec, Q6_V_vsplat_R(del[i + 3u]), &k, &q));
            acc = push_lane(push_lane(push_lane(push_lane(acc, t0), t1), t2), t3);
        }
        *(HVX_Vector *)dot = acc;
        for (uint32_t i = 0; i < 32u; i++) oh[j + i] = FMUL(dot[i], 0.08838834764831845f);
    }
}

int sc3_gdn_opt_step_norm_worker(dma_ring *r, uint8_t *vtcm, float *state,
                                 const float *q, const float *k, const float *v,
                                 const float *g, const float *beta, float *step_out,
                                 const float *z, const float *ssm_norm, float *gated,
                                 float eps, uint32_t tid, uint32_t nth) {
    uint32_t i, h;
#ifndef SC3_QWEN4_GDN_OPT2 /* there the loads were queued two phases earlier */
    /* Every head has its own buffer, so a load never waits for a store. */
    for (i = 0, h = tid; h < 32u; h += nth, i++)
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(vtcm + i * 65536u), (dma_addr_t)(uintptr_t)(state + h * 16384u),
                       512u, 512u, 512u, 128u)) return -41;
#endif
    for (i = 0, h = tid; h < 32u; h += nth, i++) {
        const uint32_t qk = (h & 15u) * 128u;
        if (gg_pop_timeout(r, 2000000ull) < 0) return -41;
        step_head((HVX_Vector *)(vtcm + i * 65536u), q + qk, k + qk, v + h * 128u, g[h], beta[h], step_out + h * 128u);
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(state + h * 16384u), (dma_addr_t)(uintptr_t)(vtcm + i * 65536u),
                       512u, 512u, 512u, 128u)) return -41;
        sc3_gdn_gated_rmsnorm_worker(step_out, z, ssm_norm, gated, eps, h, 32u);
    }
    for (; i > 0; i--) if (gg_pop_timeout(r, 2000000ull) < 0) return -41;
    return 0;
}
#ifdef SC3_QWEN4_GDN_EARLY
int sc3_gdn_early_step_worker(dma_ring *r, uint8_t *vtcm, float *state, const float *q, const float *k, const float *v,
                              const float *g, const float *beta, float *step_out, const float *z, const float *ssm_norm,
                              float *gated, float eps, uint32_t tid, uint32_t nth) {
    const uint32_t n = 32u / nth;
    for (uint32_t i = 0, h = tid * n; i < n; i++, h++) {
        const uint32_t qk = (h & 15u) * 128u;
        if (gg_pop_timeout(r, 2000000ull) <= 0) return -41;
        step_head((HVX_Vector *)(vtcm + i * 65536u), q + qk, k + qk, v + h * 128u, g[h], beta[h], step_out + h * 128u);
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(state + h * 16384u), (dma_addr_t)(uintptr_t)(vtcm + i * 65536u),
                       512u, 512u, 512u, 128u)) return -41;
        sc3_gdn_gated_rmsnorm_worker(step_out, z, ssm_norm, gated, eps, h, 32u);
    }
    return 0;
}
#endif
#ifdef SC3_QWEN4_GDN_LATE_Z
int sc3_gdn_late_head(dma_ring *r, uint8_t *m, float *state, const float *q, const float *k, const float *v, const float *g, const float *beta,
                      float *step_out, const float *z, const float *ssm_norm, float *gated, float eps, uint32_t h) {
    const uint32_t qk = (h & 15u) * 128u;
    step_head((HVX_Vector *)m, q + qk, k + qk, v + h * 128u, g[h], beta[h], step_out + h * 128u);
    if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(state + h * 16384u), (dma_addr_t)(uintptr_t)m, 512u, 512u, 512u, 128u)) return -41;
    sc3_gdn_gated_rmsnorm_worker(step_out, z, ssm_norm, gated, eps, h, 32u);
    return 0;
}
#endif
#ifdef SC3_QWEN4_GDN_LAZY
static inline HVX_Vector pair_sum(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair w = Q6_W_vdeal_VVR(b, a, -4); return SF(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(w), Q6_V_hi_W(w))); }
static inline HVX_Vector dot4(const HVX_Vector *m, const struct vec4 *x) { return ADDQ(ADDQ(MUL(m[0], x->a), MUL(m[1], x->b)), ADDQ(MUL(m[2], x->c), MUL(m[3], x->d))); }
static inline HVX_Vector tree16(const HVX_Vector *s) {
    HVX_Vector a[8], b[4];
    #pragma unroll
    for (int i = 0; i < 8; i++) a[i] = pair_sum(s[2 * i], s[2 * i + 1]);
    #pragma unroll
    for (int i = 0; i < 4; i++) b[i] = pair_sum(a[2 * i], a[2 * i + 1]);
    return pair_sum(pair_sum(b[0], b[1]), pair_sum(b[2], b[3]));
}
static inline struct vec4 vec4_of(const float *p) { const struct vec4 v = { ld(p), ld(p + 32), ld(p + 64), ld(p + 96) }; return v; }
void sc3_gdn_lazy_init(struct sc3_gdn_lazy *z, uint32_t layer) { memset(z, 0, sizeof *z); for (uint32_t h = 0; h < 32u; h++) z->d[h] = 1.0f; z->cap = 1u + layer % SC3_GDN_LAZY_T; }
#ifdef SC3_PP_SMALL
void sc3_gdn_lazy_take(struct sc3_gdn_lazy *z, uint32_t n) {
    for (uint32_t h = 0; h < 32u; h++) { float p = 1.0f; for (uint32_t j = n; j-- > 0u;) { z->c[h][j] = p; p *= z->dec[h][j]; } z->d[h] = p; }
    z->n = n;
}
#endif
#ifdef SC3_TWINS
void sc3_gdn_lazy_ahead_of(const struct sc3_gdn_lazy *z, uint32_t h, uint32_t n) {
    if (!z->n) return;
    l2f(z->del[0] + h * 128u, 16384u, n * 512u, z->n);
    const uint32_t a = h & 15u, m = a + n > 16u ? 16u - a : n; l2f(z->k[0] + a * 128u, 8192u, m * 512u, z->n); if (m < n) l2f(z->k[0], 8192u, (n - m) * 512u, z->n); /* k of heads 16 to 31 is that of 0 to 15 */
}
void sc3_gdn_lazy_ahead(const struct sc3_gdn_lazy *z, uint32_t tid, uint32_t nth) { sc3_gdn_lazy_ahead_of(z, tid * (32u / nth), 32u / nth); }
#else
void sc3_gdn_lazy_ahead(const struct sc3_gdn_lazy *z, uint32_t tid, uint32_t nth) {
    const uint32_t n = 32u / nth, h = tid * n; if (!z->n) return;
    l2f(z->del[0] + h * 128u, 16384u, n * 512u, z->n); l2f(z->k[0] + (h & 15u) * 128u, 8192u, n * 512u, z->n);
}
#endif
/* M = d M + the sum over j < N of f[j] kv[j]^T; rows of 128 numbers */
static inline __attribute__((always_inline)) void fold_in(HVX_Vector *M, uint32_t rows, HVX_Vector d, const float (*f)[128], const HVX_Vector *const *kv, uint32_t N) {
    static const uint8_t words[128] __attribute__((aligned(128))) = { /* vdelta: with every byte xor 4 i, word i everywhere */
#define W4(n) n, n, n, n
#define W16(n) W4(n), W4(n + 4), W4(n + 8), W4(n + 12)
        W16(0), W16(16), W16(32), W16(48), W16(64), W16(80), W16(96), W16(112) };
#undef W4
#undef W16
    for (uint32_t i = 0; i < rows; i++, M += 4) {
        const HVX_Vector at = Q6_V_vxor_VV(*(const HVX_Vector *)words, Q6_Vb_vsplat_R((int)(4u * (i & 31u))));
#define PICK(j) Q6_V_vdelta_VV(((const HVX_Vector *)f[j])[i >> 5], at)
        HVX_Vector a = MUL(M[0], d), b = MUL(M[1], d), c = MUL(M[2], d), e = MUL(M[3], d);
        uint32_t j = 0;
        for (; j + 4u <= N; j += 4u) { /* four of the list at a time: the products of two are added to each other first, so that fewer sums wait */
            const HVX_Vector s0 = PICK(j), s1 = PICK(j + 1u), s2 = PICK(j + 2u), s3 = PICK(j + 3u), *k0 = kv[j], *k1 = kv[j + 1u], *k2 = kv[j + 2u], *k3 = kv[j + 3u];
#define FOLD4(x, v) x = ADDQ(x, ADDQ(ADDQ(MUL(s0, k0[v]), MUL(s1, k1[v])), ADDQ(MUL(s2, k2[v]), MUL(s3, k3[v]))))
            FOLD4(a, 0); FOLD4(b, 1); FOLD4(c, 2); FOLD4(e, 3);
#undef FOLD4
        }
        for (; j < N; j++) { const HVX_Vector s = PICK(j); a = ADDQ(a, MUL(s, kv[j][0])); b = ADDQ(b, MUL(s, kv[j][1])); c = ADDQ(c, MUL(s, kv[j][2])); e = ADDQ(e, MUL(s, kv[j][3])); }
        M[0] = SF(a); M[1] = SF(b); M[2] = SF(c); M[3] = SF(e);
    }
#undef PICK
}
__attribute__((noinline)) void sc3_gdn_lazy_fold(HVX_Vector *M, struct sc3_gdn_lazy *z, uint32_t h, uint32_t n, const float *del, const float *k) {
    float f[SC3_GDN_LAZY_T][128] __attribute__((aligned(128))); const HVX_Vector *kv[SC3_GDN_LAZY_T]; const HVX_Vector d = splat_sf(z->d[h]); uint32_t N = n;
    for (uint32_t j = 0; j < n; j++) { const HVX_Vector c = splat_sf(z->c[h][j]); const HVX_Vector *x = (const HVX_Vector *)(z->del[j] + h * 128u); for (uint32_t i = 0; i < 4u; i++) ((HVX_Vector *)f[j])[i] = SF(MUL(x[i], c)); kv[j] = (const HVX_Vector *)(z->k[j] + (h & 15u) * 128u); }
    if (del) { memcpy(f[N], del, 512u); kv[N++] = (const HVX_Vector *)k; }
    fold_in(M, 128u, d, (const float (*)[128])f, kv, N);
    z->d[h] = 1.0f;
}
__attribute__((noinline)) void sc3_gdn_lazy_step(const HVX_Vector *M, struct sc3_gdn_lazy *z, const float *qh, const float *kh, const float *vh, float g, float beta, float *oh, uint32_t h) {
    const uint32_t n = z->n; const float dec = elem_exp2_f32(g * 1.4426950408889634f), D = FMUL(z->d[h], dec); const struct vec4 k = vec4_of(kh), q = vec4_of(qh);
    HVX_Vector A[4], B[4], s[16], t[16]; float w[32] __attribute__((aligned(128)));
    z->d[h] = D; for (uint32_t j = 0; j < n; j++) z->c[h][j] = FMUL(z->c[h][j], dec);
    const HVX_Vector *m = M; const HVX_Vector dv = splat_sf(D), bv = splat_sf(beta);
    for (uint32_t j = 0; j < 4u; j++) { /* the stored state times k and q, 32 rows at a time */
        HVX_Vector x[2], y[2];
        for (uint32_t e = 0; e < 2u; e++, m += 64) {
            for (uint32_t i = 0; i < 16u; i++) { s[i] = SF(dot4(m + 4u * i, &k)); t[i] = SF(dot4(m + 4u * i, &q)); }
            x[e] = tree16(s); y[e] = tree16(t); }
        A[j] = SF(MUL(pair_sum(x[0], x[1]), dv)); B[j] = SF(MUL(pair_sum(y[0], y[1]), dv)); /* sums over a loop stay in sf: a qf32 zero, as at the start of a text, swallows small numbers */
    }
    /* k_j . k in lanes 0 to 7, k_j . q in 8 to 15, and k . q in lane 15: the list has at most 7 tokens here */
    for (uint32_t i = 0; i < 16u; i++) s[i] = Q6_V_vzero();
    for (uint32_t j = 0; j < n; j++) { const HVX_Vector *kj = (const HVX_Vector *)(z->k[j] + (h & 15u) * 128u); s[j] = SF(dot4(kj, &k)); s[8u + j] = SF(dot4(kj, &q)); }
    { const HVX_Vector kk[4] = { k.a, k.b, k.c, k.d }; s[15] = SF(dot4(kk, &q)); }
    { const HVX_Vector x = tree16(s); *(HVX_Vector *)w = pair_sum(x, x); }
    for (uint32_t j = 0; j < n; j++) {
        const HVX_Vector *x = (const HVX_Vector *)(z->del[j] + h * 128u), a = splat_sf(FMUL(w[j], z->c[h][j])), b = splat_sf(FMUL(w[8u + j], z->c[h][j]));
        #pragma unroll
        for (uint32_t i = 0; i < 4u; i++) { A[i] = SF(ADDQS(MUL(x[i], a), A[i])); B[i] = SF(ADDQS(MUL(x[i], b), B[i])); }
    }
    HVX_Vector *del = (HVX_Vector *)(z->del[n] + h * 128u), *o = (HVX_Vector *)oh; const HVX_Vector kq = splat_sf(w[15]), sc = splat_sf(0.08838834764831845f);
    for (uint32_t i = 0; i < 4u; i++) {
        const HVX_Vector x = SF(MUL(SF(Q6_Vqf32_vsub_VsfVsf(ld(vh + 32u * i), A[i])), bv)); del[i] = x; o[i] = SF(MUL(SF(ADDQS(MUL(x, kq), B[i])), sc));
    }
    if (h < 16u) { HVX_Vector *kn = (HVX_Vector *)(z->k[n] + h * 128u); kn[0] = k.a; kn[1] = k.b; kn[2] = k.c; kn[3] = k.d; }
    z->c[h][n] = 1.0f;
}
int sc3_gdn_lazy_head(dma_ring *r, uint8_t *m, float *state, struct sc3_gdn_lazy *z, const float *q, const float *k, const float *v, const float *g, const float *beta,
                      float *step_out, const float *zz, const float *ssm_norm, float *gated, float eps, uint32_t h, uint32_t *stored) {
    const uint32_t qk = (h & 15u) * 128u;
    sc3_gdn_lazy_step((HVX_Vector *)m, z, q + qk, k + qk, v + h * 128u, g[h], beta[h], step_out + h * 128u, h);
    if (z->fold) sc3_gdn_lazy_fold((HVX_Vector *)m, z, h, z->n, z->del[z->n] + h * 128u, k + qk); /* with the present k: the list's may still be on its way from the thread that has head h - 16 */
    *stored = z->fold;
    if (z->fold && !gg_push2d(r, (dma_addr_t)(uintptr_t)(state + h * 16384u), (dma_addr_t)(uintptr_t)m, 512u, 512u, 512u, 128u)) return -41;
    sc3_gdn_gated_rmsnorm_worker(step_out, zz, ssm_norm, gated, eps, h, 32u);
    return 0;
}
int sc3_gdn_lazy_settle_share(dma_ring *r, uint8_t *vtcm, float *state, struct sc3_gdn_lazy *z, uint32_t tid, uint32_t nth) {
    const uint32_t n = 32u / nth; sc3_gdn_lazy_ahead(z, tid, nth);
    for (uint32_t i = 0; i < n; i++) if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(vtcm + i * 65536u), (dma_addr_t)(uintptr_t)(state + (tid * n + i) * 16384u), 512u, 512u, 512u, 128u)) return -41;
    for (uint32_t i = 0; i < n; i++) { if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; sc3_gdn_lazy_fold((HVX_Vector *)(vtcm + i * 65536u), z, tid * n + i, z->n, NULL, NULL); }
    for (uint32_t i = 0; i < n; i++) if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(state + (tid * n + i) * 16384u), (dma_addr_t)(uintptr_t)(vtcm + i * 65536u), 512u, 512u, 512u, 128u)) return -41;
    for (uint32_t i = 0; i < n; i++) if (gg_pop_timeout(r, 2000000ull) <= 0) return -41;
    return 0;
}
#if defined(SC3_PP_SMALL) && defined(SC3_STEPS_MULTI)
/* DeltaProduct: up to 32 heads with keys of their own and values of 64. The two change places in the list, whose room is for 32 times 128 numbers and 16 times 128: k in del, delta in k */
__attribute__((noinline)) void sc3_gdn_lazy_fold_half(HVX_Vector *M, struct sc3_gdn_lazy *z, uint32_t h, uint32_t n) {
    float f[SC3_GDN_LAZY_T][128] __attribute__((aligned(128))); const HVX_Vector *kv[SC3_GDN_LAZY_T]; const HVX_Vector d = splat_sf(z->d[h]);
    for (uint32_t j = 0; j < n; j++) { const HVX_Vector c = splat_sf(z->c[h][j]), *x = (const HVX_Vector *)(z->k[j] + h * 64u); for (uint32_t i = 0; i < 2u; i++) ((HVX_Vector *)f[j])[i] = SF(MUL(x[i], c)); kv[j] = (const HVX_Vector *)(z->del[j] + h * 128u); }
    fold_in(M, 64u, d, (const float (*)[128])f, kv, n);
    z->d[h] = 1.0f;
}
#endif
#endif
#if defined(SC3_TWO_TOK) && defined(SC3_QWEN4_GDN_OPT2)
#include "sc3_gdn_tokens.h"
static void head_token(const struct sc3_gdn_tokens *t, uint32_t i, uint8_t *m, uint32_t h) {
    uint8_t *w = t->ws[i]; const float *cv = SC3_GT_CONV(w); const uint32_t qk = (h & 15u) * 128u;
    step_head((HVX_Vector *)m, cv + qk, cv + 2048u + qk, cv + 4096u + h * 128u, SC3_GT_G(w)[h], SC3_GT_BETA(w)[h], SC3_GT_STEP(w) + h * 128u);
    sc3_gdn_gated_rmsnorm_worker(SC3_GT_STEP(w), SC3_GT_QKVZ(w) + 8192u, t->norm, SC3_GT_GATED(w), t->eps, h, 32u);
}
static int head_store(dma_ring *r, float *state, const uint8_t *m, uint32_t h) {
    return gg_push2d(r, (dma_addr_t)(uintptr_t)(state + h * 16384u), (dma_addr_t)(uintptr_t)m, 512u, 512u, 512u, 128u) ? 0 : -41;
}
int sc3_gdn_tokens_share(const struct sc3_gdn_tokens *t, dma_ring *r, uint8_t *vtcm, uint32_t tid, uint32_t nth) {
    const uint32_t n = t->n, per = 32u / nth;
    if (t->phase == 3u) return sc3_gdn_opt2_drain(r, nth);
    if (t->phase == 0u) {
        sc3_gdn_opt2_prefetch(t->ba_w, (int)t->bf16, t->conv_w, tid, nth);
        const int rc = sc3_gdn_opt2_load_state(r, vtcm, t->state[0], tid, nth);
        if (rc) return rc;
        for (uint32_t i = 0; i < n; i++) { uint8_t *w = t->ws[i];
            sc3_gdn_opt_ba_gate_worker(t->ba_w, (int)t->bf16, t->x[i], SC3_GT_BA(w), t->dt, t->a, SC3_GT_BETA(w), SC3_GT_G(w), SC3_GT_ERR(w), tid, nth); }
        return 0;
    }
    if (t->phase == 1u) {
        float *ring = t->ring[0]; const uint32_t c0 = tid * (8192u / nth), nb = 32768u / nth;
        sc3_gdn_opt2_prefetch_ring(ring, tid, nth);
        for (uint32_t i = 0; i < n; i++) {
            if (i && t->ring[i]) { /* go on in a copy of this thread's channels */
                for (uint32_t k = 0; k < 3u; k++) memcpy(t->ring[i] + k * 8192u + c0, ring + k * 8192u + c0, nb);
                ring = t->ring[i];
            }
            sc3_gdn_opt_conv_norm_worker(ring, SC3_GT_QKVZ(t->ws[i]), t->conv_w, SC3_GT_CONV(t->ws[i]), t->eps, tid, nth);
        }
        return 0;
    }
    /* Runs of tokens that share a copy are done head by head; a run's stores finish before the next run changes the buffers. */
    for (uint32_t i = 0; i < n;) {
        uint32_t e = i + 1u; float *to = t->state[i];
        while (e < n && !t->state[e]) e++;
        for (uint32_t b = 0; b < per; b++) {
            uint8_t *m = vtcm + b * 65536u; const uint32_t h = tid + b * nth;
            if (gg_pop_timeout(r, 2000000ull) < 0) return -41; /* the load, or the run before's store */
            for (uint32_t k = i; k < e; k++) head_token(t, k, m, h);
            if (head_store(r, to, m, h)) return -41;
        }
        i = e;
    }
    return sc3_gdn_opt2_drain(r, nth);
}
#endif
