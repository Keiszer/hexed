/* See sc3_pp_gdn_rows.h. A file of its own, so that the functions of sc3_pp_gdn.c stay as they are and where they are (sc3_pp_code.inc). */
#include "sc3_pp_gdn.h"
#include "sc3_pp_gdn_rows.h"
#include "sc3_pp_hvx.h"
#define FMUL(a, b) Q6_Vqf32_vmpy_VsfVsf(a, b)
#define SIDE(n) _Pragma("unroll") for (uint32_t u = 0; u < n; u++) /* side by side, as in sc3_pp_gdn.c */
INL HVX_Vector dot4q(const HVX_Vector *a, const HVX_Vector *b) { return SF(QADD(QADD(FMUL(a[0], b[0]), FMUL(a[1], b[1])), QADD(FMUL(a[2], b[2]), FMUL(a[3], b[3])))); }
_Static_assert((SC3_DPB_MOST + 1u) * 12u * 128u <= SC3_DPB_OWN && SC3_DPB_VTCM(32u, 4u) <= SC3_PPG_SCL, "fast memory of the blocks");
#define PAIR_SUM(b, a) ({ const HVX_VectorPair w_ = Q6_W_vdeal_VVR(b, a, -4); SF(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(w_), Q6_V_hi_W(w_))); }) /* the first level of sums() */
/* lane r of a[8 m]: row r of S times x[m], after sums8() */
INL void block_times(HVX_Vector *restrict a, const HVX_Vector *restrict S, const HVX_Vector *restrict x, const uint32_t nx) {
    HVX_Vector c[SC3_DPB_MOST + 1u][4]; SIDE(4u) _Pragma("unroll") for (uint32_t m = 0; m < nx; m++) c[m][u] = x[4u * m + u];
    for (uint32_t g = 0; g < 8u; g++, S += 16) { HVX_Vector p[SC3_DPB_MOST + 1u][4];
        #pragma unroll
        for (uint32_t r = 0; r < 4u; r++) { const HVX_Vector s0 = S[4u * r], s1 = S[4u * r + 1u], s2 = S[4u * r + 2u], s3 = S[4u * r + 3u];
            #pragma unroll
            for (uint32_t m = 0; m < nx; m++) p[m][r] = SF(QADD(QADD(FMUL(s0, c[m][0]), FMUL(s1, c[m][1])), QADD(FMUL(s2, c[m][2]), FMUL(s3, c[m][3])))); }
        #pragma unroll
        for (uint32_t m = 0; m < nx; m++) { const HVX_Vector y0 = PAIR_SUM(p[m][1], p[m][0]), y1 = PAIR_SUM(p[m][3], p[m][2]); a[8u * m + g] = PAIR_SUM(y1, y0); } }
}
INL HVX_Vector sums8(const HVX_Vector *a) { HVX_Vector b[4]; SIDE(4u) b[u] = PAIR_SUM(a[2u * u + 1u], a[2u * u]); const HVX_Vector c0 = PAIR_SUM(b[1], b[0]), c1 = PAIR_SUM(b[3], b[2]); return PAIR_SUM(c1, c0); }
INL void block_add(HVX_Vector *restrict S, const HVX_Vector *restrict x, const float *restrict w, float p, const uint32_t n) { /* S = p S + sum over the updates of w[t][row] k_t */
    HVX_Vector c[SC3_DPB_MOST][4]; const HVX_Vector pe = fl(p); const int32_t *f = (const int32_t *)w; SIDE(4u) _Pragma("unroll") for (uint32_t t = 0; t < n; t++) c[t][u] = x[4u * t + u];
    for (uint32_t r = 0; r < 32u; r++, S += 4, f++) { HVX_Vector y[4], e[4];
        SIDE(4u) y[u] = FMUL(S[u], pe);
        SIDE(4u) e[u] = FMUL(c[0][u], Q6_V_vsplat_R(f[0]));
        #pragma unroll
        for (uint32_t t = 1u; t < n; t++) { const HVX_Vector k = Q6_V_vsplat_R(f[32u * t]); if (t & 1u) { SIDE(4u) y[u] = QADD(y[u], FMUL(c[t][u], k)); } else { SIDE(4u) e[u] = QADD(e[u], FMUL(c[t][u], k)); } }
        SIDE(4u) S[u] = SF(QADD(y[u], e[u])); }
}
INL void block_n(const struct sc3_dpb *o, uint32_t j, HVX_Vector *restrict S, HVX_Vector *restrict a, const uint32_t n) {
    const uint32_t h = j / o->vt, b = j % o->vt; const float *d = o->d + h * 32u, *be = o->beta + h * 32u; HVX_Vector *restrict x = a + 8u * (SC3_DPB_MOST + 1u), s[16], ch[SC3_DPB_MOST]; float g[32] __attribute__((aligned(128))), w[32u * SC3_DPB_MOST] __attribute__((aligned(128)));
    #pragma unroll
    for (uint32_t t = 0; t <= n; t++) { const HVX_Vector *p = (const HVX_Vector *)((t < n ? o->k + (size_t)t * o->qs : o->q) + h * 128u); const HVX_VectorPair l = wide(p[0]), m = wide(p[1]); x[4u * t] = Q6_V_lo_W(l); x[4u * t + 1u] = Q6_V_hi_W(l); x[4u * t + 2u] = Q6_V_lo_W(m); x[4u * t + 3u] = Q6_V_hi_W(m); }
    /* x_i . x_t for i < t at t (t - 1) / 2 + i: the keys among each other, then with q */
    { uint32_t at = 0; for (uint32_t t = 1u; t <= n; t++) for (uint32_t i = 0; i < t; i++) s[at++] = dot4q(x + 4u * i, x + 4u * t); for (; at < 16u; at++) s[at] = Q6_V_vzero(); *(HVX_Vector *)g = sums(s, 16u); }
    block_times(a, S, x, n + 1u);
    /* c_t = b_t (v_t - P_t S0 k_t - sum over i < t of D(i, t) (k_i . k_t) c_i), and S q in the same way with q for the key and nothing taken off; P: all decays up to t, D(i, t): those behind i */
    float D[SC3_DPB_MOST], P = 1.0f; HVX_Vector y;
    for (uint32_t t = 0; t <= n; t++) { const float *gt = g + t * (t - 1u) / 2u * (t > 0u); if (t < n) { P *= d[t]; for (uint32_t i = 0; i < t; i++) D[i] *= d[t]; }
        HVX_Vector e = FMUL(sums8(a + 8u * t), fl(P)); for (uint32_t i = 0; i < t; i++) { const HVX_Vector z = FMUL(ch[i], fl(D[i] * gt[i])); e = QADD(e, z); }
        if (t == n) { y = SF(e); break; }
        const HVX_VectorPair v = wide(((const HVX_Vector *)(o->v + (size_t)t * o->qs + h * (32u * o->vt)))[b / 2u]); ch[t] = SF(FMUL(SF(Q6_Vqf32_vsub_VsfVsf(b & 1u ? Q6_V_hi_W(v) : Q6_V_lo_W(v), SF(e))), fl(be[t]))); D[t] = 1.0f; }
    for (uint32_t t = 0; t < n; t++) ((HVX_Vector *)w)[t] = MUL(ch[t], fl(D[t]));
    asm volatile("" ::: "memory"); block_add(S, x, w, P, n);
    const HVX_VectorPred low = Q6_Q_vsetq_R(64); HVX_Vector *to = (HVX_Vector *)(o->out + h * (32u * o->vt)) + b / 2u; y = pack(y, y); /* half a vector each: the other one may be another thread's */
    if (b & 1u) Q6_vmem_QnRIV(low, to, y); else Q6_vmem_QRIV(low, to, y);
}
static void block(const struct sc3_dpb *o, uint32_t j, uint8_t *S, uint8_t *a) { switch (o->n) { case 1u: block_n(o, j, (HVX_Vector *)S, (HVX_Vector *)a, 1u); break; case 2u: block_n(o, j, (HVX_Vector *)S, (HVX_Vector *)a, 2u); break; case 3u: block_n(o, j, (HVX_Vector *)S, (HVX_Vector *)a, 3u); break; default: block_n(o, j, (HVX_Vector *)S, (HVX_Vector *)a, 4u); } }
int sc3_dpb_reset(struct sc3_dpb *o, uint32_t vtcm_size) {
#define BAD(p) (!(p) || ((uintptr_t)(p) & 127u))
    if (!o->n || o->n > SC3_DPB_MOST || !o->heads || o->heads > 32u || o->vt != 2u || SC3_DPB_VTCM(o->heads, o->vt) > vtcm_size || o->qs % 64u) return -77;
    if (BAD(o->vtcm) || BAD(o->state) || BAD(o->q) || BAD(o->k) || BAD(o->v) || BAD(o->beta) || BAD(o->d) || BAD(o->out)) return -77;
#undef BAD
    memset(o->th, 0, sizeof o->th); return 0;
}
int sc3_dpb_poll(struct sc3_dpb *o, void *ring, uint32_t tid) {
    dma_ring *const r = ring;
    const uint32_t nt = SC3_PP_VEC + 1u, all = o->heads * o->vt; int rc;
    if (tid >= nt) return 2;
    if (!o->th[tid].next) { for (uint32_t j = tid; j < all; j += nt) if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vtcm + j * SC3_DPB_BLOCK), (dma_addr_t)(uintptr_t)(o->state + (size_t)j * 4096u), 4096u, 4096u, 4096u, SC3_DPB_BLOCK / 4096u)) return -41;
        o->th[tid].next = 1u; return 1; }
    const uint32_t j = tid + (o->th[tid].next - 1u) * nt;
    if (j < all) { uint8_t *S = o->vtcm + j * SC3_DPB_BLOCK; if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; /* the loads come first, in this order */
        block(o, j, S, o->vtcm + all * SC3_DPB_BLOCK + tid * SC3_DPB_OWN); asm volatile("syncht" ::: "memory");
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->state + (size_t)j * 4096u), (dma_addr_t)(uintptr_t)S, 4096u, 4096u, 4096u, SC3_DPB_BLOCK / 4096u)) return -41;
        o->th[tid].next++; return 1; }
    while ((rc = gg_pop_timeout(r, 2000000ull)) > 0) ;
    return rc < 0 ? -41 : 2;
}
