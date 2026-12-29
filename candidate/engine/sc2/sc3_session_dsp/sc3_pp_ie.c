/* See sc3_pp_ie.h. */
#include "sc3_pp_ie.h"
#include "sc3_pp_hvx.h"
#include "sc3_pp_dma.h"
#include "sc3_pp_gdn_layer.h"
#include "sc3_qwen4_indexer_hvx.h"
#include "elem_hvx.h"
#ifdef SC3_QWEN4_QSA_BLOCKS
#include "sc3_qsa_blocks.h"
#ifdef SC3_QWEN4_QSA_Q8
#include "sc3_qsa_q8.h"
#endif
#endif
INL uint32_t take(struct sc3_ppe *o) { return atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed); }
INL int bad(float x) { uint32_t u; memcpy(&u, &x, 4); return (u & 0x7F800000u) == 0x7F800000u; }
/* 1: 2,048 halves are all finite */
static int finite(const __fp16 *p) {
    const HVX_Vector *v = (const HVX_Vector *)p, mag = Q6_Vh_vsplat_R(0x7FFF); HVX_Vector top = Q6_V_vzero(); int16_t m[64] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < 32u; i++) top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(v[i], mag));
    *(HVX_Vector *)m = top; for (int i = 0; i < 64; i++) if (m[i] >= 0x7C00) return 0; return 1;
}
/* ---- engram step ---- */
static int eng_in(const struct sc3_ppe *o, uint32_t t) { 
    if (o->emb16) { const HVX_Vector *e = (const HVX_Vector *)((const uint16_t *)(const void *)o->emb + (size_t)t * 2048u); __fp16 *y = o->row + (size_t)t * 2048u; float f[128] __attribute__((aligned(128))); l2f(e, 128u, 128u, 32u); /* BF16 is the upper half of a float */
        for (uint32_t i = 0; i < 32u; i++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(e[i], Q6_V_vzero(), -2); ((HVX_Vector *)f)[0] = Q6_V_lo_W(w); ((HVX_Vector *)f)[1] = Q6_V_hi_W(w); sc3_pp_to_hf_pair(y + i * 64u, f); }
        return finite(y) ? 0 : -55; }
    const float *e = o->emb + (size_t)t * 2048u; l2f(e, 128u, 128u, 64u); sc3_pp_to_hf(o->row + (size_t)t * 2048u, e); return finite(o->row + (size_t)t * 2048u) ? 0 : -55; }
static int eng_gate(const struct sc3_ppe *o, uint32_t t) {
    const HVX_Vector *v = (const HVX_Vector *)(o->val + (size_t)t * 2048u), *k = (const HVX_Vector *)(o->key + (size_t)t * 8192u), *q = (const HVX_Vector *)(o->res + (size_t)t * 8192u), *nk = (const HVX_Vector *)o->nk, *nq = (const HVX_Vector *)o->nq;
    float *f = o->fac + (size_t)t * 32u; HVX_Vector a = Q6_V_vzero();
    l2f(q, 128u, 128u, 256u); l2f(k, 128u, 128u, 128u);
    for (uint32_t i = 0; i < 32u; i++) { const HVX_VectorPair w = wide(v[i]); a = ADD(a, ADD(MUL(Q6_V_lo_W(w), Q6_V_lo_W(w)), MUL(Q6_V_hi_W(w), Q6_V_hi_W(w)))); }
    const float vv = vsum(a); if (bad(vv)) return -55;
    for (uint32_t s = 0; s < 4u; s++, k += 32, q += 64, nk += 64, nq += 64) {
        HVX_Vector kk = Q6_V_vzero(), qq = kk, kq = kk;
        for (uint32_t i = 0; i < 32u; i++) {
            const HVX_VectorPair w = wide(k[i]); const HVX_Vector k0 = Q6_V_lo_W(w), k1 = Q6_V_hi_W(w), q0 = q[2u * i], q1 = q[2u * i + 1u];
            kk = ADD(kk, ADD(MUL(k0, k0), MUL(k1, k1))); qq = ADD(qq, ADD(MUL(q0, q0), MUL(q1, q1)));
            kq = ADD(kq, ADD(MUL(MUL(k0, nk[2u * i]), MUL(q0, nq[2u * i])), MUL(MUL(k1, nk[2u * i + 1u]), MUL(q1, nq[2u * i + 1u]))));
        }
        const float ks = vsum(kk), qs = vsum(qq), d0 = vsum(kq); if (bad(ks) || bad(qs) || bad(d0)) return -55;
        const float d = d0 / (__builtin_sqrtf(ks / 2048.0f + o->eps) * __builtin_sqrtf(qs / 2048.0f + o->eps) * 45.254833995939045f), mag = __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(d), 1e-6f));
        f[s] = elem_sigmoid_f32(d > 0.0f ? mag : d < 0.0f ? -mag : 0.0f); f[4u + s] = f[s] / __builtin_sqrtf(f[s] * f[s] * (vv / 2048.0f) + o->eps);
        if (bad(f[s]) || bad(f[4u + s])) return -55;
    }
    return 0;
}
/* The same with qf32 between loads and stores. Running sums begin with their first term: one begun with a zero vector can come out wrong */
#define VMUL(a, b) Q6_Vqf32_vmpy_VsfVsf(a, b)
#define PLUS(a, b) Q6_Vqf32_vadd_Vqf32Vsf(a, b) /* qf32 + float */
static __attribute__((noinline)) void eng_norms(const struct sc3_ppe *o, uint32_t tid) { /* the thread's copy of both norms' weights, multiplied */
    const HVX_Vector *nk = (const HVX_Vector *)o->nk, *nq = (const HVX_Vector *)o->nq; HVX_Vector *n = (HVX_Vector *)(o->vtcm + tid * SC3_PPE_ENG_T); for (uint32_t i = 0; i < 256u; i++) n[i] = MUL(nk[i], nq[i]);
}
static __attribute__((noinline)) SC3_LOOP_PLACE int gate_fast(const struct sc3_ppe *o, uint32_t t, uint32_t tid) {
    const HVX_Vector *v = (const HVX_Vector *)(o->val + (size_t)t * 2048u), *k = (const HVX_Vector *)(o->key + (size_t)t * 8192u), *q = (const HVX_Vector *)(o->res + (size_t)t * 8192u), *n = (const HVX_Vector *)(o->vtcm + tid * SC3_PPE_ENG_T);
    HVX_Vector a[16]; float f[32] __attribute__((aligned(128)));
    l2f(q, 128u, 128u, 256u); l2f(k, 128u, 128u, 128u);
    { HVX_VectorPair p = HMUL(v[0], v[0]); HVX_Vector x = Q6_V_lo_W(p), y = Q6_V_hi_W(p); for (uint32_t i = 1; i < 32u; i++) { p = HMUL(v[i], v[i]); x = QADD(x, Q6_V_lo_W(p)); y = QADD(y, Q6_V_hi_W(p)); } a[12] = SF(QADD(x, y)); }
    for (uint32_t s = 0; s < 4u; s++, k += 32, q += 64, n += 64) { HVX_Vector kk, qq, kq;
#define TERMS(i) const HVX_VectorPair w = wide(k[i]), p = HMUL(k[i], k[i]); const HVX_Vector q0 = q[2u * (i)], q1 = q[2u * (i) + 1u], kk_ = QADD(Q6_V_lo_W(p), Q6_V_hi_W(p)), qq_ = QADD(VMUL(q0, q0), VMUL(q1, q1)), \
        kq_ = QADD(QMUL(VMUL(Q6_V_lo_W(w), q0), QF(n[2u * (i)])), QMUL(VMUL(Q6_V_hi_W(w), q1), QF(n[2u * (i) + 1u])))
        { TERMS(0u); kk = kk_; qq = qq_; kq = kq_; }
        for (uint32_t i = 1; i < 32u; i++) { TERMS(i); kk = QADD(kk, kk_); qq = QADD(qq, qq_); kq = QADD(kq, kq_); }
#undef TERMS
        a[s] = SF(kk); a[4u + s] = SF(qq); a[8u + s] = SF(kq); }
    a[13] = a[14] = a[15] = Q6_V_vzero();
    const HVX_Vector all = sums(a, 16u); *(HVX_Vector *)f = all; for (uint32_t i = 0; i < 13u; i++) if (bad(f[i])) return -55;
    /* the four streams in lanes 0 to 3 */
    const HVX_Vector c = fl(1.0f / 2048.0f), eps = fl(o->eps), mag = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector d = MUL(MUL(Q6_V_vror_VR(all, 32), fl(1.0f / 45.254833995939045f)), MUL(rsqrt(ADD(MUL(all, c), eps)), rsqrt(ADD(MUL(Q6_V_vror_VR(all, 16), c), eps)))), ad = Q6_V_vand_VV(d, mag), m = Q6_Vsf_vfmax_VsfVsf(ad, fl(1e-6f));
    const HVX_Vector g = elem_sigmoid_hvx(Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ad, Q6_V_vzero()), Q6_V_vzero(), Q6_V_vor_VV(MUL(m, rsqrt(m)), Q6_V_vand_VV(d, Q6_V_vsplat_R(0x80000000))))); /* of the root of |d|, with d's sign */
    const HVX_Vector r = MUL(g, rsqrt(ADD(MUL(MUL(g, g), fl(f[12] / 2048.0f)), eps)));
    float *to = o->fac + (size_t)t * 32u; *(HVX_Vector *)to = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16), g, Q6_V_vror_VR(r, 112)); for (uint32_t i = 0; i < 8u; i++) if (bad(to[i])) return -55;
    return 0;
}
/* -g / (1 + exp(-g)), qf32, by the steps of over_gate. With the sign turned both corrections of the reciprocal add a plain float */
INL HVX_Vector minus_silu(HVX_Vector g) {
    const HVX_Vector z = SF(Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(SF(VMUL(g, fl(-1.4426950409f))), fl(-40.0f)), fl(40.0f)), fl(128.0f))), e = Q6_Vw_equals_Vsf(z), f = SF(Q6_Vqf32_vsub_VsfVsf(z, Q6_Vsf_equals_Vw(e))), fq = QF(f);
    HVX_Vector p = PLUS(VMUL(f, fl(0.013534167781472206f)), fl(0.052011460065841675f)); p = PLUS(QMUL(p, fq), fl(0.2414427548646927f)); p = PLUS(QMUL(p, fq), fl(0.6930038332939148f)); p = PLUS(QMUL(p, fq), fl(1.0000026226043701f));
    const HVX_Vector d = SF(Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vadd_VwVw(SF(p), Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(e, Q6_V_vsplat_R(128)), 23)), fl(1.0f))), y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C3), d);
    const HVX_Vector y1 = QMUL(PLUS(VMUL(d, y), fl(-2.0f)), QF(y)); return QMUL(QMUL(y1, PLUS(QMUL(y1, QF(d)), fl(2.0f))), QF(g));
}
/* half a stream of one token: as the loop at the end of eng_apply */
static __attribute__((noinline)) SC3_LOOP_PLACE void apply_fast(HVX_Vector *restrict r, HVX_Vector *restrict h0, const HVX_Vector *h1, const HVX_Vector *h2, const HVX_Vector *v, HVX_Vector (*w)[32], float gate_, float norm_) {
    const HVX_Vector gate = fl(gate_), norm = fl(norm_);
    for (uint32_t i = 0; i < 32u; i += 2u) { const HVX_VectorPair p = wide(v[i / 2u]);
        #pragma unroll
        for (uint32_t k = 0; k < 2u; k++) { const uint32_t e = i + k; const HVX_Vector a = k ? Q6_V_hi_W(p) : Q6_V_lo_W(p), x = SF(QMUL(VMUL(a, norm), QF(w[4][e])));
            const HVX_Vector y = SF(QADD(QADD(VMUL(w[0][e], h0[e]), VMUL(w[1][e], h1[e])), QADD(VMUL(w[2][e], h2[e]), VMUL(w[3][e], x))));
            r[e] = SF(PLUS(QSUB(VMUL(a, gate), minus_silu(y)), r[e])); h0[e] = x; } }
}
static void eng_apply(const struct sc3_ppe *o, uint32_t tid) {
    const uint32_t s = tid / 2u, h = tid % 2u, at = 64u * s + 32u * h; HVX_Vector (*g)[32] = (HVX_Vector (*)[32])(o->vtcm + tid * SC3_PPE_ENG_T), (*w)[32] = g + 9; HVX_Vector *hist = (HVX_Vector *)o->hist + at;
    for (uint32_t r = 0; r < 9u; r++) for (uint32_t i = 0; i < 32u; i++) g[r][i] = hist[r * 256u + i];
    for (uint32_t i = 0; i < 32u; i++) { for (uint32_t k = 0; k < 4u; k++) w[k][i] = ((const HVX_Vector *)o->conv)[k * 256u + at + i]; w[4][i] = ((const HVX_Vector *)o->nc)[at + i]; }
    for (uint32_t t = 0; t < o->M; t++) {
        const uint32_t slot = (o->seen + t) % 9u; HVX_Vector *h0 = g[slot], *r = (HVX_Vector *)(o->res + (size_t)t * 8192u) + at; const HVX_Vector *h1 = g[(slot + 3u) % 9u], *h2 = g[(slot + 6u) % 9u], *v = (const HVX_Vector *)(o->val + (size_t)t * 2048u) + 16u * h;
        const HVX_Vector gate = fl(o->fac[t * 32u + s]), norm = fl(o->fac[t * 32u + 4u + s]);
        if (t + 2u < o->M) { l2f(r + 512u, 128u, 128u, 32u); l2f(v + 64u, 128u, 128u, 16u); }
        if (o->fast) { apply_fast(r, h0, h1, h2, v, w, o->fac[t * 32u + s], o->fac[t * 32u + 4u + s]); continue; }
        for (uint32_t i = 0; i < 32u; i += 2u) { const HVX_VectorPair p = wide(v[i / 2u]);
            #pragma unroll
            for (uint32_t k = 0; k < 2u; k++) { const uint32_t e = i + k; const HVX_Vector a = k ? Q6_V_hi_W(p) : Q6_V_lo_W(p), x = MUL(MUL(a, norm), w[4][e]);
                const HVX_Vector y = ADD(ADD(MUL(w[0][e], h0[e]), MUL(w[1][e], h1[e])), ADD(MUL(w[2][e], h2[e]), MUL(w[3][e], x)));
                r[e] = ADD(r[e], ADD(MUL(a, gate), over_gate(y, y))); h0[e] = x; } }
    }
    for (uint32_t r = 0; r < 9u; r++) for (uint32_t i = 0; i < 32u; i++) hist[r * 256u + i] = g[r][i];
}
/* ---- indexer ---- */
static void idx_w(const struct sc3_ppe *o, uint32_t tid) { const uint32_t n = 4096u / SC3_PPE_NT; const HVX_Vector *s = (const HVX_Vector *)o->wk + tid * n; HVX_Vector *d = (HVX_Vector *)o->vtcm + tid * n; for (uint32_t i = 0; i < n; i++) { if (i % 32u == 0u) l2f(s + i + 32u, 128u, 128u, i + 32u < n ? 32u : 0u); d[i] = s[i]; } }
static int idx_key(const struct sc3_ppe *o, uint32_t t, uint32_t tid) {
    const __fp16 *x = o->x + (size_t)t * 2048u; float *f = (float *)(o->vtcm + SC3_PPE_IDX_X + tid * 8192u);
    l2f(x, 128u, 128u, 32u); if (!finite(x)) return -55;
    sc3_pp_to_sf(f, x); return sc3_qsa_pp_key((const uint16_t *)o->vtcm, f, o->raw + (size_t)(o->pos + t) * 128u);
}
#ifdef SC3_QWEN4_QSA_BLOCKS
static void idx_copy(const struct sc3_ppe *o, uint8_t *to, const void *from, uint32_t blocks, uint32_t bl, uint32_t tid) { /* a thread's part, in whole blocks of bl vectors */
    const uint32_t a = blocks * tid / SC3_PPE_NT * bl, n = blocks * (tid + 1u) / SC3_PPE_NT * bl - a; const HVX_Vector *s = (const HVX_Vector *)from + a; HVX_Vector *d = (HVX_Vector *)to + a;
    for (uint32_t i = 0; i < n; i++) { if (i % 32u == 0u) l2f(s + i + 32u, 128u, 128u, i + 32u < n ? 32u : 0u); d[i] = s[i]; }
}
static void idx_query(const struct sc3_ppe *o, uint32_t t, uint32_t tid) {
    float *f = (float *)(o->vtcm + SC3_PPE_IDX_X + tid * 8192u); const __fp16 *x = o->x + (size_t)t * 2048u; l2f(x, 128u, 128u, 32u); sc3_pp_to_sf(f, x);
    sc3_qsa_pp_query((const uint16_t *)(o->vtcm + SC3_PPE_IDX_WQ), f, o->q_norm, o->eps, o->rope + (size_t)(o->pos + t) * 64u, o->q + (size_t)t * 512u);
}
#ifdef SC3_QWEN4_QSA_Q8
_Static_assert(SC3_QSA8_Q + (512u + SC3_PPE_PICK_POOLS) * 4u <= SC3_PPE_PICK_T_B && SC3_PPE_PICK_POOLS / 32u * SC3_QSA8_BYTES <= SC3_PPE_PICK_T, "room");
static int idx_pick(const struct sc3_ppe *o, uint32_t t, uint32_t tid) { /* as below; between portions the approximate scores of the best are kept */
    uint8_t *a = o->vtcm + SC3_PPE_PICK_T + tid * SC3_PPE_PICK_T_B; uint32_t *l = o->list + (size_t)t * 512u, *at, exact; float *sc = (float *)(a + SC3_QSA8_Q), *best = o->q + ((size_t)o->M + t) * 512u, *keep; const float *q = o->q + (size_t)t * 512u;
    const uint32_t np = (o->pos + t + 1u) / 4u;
    if (tid >= 8u) return -38;
    at = sc3_qsa8_room[tid] + SC3_QSA8_WORK; keep = (float *)(at + 512u);
    if (np <= o->base) return 0;
    const uint32_t n = np - o->base < SC3_PPE_PICK_POOLS ? np - o->base : SC3_PPE_PICK_POOLS, had = o->base < 512u ? o->base : 512u, more = np > o->base + n; float *mine = sc + 512u - had;
    for (uint32_t i = 0; i < had; i += 32u) *(HVX_Vector *)(mine + i) = *(const HVX_Vector *)(best + i);
    if (sc3_qsa8_query(q, a)) return -55;
    sc3_qsa8_score(o->vtcm, (n + 31u) / 32u, a, sc + 512u);
    const int got = sc3_qsa8_pick(mine, had + n, o->pools, l, had, o->base, q, sc3_qsa8_room[tid], at, &exact);
    if (got != (int)(had + n < 512u ? had + n : 512u)) return got < 0 ? got : -64;
    if (more) for (int k = 0; k < got; k++) keep[k] = mine[at[k]];
    if (more) memcpy(best, keep, (size_t)got * 4u);
    for (int k = 0; k < got; k++) l[k] = at[k] < had ? l[at[k]] : at[k] - had + o->base; /* at[k] >= k: nothing is read after it was written */
    return 0;
}
#else
static int idx_pick(const struct sc3_ppe *o, uint32_t t, uint32_t tid) {
    uint8_t *a = o->vtcm + SC3_PPE_PICK_T + tid * SC3_PPE_PICK_T_B; float *sc = (float *)(a + SC3_QSAB_Q), *best = o->q + ((size_t)o->M + t) * 512u; uint32_t *l = o->list + (size_t)t * 512u, num[512], *at;
    const uint32_t np = (o->pos + t + 1u) / 4u; int rc;
    if (np <= o->base) return 0;
    const uint32_t n = np - o->base < SC3_PPE_PICK_POOLS ? np - o->base : SC3_PPE_PICK_POOLS, had = o->base < 512u ? o->base : 512u; float *mine = sc + 512u - had; /* had: a multiple of 32 */
    at = had ? num : l; /* the first portion: the numbers are the pools */
    for (uint32_t i = 0; i < had; i += 32u) *(HVX_Vector *)(mine + i) = *(const HVX_Vector *)(best + i);
    sc3_qsab_query(o->q + (size_t)t * 512u, a);
    if ((rc = sc3_qsab_score(o->vtcm, (n + 31u) / 32u, n, a, sc + 512u)) != 0) return rc;
    const uint32_t got = sc3_qsa_pp_best(mine, had + n, at);
    if (got != (np < 512u ? np : had + n < 512u ? had + n : 512u)) return -64;
    if (np > o->base + n) for (uint32_t k = 0; k < got; k++) best[k] = mine[at[k]]; /* for the next portion */
    if (had) for (uint32_t k = 0; k < got; k++) l[k] = at[k] < had ? l[at[k]] : at[k] - had + o->base; /* at[k] >= k: nothing is read after it was written */
    return 0;
}
#endif
#if SC3_PPE_PICK_HMX
#include "sc3_pp_hmx.h"
#if SC3_PPE_INTS
#include "sc3_pp_int.h"
#endif
#include "sc3_pp_pick.inc"
#endif
#endif
int sc3_ppe_share(struct sc3_ppe *o, uint32_t tid) {
#if defined(SC3_PP_SMALL) && !defined(SC3_PP_FIVE) && __HEXAGON_ARCH__ < 81
    __asm__ __volatile__(".rept 40\n{ nop }\n.endr"); /* 160 bytes: without them a long loop ends in a bad place (sim-test/loop-starts.py): the build with drafting before v81 */
#elif defined(SC3_ALIGN128)
    __asm__ __volatile__(".rept 8\n{ nop }\n.endr"); /* 32 bytes, the same on v81 and in the build for five shares */
#endif
    const uint32_t p0 = o->pos / 4u, np = (o->pos + o->M) / 4u - p0; uint32_t t; int rc = 0;
    switch (o->phase) {
    case SC3_PPE_ENG_IN: while (!rc && (t = take(o)) < o->M) rc = eng_in(o, t); break;
    case SC3_PPE_ENG_GATE: if (o->fast) eng_norms(o, tid); while (!rc && (t = take(o)) < o->M) rc = o->fast ? gate_fast(o, t, tid) : eng_gate(o, t); break;
    case SC3_PPE_ENG_APPLY: eng_apply(o, tid); break;
    case SC3_PPE_IDX_W: idx_w(o, tid); break;
    case SC3_PPE_IDX_KEY: while (!rc && (t = take(o)) < o->M) rc = idx_key(o, t, tid); break;
    case SC3_PPE_IDX_POOL: while (!rc && (t = take(o)) < np) { sc3_qsa_pp_pool(p0 + t, o->raw, o->meta, o->k_norm, o->eps, o->rope, o->pools);
#ifdef SC3_QWEN4_QSA_Q8
            rc = sc3_qsa8_put(o->k8, p0 + t, o->pools + (size_t)(p0 + t) * 128u);
#endif
        } break;
#ifdef SC3_QWEN4_QSA_BLOCKS
    case SC3_PPE_IDX_QW: idx_copy(o, o->vtcm + SC3_PPE_IDX_WQ, o->wq, 256u, 64u, tid); break;
    case SC3_PPE_IDX_QRY: while ((t = o->t0 + take(o)) < o->M) idx_query(o, t, tid); break;
    case SC3_PPE_IDX_PW: { const uint32_t n = p0 + np - o->base, nb = ((n < SC3_PPE_PICK_POOLS ? n : SC3_PPE_PICK_POOLS) + 31u) / 32u;
#ifdef SC3_QWEN4_QSA_Q8
        idx_copy(o, o->vtcm, o->k8 + (size_t)(o->base / 32u) * SC3_QSA8_BYTES, nb, SC3_QSA8_BYTES / 128u, tid); break; }
#else
        idx_copy(o, o->vtcm, o->pools + (size_t)o->base * 128u, nb, 64u, tid); break; }
#endif
    case SC3_PPE_IDX_PICK: while (!rc && (t = o->t0 + take(o)) < o->M) rc = idx_pick(o, t, tid); break;
#endif
#if SC3_PPE_PICK_HMX
    case SC3_PPE_IDX_HW: while ((t = take(o)) < (o->list ? 160u : 32u)) hm_weights(o, t); break;
    case SC3_PPE_IDX_HK: { const uint32_t n = portion(o, p0 + np); while ((t = take(o)) < (n + 31u) / 32u) hk_block(o, t, n); break; }
#endif
    default: rc = -77;
    }
    if (rc) atomic_store_explicit(&o->err, rc, memory_order_relaxed);
    return rc;
}
