/* See sc3_pp_rows.h. */
#ifdef SC3_ALIGN128 /* as in sc3_pp_att.c */
#define SC3_LOOP_SHIFT __asm__ __volatile__(".rept 8\n{ nop }\n.endr");
#else
#define SC3_LOOP_SHIFT
#endif
#include <string.h>
#include "sc3_pp_rows.h"
#include "sc3_pp_hvx.h"
#include "elem_hvx.h"
#define TILE 2048u
#define NOT_FINITE (-557)
#define SC3_KIT_DOT
#define SC3_KIT_KEYS
#define SC3_KIT_SCORES
#include "sc3_pp_att_kit.h"
#define END(o) ((o)->pos + (o)->M)
#define PIECE(d) (SC3_PPR_B / (64u * (d))) /* blocks of 32 rows */
static int fast_reset(struct sc3_ppr *o);
int sc3_ppr_reset(struct sc3_ppr *o) {
#define BAD(p) (!(p) || ((uintptr_t)(p) & 127u))
    if (!o->M || o->M > 8192u || !o->W || o->W % 64u || !o->H || o->H > SC3_PPR_MAX_H || (o->d != 64u && o->d != 128u && o->d != 256u && o->d != 512u) || !o->top || o->pos + o->M < o->M || BAD(o->vtcm)) return -77;
    if (o->what == SC3_PPR_INPUT) { if (BAD(o->x) || BAD(o->y) || BAD(o->norm) || BAD(o->bias) || BAD(o->proj) || BAD(o->wt) || (o->keep && BAD(o->keep)) || !(o->eps > 0.0f)) return -77; }
    else if (o->what == SC3_PPR_KEYS) { if (BAD(o->k) || BAD(o->kc) || BAD(o->norm) || BAD(o->bias) || !(o->eps > 0.0f)) return -77; }
    else if (o->what >= SC3_PPR_SCORE && o->what <= SC3_PPR_FPICK) { const int fast = o->what >= SC3_PPR_FSCORE; if (BAD(o->q) || BAD(o->kc) || BAD(o->wt) || BAD(o->scores) || BAD(o->keep) || !o->T || o->t0 + o->T > o->M || (fast ? fast_reset(o) != 0 : o->pos + o->t0 + 1u <= o->top) || o->vtcm_size < SC3_PPR_VTCM) return -77; }
    else return -77;
#undef BAD
    atomic_store(&o->err, 0); atomic_store(&o->next, 0u); memset(o->th, 0, sizeof o->th); return 0;
}
/* n halves less their mean, over the root of their mean square, times w, plus b. 0: not finite */
static __attribute__((noinline)) int layer_norm(const __fp16 *x, __fp16 *y, const float *w, const float *b, uint32_t n, float eps) {
    const HVX_Vector *s = (const HVX_Vector *)x, *g = (const HVX_Vector *)w, *a = (const HVX_Vector *)b; HVX_Vector *d = (HVX_Vector *)y, m = Q6_V_vzero(), v = m; const uint32_t c = n / 64u;
    for (uint32_t i = 0; i < c; i++) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(s[i]); m = ADD(m, ADD(Q6_V_lo_W(p), Q6_V_hi_W(p))); }
    const float mean = vsum(m) / (float)n; const HVX_Vector e = fl(mean);
    for (uint32_t i = 0; i < c; i++) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(s[i]); const HVX_Vector l = SUB(Q6_V_lo_W(p), e), h = SUB(Q6_V_hi_W(p), e); v = ADD(v, ADD(MUL(l, l), MUL(h, h))); }
    const float z = vsum(v) / (float)n; uint32_t u; memcpy(&u, &z, 4); if ((u & 0x7F800000u) == 0x7F800000u) return 0;
    const HVX_Vector f = fl(1.0f / __builtin_sqrtf(z + eps));
    for (uint32_t i = 0; i < c; i++) { const HVX_VectorPair p = wide(s[i]); d[i] = pack(ADD(MUL(MUL(SUB(Q6_V_lo_W(p), e), f), g[2u * i]), a[2u * i]), ADD(MUL(MUL(SUB(Q6_V_hi_W(p), e), f), g[2u * i + 1u]), a[2u * i + 1u])); }
    return 1;
}
static void all_rows(uint32_t *keep, uint32_t words, uint32_t n) { memset(keep, 0, words * 4u); memset(keep, 0xFF, n / 32u * 4u); if (n % 32u) keep[n / 32u] = (1u << n % 32u) - 1u; }
static int input(const struct sc3_ppr *o, uint32_t t) {
    const __fp16 *x = o->x + (size_t)t * o->W; float *w = o->wt + (size_t)t * 32u, s = 0.0f; const uint32_t n = o->pos + t + 1u, words = SC3_PPR_WORDS(END(o));
    if (!layer_norm(x, o->y + (size_t)t * o->W, o->norm, o->bias, o->W, o->eps)) return NOT_FINITE;
    for (uint32_t h = 0; h < o->H; h++) { w[h] = dot(x, o->proj + (size_t)h * o->W, o->W); s += w[h] * 0.0f; } if (s != 0.0f) return NOT_FINITE;
    if (o->keep && n <= o->top) all_rows(o->keep + (size_t)t * words, words, n);
    return 1;
}
static int keys(const struct sc3_ppr *o, uint32_t i) { /* the batch's part of a block */
    const uint32_t b = o->pos / 32u + i, n = o->d / 32u, bytes = n * TILE, p0 = b * 32u < o->pos ? o->pos : b * 32u, p1 = le(b * 32u + 32u, END(o)); uint8_t *t = o->kc + (size_t)b * bytes; l2f(t, 128u, 128u, bytes / 128u);
    for (uint32_t p = p0; p < p1; p++) { __fp16 *k = o->k + (size_t)(p - o->pos) * o->d; if (!layer_norm(k, k, o->norm, o->bias, o->d, o->eps)) return NOT_FINITE; store_keys((uint16_t *)t, (const uint16_t *)k, p % 32u, n); }
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)t, bytes, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); return 1;
}
#define SLOT(o, tid, i) ((o)->vtcm + ((size_t)(tid) * SC3_PPR_D + (i) % SC3_PPR_D) * SC3_PPR_B)
static int score(struct sc3_ppr *o, dma_ring *r, uint32_t tid) {
    const uint32_t n = o->d / 32u, B = PIECE(o->d), all = (END(o) + 31u) / 32u, rows = SC3_PPR_ROWS(END(o)); uint32_t *in = &o->th[tid].in, *out = &o->th[tid].out;
    const uint32_t deep = le(SC3_PPR_D, ((all + B - 1u) / B + SC3_PP_VEC - 1u) / SC3_PP_VEC); /* few pieces: some for every thread */
    while (*in - *out < deep) { const uint32_t i = atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed), b = i * B; if (b >= all) break;
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)SLOT(o, tid, *in), (dma_addr_t)(uintptr_t)(o->kc + (size_t)b * n * TILE), TILE, TILE, TILE, le(B, all - b) * n)) return -41;
        o->th[tid].piece[*in % SC3_PPR_D] = i; (*in)++; }
    if (*in == *out) return 2;
    if (gg_pop_timeout(r, 2000000ull) <= 0) return -41;
    const uint32_t b = o->th[tid].piece[*out % SC3_PPR_D] * B, nb = le(B, all - b); const HVX_Vector *k = (const HVX_Vector *)SLOT(o, tid, *out); HVX_Vector s[PIECE(64u)];
    for (uint32_t t = 0; t < o->T; t++) { HVX_Vector *y = (HVX_Vector *)(o->scores + (size_t)t * rows) + b; const __fp16 *q = o->q + (size_t)(o->t0 + t) * o->H * o->d; const float *w = o->wt + (size_t)(o->t0 + t) * 32u;
        for (uint32_t h = 0; h < o->H; h++) { const HVX_Vector f = fl(w[h]), z = Q6_V_vzero(); one_scores(s, k, (const uint32_t *)(q + (size_t)h * o->d), nb, n);
            if (h == 0u) for (uint32_t i = 0; i < nb; i++) y[i] = MUL(Q6_Vsf_vfmax_VsfVsf(s[i], z), f); else for (uint32_t i = 0; i < nb; i++) y[i] = ADD(y[i], MUL(Q6_Vsf_vfmax_VsfVsf(s[i], z), f)); } }
    (*out)++; return 1;
}
/* floats as integers of the same order, both zeros as 0; and back */
INL HVX_Vector ordered(HVX_Vector x) { const HVX_Vector z = Q6_V_vzero(); return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(z, x), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R((int32_t)0x80000000u), x), x); }
INL int32_t order_of(float f) { int32_t i; memcpy(&i, &f, 4); return i < 0 ? (int32_t)(0x80000000u - (uint32_t)i) : i; }
INL float float_of(int32_t i) { float f; if (i < 0) i = (int32_t)(0x80000000u - (uint32_t)i); memcpy(&f, &i, 4); return f; }
INL int32_t word0(HVX_Vector a) { return Q6_R_vextract_VR(a, 0); }
/* how many of nv vectors' numbers lie above v */
static __attribute__((noinline)) uint32_t above(const HVX_Vector *restrict s, uint32_t nv, int32_t v) { SC3_LOOP_SHIFT
    const HVX_Vector t = Q6_V_vsplat_R(v), one = Q6_V_vsplat_R(1); HVX_Vector a = Q6_V_vzero(), b = a; uint32_t i = 0;
    for (; i + 2u <= nv; i += 2u) { a = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VwVw(s[i], t), a, one); b = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VwVw(s[i + 1u], t), b, one); }
    if (i < nv) a = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VwVw(s[i], t), a, one);
    a = Q6_Vw_vadd_VwVw(a, b); for (int r = 64; r >= 4; r >>= 1) a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, r)); return (uint32_t)word0(a);
}
static int pick(const struct sc3_ppr *o, uint32_t i) {
    static const uint32_t bit[32] __attribute__((aligned(128))) = { 1u, 1u << 1, 1u << 2, 1u << 3, 1u << 4, 1u << 5, 1u << 6, 1u << 7, 1u << 8, 1u << 9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15, 1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23, 1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31 };
    const uint32_t t = o->t0 + i, n = o->pos + t + 1u, nv = (n + 31u) / 32u, words = SC3_PPR_WORDS(END(o)); HVX_Vector *s = (HVX_Vector *)(o->scores + (size_t)i * SC3_PPR_ROWS(END(o))); uint32_t *keep = o->keep + (size_t)t * words;
    const HVX_Vector mag = Q6_V_vsplat_R(0x7FFFFFFF); HVX_Vector big = Q6_V_vzero(), lo = mag, hi = Q6_V_vsplat_R((int32_t)0x80000000u); const HVX_Vector none = hi;
    const HVX_VectorPred last = n % 32u ? Q6_Q_vsetq_R((n % 32u) * 4u) : Q6_Q_vcmp_eq_VwVw(lo, lo); /* the last vector also has rows of the tokens behind: until the ends are known they count as the first row */
    s[nv - 1u] = Q6_V_vmux_QVV(last, s[nv - 1u], Q6_V_vsplat_R(word0(s[0])));
    for (uint32_t b = 0; b < nv; b++) { const HVX_Vector x = s[b], y = ordered(x); big = Q6_Vw_vmax_VwVw(big, Q6_V_vand_VV(x, mag)); lo = Q6_Vw_vmin_VwVw(lo, y); hi = Q6_Vw_vmax_VwVw(hi, y); s[b] = y; }
    for (int r = 64; r >= 4; r >>= 1) { big = Q6_Vw_vmax_VwVw(big, Q6_V_vror_VR(big, r)); lo = Q6_Vw_vmin_VwVw(lo, Q6_V_vror_VR(lo, r)); hi = Q6_Vw_vmax_VwVw(hi, Q6_V_vror_VR(hi, r)); }
    if (word0(big) >= 0x7F800000) return NOT_FINITE;
    s[nv - 1u] = Q6_V_vmux_QVV(last, s[nv - 1u], none);
    /* more than `top` lie above a, fewer above b; in the end they are neighbours, or exactly `top` lie above `cut` */
    int32_t a = word0(lo) - 1, b = word0(hi), cut = b; uint32_t more = 0u; /* above cut */
    for (uint32_t k = 0; (int64_t)b - a > 1; k++) { int32_t m = (int32_t)(((int64_t)a + b) >> 1); /* first 0, which many rows may have, then by value, and at last by order, which always ends */
        if (k == 0u && a < 0 && b > 0) m = 0; else if (k == 1u && b == 0 && a < -1) m = -1; else if (k < 26u) { const int32_t z = order_of(0.5f * float_of(a) + 0.5f * float_of(b)); if (z > a && z < b) m = z; }
        const uint32_t c = above(s, nv, m); if (c > o->top) { a = m; continue; } b = cut = m; more = c; if (c == o->top) break; }
    const HVX_Vector v = Q6_V_vsplat_R(cut), p = *(const HVX_Vector *)bit; uint32_t left = o->top - more; memset(keep + nv, 0, (words - nv) * 4u);
    for (uint32_t j = 0; j < nv; j++) { HVX_Vector g = Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(s[j], v), p); for (int r = 64; r >= 4; r >>= 1) g = Q6_V_vor_VV(g, Q6_V_vror_VR(g, r)); keep[j] = (uint32_t)word0(g); }
    for (uint32_t j = 0; j < nv && left; j++) { HVX_Vector g = Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(s[j], v), p); for (int r = 64; r >= 4; r >>= 1) g = Q6_V_vor_VV(g, Q6_V_vror_VR(g, r)); uint32_t e = (uint32_t)word0(g), c = (uint32_t)__builtin_popcount(e);
        while (c > left) { e &= ~(0x80000000u >> __builtin_clz(e)); c--; } keep[j] |= e; left -= c; }
    return left ? NOT_FINITE : 1;
}
#include "sc3_pp_rows_fast.inc"
void sc3_ppr_fail(struct sc3_ppr *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
int sc3_ppr_poll(struct sc3_ppr *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc; if (tid > SC3_PP_VEC || (tid == SC3_PP_VEC && o->what != SC3_PPR_FSCORE)) return 2;
    if (o->what == SC3_PPR_SCORE) rc = score(o, r, tid); else if (o->what == SC3_PPR_FSCORE) rc = fast_score(o, r, tid); else if (o->what == SC3_PPR_FPICK) rc = fast_pick(o, r, tid);
    else { const uint32_t i = atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed), n = o->what == SC3_PPR_INPUT ? o->M : o->what == SC3_PPR_KEYS ? (END(o) + 31u) / 32u - o->pos / 32u : o->T;
        if (i >= n) return 2; rc = o->what == SC3_PPR_INPUT ? input(o, i) : o->what == SC3_PPR_KEYS ? keys(o, i) : pick(o, i); }
    if (rc < 0) sc3_ppr_fail(o, rc); return rc;
}
