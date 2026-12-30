/* The choice of rows for 32 tokens or more, part of sc3_pp_rows.c: scores by the matrix unit, halves, two runs of all threads.
 * FSCORE: every token's queries are first multiplied by their head's |weight| and by one number for all heads, which makes the sum over the heads at most SCALE: that changes no token's order, no score can leave the range
 * of halves, and joining the heads is a sum with signs. Then for each chunk of nb blocks of keys: LOAD; RUN: units of 32 tokens, all heads, go through their places in a ring: queries (HVX), products (HMX), joined (HVX) and off to memory.
 * There a pair of tokens lies as a tile's line does: vector b holds rows 32 b to 32 b + 31, the first token in the even halves, as integers in the order of the scores. FPICK halves the range for both tokens at once.
 * Against SCORE and PICK a score is rounded to a half once for each head and once for each sum, so rows that lie closer than that to the last one chosen may change places with it. Equal scores: the lower rows, as there. */
#include "sc3_pp_hmx.h"
#define SYNC() asm volatile("syncht" ::: "memory")
#define SCALE 1024.0f
#define F_KEYS(o)     ((o)->vtcm + 4096u)
#define F_KEYS_B(o)   ((size_t)(o)->nb * ((o)->d / 32u) * TILE)
#define F_PLACE_B(o)  ((size_t)(o)->H * ((o)->d / 32u + (o)->nb) * TILE)
#define F_PLACE(o, u) (F_KEYS(o) + 2u * F_KEYS_B(o) + (size_t)((u) % (o)->ring_n) * F_PLACE_B(o))
#define F_OUT(o, tid, i) (F_KEYS(o) + 2u * F_KEYS_B(o) + (size_t)(o)->ring_n * F_PLACE_B(o) + ((size_t)(tid) * SC3_PPR_D + (i) % SC3_PPR_D) * (o)->nb * TILE)
#define F_BLOCKS(o)   (((o)->pos + (o)->t0 + (o)->T + 31u) / 32u)
#define F_STRIDE(o)   (SC3_PPR_FAST_B(END(o)) / 64u) /* vectors from a pair to the next; the same for all rounds of a batch */
#define F_SHARE(o)    ((o)->vtcm_size / SC3_PP_VEC & ~127u)
INL uint32_t f_get(atomic_uint *a) { return atomic_load_explicit(a, memory_order_acquire); }
INL void f_put(atomic_uint *a, uint32_t v) { SYNC(); atomic_store_explicit(a, v, memory_order_release); }
int sc3_ppr_fits(struct sc3_ppr *o) {
    static const uint8_t way[5][2] = { { 32, 16 }, { 32, 10 }, { 16, 16 }, { 16, 10 }, { 8, 10 } }; if (o->M < 32u || SC3_PPR_FAST_B(END(o)) * 2u > F_SHARE(o)) return 0;
    for (uint32_t i = 0; i < 5u; i++) { o->nb = way[i][0]; o->ring_n = way[i][1]; if (4096u + 2u * F_KEYS_B(o) + (uint64_t)o->ring_n * F_PLACE_B(o) + (uint64_t)SC3_PP_VEC * SC3_PPR_D * o->nb * TILE <= o->vtcm_size) return 1; }
    return o->nb = 0u;
}
static int fast_reset(struct sc3_ppr *o) {
    if (o->t0 % 32u || !o->nb || (o->what == SC3_PPR_FSCORE && (!o->k_norm || !o->k_bias))) return -77;
    o->chunks = (F_BLOCKS(o) + o->nb - 1u) / o->nb; o->last = 1u + 2u * o->chunks; o->units = o->u0 = o->score_u = 0u; atomic_store(&o->phase, 0u); atomic_store(&o->here, 0u); atomic_store(&o->prep, 0u); atomic_store(&o->join, 0u); return 0;
}
/* ---- phase 0: a token's queries, and the signs of its weights */
static __attribute__((noinline)) int scale_token(const struct sc3_ppr *o, uint32_t t) {
    HVX_Vector *q = (HVX_Vector *)(o->q + (size_t)t * o->H * o->d); float *w = o->wt + (size_t)t * 32u, all = 0.0f, most = 0.0f, size = 0.0f; const uint32_t n = o->d / 64u; HVX_Vector big = Q6_V_vzero(); /* the largest |half|, as an integer: a sum may make an ordinary number of one that is none */
    { const HVX_Vector *g = (const HVX_Vector *)o->k_norm, *b = (const HVX_Vector *)o->k_bias, z = Q6_V_vzero(); HVX_Vector m = z, s = z; for (uint32_t i = 0; i < 2u * n; i++) { m = Q6_Vsf_vfmax_VsfVsf(m, Q6_Vsf_vfmax_VsfVsf(g[i], SUB(z, g[i]))); s = ADD(s, MUL(b[i], b[i])); }
      for (int r = 64; r >= 4; r >>= 1) m = Q6_Vsf_vfmax_VsfVsf(m, Q6_V_vror_VR(m, r)); const int32_t i = Q6_R_vextract_VR(m, 0); memcpy(&most, &i, 4); size = 1.01f * (most * __builtin_sqrtf((float)o->d) + __builtin_sqrtf(vsum(s))); } /* no key is longer */
    for (uint32_t h = 0; h < o->H; h++) { HVX_Vector s = Q6_V_vzero(); for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(q[h * n + i]); big = Q6_Vh_vmax_VhVh(big, Q6_V_vand_VV(q[h * n + i], Q6_Vh_vsplat_R(0x7FFF))); s = ADD(s, ADD(MUL(Q6_V_lo_W(p), Q6_V_lo_W(p)), MUL(Q6_V_hi_W(p), Q6_V_hi_W(p)))); } all += __builtin_fabsf(w[h]) * __builtin_sqrtf(vsum(s)); }
    for (int r = 64; r >= 2; r >>= 1) big = Q6_Vh_vmax_VhVh(big, Q6_V_vror_VR(big, r)); all *= size; if (((uint32_t)word0(big) & 0xFFFFu) >= 0x7C00u || !(all < 3e38f)) return NOT_FINITE;
    for (uint32_t h = 0; h < o->H; h++) { const HVX_Vector f = fl(all > 1e-30f ? SCALE / all * __builtin_fabsf(w[h]) : 0.0f); const uint32_t minus = w[h] < 0.0f ? 0x8000u : 0u;
        for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(q[h * n + i]); q[h * n + i] = Q6_Vhf_vcvt_VsfVsf(MUL(Q6_V_lo_W(p), f), MUL(Q6_V_hi_W(p), f)); } memcpy(w + h, &minus, 4); }
    return 1;
}
/* ---- a unit */
static void f_queries(const struct sc3_ppr *o, uint32_t u) {
    const uint32_t n = o->d / 64u, end = o->t0 + o->T; const HVX_Vector z = Q6_V_vzero();
    for (uint32_t h = 0; h < o->H; h++) { HVX_Vector *t = (HVX_Vector *)(F_PLACE(o, u) + (size_t)h * 2u * n * TILE);
        for (uint32_t j = 0; j < 16u; j++) { const uint32_t a = o->t0 + (o->u0 + u) * 32u + 2u * j; const HVX_Vector *p = (const HVX_Vector *)(o->q + ((size_t)a * o->H + h) * o->d), *q = (const HVX_Vector *)(o->q + ((size_t)(a + 1u) * o->H + h) * o->d);
            for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(a + 1u < end ? q[i] : z, a < end ? p[i] : z, -2); t[32u * i + j] = Q6_V_lo_W(w); t[32u * i + 16u + j] = Q6_V_hi_W(w); } } }
}
/* blocks of the chunk that the unit's last token sees */
INL uint32_t f_seen(const struct sc3_ppr *o, uint32_t u) { return le(o->cn, (o->pos + o->t0 + le((o->u0 + u + 1u) * 32u, o->T) + 31u) / 32u - o->c0); }
/* a pair's scores of all heads, nb blocks, joined; head to head hs vectors, block to block 16 */
static __attribute__((noinline)) void f_join(HVX_Vector *restrict y, const HVX_Vector *restrict s, const uint32_t *restrict sign, uint32_t H, uint32_t hs, uint32_t nb) { SC3_LOOP_SHIFT
    const HVX_Vector z = Q6_V_vzero(), top = Q6_Vh_vsplat_R(0x8000);
    for (uint32_t b = 0; b < nb; b += 2u) { HVX_Vector p = z, q = z; const HVX_Vector *x = s + 16u * b, *x1 = b + 1u < nb ? x + 16u : x;
        for (uint32_t h = 0; h < H; h++, x += hs, x1 += hs) { const HVX_Vector m = Q6_V_vsplat_R(sign[h]); p = Q6_Vhf_vadd_VhfVhf(p, Q6_V_vxor_VV(Q6_Vh_vmax_VhVh(*x, z), m)); q = Q6_Vhf_vadd_VhfVhf(q, Q6_V_vxor_VV(Q6_Vh_vmax_VhVh(*x1, z), m)); }
        p = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(z, p), Q6_Vh_vsub_VhVh(top, p), p); q = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(z, q), Q6_Vh_vsub_VhVh(top, q), q); /* halves as integers of the same order */
        y[b] = p; if (b + 1u < nb) y[b + 1u] = q; }
}
static int f_landed(struct sc3_ppr *o, dma_ring *r, uint32_t tid, uint32_t upto) { for (; (int32_t)(upto - o->th[tid].gone) > 0; o->th[tid].gone++) if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; return 0; }
static int f_give(struct sc3_ppr *o, dma_ring *r, uint32_t tid, uint32_t u) {
    const uint32_t nb = f_seen(o, u), i = o->th[tid].out++, *upto = &o->th[tid].piece[i % SC3_PPR_D], end = o->t0 + o->T; if (i >= SC3_PPR_D && f_landed(o, r, tid, *upto)) return -41;
    HVX_Vector *y = (HVX_Vector *)F_OUT(o, tid, i); const HVX_Vector *s = (const HVX_Vector *)(F_PLACE(o, u) + (size_t)o->H * (o->d / 32u) * TILE); uint32_t sign[SC3_PPR_MAX_H];
    for (uint32_t j = 0; j < 16u; j++) { const uint32_t a = o->t0 + (o->u0 + u) * 32u + 2u * j; for (uint32_t h = 0; h < o->H; h++) { uint32_t p = 0u, q = 0u; if (a < end) memcpy(&p, o->wt + (size_t)a * 32u + h, 4); if (a + 1u < end) memcpy(&q, o->wt + (size_t)(a + 1u) * 32u + h, 4); sign[h] = p | q << 16; }
        f_join(y + (size_t)j * nb, s + j, sign, o->H, nb * 16u, nb); }
    SYNC(); if (!gg_push2d(r, (dma_addr_t)(uintptr_t)((HVX_Vector *)o->scores + ((size_t)(o->u0 + u) * 16u) * F_STRIDE(o) + o->c0), (dma_addr_t)(uintptr_t)y, nb * 128u, nb * 128u, F_STRIDE(o) * 128u, 16u)) return -41;
    o->th[tid].piece[i % SC3_PPR_D] = ++o->th[tid].in; return 1; /* `in`: transfers sent so far */
}
/* ---- order */
static int f_load(struct sc3_ppr *o, dma_ring *r, uint32_t tid, uint32_t c) { /* a thread's blocks of chunk c, into the half of the room that is not at work */
    const uint32_t n = o->d / 32u, b0 = c * o->nb, cn = le(o->nb, F_BLOCKS(o) - b0); uint8_t *k = F_KEYS(o) + (c & 1u) * F_KEYS_B(o); if (tid == 0u && c == 0u) { ((HVX_Vector *)o->vtcm)[0] = Q6_V_vsplat_R(0x3C00); ((HVX_Vector *)o->vtcm)[1] = Q6_V_vzero(); }
    for (uint32_t b = tid; b < cn; b += SC3_PP_VEC) { if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(k + (size_t)b * n * TILE), (dma_addr_t)(uintptr_t)(o->kc + (size_t)(b0 + b) * n * TILE), TILE, TILE, TILE, n)) return -41; o->th[tid].in++; }
    o->th[tid].ahead = c + 1u; return 0;
}
static int f_claim(struct sc3_ppr *o, atomic_uint *c, uint32_t k, uint32_t *u) { /* rounds of three steps: 0 free, 1 queries, 2 scores */
    uint32_t n = atomic_load_explicit(c, memory_order_relaxed);
    while (n < o->units && f_get(&o->ring[n % o->ring_n].v) == n / o->ring_n * 3u + k) if (atomic_compare_exchange_weak_explicit(c, &n, n + 1u, memory_order_acq_rel, memory_order_relaxed)) { *u = n; return 1; }
    return 0;
}
static int f_step(struct sc3_ppr *o, dma_ring *r, uint32_t tid, uint32_t p) {
    const int hmx = tid == SC3_PP_VEC, run = p && p < o->last && !(p & 1u); uint32_t u; int rc;
    if (hmx) { if (!run || o->score_u == o->units) return 2; u = o->score_u; if (f_get(&o->ring[u % o->ring_n].v) != u / o->ring_n * 3u + 1u) return 0;
        uint8_t *w = F_PLACE(o, u); hmx_mul(w + (size_t)o->H * (o->d / 32u) * TILE, w, F_KEYS(o) + ((p - 1u) / 2u & 1u) * F_KEYS_B(o), o->vtcm, o->H, f_seen(o, u), o->d / 32u); f_put(&o->ring[u % o->ring_n].v, u / o->ring_n * 3u + 2u); o->score_u++; return 1; }
    if (!p) { const uint32_t i = atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed); return i < o->T ? scale_token(o, o->t0 + i) : 2; }
    const uint32_t c = (p - 1u) / 2u;
    if (p == o->last) return f_landed(o, r, tid, o->th[tid].in) ? -41 : 2;
    if (!run) { if (o->th[tid].ahead != c + 1u && f_load(o, r, tid, c)) return -41; return f_landed(o, r, tid, o->th[tid].in) ? -41 : 2; }
    if (c + 1u < o->chunks && o->th[tid].ahead != c + 2u && f_load(o, r, tid, c + 1u)) return -41;
    if (f_claim(o, &o->join, 2u, &u)) { if ((rc = f_give(o, r, tid, u)) < 0) return rc; f_put(&o->ring[u % o->ring_n].v, (u / o->ring_n + 1u) * 3u); return 1; }
    if (f_claim(o, &o->prep, 0u, &u)) { f_queries(o, u); f_put(&o->ring[u % o->ring_n].v, u / o->ring_n * 3u + 1u); return 1; }
    return atomic_load_explicit(&o->join, memory_order_relaxed) >= o->units ? 2 : 0;
}
static int fast_score(struct sc3_ppr *o, dma_ring *r, uint32_t tid) {
    uint32_t *p = &o->th[tid].phase, *there = &o->th[tid].there; const uint32_t now = f_get(&o->phase); if (*there) { if (now == *p) return 0; *p = now; *there = 0u; }
    if (*p > o->last) return 2;
    const int rc = f_step(o, r, tid, *p); if (rc != 2) return rc;
    *there = 1u; SYNC();
    if (atomic_fetch_add_explicit(&o->here, 1u, memory_order_acq_rel) == SC3_PP_VEC) { const uint32_t q = now + 1u, c = now / 2u; /* the last one prepares the next phase, before a LOAD the chunk */
        if (q < o->last && (q & 1u)) { const uint32_t base = o->pos + o->t0, U = (o->T + 31u) / 32u; o->c0 = c * o->nb; o->cn = le(o->nb, F_BLOCKS(o) - o->c0); o->u0 = o->c0 * 32u > base ? (o->c0 * 32u - base) / 32u : 0u; o->units = U > o->u0 ? U - o->u0 : 0u; o->score_u = 0u;
            atomic_store_explicit(&o->prep, 0u, memory_order_relaxed); atomic_store_explicit(&o->join, 0u, memory_order_relaxed); for (uint32_t i = 0; i < o->ring_n; i++) atomic_store_explicit(&o->ring[i].v, 0u, memory_order_relaxed); }
        atomic_store_explicit(&o->here, 0u, memory_order_relaxed); f_put(&o->phase, q); }
    return 1;
}
/* ---- the choice, two tokens at a time */
static const int32_t f_iota[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
/* how many of each token's numbers lie above its m */
static __attribute__((noinline)) void f_above(const HVX_Vector *restrict s, uint32_t nv, const int32_t m[2], uint32_t c[2]) { SC3_LOOP_SHIFT
    const HVX_Vector t = Q6_V_vsplat_R((m[0] & 0xFFFF) | (int32_t)((uint32_t)m[1] << 16)), one = Q6_Vh_vsplat_R(1); HVX_Vector a = Q6_V_vzero(), b = a; uint32_t i = 0;
    for (; i + 2u <= nv; i += 2u) { a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(s[i], t), a, one); b = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(s[i + 1u], t), b, one); }
    if (i < nv) a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(s[i], t), a, one);
    a = Q6_Vh_vadd_VhVh(a, b); HVX_Vector e = Q6_V_vand_VV(a, Q6_V_vsplat_R(0xFFFF)), f = Q6_Vuw_vlsr_VuwR(a, 16); for (int r = 64; r >= 4; r >>= 1) { e = Q6_Vw_vadd_VwVw(e, Q6_V_vror_VR(e, r)); f = Q6_Vw_vadd_VwVw(f, Q6_V_vror_VR(f, r)); }
    c[0] = (uint32_t)word0(e); c[1] = (uint32_t)word0(f);
}
/* a bit for each of 128 rows, both tokens: above t, or equal to it */
INL void f_bits(const HVX_Vector *s, HVX_Vector t, int equal, uint32_t w[2][4]) {
    static const uint8_t bit[128] __attribute__((aligned(128))) = {
#define B8 1, 2, 4, 8, 16, 32, 64, 128
        B8, B8, B8, B8, B8, B8, B8, B8, B8, B8, B8, B8, B8, B8, B8, B8 };
#undef B8
    static const int32_t by[32] __attribute__((aligned(128))) = { 0, 0, 8, 8, 16, 16, 24, 24, 0, 0, 8, 8, 16, 16, 24, 24, 0, 0, 8, 8, 16, 16, 24, 24, 0, 0, 8, 8, 16, 16, 24, 24 };
#define ROWS_OF(i) Q6_V_vand_QR(equal ? Q6_Q_vcmp_eq_VhVh(s[i], t) : Q6_Q_vcmp_gt_VhVh(s[i], t), -1)
    const HVX_VectorPair p = Q6_W_vdeal_VVR(Q6_Vb_vpacke_VhVh(ROWS_OF(3), ROWS_OF(2)), Q6_Vb_vpacke_VhVh(ROWS_OF(1), ROWS_OF(0)), -1);
#undef ROWS_OF
    for (uint32_t k = 0; k < 2u; k++) { HVX_Vector x = Q6_Vw_vasl_VwVw(Q6_Vuw_vrmpy_VubRub(Q6_V_vand_VV(k ? Q6_V_hi_W(p) : Q6_V_lo_W(p), *(const HVX_Vector *)bit), 0x01010101), *(const HVX_Vector *)by);
        x = Q6_V_vor_VV(x, Q6_V_vror_VR(x, 4)); x = Q6_V_vor_VV(x, Q6_V_vror_VR(x, 8)); x = Q6_V_vor_VV(x, Q6_V_vror_VR(x, 16)); for (uint32_t j = 0; j < 4u; j++) w[k][j] = (uint32_t)Q6_R_vextract_VR(x, 32u * j); }
}
static int f_pair(const struct sc3_ppr *o, HVX_Vector *s, uint32_t i) {
    const uint32_t t = o->t0 + 2u * i, words = SC3_PPR_WORDS(END(o)); uint32_t n[2], on[2], more[2] = { 0u, 0u }, c[2]; int32_t a[2], b[2], m[2];
    for (uint32_t k = 0; k < 2u; k++) { on[k] = t + k < o->t0 + o->T && o->pos + t + k + 1u > o->top; n[k] = on[k] ? o->pos + t + k + 1u : 0u; b[k] = 0x7BFF; a[k] = on[k] ? -32768 : b[k] - 1; } if (!on[0] && !on[1]) return 1;
    const uint32_t most = n[0] > n[1] ? n[0] : n[1], nv = (most + 31u) / 32u, n4 = (nv + 3u) & ~3u; const HVX_Vector none = Q6_Vh_vsplat_R(-32768), low = Q6_V_vsplat_R(0xFFFF), n0 = Q6_V_vsplat_R((int32_t)n[0]), n1 = Q6_V_vsplat_R((int32_t)n[1]);
    for (uint32_t v = on[0] && on[1] ? n[0] / 32u : (most - 1u) / 32u; v < n4; v++) { const HVX_Vector at = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)f_iota, Q6_V_vsplat_R((int32_t)(v * 32u))), see = Q6_V_vor_VV(Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(n0, at), low), Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(n1, at), Q6_V_vnot_V(low)));
        s[v] = Q6_V_vor_VV(Q6_V_vand_VV(s[v], see), Q6_V_vand_VV(none, Q6_V_vnot_V(see))); } /* rows of the tokens behind, and what lies past the last block */
    /* more than `top` lie above a, no more above b */
    for (uint32_t k = 0; b[0] - a[0] > 1 || b[1] - a[1] > 1; k++) { for (uint32_t j = 0; j < 2u; j++) m[j] = b[j] - a[j] < 2 ? b[j] : k ? (a[j] + b[j]) >> 1 : 0; /* first 0, which many rows may have */ f_above(s, nv, m, c);
        for (uint32_t j = 0; j < 2u; j++) if (b[j] - a[j] > 1) { if (c[j] > o->top) a[j] = m[j]; else { b[j] = m[j]; more[j] = c[j]; if (c[j] == o->top) a[j] = b[j] - 1; } } }
    const HVX_Vector cut = Q6_V_vsplat_R((b[0] & 0xFFFF) | (int32_t)((uint32_t)b[1] << 16)); uint32_t w[2][4], left[2] = { on[0] ? o->top - more[0] : 0u, on[1] ? o->top - more[1] : 0u }, *keep[2] = { o->keep + (size_t)t * words, o->keep + (size_t)(t + 1u) * words };
    for (uint32_t v = 0; v < n4; v += 4u) { f_bits(s + v, cut, 0, w); for (uint32_t k = 0; k < 2u; k++) if (on[k]) for (uint32_t j = 0; j < 4u; j++) keep[k][v + j] = w[k][j]; }
    for (uint32_t k = 0; k < 2u; k++) if (on[k]) memset(keep[k] + n4, 0, (words - n4) * 4u);
    for (uint32_t v = 0; v < n4 && (left[0] || left[1]); v += 4u) { f_bits(s + v, cut, 1, w); for (uint32_t k = 0; k < 2u; k++) for (uint32_t j = 0; j < 4u && left[k]; j++) { uint32_t e = w[k][j], g = (uint32_t)__builtin_popcount(e); while (g > left[k]) { e &= ~(0x80000000u >> __builtin_clz(e)); g--; } keep[k][v + j] |= e; left[k] -= g; } }
    return left[0] || left[1] ? NOT_FINITE : 1;
}
static int fast_pick(struct sc3_ppr *o, dma_ring *r, uint32_t tid) {
    const uint32_t bytes = F_STRIDE(o) * 128u, deep = le(SC3_PPR_D, F_SHARE(o) / bytes), pairs = (o->T + 1u) / 2u; uint32_t *in = &o->th[tid].in, *out = &o->th[tid].out; uint8_t *at = o->vtcm + (size_t)tid * F_SHARE(o);
    while (*in - *out < deep) { const uint32_t i = atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed); if (i >= pairs) break; const uint32_t n = o->pos + le(o->t0 + 2u * i + 2u, o->t0 + o->T); if (n <= o->top) continue;
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(at + (size_t)(*in % deep) * bytes), (dma_addr_t)(uintptr_t)((uint8_t *)o->scores + (size_t)i * bytes), 4096u, 4096u, 4096u, (n + 1023u) / 1024u)) return -41;
        o->th[tid].piece[*in % SC3_PPR_D] = i; (*in)++; }
    if (*in == *out) return 2;
    if (gg_pop_timeout(r, 2000000ull) <= 0) return -41;
    const int rc = f_pair(o, (HVX_Vector *)(at + (size_t)(*out % deep) * bytes), o->th[tid].piece[*out % SC3_PPR_D]); (*out)++; return rc;
}
