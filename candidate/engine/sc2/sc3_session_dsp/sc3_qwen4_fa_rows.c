/* The cached rows of the 16-query, 2-key/value attention for one token (SC3_QWEN4_FA_ROWS, default off).
 * sc3_qwen4_fa_opt.c gives every thread two queries, so each row is unpacked by four threads. Here half of the threads serve each key/value head: every one
 * takes a share of its rows, 32 at a time, for all eight queries that look at them. Scores, weights and sums are the thread's own (struct sc3_fa_part, in
 * fast memory); after a meeting point sc3_fa_rows_merge puts the threads' sums together, two queries a thread. Same formula and the same cache.
 * The products are whole numbers: a cached row (8 bits, a scale for every 32) becomes 16-bit numbers with one power of two as its scale, a query 14-bit
 * numbers, the 32 weights of a block 15-bit numbers in units of their sum. The sums of products are exact; what is rounded is far below the cache's own
 * rounding. The same rows and threads give the same bits.
 * Orders inside: of 128 values the 64 even ones come first, then the odd ones (keys, queries); of the sums, vector k of four has the values 4 i + k. */
#include "sc3_qwen4_fa.h"
#ifdef SC3_QWEN4_FA_ROWS
#include "elem_hvx.h"
#include "sc3_pp_hvx.h"
enum { ROW = 288, BLK = 32 };
#define LO(w) Q6_V_lo_W(w)
#define HI(w) Q6_V_hi_W(w)
#define CV(a) (*(const HVX_Vector *)(a))
#define SET(a, v) (*(HVX_Vector *)(a) = (v))
#define I32(x) Q6_V_vsplat_R(x)
#define SWAP(v, n) Q6_V_vdelta_VV(v, Q6_Vb_vsplat_R(n)) /* neighbours of n bytes change places */
#define SHUF(b, a, n) Q6_W_vshuff_VVR(b, a, n)
#define INF 0x7F800000
#define EIGHT(a) a, a + 1, a + 2, a + 3, a + 4, a + 5, a + 6, a + 7
#define X4(o, s) (s) ^ (o), (s + 1) ^ (o + 1), (s + 2) ^ (o + 2), (s + 3) ^ (o + 3)
#define X32(o, s) X4(o, s), X4(o + 4, s), X4(o + 8, s), X4(o + 12, s), X4(o + 16, s), X4(o + 20, s), X4(o + 24, s), X4(o + 28, s)
/* vdelta: words 0 to 3, each to the eight words of a quarter; with 16 h + 32 t added (exclusive or), words 8 t + 4 h to 8 t + 4 h + 3 */
static const uint8_t spread[128] __attribute__((aligned(128))) = { X32(0, 0), X32(32, 4), X32(64, 8), X32(96, 12) };
/* vdelta: word 0 of every eight to all eight; with 4 i, word i */
#define W32(o) X4(o, o), X4(o + 4, o), X4(o + 8, o), X4(o + 12, o), X4(o + 16, o), X4(o + 20, o), X4(o + 24, o), X4(o + 28, o)
static const uint8_t same[128] __attribute__((aligned(128))) = { W32(0), W32(32), W32(64), W32(96) };
/* In a vector with a lane for each of 32 rows, lane 8 t + g belongs to row 4 g + t: four rows are unpacked together, and their eight scales stay together. */
static const int32_t row_of[32] __attribute__((aligned(128))) = { 0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31 };
/* In a vector for eight queries, lanes 8 i + QL(p) belong to query p: the order the trees below leave them in. */
#define QL(p) ((((p) & 1u) << 2) | ((p) & 2u) | (((p) >> 2) & 1u))
#define ALL8(v, p) Q6_V_vdelta_VV(v, Q6_V_vxor_VV(CV(same), Q6_Vb_vsplat_R((int)(4u * QL(p)))))

/* 2^(x log2 e) for x <= 0, below 2^-60 about 0; the result in single precision */
INL HVX_Vector exp_(HVX_Vector x) {
    const HVX_Vector z = SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vfmax_VsfVsf(x, fl(-41.5f)), fl(1.4426950409f)), fl(128.5f))), e = Q6_Vw_equals_Vsf(z); /* z > 0: rounds down */
    const HVX_Vector f = Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vsub_VsfVsf(z, Q6_Vsf_equals_Vw(e)), fl(0.5f));
    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(QMUL(f, QF(fl(0.013534167781472206f))), fl(0.052011460065841675f));
    p = Q6_Vqf32_vadd_Vqf32Vsf(QMUL(p, f), fl(0.2414427548646927f)); p = Q6_Vqf32_vadd_Vqf32Vsf(QMUL(p, f), fl(0.6930038332939148f)); p = Q6_Vqf32_vadd_Vqf32Vsf(QMUL(p, f), fl(1.0000026226043701f));
    return Q6_Vw_vadd_VwVw(SF(p), Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(e, I32(128)), 23));
}
/* exp(a - b), exactly 1 where both are the same */
INL HVX_Vector ratio(HVX_Vector a, HVX_Vector b) { return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a, b), fl(1.0f), exp_(SF(Q6_Vqf32_vsub_VsfVsf(a, b)))); }
/* eight vectors -> the largest lane, or the sum of the lanes, of each, in the order of QL */
INL HVX_Vector tops(const HVX_Vector *s) {
    HVX_Vector a[4], b[2], m; HVX_VectorPair w;
    #pragma unroll
    for (int i = 0; i < 4; i++) { w = SHUF(s[2 * i + 1], s[2 * i], -4); a[i] = Q6_Vsf_vfmax_VsfVsf(LO(w), HI(w)); }
    #pragma unroll
    for (int i = 0; i < 2; i++) { w = SHUF(a[2 * i + 1], a[2 * i], -4); b[i] = Q6_Vsf_vfmax_VsfVsf(LO(w), HI(w)); }
    w = SHUF(b[1], b[0], -4); m = Q6_Vsf_vfmax_VsfVsf(LO(w), HI(w)); m = Q6_Vsf_vfmax_VsfVsf(m, Q6_V_vror_VR(m, 64)); return Q6_Vsf_vfmax_VsfVsf(m, Q6_V_vror_VR(m, 32));
}
INL HVX_Vector totals(const HVX_Vector *s) {
    HVX_Vector a[4], b[2], m; HVX_VectorPair w;
    #pragma unroll
    for (int i = 0; i < 4; i++) { w = SHUF(s[2 * i + 1], s[2 * i], -4); a[i] = Q6_Vqf32_vadd_VsfVsf(LO(w), HI(w)); }
    #pragma unroll
    for (int i = 0; i < 2; i++) { w = SHUF(a[2 * i + 1], a[2 * i], -4); b[i] = QADD(LO(w), HI(w)); }
    w = SHUF(b[1], b[0], -4); m = QADD(LO(w), HI(w)); m = QADD(m, Q6_V_vror_VR(m, 64)); return SF(QADD(m, Q6_V_vror_VR(m, 32)));
}
/* a query's 256 floats as whole numbers up to 8190, so that eight products with a row stay below 2^31; returns the unit, or a negative number when one is not finite */
static float query(const float *x, HVX_Vector *o) {
    const HVX_Vector mask = I32(0x7FFFFFFF), sign = I32((int32_t)0x80000000), half = fl(0.5f); HVX_Vector m = Q6_V_vzero(), w[8];
    for (uint32_t i = 0; i < 8u; i++) m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(elem_vload(x + 32u * i), mask));
    for (int n = 4; n <= 64; n <<= 1) m = Q6_Vw_vmax_VwVw(m, SWAP(m, n));
    const int32_t b = Q6_R_vextract_VR(m, 0); float a; memcpy(&a, &b, 4); if (b >= INF) return -1.0f;
    const float u = a < 1e-30f ? 0.0f : a / 8190.0f; const HVX_Vector r = fl(a < 1e-30f ? 0.0f : 8190.0f / a);
    for (uint32_t i = 0; i < 8u; i++) { const HVX_Vector y = MUL(elem_vload(x + 32u * i), r); w[i] = Q6_Vw_equals_Vsf(ADD(y, Q6_V_vor_VV(half, Q6_V_vand_VV(y, sign)))); }
    for (uint32_t i = 0; i < 2u; i++) { const HVX_VectorPair d = Q6_W_vdeal_VVR(Q6_Vh_vpacke_VwVw(w[4u * i + 3u], w[4u * i + 2u]), Q6_Vh_vpacke_VwVw(w[4u * i + 1u], w[4u * i]), -2); o[2u * i] = LO(d); o[2u * i + 1u] = HI(d); }
    return u;
}
/* The scales of eight groups of four rows, each group 9 vectors at a[g]: as whole numbers q[g], a half for every value's scale, in units un[g] (a row's in the 8 lanes of its
 * quarter); *most: the largest seen, as bits. A row is 288 bytes, its scales the last 32: those of row t are in vector 2 t + 2 where they belong. */
static void scales(const HVX_Vector *const *a, HVX_Vector *restrict q, HVX_Vector *restrict un, HVX_Vector *most) {
    const HVX_VectorPred q1 = Q6_Q_vsetq_R(32), q2 = Q6_Q_vsetq_R(64), q3 = Q6_Q_vsetq_R(96); const HVX_Vector mask = I32(0x7FFFFFFF), inf = I32(INF), low = I32(0x10000000), top = I32((int32_t)0x85FFFC00u); HVX_Vector all = *most;
    #pragma unroll(2)
    for (uint32_t g = 0; g < 8u; g++) {
        const HVX_Vector *v = a[g], s = Q6_V_vmux_QVV(q2, Q6_V_vmux_QVV(q1, v[2], v[4]), Q6_V_vmux_QVV(q3, v[6], v[8]));
        HVX_Vector m = Q6_V_vand_VV(s, mask); m = Q6_Vw_vmax_VwVw(m, SWAP(m, 4)); m = Q6_Vw_vmax_VwVw(m, SWAP(m, 8)); m = Q6_Vw_vmax_VwVw(m, SWAP(m, 16)); all = Q6_Vw_vmax_VwVw(all, m);
        const HVX_Vector e = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(m, inf), low); /* the power of two at or below the row's largest scale */
        const HVX_Vector i = Q6_Vw_equals_Vsf(SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s, Q6_Vw_vsub_VwVw(top, e)), fl(0.5f)))); /* times 16383 / e: below 32768 */
        q[g] = Q6_Vh_vshuffe_VhVh(i, i); un[g] = SF(Q6_Vqf32_vmpy_VsfVsf(e, fl(128.0f / 16383.0f)));
    }
    *most = all;
}
/* row t of four at a (9 vectors): its bytes from 128 h on, times 256: even ones, odd ones; then times their scales */
#define PART(a, t, h) ((t) ? Q6_V_valign_VVR((a)[2 * (t) + (h) + 1], (a)[2 * (t) + (h)], 32 * (t)) : (a)[h])
#define EVEN(x, s) Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vasl_VhR(x, 8), s)
#define ODD(x, s) Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_vand_VV(x, high), s)
INL void keys4(const HVX_Vector *a, HVX_Vector q, const HVX_Vector *c, HVX_Vector *restrict d) {
    const HVX_Vector high = I32((int32_t)0xFF00FF00u);
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        #pragma unroll
        for (int h = 0; h < 2; h++) { const HVX_Vector x = PART(a, t, h), s = Q6_V_vdelta_VV(q, c[2 * t + h]); d[4 * t + 2 * h] = EVEN(x, s); d[4 * t + 2 * h + 1] = ODD(x, s); }
    }
}
/* rows t of the groups a and b side by side, as two neighbouring lanes of the weights are */
INL void values8(const HVX_Vector *a, HVX_Vector qa, const HVX_Vector *b, HVX_Vector qb, const HVX_Vector *c, HVX_Vector *restrict v) {
    const HVX_Vector high = I32((int32_t)0xFF00FF00u);
    #pragma unroll
    for (int t = 0; t < 4; t++) { HVX_Vector *o = v + 32 * t;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const HVX_Vector x = PART(a, t, h), y = PART(b, t, h), s = Q6_V_vdelta_VV(qa, c[2 * t + h]), z = Q6_V_vdelta_VV(qb, c[2 * t + h]);
            const HVX_VectorPair e = Q6_Wh_vshuffoe_VhVh(EVEN(y, z), EVEN(x, s)), f = Q6_Wh_vshuffoe_VhVh(ODD(y, z), ODD(x, s));
            o[4 * h] = LO(e); o[4 * h + 1] = LO(f); o[4 * h + 2] = HI(e); o[4 * h + 3] = HI(f);
        }
    }
}
/* halves of a and b with blocks of n bytes side by side, and their neighbours in a and b added: half the sum, so that nothing overflows */
INL HVX_Vector join(HVX_Vector a, HVX_Vector b, int n) { const HVX_VectorPair w = SHUF(b, a, n); return Q6_Vw_vavg_VwVw(LO(w), HI(w)); }
INL HVX_Vector dot(const HVX_Vector *k, HVX_Vector q0, HVX_Vector q1, HVX_Vector q2, HVX_Vector q3) {
    return Q6_Vw_vdmpyacc_VwVhVh_sat(Q6_Vw_vdmpyacc_VwVhVh_sat(Q6_Vw_vdmpyacc_VwVhVh_sat(Q6_Vw_vdmpy_VhVh_sat(q0, k[0]), q1, k[1]), q2, k[2]), q3, k[3]);
}
/* one of eight vectors a lane: lane 8 t + g from a[g] */
INL HVX_Vector lanes(const HVX_Vector *a) {
#define BIT(n) Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(CV(row_of), I32(n)), Q6_V_vzero())
#define M(p, y, x) Q6_V_vmux_QVV(p, y, x)
    const HVX_VectorPred p4 = BIT(16), p2 = BIT(8), p1 = BIT(4);
    return M(p1, M(p2, M(p4, a[7], a[3]), M(p4, a[5], a[1])), M(p2, M(p4, a[6], a[2]), M(p4, a[4], a[0])));
#undef M
#undef BIT
}
/* Where the eight groups of four of n <= 32 rows are: rows r[0 .. n-1] of b, or its first n when r is NULL. Four neighbours from a multiple of four on are used where they are;
 * others are copied to room, and places without a row repeat the last one: they get no weight. there: see sc3_fa_rows_block. */
INL void groups(const uint8_t *b, const uint32_t *r, uint32_t n, uint8_t *room, const uint8_t *const *there, const HVX_Vector **at) {
    for (uint32_t g = 0; g < 8u; g++) {
        if (there && there[g]) { at[g] = (const HVX_Vector *)there[g]; continue; }
        const uint8_t *p = b + (size_t)(r ? r[le(4u * g, n - 1u)] : 4u * g) * ROW;
        if (4u * g + 3u < n && (!r || r[4u * g + 3u] - r[4u * g] == 3u) && ((uintptr_t)p & 127u) == 0u) { at[g] = (const HVX_Vector *)p; continue; }
        uint8_t *o = room; room += 4u * ROW; at[g] = (const HVX_Vector *)o;
        for (uint32_t t = 0; t < 4u; t++, o += ROW) { const uint32_t i = le(4u * g + t, n - 1u); p = b + (size_t)(r ? r[i] : i) * ROW; elem_vstore(o, elem_vload(p)); elem_vstore(o + 128, elem_vload(p + 128)); elem_vstore(o + 160, elem_vload(p + 160)); }
    }
}
/* n <= 32 rows for the eight queries */
__attribute__((aligned(128))) /* its long loops then end in good places anywhere: sim-test/loop-starts.py */
static void block(struct sc3_fa_part *w, const uint8_t *kb, const uint8_t *vb, const uint32_t *r, uint32_t n, const uint8_t *const *at_k, const uint8_t *const *at_v) {
    HVX_Vector *restrict k = (HVX_Vector *)w->k, *restrict v = (HVX_Vector *)w->v, *s = (HVX_Vector *)w->s, *y = (HVX_Vector *)w->y, *z = (HVX_Vector *)w->z, un[8], sc[8]; const HVX_Vector *at[8], *c = (const HVX_Vector *)w->spread; HVX_Vector *most = (HVX_Vector *)w->most;
    groups(kb, r, n, w->room, at_k, at); scales(at, sc, un, most);
    for (uint32_t g = 0; g < 8u; g++) keys4(at[g], sc[g], c, k + 16u * g);
    const HVX_Vector ku = lanes(un), none = fl(-1e30f); const HVX_VectorPred on = Q6_Q_vcmp_gt_VwVw(I32((int)n), CV(row_of));
    for (uint32_t p = 0; p < 8u; p++) {
        const HVX_Vector *q = (const HVX_Vector *)w->q + p * 4u, q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3]; HVX_Vector x[8];
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            const HVX_Vector *a = k + 16 * g;
            x[g] = join(join(dot(a, q0, q1, q2, q3), dot(a + 8, q0, q1, q2, q3), 64), join(dot(a + 4, q0, q1, q2, q3), dot(a + 12, q0, q1, q2, q3), 64), 32);
        }
        const HVX_Vector a0 = join(x[0], x[4], 16), a1 = join(x[1], x[5], 16), a2 = join(x[2], x[6], 16), a3 = join(x[3], x[7], 16);
        s[p] = Q6_V_vmux_QVV(on, SF(QMUL(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(join(join(a0, a2, 8), join(a1, a3, 8), 4)), ku), QF(CV(w->unit[p])))), none); /* no row: no weight */
    }
    groups(vb, r, n, w->room, at_v, at); scales(at, sc, un, most);
    for (uint32_t g = 0; g < 8u; g += 2u) values8(at[g], sc[g], at[g + 1u], sc[g + 1u], c, v + 4u * g);
    /* the weights of all eight queries: relative to the best score so far, then in units of the block's sum */
    const HVX_Vector vu = lanes(un), was = CV(w->top), top = Q6_Vsf_vfmax_VsfVsf(was, tops(s)), al = ratio(was, top); int32_t wt[8][32] __attribute__((aligned(128)));
    #pragma unroll(4)
    for (uint32_t p = 0; p < 8u; p++) { const HVX_Vector e = Q6_V_vand_QV(on, exp_(SF(Q6_Vqf32_vsub_VsfVsf(s[p], ALL8(top, p))))); y[p] = e; z[p] = SF(Q6_Vqf32_vmpy_VsfVsf(e, vu)); }
    const HVX_Vector all = Q6_Vsf_vfmax_VsfVsf(totals(z), fl(1e-30f)), per = MUL(elem_recip_hvx(all), fl(32760.0f)), fn = MUL(all, fl(1.0f / 32760.0f));
    SET(w->top, top); SET(w->sum, SF(QADD(Q6_Vqf32_vmpy_VsfVsf(CV(w->sum), al), QF(totals(y)))));
    #pragma unroll(4)
    for (uint32_t p = 0; p < 8u; p++) { const HVX_Vector i = Q6_Vw_equals_Vsf(SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(z[p], ALL8(per, p)), fl(0.5f)))); SET(wt[p], Q6_Vh_vpacke_VwVw(i, i)); }
    for (uint32_t p = 0; p < 8u; p++) {
        const int32_t *f = wt[p]; HVX_Vector *restrict acc = (HVX_Vector *)w->acc + p * 8u; const HVX_Vector a = ALL8(al, p), b = ALL8(fn, p);
        for (uint32_t i = 0; i < 8u; i += 2u) { /* two sums in turns: neither waits for its own last product */
            const HVX_Vector *x = v + i; HVX_Vector t = Q6_Vw_vdmpy_VhRh_sat(x[0], f[0]), u = Q6_Vw_vdmpy_VhRh_sat(x[1], f[0]);
            #pragma unroll
            for (int j = 1; j < 16; j++) { t = Q6_Vw_vdmpyacc_VwVhRh_sat(t, x[8 * j], f[j]); u = Q6_Vw_vdmpyacc_VwVhRh_sat(u, x[8 * j + 1], f[j]); }
            const HVX_Vector o = QADD(Q6_Vqf32_vmpy_VsfVsf(acc[i], a), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(t), b)), e = QADD(Q6_Vqf32_vmpy_VsfVsf(acc[i + 1u], a), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(u), b));
            acc[i] = SF(o); acc[i + 1u] = SF(e);
        }
    }
}
/* rows i .. i + n - 1 of the list, one request for each run of neighbours; without a list they are one run */
INL void ahead(const uint8_t *k, const uint8_t *v, const uint32_t *sel, uint32_t i, uint32_t n) {
    for (uint32_t e = i + n, j; i < e; i = j) {
        if (sel) for (j = i + 1u; j < e && sel[j] == sel[j - 1u] + 1u; j++) ; else j = e;
        const size_t at = (size_t)(sel ? sel[i] : i) * ROW; const uint32_t b = (j - i) * ROW; l2f(k + at, b, b, 1u); l2f(v + at, b, b, 1u);
    }
}
int sc3_fa_rows_begin(const float *q_normed, float kq_scale, struct sc3_fa_part *w, uint32_t kv) {
    for (uint32_t p = 0; p < 8u; p++) { const float u = query(q_normed + 256u * (8u * kv + p), (HVX_Vector *)w->q + 4u * p); if (u < 0.0f) return -55; SET(w->unit[p], fl(32.0f * u * kq_scale)); } /* 32: join halves five times */
    for (uint32_t i = 0; i < 64u; i++) ((HVX_Vector *)w->acc)[i] = Q6_V_vzero();
    for (uint32_t i = 0; i < 8u; i++) ((HVX_Vector *)w->spread)[i] = Q6_V_vxor_VV(CV(spread), Q6_Vb_vsplat_R((int)(16u * i)));
    SET(w->top, fl(-1e30f)); SET(w->sum, Q6_V_vzero()); SET(w->most, Q6_V_vzero()); return 0;
}
void sc3_fa_rows_block(struct sc3_fa_part *w, const uint8_t *k, const uint8_t *v, const uint32_t *r, uint32_t first, uint32_t n, const uint8_t *const *at_k, const uint8_t *const *at_v) {
    const size_t at = r ? 0u : (size_t)first * ROW; block(w, k + at, v + at, r, n, at_k, at_v);
}
int sc3_fa_rows_end(const struct sc3_fa_part *w) { int32_t most[32] __attribute__((aligned(128))); int bad = 0; SET(most, CV(w->most)); for (int i = 0; i < 32; i++) bad |= most[i] >= INF; return bad ? -55 : 0; }
int sc3_fa_rows_worker(const float *q_normed, const uint8_t *k_cache, const uint8_t *v_cache, uint32_t n_vis, uint32_t kv_seq_max, float kq_scale,
                       const uint32_t *sel, struct sc3_fa_part *w, uint32_t ti, uint32_t nth) {
    if (nth < 2u || (nth & 1u)) return -38;
    uint32_t kv, s0, s1; sc3_fa_rows_share((n_vis + BLK - 1u) / BLK, ti, nth, &kv, &s0, &s1);
    const size_t of = (size_t)kv * (kv_seq_max / 16u) * 16u * ROW; const uint8_t *k = k_cache + of, *v = v_cache + of;
    for (uint32_t b = s0; b < le(s1, s0 + 2u); b++) ahead(k, v, sel, b * BLK, le(BLK, n_vis - b * BLK));
    if (sc3_fa_rows_begin(q_normed, kq_scale, w, kv) != 0) return -55;
    for (uint32_t b = s0; b < s1; b++) {
        if (b + 2u < s1) ahead(k, v, sel, (b + 2u) * BLK, le(BLK, n_vis - (b + 2u) * BLK));
        sc3_fa_rows_block(w, k, v, sel ? sel + b * BLK : NULL, b * BLK, le(BLK, n_vis - b * BLK), NULL, NULL);
    }
    return sc3_fa_rows_end(w);
}
int sc3_fa_rows_merge(const struct sc3_fa_part *part, size_t stride, const float *qgate_buf, float *pregate_out, float *gated_out, uint32_t ti, uint32_t nth) {
    const uint32_t half = nth / 2u;
    for (uint32_t h = 2u * ti; h < 2u * ti + 2u; h++) {
        const uint32_t p = h % 8u; const uint8_t *first = (const uint8_t *)part + (size_t)(h / 8u * half) * stride;
#define OF(t) ((const struct sc3_fa_part *)(first + (size_t)(t) * stride))
        HVX_Vector top = fl(-1e30f), sum = Q6_V_vzero(), acc[8]; for (int i = 0; i < 8; i++) acc[i] = Q6_V_vzero();
        for (uint32_t t = 0; t < half; t++) top = Q6_Vsf_vfmax_VsfVsf(top, CV(OF(t)->top));
        for (uint32_t t = 0; t < half; t++) {
            const HVX_Vector f8 = ratio(CV(OF(t)->top), top), f = ALL8(f8, p), *a = (const HVX_Vector *)OF(t)->acc + p * 8u; sum = SF(QADD(QF(sum), Q6_Vqf32_vmpy_VsfVsf(CV(OF(t)->sum), f8)));
            #pragma unroll
            for (int i = 0; i < 8; i++) acc[i] = SF(QADD(QF(acc[i]), Q6_Vqf32_vmpy_VsfVsf(a[i], f)));
        }
#undef OF
        sum = ALL8(sum, p); const int32_t b = Q6_R_vextract_VR(sum, 0); float s; memcpy(&s, &b, 4); if (!(s > 0.0f) || (b & INF) == INF) return -55;
        const HVX_Vector il = fl(1.0f / s); const float *gate = qgate_buf + (size_t)h * 512u + 256u; float *pg = pregate_out + (size_t)h * 256u, *go = gated_out + (size_t)h * 256u;
        for (int j = 0; j < 8; j += 4) { /* values 4 i + k of vector k -> in order */
            const HVX_VectorPair e = SHUF(acc[j + 2], acc[j], -4), o = SHUF(acc[j + 3], acc[j + 1], -4), l = SHUF(LO(o), LO(e), -4), u = SHUF(HI(o), HI(e), -4); const HVX_Vector x[4] = { LO(l), HI(l), LO(u), HI(u) };
            for (int i = 0; i < 4; i++) { const HVX_Vector y = MUL(x[i], il); elem_vstore(pg + 32 * (j + i), y); elem_vstore(go + 32 * (j + i), MUL(y, elem_sigmoid_hvx(elem_vload(gate + 32 * (j + i))))); }
        }
    }
    return 0;
}
#endif
