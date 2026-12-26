/* See sc3_qsa_q8.h. */
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <string.h>
#include "sc3_qsa_q8.h"
uint32_t sc3_qsa8_room[8][SC3_QSA8_ROOM] __attribute__((aligned(128)));
#define INL static inline __attribute__((always_inline))
#define L2F(p, n) __asm__ __volatile__("l2fetch(%0, %1)" : : "r"(p), "r"(128u << 16 | 128u << 8 | (n)))
static uint32_t q8(const HVX_Vector *v, int8_t *to, float *step) { /* 128 floats; 1: not finite */
    const HVX_Vector no = Q6_V_vsplat_R(0x7FFFFFFF), half = Q6_V_vsplat_R(0x3F000000), sg = Q6_V_vsplat_R((int32_t)0x80000000); HVX_Vector m = Q6_V_vzero(), w[4];
    for (uint32_t i = 0; i < 4u; i++) m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(v[i], no));
    for (int r = 64; r >= 4; r >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, r));
    const int32_t b = Q6_R_vextract_VR(m, 0); if (b >= 0x7F800000) return 1u;
    float a; memcpy(&a, &b, 4); *step = a / 127.f; const float r = a > 0 ? 127.f / a : 0; int32_t ri; memcpy(&ri, &r, 4); const HVX_Vector vr = Q6_V_vsplat_R(ri);
    for (uint32_t i = 0; i < 4u; i++) { const HVX_Vector x = Q6_Vsf_vmpy_VsfVsf(v[i], vr); w[i] = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(x, Q6_V_vor_VV(half, Q6_V_vand_VV(x, sg)))); }
    *(HVX_Vector *)to = Q6_Vb_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(w[3], w[2]), Q6_Vh_vpack_VwVw_sat(w[1], w[0])); return 0;
}
int sc3_qsa8_put(uint8_t *blocks, uint32_t pool, const uint16_t *row) {
    uint8_t *b = blocks + (size_t)(pool / 32u) * SC3_QSA8_BYTES; uint32_t *d = (uint32_t *)b + pool % 32u; float step; HVX_Vector v[4]; int8_t c[128] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < 2u; i++) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(((const HVX_UVector *)row)[i])); v[2u * i] = Q6_V_lo_W(p); v[2u * i + 1u] = Q6_V_hi_W(p); }
    if (q8(v, c, &step)) return -55;
    for (uint32_t k = 0; k < 32u; k++) memcpy(d + 32u * k, c + 4u * k, 4);
    ((float *)(b + 4096u))[pool % 32u] = step; return 0;
}
int sc3_qsa8_query(const float *q, uint8_t *out) {
    HVX_Vector *d = (HVX_Vector *)out; float *s = (float *)(out + 16384u);
    for (uint32_t h = 0; h < 4u; h++) { int8_t c[128] __attribute__((aligned(128))); HVX_Vector v[4]; float step; memcpy(v, q + h * 128u, sizeof v); if (q8(v, c, &step)) return -55;
        s[h] = step * 0.088388347648f; for (uint32_t k = 0; k < 32u; k++) { int32_t w; memcpy(&w, c + 4u * k, 4); d[4u * k + h] = Q6_V_vsplat_R(w); } }
    return 0;
}
void sc3_qsa8_score(const uint8_t *blocks, uint32_t n, const uint8_t *query, float *scores) {
    const HVX_Vector z = Q6_V_vzero(); const int32_t *s = (const int32_t *)(query + 16384u); const HVX_Vector s0 = Q6_V_vsplat_R(s[0]), s1 = Q6_V_vsplat_R(s[1]), s2 = Q6_V_vsplat_R(s[2]), s3 = Q6_V_vsplat_R(s[3]);
    for (uint32_t b = 0; b < n; b++) {
        const HVX_Vector *k = (const HVX_Vector *)(blocks + (size_t)b * SC3_QSA8_BYTES), *q = (const HVX_Vector *)query; HVX_Vector a0 = z, a1 = z, a2 = z, a3 = z;
        for (uint32_t i = 0; i < 32u; i++, q += 4) { const HVX_Vector x = k[i]; a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, x, q[0]); a1 = Q6_Vw_vrmpyacc_VwVbVb(a1, x, q[1]); a2 = Q6_Vw_vrmpyacc_VwVbVb(a2, x, q[2]); a3 = Q6_Vw_vrmpyacc_VwVbVb(a3, x, q[3]); }
#define PART(a, s) Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vmax_VwVw(a, z)), s)
        const HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(PART(a0, s0), PART(a1, s1)), Q6_Vqf32_vadd_Vqf32Vqf32(PART(a2, s2), PART(a3, s3))));
        ((HVX_Vector *)scores)[b] = Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t, k[32])), Q6_V_vsplat_R(0x7FFFFFFF)); /* never -0 */
    }
}
static inline uint32_t sum_w(HVX_Vector v) { for (int r = 64; r >= 4; r >>= 1) v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, r)); return (uint32_t)Q6_R_vextract_VR(v, 0); }
static uint32_t count_gt(const HVX_Vector *v, uint32_t np, int32_t b) { /* scores are finite and >= +0: their bits order like integers */
    const HVX_Vector vt = Q6_V_vsplat_R(b), one = Q6_V_vsplat_R(1); HVX_Vector a = Q6_V_vzero(); const uint32_t full = np / 32u, tail = np & 31u;
    for (uint32_t i = 0; i < full; i++) a = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VwVw(v[i], vt), a, one);
    if (tail) a = Q6_Vw_condacc_QVwVw(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(v[full], vt), Q6_Q_vsetq_R((int)(tail * 4u))), a, one);
    return sum_w(a);
}
INL HVX_Vector half(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -4); return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)); } /* sums of neighbours: 16 of a, 16 of b */
/* the scores of four rows. q: [4][4] vectors of 32 floats */
static void exact4(const uint16_t *const r[4], const HVX_Vector *q, float *to) {
    HVX_Vector s[16];
#define M(a, b) Q6_Vqf32_vmpy_VsfVsf(a, b)
#define P(a, b) Q6_Vqf32_vadd_Vqf32Vqf32(a, b)
    for (uint32_t k = 0; k < 4u; k += 2u) { /* two rows at a time fill the waits of each other */
        const HVX_Vector *x = (const HVX_Vector *)r[k], *y = (const HVX_Vector *)r[k + 1u]; const HVX_VectorPair a = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(x[0])), b = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(x[1])), c = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(y[0])), d = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(y[1]));
        #pragma unroll
        for (uint32_t h = 0; h < 4u; h++) { const HVX_Vector *w = q + 4u * h;
            s[4u * k + h] = P(P(M(Q6_V_lo_W(a), w[0]), M(Q6_V_hi_W(a), w[1])), P(M(Q6_V_lo_W(b), w[2]), M(Q6_V_hi_W(b), w[3])));
            s[4u * k + 4u + h] = P(P(M(Q6_V_lo_W(c), w[0]), M(Q6_V_hi_W(c), w[1])), P(M(Q6_V_lo_W(d), w[2]), M(Q6_V_hi_W(d), w[3]))); } }
    #pragma unroll
    for (uint32_t i = 0; i < 8u; i++) s[i] = half(s[2u * i], s[2u * i + 1u]);
    #pragma unroll
    for (uint32_t i = 0; i < 4u; i++) s[i] = half(s[2u * i], s[2u * i + 1u]);
    s[0] = half(half(s[0], s[1]), half(s[2], s[3])); s[0] = half(s[0], s[0]); /* words 0 to 15: rows by heads */
    const float f = 0.088388347648f; int32_t fb; memcpy(&fb, &f, 4); HVX_Vector t = M(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_equals_Vqf32(s[0]), Q6_V_vzero()), Q6_V_vsplat_R(fb)); t = half(t, t); t = half(t, t);
    HVX_Vector o; o = Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(t), Q6_V_vsplat_R(0x7FFFFFFF)); memcpy(to, &o, 16); /* never -0; finite, since keys and queries are */
}
INL int32_t bits(float f) { int32_t b; memcpy(&b, &f, 4); return b; }
/* the score of rank want among n: the smallest with fewer than want above it; *ties: how many of its equals belong to the best */
static int32_t rank_bits(const HVX_Vector *v, uint32_t n, uint32_t want, uint32_t *ties) {
    int32_t a = 0, b = 0x7F800000; while (a < b) { const int32_t c = a + (b - a) / 2; if (count_gt(v, n, c) < want) b = c; else a = c + 1; }
    *ties = want - count_gt(v, n, b); return b;
}
uint32_t sc3_qsa8_rank(const float *x, uint32_t n, uint32_t want, uint32_t *ties) { return (uint32_t)rank_bits((const HVX_Vector *)x, n, want, ties); }
#define ROW(i) (rows + (size_t)((i) < had ? map[i] : (i) - had + base) * 128u)
#define X_OF(near) ((near) + SC3_QSA8_NEAR + 32u)       /* exact scores */
#define TODO(near) ((near) + 2u * (SC3_QSA8_NEAR + 32u)) /* the candidates they belong to */
int sc3_qsa8_list(const float *scores, uint32_t np, uint32_t *near, struct sc3_qsa8_choice *ch) {
    const HVX_Vector *v = (const HVX_Vector *)scores; HVX_Vector m = v[0]; memset(ch, 0, sizeof *ch); ch->np = np;
    if (np <= 512u) return -64;
    for (uint32_t i = 1; i < np / 32u; i++) m = Q6_Vw_vmax_VwVw(m, v[i]);
    for (int r = 64; r >= 4; r >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, r)); /* the last, open block may hold more: hi grows below */
    float hi, lo = 0; { const int32_t b = Q6_R_vextract_VR(m, 0); memcpy(&hi, &b, 4); } if (!(hi < 1e30f)) return -55;
    while (count_gt(v, np, bits(hi)) >= 512u) { hi = 2.f * hi + 1.f; if (!(hi < 1e30f)) return -55; }
    while (hi - lo > .02f) { const float mid = .5f * (lo + hi); if (count_gt(v, np, bits(mid)) < 512u) hi = mid; else lo = mid; } /* the 512th best lies between, or at lo or hi */
    const float up = hi + SC3_QSA8_BAND, down = lo - SC3_QSA8_BAND; const int32_t bu = bits(up), bd = down > 0 ? bits(down) : -1;
    const HVX_Vector vu = Q6_V_vsplat_R(bu), vd = Q6_V_vsplat_R(bd); uint32_t n = 0, sure = 0, k = 0, *todo = TODO(near); static const uint32_t one_bit[32] __attribute__((aligned(128))) = { 1u, 1u << 1, 1u << 2, 1u << 3, 1u << 4, 1u << 5, 1u << 6, 1u << 7, 1u << 8, 1u << 9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15, 1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23, 1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31 }; const HVX_Vector bit = *(const HVX_Vector *)one_bit; /* near: those above down, the sure ones marked */
    for (uint32_t p = 0; p < np; p += 32u) { const HVX_Vector s = v[p / 32u]; HVX_VectorPred y = Q6_Q_vcmp_gt_VwVw(s, vd); if (np - p < 32u) y = Q6_Q_and_QQ(y, Q6_Q_vsetq_R((int)((np - p) * 4u)));
        const HVX_VectorPair o = Q6_W_vdeal_VVR(Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(s, vu), bit), Q6_V_vand_QV(y, bit), -4); HVX_Vector w = Q6_V_vor_VV(Q6_V_lo_W(o), Q6_V_hi_W(o)); /* above down in the lower half, above up in the upper */
        for (int r = 32; r >= 4; r >>= 1) w = Q6_V_vor_VV(w, Q6_V_vror_VR(w, r));
        uint32_t c = (uint32_t)Q6_R_vextract_VR(w, 0); if (!c) continue;
        const uint32_t e = (uint32_t)Q6_R_vextract_VR(w, 64) & c; sure += (uint32_t)__builtin_popcount(e);
        do { const uint32_t i = (uint32_t)__builtin_ctz(c), yes = e >> i & 1u; c &= c - 1u; near[n++] = (p + i) | yes << 31; todo[k] = p + i; k += yes ^ 1u; } while (c);
        if (n > SC3_QSA8_NEAR) { ch->all = 1u; return 0; } } /* no room: exact scores for all */
    if (sure > 512u || n < 512u) return -64;
    ch->n = n; ch->sure = sure; ch->k = sure < 512u ? k : 0u; return ch->k < 512u - sure ? -64 : 0;
}
void sc3_qsa8_exact(const struct sc3_qsa8_choice *ch, const uint16_t *rows, const uint32_t *map, uint32_t had, uint32_t base, const float *q, uint32_t *near, uint32_t from, uint32_t to) {
    HVX_Vector qv[16]; float *x = (float *)X_OF(near); const uint32_t *todo = TODO(near); if (to > ch->k) to = ch->k; uint32_t ask = from; if (from >= to) return; memcpy(qv, q, sizeof qv);
    for (uint32_t k = from; k < to; k += 4u) { const uint16_t *r[4]; for (; ask < to && ask < k + 20u; ask++) { const uint8_t *z = (const uint8_t *)ROW(todo[ask]); Q6_dcfetch_A((void *)z); Q6_dcfetch_A((void *)(z + 128)); } /* sixteen rows ahead; a line each, as l2fetches in a row replace one another */
        for (uint32_t i = 0; i < 4u; i++) r[i] = ROW(todo[k + i < to ? k + i : k]);
        exact4(r, qv, x + k); } /* there is room for three more */
}
void sc3_qsa8_exact_rows(const uint16_t *rows, uint32_t n, const float *q, float *x) {
    HVX_Vector qv[16]; memcpy(qv, q, sizeof qv); for (uint32_t k = 0; k < n; k += 4u) { const uint16_t *r[4]; for (uint32_t i = 0; i < 4u; i++) r[i] = rows + (size_t)(k + i < n ? k + i : k) * 128u; exact4(r, qv, x + k); } }
int sc3_qsa8_end(const struct sc3_qsa8_choice *ch, float *scores, const uint16_t *rows, const uint32_t *map, uint32_t had, uint32_t base, const float *q, const uint32_t *near, uint32_t *at, uint32_t *exact) {
    const HVX_Vector *v = (const HVX_Vector *)scores; const uint32_t np = ch->np, want = 512u - ch->sure; uint32_t g = 0, ties = 0, k = 0; *exact = ch->k;
    if (ch->all) { HVX_Vector qv[16]; memcpy(qv, q, sizeof qv);
        for (uint32_t i = 0; i < np; i += 4u) { const uint16_t *r[4]; float x[4]; for (uint32_t k = 0; k < 4u; k++) { r[k] = ROW(i + k < np ? i + k : i); if (i + k + 16u < np) L2F(ROW(i + k + 16u), 2u); }
            exact4(r, qv, x); memcpy(scores + i, x, (np - i < 4u ? np - i : 4u) * 4u); }
        const int32_t b = rank_bits(v, np, 512u, &ties); *exact = np;
        for (uint32_t i = 0; i < np; i++) { const int32_t c = bits(scores[i]); if (c < b || (c == b && !ties)) continue; if (c == b) ties--; if (g == 512u) return -64; at[g++] = i; }
        return g == 512u ? 512 : -64; }
    /* those near the limit by exact score: the best 512 - sure of them */
    const float *x = (const float *)X_OF(near); const int32_t b = want ? rank_bits((const HVX_Vector *)x, ch->k, want, &ties) : 0;
    for (uint32_t i = 0; i < ch->n; i++) { if (!(near[i] >> 31)) { if (!want) continue; const int32_t c = bits(x[k++]); if (c < b || (c == b && !ties)) continue; if (c == b) ties--; }
        if (g == 512u) return -64; at[g++] = near[i] & 0x7FFFFFFFu; }
    return g == 512u ? 512 : -64;
}
int sc3_qsa8_pick(float *scores, uint32_t np, const uint16_t *rows, const uint32_t *map, uint32_t had, uint32_t base, const float *q, uint32_t *near, uint32_t *at, uint32_t *exact) {
    struct sc3_qsa8_choice c; *exact = 0; if (np <= 512u) { for (uint32_t g = 0; g < np; g++) at[g] = g; return (int)np; }
    const int rc = sc3_qsa8_list(scores, np, near, &c); if (rc) return rc;
    sc3_qsa8_exact(&c, rows, map, had, base, q, near, 0u, c.k); return sc3_qsa8_end(&c, scores, rows, map, had, base, q, near, at, exact);
}
