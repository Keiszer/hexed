/* See sc3_pp_fa.h. */
#ifndef SC3_LOOP_SHIFT /* with SC3_ALIGN128 every function begins on a 128-byte line; 32 bytes of nop then keep the ends of these functions' long loops off such lines (sim-test/loop-starts.py --128) */
#ifdef SC3_ALIGN128
#define SC3_LOOP_SHIFT __asm__ __volatile__(".rept 8\n{ nop }\n.endr");
#else
#define SC3_LOOP_SHIFT
#endif
#endif
#include <string.h>
#include "sc3_pp_fa.h"
#include "sc3_pp_dma.h"
#define TILE 2048u
#ifdef SC3_PP_PROF
static inline uint64_t prof_now(void) { uint64_t t; asm volatile("%0 = c31:30" : "=r"(t)); return t; }
#define PROF_STEP(o, tid, s) ((o)->th[tid].step = (s))
#define PROF_ROWS(o, tid, ...) do { const uint64_t t0_ = prof_now(); __VA_ARGS__; (o)->th[tid].dma += prof_now() - t0_; } while (0)
#else
#define PROF_STEP(o, tid, s) ((void)0)
#define PROF_ROWS(o, tid, ...) do { __VA_ARGS__; } while (0)
#endif
#ifdef SC3_PPA_CTL
static inline uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
#include "ctl_fa.h" /* sim-test/ppfa: the order of the steps, without the data */
#else
#include "sc3_qwen4_fa.h"
#include "sc3_pp_hvx.h"
#include "sc3_pp_gate.h"
#include "sc3_pp_hmx.h"
#ifdef SC3_PXF
#include "sc3_pp_small.h"
#endif
#define SYNC() asm volatile("syncht" ::: "memory")
#define UNIT(o, u) ((o)->vtcm + SC3_PPA_UNIT + (size_t)((u) % SC3_PPA_RING) * SC3_PPA_UNIT_B)
/* ---- shares ---- */
/* 256 halves -> times w and the factor from their energy, the first 64 turned by the position, as 8 vectors of floats */
INL HVX_Vector energy(const __fp16 *x) { HVX_Vector sq[8]; /* the squares of 256 halves in 32 sums; in the DSP's own format, and no chain of eight sums */
    #pragma unroll
    for (uint32_t i = 0; i < 4u; i++) { const HVX_VectorPair p = HMUL(((const HVX_Vector *)x)[i], ((const HVX_Vector *)x)[i]); sq[2u * i] = Q6_V_lo_W(p); sq[2u * i + 1u] = Q6_V_hi_W(p); }
    return SF(QADD(QADD(QADD(sq[0], sq[1]), QADD(sq[2], sq[3])), QADD(QADD(sq[4], sq[5]), QADD(sq[6], sq[7])))); }
INL void norm_rope(const __fp16 *x, const float *w, const float *rope, int32_t factor, HVX_Vector *y) {
    #pragma unroll
    for (uint32_t i = 0; i < 4u; i++) { const HVX_VectorPair p = wide(((const HVX_Vector *)x)[i]); y[2u * i] = Q6_V_lo_W(p); y[2u * i + 1u] = Q6_V_hi_W(p); }
    const HVX_Vector f = QF(Q6_V_vsplat_R(factor)), c = ((const HVX_UVector *)rope)[0], s = ((const HVX_UVector *)rope)[1];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; i++) y[i] = SF(QMUL(Q6_Vqf32_vmpy_VsfVsf(y[i], ((const HVX_UVector *)w)[i]), f));
    const HVX_Vector a = y[0], d = y[1]; y[0] = SF(QSUB(Q6_Vqf32_vmpy_VsfVsf(a, c), Q6_Vqf32_vmpy_VsfVsf(d, s))); y[1] = SF(QADD(Q6_Vqf32_vmpy_VsfVsf(a, s), Q6_Vqf32_vmpy_VsfVsf(d, c)));
}
/* The norms of all 16 queries and 2 keys of a token together: one at a time, each sum had to leave the vector unit for a scalar root and division, which took most of this step */
static int norm_token(const struct sc3_ppa *o, uint32_t t, uint32_t tid) {
    HVX_Vector y[8], *restrict kv = (HVX_Vector *)(o->near + tid * SC3_PPA_NEAR_B); /* not on the stack: it is small */ const __fp16 *q = o->qg + (size_t)t * 8192u, *k = o->k + (size_t)t * 512u; HVX_Vector *d = (HVX_Vector *)(o->qn + (size_t)t * o->qs); const float *rope = o->rope + (size_t)t * 64u;
    const uint32_t nq = o->only_kv ? 0u : 16u; /* without queries their places count as zeros */
    if (nq) l2f(q, 512u, 1024u, 16u); l2f(k, 512u, 512u, 2u);
    for (uint32_t h = 0; h < 16u; h++) kv[h] = nq ? energy(q + h * 512u) : Q6_V_vzero();
    kv[16] = energy(k); kv[17] = energy(k + 256u); for (uint32_t h = 18u; h < 32u; h++) kv[h] = Q6_V_vzero();
    const HVX_Vector ss = sums(kv, 32u), top = Q6_V_vsplat_R(0x7F800000);
    HVX_Vector bad = Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(ss, top), top), Q6_Vb_vsplat_R(1)); for (int z = 64; z >= 4; z >>= 1) bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, z)); if (Q6_R_vextract_VR(bad, 0)) return -55;
    int32_t f[32] __attribute__((aligned(128))); *(HVX_Vector *)f = MUL(rsqrt(ADD(MUL(ss, fl(1.0f / 256.0f)), fl(o->eps))), Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), fl(o->scale), fl(1.0f))); /* lanes 0 to 15: the queries, with their scale */
    for (uint32_t h = 0; h < nq; h++, q += 512, d += o->qh / 64u) { norm_rope(q, o->q_norm, rope, f[h], y); for (uint32_t i = 0; i < 4u; i++) d[i] = pack(y[2u * i], y[2u * i + 1u]); }
    for (uint32_t h = 0; h < 2u; h++) { norm_rope(k + h * 256u, o->k_norm, rope, f[16u + h], kv);
        for (uint32_t i = 0; i < 4u; i++) { const HVX_VectorPair p = wide(((const HVX_Vector *)(o->v + (size_t)t * 512u + h * 256u))[i]); kv[8u + 2u * i] = Q6_V_lo_W(p); kv[9u + 2u * i] = Q6_V_hi_W(p); }
        sc3_fa_kv_append((const float *)kv - h * 256u, (const float *)(kv + 8) - h * 256u, o->k_cache, o->v_cache, o->pos + t, o->seq_max, h, o->kinds); }
    return 1;
}
/* a cached row: 256 bytes and 8 scales -> 4 vectors of halves */
INL uint8_t *head_at(const struct sc3_ppa *o, uint32_t kv, uint32_t value) { return (value ? o->v_cache : o->k_cache) + kv * (size_t)sc3_kv_plane(value ? SC3_KV_V(o->kinds) : SC3_KV_K(o->kinds), o->seq_max); }
/* row p of a head as 256 bytes and 8 scales; own: 1,152 bytes for the group it belongs to, where every fourth row brings the next one */
INL const uint8_t *row_at(uint32_t type, const uint8_t *head, uint32_t p, uint8_t *own) { if (type == SC3_KV_Q8) return head + (size_t)p * 288u; if (p % 4u == 0u) sc3_kv_full(type, head + (size_t)(p / 4u) * sc3_kv_group(type), own, 1u); return own + p % 4u * 288u; }
INL void row_hf(const uint8_t *r, HVX_Vector *d) {
    float sc[8]; memcpy(sc, r + 256u, 32);
    for (uint32_t i = 0; i < 2u; i++) {
        const HVX_VectorPair h = Q6_Wh_vunpack_Vb(((const HVX_UVector *)r)[i]);
        for (uint32_t k = 0; k < 2u; k++) { const HVX_VectorPair w = Q6_Ww_vunpack_Vh(k ? Q6_V_hi_W(h) : Q6_V_lo_W(h)); const uint32_t j = 4u * i + 2u * k;
            d[2u * i + k] = pack(MUL(Q6_Vsf_equals_Vw(Q6_V_lo_W(w)), fl(sc[j])), MUL(Q6_Vsf_equals_Vw(Q6_V_hi_W(w)), fl(sc[j + 1u]))); }
    }
}
static void tile_block(const struct sc3_ppa *o, uint32_t kv, uint32_t b) { SC3_LOOP_SHIFT /* 32 positions of one head */
    const uint8_t *const kh = head_at(o, kv, 0u), *const vh = head_at(o, kv, 1u); const uint32_t n = o->pos + o->M, kt = SC3_KV_K(o->kinds), vt = SC3_KV_V(o->kinds), kg = sc3_kv_group(kt), vg = sc3_kv_group(vt); HVX_Vector r[4]; uint8_t own[SC3_KV_FULL] __attribute__((aligned(128)));
    HVX_Vector *k = (HVX_Vector *)(o->vtcm + SC3_PPA_KT + kv * SC3_PPA_KV_B + (size_t)b * 8u * TILE); uint8_t *v = o->vtcm + SC3_PPA_VT + kv * SC3_PPA_KV_B + (size_t)b * TILE;
    l2f(kh + (size_t)b * 8u * kg, 128u, 128u, kg / 16u); l2f(vh + (size_t)b * 8u * vg, 128u, 128u, vg / 16u);
    for (uint32_t i = 0; i < 32u; i++) { const uint32_t p = b * 32u + i; if (p < n) row_hf(row_at(kt, kh, p, own), r); else r[0] = r[1] = r[2] = r[3] = Q6_V_vzero(); for (uint32_t j = 0; j < 4u; j++) k[32u * j + i] = r[j]; }
    for (uint32_t j = 0; j < 4u; j++) flip32(k + 32u * j); /* words of two dimensions a position -> positions a pair of dimensions */
    for (uint32_t i = 0; i < 32u; i += 2u) { HVX_Vector s[4]; const uint32_t p = b * 32u + i;
        if (p < n) row_hf(row_at(vt, vh, p, own), r); else r[0] = r[1] = r[2] = r[3] = Q6_V_vzero();
        if (p + 1u < n) row_hf(row_at(vt, vh, p + 1u, own), s); else s[0] = s[1] = s[2] = s[3] = Q6_V_vzero();
        for (uint32_t j = 0; j < 4u; j++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(s[j], r[j], -2); *(HVX_Vector *)(v + (size_t)(2u * j) * 64u * TILE + i * 64u) = Q6_V_lo_W(w); *(HVX_Vector *)(v + (size_t)(2u * j + 1u) * 64u * TILE + i * 64u) = Q6_V_hi_W(w); } }
}
static void bias(const struct sc3_ppa *o) { *(HVX_Vector *)(o->vtcm + SC3_PPA_BIAS) = Q6_V_vsplat_R(0x3C00); *(HVX_Vector *)(o->vtcm + SC3_PPA_BIAS + 128u) = Q6_V_vzero(); gate_table(o->vtcm + SC3_PPA_GATE); }
/* a unit: 32 tokens from 32 (u / 16) on, head u % 16 */
INL uint32_t seen(const struct sc3_ppa *o, uint32_t u) { return (o->pos + le(o->M, u / 16u * 32u + 32u) + 31u) / 32u; } /* position tiles its last token sees */
static void unit_in(const struct sc3_ppa *o, uint32_t u) {
    HVX_Vector *t = (HVX_Vector *)UNIT(o, u); const uint32_t t0 = u / 16u * 32u, h = u % 16u; const HVX_Vector z = Q6_V_vzero();
    for (uint32_t r = 0; r < 32u; r += 2u) { const uint32_t i = t0 + r; const HVX_Vector *a = i < o->M ? (const HVX_Vector *)(o->qn + (size_t)i * o->qs + h * o->qh) : 0, *b = i + 1u < o->M ? (const HVX_Vector *)(o->qn + (size_t)(i + 1u) * o->qs + h * o->qh) : 0;
        for (uint32_t j = 0; j < 4u; j++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(b ? b[j] : z, a ? a[j] : z, -2); t[32u * j + r / 2u] = Q6_V_lo_W(w); t[32u * j + 16u + r / 2u] = Q6_V_hi_W(w); } }
}
static void unit_scores(const struct sc3_ppa *o, uint32_t u) { hmx_mul(UNIT(o, u) + SC3_PPA_S, UNIT(o, u), o->vtcm + SC3_PPA_KT + u % 16u / 8u * SC3_PPA_KV_B, o->vtcm + SC3_PPA_BIAS, 1u, seen(o, u), 8u); }
static void unit_sums(const struct sc3_ppa *o, uint32_t u) { for (uint32_t d = 0; d < 8u; d++) hmx_mul(UNIT(o, u) + SC3_PPA_O + d * TILE, UNIT(o, u) + SC3_PPA_S, o->vtcm + SC3_PPA_VT + u % 16u / 8u * SC3_PPA_KV_B + (size_t)d * 64u * TILE, o->vtcm + SC3_PPA_BIAS, 1u, 1u, seen(o, u)); }
/* exp(v - top) of 64 halves as halves, top >= v: 2^-y with y = 1.4427 (top - v) in steps of 2^-10, a cubic for its fraction (within 1.4e-4) and its whole part taken
 * from the exponent; below 2^-14 subnormal numbers, 0 from 2^-24 on. All in 16 bits: scores are halves, which at 16 are already 0.016 apart.
 * The difference goes back to a half before the product: a qf16 difference of close scores is not normalized, and its product would be off by up to 1%. */
INL HVX_Vector expn(HVX_Vector v, HVX_Vector top) {
#define H(x) Q6_Vh_vsplat_R(x)
    const HVX_Vector y = Q6_Vh_vcvt_Vhf(Q6_Vh_vadd_VhVh(Q6_Vh_vmin_VhVh(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(top, v)), H(0x3DC5))), H(0x4E00)), H(0x2800))); /* at most 24, times 1024 */
    const HVX_Vector f = Q6_Vh_vasl_VhR(y, 6), c = Q6_Vh_vsub_VhVh(H(15126), Q6_Vuh_vmpy_VuhVuh_rs16(f, H(2588))), b = Q6_Vh_vsub_VhVh(H((int16_t)45305), Q6_Vuh_vmpy_VuhVuh_rs16(f, c)), p = Q6_Vh_vsub_VhVh(H((int16_t)65531), Q6_Vuh_vmpy_VuhVuh_rs16(f, b)); /* 2^-f, times 65536 */
    const HVX_Vector big = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(H(13 << 10), Q6_V_vand_VV(y, H(0x7C00))), Q6_Vuh_vlsr_VuhR(p, 5));
    const HVX_Vector small = Q6_Vh_vlsr_VhVh(p, Q6_Vh_vsub_VhVh(Q6_Vuh_vlsr_VuhR(y, 10), H(8))); /* y = 24: a shift by 16 counts as -16 and leaves 0 */
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(H(14 * 1024), y), big, small);
#undef H
}
/* Scores of two tokens -> weights that sum to at most 32, so that nothing small is lost and no sum overflows; the rest of the division is
 * left in fac. Words of a vector are positions, their halves the two tokens; the nt vectors lie 16 apart. b0, b1: the positions the tokens see, a bit each; two = 0: only the first token. */
static int soft(HVX_Vector *v, uint32_t nt, const uint32_t *b0, const uint32_t *b1, uint32_t two, float *fac) {
    static const uint16_t bit_[64] __attribute__((aligned(128))) = {
#define B4(k) 1u << (k), 1u << (k), 2u << (k), 2u << (k), 4u << (k), 4u << (k), 8u << (k), 8u << (k)
        B4(0), B4(4), B4(8), B4(12), B4(0), B4(4), B4(8), B4(12) };
    const HVX_Vector bit = *(const HVX_Vector *)bit_, none = Q6_Vh_vsplat_R(0xF400), z = Q6_V_vzero(), one = Q6_Vh_vsplat_R(0x3C00); const HVX_VectorPred low = Q6_Q_vsetq_R(64); const uint32_t both = two ? ~0u : 0u; HVX_Vector top = none; /* none: -16384 */
    for (uint32_t t = 0; t < nt; t++) { const uint32_t a = b0[t], b = b1[t] & both; const HVX_Vector m = Q6_V_vmux_QVV(low, Q6_V_vsplat_R((int32_t)((a & 0xFFFFu) | b << 16)), Q6_V_vsplat_R((int32_t)(a >> 16 | (b & 0xFFFF0000u))));
        const HVX_Vector x = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuhVuh(Q6_V_vand_VV(m, bit), z), v[16u * t], none); v[16u * t] = x; top = Q6_Vhf_vfmax_VhfVhf(top, x); }
    for (int r = 64; r >= 4; r >>= 1) top = Q6_Vhf_vfmax_VhfVhf(top, Q6_V_vror_VR(top, r));
    const uint32_t tb = (uint32_t)Q6_R_vextract_VR(top, 0); if ((tb & 0x7C00u) == 0x7C00u || (tb >> 16 & 0x7C00u) == 0x7C00u) return -55;
    top = Q6_V_vsplat_R((int32_t)(two ? tb : (tb & 0xFFFFu) | 0x74000000u)); HVX_Vector s0 = z, s1 = z; /* no second token: 16384 above none, all weights 0 */
    for (uint32_t t = 0; t < nt; t++) { const HVX_Vector w = expn(v[16u * t], top); const HVX_VectorPair s = HMUL(w, one); v[16u * t] = w; s0 = ADD(s0, SF(Q6_V_lo_W(s))); s1 = ADD(s1, SF(Q6_V_hi_W(s))); } /* not in qf32: the compiler takes such a sum over a loop for IEEE in places */
    uint32_t down = 0;
    for (uint32_t k = 0; k <= (two != 0u); k++) { const float s = vsum(k ? s1 : s0); uint32_t e = 0; while (e < 7u && s > (float)(32u << e)) e++; fac[k] = (float)(1u << e) / s; down |= (0x3C00u - (e << 10)) << (16u * k); }
    if (down != (two ? 0x3C003C00u : 0x3C00u)) { const HVX_Vector f = Q6_V_vsplat_R((int32_t)down); for (uint32_t t = 0; t < nt; t++) v[16u * t] = Q6_Vhf_vmpy_VhfVhf(v[16u * t], f); }
    return 1;
}
INL uint32_t upto(uint32_t n, uint32_t t) { return n <= 32u * t ? 0u : n >= 32u * t + 32u ? ~0u : (1u << (n - 32u * t)) - 1u; } /* the first n positions */
static int unit_soft(const struct sc3_ppa *o, uint32_t u, uint32_t q) {
    const uint32_t i = u / 16u * 32u + 2u * q, nt = seen(o, u); HVX_Vector *v = (HVX_Vector *)(UNIT(o, u) + SC3_PPA_S) + q; uint32_t b0[SC3_PPA_POS / 32u], b1[SC3_PPA_POS / 32u];
    if (i >= o->M) return 1; /* its scores are 0 */
    const uint32_t two = i + 1u < o->M, n0 = o->pos + i + 1u; for (uint32_t t = 0; t < nt; t++) { b0[t] = upto(n0, t); b1[t] = upto(n0 + 1u, t); }
    return soft(v, nt, b0, b1, two, (float *)(o->vtcm + SC3_PPA_FAC) + (size_t)(u % SC3_PPA_RING) * 32u + 2u * q);
}
/* row r of the sums at t, times f and the sigmoid of the gate g; gt: the table */
INL void gated_row(const HVX_Vector *t, uint32_t r, const HVX_Vector *g, float fac, const HVX_Vector *gt, HVX_Vector *d) {
    const HVX_Vector f = QF(fl(fac)), t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), gt[2]);
    for (uint32_t j = 0; j < 4u; j += 2u) { HVX_Vector s[2]; gate_two(s, g + j, gt, t2);
        for (uint32_t k = 0; k < 2u; k++) { const HVX_VectorPair w = Q6_W_vdeal_VVR(t[32u * (j + k) + 16u + r / 2u], t[32u * (j + k) + r / 2u], -2), p = HMUL(r & 1u ? Q6_V_hi_W(w) : Q6_V_lo_W(w), s[k]); d[j + k] = HF(QMUL(Q6_V_hi_W(p), f), QMUL(Q6_V_lo_W(p), f)); } }
}
static void unit_out(const struct sc3_ppa *o, uint32_t u) {
    const HVX_Vector *t = (const HVX_Vector *)(UNIT(o, u) + SC3_PPA_O); const uint32_t t0 = u / 16u * 32u, h = u % 16u; const float *fac = (const float *)(o->vtcm + SC3_PPA_FAC) + (size_t)(u % SC3_PPA_RING) * 32u;
    for (uint32_t r = 0; r < 32u && t0 + r < o->M; r++) gated_row(t, r, (const HVX_Vector *)(o->qg + (size_t)(t0 + r) * 8192u + h * 512u + 256u), fac[r], (const HVX_Vector *)(o->vtcm + SC3_PPA_GATE), (HVX_Vector *)(o->gated + (size_t)(t0 + r) * 4096u + h * 256u));
}
#ifdef SC3_PXF
#define FEW(o) ((o)->M <= SC3_PXF_M && FEW_ON(SC3_FEW_ATT))
#endif
static int matrix(struct sc3_ppa *o, uint32_t i, const __fp16 *x, uint32_t K, __fp16 *y, uint32_t R, uint32_t check) {
    struct sc3_ppx *m = &o->mat; m->vtcm = o->vtcm; m->M = o->M; m->K = m->xs = K; m->R = m->ys = R; m->mode = o->mode[i]; m->check = check; m->w = o->w[i]; m->x = x; m->y = y;
#ifdef SC3_PXF /* up to 8 tokens: every thread takes strips of its own (sc3_pp_mat_few.h), if the matrix's format allows it. Then the inputs come by DMA: from_memory */
    const int rc = sc3_ppx_reset(m, o->vtcm_size); o->few_on = 0u; if (rc || !FEW(o)) return rc;
    m->dma = 1u; o->few_on = !sc3_pxf_reset(&o->few, m, o->vtcm_size); m->dma = o->few_on; return 0;
#else
    return sc3_ppx_reset(m, o->vtcm_size);
#endif
}
#endif
#if defined SC3_PXF && !defined SC3_PPA_CTL
#define MAT_POLL(o, r, tid) ((o)->few_on ? sc3_pxf_poll(&(o)->few, r, tid) : sc3_ppx_poll(&(o)->mat, r, tid))
/* n bytes at p were written through the cache, and the next matrix loads them by DMA */
static void from_memory(const struct sc3_ppa *o, const void *p, size_t n) { if (FEW(o)) qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)p, (qurt_size_t)n, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); }
#else
#define MAT_POLL(o, r, tid) sc3_ppx_poll(&(o)->mat, r, tid)
#define from_memory(o, p, n) ((void)0)
#endif
/* ---- order ---- */
static inline uint32_t get(struct sc3_ppa_at *a) { return atomic_load_explicit(&a->v, memory_order_acquire); }
static inline void put(struct sc3_ppa_at *a, uint32_t v) { SYNC(); atomic_store_explicit(&a->v, v, memory_order_release); }
static inline uint32_t take(struct sc3_ppa *o) { return atomic_fetch_add_explicit(&o->next.v, 1u, memory_order_relaxed); }
static int prepare(struct sc3_ppa *o, uint32_t p) {
    switch (p) {
    case SC3_PPA_Q: return matrix(o, 0u, o->x, 2048u, o->qg, 8192u, 1u);
    case SC3_PPA_K: return matrix(o, 1u, o->x, 2048u, o->k, 512u, o->only_kv); /* the first matrix checks the inputs */
    case SC3_PPA_V: return matrix(o, 2u, o->x, 2048u, o->v, 512u, 0u);
    case SC3_PPA_OUT: return matrix(o, 3u, o->gated, 4096u, o->y, 2048u, 0u); /* then from_memory(o, o->gated) */
    default: return 0; }
}
int sc3_ppa_reset(struct sc3_ppa *o) {
#ifdef SC3_QWEN4_QSA_BLOCKS
    const uint32_t most = o->list || o->only_kv ? SC3_PPA_POOLS * 4u : SC3_PPA_POS; o->kind = o->bt = o->kv = 0u;
    if (o->list && o->only_kv) return -77;
    if (o->list && (o->M > 16384u || (uintptr_t)o->list & 127u)) return -77;
#ifdef SC3_PP_INT
    { float a = 0.0f, b = 0.0f; for (uint32_t i = 0; i < 256u; i++) { const float x = __builtin_fabsf(o->q_norm[i]), z = __builtin_fabsf(o->k_norm[i]); if (x > a) a = x; if (z > b) b = z; } /* a normalized query is at most 16 a scale long, a key 16 b */
      o->ints = o->list && 16.0f * a * o->scale < 2.1f && 256.0f * a * b * o->scale < 85.0f; }
#endif
#else
    const uint32_t most = SC3_PPA_POS;
#endif
    if (!o->M || o->M > most || o->pos > most - o->M || o->pos + o->M > o->seq_max || o->seq_max % 16u || o->vtcm_size < SC3_PPA_VTCM || (((uintptr_t)o->x | (uintptr_t)o->y | (uintptr_t)o->work | (uintptr_t)o->vtcm | (uintptr_t)o->k_cache | (uintptr_t)o->v_cache | (uintptr_t)o->near) & 127u) || !o->near) return -77;
    __fp16 *w = (__fp16 *)o->work; const size_t M = o->M; o->qg = w; w += M * 8192u; o->k = w; w += M * 512u; o->v = w; w += M * 512u; if (o->lean) { o->qn = o->qg; o->qs = 8192u; o->qh = 512u; } /* a head's query and gate lie side by side */ else { o->qn = w; w += M * 4096u; o->qs = 4096u; o->qh = 256u; } o->gated = w;
    o->blocks = (o->M + 31u) / 32u; o->units = o->blocks * SC3_PPA_HEADS;
    if (o->only_kv ? prepare(o, SC3_PPA_V) || prepare(o, SC3_PPA_K) : prepare(o, SC3_PPA_K) || prepare(o, SC3_PPA_V) || prepare(o, SC3_PPA_OUT) || prepare(o, SC3_PPA_Q)) return -77; /* refused before the cache changes; the first phase's last */
    from_memory(o, o->x, M * 4096u); /* of Q, K and V */
    atomic_store(&o->err, 0); struct sc3_ppa_at *a[5] = { &o->phase, &o->here, &o->next, &o->scored, &o->summed }; for (uint32_t i = 0; i < 5u; i++) atomic_store(&a[i]->v, 0u);
    for (uint32_t i = 0; i < SC3_PPA_RING; i++) { atomic_store(&o->in[i].v, 0u); atomic_store(&o->soft[i].v, 0u); atomic_store(&o->out[i].v, 0u); }
    memset(o->th, 0, sizeof o->th);
    if (o->only_kv) { atomic_store(&o->phase.v, (uint32_t)SC3_PPA_K); for (uint32_t t = 0; t <= SC3_PPA_HVX; t++) o->th[t].phase = SC3_PPA_K; }
    return 0;
}
void sc3_ppa_fail(struct sc3_ppa *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
static int attend(struct sc3_ppa *o, uint32_t tid) {
    uint32_t *have = &o->th[tid].have, *q = &o->th[tid].q; const uint32_t U = o->units, L = SC3_PPA_LAG;
    if (tid == SC3_PPA_HVX) { /* have: the scores of step q are done */
        const uint32_t j = *q;
        if (!*have) { if (j < U) { if (get(&o->in[j % SC3_PPA_RING]) != j + 1u) return 0; unit_scores(o, j); put(&o->scored, j + 1u); } *have = 1u; return 1; }
        if (j >= L) { const uint32_t a = j - L; if (get(&o->soft[a % SC3_PPA_RING]) != 16u) return 0; unit_sums(o, a); atomic_store_explicit(&o->soft[a % SC3_PPA_RING].v, 0u, memory_order_relaxed); put(&o->summed, a + 1u); }
        *have = 0u; *q = j + 1u; if (*q == U + L) { *q = 0u; return 2; } return 1;
    }
    if (!*have) { *q = take(o); *have = 1u; }
    const uint32_t u = *q / SC3_PPA_TASKS, k = *q % SC3_PPA_TASKS; int rc;
    if (u >= U + 2u * L) { *have = 0u; return 2; }
    if (k == 0u) { if (u < U) { if (u >= SC3_PPA_RING && get(&o->out[u % SC3_PPA_RING]) != u - SC3_PPA_RING + 1u) return 0; unit_in(o, u); put(&o->in[u % SC3_PPA_RING], u + 1u); } }
    else if (k <= 16u) { if (u >= L && u - L < U) { const uint32_t a = u - L; if (get(&o->scored) <= a) return 0; if ((rc = unit_soft(o, a, k - 1u)) < 0) return rc; SYNC(); atomic_fetch_add_explicit(&o->soft[a % SC3_PPA_RING].v, 1u, memory_order_release); } }
    else if (u >= 2u * L) { const uint32_t a = u - 2u * L; if (get(&o->summed) <= a) return 0; unit_out(o, a); put(&o->out[a % SC3_PPA_RING], a + 1u); }
    *have = 0u; return 1;
}
static int step(struct sc3_ppa *o, dma_ring *r, uint32_t tid, uint32_t p) { SC3_LOOP_SHIFT
    int rc;
    switch (p) {
    case SC3_PPA_NORM: { if (tid == SC3_PPA_HVX && !o->help) return 2; /* whole groups of 4 positions: other rows share cache lines */
        const uint32_t g = take(o), a = g ? (o->pos / 4u + g) * 4u - o->pos : 0u, e = le(o->M, (o->pos / 4u + g + 1u) * 4u - o->pos); if (a >= o->M) return 2;
        for (uint32_t t = a; t < e; t++) if ((rc = norm_token(o, t, tid)) < 0) return rc;
        return 1; }
    case SC3_PPA_TILES: { if (tid == SC3_PPA_HVX) return 2; const uint32_t nb = (o->pos + o->M + 31u) / 32u, b = take(o); if (b >= 2u * nb) return 2; if (!b) bias(o); tile_block(o, b / nb, b % nb); return 1; }
    case SC3_PPA_ATT: return attend(o, tid);
    default: return MAT_POLL(o, r, tid); }
}
int sc3_ppa_poll(struct sc3_ppa *o, dma_ring *r, uint32_t tid) {
#ifdef SC3_QWEN4_QSA_BLOCKS
    if (o->list) return sc3_ppa_poll_lists(o, r, tid);
#endif
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    uint32_t *p = &o->th[tid].phase, *there = &o->th[tid].there; const uint32_t now = get(&o->phase);
    if (*there) { if (now == *p) return 0; *p = now; *there = 0u; }
    if (*p == SC3_PPA_N) return 2;
    PROF_STEP(o, tid, *p < SC3_PPA_TILES ? *p : *p == SC3_PPA_OUT ? SC3_PPA_P_OUT : *p + 1u);
    rc = step(o, r, tid, *p);
    if (rc < 0) { sc3_ppa_fail(o, rc); return rc; }
    if (rc != 2) return rc;
    *there = 1u; SYNC();
    if (atomic_fetch_add_explicit(&o->here.v, 1u, memory_order_acq_rel) == SC3_PPA_HVX) {
        const uint32_t then = o->only_kv && now == SC3_PPA_NORM ? (uint32_t)SC3_PPA_N : now + 1u;
        if ((rc = prepare(o, then))) { sc3_ppa_fail(o, rc); return rc; }
        if (then == SC3_PPA_OUT) from_memory(o, o->gated, (size_t)o->M * 8192u);
        atomic_store_explicit(&o->next.v, 0u, memory_order_relaxed); atomic_store_explicit(&o->here.v, 0u, memory_order_relaxed); atomic_store_explicit(&o->phase.v, then, memory_order_release);
    }
    return 1;
}
#ifdef SC3_QWEN4_QSA_BLOCKS
/* ---- over lists ---- */
#ifndef SC3_PPA_CTL
struct plan { uint32_t n, words, news, groups, bits; uint16_t group[SC3_PPL_ST_I + 1u], tok[32]; }; /* tok: the block's tokens, by their place in the batch; group g: the new pools group[g] to group[g + 1] - 1, all of one tile */
#define PLAN_HEAD ((uint32_t)(sizeof(struct plan) + 127u) & ~127u)
_Static_assert(PLAN_HEAD <= 640u, "plan"); /* a block of one token: 520 new pools and 256 words of bits must fit into 4,096 bytes with it */
INL struct plan *plan_at(const struct sc3_ppa *o, uint32_t t) { return (struct plan *)(o->y + (size_t)t * 2048u); }
INL uint32_t *plan_news(struct plan *p) { return (uint32_t *)((uint8_t *)p + PLAN_HEAD); }
INL uint32_t *plan_bits(struct plan *p, uint32_t i) { return (uint32_t *)((uint8_t *)p + p->bits) + i * p->words; }
#define PLAN_ZERO 0x80000000u
#define PLAN_SLOT(e) ((e) >> 18 & 2047u)
#define PLAN_POOL(e) ((e) & 0x3FFFFu)
/* how many pools a block may read */
#ifdef SC3_PP_INT
INL uint32_t plan_slots(const struct sc3_ppa *o) { return o->ints ? SC3_PPA_SLOTS_I : SC3_PPA_SLOTS; }
#else
INL uint32_t plan_slots(const struct sc3_ppa *o) { (void)o; return SC3_PPA_SLOTS; }
#endif
/* tokens a segment: for one or two rounds of the seven threads, but not many starts with empty slots */
INL uint32_t plan_seg(const struct sc3_ppa *o) { const uint32_t n = o->blocks > 70u ? SC3_PPL_SEGS : SC3_PPL_SEGS / 2u, b = (o->blocks + n - 1u) / n; return (b < 4u ? 4u : b) * 32u; }
/* The order of a segment's tokens. In text order only 11 tokens fit a block far into a text, as neighbours read different pools; so a block takes, one after the other, the token that adds
 * fewest pools to it, and the next block starts near the last one's pools: 16 tokens a block, a third fewer pools to load and tiles to score (lists of a text at token 73,728). A token's pools
 * are compared by a mark of 1,024 bits, bit q % 1024 for pool q, as good as the whole sets; whether a token fits is still decided by its list. The results do not depend on the order but for
 * rounding. Before every token has a list the order is the text's.
 * The search runs one token ahead, so that the next list is on its way from memory while this one is worked on. A token that does not fit opens the next block.
 * row: [tokens][32 words]; mark: the same as [groups of 32 tokens][32 words][32 tokens]; skip: ORDER_NO for a token that is taken or does not exist, else 0; tmp: a group's room */
struct order { uint32_t n, text, next, *row, *mark, *skip, *tmp; uint32_t u[32] __attribute__((aligned(128))); }; /* u: the marks of the block, or of the last one */
#define ORDER_NO 0x7FFFFFFFu
#define ORDER_G(n) (((n) + 31u) / 32u)
#define ORDER_B(n) (ORDER_G(n) * 8320u + 4096u)
INL void order_open(struct order *r, uint8_t *mem, uint32_t n, uint32_t text) { const uint32_t g = ORDER_G(n); r->n = n; r->text = text; r->next = 0; r->row = (uint32_t *)mem; r->mark = r->row + g * 1024u; r->skip = r->mark + g * 1024u; r->tmp = r->skip + g * 32u; if (text) return;
    memset(r->u, 0xFF, sizeof r->u); for (uint32_t i = 0; i < g * 32u; i++) r->skip[i] = i < n ? 0u : ORDER_NO; } /* the first token: all add nothing, so the lowest */
/* all rows are there: mark from row */
static void order_turn(struct order *r) {
    for (uint32_t g = 0; g < ORDER_G(r->n); g++) { const uint32_t *a = r->row + g * 1024u; uint32_t *m = r->mark + g * 1024u;
#ifdef __hexagon__
        for (uint32_t k = 0; k < 5u; k++) { const HVX_Vector *x = (const HVX_Vector *)(k == 0u ? a : k % 2u ? m : r->tmp); HVX_Vector *y = (HVX_Vector *)(k % 2u ? r->tmp : m); /* five perfect shuffles of 1,024 words turn rows into columns */
            for (uint32_t j = 0; j < 16u; j++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(x[j + 16u], x[j], -4); y[2u * j] = Q6_V_lo_W(w); y[2u * j + 1u] = Q6_V_hi_W(w); } }
#else
        for (uint32_t i = 0; i < 32u && g * 32u + i < r->n; i++) for (uint32_t k = 0; k < 32u; k++) m[k * 32u + i] = a[i * 32u + k];
#endif
    } }
/* the token that adds fewest marks to u, the lowest of equals; not below n if none is left */
static uint32_t order_pick(const struct order *r) {
    if (r->text) return r->next;
#ifdef __hexagon__
    static const uint32_t low[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    const HVX_Vector *m = (const HVX_Vector *)r->mark, *s = (const HVX_Vector *)r->skip, high = Q6_V_vsplat_R((int)0xFFFF0000u), step = Q6_V_vsplat_R(32); HVX_Vector best = Q6_V_vsplat_R((int)ORDER_NO), id = *(const HVX_Vector *)low;
    for (uint32_t g = 0; g < ORDER_G(r->n); g++, m += 32, id = Q6_Vw_vadd_VwVw(id, step)) { if (r->next > g * 32u + 31u) continue; HVX_Vector c = Q6_V_vzero(), d = c;
        #pragma unroll_count(4)
        for (uint32_t k = 0; k < 32u; k += 2u) { c = Q6_Vh_vadd_VhVh(c, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(m[k], Q6_V_vsplat_R((int)~r->u[k])))); d = Q6_Vh_vadd_VhVh(d, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(m[k + 1u], Q6_V_vsplat_R((int)~r->u[k + 1u])))); }
        c = Q6_Vh_vadd_VhVh(c, d); c = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(c, 16), Q6_V_vand_VV(c, high)); /* the two halves' counts, in the upper half */
        best = Q6_Vw_vmin_VwVw(best, Q6_V_vor_VV(Q6_V_vor_VV(c, id), s[g])); } /* at most 1,024 marks: positive numbers */
    for (int z = 64; z >= 4; z >>= 1) best = Q6_Vw_vmin_VwVw(best, Q6_V_vror_VR(best, z));
    return (uint32_t)Q6_R_vextract_VR(best, 0) & 0xFFFFu;
#else
    uint32_t x = ORDER_NO; for (uint32_t i = 0; i < r->n; i++) if (!r->skip[i]) { uint32_t c = 0; for (uint32_t k = 0; k < 32u; k++) c += (uint32_t)__builtin_popcount(r->mark[i / 32u * 1024u + k * 32u + i % 32u] & ~r->u[k]); if ((c << 16 | i) < x) x = c << 16 | i; } return x & 0xFFFFu;
#endif
}
/* token i becomes the block's k-th; again, as the first of the next block, if it does not fit */
INL void order_take(struct order *r, uint32_t i, uint32_t k) { if (r->text) { r->next = i + 1u; return; } r->skip[i] = ORDER_NO; if (i == r->next) while (r->next < r->n && r->skip[r->next]) r->next++;
#ifdef __hexagon__
    HVX_Vector *u = (HVX_Vector *)r->u; const HVX_Vector m = ((const HVX_Vector *)r->row)[i]; *u = k ? Q6_V_vor_VV(*u, m) : m;
#else
    for (uint32_t w = 0; w < 32u; w++) r->u[w] = (k ? r->u[w] : 0u) | r->row[i * 32u + w];
#endif
}
#define EACH(i) const uint32_t v = o->pos + (i) + 1u, np = v / 4u, all = np <= SC3_PPA_ALL, m = all ? np : SC3_PPA_ALL; const uint32_t *l = o->list + (size_t)(i) * 512u /* i: a token of the batch */
#if defined __hexagon__ && SC3_PPA_SLOTS == 1536 && SC3_PPA_ALL == 512
#include "sc3_pp_fa_plan.inc"
#endif
static __attribute__((noinline)) void plan_blocks(const struct sc3_ppa *o, uint32_t k) { /* segment k */
    const uint32_t a = k * plan_seg(o), e = le(o->M, a + plan_seg(o)), np1 = (o->pos + e) / 4u + 1u, NONE = 0xFFFFu, NEW = 0x8000u; const size_t need = SC3_PPA_SLOTS_I * 4u + (size_t)np1 * 2u;
    uint8_t *tab = need <= (size_t)(e - a) * 8192u ? (uint8_t *)o->gated + (size_t)a * 8192u : o->vtcm + (size_t)k * SC3_PPL_TAB_B;
#ifdef PB_POOLS
#ifndef PLAN_OLD
    if (np1 <= PB_POOLS && (size_t)(e - a) * 8192u >= 2u * (np1 / 1024u + 2u) * 128u + SC3_PPA_SLOTS_I * 8u) { plan_sets(o, k, (uint8_t *)o->gated + (size_t)a * 8192u, np1); return; }
#endif
#endif
    uint32_t *pool = (uint32_t *)tab, used[(SC3_PPA_SLOTS_I + 31u) / 32u], was[(SC3_PPA_SLOTS_I + 31u) / 32u], filled = 0; uint16_t *where = (uint16_t *)(tab + SC3_PPA_SLOTS_I * 4u); /* the pool of a slot; the slot of a pool, or NEW + its place among the new ones */
    memset(tab, 0xFF, need); struct order r; const uint32_t text = (o->pos + a + 1u) / 4u <= SC3_PPA_ALL; order_open(&r, (uint8_t *)o->gated + (size_t)a * 8192u + (tab == (uint8_t *)o->gated + (size_t)a * 8192u ? (need + 127u) & ~(size_t)127 : 0u), e - a, text || (tab == (uint8_t *)o->gated + (size_t)a * 8192u ? need + 127u : 0u) + ORDER_B(e - a) > (size_t)(e - a) * 8192u);
    if (!r.text) for (uint32_t i = a; i < e; i++) { EACH(i); (void)all; uint32_t w[32] = { 0 }; for (uint32_t j = 0; j < m; j++) w[l[j] % 1024u / 32u] |= 1u << (l[j] % 32u); if (v % 4u) w[np % 1024u / 32u] |= 1u << (np % 32u); memcpy(r.row + (i - a) * 32u, w, sizeof w); }
    if (!r.text) order_turn(&r);
    uint32_t i0 = order_pick(&r);
    for (uint32_t t = a; t < e;) {
        struct plan *p = plan_at(o, t); uint32_t *news = plan_news(p), n = 0, count = 0, nn = 0, top = 0; memset(used, 0, sizeof used);
        for (; n < 32u && t + n < e; n++) { const uint32_t c0 = count, n0 = nn; order_take(&r, i0, n); const uint32_t i1 = order_pick(&r); EACH(a + i0); memcpy(was, used, sizeof used);
#define SEE(q) do { const uint32_t q_ = (q), s_ = where[q_]; if (s_ < NEW) { const uint32_t b_ = 1u << (s_ % 32u), w_ = used[s_ / 32u]; count += !(w_ & b_); used[s_ / 32u] = w_ | b_; } else if (s_ == NONE) { where[q_] = (uint16_t)(NEW + nn); news[nn++] = q_; count++; } } while (0)
            if (all) for (uint32_t j = 0; j < m; j++) SEE(j); else for (uint32_t j = 0; j < m; j++) SEE(l[j]);
            if (v % 4u) SEE(np);
            if (count > plan_slots(o)) { while (nn > n0) where[news[--nn]] = (uint16_t)NONE; count = c0; memcpy(used, was, sizeof used); break; } /* the first always fits */
            p->tok[n] = (uint16_t)(a + i0); i0 = i1; }
        p->n = n; p->groups = 0;
        for (uint32_t j = 0, s = 0; j < nn; j++, s++) { while (used[s / 32u] >> (s % 32u) & 1u) s++;
            const uint32_t q = news[j], old = pool[s]; if (old != ~0u) where[old] = (uint16_t)NONE;
            pool[s] = q; where[q] = (uint16_t)s; news[j] = s << 18 | q; used[s / 32u] |= 1u << (s % 32u); }
        for (uint32_t w = 0; w < sizeof used / 4u; w++) if (used[w]) top = w * 32u + 32u - (uint32_t)__builtin_clz(used[w]);
        p->words = (top + 7u) / 8u; if (top > filled) { for (uint32_t s = top; s < p->words * 8u; s++) news[nn++] = PLAN_ZERO | s << 18; filled = p->words * 8u; } /* below top every slot had a pool before */
        for (uint32_t j = 0; j < nn; j++) if (!j || PLAN_SLOT(news[j]) / 8u != PLAN_SLOT(news[j - 1u]) / 8u) p->group[p->groups++] = (uint16_t)j;
        p->group[p->groups] = (uint16_t)nn; p->news = nn; p->bits = PLAN_HEAD + ((nn * 4u + 127u) & ~127u); memset(plan_bits(p, 0), 0, (size_t)n * p->words * 4u);
        for (uint32_t i = 0; i < n; i++) { EACH(p->tok[i]); uint32_t *b = plan_bits(p, i);
            for (uint32_t j = 0; j < m; j++) { const uint32_t c = where[all ? j : l[j]]; b[c / 8u] |= 15u << (c % 8u * 4u); }
            if (v % 4u) { const uint32_t c = where[np]; b[c / 8u] |= ((1u << (v % 4u)) - 1u) << (c % 8u * 4u); } }
        t += n;
    }
}
/* for rows in VTCM, where single loads are slow: their scales through vectors too, rounded to half precision (as in a Q8_0 file). at[j]: word j everywhere */
INL void lane_ctl(HVX_Vector *at) { static const uint8_t c_[128] __attribute__((aligned(128))) = {
#define C4(x) x, x, x, x
#define C32(x) C4(x), C4(x + 4), C4(x + 8), C4(x + 12), C4(x + 16), C4(x + 20), C4(x + 24), C4(x + 28)
    C32(0), C32(32), C32(64), C32(96) };
    for (uint32_t j = 0; j < 8u; j++) at[j] = Q6_V_vxor_VV(*(const HVX_Vector *)c_, Q6_V_vsplat_R((int32_t)(j * 0x04040404u))); }
INL HVX_Vector scaled(HVX_Vector h, HVX_Vector sc) { return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(h), sc)); }
INL HVX_Vector at_row(const uint8_t *r, uint32_t b) { return *(const HVX_UVector *)(r + b); }
INL void weave(HVX_Vector *a, uint32_t n, uint32_t log, int size) { /* n (at most 8) vectors, log times: the upper half between the lower one */
    for (uint32_t k = 0; k < log; k++) { HVX_Vector d[8]; for (uint32_t i = 0; i < n / 2u; i++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(a[i + n / 2u], a[i], size); d[2u * i] = Q6_V_lo_W(w); d[2u * i + 1u] = Q6_V_hi_W(w); } for (uint32_t i = 0; i < n; i++) a[i] = d[i]; } }
static inline uint8_t *list_slot(const struct sc3_ppa *o, uint32_t tid, uint32_t s) { return o->vtcm + SC3_PPL_LDS + (size_t)(tid * SC3_PPL_LD + s) * SC3_PPL_LDS_B; }
/* the batch's own rows back to memory: part k of 4, keys and values of two heads */
static void list_flush(const struct sc3_ppa *o, uint32_t k) { const uint32_t gb = sc3_kv_group(k & 1u ? SC3_KV_V(o->kinds) : SC3_KV_K(o->kinds)), a = o->pos / 4u, e = (o->pos + o->M + 3u) / 4u; qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(head_at(o, k >> 1, k & 1u) + (size_t)a * gb), (qurt_size_t)((e - a) * gb), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE); }
/* the rows of group g of the block's new pools on their way to a thread's slot, each pool to its place in the tile: the number of transfers, or -41. Neighbours go in one, and two runs of the same length at rising places too: a transfer costs about the same whatever its size */
static int list_load(const struct sc3_ppa *o, dma_ring *r, uint8_t *slot, uint32_t g, uint32_t value) {
    struct plan *p = plan_at(o, o->bt); const uint32_t *w = plan_news(p), k1 = p->group[g + 1u]; const uint32_t gb = sc3_kv_group(value ? SC3_KV_V(o->kinds) : SC3_KV_K(o->kinds)); const uint8_t *c = head_at(o, o->kv, value); int n = 0; struct dma_chain ch = { 0 };
#define RUN(k, e) do { while (e < k1 && w[e] == w[k] + (e - k) * (1u << 18 | 1u)) e++; } while (0)
    for (uint32_t k = p->group[g], e; k < k1; k = e) { e = k + 1u; if (w[k] & PLAN_ZERO) continue;
        RUN(k, e); const dma_addr_t d = (dma_addr_t)(uintptr_t)(slot + PLAN_SLOT(w[k]) % 8u * 1152u), f = (dma_addr_t)(uintptr_t)(c + (size_t)PLAN_POOL(w[k]) * gb); const uint32_t b = (e - k) * 1152u;
        if (gb != SC3_KV_FULL) { if (!chain_push2d(r, &ch, d, f, gb, gb, 1152u, e - k)) return -41; n++; continue; } /* each to the start of its 1,152 bytes */
        if (e < k1 && !(w[e] & PLAN_ZERO) && PLAN_POOL(w[e]) > PLAN_POOL(w[k]) && PLAN_POOL(w[e]) - PLAN_POOL(w[k]) < (1u << 24) / 1152u) { uint32_t x = e + 1u; RUN(e, x);
            if (x - e == e - k) { if (!chain_push2d(r, &ch, d, f, b, (PLAN_POOL(w[e]) - PLAN_POOL(w[k])) * 1152u, (PLAN_SLOT(w[e]) - PLAN_SLOT(w[k])) * 1152u, 2u)) return -41; n++; e = x; continue; } }
        if (!chain_push2d(r, &ch, d, f, b, b, b, 1u)) return -41;
        n++; }
#undef RUN
    chain_go(&ch); return n;
}
static int list_wait(dma_ring *r, uint32_t n) { while (n--) if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; return 0; }
/* 5 or 4 bits: the pools of group g that have come become whole ones, each in its place */
static void list_full(const struct sc3_ppa *o, uint8_t *slot, uint32_t g, uint32_t value) {
    const uint32_t t = value ? SC3_KV_V(o->kinds) : SC3_KV_K(o->kinds); struct plan *p = plan_at(o, o->bt); const uint32_t *w = plan_news(p); if (t == SC3_KV_Q8) return;
    for (uint32_t x = p->group[g]; x < p->group[g + 1u]; x++) if (!(w[x] & PLAN_ZERO)) { uint8_t *d = slot + PLAN_SLOT(w[x]) % 8u * 1152u; sc3_kv_full(t, d, d, 1u); }
}
/* four vectors of 32 columns of a tile woven twice, scaled, and put to d[0] to d[7]; a tile with other pools keeps those (all = 0) */
INL void key_part(HVX_Vector *d, HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3, HVX_Vector sc, HVX_VectorPred q, uint32_t all) {
    const HVX_VectorPair e = Q6_W_vshuff_VVR(a2, a0, -2), f = Q6_W_vshuff_VVR(a3, a1, -2), g = Q6_W_vshuff_VVR(Q6_V_lo_W(f), Q6_V_lo_W(e), -2), h = Q6_W_vshuff_VVR(Q6_V_hi_W(f), Q6_V_hi_W(e), -2);
    const HVX_VectorPair y0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(g)), y1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(g)), y2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(h)), y3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(h));
#define PUT(i, y) do { const HVX_Vector z_ = scaled(y, sc); d[i] = all ? z_ : Q6_V_vmux_QVV(q, z_, d[i]); } while (0)
    if (all) { PUT(0, Q6_V_lo_W(y0)); PUT(1, Q6_V_hi_W(y0)); PUT(2, Q6_V_lo_W(y1)); PUT(3, Q6_V_hi_W(y1)); PUT(4, Q6_V_lo_W(y2)); PUT(5, Q6_V_hi_W(y2)); PUT(6, Q6_V_lo_W(y3)); PUT(7, Q6_V_hi_W(y3)); }
    else { PUT(0, Q6_V_lo_W(y0)); PUT(1, Q6_V_hi_W(y0)); PUT(2, Q6_V_lo_W(y1)); PUT(3, Q6_V_hi_W(y1)); PUT(4, Q6_V_lo_W(y2)); PUT(5, Q6_V_hi_W(y2)); PUT(6, Q6_V_lo_W(y3)); PUT(7, Q6_V_hi_W(y3)); }
#undef PUT
}
/* the new pools of group g into their tile, from the rows at s. value 0: keys as sc3_pp_fa's tile_block, 1: values. The rows are arranged as bytes, all of a tile together, then become halves on their way into it */
static const uint8_t no_row[384] __attribute__((aligned(128)));
static void list_tile(const struct sc3_ppa *o, uint32_t tid, uint32_t s_, uint32_t g, uint32_t value) { SC3_LOOP_SHIFT
    struct plan *p = plan_at(o, o->bt); const uint32_t *w = plan_news(p) + p->group[g], n = p->group[g + 1u] - p->group[g], tile = PLAN_SLOT(w[0]) / 8u, have = o->pos + o->M; const uint8_t *c = list_slot(o, tid, s_), *row[32];
    uint64_t in[16] __attribute__((aligned(128))) = { 0 };
    for (uint32_t i = 0; i < 32u; i++) row[i] = no_row;
    for (uint32_t x = 0; x < n; x++) { const uint32_t l = PLAN_SLOT(w[x]) % 8u; in[2u * l] = in[2u * l + 1u] = ~0ull; if (!(w[x] & PLAN_ZERO)) for (uint32_t i = 0; i < 4u && PLAN_POOL(w[x]) * 4u + i < have; i++) row[l * 4u + i] = c + (size_t)(l * 4u + i) * 288u; }
    if (!value) { HVX_Vector *k = (HVX_Vector *)(o->vtcm + SC3_PPL_KEY + (size_t)tile * 8u * TILE), b[32], sc[8]; const HVX_VectorPred q = Q6_Q_vand_VR(*(const HVX_Vector *)in, -1); /* the four columns of each new pool */
        for (uint32_t i = 0; i < 16u; i++) b[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(at_row(row[i + 16u], 256u), at_row(row[i], 256u), -4));
        for (uint32_t i = 0; i < 8u; i++) sc[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(b[i + 8u], b[i], -4));
        weave(sc, 8u, 3u, -4); for (uint32_t i = 0; i < 8u; i++) sc[i] = Q6_Vhf_vcvt_VsfVsf(sc[i], sc[i]); /* sc[d / 32]: a word a column */
        for (uint32_t h = 0; h < 2u; h++, k += 64u) {
            for (uint32_t i = 0; i < 4u; i++) { HVX_Vector a[8]; for (uint32_t r = 0; r < 8u; r++) a[r] = at_row(row[4u * r + i], h * 128u); weave(a, 8u, 3u, -2); for (uint32_t r = 0; r < 8u; r++) b[8u * i + r] = a[r]; }
            for (uint32_t m = 0; m < 8u; m++) key_part(k + 8u * m, b[m], b[8u + m], b[16u + m], b[24u + m], sc[4u * h + m / 2u], q, n == 8u); }
        return; }
    uint8_t *v = o->vtcm + SC3_PPL_VAL + (size_t)tile * TILE; HVX_Vector at[8]; lane_ctl(at);
    for (uint32_t x = 0; x < n; x++) { const uint32_t l = PLAN_SLOT(w[x]) % 8u;
        for (uint32_t i = 0; i < 4u; i += 2u) { const uint8_t *r0 = row[l * 4u + i], *r1 = row[l * 4u + i + 1u]; const HVX_Vector sc = Q6_Vhf_vcvt_VsfVsf(at_row(r0, 256u), at_row(r1, 256u)); uint8_t *d = v + (l * 4u + i) * 64u; /* word j: scales j of both rows */
            for (uint32_t h = 0; h < 2u; h++) { const HVX_VectorPair b = Q6_W_vshuff_VVR(at_row(r1, h * 128u), at_row(r0, h * 128u), -1);
                for (uint32_t j = 4u * h, e = j + 4u; j < e; j += 2u) { const HVX_VectorPair y = Q6_Wh_vunpack_Vb(j % 4u ? Q6_V_hi_W(b) : Q6_V_lo_W(b));
                    *(HVX_Vector *)(d + (size_t)j * SC3_PPL_ST_B) = scaled(Q6_V_lo_W(y), Q6_V_vdelta_VV(sc, at[j])); *(HVX_Vector *)(d + (size_t)(j + 1u) * SC3_PPL_ST_B) = scaled(Q6_V_hi_W(y), Q6_V_vdelta_VV(sc, at[j + 1u])); } } } }
}
/* 512 bytes each of rows a to b - 1 of a block on their way to the cache: scattered, so line by line, as an l2fetch replaces the one before it */
INL void near_rows(const __fp16 *x, uint32_t step, const uint16_t *tok, uint32_t a, uint32_t b) { for (; a < b; a++) { const uint8_t *p = (const uint8_t *)(x + (size_t)tok[a] * step); Q6_dcfetch_A((void *)p); Q6_dcfetch_A((void *)(p + 128)); Q6_dcfetch_A((void *)(p + 256)); Q6_dcfetch_A((void *)(p + 384)); } }
/* rows a to b - 1 at once: with one box while the tokens are those of the text in order (1), otherwise line by line, only the first few (0) */
INL uint32_t rows_ahead(const __fp16 *x, uint32_t step, const uint16_t *tok, uint32_t a, uint32_t b, uint32_t few) { if ((uint32_t)tok[b - 1u] - tok[a] == b - 1u - a) { l2f(x + (size_t)tok[a] * step, 512u, step * 2u, b - a); return 1u; } near_rows(x, step, tok, a, le(b, a + few)); return 0u; }
static void list_query(const struct sc3_ppa *o, uint32_t h) { /* as unit_in */
    HVX_Vector *t = (HVX_Vector *)(o->vtcm + SC3_PPL_QT + h * 8u * TILE); const uint32_t n = plan_at(o, o->bt)->n, hh = o->kv * 8u + h; const HVX_Vector z = Q6_V_vzero(); const uint16_t *tok = plan_at(o, o->bt)->tok; const __fp16 *qn = o->qn + hh * o->qh; const uint32_t qs = o->qs; const uint32_t box = rows_ahead(qn, qs, tok, 0u, n, 6u);
    for (uint32_t r = 0; r < 32u; r += 2u) { const HVX_Vector *a = r < n ? (const HVX_Vector *)(qn + (size_t)tok[r] * qs) : 0, *b = r + 1u < n ? (const HVX_Vector *)(qn + (size_t)tok[r + 1u] * qs) : 0; if (!box && r + 6u < n) near_rows(qn, qs, tok, r + 6u, le(n, r + 8u));
        for (uint32_t j = 0; j < 4u; j++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(b ? b[j] : z, a ? a[j] : z, -2); t[32u * j + r / 2u] = Q6_V_lo_W(w); t[32u * j + 16u + r / 2u] = Q6_V_hi_W(w); } }
}
INL uint8_t *list_sc(const struct sc3_ppa *o, uint32_t h) { return o->vtcm + SC3_PPL_SC + (size_t)(h % SC3_PPL_RING) * SC3_PPL_ST_B; }
static int list_soft(const struct sc3_ppa *o, uint32_t h, uint32_t q) {
    struct plan *p = plan_at(o, o->bt); const uint32_t i = 2u * q, nt = p->words; if (i >= p->n) return 1; /* its scores are 0 */
    const uint32_t two = i + 1u < p->n, *b0 = plan_bits(p, i), *b1 = b0 + (two ? nt : 0u);
    return soft((HVX_Vector *)list_sc(o, h) + q, nt, b0, b1, two, (float *)(o->vtcm + SC3_PPL_FAC) + h * 32u + i);
}
static void list_gate(const struct sc3_ppa *o, uint32_t h, uint32_t r, uint32_t e) { /* as unit_out, rows r to e - 1 */
    const uint32_t hh = o->kv * 8u + h; const HVX_Vector *t = (const HVX_Vector *)(o->vtcm + SC3_PPL_OT + h * 8u * TILE); const float *fac = (const float *)(o->vtcm + SC3_PPL_FAC) + h * 32u;
    const uint16_t *tok = plan_at(o, o->bt)->tok; if (r < e) rows_ahead(o->qg + hh * 512u + 256u, 8192u, tok, r, e, 32u);
    for (; r < e; r++) gated_row(t, r, (const HVX_Vector *)(o->qg + (size_t)tok[r] * 8192u + hh * 512u + 256u), fac[r], (const HVX_Vector *)(o->vtcm + SC3_PPL_GATE_T), (HVX_Vector *)(o->gated + (size_t)tok[r] * 4096u + hh * 256u));
}
static void list_scores(const struct sc3_ppa *o, uint32_t h) { hmx_mul(list_sc(o, h), o->vtcm + SC3_PPL_QT + h * 8u * TILE, o->vtcm + SC3_PPL_KEY, o->vtcm + SC3_PPL_BIAS, 1u, plan_at(o, o->bt)->words, 8u); }
static void list_sums(const struct sc3_ppa *o, uint32_t h) { for (uint32_t d = 0; d < 8u; d++) hmx_mul(o->vtcm + SC3_PPL_OT + (h * 8u + d) * TILE, list_sc(o, h), o->vtcm + SC3_PPL_VAL + d * SC3_PPL_ST_B, o->vtcm + SC3_PPL_BIAS, 1u, 1u, plan_at(o, o->bt)->words); }
#ifdef SC3_PP_INT
#include "sc3_pp_int.h"
#include "sc3_pp_fa_int.inc"
#endif
static void list_bias(const struct sc3_ppa *o) { *(HVX_Vector *)(o->vtcm + SC3_PPL_BIAS) = Q6_V_vsplat_R(0x3C00); *(HVX_Vector *)(o->vtcm + SC3_PPL_BIAS + 128u) = Q6_V_vzero(); gate_table(o->vtcm + SC3_PPL_GATE_T); }
#endif
/* ROWS: 8 queries, then the groups of new pools, keys first; one query or group a call */
static int list_rows(struct sc3_ppa *o, dma_ring *r, uint32_t tid) {
    uint32_t *held = &o->th[tid].held, *cur = &o->th[tid].cur, *end = &o->th[tid].end; const uint32_t G = plan_at(o, o->bt)->groups; int rc;
    while (!*end && *held < SC3_PPL_LD) { const uint32_t k = take(o), s = (*cur + *held) % SC3_PPL_LD;
        if (k >= 8u + 2u * G) { *end = 1u; break; }
        if (k < 8u) { list_query(o, k); return 1; }
        PROF_STEP(o, tid, k - 8u < G ? SC3_PPA_P_KEYS : SC3_PPA_P_VALUES);
        if ((rc = list_load(o, r, list_slot(o, tid, s), (k - 8u) % G, k - 8u >= G)) < 0) return rc;
        o->th[tid].tile[s] = k - 8u; o->th[tid].sent[s] = (uint32_t)rc; ++*held; }
    if (!*held) return 2;
    const uint32_t s = *cur, g = o->th[tid].tile[s]; PROF_STEP(o, tid, g < G ? SC3_PPA_P_KEYS : SC3_PPA_P_VALUES);
    PROF_ROWS(o, tid, rc = list_wait(r, o->th[tid].sent[s])); if (rc < 0) return rc;
    list_full(o, list_slot(o, tid, s), g % G, g >= G); list_tile(o, tid, s, g % G, g >= G); *cur = (s + 1u) % SC3_PPL_LD; --*held; return 1;
}
#ifdef SC3_PP_INT
#define INTS(o) ((o)->ints)
/* ROWS with integers: 8 queries, 16 masks, then the groups of new pools, keys and values together; before the first block also the banks of the sums */
static int ai_rows(struct sc3_ppa *o, dma_ring *r, uint32_t tid) {
    uint32_t *held = &o->th[tid].held, *cur = &o->th[tid].cur, *end = &o->th[tid].end; const uint32_t G = plan_at(o, o->bt)->groups, first = !o->bt && !o->kv; int rc;
    while (!*end && *held < SC3_PPL_LD) { const uint32_t k = take(o), s = (*cur + *held) % SC3_PPL_LD;
        if (k >= 24u + G + first) { *end = 1u; break; }
        if (k < 24u) { PROF_STEP(o, tid, SC3_PPA_P_KEYS); if (k < 8u) ai_query(o, k); else ai_masks(o, k - 8u); return 1; }
        if (k == 24u + G) { ai_banks(o); return 1; }
        PROF_STEP(o, tid, SC3_PPA_P_KEYS); if ((rc = ai_load(o, r, tid, s, k - 24u)) < 0) return rc;
        o->th[tid].tile[s] = k - 24u; o->th[tid].sent[s] = (uint32_t)rc; ++*held; }
    if (!*held) return 2;
    const uint32_t s = *cur; PROF_STEP(o, tid, SC3_PPA_P_VALUES);
    PROF_ROWS(o, tid, rc = list_wait(r, o->th[tid].sent[s])); if (rc < 0) return rc;
    if (!o->direct) { list_full(o, ai_slot(o, tid, s), o->th[tid].tile[s], 0u); list_full(o, ai_slot(o, tid, s) + 9216u, o->th[tid].tile[s], 1u); } /* else ai_group takes them as they are */
    ai_group(o, tid, s, o->th[tid].tile[s]); *cur = (s + 1u) % SC3_PPL_LD; --*held; return 1;
}
#define SCORES(o, h) do { if (INTS(o)) ai_scores(o, h); else list_scores(o, h); } while (0)
#define SUMS_OF(o, h) do { if (INTS(o)) ai_sums(o, h); else list_sums(o, h); } while (0)
#define SOFT(o, tid, h, q) (INTS(o) ? ai_soft(o, tid, h, q) : list_soft(o, h, q))
#define GATE(o, h, r, e) do { if (INTS(o)) ai_gate(o, h, r, e); else list_gate(o, h, r, e); } while (0)
#else
#define SCORES list_scores
#define SUMS_OF list_sums
#define SOFT(o, tid, h, q) list_soft(o, h, q)
#define GATE list_gate
#endif
/* HEADS: as attend, with one list of tasks in the order of the heads: 16 parts of the softmax of head u, 4 of the gate of head u - SC3_PPL_LAG. Every wait is for an earlier task */
/* The thread of the matrix unit waits for a softmax: it takes the next task of the list, but only one that can be done at once. What it would have to wait for, it would wait for itself */
static int list_help(struct sc3_ppa *o, uint32_t tid) {
    uint32_t v = atomic_load_explicit(&o->next.v, memory_order_relaxed); const uint32_t u = v / 20u, k = v % 20u, n = plan_at(o, o->bt)->n; int rc;
    if (u >= 8u + SC3_PPL_LAG || (k < 16u ? u < 8u && get(&o->scored) <= u : u >= SC3_PPL_LAG && get(&o->summed) <= u - SC3_PPL_LAG)) return 0;
    if (!atomic_compare_exchange_strong_explicit(&o->next.v, &v, v + 1u, memory_order_relaxed, memory_order_relaxed)) return 0;
    if (k < 16u) { if (u < 8u) { if ((rc = SOFT(o, tid, u, k)) < 0) return rc; SYNC(); atomic_fetch_add_explicit(&o->soft[u].v, 1u, memory_order_release); } }
    else if (u >= SC3_PPL_LAG) { const uint32_t e = (k - 16u) * 8u; if (e < n) GATE(o, u - SC3_PPL_LAG, e, le(n, e + 8u)); }
    return 1;
}
static int list_heads(struct sc3_ppa *o, uint32_t tid) {
    uint32_t *have = &o->th[tid].have, *q = &o->th[tid].q; const uint32_t L = SC3_PPL_LAG; int rc;
    if (tid == SC3_PPA_HVX) { const uint32_t j = *q; /* have: the scores of step j are done */
        if (j == 8u + L) return 2;
        if (!*have) { PROF_STEP(o, tid, SC3_PPA_P_SOFT); if (j < 8u) { SCORES(o, j); put(&o->scored, j + 1u); } *have = 1u; return 1; }
        if (j >= L) { PROF_STEP(o, tid, SC3_PPA_P_GATE); if (get(&o->soft[j - L]) != 16u) return o->help ? list_help(o, tid) : 0; SUMS_OF(o, j - L); atomic_store_explicit(&o->soft[j - L].v, 0u, memory_order_relaxed); put(&o->summed, j - L + 1u); }
        *have = 0u; *q = j + 1u; return 1; }
    if (!*have) { *q = take(o); *have = 1u; }
    const uint32_t u = *q / 20u, k = *q % 20u, n = plan_at(o, o->bt)->n;
    if (u >= 8u + L) return 2;
    if (k < 16u) { PROF_STEP(o, tid, SC3_PPA_P_SOFT); if (u < 8u) { if (get(&o->scored) <= u) return 0; if ((rc = SOFT(o, tid, u, k)) < 0) return rc; SYNC(); atomic_fetch_add_explicit(&o->soft[u].v, 1u, memory_order_release); } }
    else if (u >= L) { const uint32_t h = u - L, e = (k - 16u) * 8u; PROF_STEP(o, tid, SC3_PPA_P_GATE); if (get(&o->summed) <= h) return 0; if (e < n) GATE(o, h, e, le(n, e + 8u)); }
    *have = 0u; return 1;
}
_Static_assert(SC3_PPA_RING >= 8u, "softmax parts by head");
static int list_step(struct sc3_ppa *o, dma_ring *r, uint32_t tid) {
    const uint32_t kind = o->kind;
    if (kind < SC3_PPA_TILES || kind == SC3_PPA_OUT) return step(o, r, tid, kind);
    if (kind == SC3_PPL_HEADS) return list_heads(o, tid);
    if (tid == SC3_PPA_HVX) return 2;
#ifdef SC3_PP_INT
    if (kind == SC3_PPL_ROWS && o->ints) return ai_rows(o, r, tid);
#endif
    if (kind == SC3_PPL_ROWS) return list_rows(o, r, tid);
    const uint32_t k = take(o), n = (o->M + plan_seg(o) - 1u) / plan_seg(o); /* PLAN */
    if (k >= n + 4u) return 2;
    if (!k) list_bias(o);
    if (k < n) plan_blocks(o, k); else list_flush(o, k - n);
    return 1;
}
static int list_next(struct sc3_ppa *o) { /* by the last thread to finish a phase */
    const uint32_t k = o->kind; atomic_store_explicit(&o->scored.v, 0u, memory_order_relaxed); atomic_store_explicit(&o->summed.v, 0u, memory_order_relaxed);
#ifdef SC3_PP_PROF
    if (k == SC3_PPL_ROWS && !o->kv) { const struct plan *p = plan_at(o, o->bt); o->nblocks++; o->nnews += p->news; o->nwords += p->words; }
#endif
    if (k == SC3_PPA_NORM) o->kind = SC3_PPL_PLAN;
    else if (k < SC3_PPA_NORM || k == SC3_PPA_OUT) o->kind = k + 1u;
    else if (k == SC3_PPL_HEADS) { o->bt += plan_at(o, o->bt)->n; if (o->bt >= o->M && !o->kv) { o->kv = 1u; o->bt = 0u; } o->kind = o->bt < o->M ? SC3_PPL_ROWS : SC3_PPA_OUT; }
    else o->kind = k + 1u;
    return o->kind < SC3_PPA_N ? prepare(o, o->kind) : 0;
}
int sc3_ppa_poll_lists(struct sc3_ppa *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    uint32_t *p = &o->th[tid].seen, *there = &o->th[tid].there; const uint32_t now = get(&o->phase); /* counts the barriers */
    if (*there) { if (now == *p) return 0; *p = now; *there = 0u; o->th[tid].have = o->th[tid].q = o->th[tid].end = 0u; }
    o->th[tid].phase = o->kind > SC3_PPA_N ? SC3_PPA_ATT : o->kind; /* for the times */
    if (o->kind == SC3_PPA_N) return 2;
    PROF_STEP(o, tid, o->kind < SC3_PPA_TILES ? o->kind : o->kind == SC3_PPA_OUT ? SC3_PPA_P_OUT : o->kind == SC3_PPL_PLAN ? SC3_PPA_P_PLAN : o->th[tid].there ? o->th[tid].step : o->kind == SC3_PPL_ROWS ? SC3_PPA_P_KEYS : SC3_PPA_P_SOFT);
    rc = list_step(o, r, tid);
    if (rc < 0) { sc3_ppa_fail(o, rc); return rc; }
    if (rc != 2) return rc;
    *there = 1u; SYNC();
    if (atomic_fetch_add_explicit(&o->here.v, 1u, memory_order_acq_rel) == SC3_PPA_HVX) {
        if ((rc = list_next(o))) { sc3_ppa_fail(o, rc); return rc; }
        if (o->kind == SC3_PPA_OUT) from_memory(o, o->gated, (size_t)o->M * 8192u);
        atomic_store_explicit(&o->next.v, 0u, memory_order_relaxed); atomic_store_explicit(&o->here.v, 0u, memory_order_relaxed); atomic_store_explicit(&o->phase.v, now + 1u, memory_order_release);
    }
    return 1;
}
#endif
