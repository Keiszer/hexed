/* The mix with integer products (SC3_PP_INT), part of sc3_pp_hc.c. As bytes both matrices fit into VTCM together, so a token goes down and up in one phase: its residual
 * is loaded and stored once and not loaded a second time, a third less traffic, and memory speed is what limits the mix. sc3_pp_int.h has the numbers.
 *
 * Phase W: both matrices to bytes. Phase ONE, 32 tokens a pass, two passes under way:
 *   1  pairs of tokens: add y, normalize, inputs in 16 bits (two buffers)       HMX  the 8192 x 260 matrix
 *   2  a pass: SiLU of the 256 values, back to 16 bits, the scatter weights     HMX  the 256 x 8192 matrix, gates in 16 bits (two buffers)
 *   3  pairs of tokens: the gates times the inputs of step 1, summed over the streams = x
 * Every thread takes what is ready, the latest step first. Step 1 of a pair waits for step 3 of the pair two passes before, whose lines it takes; everything else waits only
 * for earlier steps of its own pass, so there is always something to do. y comes by DMA into the gaps that the unused strip leaves in the first matrix. The order: sc3_pp_hc.c. */
#define H1_WD   0u         /* 10 strips of 256 tiles in pairs, the last one unused */
#define H1_WU   0x280000u  /* 256 strips of 8 tiles in pairs */
#define H1_ACT  0x480000u
#define H1_GATE 0x580000u
#define H1_BUF  0x80000u
#define H1_BKU  0x680000u  /* bias banks of the second matrix */
#define H1_SU   0x690000u  /* its outputs' scales, a vector a strip */
#define H1_GAM  0x698000u
#define H1_LO   0x6A0000u  /* 3 x (10 tiles of results, 8 of inputs) */
#define H1_LO_B 0x9000u
#define H1_TAB  0x6BB000u
#define H1_BKD  0x6BB800u  /* banks and scales of the first matrix */
#define H1_SD   0x6BC200u
#define H1_NONE 0x6BD000u
#define H1_SLOT 0x6C0000u  /* 20 of 64 KB: the last thread has two instead of three */
_Static_assert(H1_SLOT + 20u * 0x10000u <= SC3_PPH_VTCM && H1_LO + 3u * H1_LO_B <= H1_TAB, "one-phase mix map");
INL float *slot1(const struct sc3_pph *o, uint32_t tid, uint32_t s) { return (float *)(o->vtcm + H1_SLOT + (tid * 3u + s) * 0x10000u); }
INL HVX_Vector *gap1(const struct sc3_pph *o, uint32_t tid, uint32_t s) { return (HVX_Vector *)(o->vtcm + H1_WD + 0x200400u + (tid * 3u + s) * 16384u); } /* y of a slot's pair: 8 pieces of 1 KB, 2 KB apart */
INL HVX_Vector *act1(const struct sc3_pph *o, uint32_t q) { return (HVX_Vector *)(o->vtcm + H1_ACT + (q / 16u & 1u) * H1_BUF) + q % 16u; }
INL uint8_t *lo1(const struct sc3_pph *o, uint32_t p) { return o->vtcm + H1_LO + p % 3u * H1_LO_B; }
/* the residuals of pair q and the block before; returns the transfers queued */
INL int load1(const struct sc3_pph *o, dma_ring *r, uint32_t q, uint32_t tid, uint32_t s) {
    const uint32_t a = 2u * q; if (a >= o->M) return 0;
    const uint32_t m = le(2u, o->M - a); l2f(o->inj + (size_t)a * 32u, 128u, 128u, m);
    if (o->y && !gg_push2d(r, (dma_addr_t)(uintptr_t)gap1(o, tid, s), (dma_addr_t)(uintptr_t)(o->y + (size_t)a * 2048u), 1024u, 1024u, 2048u, 4u * m)) return -41;
    return gg_push2d(r, (dma_addr_t)(uintptr_t)slot1(o, tid, s), (dma_addr_t)(uintptr_t)(o->res + (size_t)a * 8192u), 4096u, 4096u, 4096u, m * 8u) ? 1 + (o->y != NULL) : -41;
}
INL int store1(const struct sc3_pph *o, dma_ring *r, uint32_t q, uint32_t tid, uint32_t s) {
    const uint32_t a = 2u * q; return a >= o->M ? 0 : gg_push2d(r, (dma_addr_t)(uintptr_t)(o->res + (size_t)a * 8192u), (dma_addr_t)(uintptr_t)slot1(o, tid, s), 4096u, 4096u, 4096u, le(2u, o->M - a) * 8u) ? 1 : -41;
}
/* Both matrices are stored as bytes with a scale for every 32 inputs of an output; here an output has one scale. The factors have 16 bits, since these conversions happen once for
 * up to 4,096 tokens: the error is the rounding of the weights alone (the unpacker's factors, sc3_qk_bytes, have 7 bits). */
INL HVX_Vector ratio(HVX_Vector d, HVX_Vector inv) { const HVX_Vector f = Q6_Vw_equals_Vsf(MUL(d, inv)); return Q6_V_vor_VV(Q6_Vw_vasl_VwR(f, 16), Q6_V_vand_VV(f, Q6_V_vsplat_R(0xFFFF))); } /* in 2^-14, twice a word */
INL HVX_Vector rescale(HVX_Vector v, HVX_Vector f) { return Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_vand_VV(v, Q6_Vh_vsplat_R(0xFF00)), f), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vasl_VhR(v, 8), f), 7); } /* that shift takes 7 at most */
INL HVX_Vector one_scale(HVX_Vector top, float *sc) { /* from the largest of an output's scales: the common one, and 2^14 x the factor of a scale of 1 */
    top = Q6_Vsf_vfmax_VsfVsf(top, fl(1e-30f)); HVX_Vector inv = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), top); for (int i = 0; i < 3; i++) inv = MUL(inv, SUB(fl(2.0f), MUL(top, inv)));
    *(HVX_Vector *)sc = MUL(top, fl(128.0f / 126.5f)); return MUL(inv, fl(126.5f * 128.0f));
}
#define SUMS(v) do { sum = Q6_Vw_vadd_VwVw(sum, Q6_Vw_vrmpy_VbVb(v, Q6_Vb_vsplat_R(1))); sq = Q6_Vw_vadd_VwVw(sq, Q6_Vw_vrmpy_VbVb(v, v)); } while (0)
/* The four scatter weights, outputs 256 to 259, have rows with a few very large weights, and their error would stay in the residual. The 28 outputs behind them are free:
 * outputs 260 to 263 hold what rounding left of those rows, 128 times finer; mid_int adds both. */
INL HVX_Vector two_digits(HVX_Vector v, HVX_Vector f) {
    const HVX_Vector o = Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_vand_VV(v, Q6_Vh_vsplat_R(0xFF00)), f), e = Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vasl_VhR(v, 8), f), h = Q6_Vh_vsplat_R(64), m = Q6_Vh_vsplat_R(0xFF80);
    const HVX_Vector rest = Q6_Vb_vshuffe_VbVb(Q6_Vh_vsub_VhVh(o, Q6_V_vand_VV(Q6_Vh_vadd_VhVh(o, h), m)), Q6_Vh_vsub_VhVh(e, Q6_V_vand_VV(Q6_Vh_vadd_VhVh(e, h), m)));
    return Q6_V_vmux_QVV(Q6_Q_vsetq_R(16), Q6_Vb_vasr_VhVhR_rnd_sat(o, e, 7), Q6_V_vand_QV(Q6_Q_vsetq_R(32), Q6_V_vror_VR(rest, 112)));
}
/* group g, 32 outputs, of the first matrix: 256 tiles of 32 inputs, each 32 rows of bytes and a scale a output; pairs of strips */
static void down_bytes(const struct sc3_pph *o, uint32_t g) {
    const uint32_t G = o->groups; const uint8_t *w = o->down + (size_t)g * DOWN_TILE; HVX_Vector top = Q6_V_vzero(), sum = top, sq = top; float sc[32] __attribute__((aligned(128))); int32_t su[32] __attribute__((aligned(128)));
    l2f(w + 1024u, 128u, G * DOWN_TILE, 255u); /* the scales, then the tiles 16 to 24 ahead */
    for (uint32_t k = 0; k < 256u; k++) { if (k == 128u) l2f(w, DOWN_TILE, G * DOWN_TILE, 24u); top = Q6_Vsf_vfmax_VsfVsf(top, Q6_Vsf_vabs_Vsf(((const HVX_Vector *)(w + (size_t)k * G * DOWN_TILE))[8])); }
    const HVX_Vector inv = one_scale(top, sc); HVX_Vector *d = (HVX_Vector *)(o->vtcm + H1_WD + (size_t)(g / 2u) * 0x80000u + (g & 1u) * 1024u);
    for (uint32_t k = 0; k < 256u; k++, d += 16) { if (k % 8u == 0u && k < 232u) l2f(w + (size_t)(k + 24u) * G * DOWN_TILE, DOWN_TILE, G * DOWN_TILE, 8u); const HVX_Vector *a = (const HVX_Vector *)(w + (size_t)k * G * DOWN_TILE), f = ratio(a[8], inv);
        #pragma unroll
        for (uint32_t j = 0; j < 8u; j++) { const HVX_Vector c = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(a[j])), v = g == 8u ? two_digits(c, f) : rescale(c, f); d[j] = v; SUMS(v); } }
    if (g == 8u) for (uint32_t i = 0; i < 4u; i++) sc[4u + i] = sc[i] / 128.0f;
    *(HVX_Vector *)su = sum; int_bank_fit(o->vtcm + H1_BKD + g * 256u, (HVX_Vector *)(o->vtcm + H1_SD) + g, su, sq, sc);
}
/* strip i, 32 outputs, of the second matrix in layout 753: 8 tiles of 1 KB, four inputs a word, then 8 x 32 scales as halves, outputs 0 to 15 at the even places */
static void up_strip(const struct sc3_pph *o, const uint8_t *up, uint32_t i) {
    const uint8_t *w = up + (size_t)i * 8704u; const HVX_Vector *a = (const HVX_Vector *)w, *hs = (const HVX_Vector *)(w + 8192u); const HVX_VectorPred half = Q6_Q_vsetq_R(64); HVX_Vector ds[8], top = Q6_V_vzero(), sum = top, sq = top; float sc[32] __attribute__((aligned(128))); int32_t su[32] __attribute__((aligned(128)));
    for (uint32_t t = 0; t < 8u; t++) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(t & 1u ? Q6_V_vror_VR(hs[t / 2u], 64) : hs[t / 2u]); ds[t] = Q6_V_vmux_QVV(half, Q6_V_lo_W(p), Q6_V_vror_VR(Q6_V_hi_W(p), 64)); top = Q6_Vsf_vfmax_VsfVsf(top, Q6_Vsf_vabs_Vsf(ds[t])); }
    const HVX_Vector inv = one_scale(top, sc); HVX_Vector *d = (HVX_Vector *)(o->vtcm + H1_WU + (size_t)(i / 2u) * 0x4000u + (i & 1u) * 1024u);
    for (uint32_t t = 0; t < 8u; t++, d += 16, a += 8) { const HVX_Vector f = ratio(ds[t], inv);
        #pragma unroll
        for (uint32_t j = 0; j < 8u; j++) { const HVX_Vector v = rescale(a[j % 4u * 2u + j / 4u], f); d[j] = v; SUMS(v); } }
    *(HVX_Vector *)su = sum; int_bank_fit(o->vtcm + H1_BKU + i * 256u, (HVX_Vector *)(o->vtcm + H1_SU) + i, su, sq, sc);
}
static void up_four(const struct sc3_pph *o, const uint8_t *up, uint32_t s) { /* strips s to s + 3 of the matrix that begins at up */
    float sc[32] __attribute__((aligned(128))); int32_t su[32] __attribute__((aligned(128))); 
    for (uint32_t i = s; i < s + 4u; i++) { if (o->up_mode == 753u) { up_strip(o, up, i); continue; }
        sc3_qk_bytes(o->up_mode, up, 256u, o->up_ord, i, i + 1u, o->vtcm + H1_WU, (float *)((uintptr_t)sc - i * 128u), (int32_t *)((uintptr_t)su - i * 128u)); int_bank(o->vtcm + H1_BKU + i * 256u, (HVX_Vector *)(o->vtcm + H1_SU) + i, su, sc, int_e(256u), 1.0f); }
}
static void up_bytes(const struct sc3_pph *o, uint32_t s) { /* four strips */
    const uint32_t sb = 8u * sc3_qk_tile_bytes(o->up_mode), ahead = s + 32u; if (ahead < 256u) l2f(o->up + (size_t)ahead * sb, 512u, 512u, le(255u, 4u * sb / 512u)); /* eight units: the other threads take the next ones now */
    up_four(o, o->up, s);
}
INL void gamma_unit(struct sc3_pph *o) {
    gate_table(o->vtcm + H1_TAB); const HVX_Vector *g = (const HVX_Vector *)o->gamma; HVX_Vector top = Q6_V_vzero(); for (uint32_t i = 0; i < 256u; i++) top = Q6_Vsf_vfmax_VsfVsf(top, Q6_Vsf_vabs_Vsf(g[i]));
        for (int r = 64; r >= 4; r >>= 1) top = Q6_Vsf_vfmax_VsfVsf(top, Q6_V_vror_VR(top, r)); const int32_t b = Q6_R_vextract_VR(top, 0); float f; memcpy(&f, &b, 4);
        int k = 15; while (k > -5 && (float)(1 << (k + 5)) / 32.0f * 22.63f * f > 185363.0f) k--; o->k0 = k; /* a normalized token is at most 22.63 max |gamma| long */
        const HVX_Vector two_k = fl(k >= 0 ? (float)(1 << k) : 1.0f / (float)(1 << -k)); for (uint32_t i = 0; i < 256u; i++) { const HVX_Vector v = MUL(g[i], two_k); ((HVX_Vector *)(o->vtcm + H1_GAM))[i] = Q6_Vhf_vcvt_VsfVsf(v, v); } /* gamma times 2^k0, at most 8,192, as halves, twice a word: with it a normalized value needs no factor that could leave the range of halves */
}
static int w_step(struct sc3_pph *o, uint32_t u) { /* unit u of the first phase */
    if (u < 7u) { const uint32_t sb = 32u * sc3_qk_tile_bytes(o->up_mode); l2f(o->up + (size_t)u * sb, 512u, 512u, le(255u, sb / 512u)); } /* the first units of the second matrix, which nobody asks for ahead */
    if (u >= 9u + 64u + 1u) return 2;
    if (u < 9u) down_bytes(o, u);
    else if (u < 73u) up_bytes(o, (u - 9u) * 4u);
    else gamma_unit(o);
    return 1;
}
#ifdef SC3_PP_SMALL
/* A small batch (up to SC3_PP_SMALL_M tokens, to check a draft): converting the weights is nearly all of the mix, and through the cache they come at about 20 GB/s. Here every thread
 * loads its units by DMA into two buffers of its own, one being converted while the other fills. The buffers lie where a second pass of 32 tokens would be. The same bytes come out.
 * A unit is a group of the first matrix, in 8 pieces of 32 tiles that lie nine tiles apart, or four strips of the second. The largest scales of a group are needed before its first
 * tile: they still come through the cache. */
#include "sc3_pp_small.h"
#define SMALL_B 0xA000u
INL uint8_t *small_buf(const struct sc3_pph *o, uint32_t tid, uint32_t b) { const uint32_t i = 2u * tid + b; return o->vtcm + (i < 12u ? H1_ACT + H1_BUF + i * SMALL_B : H1_GATE + H1_BUF + (i - 12u) * SMALL_B); }
static int small_ok(const struct sc3_pph *o) { return FEW_ON(SC3_FEW_MIX) && o->M <= SC3_PP_SMALL_M && 32u * sc3_qk_tile_bytes(o->up_mode) <= SMALL_B; }
struct small_group { HVX_Vector inv, sum, sq; float sc[32] __attribute__((aligned(128))); };
static void small_top(const struct sc3_pph *o, uint32_t g, struct small_group *z) {
    const uint32_t G = o->groups; const uint8_t *w = o->down + (size_t)g * DOWN_TILE; HVX_Vector top = Q6_V_vzero(); z->sum = z->sq = top;
    for (uint32_t k = 0; k < 256u; k++) top = Q6_Vsf_vfmax_VsfVsf(top, Q6_Vsf_vabs_Vsf(((const HVX_Vector *)(w + (size_t)k * G * DOWN_TILE))[8]));
    z->inv = one_scale(top, z->sc); }
static void small_piece(const struct sc3_pph *o, uint32_t g, uint32_t piece, const uint8_t *raw, struct small_group *z) { /* as in down_bytes */
    HVX_Vector sum = z->sum, sq = z->sq, *d = (HVX_Vector *)(o->vtcm + H1_WD + (size_t)(g / 2u) * 0x80000u + (g & 1u) * 1024u) + (size_t)piece * 32u * 16u;
    for (uint32_t k = 0; k < 32u; k++, d += 16) { const HVX_Vector *a = (const HVX_Vector *)(raw + (size_t)k * DOWN_TILE), f = ratio(a[8], z->inv);
        #pragma unroll
        for (uint32_t j = 0; j < 8u; j++) { const HVX_Vector c = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(a[j])), v = g == 8u ? two_digits(c, f) : rescale(c, f); d[j] = v; SUMS(v); } }
    z->sum = sum; z->sq = sq; }
static void small_end(const struct sc3_pph *o, uint32_t g, struct small_group *z) {
    int32_t su[32] __attribute__((aligned(128))); if (g == 8u) for (uint32_t i = 0; i < 4u; i++) z->sc[4u + i] = z->sc[i] / 128.0f;
    *(HVX_Vector *)su = z->sum; int_bank_fit(o->vtcm + H1_BKD + g * 256u, (HVX_Vector *)(o->vtcm + H1_SD) + g, su, z->sq, z->sc); }
static int w_small(struct sc3_pph *o, dma_ring *r, uint32_t tid) { /* all of the first phase that this thread gets */
    const uint32_t G = o->groups, sb = 32u * sc3_qk_tile_bytes(o->up_mode); struct small_group z; uint32_t unit[2] = { 0u, 0u }, piece[2] = { 0u, 0u }, held = 0u, cur = 0u, u = 0u, pc = 8u, end = 0u; int rc;
    for (;;) {
        while (held < 2u && !end) { /* the next transfer: another piece of the group, or a new unit */
            if (pc == 8u) { if ((u = atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed)) >= 74u) { end = 1u; break; } if (u == 73u) { gamma_unit(o); continue; } if (u < 9u) { pc = 0u; l2f(o->down + (size_t)u * DOWN_TILE + 1024u, 128u, G * DOWN_TILE, 255u); } }
            const uint32_t b = (cur + held) % 2u; uint8_t *v = small_buf(o, tid, b); unit[b] = u; piece[b] = pc;
            if (u < 9u ? !gg_push2d(r, (dma_addr_t)(uintptr_t)v, (dma_addr_t)(uintptr_t)(o->down + ((size_t)pc * 32u * G + u) * DOWN_TILE), DOWN_TILE, G * DOWN_TILE, DOWN_TILE, 32u)
                       : !gg_push2d(r, (dma_addr_t)(uintptr_t)v, (dma_addr_t)(uintptr_t)(o->up + (size_t)(u - 9u) * sb), sb / 8u, sb / 8u, sb / 8u, 8u)) return -41;
            if (u < 9u) pc++; held++; }
        if (!held) return 2;
        const uint32_t n = unit[cur]; const uint8_t *v = small_buf(o, tid, cur);
        if (n < 9u && piece[cur] == 0u) small_top(o, n, &z);
        if ((rc = pop_one(r, tid))) return rc;
        if (n >= 9u) up_four(o, v - (size_t)(n - 9u) * sb, (n - 9u) * 4u); else { small_piece(o, n, piece[cur], v, &z); if (piece[cur] == 7u) small_end(o, n, &z); }
        cur ^= 1u; held--; }
}
#endif
/* step 1: tokens 2 q and 2 q + 1 */
INL int fill_int(struct sc3_pph *o, uint32_t q, uint32_t tid, uint32_t slot_) {
    HVX_Vector *restrict t = act1(o, q), *restrict r0 = (HVX_Vector *)slot1(o, tid, slot_), *restrict r1 = r0 + 256; const uint32_t a = 2u * q, two = a + 1u < o->M; if (a >= o->M) return 1; if (!two) for (uint32_t j = 0; j < 256u; j++) r1[j] = Q6_V_vzero();
    float *w = o->inj + (size_t)a * 32u, c0[4], c1[4]; const HVX_Vector *y0 = o->y ? gap1(o, tid, slot_) : NULL, *y1 = two ? y0 + 64 : y0, *g = (const HVX_Vector *)(o->vtcm + H1_GAM);
    for (uint32_t s = 0; s < 4u; s++) { float ss[2]; uint32_t b[2]; add_squares(r0 + 64u * s, r1 + 64u * s, y0, y1, 1u, 24u, w[s], two ? w[32u + s] : 0.0f, ss); memcpy(b, ss, 8); if ((b[0] & 0x7F800000u) == 0x7F800000u || (b[1] & 0x7F800000u) == 0x7F800000u) return -55;
        c0[s] = 0.25f / __builtin_sqrtf(ss[0] / 2048.0f + o->eps); c1[s] = 0.25f / __builtin_sqrtf(ss[1] / 2048.0f + o->eps); }
    const HVX_Vector sgn = SGN16, mag = Q6_Vh_vsplat_R(0x7FFF), da = CV(turn_a[2]), db = CV(turn_b[2]);
    for (int k = o->k0;;) { const float up = 1.0f / (float)(1 << (o->k0 - k)); /* gamma holds 2^k0 */ HVX_Vector top = Q6_V_vzero();
        for (uint32_t s = 0; s < 4u; s++) { const HVX_Vector q0 = fl(c0[s] * up), q1 = fl(c1[s] * up), *restrict x0 = r0 + 64u * s, *restrict x1 = r1 + 64u * s, *restrict gs = g + 64u * s; HVX_Vector *restrict d = t + 1024u * s;
            HVX_Vector tp[4] = { top, top, top, top }; for (uint32_t j = 0; j < 64u; j += 4u) { HVX_VectorPair n[4]; HVX_Vector v[4]; /* four lines side by side: each is a chain in which every step waits for the last. Normalized first, which any half holds, then gamma: one product fewer */
#define FOUR _Pragma("unroll") for (uint32_t l = 0; l < 4u; l++)
                FOUR n[l] = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(x1[j + l], q1), Q6_Vqf32_vmpy_VsfVsf(x0[j + l], q0));
                FOUR v[l] = Q6_Vhf_equals_Wqf32(n[l]);
                FOUR v[l] = FMULH(v[l], gs[j + l]);
                FOUR { tp[l] = Q6_Vh_vmax_VhVh(tp[l], Q6_V_vand_VV(v[l], mag)); v[l] = Q6_V_vxor_VV(Q6_Vh_vcvt_Vhf(v[l]), sgn); }
                FOUR v[l] = Q6_V_vdelta_VV(v[l], da);
                FOUR d[16u * (j + l)] = Q6_V_vrdelta_VV(v[l], db);
#undef FOUR
            }
            top = Q6_Vh_vmax_VhVh(Q6_Vh_vmax_VhVh(tp[0], tp[1]), Q6_Vh_vmax_VhVh(tp[2], tp[3])); }
        const int e = (int)((Q6_R_vextract_VR(high(top), 0) & 0xFFFF) >> 10) - 29; /* the largest is below 2^(15 + e) */
        if (e <= 0) { o->ka[q % 32u] = (uint16_t)((BACK - k) << 10); o->kq[q % 32u] = (int8_t)k; return 1; }
        if (k <= -5) return -55; k = k - e < -5 ? -5 : k - e; /* rare: one channel holds most of the token */
    }
}
/* step 2, the 32 tokens of pass p */
static void mid_int(struct sc3_pph *o, uint32_t p) {
    const HVX_Vector *t = (const HVX_Vector *)lo1(o, p), *sd = (const HVX_Vector *)(o->vtcm + H1_SD), *tab = (const HVX_Vector *)(o->vtcm + H1_TAB), t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]), mag = Q6_Vh_vsplat_R(0x7FFF), sgn = SGN16, da = CV(turn_a[2u + o->up_ord]), db = CV(turn_b[2u + o->up_ord]); HVX_Vector *u = (HVX_Vector *)(lo1(o, p) + 10u * TILE);
    for (uint32_t k = 0; k < 16u && p * 32u + 2u * k < o->M; k++) { const uint32_t a = p * 32u + 2u * k; const HVX_Vector ka = Q6_Vh_vsplat_R(o->ka[a / 2u % 32u]); HVX_Vector h[8], top = Q6_V_vzero(), x, y;
        for (uint32_t i = 0; i < 8u; i += 2u) { const HVX_Vector z[2] = { real(t[16u * i + k], both(sd[i], ka)), real(t[16u * i + 16u + k], both(sd[i + 1u], ka)) }; HVX_Vector g[2]; gate_two(g, z, tab, t2);
            #pragma unroll
            for (uint32_t j = 0; j < 2u; j++) { const HVX_Vector v = times(z[j], g[j]); const HVX_VectorPair r = HMUL(v, v); h[i + j] = v; top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(v, mag)); x = i + j ? QADD(x, Q6_V_lo_W(r)) : Q6_V_lo_W(r); y = i + j ? QADD(y, Q6_V_hi_W(r)) : Q6_V_hi_W(r); } }
        const HVX_VectorPair w = Q6_W_vshuff_VVR(SF(y), SF(x), -4); HVX_Vector s = ADD(Q6_V_lo_W(w), Q6_V_hi_W(w)); for (int z = 64; z >= 8; z >>= 1) s = ADD(s, Q6_V_vror_VR(s, z)); for (int z = 64; z >= 4; z >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, z));
        const HVX_Vector e = power(top, s), f = two_to(e); const uint32_t b = (uint32_t)Q6_R_vextract_VR(back(e), 0); o->kh[a / 2u % 32u] = b;
        for (uint32_t i = 0; i < 8u; i++) u[16u * i + k] = Q6_V_vrdelta_VV(Q6_V_vdelta_VV(Q6_V_vxor_VV(Q6_Vh_vcvt_Vhf(FMULH(h[i], f)), sgn), da), db);
        const HVX_VectorPair n_ = Q6_Wsf_vcvt_Vhf(real(t[128u + k], both(sd[8], ka))), n = Q6_W_vcombine_VV(ADD(Q6_V_hi_W(n_), Q6_V_vror_VR(Q6_V_hi_W(n_), 16)), ADD(Q6_V_lo_W(n_), Q6_V_vror_VR(Q6_V_lo_W(n_), 16))); HVX_Vector *d = (HVX_Vector *)(o->inj + (size_t)a * 32u); /* the scatter weights 2 / (1 + exp(-b)); nobody reads the 28 floats behind them */
        d[0] = over_gate(fl(2.0f), Q6_V_lo_W(n)); if (a + 1u < o->M) d[1] = over_gate(fl(2.0f), Q6_V_hi_W(n)); }
}
/* step 3 */
static void emit_int(const struct sc3_pph *o, uint32_t q) {
    const uint32_t a = 2u * q, two = a + 1u < o->M; if (a >= o->M) return; const uint32_t kh = o->kh[q % 32u]; const HVX_Vector *restrict t = act1(o, q), *restrict g = (const HVX_Vector *)(o->vtcm + H1_GATE + (q / 16u & 1u) * H1_BUF) + q % 16u, *restrict su = (const HVX_Vector *)(o->vtcm + H1_SU), *restrict tab = (const HVX_Vector *)(o->vtcm + H1_TAB);
    const HVX_Vector t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]), kv = Q6_V_vsplat_R(kh), sgn = SGN16, ia = CV(turn_a[5]), ib = CV(turn_b[5]); const int k = o->kq[q % 32u]; const HVX_Vector dn = QF(fl(k >= 0 ? 1.0f / (float)(1 << k) : (float)(1 << -k)));
    HVX_Vector *restrict x0 = (HVX_Vector *)(o->x + (size_t)a * 2048u), *restrict x1 = two ? x0 + 32 : (HVX_Vector *)(o->vtcm + H1_NONE);
    for (uint32_t i = 0; i < 32u; i++) { HVX_Vector a0, b0, a1, b1;
        #pragma unroll
        for (uint32_t s = 0; s < 4u; s++) { const uint32_t j = 64u * s + 2u * i; const HVX_Vector z[2] = { real(g[16u * j], both(su[j], kv)), real(g[16u * j + 16u], both(su[j + 1u], kv)) }; HVX_Vector h[2]; gate_two(h, z, tab, t2);
            const HVX_Vector u0 = Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_V_vrdelta_VV(Q6_V_vdelta_VV(t[16u * j], ia), ib), sgn)), u1 = Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_V_vrdelta_VV(Q6_V_vdelta_VV(t[16u * j + 16u], ia), ib), sgn));
            const HVX_VectorPair p = HMUL(u0, h[0]), u = HMUL(u1, h[1]);
            if (!s) { a0 = Q6_V_lo_W(p); b0 = Q6_V_hi_W(p); a1 = Q6_V_lo_W(u); b1 = Q6_V_hi_W(u); } else { a0 = QADD(a0, Q6_V_lo_W(p)); b0 = QADD(b0, Q6_V_hi_W(p)); a1 = QADD(a1, Q6_V_lo_W(u)); b1 = QADD(b1, Q6_V_hi_W(u)); } }
        const HVX_VectorPair x = Q6_W_vdeal_VVR(HF(QMUL(b1, dn), QMUL(a1, dn)), HF(QMUL(b0, dn), QMUL(a0, dn)), -2); x0[i] = Q6_V_lo_W(x); x1[i] = Q6_V_hi_W(x); }
}
static void down1(const struct sc3_pph *o, uint32_t p) { hmx_int(lo1(o, p), o->vtcm + H1_ACT + (p & 1u) * H1_BUF, o->vtcm + H1_WD, o->vtcm + H1_BKD, 1u, 10u, 256u); }
static void up1(const struct sc3_pph *o, uint32_t p) { hmx_int(o->vtcm + H1_GATE + (p & 1u) * H1_BUF, lo1(o, p) + 10u * TILE, o->vtcm + H1_WU, o->vtcm + H1_BKU, 1u, 256u, 8u); }
static int ints_ok(struct sc3_pph *o) { o->up_ord = !sc3_qk_bytes_ok(o->up_mode, 256u, 0u); return sc3_qk_bytes_ok(o->up_mode, 256u, o->up_ord); }
