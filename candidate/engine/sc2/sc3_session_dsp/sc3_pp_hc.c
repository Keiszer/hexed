/* See sc3_pp_hc.h. */
#include <stddef.h>
#include <string.h>
#include "sc3_pp_hc.h"
#define TILE 2048u
#ifdef SC3_PPH_CTL
static inline uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
#include "ctl_hc.h" /* sim-test/pphc: the order of the steps, without the data */
#else
#include "sc3_quasar_kern.h"
#include "sc3_pp_hvx.h"
#include "sc3_pp_hmx.h"
#define SYNC() asm volatile("syncht" ::: "memory")
#if __HEXAGON_ARCH__ < 81 && defined SC3_PP_SMALL /* 64 bytes: with 32 one of the five long loops ends on a line there (sim-test/loop-starts.py, 2026-12-27) */
#define STEP_PAD() __asm__ __volatile__(".rept 16\n{ nop }\n.endr")
#else
#define STEP_PAD() __asm__ __volatile__(".rept 8\n{ nop }\n.endr") /* see step */
#endif
#define RELEASE(p) asm volatile("release(%0):at" :: "r"(p) : "memory") /* the compiler makes a plain store of memory_order_release */
#include "sc3_pp_gate.h"
#ifdef SC3_PP_INT
#include "sc3_pp_int.h"
#endif
/* ---- transfers of the residuals: tokens base + 2 q and the next; there is nothing to move beyond the batch ---- */
INL float *slot(const struct sc3_pph *o, uint32_t tid, uint32_t s) { return (float *)(o->vtcm + SC3_PPH_SLOT(tid * SC3_PPH_SLOTS + s)); }
static int move_pair(const struct sc3_pph *o, dma_ring *r, uint32_t base, uint32_t n, uint32_t q, float *p, int store) { /* 1: one transfer queued */
    if (2u * q >= n) return 0;
    const uint32_t a = base + 2u * q, k = le(2u, n - 2u * q); const uintptr_t m = (uintptr_t)(o->res + (size_t)a * 8192u), v = (uintptr_t)p;
    return gg_push2d(r, (dma_addr_t)(store ? m : v), (dma_addr_t)(store ? v : m), 4096u, 4096u, 4096u, k * 8u) ? 1 : -41;
}
INL HVX_Vector *act_of(const struct sc3_pph *o, uint32_t q) { return (HVX_Vector *)(o->vtcm + SC3_PPH_ACT + (q / 16u & 1u) * SC3_PPH_ACT_B) + q % 16u; } /* line j of pair q is 16 j further */
#define YLINE (192u * 16u) /* y waits in the lines of stream 3, which are written last */
/* the residuals of a pair and, with y, the block before: placed: by DMA into the pair's activations. Returns how many transfers */
static int load_pair(const struct sc3_pph *o, dma_ring *r, uint32_t base, uint32_t n, uint32_t q, uint32_t tid, uint32_t s, int y, uint32_t placed) {
    if (2u * q >= n) return 0;
    const uint32_t a = base + 2u * q, m = le(2u, n - 2u * q); const __fp16 *b = o->y + (size_t)a * 2048u;
    l2f(o->inj + (size_t)a * 32u, 128u, 128u, m); /* two lines, but nobody else asks for them */
    if (y && placed) { if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(act_of(o, q) + YLINE), (dma_addr_t)(uintptr_t)b, 128u, 128u, 2048u, 32u * m)) return -41; }
    else if (y) l2f(b, 128u, 128u, 32u * m);
    const int rc = move_pair(o, r, base, n, q, slot(o, tid, s), 0); return rc < 0 ? rc : rc + (y && placed);
}
static int store_pair(const struct sc3_pph *o, dma_ring *r, uint32_t base, uint32_t n, uint32_t q, uint32_t tid, uint32_t s) { return move_pair(o, r, base, n, q, slot(o, tid, s), 1); }
static int pop_one(dma_ring *r, uint32_t tid) { return gg_pop_timeout(r, 2000000ull) <= 0 ? -41 : 0; }
#define DOWN_TILE 1152u
/* tiles of 32 columns of signed bytes, 32 rows each, then a scale a row -> inputs as rows, outputs as columns */
INL void down_tiles(const struct sc3_pph *o, uint32_t tid) {
    if (tid == 0u) { *(HVX_Vector *)(o->vtcm + SC3_PPH_BIAS) = Q6_V_vsplat_R(0x3C00); *(HVX_Vector *)(o->vtcm + SC3_PPH_BIAS + 128u) = Q6_V_vzero(); gate_table(o->vtcm + SC3_PPH_TAB); }
    const uint32_t G = o->groups, g0 = 256u * tid / SC3_PPH_HVX, g1 = 256u * (tid + 1u) / SC3_PPH_HVX; const HVX_Vector *gam = (const HVX_Vector *)o->gamma;
    l2f(gam + g0, 128u, 128u, g1 - g0); for (uint32_t i = g0; i < g1; i++) ((HVX_Vector *)(o->vtcm + SC3_PPH_GAM))[i] = gam[i];
    for (uint32_t kt = 256u * tid / SC3_PPH_HVX; kt < 256u * (tid + 1u) / SC3_PPH_HVX; kt++) {
        const HVX_Vector *w = (const HVX_Vector *)(o->down + (size_t)kt * G * DOWN_TILE);
        l2f(w + G * 9u * 2u, 128u, 128u, G * 9u);
        for (uint32_t g = 0; g < G; g++, w += 9) {
            HVX_Vector *d = (HVX_Vector *)(o->vtcm + ((size_t)g * 256u + kt) * TILE); const HVX_Vector sc = Q6_Vhf_vcvt_VsfVsf(w[8], w[8]);
            for (uint32_t j = 0; j < 8u; j++) {
                const HVX_VectorPair p = Q6_W_vshuff_VVR(Q6_V_vror_VR(w[j], 32), w[j], -1);
                d[2u * j] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(Q6_V_lo_W(p)))), sc);
                d[2u * j + 1u] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(Q6_V_hi_W(p)))), sc);
            }
        }
    }
}
__attribute__((noinline)) /* keeps its place, and with it that of all loops behind it */
static void up_tiles(const struct sc3_pph *o, uint32_t tid) {
    const uint32_t b0 = 256u * tid / SC3_PPH_HVX, b1 = 256u * (tid + 1u) / SC3_PPH_HVX, sb = 8u * sc3_qk_tile_bytes(o->up_mode);
    for (uint32_t b = b0; b < b1; b++) { if (b + 2u < b1) l2f(o->up + (size_t)(b + 2u) * sb, 128u, 128u, sb / 128u); sc3_qk_tiles_f16(o->up_mode, o->up, 256u, NULL, b, b + 1u, o->vtcm); }
}
INL HVX_Vector high(HVX_Vector a) { for (int r = 64; r >= 2; r >>= 1) a = Q6_Vh_vmax_VhVh(a, Q6_V_vror_VR(a, r)); return a; }
/* add y to one stream of one token */
INL void add_stream(float *res, const __fp16 *y, float inj) {
    HVX_Vector *r = (HVX_Vector *)res; const HVX_Vector w = fl(inj);
    for (uint32_t i = 0; i < 32u; i++) { const HVX_VectorPair b = wide(((const HVX_Vector *)y)[i]); r[2u * i] = ADD(r[2u * i], MUL(Q6_V_lo_W(b), w)); r[2u * i + 1u] = ADD(r[2u * i + 1u], MUL(Q6_V_hi_W(b), w)); }
}
static int add_pair(const struct sc3_pph *o, uint32_t t, uint32_t n) {
    for (uint32_t k = t; k < t + 2u && k < n; k++) { float *r = o->res + (size_t)k * 8192u; const __fp16 *y = o->y + (size_t)k * 2048u; l2f(r, 128u, 128u, 256u); l2f(y, 128u, 128u, 32u); for (uint32_t s = 0; s < 4u; s++) add_stream(r + s * 2048u, y, o->inj[k * 32u + s]); }
    return 1;
}
/* the same for pair q by DMA: a slot has the residuals, y lies where a mix has weights */
INL __fp16 *add_y(const struct sc3_pph *o, uint32_t tid, uint32_t s) { return (__fp16 *)(o->vtcm + SC3_PPH_ADD_Y(tid * SC3_PPH_SLOTS + s)); }
static int load_add(const struct sc3_pph *o, dma_ring *r, uint32_t q, uint32_t tid, uint32_t s) {
    const uint32_t a = 2u * q, m = le(2u, o->M - a); l2f(o->inj + (size_t)a * 32u, 128u, 128u, m);
    if (!gg_push2d(r, (dma_addr_t)(uintptr_t)add_y(o, tid, s), (dma_addr_t)(uintptr_t)(o->y + (size_t)a * 2048u), 4096u, 4096u, 4096u, m)) return -41;
    const int rc = move_pair(o, r, 0u, o->M, q, slot(o, tid, s), 0); return rc < 0 ? rc : 1 + rc;
}
static __attribute__((noinline)) SC3_LOOP_PLACE void add_slot(const struct sc3_pph *o, uint32_t q, uint32_t tid, uint32_t s) {
    for (uint32_t k = 0; k < 2u && 2u * q + k < o->M; k++) for (uint32_t i = 0; i < 4u; i++) add_stream(slot(o, tid, s) + (size_t)k * 8192u + i * 2048u, add_y(o, tid, s) + k * 2048u, o->inj[(size_t)(2u * q + k) * 32u + i]);
}
/* Both tokens of a pair go side by side: line j of a stream has their channels 32 j to 32 j + 31, the first token's in the even halves, as the activations need them. */
INL HVX_Vector two_halves(float a, float b) { const __fp16 h[2] = { (__fp16)a, (__fp16)b }; int32_t w; memcpy(&w, h, 4); return Q6_V_vsplat_R(w); }
/* r0 and r1 += w0 y0 and w1 y1 (one stream; y NULL: nothing to add; line i of y is i ys + (i & hop) further); their sums of squares. The weights are taken as halves. */
/* A function of its own: inlined into pair_step the compiler overlaps the rounds of its loop further, and that form failed on the DSP in 4 of 10 passes over 87,095 tokens (wrong registers right
 * behind the loop: crashes, invalid values, once other results), wherever it lay and at a lower clock, too. The cause is not known; this form is the one the whole-number mix always had */
static __attribute__((noinline)) SC3_LOOP_PLACE void add_squares(HVX_Vector *restrict r0, HVX_Vector *restrict r1, const HVX_Vector *y0, const HVX_Vector *y1, uint32_t ys, uint32_t hop, float w0, float w1, float ss[2]) {
    HVX_Vector a = Q6_V_vzero(), b = a;
    if (y0) { const HVX_Vector w = two_halves(w0, w1); /* the hardware multiplies once a packet, and that limits this loop: so no second product for what rounding the weight left, at most 0.025 % */
        for (uint32_t i = 0; i < 32u; i++) { const HVX_VectorPair y = Q6_W_vshuff_VVR(y1[i * ys + (i & hop)], y0[i * ys + (i & hop)], -2), p = HMUL(Q6_V_lo_W(y), w), q = HMUL(Q6_V_hi_W(y), w); const uint32_t j = 2u * i;
            const HVX_Vector c0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p), r0[j]), c1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p), r1[j]), d0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(q), r0[j + 1u]), d1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(q), r1[j + 1u]);
            r0[j] = SF(c0); r1[j] = SF(c1); r0[j + 1u] = SF(d0); r1[j + 1u] = SF(d1); a = QADD(a, QADD(QMUL(c0, c0), QMUL(d0, d0))); b = QADD(b, QADD(QMUL(c1, c1), QMUL(d1, d1))); } }
    else for (uint32_t j = 0; j < 64u; j++) { a = QADD(a, Q6_Vqf32_vmpy_VsfVsf(r0[j], r0[j])); b = QADD(b, Q6_Vqf32_vmpy_VsfVsf(r1[j], r1[j])); }
    ss[0] = vsum(SF(a)); ss[1] = vsum(SF(b));
}
#define LINE(r0, r1, g, c0, c1) HF(QMUL(Q6_Vqf32_vmpy_VsfVsf(r1, g), c1), QMUL(Q6_Vqf32_vmpy_VsfVsf(r0, g), c0)) /* normalized */
#define LINE_SF(r0, r1, g, c0, c1) HF(Q6_Vqf32_vmpy_VsfVsf(SF(Q6_Vqf32_vmpy_VsfVsf(r1, g)), c1), Q6_Vqf32_vmpy_VsfVsf(SF(Q6_Vqf32_vmpy_VsfVsf(r0, g)), c0)) /* c0 and c1 as floats: qf32 factors kept in an array came back wrong from the stack */
/* tokens base + 2q and the next, in the slot at p, as activations of pass q / 16; missing ones are zero */
static int fill_pair(const struct sc3_pph *o, uint32_t base, uint32_t n, uint32_t q, float *slot_, uint32_t placed) {
    HVX_Vector *restrict t = act_of(o, q), *restrict r0 = (HVX_Vector *)slot_, *restrict r1 = r0 + 256;
    if (2u * q >= n) { for (uint32_t j = 0; j < 256u; j++) t[16u * j] = Q6_V_vzero(); return 1; }
    const uint32_t a = base + 2u * q, two = 2u * q + 1u < n; if (!two) for (uint32_t j = 0; j < 256u; j++) r1[j] = Q6_V_vzero();
    float *w = o->inj + a * 32u; const uint32_t ys = placed ? 16u : 1u; const HVX_Vector mag = Q6_Vh_vsplat_R(0x7FFF), *y0 = !o->y ? 0 : placed ? t + YLINE : (const HVX_Vector *)(o->y + (size_t)a * 2048u), *y1 = two ? y0 + 32u * ys : y0, *g = (const HVX_Vector *)(o->vtcm + SC3_PPH_GAM); HVX_Vector top = Q6_V_vzero();
    for (uint32_t s = 0; s < 4u; s++, t += 1024, r0 += 64, r1 += 64, g += 64) {
        float ss[2]; uint32_t b[2]; add_squares(r0, r1, y0, y1, ys, 0u, w[s], two ? w[32u + s] : 0.0f, ss); memcpy(b, ss, 8); if ((b[0] & 0x7F800000u) == 0x7F800000u || (b[1] & 0x7F800000u) == 0x7F800000u) return -55;
        const float c0 = 0.25f / __builtin_sqrtf(ss[0] / 2048.0f + o->eps), c1 = 0.25f / __builtin_sqrtf(ss[1] / 2048.0f + o->eps); w[4u + s] = c0; if (two) w[36u + s] = c1;
        const HVX_Vector q0 = QF(fl(c0)), q1 = QF(fl(c1));
        #pragma clang loop unroll_count(2)
        for (uint32_t j = 0; j < 64u; j++) { const HVX_Vector v = LINE(r0[j], r1[j], g[j], q0, q1); t[16u * j] = v; top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(v, mag)); }
    }
    return (Q6_R_vextract_VR(high(top), 0) & 0xFFFF) >= 0x7C00 ? -55 : 1; /* HMX does not hand infinities on */
}
static void down_mul(const struct sc3_pph *o, uint32_t p) { hmx_mul(o->vtcm + SC3_PPH_LO + (size_t)p * 9u * TILE, o->vtcm + SC3_PPH_ACT + (p & 1u) * SC3_PPH_ACT_B, o->vtcm, o->vtcm + SC3_PPH_BIAS, 1u, 9u, 256u); }
/* 32 tokens: a / (1 + exp(-a)) in place, and the scatter weights 2 / (1 + exp(-b)) */
static void mid_rows(const struct sc3_pph *o, uint32_t base, uint32_t n, uint32_t m) {
    HVX_Vector *t = (HVX_Vector *)(o->vtcm + SC3_PPH_LO + (size_t)m * 9u * TILE); const HVX_Vector *tab = (const HVX_Vector *)(o->vtcm + SC3_PPH_TAB), t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]);
    for (uint32_t i = 0; i < 128u; i += 2u) { HVX_Vector g[2]; gate_two(g, t + i, tab, t2); t[i] = times(t[i], g[0]); t[i + 1u] = times(t[i + 1u], g[1]); }
    const HVX_VectorPred four = Q6_Q_vsetq_R(16); l2f(o->inj + (size_t)(base + 32u * m) * 32u, 128u, 128u, 32u); /* the factors behind the weights stay */
    for (uint32_t r = 32u * m; r < le(n, 32u * m + 32u); r += 2u) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[128u + r % 32u / 2u]); HVX_Vector *d = (HVX_Vector *)(o->inj + (size_t)(base + r) * 32u);
        d[0] = Q6_V_vmux_QVV(four, over_gate(fl(2.0f), Q6_V_lo_W(w)), d[0]); if (r + 1u < n) d[1] = Q6_V_vmux_QVV(four, over_gate(fl(2.0f), Q6_V_hi_W(w)), d[1]); }
}
static void up_mul(const struct sc3_pph *o, uint32_t m) { hmx_mul(o->vtcm + SC3_PPH_GATE + (size_t)(m % SC3_PPH_NG) * 256u * TILE, o->vtcm + SC3_PPH_LO + (size_t)m * 9u * TILE, o->vtcm, o->vtcm + SC3_PPH_BIAS, 1u, 256u, 8u); }
static void emit_pair(const struct sc3_pph *o, uint32_t base, uint32_t n, uint32_t q, const float *slot_) {
    if (2u * q >= n) return;
    const HVX_Vector *t = (const HVX_Vector *)(o->vtcm + SC3_PPH_GATE + (size_t)(q / 16u % SC3_PPH_NG) * 256u * TILE) + q % 16u, *g = (const HVX_Vector *)(o->vtcm + SC3_PPH_GAM), *tab = (const HVX_Vector *)(o->vtcm + SC3_PPH_TAB), *r = (const HVX_Vector *)slot_;
    const uint32_t two = 2u * q + 1u < n; const float *w0 = o->inj + (size_t)(base + 2u * q) * 32u, *w1 = two ? w0 + 32 : w0; const HVX_Vector *r1 = r + 256, t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]); /* without a second token r1 holds anything */
    HVX_Vector *restrict x0 = (HVX_Vector *)(o->x + (size_t)(base + 2u * q) * 2048u), *restrict x1 = two ? x0 + 32 : (HVX_Vector *)(o->vtcm + SC3_PPH_NONE), f[8];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; i++) { f[i] = fl(w0[4u + i]); f[4u + i] = fl(w1[4u + i]); }
    for (uint32_t i = 0; i < 32u; i++) {
        HVX_Vector a0 = Q6_V_vzero(), b0 = a0, a1 = a0, b1 = a0;
        #pragma unroll
        for (uint32_t s = 0; s < 4u; s++) {
            const uint32_t j = 64u * s + 2u * i; const HVX_Vector z[2] = { t[j * 16u], t[(j + 1u) * 16u] }; HVX_Vector h[2]; gate_two(h, z, tab, t2);
            const HVX_VectorPair p = HMUL(LINE_SF(r[j], r1[j], g[j], f[s], f[4u + s]), h[0]), u = HMUL(LINE_SF(r[j + 1u], r1[j + 1u], g[j + 1u], f[s], f[4u + s]), h[1]);
            a0 = QADD(a0, Q6_V_lo_W(p)); b0 = QADD(b0, Q6_V_hi_W(p)); a1 = QADD(a1, Q6_V_lo_W(u)); b1 = QADD(b1, Q6_V_hi_W(u));
        }
        const HVX_VectorPair x = Q6_W_vdeal_VVR(HF(b1, a1), HF(b0, a0), -2); x0[i] = Q6_V_lo_W(x); x1[i] = Q6_V_hi_W(x);
    }
}
#ifdef SC3_PP_INT
#include "sc3_pp_hc_int.inc"
#endif
static int layout_ok(const struct sc3_pph *o) { return o->groups == 9u && !SC3_QK_ROW_SCALED(o->up_mode) && sc3_qk_tiles_ok(o->up_mode, 256u); }
#endif
/* ---- order ---- */
static inline uint32_t rounds(const struct sc3_pph *o) { return (o->M + SC3_PPH_ROUND - 1u) / SC3_PPH_ROUND; }
#ifdef SC3_PP_INT
#define INTS(o) ((o)->ints)
#else
#define INTS(o) 0u
#endif
#ifdef SC3_PP_SMALL
#define FEW(o) ((o)->few)
static int few_ok(const struct sc3_pph *o); static int few_k0(const struct sc3_pph *o);
#else
#define FEW(o) 0u
#endif
static inline uint32_t last(const struct sc3_pph *o) { return FEW(o) ? 1u : INTS(o) ? 2u : o->x ? 4u * rounds(o) : 1u; }
static inline uint32_t get(atomic_uint *a) { return atomic_load_explicit(a, memory_order_acquire); }
static inline uint32_t take(struct sc3_pph *o) { return atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed); }
#ifdef SC3_PP_SMALL
#include "sc3_pp_small.h"
#define SKIP(o) (FEW(o) && FEW_ASKED(SC3_FEW_QUICK)) /* the way for a few tokens does not know these counters, 8 KB */
#else
#define SKIP(o) 0
#endif
int sc3_pph_reset(struct sc3_pph *o) {
    if (!o->M || o->M > 16384u || (!o->x && !o->y) || (((uintptr_t)o->res | (uintptr_t)o->inj | (uintptr_t)o->y | (uintptr_t)o->x | (uintptr_t)o->vtcm) & 127u)) return -77;
    if (o->x || o->vtcm_size < SC3_PPH_VTCM) o->far = 0u;
    if (o->x && (o->vtcm_size < SC3_PPH_VTCM || (((uintptr_t)o->down | (uintptr_t)o->up | (uintptr_t)o->gamma) & 127u) || !layout_ok(o))) return -77;
#ifdef SC3_PP_INT
    o->ints = o->x && ints_ok(o) && INT_ON(2u); atomic_store(&o->low, 0u); atomic_store(&o->gates, 0u); atomic_store(&o->nmid, 0u); atomic_store(&o->nemit, 0u);
    for (uint32_t i = 0; i < 4u; i++) { atomic_store(&o->pass[i].in, 0u); atomic_store(&o->pass[i].mid, 0u); }
    for (uint32_t i = 0; i < 32u; i++) atomic_store(&o->out[i], 0u);
#ifdef SC3_PP_SMALL
    o->few = o->ints && o->keep && o->M <= SC3_PP_SMALL_M && few_ok(o) && FEW_ON(SC3_FEW_MIX2); if (o->few) o->k0 = few_k0(o);
    if (!o->few || o->carried > SC3_PPH_CARRY_U) o->carried = 0u; if (!o->carried) o->late = 0u; for (uint32_t i = 0; i < SC3_PPH_HVX; i++) atomic_store(&o->land[i].v, 0u); atomic_store(&o->nturn, 0u); atomic_store(&o->turned, 0u); atomic_store(&o->jobs, 0u); atomic_store(&o->there, 0u); atomic_store(&o->cols, 0u); atomic_store(&o->filled, 0u); atomic_store(&o->fmid, 0u); for (uint32_t i = 0; i < 64u; i++) atomic_store(&o->strips[i], 0u); memset(o->ft, 0, sizeof o->ft);
#endif
#endif
    atomic_store(&o->err, 0); atomic_store(&o->phase, 0u); atomic_store(&o->here, 0u); atomic_store(&o->next, 0u); atomic_store(&o->hmx, 0u);
    if (!SKIP(o)) for (uint32_t i = 0; i < SC3_PPH_ROUND / 32u; i++) atomic_store(&o->full[i].v, 0u);
#ifdef SC3_PP_SMALL
    if (FEW(o)) atomic_store(&o->next, o->carried); /* the first unit to load */
#endif
    memset(o->th, 0, sizeof o->th); return 0;
}
void sc3_pph_fail(struct sc3_pph *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
uint32_t sc3_pph_kind(const struct sc3_pph *o, uint32_t tid) { const uint32_t p = o->th[tid].phase; return p >= last(o) ? SC3_PPH_N : o->x ? p % 4u : SC3_PPH_ADD; }
/* The two phases that walk over the residuals. A thread takes pairs in order and works on them in that order, the next one already on its way.
 * No thread can block the others for good: the first unfinished pair is always some thread's current one, and all it waits for comes before it. */
static int pop_to(struct sc3_pph *o, dma_ring *r, uint32_t tid, uint32_t k) { int rc; while (o->th[tid].popped < k) { if ((rc = pop_one(r, tid))) return rc; o->th[tid].popped++; } return 0; }
/* ADD by DMA. One pair is worked on while the next one loads and the last one is stored; nobody waits for another thread */
static int add_far(struct sc3_pph *o, dma_ring *r, uint32_t tid) {
    __typeof__(&o->th[0]) h = &o->th[tid]; int rc;
    while (h->held < 2u && !h->end) {
        const uint32_t q = take(o), s = (h->cur + h->held) % SC3_PPH_SLOTS; if (2u * q >= o->M) { h->end = 1u; break; }
        if ((rc = pop_to(o, r, tid, h->out[s])) || (rc = load_add(o, r, q, tid, s)) < 0) return rc; /* what the slot held is stored first */
        h->pushed += (uint32_t)rc; h->in[s] = h->pushed; h->q[s] = q; h->held++;
    }
    if (!h->held) return (rc = pop_to(o, r, tid, h->pushed)) ? rc : 2; /* others read the residuals next */
    const uint32_t s = h->cur; if ((rc = pop_to(o, r, tid, h->in[s]))) return rc;
    add_slot(o, h->q[s], tid, s); if ((rc = store_pair(o, r, 0u, o->M, h->q[s], tid, s)) < 0) return rc;
    h->pushed += (uint32_t)rc; h->out[s] = h->pushed; h->cur = (s + 1u) % SC3_PPH_SLOTS; h->held--; return 1;
}
static inline int in_use(uint32_t p, uint32_t done) { return p >= 2u && done < p - 1u; } /* the buffer of pass p still holds one that is not multiplied */
static int pair_step(struct sc3_pph *o, dma_ring *r, uint32_t tid, uint32_t base, uint32_t n, uint32_t np, int down) {
    uint32_t *held = &o->th[tid].held, *cur = &o->th[tid].cur, *in = o->th[tid].in, *out = o->th[tid].out, *pushed = &o->th[tid].pushed; int rc;
    while (*held < 2u && !o->th[tid].end) {
        const uint32_t q = take(o), s = (*cur + *held) % SC3_PPH_SLOTS; if (q >= 16u * np) { o->th[tid].end = 1u; break; }
        SC3_PPH_PART(o, tid, SC3_PPH_D_FREE, rc = pop_to(o, r, tid, out[s])); if (rc) return rc; /* its last pair is stored */
        const uint32_t y = down && o->y != NULL, pl = y && !in_use(q / 16u, get(&o->hmx));
        SC3_PPH_PART(o, tid, SC3_PPH_D_QUEUE, rc = load_pair(o, r, base, n, q, tid, s, y, pl)); if (rc < 0) return rc;
        o->th[tid].placed[s] = pl;
#ifdef SC3_PP_PROF
        if (o->pf) o->pf[tid][SC3_PPH_D_PLACED] += pl && 2u * q < n;
#endif
        *pushed += (uint32_t)rc; in[s] = *pushed; o->th[tid].q[s] = q; ++*held;
    }
    if (!*held) { SC3_PPH_PART(o, tid, SC3_PPH_D_LAST, rc = pop_to(o, r, tid, *pushed)); if (rc) return rc; /* the next phase reads what this one stored */
        memset(o->th[tid].q, 0, sizeof o->th[tid] - offsetof(__typeof__(o->th[0]), q)); return 2; }
    const uint32_t s = *cur, q = o->th[tid].q[s], p = q / 16u, done = get(&o->hmx);
    if (down ? in_use(p, done) : done <= p) return 0; /* down: the buffer's last pass is multiplied; up: the gates are there */
    SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD + !down, rc = pop_to(o, r, tid, in[s])); if (rc) return rc;
    if (down) { SC3_PPH_PART(o, tid, SC3_PPH_D_FILL, rc = fill_pair(o, base, n, q, slot(o, tid, s), o->th[tid].placed[s])); if (rc < 0) return rc; SC3_PPH_PART(o, tid, SC3_PPH_D_STORE, rc = store_pair(o, r, base, n, q, tid, s)); if (rc < 0) return rc; *pushed += (uint32_t)rc; out[s] = *pushed; }
    else SC3_PPH_PART(o, tid, SC3_PPH_D_EMIT, emit_pair(o, base, n, q, slot(o, tid, s)));
    RELEASE(&o->full[p].v); atomic_fetch_add_explicit(&o->full[p].v, 1u, memory_order_release); *cur = (s + 1u) % SC3_PPH_SLOTS; --*held; return 1;
}
#ifdef SC3_PP_INT
/* the next of *a below lim, or lim */
static inline uint32_t claim(atomic_uint *a, uint32_t lim) { uint32_t v = atomic_load_explicit(a, memory_order_relaxed); while (v < lim && !atomic_compare_exchange_weak_explicit(a, &v, v + 1u, memory_order_relaxed, memory_order_relaxed)); return v < lim ? v : lim; }
static inline void set(atomic_uint *a, uint32_t v) { RELEASE(a); atomic_store_explicit(a, v, memory_order_release); }
/* the matrix unit: the second product as soon as its inputs are there, else the first */
static int unit_step(struct sc3_pph *o, uint32_t np) {
    const uint32_t g = get(&o->gates), l = get(&o->low); if (g == np) return 2;
    if (g < l && get(&o->pass[g % 4u].mid) == g + 1u) { up1(o, g); SYNC(); set(&o->gates, g + 1u); return 1; }
    if (l < np && get(&o->pass[l % 4u].in) == 16u * (l / 4u + 1u)) { down1(o, l); SYNC(); set(&o->low, l + 1u); return 1; }
    return 0;
}
/* a vector thread: step 2, step 3, then step 1 of its own pairs, whose residuals it loads and stores as pair_step does */
static int one_step(struct sc3_pph *o, dma_ring *r, uint32_t tid, uint32_t np) {
    const uint32_t ns = tid + 1u == SC3_PPH_HVX ? 2u : 3u, all = 16u * np; uint32_t *held = &o->th[tid].held, *cur = &o->th[tid].cur, *in = o->th[tid].in, *out = o->th[tid].out, *pushed = &o->th[tid].pushed, k, lim; int rc;
    lim = get(&o->low); if ((k = claim(&o->nmid, lim)) < lim) { SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD + 1u, mid_int(o, k)); set(&o->pass[k % 4u].mid, k + 1u); return 1; }
    for (uint32_t turn = 0; turn < 2u; turn++) {
        if (*held < 1u + turn && !o->th[tid].end) { /* a thread without a pair loads one first; the second only when there is no step 3 to do: it may wait for a store */
            const uint32_t q = claim(&o->next, all), s = (*cur + *held) % ns; if (q == all) { o->th[tid].end = 1u; continue; }
            SC3_PPH_PART(o, tid, SC3_PPH_D_FREE, rc = pop_to(o, r, tid, out[s])); if (rc) return rc;
            SC3_PPH_PART(o, tid, SC3_PPH_D_QUEUE, rc = load1(o, r, q, tid, s)); if (rc < 0) return rc;
#ifdef SC3_PP_PROF
            if (o->pf) o->pf[tid][SC3_PPH_D_PLACED] += 2u * q < o->M;
#endif
            *pushed += (uint32_t)rc; in[s] = *pushed; o->th[tid].q[s] = q; ++*held; }
        if (!turn) { lim = 16u * get(&o->gates); if ((k = claim(&o->nemit, lim)) < lim) { SC3_PPH_PART(o, tid, SC3_PPH_D_EMIT, emit_int(o, k)); set(&o->out[k % 32u], k + 1u); return 1; } }
    }
    if (!*held) { if (atomic_load_explicit(&o->nemit, memory_order_relaxed) < all) return 0;
        SC3_PPH_PART(o, tid, SC3_PPH_D_LAST, rc = pop_to(o, r, tid, *pushed)); return rc ? rc : 2; }
    const uint32_t s = *cur, q = o->th[tid].q[s], p = q / 16u; if (q >= 32u && get(&o->out[q % 32u]) != q - 31u) return 0; /* its lines are still read */
    SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD, rc = pop_to(o, r, tid, in[s])); if (rc) return rc;
    SC3_PPH_PART(o, tid, SC3_PPH_D_FILL, rc = fill_int(o, q, tid, s)); if (rc < 0) return rc;
    SC3_PPH_PART(o, tid, SC3_PPH_D_STORE, rc = store1(o, r, q, tid, s)); if (rc < 0) return rc;
    *pushed += (uint32_t)rc; out[s] = *pushed; RELEASE(&o->pass[p % 4u].in); atomic_fetch_add_explicit(&o->pass[p % 4u].in, 1u, memory_order_release); *cur = (s + 1u) % ns; --*held; return 1;
}
#endif
#ifdef SC3_PP_SMALL
#include "sc3_pp_hc_few.inc"
#endif
#define TILES_DUE 3 /* the thread's share of up_tiles is what is left: sc3_pph_poll calls it, so that this large frame does not lie under the unpacking (sim-test/stack.py) */
/* one step of the thread's phase: 2 when it has nothing left there */
__attribute__((aligned(4096))) /* a fixed place: its long loops stay inside a page, none ends on a 128-byte line (sim-test/loops.py) */
static int step(struct sc3_pph *o, dma_ring *r, uint32_t tid, uint32_t phase) { STEP_PAD(); /* 32 bytes on, so that no loop ends on a line */
    if (!o->x) { if (tid == SC3_PPH_HVX) return 2; if (o->far) return add_far(o, r, tid); const uint32_t q = take(o); if (2u * q >= o->M) return 2; return add_pair(o, 2u * q, o->M); }
#ifdef SC3_PP_INT
#ifdef SC3_PP_SMALL
    if (o->few) return tid == SC3_PPH_HVX ? few_unit(o) : few_step(o, r, tid);
    if (o->ints && !phase && tid != SC3_PPH_HVX && small_ok(o)) return w_small(o, r, tid);
#endif
    if (o->ints) { const uint32_t np = (o->M + 31u) / 32u; return phase ? tid == SC3_PPH_HVX ? unit_step(o, np) : one_step(o, r, tid, np) : tid == SC3_PPH_HVX ? 2 : w_step(o, take(o)); }
#endif
    const uint32_t base = phase / 4u * SC3_PPH_ROUND, n = le(SC3_PPH_ROUND, o->M - base), mt = (n + 31u) / 32u;
    switch (phase % 4u) {
    case SC3_PPH_DOWN_W: if (tid < SC3_PPH_HVX) down_tiles(o, tid); return 2;
    case SC3_PPH_DOWN: { /* full[p]: pairs of pass p in place; hmx: passes multiplied */
        if (tid != SC3_PPH_HVX) return pair_step(o, r, tid, base, n, mt, 1);
        const uint32_t p = get(&o->hmx); if (p == mt) return 2; if (get(&o->full[p].v) != 16u) return 0;
        down_mul(o, p); SYNC(); atomic_store_explicit(&o->hmx, p + 1u, memory_order_release); return 1; }
    case SC3_PPH_MID: {
        if (tid == SC3_PPH_HVX) return 2;
        const uint32_t m = take(o); if (m < mt) { mid_rows(o, base, n, m); return 1; }
        return TILES_DUE; }
    default: { /* full[m]: pairs of tile row m stored */
        if (tid != SC3_PPH_HVX) return pair_step(o, r, tid, base, n, mt, 0);
        const uint32_t m = get(&o->hmx); if (m == mt) return 2; if (m >= SC3_PPH_NG && get(&o->full[m - SC3_PPH_NG].v) != 16u) return 0;
        up_mul(o, m); SYNC(); atomic_store_explicit(&o->hmx, m + 1u, memory_order_release); return 1; }
    }
}
int sc3_pph_poll(struct sc3_pph *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    uint32_t *p = &o->th[tid].phase, *there = &o->th[tid].there; const uint32_t now = get(&o->phase);
    if (*there) { if (now == *p) return 0; *p = now; *there = 0u; }
    if (*p == last(o)) return 2;
    rc = step(o, r, tid, *p); if (rc == TILES_DUE) { up_tiles(o, tid); rc = 2; }
    if (rc < 0) { sc3_pph_fail(o, rc); return rc; }
    if (rc != 2) return rc;
    *there = 1u; SYNC();
    if (atomic_fetch_add_explicit(&o->here, 1u, memory_order_acq_rel) == SC3_PPH_HVX) { /* the last one clears the counters for the next phase */
        atomic_store_explicit(&o->next, 0u, memory_order_relaxed); atomic_store_explicit(&o->hmx, 0u, memory_order_relaxed);
        for (uint32_t i = 0; i < SC3_PPH_ROUND / 32u; i++) atomic_store_explicit(&o->full[i].v, 0u, memory_order_relaxed);
        atomic_store_explicit(&o->here, 0u, memory_order_relaxed); atomic_store_explicit(&o->phase, now + 1u, memory_order_release);
    }
    return 1;
}
