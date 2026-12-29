/* Faster hyper-connection multiplies (SC3_QWEN4_HC_OPT, default off): the jobs, packed weights and results of
 * sc3_qwen4_hc.c, with integer math in place of one float multiply per weight.
 * Every 32 inputs are rounded to 16-bit numbers q with their own scale (steps of 1/32512 of the largest), and
 * q = 256*hi + lo with both bytes signed. A byte multiply takes unsigned weights, so signed ones get +128 (w ^ 0x80),
 * and 128 (or 32 for 6-bit weights) times the sum of q is taken off again. The sums are exact: at most
 * 32 * 255 * 32512 < 2^31. Only the rounding of the inputs and the float scales differ from the float version.
 * All float math is IEEE single: no qf32 value is ever stored. Built with -fno-lto, like sc3_qwen4_hc.c. */
#include "sc3_qwen4_hc.h"
#include "elem_hvx.h"
#include "elem_hvx4.h"
#include <hexagon_protos.h>
#include <string.h>

#define INL static inline __attribute__((always_inline))
#define ADD Q6_Vsf_vadd_VsfVsf
#define MUL Q6_Vsf_vmpy_VsfVsf
#define DOT(acc, w, x) acc = Q6_Vw_vrmpyacc_VwVubRb(acc, w, x)
#define COLS  32u /* tile columns per thread */
#define CHUNK 2u  /* tile columns, or strips, per DMA transfer: small, so that work starts early */

struct q16 { int8_t hi[1024], lo[1024]; int32_t sum[32]; float scale[32]; } __attribute__((aligned(128)));

/* n (a multiple of 4) groups of 32 floats. A group whose largest value is under 1e-30 becomes zero. */
static void quant16(const HVX_Vector *x, uint32_t n, struct q16 *o) {
    const HVX_Vector sign = Q6_V_vsplat_R((int32_t)0x80000000), half = elem_splatf(0.5f), tiny = elem_splatf(1e-30f), r = Q6_V_vsplat_R(128);
    for (uint32_t i = 0; i < n; i += 4u) {
        HVX_Vector q[4], h[4];
        for (uint32_t k = 0; k < 4u; k++) {
            HVX_Vector v = x[i + k], m = Q6_Vsf_vabs_Vsf(v);
            #pragma unroll
            for (int s = 64; s >= 4; s >>= 1) m = Q6_Vsf_vfmax_VsfVsf(m, Q6_V_vror_VR(m, s));
            const HVX_VectorPred ok = Q6_Q_vcmp_gt_VsfVsf(m, tiny);
            const HVX_Vector inv = Q6_V_vand_QV(ok, MUL(elem_recip_hvx(m), elem_splatf(32512.0f)));
            v = MUL(v, inv);
            q[k] = Q6_Vw_equals_Vsf(ADD(v, Q6_V_vor_VV(half, Q6_V_vand_VV(v, sign)))); /* nearest */
            h[k] = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(q[k], r), 8);
            HVX_Vector t = q[k];
            #pragma unroll
            for (int s = 64; s >= 4; s >>= 1) t = Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, s));
            o->sum[i + k] = Q6_R_vextract_VR(t, 0);
            const int32_t b = Q6_R_vextract_VR(MUL(m, elem_splatf(1.0f / 32512.0f)), 0);
            memcpy(&o->scale[i + k], &b, 4);
        }
        *(HVX_Vector *)(o->lo + 32u * i) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q[3], q[2]), Q6_Vh_vpacke_VwVw(q[1], q[0]));
        *(HVX_Vector *)(o->hi + 32u * i) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(h[3], h[2]), Q6_Vh_vpacke_VwVw(h[1], h[0]));
    }
}
INL HVX_Vector total(HVX_Vector hi, HVX_Vector lo, HVX_Vector off) { return Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(hi, 8), lo), off)); }

int sc3_hc_opt_down_worker(struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid) {
    const uint32_t G = j->groups, chunk = CHUNK * G * SC3_HC_TILE;
    const uint8_t *src = j->down + (uint64_t)tid * COLS * G * SC3_HC_TILE;
    HVX_Vector *part = (HVX_Vector *)(j->part + tid * SC3_HC_MAXG * 32u);
    for (uint32_t i = 0; i < COLS / CHUNK; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(vtcm + i * chunk), (dma_addr_t)(uintptr_t)(src + i * chunk), chunk)) return -41;

    const HVX_Vector *res = (const HVX_Vector *)(j->res + tid * 1024u), *gam = (const HVX_Vector *)(j->gamma + tid * 1024u);
    HVX_Vector *u = (HVX_Vector *)(j->u + tid * 1024u), sq = Q6_V_vzero();
    for (uint32_t i = 0; i < COLS; i++) { const HVX_Vector v = res[i]; u[i] = MUL(v, gam[i]); sq = ADD(sq, MUL(v, v)); }
    for (int s = 64; s >= 4; s >>= 1) sq = ADD(sq, Q6_V_vror_VR(sq, s));
    const int32_t b = Q6_R_vextract_VR(sq, 0); memcpy(&j->ss[tid], &b, 4);
    struct q16 q; quant16(u, COLS, &q);

    HVX_Vector acc[SC3_HC_MAXG];
    for (uint32_t g = 0; g < G; g++) acc[g] = Q6_V_vzero();
    const HVX_Vector flip = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector *w = (const HVX_Vector *)vtcm;
    for (uint32_t kt = 0; kt < COLS; kt++) {
        if (kt % CHUNK == 0u && gg_pop_timeout(r, 2000000ull) < 0) return -41;
        /* two shuffles of a pair turn 8 columns of 32 rows into words of columns 0 2 4 6 and 1 3 5 7 */
        const int64_t *h8 = (const int64_t *)(q.hi + 32u * kt), *l8 = (const int64_t *)(q.lo + 32u * kt);
        int32_t he[4], ho[4], le[4], lo[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) { he[k] = Q6_R_vtrunehb_P(h8[k]); ho[k] = Q6_R_vtrunohb_P(h8[k]); le[k] = Q6_R_vtrunehb_P(l8[k]); lo[k] = Q6_R_vtrunohb_P(l8[k]); }
        const HVX_Vector off = Q6_V_vsplat_R(q.sum[kt] << 7), sc = elem_splatf(q.scale[kt]);
        for (uint32_t g = 0; g < G; g++, w += 9) {
            HVX_Vector H = Q6_V_vzero(), L = Q6_V_vzero();
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(w[2 * k + 1], w[2 * k], -1);
                p = Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -1);
                const HVX_Vector e = Q6_V_vxor_VV(Q6_V_lo_W(p), flip), o = Q6_V_vxor_VV(Q6_V_hi_W(p), flip);
                DOT(H, e, he[k]); DOT(H, o, ho[k]); DOT(L, e, le[k]); DOT(L, o, lo[k]);
            }
            acc[g] = ADD(acc[g], MUL(MUL(total(H, L, off), w[8]), sc));
        }
    }
    for (uint32_t g = 0; g < G; g++) part[g] = acc[g];
    return 0;
}

/* Q8_0 strips (mode 753), see up8_worker in sc3_qwen4_hc.c */
#define UP8_STRIP 8704u
#define UP_STRIP  7168u /* Q6_K strips (mode 670): 8 tiles of 896 B */
#define UP_STRIPS 32u
#ifdef SC3_QWEN4_HC_EARLY /* also a body for sc3_hc_early_up; early (a constant): the caller has queued the weights */
INL int up_body(const struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid, const int early);
int sc3_hc_opt_up_worker(const struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid) { return up_body(j, r, vtcm, tid, 0); }
INL int up_body(const struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid, const int early) {
#define QUEUE_HERE if (!early)
#else
int sc3_hc_opt_up_worker(const struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid) {
#define QUEUE_HERE
#endif
#ifdef SC3_QWEN4_QUASAR
    const uint32_t up8 = j->up8;
#else
    const uint32_t up8 = 0;
#endif
    const uint32_t strip = up8 ? UP8_STRIP : UP_STRIP, chunk = CHUNK * strip;
    const uint8_t *src = j->up + tid * UP_STRIPS * strip;
    QUEUE_HERE for (uint32_t i = 0; i < UP_STRIPS / CHUNK; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(vtcm + i * chunk), (dma_addr_t)(uintptr_t)(src + i * chunk), chunk)) return -41;
    struct q16 q; quant16((const HVX_Vector *)j->lo, 8u, &q);
    int32_t s16[16]; /* 6-bit tiles have a scale per 16 columns, so they need the sum of each half */
    if (!up8) for (int k = 0; k < 16; k++) { int32_t t = 0; for (int i = 16 * k; i < 16 * k + 16; i++) t += 256 * q.hi[i] + q.lo[i]; s16[k] = t << 5; }
    const HVX_Vector sc = elem_splatf(j->scale[tid / 2u] * 0.25f), lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), flip = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector m4 = Q6_Vb_vsplat_R(15), m2 = Q6_Vb_vsplat_R(48);
    const HVX_Vector *u = (const HVX_Vector *)(j->u + tid * 1024u);
    HVX_Vector *out = (HVX_Vector *)(j->gated + tid * 1024u), *raw = j->gate ? (HVX_Vector *)(j->gate + tid * 1024u) : 0;
    for (uint32_t s = 0; s < UP_STRIPS; s++) {
        if (s % CHUNK == 0u && gg_pop_timeout(r, 2000000ull) < 0) return -41;
        const HVX_Vector *t = (const HVX_Vector *)(vtcm + s * strip), *d = t + 64;
        const int32_t *h = (const int32_t *)q.hi, *l = (const int32_t *)q.lo;
        HVX_Vector a = Q6_V_vzero();
        if (up8) for (uint32_t kt = 0; kt < 8u; kt++, t += 8, h += 8, l += 8) {
            HVX_Vector H = Q6_V_vzero(), L = Q6_V_vzero(), f = d[kt >> 1];
            #pragma unroll
            for (int k = 0; k < 8; k++) { const int c = 4 * (k & 1) + (k >> 1); const HVX_Vector w = Q6_V_vxor_VV(t[k], flip); DOT(H, w, h[c]); DOT(L, w, l[c]); }
            if (kt & 1u) f = Q6_V_vror_VR(f, 64);
            const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(f);
            const HVX_Vector dv = Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_lo_W(p), lo16), Q6_V_vror_VR(Q6_V_vand_VV(Q6_V_hi_W(p), lo16), 64));
            a = ADD(a, MUL(MUL(total(H, L, Q6_V_vsplat_R(q.sum[kt] << 7)), dv), elem_splatf(q.scale[kt])));
        } else for (uint32_t kt = 0; kt < 8u; kt++, t += 7, h += 8, l += 8) {
            const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(t[6]), dv = Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4);
            HVX_Vector two[2];
            #pragma unroll
            for (int k = 0; k < 2; k++) {
                const HVX_Vector n0 = t[2 * k], n1 = t[2 * k + 1], b = t[4 + k]; const int32_t *hh = h + 4 * k, *ll = l + 4 * k;
                const HVX_Vector w0 = Q6_V_vor_VV(Q6_V_vand_VV(n0, m4), Q6_V_vand_VV(Q6_Vw_vasl_VwR(b, 4), m2)), w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n0, 4), Q6_V_vand_VV(Q6_Vw_vasl_VwR(b, 2), m2));
                const HVX_Vector w2 = Q6_V_vor_VV(Q6_V_vand_VV(n1, m4), Q6_V_vand_VV(b, m2)), w3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n1, 4), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(b, 2), m2));
                HVX_Vector H = Q6_V_vzero(), L = Q6_V_vzero();
                DOT(H, w0, hh[0]); DOT(L, w0, ll[0]); DOT(H, w1, hh[1]); DOT(L, w1, ll[1]); DOT(H, w2, hh[2]); DOT(L, w2, ll[2]); DOT(H, w3, hh[3]); DOT(L, w3, ll[3]);
                two[k] = total(H, L, Q6_V_vsplat_R(s16[2u * kt + (uint32_t)k]));
            }
            a = ADD(a, MUL(ADD(MUL(two[0], Q6_V_lo_W(dv)), MUL(two[1], Q6_V_hi_W(dv))), elem_splatf(q.scale[kt])));
        }
        if (raw) raw[s] = a;
        out[s] = MUL(MUL(u[s], elem_sigmoid_hvx(a)), sc);
    }
    return 0;
}

/* sc3_hc_down_finish with its checks for non-finite values done on whole vectors. */
int sc3_hc_opt_down_finish(struct sc3_hc_job *j, float *inj_w) {
    const HVX_Vector ex = Q6_V_vsplat_R(0x7F800000);
    for (uint32_t s = 0; s < 4u; s++) {
        const float ss = j->ss[2u * s] + j->ss[2u * s + 1u];
        if ((elem_fbits(ss) & 0x7F800000u) == 0x7F800000u) return -55;
        j->scale[s] = 1.0f / __builtin_sqrtf(ss / 2048.0f + j->eps);
    }
    float inj[32] __attribute__((aligned(128)));
    HVX_Vector bad = Q6_V_vzero(), low[8]; /* 8 or 9 groups */
    for (uint32_t g = 0; g < j->groups; g++) {
        HVX_Vector a = Q6_V_vzero();
        for (uint32_t s = 0; s < 4u; s++) {
            const HVX_Vector *p = (const HVX_Vector *)(j->part + 2u * s * SC3_HC_MAXG * 32u);
            a = ADD(a, MUL(ADD(p[g], p[g + SC3_HC_MAXG]), elem_splatf(j->scale[s] * 0.25f)));
        }
        if (g < 8u) { low[g] = a; continue; }
        *(HVX_Vector *)inj = a; /* rows 4-31 are padding: zero */
        bad = Q6_V_vor_VV(bad, Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(a, ex), ex), -1));
    }
    for (uint32_t g = 0; g < 8u; g += 4u) { HVX_Vector y[4]; elem_sigmoid4_hvx(low + g, y);
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) { const HVX_Vector a = ((HVX_Vector *)j->lo)[g + k] = MUL(low[g + k], y[k]); bad = Q6_V_vor_VV(bad, Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(a, ex), ex), -1)); } }
    for (int s = 64; s >= 4; s >>= 1) bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, s));
    if (Q6_R_vextract_VR(bad, 0)) return -55;
    for (uint32_t s = 0; s < 4u; s++) inj_w[s] = j->groups > 8u ? 2.0f * elem_sigmoid_f32(inj[s]) : 0.0f;
    return 0;
}
#ifdef SC3_QWEN4_HC_EARLY
#include "sc3_qwen4_hc_early.inc"
#endif
#ifdef SC3_TWO_TOK
#include "sc3_qwen4_hc_two.inc"
#endif
