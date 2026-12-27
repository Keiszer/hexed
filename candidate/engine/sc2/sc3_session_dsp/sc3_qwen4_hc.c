/* See sc3_qwen4_hc.h. DSP-only. */
#include "sc3_qwen4_hc.h"
#include "elem_hvx.h"
#ifndef SC3_OLD_SHIFT /* before v81 some functions are longer (sc3_chip_old.h), and a long loop then ends on a 128-byte line: n * 32 bytes of nop in front (sim-test/loop-starts.py). Nothing on v81 */
#if defined SC3_ALIGN128 && __HVX_ARCH__ < 81
#define SC3_OLD_SHIFT(n) __asm__ __volatile__(".rept 8 * " #n "\n{ nop }\n.endr");
#else
#define SC3_OLD_SHIFT(n)
#endif
#endif
#include <string.h>

#define SF(q)      Q6_Vsf_equals_Vqf32(q)
#define MUL(a, b)  Q6_Vqf32_vmpy_VsfVsf(a, b)
#define ADDQ(a, b) Q6_Vqf32_vadd_Vqf32Vqf32(a, b)
#define ADDS(a, b) SF(Q6_Vqf32_vadd_VsfVsf(a, b))
#define COLS       32u /* tile columns per thread */
#define CHUNK      8u  /* tile columns per DMA transfer */

static inline HVX_Vector splat_sf(float f) { int32_t b; memcpy(&b, &f, 4); return Q6_V_vsplat_R(b); }
static inline int bad_f32(float x) { uint32_t u; memcpy(&u, &x, 4); return (u & 0x7F800000u) == 0x7F800000u; }

/* Weighted sum of one tile: 32 columns, one lane per row, times the row scales. */
static inline HVX_Vector tile_sum(const HVX_Vector *t, const int32_t *x) {
    HVX_Vector q = Q6_V_vzero();
    for (uint32_t v = 0; v < 8u; v++) {
        HVX_VectorPair h = Q6_Wh_vunpack_Vb(t[v]);
        HVX_VectorPair a = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), b = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
        HVX_Vector p0 = MUL(Q6_Vsf_equals_Vw(Q6_V_lo_W(a)), Q6_V_vsplat_R(x[4u * v]));
        HVX_Vector p1 = MUL(Q6_Vsf_equals_Vw(Q6_V_hi_W(a)), Q6_V_vsplat_R(x[4u * v + 1u]));
        HVX_Vector p2 = MUL(Q6_Vsf_equals_Vw(Q6_V_lo_W(b)), Q6_V_vsplat_R(x[4u * v + 2u]));
        HVX_Vector p3 = MUL(Q6_Vsf_equals_Vw(Q6_V_hi_W(b)), Q6_V_vsplat_R(x[4u * v + 3u]));
        q = ADDQ(q, ADDQ(ADDQ(p0, p1), ADDQ(p2, p3)));
    }
    return SF(MUL(SF(q), t[8]));
}

int sc3_hc_down_worker(struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid) {
    const uint32_t G = j->groups, chunk = CHUNK * G * SC3_HC_TILE;
    const uint8_t *src = j->down + (uint64_t)tid * COLS * G * SC3_HC_TILE;
    HVX_Vector *part = (HVX_Vector *)(j->part + tid * SC3_HC_MAXG * 32u);
    for (uint32_t i = 0; i < COLS / CHUNK; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(vtcm + i * chunk), (dma_addr_t)(uintptr_t)(src + i * chunk), chunk)) return -41;

    const HVX_Vector *res = (const HVX_Vector *)(j->res + tid * 1024u), *gam = (const HVX_Vector *)(j->gamma + tid * 1024u);
    HVX_Vector *u = (HVX_Vector *)(j->u + tid * 1024u);
    HVX_Vector sq = Q6_V_vzero();
    for (uint32_t i = 0; i < COLS; i++) {
        HVX_Vector v = res[i];
        u[i] = SF(MUL(v, gam[i]));
        sq = ADDS(sq, SF(MUL(v, v)));
    }
    for (int s = 64; s >= 4; s >>= 1) sq = ADDS(sq, Q6_V_vror_VR(sq, s));
    float t[32] __attribute__((aligned(128)));
    *(HVX_Vector *)t = sq;
    j->ss[tid] = t[0];

    for (uint32_t g = 0; g < G; g++) part[g] = Q6_V_vzero();
    const int32_t *x = (const int32_t *)u;
    const HVX_Vector *w = (const HVX_Vector *)vtcm;
    for (uint32_t kt = 0; kt < COLS; kt++, x += 32) {
        if (kt % CHUNK == 0u && gg_pop_timeout(r, 2000000ull) < 0) return -41;
        for (uint32_t g = 0; g < G; g++, w += 9) part[g] = ADDS(part[g], tile_sum(w, x));
    }
    return 0;
}

int sc3_hc_down_finish(struct sc3_hc_job *j, float *inj_w) {
    float *lo = j->lo;
    for (uint32_t s = 0; s < 4u; s++) {
        const float ss = j->ss[2u * s] + j->ss[2u * s + 1u];
        if (bad_f32(ss)) return -55;
        j->scale[s] = 1.0f / __builtin_sqrtf(ss / 2048.0f + j->eps);
    }
    float inj[32] __attribute__((aligned(128)));
    for (uint32_t g = 0; g < j->groups; g++) {
        HVX_Vector a = Q6_V_vzero();
        for (uint32_t s = 0; s < 4u; s++) {
            const HVX_Vector *p = (const HVX_Vector *)(j->part + 2u * s * SC3_HC_MAXG * 32u);
            HVX_Vector two = ADDS(p[g], p[g + SC3_HC_MAXG]);
            a = ADDS(a, SF(MUL(two, splat_sf(j->scale[s] * 0.25f))));
        }
        if (g < 8u) ((HVX_Vector *)lo)[g] = SF(MUL(a, elem_sigmoid_hvx(a)));
        else *(HVX_Vector *)inj = a;
    }
    for (uint32_t i = 0; i < 256u; i++) if (bad_f32(lo[i])) return -55;
    for (uint32_t s = 0; s < 4u; s++) {
        inj_w[s] = 0.0f;
        if (j->groups > 8u) {
            if (bad_f32(inj[s])) return -55;
            inj_w[s] = 2.0f * elem_sigmoid_f32(inj[s]);
        }
    }
    return 0;
}

/* ---- up: Q6_K tiles of 32 rows x 32 columns (896 B) ----
 * vectors 0-3: low nibbles, 4-5: high bit pairs, 6-7: fp16 scales of columns
 * 0-15 and 16-31. A word lane holds four neighbouring columns of one row. */
#define UP_TILE   896u
#define UP_STRIP  (8u * UP_TILE)
#define UP_STRIPS 32u
#define UP_CHUNK  8u /* strips per DMA transfer */

/* qf32 sum of 4 columns (bytes of w) times x[0..3] */
static inline HVX_Vector four_cols(HVX_Vector w, const int32_t *x) {
    HVX_Vector p0 = MUL(Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(w, 24), 24)), Q6_V_vsplat_R(x[0]));
    HVX_Vector p1 = MUL(Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(w, 16), 24)), Q6_V_vsplat_R(x[1]));
    HVX_Vector p2 = MUL(Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(w, 8), 24)), Q6_V_vsplat_R(x[2]));
    HVX_Vector p3 = MUL(Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(w, 24)), Q6_V_vsplat_R(x[3]));
    return ADDQ(ADDQ(p0, p1), ADDQ(p2, p3));
}
/* 16 columns: two nibble vectors and one bit-pair vector */
static inline HVX_Vector half_tile(HVX_Vector n0, HVX_Vector n1, HVX_Vector hi, const int32_t *x) {
    const HVX_Vector m4 = Q6_Vb_vsplat_R(15), m2 = Q6_Vb_vsplat_R(48), off = Q6_Vb_vsplat_R(32);
#define GRP(lo, h) Q6_Vb_vsub_VbVb(Q6_V_vor_VV(lo, Q6_V_vand_VV(h, m2)), off)
    HVX_Vector w0 = GRP(Q6_V_vand_VV(n0, m4), Q6_Vw_vasl_VwR(hi, 4));
    HVX_Vector w1 = GRP(Q6_Vub_vlsr_VubR(n0, 4), Q6_Vw_vasl_VwR(hi, 2));
    HVX_Vector w2 = GRP(Q6_V_vand_VV(n1, m4), hi);
    HVX_Vector w3 = GRP(Q6_Vub_vlsr_VubR(n1, 4), Q6_Vuw_vlsr_VuwR(hi, 2));
#undef GRP
    HVX_Vector a = ADDQ(four_cols(w0, x), four_cols(w1, x + 4));
    HVX_Vector b = ADDQ(four_cols(w2, x + 8), four_cols(w3, x + 12));
    return SF(ADDQ(a, b));
}

#ifdef SC3_QWEN4_QUASAR
/* Q8_0 strips (mode 753, 8 tiles): 8 int8 vectors per tile, vector k = columns
 * 16*(k%2) + 4*(k/2) + 0..3, then 64 B of fp16 scales per tile (even
 * halfwords rows 0-15, odd halfwords rows 16-31). */
#define UP8_STRIP 8704u
static __attribute__((noinline)) int up8_worker(const struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid) { SC3_OLD_SHIFT(1)
    const uint32_t chunk = UP_CHUNK * UP8_STRIP;
    const uint8_t *src = j->up + tid * UP_STRIPS * UP8_STRIP;
    for (uint32_t i = 0; i < UP_STRIPS / UP_CHUNK; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(vtcm + i * chunk), (dma_addr_t)(uintptr_t)(src + i * chunk), chunk)) return -41;
    const HVX_Vector sc = splat_sf(j->scale[tid / 2u] * 0.25f), lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1);
    const HVX_Vector *u = (const HVX_Vector *)(j->u + tid * 1024u);
    HVX_Vector *out = (HVX_Vector *)(j->gated + tid * 1024u);
    HVX_Vector *raw = j->gate ? (HVX_Vector *)(j->gate + tid * 1024u) : 0;
    for (uint32_t s = 0; s < UP_STRIPS; s++) {
        if (s % UP_CHUNK == 0u && gg_pop_timeout(r, 2000000ull) < 0) return -41;
        const HVX_Vector *t = (const HVX_Vector *)(vtcm + s * UP8_STRIP), *d = t + 64;
        const int32_t *x = (const int32_t *)j->lo;
        HVX_Vector a = Q6_V_vzero();
        for (uint32_t kt = 0; kt < 8u; kt++, t += 8, x += 32) {
            HVX_Vector h = d[kt >> 1]; if (kt & 1u) h = Q6_V_vror_VR(h, 64);
            HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(h);
            HVX_Vector dv = Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_lo_W(p), lo16), Q6_V_vror_VR(Q6_V_vand_VV(Q6_V_hi_W(p), lo16), 64));
            HVX_Vector b = SF(ADDQ(ADDQ(four_cols(t[0], x), four_cols(t[2], x + 4)), ADDQ(four_cols(t[4], x + 8), four_cols(t[6], x + 12))));
            __asm__ __volatile__("" ::: "memory"); /* one half at a time: a spilled qf32 loses bits */
            HVX_Vector c = SF(ADDQ(ADDQ(four_cols(t[1], x + 16), four_cols(t[3], x + 20)), ADDQ(four_cols(t[5], x + 24), four_cols(t[7], x + 28))));
            a = ADDS(a, SF(MUL(ADDS(b, c), dv)));
            __asm__ __volatile__("" ::: "memory");
        }
        if (raw) raw[s] = a;
        out[s] = SF(MUL(SF(MUL(u[s], elem_sigmoid_hvx(a))), sc));
    }
    return 0;
}
#endif
int sc3_hc_up_worker(const struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid) {
#ifdef SC3_QWEN4_QUASAR
    if (j->up8) return up8_worker(j, r, vtcm, tid);
#endif
    const uint32_t chunk = UP_CHUNK * UP_STRIP;
    const uint8_t *src = j->up + tid * UP_STRIPS * UP_STRIP;
    for (uint32_t i = 0; i < UP_STRIPS / UP_CHUNK; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(vtcm + i * chunk), (dma_addr_t)(uintptr_t)(src + i * chunk), chunk)) return -41;
    const HVX_Vector sc = splat_sf(j->scale[tid / 2u] * 0.25f), one = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector *u = (const HVX_Vector *)(j->u + tid * 1024u);
    HVX_Vector *out = (HVX_Vector *)(j->gated + tid * 1024u);
    HVX_Vector *raw = j->gate ? (HVX_Vector *)(j->gate + tid * 1024u) : 0;
    const HVX_Vector *t = (const HVX_Vector *)vtcm;
    for (uint32_t s = 0; s < UP_STRIPS; s++) {
        if (s % UP_CHUNK == 0u && gg_pop_timeout(r, 2000000ull) < 0) return -41;
        const int32_t *x = (const int32_t *)j->lo;
        HVX_Vector a = Q6_V_vzero();
        for (uint32_t kt = 0; kt < 8u; kt++, t += 7, x += 32) {
            HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(t[6], one);
            HVX_VectorPair d = Q6_W_vshuff_VVR(SF(Q6_V_hi_W(q)), SF(Q6_V_lo_W(q)), -4);
            a = ADDS(a, SF(MUL(half_tile(t[0], t[1], t[4], x), Q6_V_lo_W(d))));
            a = ADDS(a, SF(MUL(half_tile(t[2], t[3], t[5], x + 16), Q6_V_hi_W(d))));
        }
        if (raw) raw[s] = a;
        out[s] = SF(MUL(SF(MUL(u[s], elem_sigmoid_hvx(a))), sc));
    }
    return 0;
}

void sc3_hc_up_finish(const struct sc3_hc_job *j) {
    const HVX_Vector *g = (const HVX_Vector *)j->gated;
    HVX_Vector *x = (HVX_Vector *)j->x;
    for (uint32_t i = 0; i < 64u; i++) x[i] = ADDS(ADDS(g[i], g[64u + i]), ADDS(g[128u + i], g[192u + i]));
}

void sc3_hc_combine(float *res, const float *y, const float *inj_w) {
    HVX_Vector *p = (HVX_Vector *)res;
    const HVX_Vector *b = (const HVX_Vector *)y;
    for (uint32_t s = 0; s < 4u; s++) {
        const HVX_Vector w = splat_sf(inj_w[s]);
        for (uint32_t i = 0; i < 64u; i++, p++) *p = ADDS(*p, SF(MUL(b[i], w)));
    }
}
