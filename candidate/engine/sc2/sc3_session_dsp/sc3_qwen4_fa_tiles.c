/* See sc3_qwen4_fa_tiles.h. */
#include "sc3_qwen4_fa_tiles.h"
#ifdef SC3_QWEN4_FA_TILES
#include <string.h>
#include "elem_hvx.h"
#include "sc3_pp_hvx.h"
#include "sc3_pp_hmx.h"
#ifndef SC3_V73_PAD /* v81: sc3_chip_old.h is not there */
#define SC3_V73_PAD(n)
#endif
#define LO(w) Q6_V_lo_W(w)
#define HI(w) Q6_V_hi_W(w)
#define H(x) Q6_Vh_vsplat_R(x)
/* ---- rows as tiles ---- */
/* row t of four at v (9 vectors) -> 4 vectors of halves. Its 256 bytes begin 32 t bytes into vector 2 t, its 8 scales are words 8 t to 8 t + 7 of vector 2 t + 2: nothing is read
 * as a number of its own, which from fast memory would stop the thread. */
INL void row_hf(const HVX_Vector *v, const int t, HVX_Vector *d) {
    HVX_Vector s = Q6_V_vror_VR(v[2 * t + 2], 32 * t); s = LO(Q6_W_vshuff_VVR(s, s, -4)); s = LO(Q6_W_vshuff_VVR(s, s, -4)); /* every scale four times */
    const HVX_VectorPair s8 = Q6_W_vshuff_VVR(s, s, -4), a = Q6_W_vshuff_VVR(LO(s8), LO(s8), -4), b = Q6_W_vshuff_VVR(HI(s8), HI(s8), -4); const HVX_Vector sc[4] = { LO(a), HI(a), LO(b), HI(b) }; /* sixteen times */
    #pragma unroll
    for (int i = 0; i < 2; i++) { const HVX_VectorPair h = Q6_Wh_vunpack_Vb(t ? Q6_V_valign_VVR(v[2 * t + i + 1], v[2 * t + i], 32 * t) : v[i]);
        #pragma unroll
        for (int k = 0; k < 2; k++) { const HVX_VectorPair w = Q6_Ww_vsxt_Vh(k ? HI(h) : LO(h)); const HVX_Vector f = sc[2 * i + k]; /* even and odd values; 32 neighbours have one scale */
            d[2 * i + k] = HF(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(HI(w)), f), Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(LO(w)), f)); } }
}
INL void put2(const HVX_Vector *a, const HVX_Vector *b, uint8_t *t) { /* two neighbouring rows: halves of both in turns, 32 values a tile */
    #pragma unroll
    for (int j = 0; j < 4; j++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(b[j], a[j], -2); *(HVX_Vector *)(t + 2 * j * TILE) = LO(w); *(HVX_Vector *)(t + (2 * j + 1) * TILE) = HI(w); }
}
void sc3_fat_arrange(const uint8_t *r, uint32_t n, uint32_t g, uint8_t *t) {
    const HVX_Vector *v = (const HVX_Vector *)r, z = Q6_V_vzero(); HVX_Vector a[4] = { z, z, z, z }, b[4] = { z, z, z, z }; t += g * 256u;
    if (n >= 4u) { row_hf(v, 0, a); row_hf(v, 1, b); put2(a, b, t); row_hf(v, 2, a); row_hf(v, 3, b); put2(a, b, t + 128); return; }
    if (n > 0u) row_hf(v, 0, a); if (n > 1u) row_hf(v, 1, b); put2(a, b, t); a[0] = a[1] = a[2] = a[3] = b[0] = b[1] = b[2] = b[3] = z;
    if (n > 2u) row_hf(v, 2, a); put2(a, b, t + 128);
}
int sc3_fat_query(const float *q, float scale, uint32_t j, uint8_t *t) {
    HVX_Vector a[8], bad = Q6_V_vzero(); const HVX_Vector f = fl(scale), ex = Q6_V_vsplat_R(0x7F800000);
    for (uint32_t i = 0; i < 8u; i++) { const float *x = q + 256u * i + 64u * j; const HVX_Vector u = MUL(elem_vload(x), f), v = MUL(elem_vload(x + 32), f); a[i] = pack(u, v);
        bad = Q6_V_vor_VV(bad, Q6_V_vor_VV(Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(u, ex), ex), -1), Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, ex), ex), -1))); }
    for (int s = 64; s >= 4; s >>= 1) bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, s));
    /* words (two neighbouring values) of 8 queries -> word k of all queries together: 8 vectors, each for four words */
    for (uint32_t s = 4u; s; s >>= 1) { HVX_Vector b[8]; for (uint32_t i = 0; i < 4u; i++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(a[i + 4u], a[i], -4); b[2u * i] = LO(w); b[2u * i + 1u] = HI(w); } for (uint32_t i = 0; i < 8u; i++) a[i] = b[i]; }
    for (uint32_t k = 0; k < 32u; k++) *(HVX_Vector *)(t + (size_t)(2u * j + k / 16u) * TILE + k % 16u * 128u) = Q6_V_vror_VR(a[k / 4u], (int)(k % 4u * 32u)); /* outputs 8 to 31 are nobody's */
    return Q6_R_vextract_VR(bad, 0) == 0;
}
/* ---- the matrix unit ---- */
void sc3_fat_scl(uint8_t *scl, uint32_t e) { *(HVX_Vector *)scl = Q6_V_vsplat_R((int32_t)(0x3C00u - (e << 10))); *(HVX_Vector *)(scl + 128) = Q6_V_vzero(); }
#ifdef SC3_PPM_SOFT_HMX
void sc3_fat_scores(uint8_t *const *s, const uint8_t *const *keys, const uint8_t *q, const uint8_t *scl, uint32_t n) { for (uint32_t i = 0; i < n; i++) hmx_mul(s[i], keys[i], q, scl, 1u, 1u, 8u); }
void sc3_fat_soft_sums(uint8_t *o, const uint8_t *const *w, const uint8_t *const *values, const uint8_t *scl, uint32_t n); /* the simulator's stand-in */
void sc3_fat_sums(uint8_t *o, const uint8_t *const *w, const uint8_t *const *values, const uint8_t *scl, uint32_t n) { sc3_fat_soft_sums(o, w, values, scl, n); }
#else
/* storing a result clears the accumulator again; one syncht at the end, before others are told */
#define PRODUCT(a, w, last) asm volatile("{ activation.hf = mxmem(%0, %1):deep\n weight.hf = mxmem(%2, %1) }" :: "r"(a), "r"(last), "r"(w) : "memory")
#define RESULT(o) asm volatile("mxmem(%0, %1):after.hf = acc" :: "r"(o), "r"(0u) : "memory")
void sc3_fat_scores(uint8_t *const *s, const uint8_t *const *keys, const uint8_t *q, const uint8_t *scl, uint32_t n) {
    asm volatile("bias = mxmem2(%0)" :: "r"(scl) : "memory"); asm volatile("mxclracc.hf" ::: "memory");
    for (uint32_t i = 0; i < n; i++) { PRODUCT(keys[i], q, 8u * TILE - 1u); RESULT(s[i]); }
    asm volatile("syncht" ::: "memory");
}
void sc3_fat_sums(uint8_t *o, const uint8_t *const *w, const uint8_t *const *values, const uint8_t *scl, uint32_t n) {
    asm volatile("bias = mxmem2(%0)" :: "r"(scl) : "memory"); asm volatile("mxclracc.hf" ::: "memory");
    for (uint32_t d = 0; d < 8u; d++) { for (uint32_t i = 0; i < n; i++) PRODUCT(w[i], values[i] + d * TILE, TILE - 1u); RESULT(o + d * TILE); }
    asm volatile("syncht" ::: "memory");
}
#endif
/* ---- scores -> weights ---- */
/* exp(v - top) of 64 halves as halves, top >= v: as in sc3_pp_fa.c */
INL HVX_Vector expn(HVX_Vector v, HVX_Vector top) {
    const HVX_Vector y = Q6_Vh_vcvt_Vhf(Q6_Vh_vadd_VhVh(Q6_Vh_vmin_VhVh(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(top, v)), H(0x3DC5))), H(0x4E00)), H(0x2800))); /* at most 24, times 1024 */
    const HVX_Vector f = Q6_Vh_vasl_VhR(y, 6), c = Q6_Vh_vsub_VhVh(H(15126), Q6_Vuh_vmpy_VuhVuh_rs16(f, H(2588))), b = Q6_Vh_vsub_VhVh(H((int16_t)45305), Q6_Vuh_vmpy_VuhVuh_rs16(f, c)), p = Q6_Vh_vsub_VhVh(H((int16_t)65531), Q6_Vuh_vmpy_VuhVuh_rs16(f, b)); /* 2^-f, times 65536 */
    const HVX_Vector big = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(H(13 << 10), Q6_V_vand_VV(y, H(0x7C00))), Q6_Vuh_vlsr_VuhR(p, 5));
    const HVX_Vector small = Q6_Vh_vlsr_VhVh(p, Q6_Vh_vsub_VhVh(Q6_Vuh_vlsr_VuhR(y, 10), H(8)));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(H(14 * 1024), y), big, small);
}
void sc3_fat_top(uint8_t *s, uint32_t n, HVX_Vector *top) {
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32), q64 = Q6_Q_vsetq_R(64); const HVX_Vector none = Q6_V_vsplat_R(SC3_FAT_NONE); HVX_Vector *v = (HVX_Vector *)s, m = *top;
    for (uint32_t k = 0; k < 4u; k++) { const HVX_Vector *a = v + 4u * k; /* rows 8 k + 0 to 7: words 0 to 7 of each vector, two rows of a query in a word */
        HVX_Vector x = Q6_V_vmux_QVV(q64, Q6_V_vmux_QVV(q32, a[0], Q6_V_vror_VR(a[1], 96)), Q6_V_vror_VR(Q6_V_vmux_QVV(q32, a[2], Q6_V_vror_VR(a[3], 96)), 64));
        const uint32_t r = 8u * k;
        if (r + 8u > n) { uint16_t keep[64] __attribute__((aligned(128))); for (uint32_t i = 0; i < 64u; i++) keep[i] = r + i / 16u * 2u + (i & 1u) < n ? 0xFFFFu : 0u; const HVX_Vector p = *(const HVX_Vector *)keep; x = Q6_V_vor_VV(Q6_V_vand_VV(x, p), Q6_V_vand_VV(none, Q6_V_vnot_V(p))); }
        v[k] = x; m = Q6_Vhf_vfmax_VhfVhf(m, x); }
    *top = m;
}
HVX_Vector sc3_fat_best(const HVX_Vector *top, uint32_t n) {
    HVX_Vector m = top[0]; for (uint32_t i = 1; i < n; i++) m = Q6_Vhf_vfmax_VhfVhf(m, top[i]);
    m = Q6_Vhf_vfmax_VhfVhf(m, Q6_V_vror_VR(m, 64)); m = Q6_Vhf_vfmax_VhfVhf(m, Q6_V_vror_VR(m, 32)); return Q6_Vhf_vfmax_VhfVhf(m, Q6_Vh_vshuffe_VhVh(m, Q6_Vh_vshuffo_VhVh(m, m)));
}
/* halves 1 and 2 of every four change places: vrdelta with the first, vdelta with the second */
static const uint8_t swap_a[8] = { 0, 0, 4, 4, 2, 2, 6, 6 }, swap_b[8] = { 0, 0, 0, 0, 2, 2, 2, 2 };
void sc3_fat_soft(uint8_t *s, HVX_Vector top, HVX_Vector *sum) {
    HVX_Vector sa, sb, t0 = Q6_V_vzero(), t1 = Q6_V_vzero(); { uint32_t a[2], b[2]; memcpy(a, swap_a, 8); memcpy(b, swap_b, 8); sa = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vsplat_R((int32_t)a[1]), Q6_V_vsplat_R((int32_t)a[0]), -4)); sb = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vsplat_R((int32_t)b[1]), Q6_V_vsplat_R((int32_t)b[0]), -4)); }
    { HVX_Vector *v = (HVX_Vector *)s, w[4];
        for (uint32_t k = 0; k < 4u; k++) { w[k] = expn(v[k], top); const HVX_VectorPair f = Q6_Wsf_vcvt_Vhf(w[k]); t0 = ADD(t0, LO(f)); t1 = ADD(t1, HI(f)); }
        /* a word has two rows of a query -> vector q / 2: a word has two queries of a row, the rows in order */
        const HVX_VectorPair x = Q6_W_vdeal_VVR(w[1], w[0], -8), y = Q6_W_vdeal_VVR(w[3], w[2], -8), e = Q6_W_vdeal_VVR(LO(y), LO(x), -8), o = Q6_W_vdeal_VVR(HI(y), HI(x), -8); const HVX_Vector z[4] = { LO(e), LO(o), HI(e), HI(o) };
        for (uint32_t k = 0; k < 4u; k++) v[k] = Q6_V_vdelta_VV(Q6_V_vrdelta_VV(z[k], sa), sb); }
    *sum = ADD(*sum, ADD(t0, t1));
}
int sc3_fat_out(const uint8_t *o, uint32_t n, uint32_t q, float f, const float *gate, float *pregate, float *gated) { SC3_V73_PAD(64)
    const HVX_Vector fv = fl(f), ex = Q6_V_vsplat_R(0x7F800000); HVX_Vector bad = Q6_V_vzero();
    for (uint32_t d = 0; d < 8u; d++) { HVX_Vector y = Q6_V_vzero();
        for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(((const HVX_Vector *)(o + (size_t)i * SC3_FAT_BLOCK + (size_t)d * TILE))[q / 2u]); y = ADD(y, q & 1u ? HI(w) : LO(w)); }
        y = MUL(y, fv); bad = Q6_V_vor_VV(bad, Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(y, ex), ex), -1));
        elem_vstore(pregate + 32u * d, y); elem_vstore(gated + 32u * d, MUL(y, elem_sigmoid_hvx(elem_vload(gate + 32u * d)))); }
    for (int s = 64; s >= 4; s >>= 1) bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, s));
    return Q6_R_vextract_VR(bad, 0) == 0;
}
#endif
