/* sc3_qk_act with vectors all the way (SC3_QK_ACT_FAST, default off): the same bytes for less work. Part of sc3_quasar_kern.c.
 * The other way takes every tile's largest value and every word of the rounded inputs out of a vector register through memory into a scalar one and back, and divides twice a tile, one
 * tile after the other. Here the eight largest values leave the vectors together, eight divisions run side by side, and words are spread by vdelta.
 * For the formats with one scale per 32 inputs, except 747; the others go the other way. */
#ifndef ACT_BUG
#define ACT_BUG 0
#endif
/* 4 x 4 bytes of every 16 turned, by vdelta then vrdelta: tables [4] of sc3_pp_int.h */
static const uint8_t aw_turn_a[128] __attribute__((aligned(128))) = { 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15 };
static const uint8_t aw_turn_b[128] __attribute__((aligned(128))) = { 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12 };
/* 765 and 768: word k of a tile is its bytes k, 16 + k, 8 + k, 24 + k (made with sim-test/ppmoe/benes.py) */
static const uint8_t aw_765_a[128] __attribute__((aligned(128))) = { 0, 4, 8, 12, 17, 21, 25, 29, 2, 6, 10, 14, 19, 23, 27, 31, 4, 0, 12, 8, 21, 17, 29, 25, 6, 2, 14, 10, 23, 19, 31, 27, 0, 4, 8, 12, 17, 21, 25, 29, 2, 6, 10, 14, 19, 23, 27, 31, 4, 0, 12, 8, 21, 17, 29, 25, 6, 2, 14, 10, 23, 19, 31, 27, 0, 4, 8, 12, 17, 21, 25, 29, 2, 6, 10, 14, 19, 23, 27, 31, 4, 0, 12, 8, 21, 17, 29, 25, 6, 2, 14, 10, 23, 19, 31, 27, 0, 4, 8, 12, 17, 21, 25, 29, 2, 6, 10, 14, 19, 23, 27, 31, 4, 0, 12, 8, 21, 17, 29, 25, 6, 2, 14, 10, 23, 19, 31, 27 };
static const uint8_t aw_765_b[128] __attribute__((aligned(128))) = { 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28, 0, 20, 8, 28 };
static const uint8_t aw_id[128] __attribute__((aligned(128))) = { /* vdelta: with every byte xor 4 k, word k everywhere */
#define A4(n) n, n, n, n
#define A16(n) A4(n), A4(n + 4), A4(n + 8), A4(n + 12)
    A16(0), A16(16), A16(32), A16(48), A16(64), A16(80), A16(96), A16(112) };
#undef A4
#undef A16
INL HVX_Vector aw_ctl(uint32_t k) { return Q6_V_vxor_VV(*(const HVX_Vector *)aw_id, Q6_Vb_vsplat_R((int)(4u * k))); }
INL HVX_Vector aw_fold(HVX_Vector a, HVX_Vector b, const int sum) { const HVX_VectorPair w = Q6_W_vshuff_VVR(b, a, -4); return sum ? Q6_Vw_vadd_VwVw(Q6_V_lo_W(w), Q6_V_hi_W(w)) : Q6_Vw_vmax_VwVw(Q6_V_lo_W(w), Q6_V_hi_W(w)); }
/* word i: the largest (or the sum) of vector i's words */
INL HVX_Vector aw_eight(const HVX_Vector *v, const int sum) {
    HVX_Vector a[4], b[2], c;
    _Pragma("unroll") for (int i = 0; i < 4; i++) a[i] = aw_fold(v[i], v[i + 4], sum);
    _Pragma("unroll") for (int i = 0; i < 2; i++) b[i] = aw_fold(a[i], a[i + 2], sum);
    c = aw_fold(b[0], b[1], sum);
    _Pragma("unroll") for (int s = 64; s >= 32; s >>= 1) { const HVX_Vector r = Q6_V_vror_VR(c, s); c = sum ? Q6_Vw_vadd_VwVw(c, r) : Q6_Vw_vmax_VwVw(c, r); }
    return c; /* words 0 to 7: vectors 0 to 7 */
}
/* scale_of for eight tiles side by side: 127 / a and a / 127, rounded as a division is: a quotient within one last place and one correction with the exact remainder (fused products).
 * Only where nothing comes near the ends of the range; else one by one as before. */
INL int aw_scales(const uint32_t *t, float *is, float *s) {
    uint32_t lo = 0xFFFFFFFFu, hi = 0u; for (int i = 0; i < 8; i++) { if (t[i] < lo) lo = t[i]; if (t[i] > hi) hi = t[i]; }
    if (lo < 0x22000000u || hi > 0x5D000000u) { int bad = 0; for (int i = 0; i < 8; i++) bad |= scale_of(t[i], is + i, s + i); return bad; } /* below 1.7e-18, above 5.8e17 */
    float a[8], y[8], q[8], e[8]; const float c = 127.0f, r = 0.007874015748031496f, one = 1.0f;
#define AW _Pragma("unroll") for (int i = 0; i < 8; i++)
    AW { memcpy(&a[i], &t[i], 4); const uint32_t g = 0x7EF311C7u - t[i]; memcpy(&y[i], &g, 4); }
    #pragma unroll
    for (int n = 0; n < 4; n++) { AW e[i] = Q6_R_sfmpynac_RR(one, a[i], y[i]); AW y[i] = Q6_R_sfmpyacc_RR(y[i], e[i], y[i]); }
    AW q[i] = Q6_R_sfmpy_RR(c, y[i]); AW e[i] = Q6_R_sfmpynac_RR(c, a[i], q[i]); AW is[i] = Q6_R_sfmpyacc_RR(q[i], e[i], y[i]);
    AW q[i] = Q6_R_sfmpy_RR(a[i], r); AW e[i] = Q6_R_sfmpynac_RR(a[i], c, q[i]); AW s[i] = Q6_R_sfmpyacc_RR(q[i], e[i], r);
#undef AW
    return 0;
}
/* a block's eight tiles: rounded inputs as words to w, the scales to sc. 0, or -55 for Inf and NaN */
INL int aw_quant(const HVX_Vector *xv, HVX_Vector *w, HVX_Vector *sc) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x7fffffff); uint32_t t[32] __attribute__((aligned(128))); float is[32] __attribute__((aligned(128))), s[32] __attribute__((aligned(128)));
    _Pragma("unroll") for (int i = 0; i < 8; i++) w[i] = AND(xv[i], mask);
    *(HVX_Vector *)t = aw_eight(w, 0);
    if (aw_scales(t, is, s)) return -55;
    const HVX_Vector isv = *(const HVX_Vector *)is, sv = *(const HVX_Vector *)s;
    _Pragma("unroll") for (int i = 0; i < 8; i++) { const HVX_Vector c = aw_ctl(ACT_BUG == 1 ? (i ^ (i == 5)) : i); sc[i] = Q6_V_vdelta_VV(sv, c); w[i] = Q6_V_vdelta_VV(isv, c); }
    _Pragma("unroll") for (int i = 0; i < 8; i++) w[i] = quant(xv[i], w[i]);
    return 0;
}
static int act_fast_ok(uint32_t mode) { mode = canon(mode); return act_s32(mode) && !act_fp16(mode) && mode != 747u && mode != 743u && mode != 741u && mode != 742u; }
static __attribute__((noinline)) int act_fast(uint32_t mode, const float *x, uint8_t *act, uint32_t b0, uint32_t b1) {
    mode = canon(mode); const uint32_t av = av_of(mode), nx = xv_of(mode); const int turn = mode == 750u || mode == 751u || (mode == 757u && ACT_BUG != 5) ? 1 : mode == 765u && ACT_BUG != 5 ? 2 : 0, o740 = act_ord740(mode);
    const HVX_Vector one = Q6_Vb_vsplat_R(1);
    for (uint32_t b = b0; b < b1; b++) {
        const HVX_Vector *xv = (const HVX_Vector *)(x + b * 256u); HVX_Vector *o = (HVX_Vector *)act + (uint64_t)b * av, *sc = o + 64u + nx, w[8], q[2];
        if (aw_quant(xv, w, sc) && ACT_BUG != 4) return -55;
        _Pragma("unroll") for (int i = 0; i < 2; i++) { const HVX_Vector *p = w + 4 * i; q[i] = Q6_Vb_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(p[3], p[2]), Q6_Vh_vpack_VwVw_sat(p[1], p[0])); }
        HVX_Vector z[2]; const HVX_Vector *in = q;
        if (turn) { _Pragma("unroll") for (int i = 0; i < 2; i++) z[i] = Q6_V_vrdelta_VV(Q6_V_vdelta_VV(q[i], *(const HVX_Vector *)(turn == 2 ? aw_765_a : aw_turn_a)), *(const HVX_Vector *)(turn == 2 ? aw_765_b : aw_turn_b)); in = z; }
        #pragma unroll
        for (uint32_t k = 0; k < 32u; k++) { const uint32_t to = o740 ? (k & ~7u) + ((k & 3u) << 1) + ((k >> 2) & 1u) : k; const HVX_Vector c = aw_ctl(k); o[to ^ (ACT_BUG == 2 && k > 29u)] = Q6_V_vdelta_VV(in[0], c); o[32u + to] = Q6_V_vdelta_VV(in[1], c); }
        if (!nx) continue;
        HVX_Vector y[2]; _Pragma("unroll") for (int i = 0; i < 2; i++) { y[i] = Q6_Vw_vrmpy_VbVb(q[i], one); y[i] = Q6_Vw_vadd_VwVw(y[i], Q6_V_vror_VR(y[i], 4)); y[i] = Q6_Vw_vadd_VwVw(y[i], Q6_V_vror_VR(y[i], 8)); } /* word 4 k: the sum of columns 16 k to 16 k + 15 */
        if (mode == 740u) { 
            #pragma unroll
            for (uint32_t k = 0; k < 16u; k++) { const HVX_Vector v = Q6_V_vdelta_VV(y[k >> 3], aw_ctl(4u * (k & 7u))); o[64u + k] = Q6_Vw_vsub_VwVw(Q6_V_vzero(), Q6_Vw_vasl_VwR(v, (k & 1u) ? (ACT_BUG == 3 ? 4 : 5) : 2)); }
            continue; }
        int32_t a[8]; { int32_t m[64] __attribute__((aligned(128))); ((HVX_Vector *)m)[0] = Q6_Vw_vadd_VwVw(y[0], Q6_V_vror_VR(y[0], 16)); ((HVX_Vector *)m)[1] = Q6_Vw_vadd_VwVw(y[1], Q6_V_vror_VR(y[1], 16)); for (int i = 0; i < 8; i++) a[i] = m[8 * i]; } /* sums of 32 */
        if (act_plain_sums(mode) && !ACT_MIN(mode)) { for (uint32_t i = 0; i < 8u; i++) o[64u + i] = Q6_V_vsplat_R(a[i]); continue; }
        float p[8], top = 0.0f, s[8]; for (uint32_t i = 0; i < 8u; i++) { const int32_t v = Q6_R_vextract_VR(sc[i], 0); memcpy(&s[i], &v, 4); } for (uint32_t i = 0; i < 8u; i++) { p[i] = (float)a[i] * s[i]; const float m = p[i] < 0.0f ? -p[i] : p[i]; if (m > top) top = m; }
        if (mode == 733u) { const float f = top < 1e-30f ? 0.0f : 2097152.0f / top; for (uint32_t i = 0; i < 8u; i++) { const float v = p[i] * f; o[64u + i] = Q6_V_vsplat_R((int32_t)(v < 0.0f ? v - 0.5f : v + 0.5f)); } sc[8] = vsf(top / 2097152.0f); continue; }
        { /* 752: three digits, as in sc3_qk_act */
            static const uint8_t slot[4] = { 0, 2, 1, 3 }; const float f = top < 1e-30f ? 0.0f : 1048576.0f / top;
            for (uint32_t v = 0; v < 2u; v++) { uint32_t d[3] = { 0, 0, 0 };
                for (uint32_t i = 0; i < 4u; i++) { const float g = p[4u * v + slot[i]] * f; const int32_t e = (int32_t)(g < 0.0f ? g - 0.5f : g + 0.5f), h1 = (e + 64) >> 7, h2 = (h1 + 64) >> 7; d[0] |= (uint32_t)(uint8_t)h2 << (8u * i); d[1] |= (uint32_t)(uint8_t)(h1 - 128 * h2) << (8u * i); d[2] |= (uint32_t)(uint8_t)(e - 128 * h1) << (8u * i); }
                for (uint32_t k = 0; k < 3u; k++) o[64u + 3u * v + k] = Q6_V_vsplat_R((int32_t)d[k]); }
            sc[8] = vsf(top / 1048576.0f); }
    }
    return 0;
}
