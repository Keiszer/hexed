/* sc3_qk_bytes for the steps of a few tokens (SC3_PP_SMALL), one strip: the same bytes, scales and sums, with less work around the loops. Included after sc3_fmt_bytes.inc.
 * There, 752, 753 and 646 spend more time on their factors than in the loop itself: 752 makes every tile's two numbers twice, for the largest weight and for the bytes, and all three make one tile's
 * after the other's, each waiting for the last result. Here 752 keeps the numbers in the places of their bytes from the first round to the second, and a block's tiles go side by side. */
#define EIGHT(t) _Pragma("unroll") for (uint32_t t = 0; t < 8u; t++)
#define FOUR(t) _Pragma("unroll") for (uint32_t t = 0; t < 4u; t++)
#define QMULF(a, b) Q6_Vqf32_vmpy_VsfVsf(a, b)
#define SFQ(a) Q6_Vsf_equals_Vqf32(a)
/* ib_four(ib_round(x)): the third byte of round(x) + 2^15, four times */
#define THIRD Q6_V_vsplat_R(0x01000302)
INL HVX_Vector ib_third(HVX_Vector w, HVX_Vector half, HVX_Vector third) { return Q6_V_vdelta_VV(Q6_Vw_vadd_VwVw(w, half), third); }
/* 1 / top and the scale, as ib_strip; f: what a weight is multiplied with, times 65,536 */
INL void ib_scale(HVX_Vector top, float div, HVX_Vector *scale, HVX_Vector *f) {
    top = VMAX(top, vsf(1e-30f)); HVX_Vector inv = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), top);
    for (int i = 0; i < 3; i++) inv = FMUL(inv, Q6_Vsf_vsub_VsfVsf(vsf(2.0f), FMUL(top, inv)));
    *scale = FMUL(top, vsf(div / 126.5f)); *f = FMUL(inv, vsf(126.5f * 65536.0f));
}
/* the bytes 0, 2, 1 and 3 of every word (ft_u8 for tiles 0 to 3) as floats */
INL void ib_u8x4(HVX_Vector *u, HVX_Vector s) { const HVX_Vector m = Q6_V_vsplat_R(255); u[0] = SF(AND(s, m)); u[1] = SF(AND(Q6_Vuw_vlsr_VuwR(s, 16), m)); u[2] = SF(AND(Q6_Vuw_vlsr_VuwR(s, 8), m)); u[3] = SF(Q6_Vuw_vlsr_VuwR(s, 24)); }
static __attribute__((noinline)) void ib_few_752(const uint8_t *s, uint32_t nb, uint32_t ord, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sum) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), f16 = vsf(16.0f), half = Q6_V_vsplat_R(32768), third = THIRD; const HVX_Vector *S = (const HVX_Vector *)(s + nb * 5120u); const uint8_t *dp = s + nb * 5632u; HVX_Vector tp[2] = { Q6_V_vzero(), Q6_V_vzero() }, f;
    for (uint32_t b = 0; b < nb; b++, S += 4, dp += 128) { const HVX_Vector raw = *(const HVX_Vector *)dp, d = fp16_sf(raw, lo16), dm = fp16_sf(Q6_V_vror_VR(raw, 64), lo16); HVX_Vector *o = out + (size_t)b * 128u;
        #pragma unroll
        for (uint32_t h = 0; h < 2u; h++) { HVX_Vector u[4], v[4], a[4], q[4], c[4], g[4]; ib_u8x4(u, S[h]); ib_u8x4(v, S[2u + h]);
            FOUR(t) a[t] = SFQ(QMULF(d, u[t]));
            FOUR(t) q[t] = QMULF(a[t], f16);
            FOUR(t) a[t] = SFQ(q[t]);
            FOUR(t) c[t] = SFQ(Q6_Vqf32_vsub_Vqf32Vqf32(q[t], QMULF(dm, v[t])));
            FOUR(t) { HVX_Vector *p = o + (4u * h + t) * 16u; p[7] = a[t]; p[3] = c[t]; }
            FOUR(t) g[t] = Q6_Vsf_vadd_VsfVsf(VABS(a[t]), VABS(c[t]));
            tp[0] = VMAX(tp[0], VMAX(g[0], g[1])); tp[1] = VMAX(tp[1], VMAX(g[2], g[3])); } }
    ib_scale(VMAX(tp[0], tp[1]), 1.0f, scale, &f);
    for (uint32_t b = 0; b < nb; b++) { HVX_Vector *o = out + (size_t)b * 128u, x[8], y[8];
        EIGHT(t) { x[t] = QMULF(o[16u * t + 7u], f); y[t] = QMULF(o[16u * t + 3u], f); }
        EIGHT(t) { x[t] = Q6_Vw_equals_Vsf(SFQ(x[t])); y[t] = Q6_Vw_equals_Vsf(SFQ(y[t])); }
        EIGHT(t) { o[16u * t + 7u] = ib_third(x[t], half, third); o[16u * t + 3u] = ib_third(y[t], half, third); } }
    if (ord) ib_loop_752t(s, out, nb, sum, 4u); else ib_loop_752(s, out, nb, sum, 4u);
}
/* 753: a half an output and tile, two tiles a vector */
static __attribute__((noinline)) void ib_few_753(const uint8_t *s, uint32_t nb, uint32_t ord, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sum) {
    const HVX_Vector *D = (const HVX_Vector *)(s + nb * 8192u), m = Q6_Vh_vsplat_R(0x7FFF), half = Q6_V_vsplat_R(32768), third = THIRD, lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1); HVX_Vector t0 = Q6_V_vzero(), t1 = t0, f; const HVX_VectorPred first = Q6_Q_vsetq_R(64);
    for (uint32_t b = 0; b < nb; b++) { const HVX_Vector *d = D + 4u * b; t0 = Q6_Vh_vmax_VhVh(t0, Q6_Vh_vmax_VhVh(AND(d[0], m), AND(d[1], m))); t1 = Q6_Vh_vmax_VhVh(t1, Q6_Vh_vmax_VhVh(AND(d[2], m), AND(d[3], m))); }
    t0 = Q6_Vh_vmax_VhVh(t0, t1); t0 = Q6_Vh_vmax_VhVh(t0, Q6_V_vror_VR(t0, 64)); ib_scale(fp16_sf(t0, lo16), 128.0f, scale, &f);
    for (uint32_t b = 0; b < nb; b++) { const HVX_Vector *d = D + 4u * b; HVX_Vector *o = out + (size_t)b * 128u, x[8];
        FOUR(i) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(d[i]); x[2u * i] = Q6_V_vmux_QVV(first, Q6_V_lo_W(w), Q6_V_vror_VR(Q6_V_hi_W(w), 64)); x[2u * i + 1u] = Q6_V_vmux_QVV(first, Q6_V_vror_VR(Q6_V_lo_W(w), 64), Q6_V_hi_W(w)); } /* a tile's even places, then its odd ones: fp16_sf */
        EIGHT(t) x[t] = QMULF(x[t], f);
        EIGHT(t) x[t] = Q6_Vw_equals_Vsf(SFQ(x[t]));
        EIGHT(t) o[16u * t + 7u] = ib_third(x[t], half, third); }
    if (ord) ib_loop_753t(s, out, nb, sum, 7u); else ib_loop_753(s, out, nb, sum, 7u);
}
/* 646: a signed byte an output and tile, a half an output and block */
static __attribute__((noinline)) void ib_few_646(const uint8_t *s, uint32_t nb, uint32_t ord, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sum) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), half = Q6_V_vsplat_R(32768), third = THIRD; const HVX_Vector *N = (const HVX_Vector *)(s + nb * 4096u); const uint8_t *dp = s + nb * 4352u; HVX_Vector top = Q6_V_vzero(), d[16], f;
    for (uint32_t b = 0; b < nb; b++) { HVX_Vector q = Q6_Vub_vmax_VubVub(Q6_Vb_vabs_Vb(N[2u * b]), Q6_Vb_vabs_Vb(N[2u * b + 1u])); q = Q6_Vub_vmax_VubVub(q, Q6_V_vror_VR(q, 64)); q = Q6_Vub_vmax_VubVub(q, Q6_V_vror_VR(q, 32));
        d[b] = fp16_sf(ft_uv(dp + b * 64u), lo16); top = VMAX(top, FMUL(VABS(d[b]), SF(Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(q))))))); }
    ib_scale(top, 128.0f, scale, &f);
    for (uint32_t b = 0; b < nb; b++) { HVX_Vector *o = out + (size_t)b * 128u, x[8]; const HVX_Vector fx = Q6_Vw_equals_Vsf(FMUL(d[b], f));
        #pragma unroll
        for (uint32_t i = 0; i < 2u; i++) { const HVX_VectorPair h = Q6_Wh_vunpack_Vb(N[2u * b + i]), w0 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), w1 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h)); x[4u * i] = Q6_V_lo_W(w0); x[4u * i + 1u] = Q6_V_hi_W(w0); x[4u * i + 2u] = Q6_V_lo_W(w1); x[4u * i + 3u] = Q6_V_hi_W(w1); }
        EIGHT(t) x[t] = Q6_Vw_vmpyio_VwVh(fx, Q6_Vw_vasl_VwR(x[t], 16));
        EIGHT(t) o[16u * t + 7u] = ib_third(x[t], half, third); }
    if (ord) ib_loop_646t(s, out, nb, sum, 7u); else ib_loop_646(s, out, nb, sum, 7u);
}
/* strip r of strips, as sc3_qk_bytes from r to r + 1 */
void sc3_qk_bytes_few(uint32_t mode, const uint8_t *strips, uint32_t K, uint32_t ord, uint32_t r, void *out, float *scale, int32_t *sums) {
    const uint8_t *s = strips + (size_t)r * (K / 32u * sc3_qk_tile_bytes(mode)); HVX_Vector *o = (HVX_Vector *)out + ((size_t)(r / 2u) * (K / 16u) + r % 2u) * 8u, *c = (HVX_Vector *)scale + r, *u = (HVX_Vector *)sums + r;
    if (mode == 752u) ib_few_752(s, K / 256u, ord, o, c, u); else if (mode == 753u) ib_few_753(s, K / 256u, ord, o, c, u); else if (mode == 646u) ib_few_646(s, K / 256u, ord, o, c, u); else sc3_qk_bytes(mode, strips, K, ord, r, r + 1u, out, scale, sums);
}
#undef EIGHT
#undef FOUR
