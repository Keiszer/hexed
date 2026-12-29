/* 628 (Q4_0) and 733 (Q4_K) as signed bytes, inputs in their natural order (sc3_fmt_bytes.inc, only with SC3_STEPS): weight = (code - 8) a + c for a tile and output, 628 without c.
 * An output's largest 8 |a| + |c| becomes 126.5; a then has 7 bits, c is a half with 3 bits more, and w = round(((code - 8) a + c) / 8). a and c wait as floats in vectors 7 and 3 of the tile's place. */
INL void ib4_strip(const int k, const uint8_t *s, uint32_t nb, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sum) {
    const uint32_t nkt = nb * 8u; const uint8_t *q = s + (size_t)nkt * 512u; const HVX_Vector m4 = B(0x0F), e8 = B(8), one = B(1), eight = vsf(8.0f); HVX_Vector top = vsf(1e-30f), tot = Q6_V_vzero();
    for (uint32_t t = 0; t < nkt; t += 2u) { HVX_Vector *o = out + (size_t)t * 16u, a[2], c[2];
        if (k) { const HVX_Vector *S = (const HVX_Vector *)q + (t >> 1); const HVX_VectorPair h = Q6_Wuh_vunpack_Vub(*S), sc = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h)), mn = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h)), d = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(q + (size_t)nkt * 64u + (size_t)(t >> 3) * 128u));
            const HVX_Vector ds = FMUL(Q6_V_lo_W(d), eight);
            a[0] = FMUL(ds, SF(Q6_V_lo_W(sc))); a[1] = FMUL(ds, SF(Q6_V_hi_W(sc))); /* 8 a */
            c[0] = Q6_Vsf_vsub_VsfVsf(a[0], FMUL(Q6_V_hi_W(d), SF(Q6_V_lo_W(mn)))); c[1] = Q6_Vsf_vsub_VsfVsf(a[1], FMUL(Q6_V_hi_W(d), SF(Q6_V_hi_W(mn))));
            top = Q6_Vsf_vmax_VsfVsf(top, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vabs_Vsf(a[0]), Q6_Vsf_vabs_Vsf(c[0])), Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vabs_Vsf(a[1]), Q6_Vsf_vabs_Vsf(c[1])))); o[3] = c[0]; o[19] = c[1]; }
        else { const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(((const HVX_Vector *)q)[t >> 1]); a[0] = FMUL(Q6_V_lo_W(d), eight); a[1] = FMUL(Q6_V_hi_W(d), eight); top = Q6_Vsf_vmax_VsfVsf(top, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vabs_Vsf(a[0]), Q6_Vsf_vabs_Vsf(a[1]))); }
        o[7] = a[0]; o[23] = a[1]; }
    HVX_Vector inv = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), top); for (int i = 0; i < 3; i++) inv = FMUL(inv, Q6_Vsf_vsub_VsfVsf(vsf(2.0f), FMUL(top, inv)));
    *scale = FMUL(top, vsf(1.0f / 126.5f)); const HVX_Vector fa = FMUL(inv, vsf(126.5f * 65536.0f)), fc = FMUL(inv, vsf(126.5f * 8.0f * 65536.0f)); /* 8 a 126.5 / top is a in eighths of a step */
    const HVX_Vector *w = (const HVX_Vector *)s;
    for (uint32_t t = 0; t < nkt; t++, w += 4, out += 16) { const HVX_Vector a = ib_four(ib_round(FMUL(out[7], fa))), ci = k ? ib_round(FMUL(out[3], fc)) : Q6_V_vzero(), c = Q6_Vh_vshuffe_VhVh(ci, ci); const HVX_VectorPair C = Q6_W_vcombine_VV(c, c);
        #pragma unroll
        for (int v = 0; v < 4; v++) { const HVX_Vector lo = Q6_Vb_vsub_VbVb(AND(w[v], m4), e8), hi = Q6_Vb_vsub_VbVb(AND(Q6_Vuh_vlsr_VuhR(w[v], 4), m4), e8);
            const HVX_VectorPair p = k ? Q6_Wh_vmpyacc_WhVbVb(C, lo, a) : Q6_Wh_vmpy_VbVb(lo, a), r = k ? Q6_Wh_vmpyacc_WhVbVb(C, hi, a) : Q6_Wh_vmpy_VbVb(hi, a);
            const HVX_Vector x = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p), Q6_V_lo_W(p), 3), y = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(r), Q6_V_lo_W(r), 3); out[2 * v] = x; out[2 * v + 1] = y; tot = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(tot, one, x), one, y); } }
    *sum = tot;
}
#define IB4_CASE(m, k) static __attribute__((noinline)) void ib_strips_##m(const uint8_t *strips, uint32_t sb, uint32_t K, uint32_t ord, uint32_t r0, uint32_t r1, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sums) { (void)ord; \
    for (uint32_t r = r0; r < r1; r++) ib4_strip(k, strips + (uint64_t)r * sb, K / 256u, out + ((size_t)(r / 2u) * (K / 16u) + r % 2u) * 8u, scale + r, sums + r); }
IB4_CASE(628, 0) IB4_CASE(733, 1)
