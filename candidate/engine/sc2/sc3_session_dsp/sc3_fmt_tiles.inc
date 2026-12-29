/* Weights as fp16 matrix tiles for the batched prompt path, from every stored layout this file's kernels run
 * (SC3_ALL_FORMATS). A tile is 16 vectors; word j of vector v = row j, columns 2v and 2v+1. Layouts: sc3_fmt_pack.h read_back. */
INL HVX_Vector ft_uv(const uint8_t *p) { return *(const HVX_UVector *)p; }
/* the low 32 bytes as words */
INL HVX_Vector ft_bw(const uint8_t *p) { return Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(ft_uv(p))))); }
/* byte SL[n & 3] of every word (SL = 0 2 1 3): unsigned, signed, or its low (h = 0) or high nibble */
INL int ft_sl(int n) { return 8 * ((n & 3) == 1 ? 2 : (n & 3) == 2 ? 1 : (n & 3)); }
INL HVX_Vector ft_u8(HVX_Vector s, int n) { return AND(Q6_Vuw_vlsr_VuwR(s, ft_sl(n)), Q6_V_vsplat_R(255)); }
INL HVX_Vector ft_s8(HVX_Vector s, int n) { return Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(s, 24 - ft_sl(n)), 24); }
INL HVX_Vector ft_n4(HVX_Vector s, int n, int h) { return AND(Q6_Vuw_vlsr_VuwR(s, ft_sl(n) + 4 * h), Q6_V_vsplat_R(15)); }
INL HVX_Vector ft_odd(HVX_Vector n) { return SF(OR(Q6_Vw_vadd_VwVw(n, n), Q6_V_vsplat_R(1))); } /* 2n + 1 */
INL HVX_Vector ft_hf(HVX_Vector sf) { return Q6_Vhf_vcvt_VsfVsf(sf, sf); } /* row j in both halves of word j */
/* one group of four columns: signed bytes times s, plus o when off */
INL void ft_put(HVX_Vector *o, HVX_Vector v, HVX_Vector s, const int off, HVX_Vector a) {
    const HVX_VectorPair h = Q6_Wh_vunpack_Vb(v), k = Q6_W_vdeal_VVR(Q6_V_hi_W(h), Q6_V_lo_W(h), -4);
    if (!off) { o[0] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(k)), s); o[1] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(k)), s); return; }
    HVX_Vector x = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(k)), s), y = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(k)), s);
    { x = Q6_Vqf16_vadd_Vqf16Vhf(x, a); y = Q6_Vqf16_vadd_Vqf16Vhf(y, a); }
    o[0] = Q6_Vhf_equals_Vqf16(x); o[1] = Q6_Vhf_equals_Vqf16(y);
}
/* the same for four groups at once, from their positions: p[i] byte q = position i of group q */
INL void ft_put4(HVX_Vector *restrict o, const HVX_Vector *p, HVX_Vector s) {
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const HVX_VectorPair a = Q6_Wh_vsxt_Vb(p[2 * h]), b = Q6_Wh_vsxt_Vb(p[2 * h + 1]), e = Q6_Wh_vshuffoe_VhVh(Q6_V_lo_W(b), Q6_V_lo_W(a)), d = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(b), Q6_V_hi_W(a));
        o[h] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(e)), s); o[h + 2] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(d)), s);
        o[h + 4] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(e)), s); o[h + 6] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(d)), s);
    }
}
/* p[i] byte q = position i of group q -> g[q] byte i */
INL void ft_t4(const HVX_Vector *p, HVX_Vector *g) {
    const HVX_Vector e0 = Q6_Vb_vshuffe_VbVb(p[1], p[0]), o0 = Q6_Vb_vshuffo_VbVb(p[1], p[0]), e1 = Q6_Vb_vshuffe_VbVb(p[3], p[2]), o1 = Q6_Vb_vshuffo_VbVb(p[3], p[2]);
    g[0] = Q6_Vh_vshuffe_VhVh(e1, e0); g[2] = Q6_Vh_vshuffo_VhVh(e1, e0); g[1] = Q6_Vh_vshuffe_VhVh(o1, o0); g[3] = Q6_Vh_vshuffo_VhVh(o1, o0);
}
INL HVX_Vector ft_neg(HVX_VectorPred n, HVX_Vector v) { return Q6_V_vmux_QVV(n, Q6_Vb_vsub_VbVb(Q6_V_vzero(), v), v); }
/* tile t of block b of a strip of nb blocks */
INL void ft_tile(const uint32_t m, const uint8_t *s, uint32_t nb, uint32_t b, const int t, HVX_Vector *o, HVX_Vector mul) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), m4 = B(0x0F), one = B(1);
    const uint32_t nkt = nb * 8u, kt = b * 8u + (uint32_t)t;
    HVX_Vector g[8], sc[2], of = Q6_V_vzero(), lut = m4; int off = 0, two = 0; /* codes; scale of columns 0..15 and 16..31 */
    if (m == 700u) { const HVX_Vector *w = (const HVX_Vector *)(s + kt * 2048u); for (int v = 0; v < 16; v++) o[v] = w[v]; return; }
    if (m == 701u) { const HVX_Vector *w = (const HVX_Vector *)(s + kt * 2048u);
        for (int v = 0; v < 16; v++) { const HVX_VectorPair p = Q6_Wuw_vunpack_Vuh(w[v]); o[v] = Q6_Vhf_vcvt_VsfVsf(Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16), Q6_Vw_vasl_VwR(Q6_V_hi_W(p), 16)); } return; }
    if (m == 702u) { const HVX_Vector *w = (const HVX_Vector *)(s + kt * 4096u); for (int v = 0; v < 16; v++) o[v] = Q6_Vhf_vcvt_VsfVsf(w[2 * v], w[2 * v + 1]); return; }
    if (m == 719u) { const HVX_Vector *w = (const HVX_Vector *)(s + kt * 1024u), keep = Q6_Vh_vsplat_R(0xBF80), f = ft_hf(FMUL(mul, vsf(256.0f)));
        for (int v = 0; v < 8; v++) {
            o[2 * v] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(AND(Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(w[v], 8), 1), keep), f));
            o[2 * v + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(AND(Q6_Vh_vasr_VhR(w[v], 1), keep), f)); } return; }
    if (m == 628u || m == 647u || m == 684u || m == 685u || m == 646u || m == 649u || m == 733u || m == 748u) { /* 512 bytes of nibbles per tile */
        const HVX_Vector *w = (const HVX_Vector *)(s + kt * 512u); const uint8_t *q = s + nkt * 512u;
        for (int k = 0; k < 8; k++) g[k] = (k & 1) ? SHR(w[k >> 1], 4) : AND(w[k >> 1], m4);
        if (m == 628u) { const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(((const HVX_Vector *)q)[kt >> 1]); sc[0] = (t & 1) ? Q6_V_hi_W(d) : Q6_V_lo_W(d); for (int k = 0; k < 8; k++) g[k] = Q6_Vb_vsub_VbVb(g[k], B(8)); }
        else if (m == 733u) {
            const uint8_t *x = q + kt / 2u * 128u + (kt & 1u) * 32u; const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(q + nkt * 64u + b * 128u));
            sc[0] = FMUL(Q6_V_lo_W(d), SF(ft_bw(x))); of = Q6_Vsf_vsub_VsfVsf(Q6_V_vzero(), FMUL(Q6_V_hi_W(d), SF(ft_bw(x + 64)))); off = 1;
        } else {
            lut = *(const HVX_Vector *)((m == 647u || m == 646u) ? iq4nl_lut : m == 649u ? iq3_s_lut : m == 748u ? pk_iq3xxs : fk_mx);
            for (int k = 0; k < 8; k++) g[k] = Q6_Vb_vlut32_VbVbI(g[k], lut, 0);
            if (m == 647u || m == 684u) sc[0] = Q6_V_lo_W(fk_seq2(ft_uv(q + kt * 64u)));
            else if (m == 685u) { const HVX_VectorPair d = fk_seq2(((const HVX_Vector *)q)[kt]); sc[0] = FMUL(Q6_V_lo_W(d), mul); sc[1] = FMUL(Q6_V_hi_W(d), mul); two = 1; }
            else if (m == 646u) sc[0] = FMUL(fp16_sf(ft_uv(q + nkt * 32u + b * 64u), lo16), SF(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(ft_bw(q + kt * 32u), 24), 24)));
            else if (m == 649u) { const uint8_t *x = q + b * 192u; sc[0] = FMUL(fp16_sf(ft_uv(x), lo16), ft_odd(AND(Q6_Vuw_vlsr_VuwR(ft_bw(x + 64 + t / 2 * 32), 4 * (t & 1)), Q6_V_vsplat_R(15)))); }
            else sc[0] = FMUL(FMUL(fp16_sf(ft_uv(q + nb * 128u + b * 64u), lo16), vsf(0.25f)), ft_odd(ft_n4(((const HVX_Vector *)q)[b], t, t >> 2)));
        }
    } else if (m == 755u || m == 650u) { /* 4 vectors of nibbles and a plane with the fifth bits */
        const uint8_t *q = s + kt * (m == 755u ? 768u : 704u); const HVX_Vector pl = ft_uv(q + 512);
        for (int k = 0; k < 8; k++) { const HVX_Vector w = ft_uv(q + k / 2 * 128); g[k] = Q6_V_vandor_VQR((k & 1) ? SHR(w, 4) : AND(w, m4), Q6_Q_vand_VR(pl, (int32_t)(0x01010101u << k)), m == 755u ? 0x10101010 : (int32_t)0xF0F0F0F0u); }
        if (m == 755u) { const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(ft_uv(q + 640)); sc[0] = Q6_V_lo_W(d); of = Q6_V_hi_W(d); off = 1; }
        else sc[0] = Q6_V_lo_W(fk_seq2(ft_uv(q + 640)));
    } else if (m == 687u || m == 688u) {
        const uint8_t *q = s + kt * (m == 687u ? 256u : 192u); const HVX_Vector pl = ft_uv(q);
        for (int k = 0; k < 8; k++) g[k] = Q6_V_vmux_QVV(Q6_Q_vand_VR(pl, (int32_t)(0x01010101u << k)), one, B(0xFF));
        sc[0] = m == 687u ? ft_uv(q + 128) : Q6_V_lo_W(fk_seq2(ft_uv(q + 128)));
    } else if (m == 707u) {
        const HVX_Vector *w = (const HVX_Vector *)(s + kt * 256u);
        for (int k = 0; k < 8; k++) g[k] = Q6_Vb_vsub_VbVb(AND(SHR(w[k >> 2], 2 * (k & 3)), B(3)), one);
        sc[0] = fp16_sf(ft_uv(s + nkt * 256u + kt / 2u * 64u), lo16);
    } else if (m == 753u) {
        const HVX_Vector *w = (const HVX_Vector *)(s + kt * 1024u);
        for (int k = 0; k < 8; k++) g[k] = w[(k >> 2) + 2 * (k & 3)];
        sc[0] = fp16_sf(ft_uv(s + nkt * 1024u + kt * 64u), lo16);
    }
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
    else if (m == 761u || m == 762u) {
        const uint32_t bv = m == 761u ? 24u : 28u; const HVX_Vector *Bk = (const HVX_Vector *)s + b * bv; HVX_Vector P[2][4]; const HVX_Vector n = iq3_tile(m, Bk, ((const HVX_Vector *)s)[nb * bv + b], t, P);
        const HVX_Vector d = fp16_sf(ft_uv(s + nb * (bv + 1u) * 128u + b * 64u), lo16), f = ft_hf(FMUL(m == 761u ? FMUL(d, vsf(0.25f)) : d, ft_odd(n)));
        ft_put4(o, P[0], f); ft_put4(o + 8, P[1], f);
        return;
    }
#endif
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
    else if (m == 766u || m == 767u || m == 769u) {
        const uint32_t bv = m == 766u ? 16u : m == 769u ? 20u : 18u; const HVX_Vector *Bk = (const HVX_Vector *)s + b * bv, *S = (const HVX_Vector *)s + nb * bv + 2u * b; HVX_Vector P[8], h[4]; iq2_tile(m, Bk, t, P);
        for (int j = 0; j < 2; j++) { ft_t4(P + 4 * j, h); g[j] = h[0]; g[4 + j] = h[1]; g[2 + j] = h[2]; g[6 + j] = h[3]; }
        const HVX_Vector d = FMUL(fp16_sf(ft_uv(s + nb * (bv + 2u) * 128u + b * 64u), lo16), vsf(0.125f)), m15 = Q6_V_vsplat_R(15);
        for (int c = 0; c < 2; c++) sc[c] = FMUL(d, ft_odd(AND(Q6_Vuw_vlsr_VuwR(S[c], 4 * t), m15))); two = 1;
    }
    else if (m == 765u || m == 768u) { /* the loop's own index bytes */
        const HVX_Vector *w = (const HVX_Vector *)s + b * 16u + 2 * t, mt = *(const HVX_Vector *)iq2_765_m, u = lut256(w[0], ((const HVX_Vector *)iq2_765_t)[0], ((const HVX_Vector *)iq2_765_t)[1]);
        const HVX_Vector u0 = Q6_V_vxor_VV(w[0], Q6_V_vxor_VV(AND(u, B(0x33)), AND(w[1], B(0x55)))), v0 = Q6_V_vxor_VV(u0, u), x[4] = { u0, Q6_V_vxor_VV(u0, w[1]), v0, Q6_V_vxor_VV(Q6_V_vxor_VV(v0, w[1]), m == 768u ? iq2_eighth(w[0], w[1], u) : Q6_V_vzero()) };
        HVX_Vector P[2][4], h[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) { P[k >> 1][2 * (k & 1)] = Q6_Vb_vlut32_VbVbR_nomatch(x[k], mt, k); P[k >> 1][2 * (k & 1) + 1] = Q6_Vb_vlut32_VbVbR_nomatch(SHR(x[k], 4), mt, k); }
        for (int j = 0; j < 2; j++) { ft_t4(P[j], h); g[j] = h[0]; g[4 + j] = h[1]; g[2 + j] = h[2]; g[6 + j] = h[3]; }
        sc[0] = FMUL(FMUL(fp16_sf(ft_uv(s + nb * (m == 768u ? 2048u : 2176u) + b * 64u), lo16), vsf(0.125f)), ft_odd(m == 768u ? iq2_scale66(w[1]) : AND(Q6_Vuw_vlsr_VuwR(((const HVX_Vector *)s)[nb * 16u + b], 4 * t), Q6_V_vsplat_R(15))));
    }
#endif
    else { /* blocks of 8 tiles, then the scale vectors of all blocks, then the floats of all blocks */
        const uint32_t wv = (m == 741u || m == 742u || m == 743u || m == 747u) ? 2u : wv_of(m), bv = m == 747u ? 16u : (m >= 741u && m <= 743u) ? 16u : bv_of(m), sv = m == 741u ? 4u : m == 743u ? 3u : (m == 742u || m == 747u || m == 746u) ? 1u : sv_of(m);
        const HVX_Vector *Bk = (const HVX_Vector *)s + b * bv, *w = Bk + (uint32_t)t * wv, *S = (const HVX_Vector *)s + nb * bv + b * sv;
        const uint8_t *dp = s + nb * (bv + sv) * 128u + b * ((m == 741u || m == 752u) ? 128u : 64u);
        HVX_Vector d = fp16_sf(ft_uv(dp), lo16);
        #define KG(k) (2 * ((k) & 3) + ((k) >> 2)) /* group -> place in the stored order */
        if (m == 756u) {
            for (int k = 0; k < 6; k++) g[k] = SHR(w[k], 2);
            for (int k = 6; k < 8; k++) { const HVX_Vector *x = w + 3 * (k - 6), l = B(3); g[k] = OR(AND(x[0], l), OR(Q6_Vh_vasl_VhR(AND(x[1], l), 2), Q6_Vh_vasl_VhR(AND(x[2], l), 4))); }
            for (int k = 0; k < 8; k++) g[k] = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g[k], B(32)), B(32));
            for (int c = 0; c < 2; c++) { const int n = 2 * t + c; sc[c] = FMUL(d, SF(ft_s8(S[n >> 2], n))); } two = 1;
        } else if (m == 752u) {
            for (int k = 0; k < 8; k++) { const int p = KG(k); g[k] = Q6_V_vandor_VQR((p & 1) ? SHR(w[p >> 1], 4) : AND(w[p >> 1], m4), Q6_Q_vand_VR(w[4], (int32_t)(0x01010101u << p)), 0x10101010); }
            sc[0] = FMUL(d, SF(ft_u8(S[t >> 2], t))); of = Q6_Vsf_vsub_VsfVsf(Q6_V_vzero(), FMUL(fp16_sf(ft_uv(dp + 64), lo16), SF(ft_u8(S[2 + (t >> 2)], t)))); off = 1;
        } else if (m == 741u) {
            for (int k = 0; k < 8; k++) { const int p = KG(k); g[k] = AND(SHR(w[p >> 2], 2 * (p & 3)), B(3)); }
            const HVX_Vector dm = fp16_sf(ft_uv(dp + 64), lo16);
            for (int c = 0; c < 2; c++) { const int n = 2 * t + c; const HVX_Vector S4 = S[n >> 2], f = ft_hf(FMUL(d, SF(ft_n4(S4, n, 0)))), a = ft_hf(Q6_Vsf_vsub_VsfVsf(Q6_V_vzero(), FMUL(dm, SF(ft_n4(S4, n, 1)))));
                for (int k = 4 * c; k < 4 * c + 4; k++) ft_put(o + 2 * k, g[k], f, 1, a); }
            return;
        } else if (m == 742u || m == 743u) { /* 8 * (code - 1) + 1, or - 1 when the sign bit is set */
            d = FMUL(d, vsf(0.125f));
            for (int c = 0; c < 2; c++) { const int n = 2 * t + c; const HVX_Vector x = m == 742u ? ft_n4(S[0], t, t >> 2) : ft_n4(S[n >> 3], n, (n >> 2) & 1), x8 = m == 742u ? x : Q6_Vuw_vlsr_VuwR(S[2], ft_sl(n) + 4 * ((n >> 2) & 1) + 3 - (n >> 3)), b0 = Q6_V_vsplat_R(1);
                const HVX_VectorPred n0 = Q6_Q_vcmp_eq_VwVw(AND(Q6_Vuw_vlsr_VuwR(x, 3), b0), b0), n1 = m == 742u ? n0 : Q6_Q_vcmp_eq_VwVw(AND(x8, b0), b0);
                sc[c] = FMUL(d, ft_odd(AND(x, Q6_V_vsplat_R(7))));
                for (int k = 0; k < 4; k++) { const int p = 2 * k + c; const HVX_Vector v = AND(SHR(w[p >> 2], 2 * (p & 3)), B(3)), e = Q6_V_vmux_QVV(k < 2 ? n0 : n1, B(0xF7), B(0xF9)); g[4 * c + k] = Q6_Vb_vadd_VbVb(Q6_Vh_vasl_VhR(v, 3), e); } } /* 8v - 9, 8v - 7 */
            two = 1;
        } else if (m == 740u || m == 745u || m == 746u) {
            const HVX_Vector p = w[0], q = w[1], r = w[2], l3 = B(7), D = OR(OR(SHR(p, 6), AND(SHR(q, 4), B(0x0C))), AND(SHR(r, 2), B(0x30))), src[4] = { p, q, r, D }; lut = *(const HVX_Vector *)pk_iq2;
            for (int k = 0; k < 8; k++) { const int n = KG(k); const HVX_Vector v = AND((n & 1) ? SHR(src[n >> 1], 3) : src[n >> 1], l3); g[k] = m == 740u ? Q6_Vb_vsub_VbVb(v, B(4)) : Q6_Vb_vlut32_VbVbI(v, lut, 0); }
            if (m != 740u) d = FMUL(d, vsf(0.125f));
            if (m == 746u) sc[0] = FMUL(d, ft_odd(ft_n4(S[0], t, t >> 2)));
            else { for (int c = 0; c < 2; c++) { const int n = 2 * t + c; sc[c] = FMUL(d, m == 740u ? SF(ft_s8(S[n >> 2], n)) : ft_odd(ft_n4(S[n >> 3], n, (n >> 2) & 1))); } two = 1; }
        } else if (m == 750u || m == 751u) {
            const uint8_t *f = m == 750u ? pk_750_f : pk_751_f, *tb = m == 750u ? pk_750_t : pk_751_t; const HVX_Vector vt = ((const HVX_Vector *)f)[0], vt2 = ((const HVX_Vector *)f)[1], b4 = B(0x10);
            const HVX_Vector f1 = Q6_V_vror_VR(vt, 64), f3 = Q6_V_vror_VR(vt2, 64), t0a = ((const HVX_Vector *)tb)[0], t0b = ((const HVX_Vector *)tb)[1];
            for (int j = 0; j < 2; j++) { /* the kernel's decoding, sign bit 4j + position */
                const HVX_Vector l = w[j], u = lut256(l, t0a, t0b), x = AND(Q6_V_vxor_VV(u, l), B(0xCC)); HVX_Vector p13 = Q6_V_vxor_VV(u, x), p02 = Q6_V_vxor_VV(l, x), p2 = SHR(p02, 4), p3 = SHR(p13, 4), P[4];
                if (m == 751u) { const HVX_Vector h = Bk[24 + (t >> 1)]; const int sh = 4 * (t & 1) + 2 * j;
                    const HVX_Vector b8 = AND(sh < 4 ? Q6_Vh_vasl_VhR(h, 4 - sh) : sh == 4 ? h : SHR(h, sh - 4), b4), b9 = AND(sh < 3 ? Q6_Vh_vasl_VhR(h, 3 - sh) : SHR(h, sh - 3), b4);
                    p02 = OR(AND(p02, m4), b8); p2 = OR(p2, b8); p13 = OR(AND(p13, m4), b9); p3 = OR(p3, b9); }
                P[0] = LUT(p02, vt); P[1] = LUT(p13, f1); P[2] = LUT(p2, vt2); P[3] = LUT(p3, f3);
                for (int i = 0; i < 4; i++) P[i] = ft_neg(Q6_Q_vand_VR(w[2], (int32_t)(0x01010101u << (4 * j + i))), P[i]);
                ft_t4(P, g + 4 * j);
            }
            sc[0] = FMUL(m == 750u ? FMUL(d, vsf(0.25f)) : d, ft_odd(ft_n4(S[0], t, t >> 2)));
        } else if (m == 747u) { /* one label per 8 columns */
            const HVX_Vector *g0 = (const HVX_Vector *)pk_xxs_t0, *g1 = (const HVX_Vector *)pk_xxs_t1, vt = *(const HVX_Vector *)pk_mag2;
            for (int j = 0; j < 2; j++) { const HVX_Vector *gt = j ? g1 : g0, u = lut256(w[0], gt[0], gt[1]); HVX_Vector P[4], h[4];
                for (int i = 0; i < 4; i++) P[i] = ft_neg(Q6_Q_vand_VR(w[1], (int32_t)(0x01010101u << (4 * j + i))), LUT(i ? SHR(u, 2 * i) : u, vt));
                ft_t4(P, h); for (int i = 0; i < 4; i++) g[2 * i + j] = h[i]; }
            sc[0] = FMUL(FMUL(d, vsf(0.125f)), ft_odd(ft_n4(S[0], t, t >> 2)));
        } else if (DENSE(m)) {
            const HVX_Vector vt = *(const HVX_Vector *)pk_mag2; HVX_Vector u[2], sn[2]; pk_dense(m, w, Bk[16 + (t >> 2)], t, u, sn);
            for (int c = 0; c < 2; c++) { HVX_Vector P[4]; for (int k = 0; k < 4; k++) P[k] = ft_neg(Q6_Q_vand_VR(sn[c], (int32_t)(0x01010101u << k)), LUT(k ? SHR(u[c], 2 * k) : u[c], vt));
                ft_t4(P, g + 4 * c); const int n = 2 * t + c; sc[c] = FMUL(FMUL(d, vsf(0.125f)), ft_odd(ft_n4(S[n >> 3], n, (n >> 2) & 1))); }
            two = 1;
        } else { /* 757 */
            const HVX_Vector vt = *(const HVX_Vector *)pk_mag2, ta = *(const HVX_Vector *)pk_757_t, x0 = AND(w[0], Q6_Vh_vsplat_R(0x3F7F)), x1 = AND(w[1], Q6_Vh_vsplat_R(0x7F3F));
            const HVX_Vector jj[2] = { Q6_Vh_vaslacc_VhVhR(x0, AND(x0, Q6_Vh_vsplat_R(0x0040)), 8), OR(x1, Q6_Vuh_vlsr_VuhR(AND(x1, Q6_Vh_vsplat_R(0x4000)), 8)) };
            for (int c = 0; c < 2; c++) {
                const HVX_Vector i = jj[c], u = OR(OR(Q6_Vb_vlut32_VbVbI(i, ta, 0), Q6_Vb_vlut32_VbVbI(i, ta, 1)), OR(Q6_Vb_vlut32_VbVbI(i, ta, 2), Q6_Vb_vlut32_VbVbI(i, ta, 3))); HVX_Vector P[4];
                for (int k = 0; k < 4; k++) { HVX_VectorPred neg;
                    if (k == 3) neg = Q6_Q_vand_VR(w[c], (int32_t)0x80808080u);
                    else { const int n = 5 * t + (k == 2 ? 4 : 2 * c + k); const uint32_t bit = 0x01010101u << (n & 7); neg = Q6_Q_vand_VR(Bk[16 + (n >> 3)], (int32_t)(k == 2 ? bit & (c ? 0xFF00FF00u : 0x00FF00FFu) : bit)); if (k == 2) neg = Q6_Q_vandor_QVR(neg, w[c], c ? 0x00400040 : 0x40004000); }
                    P[k] = ft_neg(neg, LUT(k ? SHR(u, 2 * k) : u, vt)); }
                ft_t4(P, g + 4 * c); const int n = 2 * t + c; sc[c] = FMUL(FMUL(d, vsf(0.125f)), ft_odd(ft_n4(S[n >> 3], n, (n >> 2) & 1)));
            }
            two = 1;
        }
        #undef KG
    }
    const HVX_Vector h0 = ft_hf(sc[0]), h1 = two ? ft_hf(sc[1]) : h0; if (off) of = ft_hf(of);
    #pragma unroll
    for (int k = 0; k < 8; k++) ft_put(o + 2 * k, g[k], k < 4 ? h0 : h1, off, of);
}
/* Long hardware loops can lie where the X2 ends them wrongly (docs/development.md), depending on all code before them, and with the faster kernels one of these did (sim-test/loops.py).
 * So the function begins on a page: its loops keep their places whatever comes before. */
/* The small IQ2 formats in a function of their own: in the one below they would move its loops, and a long hardware loop in a bad place can end wrongly on the X2 (docs/development.md) */
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
static __attribute__((noinline, aligned(4096))) void tiles_f16_iq2(uint32_t mode, const uint8_t *strips, uint32_t nb, uint32_t sb, const float *mul, uint32_t q0, uint32_t q1, void *dst) { SC3_V73_PAD(32)
    #define FT(m) case m: for (uint32_t q = q0; q < q1; q++) { const uint32_t st = q / nb, b = q % nb; const HVX_Vector f = mul ? ft_uv((const uint8_t *)(mul + 32u * st)) : Q6_V_vzero(); HVX_Vector *o = (HVX_Vector *)dst + (uint64_t)q * 128u; \
        for (int t = 0; t < 8; t++) ft_tile(m, strips + (uint64_t)st * sb, nb, b, t, o + 16 * t, f); } break;
    switch (mode) { FT(765u) FT(766u) FT(767u) FT(768u) FT(769u) default: break; }
    #undef FT
}
#endif
#if defined SC3_QK_SCALAR || defined SC3_QK_ACT_FAST || defined SC3_PP_BYTES_FAST || defined SC3_CALM_WAITS
#define TILES_PLACE __asm__ __volatile__(".rept 10\n{ nop }\n.endr"); /* 40 bytes in the combined engine: 0 of 28 long loops end on a line */ /* v81: with 8 bytes more no long loop's last packet begins on a 128-byte line (sim-test/loops.py). Check again after a change in this file */
__attribute__((aligned(4096)))
#else
#define TILES_PLACE
#endif
#if __HVX_ARCH__ < 75 && defined SC3_ALIGN128
/* v73: a function for every format. The one function below has 26 long loops there, and no padding in front kept all of them off 128-byte lines (the compiler puts the starts of
 * loops on 32-byte steps). Every function begins on such a line, so a padding before one format's loop moves no other (sim-test/loops.py; SC3_V73_PAD, sc3_chip_old.h) */
#define FT73(m, P) static __attribute__((noinline)) void tiles_f16_##m(const uint8_t *strips, uint32_t nb, uint32_t sb, const float *mul, uint32_t q0, uint32_t q1, void *dst) { SC3_V73_PAD(P) \
    for (uint32_t q = q0; q < q1; q++) { const uint32_t st = q / nb, b = q % nb; const HVX_Vector f = mul ? ft_uv((const uint8_t *)(mul + 32u * st)) : Q6_V_vzero(); HVX_Vector *o = (HVX_Vector *)dst + (uint64_t)q * 128u; \
        for (int t = 0; t < 8; t++) ft_tile(m, strips + (uint64_t)st * sb, nb, b, t, o + 16 * t, f); } }
FT73(628u, 0) FT73(646u, 0) FT73(647u, 0) FT73(649u, 64) FT73(650u, 0) FT73(684u, 0) FT73(685u, 0) FT73(687u, 0)
FT73(688u, 0) FT73(700u, 0) FT73(701u, 0) FT73(702u, 0) FT73(707u, 0) FT73(719u, 0) FT73(733u, 64) FT73(740u, 0)
FT73(741u, 0) FT73(742u, 0) FT73(743u, 0) FT73(745u, 0) FT73(746u, 0) FT73(747u, 0) FT73(748u, 64) FT73(750u, 0)
FT73(751u, 0) FT73(752u, 0) FT73(753u, 0) FT73(755u, 0) FT73(756u, 0) FT73(757u, 0) FT73(763u, 0) FT73(764u, 0)
#ifdef SC3_LOOPS73
FT73(761u, 0) FT73(762u, 0)
#endif
#define FT73_ON
#endif
/* Blocks [q0, q1) of a run of whole strips, numbered strip by strip, 8 tiles each. mul: a factor per row (SC3_QK_ROW_SCALED), 32 per strip. */
void sc3_qk_tiles_f16(uint32_t mode, const uint8_t *strips, uint32_t K, const float *mul, uint32_t q0, uint32_t q1, void *dst) { TILES_PLACE
    const uint32_t nb = K / 256u, sb = K / 32u * sc3_qk_tile_bytes(mode);
    if (mode < 761u) /* these decode their own layout */
    mode = canon(mode);
#ifdef FT73_ON
    #undef FT
    #define FT(m) case m: tiles_f16_##m(strips, nb, sb, mul, q0, q1, dst); break;
#else
    #define FT(m) case m: for (uint32_t q = q0; q < q1; q++) { const uint32_t st = q / nb, b = q % nb; const HVX_Vector f = mul ? ft_uv((const uint8_t *)(mul + 32u * st)) : Q6_V_vzero(); HVX_Vector *o = (HVX_Vector *)dst + (uint64_t)q * 128u; \
        for (int t = 0; t < 8; t++) ft_tile(m, strips + (uint64_t)st * sb, nb, b, t, o + 16 * t, f); } break;
#endif
    switch (mode) { FT(628u) FT(646u) FT(647u) FT(649u) FT(650u) FT(684u) FT(685u) FT(687u) FT(688u) FT(700u) FT(701u) FT(702u) FT(707u) FT(719u) FT(733u) FT(740u) FT(741u) FT(742u) FT(743u) FT(745u) FT(746u) FT(747u) FT(748u) FT(750u) FT(751u) FT(752u) FT(753u) FT(755u) FT(756u) FT(757u)
        FT(763u) FT(764u)
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
        FT(761u) FT(762u)
        case 765u: case 766u: case 767u: case 768u: case 769u: tiles_f16_iq2(mode, strips, nb, sb, mul, q0, q1, dst); break;
#endif
        default: break; }
    #undef FT
}
int sc3_qk_tiles_ok(uint32_t mode, uint32_t K) { /* the prompt path can take this matrix */
    const uint32_t tb = sc3_qk_tile_bytes(mode); return tb != 0u && mode != 754u && K != 0u && K % 256u == 0u && K / 32u * tb % 128u == 0u;
}
