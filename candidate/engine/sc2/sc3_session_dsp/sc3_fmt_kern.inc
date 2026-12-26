/* Kernels for the formats sc3_quasar_kern.c lacks, so that every fast and --compact pick of docs/kernel-pairs.tsv runs in the
 * engine. Included by sc3_quasar_kern.c when SC3_ALL_FORMATS is set; same interface and input scaling (per 256 columns).
 * Layouts: sc3_quasar_main.c read_back. 744 (IQ2_XS) is stored like 745, 758 like 757.
 *   628 Q4_0  647 IQ4_NL  650 Q5_0  684 MXFP4  685 NVFP4  687/688 Q1_0  700 F16  707 Q2_0  719 F8_E4M3
 *   741 Q2_K  742 IQ1_S  743 IQ1_M  746/747 IQ2_XXS  754 Q4_1  755 Q5_1 */
#define REP4(x) x, x, x, x
static const uint8_t __attribute__((aligned(128))) fk_mx[128] = { PKT(0,1,2,3,4,6,8,12), PKT(0,255,254,253,252,250,248,244), PKT(0,1,2,3,4,6,8,12), PKT(0,255,254,253,252,250,248,244) };
static const uint8_t __attribute__((aligned(128))) fk_fac8[128] = { REP4(PKT(1,3,5,7,9,11,13,15)) };
static const uint8_t __attribute__((aligned(128))) fk_sfac8[128] = { PKT(1,3,5,7,9,11,13,15),PKT(255,253,251,249,247,245,243,241),PKT(1,3,5,7,9,11,13,15),PKT(255,253,251,249,247,245,243,241) };
static const uint8_t __attribute__((aligned(128))) pk_xxs_t0[256] = {0,68,2,80,5,82,8,136,10,4,17,64,20,2,32,20,34,1,40,4,42,16,65,33,68,64,80,96,88,132,97,144,100,149,128,0,130,8,138,32,162,80,1,90,4,128,16,36,21,69,64,0,132,8,152,32,0,37,2,73,34,128,130,24,1,98,4,0,16,22,33,1,36,4,64,16,66,64,72,129,96,0,129,5,132,160,144,81,164,0,0,2,2,10,8,68,32,97,70,128,105,130,128,41,145,72,9,0,16,2,64,1,132,4,164,16,0,64,5,86,8,0,20,65,40,100,65,144,8,25,32,100,148,64,68,8,1,4,4,16,16,64,24,104,33,0,36,85,64,24,72,96,86,0,96,5,129,16,132,18,144,132,0,66,32,0,97,2,128,10,133,65,1,130,16,4,72,24,86,64,104,17,0,1,8,4,32,16,128,21,153,64,18,96,36,0,0,70,1,148,4,9,16,64,64,96,69,2,0,4,88,17,97,4,130,16,69,36,144,64,0,161,8,22,17,128,25,69,32,0,128,34,136,68,4,81,66,129,164,32,145,2,144,80,146,133,10,9,1,0,84,24,0,80,17,4};
static const uint8_t __attribute__((aligned(128))) pk_xxs_t1[256] = {0,8,0,8,0,8,0,8,0,9,0,9,0,10,0,10,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,17,0,17,0,17,0,17,1,17,1,17,1,18,1,18,1,20,1,20,1,20,2,20,2,20,2,20,2,21,4,21,4,22,4,22,4,24,4,24,4,24,4,24,4,24,4,25,4,25,4,25,4,26,4,32,5,32,5,32,5,32,5,32,5,32,5,32,5,33,5,33,6,34,6,34,6,36,6,36,6,36,8,36,8,36,8,37,8,37,8,37,8,38,40,88,40,88,40,89,42,90,64,96,64,96,64,96,64,96,64,97,64,97,64,98,64,98,64,100,64,100,64,101,64,101,64,101,65,104,65,128,65,128,65,128,65,128,66,128,66,129,66,129,66,129,66,130,68,132,68,132,68,132,68,132,68,132,69,132,69,133,70,133,72,133,72,134,72,134,72,134,72,136,73,137,73,138,73,144,73,144,74,144,74,144,80,144,80,145,80,145,80,146,80,148,80,148,80,148,81,149,81,152,81,153,82,160,84,160,84,160,85,161,86,162,86,164,88,168,88,169};
#define FMUL Q6_Vsf_vmpy_VsfVsf
#define FADD Q6_Vsf_vadd_VsfVsf
#define SF   Q6_Vsf_equals_Vw
/* 64 fp16 values in row order, 32 per tile: lo = first tile, hi = second */
INL HVX_VectorPair fk_seq2(HVX_Vector raw) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(raw); return Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4); }
/* sum of eight nibble groups: s0 the low, s1 the high nibbles, both through a table */
INL HVX_Vector fk_half(const HVX_Vector *w, const HVX_Vector *a, HVX_Vector lut) { /* 16 columns */
    const HVX_Vector m4 = B(0x0F);
    HVX_Vector s = Q6_Vw_vrmpy_VbVb(Q6_Vb_vlut32_VbVbI(AND(w[0], m4), lut, 0), a[0]);
    s = MAC(s, Q6_Vb_vlut32_VbVbI(SHR(w[0], 4), lut, 0), a[1]);
    s = MAC(s, Q6_Vb_vlut32_VbVbI(AND(w[1], m4), lut, 0), a[2]);
    return MAC(s, Q6_Vb_vlut32_VbVbI(SHR(w[1], 4), lut, 0), a[3]);
}
/* unsigned 4-bit codes, plus a fifth bit per code when pl is given */
INL HVX_Vector fk_codes(const HVX_Vector *w, const HVX_Vector *a, const HVX_Vector *pl) {
    const HVX_Vector m4 = B(0x0F), b4 = B(0x10);
    HVX_Vector s0 = Q6_V_vzero(), s1 = s0;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        HVX_Vector q = (k & 1) ? SHR(w[k >> 1], 4) : AND(w[k >> 1], m4);
        if (pl) q = OR(q, AND(k < 4 ? Q6_Vh_vasl_VhR(*pl, 4 - k) : k == 4 ? *pl : SHR(*pl, k - 4), b4));
        if (k & 1) s1 = MACU(s1, q, a[k]); else s0 = MACU(s0, q, a[k]);
    }
    return Q6_Vw_vadd_VwVw(s0, s1);
}
/* bit k of a plane byte: + or - the group's inputs */
INL HVX_Vector fk_signs(HVX_Vector pl, const HVX_Vector *a) {
    const HVX_Vector one = B(1), neg = B(0xFF);
    HVX_Vector s0 = Q6_V_vzero(), s1 = s0;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const HVX_Vector v = Q6_V_vmux_QVV(Q6_Q_vand_VR(pl, (int32_t)(0x01010101u << k)), one, neg);
        if (k & 1) s1 = MAC(s1, v, a[k]); else s0 = MAC(s0, v, a[k]);
    }
    return Q6_Vw_vadd_VwVw(s0, s1);
}
/* formats with their own float scale per 32 (685: 16, 707: 64) columns */
INL HVX_Vector fk_tiles(const uint32_t m, const uint8_t *strip, const uint8_t *act, uint32_t nblk) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), lut = *(const HVX_Vector *)(m == 647u ? iq4nl_lut : fk_mx);
    const uint32_t nx = (m == 707u || m == 754u || m == 755u) ? 8u : 0u, av = 64u + nx + (act_s32(m) ? 8u : 1u);
    const uint32_t wv = m == 650u ? 44u : (m == 754u) ? 40u : m == 755u ? 48u : (m == 687u || m == 707u) ? 16u : m == 688u ? 12u : 32u; /* vectors per block before D */
    const HVX_Vector *W = (const HVX_Vector *)strip, *D = W + nblk * wv, *A = (const HVX_Vector *)act;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t b = 0; b < nblk; b++) {
        HVX_Vector c[8];
        #pragma unroll
        for (int t = 0; t < 8; t += 2) {
            const HVX_Vector *a = A + 8 * t, *a1 = a + 8;
            if (m == 628u) { /* code - 8; the high nibbles stay in place: s1 is 16x */
                const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(D[t >> 1]);
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    const HVX_Vector *w = W + 4 * (t + u), *x = A + 8 * (t + u), m8 = B(0x88), hi = B(0xF0);
                    HVX_Vector s0 = Q6_V_vzero(), s1 = s0;
                    #pragma unroll
                    for (int i = 0; i < 4; i++) { /* flip bit 3: two's complement nibbles */
                        const HVX_Vector v = Q6_V_vxor_VV(w[i], m8);
                        s0 = MAC(s0, AND(Q6_Vh_vasl_VhR(v, 4), hi), x[2 * i]); s1 = MAC(s1, AND(v, hi), x[2 * i + 1]);
                    }
                    c[t + u] = FMUL(SF(Q6_Vw_vadd_VwVw(s0, s1)), u ? Q6_V_hi_W(d) : Q6_V_lo_W(d));
                }
            } else if (m == 647u || m == 684u) {
                const HVX_VectorPair d = fk_seq2(D[t >> 1]);
                c[t] = FMUL(SF(nib_tile(W + 4 * t, a, lut)), Q6_V_lo_W(d)); c[t + 1] = FMUL(SF(nib_tile(W + 4 * t + 4, a1, lut)), Q6_V_hi_W(d));
            } else if (m == 685u) {
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    const HVX_VectorPair d = fk_seq2(D[t + u]); const HVX_Vector *w = W + 4 * (t + u), *x = A + 8 * (t + u);
                    c[t + u] = FADD(FMUL(SF(fk_half(w, x, lut)), Q6_V_lo_W(d)), FMUL(SF(fk_half(w + 2, x + 4, lut)), Q6_V_hi_W(d)));
                }
            } else if (m == 650u) { /* 11 vectors per 2 tiles: 4 nibble, 1 plane, 1/2 scales each */
                const HVX_Vector *w = W + 11 * (t >> 1); HVX_Vector v[6];
                #pragma unroll
                for (int i = 0; i < 6; i++) v[i] = i < 5 ? Q6_V_valign_VVR(w[6 + i], w[5 + i], 64) : w[10];
                const HVX_VectorPair d = fk_seq2(Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), w[5], w[10]));
                #pragma unroll
                for (int u = 0; u < 2; u++) { /* a clear plane bit subtracts nothing, a set one 16 */
                    const HVX_Vector *q = u ? v : w, *x = A + 8 * (t + u), m4 = B(0x0F); const HVX_Vector pl = q[4];
                    HVX_Vector s0 = Q6_V_vzero(), s1 = s0;
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        HVX_Vector n = (k & 1) ? SHR(q[k >> 1], 4) : AND(q[k >> 1], m4);
                        n = Q6_V_vandor_VQR(n, Q6_Q_vand_VR(pl, (int32_t)(0x01010101u << k)), (int32_t)0xF0F0F0F0u);
                        if (k & 1) s1 = MAC(s1, n, x[k]); else s0 = MAC(s0, n, x[k]);
                    }
                    c[t + u] = FMUL(SF(Q6_Vw_vadd_VwVw(s0, s1)), u ? Q6_V_hi_W(d) : Q6_V_lo_W(d));
                }
            } else if (m == 687u) {
                c[t] = FMUL(SF(fk_signs(W[2 * t], a)), W[2 * t + 1]); c[t + 1] = FMUL(SF(fk_signs(W[2 * t + 2], a1)), W[2 * t + 3]);
            } else if (m == 688u) { /* [bits 128][fp16 64][bits 128][fp16 64] */
                const HVX_Vector *w = W + 3 * (t >> 1); const HVX_VectorPair d = fk_seq2(Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), w[1], w[2]));
                c[t] = FMUL(SF(fk_signs(w[0], a)), Q6_V_lo_W(d)); c[t + 1] = FMUL(SF(fk_signs(Q6_V_valign_VVR(w[2], w[1], 64), a1)), Q6_V_hi_W(d));
            } else if (m == 707u) { /* code - 1, one scale per 64 columns */
                const HVX_Vector m2 = B(3), raw = D[t >> 2]; HVX_Vector s0 = Q6_V_vzero(), s1 = s0;
                #pragma unroll
                for (int v = 0; v < 4; v++) {
                    const HVX_Vector w = W[2 * t + v], *x = a + 4 * v;
                    s0 = MACU(s0, AND(w, m2), x[0]); s1 = MACU(s1, AND(SHR(w, 2), m2), x[1]);
                    s0 = MACU(s0, AND(SHR(w, 4), m2), x[2]); s1 = MACU(s1, SHR(w, 6), x[3]);
                }
                s0 = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(s0, s1), Q6_Vw_vadd_VwVw(A[64 + t], A[65 + t]));
                c[t] = FMUL(SF(s0), fp16_sf((t & 2) ? Q6_V_vror_VR(raw, 64) : raw, lo16)); c[t + 1] = Q6_V_vzero();
            } else { /* 754, 755: [codes][fp16 d, m pairs per row] */
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    const int n = m == 755u ? 6 : 5; const HVX_Vector *w = W + n * (t + u); const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(w[n - 1]);
                    c[t + u] = FADD(FMUL(SF(fk_codes(w, A + 8 * (t + u), m == 755u ? w + 4 : 0)), Q6_V_lo_W(d)), FMUL(SF(A[64 + t + u]), Q6_V_hi_W(d)));
                }
            }
        }
        if (act_s32(m)) {
            #pragma unroll
            for (int t = 0; t < 8; t++) c[t] = FMUL(c[t], A[64u + nx + t]);
        }
        #pragma unroll
        for (int h = 4; h; h >>= 1) for (int t = 0; t < h; t++) c[t] = FADD(c[t], c[t + h]);
        acc = FADD(acc, act_s32(m) ? c[0] : FMUL(c[0], A[av - 1u]));
        W += wv; A += av; D += (m == 685u) ? 8 : (m == 707u) ? 2 : 4;
    }
    return m == 628u ? FMUL(acc, Q6_V_vsplat_R(0x3D800000)) : acc; /* 1/16 */
}
/* 741, 742, 743: 2-bit codes with whole-number scales; the odd fields stay shifted: s1 is 4x. One input scale per tile, so the
 * tiles are added up as floats. 742, 743: 8 * f * (sum code*x - sum x) +- f * sum x, the sign from the scale's top bit (743: one
 * per 8 columns); the first sums start from -sum x, the signed part is summed as integers in three digits (ACT_DIG). */
INL HVX_Vector fk_two_bit(const uint32_t m, const uint8_t *strip, const uint8_t *act, uint32_t nblk) {
    const HVX_Vector zero = Q6_V_vzero(), lowb = Q6_Vh_vsplat_R(0x00FF), lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1);
    const HVX_Vector fac = *(const HVX_Vector *)fk_fac8, sfac = *(const HVX_Vector *)fk_sfac8, l2 = B(3), h2 = B(0x0C);
    const uint32_t sv = m == 741u ? 4u : m == 743u ? 3u : 1u;
    const HVX_Vector *W = (const HVX_Vector *)strip, *S = W + nblk * 16u, *D = S + nblk * sv, *A = (const HVX_Vector *)act;
    HVX_Vector acc = zero;
#define DIG(v, x) { mh = MAC(mh, v, (x)[0]); mm = MAC(mm, v, (x)[1]); ml = MAC(ml, v, (x)[2]); }
    for (uint32_t b = 0; b < nblk; b++) {
        const HVX_Vector *X = A + 64, *I = X + (m == 742u ? 6 : 24), *T = X + xv_of(m);
        HVX_Vector F[8], mh = zero, mm = zero, ml = zero, fs = zero, c;
        if (m == 741u) {
            #pragma unroll
            for (int v = 0; v < 4; v++) {
                const HVX_Vector q = AND(S[v], B(0x0F)), n = SHR(S[v], 4);
                F[2 * v] = AND(q, lowb); F[2 * v + 1] = Q6_Vuh_vlsr_VuhR(q, 8);
                DIG(n, X + 3 * v)
            }
        } else {
            #pragma unroll
            for (int v = 0; v < (m == 743u ? 2 : 1); v++) {
                const HVX_Vector sl = S[v], sh = SHR(sl, 4), L = LUT(sl, fac), H = LUT(sh, fac), gl = LUT(sl, sfac), gh = LUT(sh, sfac), *x = X + 6 * v;
                F[4 * v] = AND(L, lowb); F[4 * v + 1] = Q6_Vuh_vlsr_VuhR(L, 8); F[4 * v + 2] = AND(H, lowb); F[4 * v + 3] = Q6_Vuh_vlsr_VuhR(H, 8);
                DIG(gl, x) DIG(gh, x + 3)
                if (m == 743u) {
                    const HVX_Vector y = v ? Q6_Vh_vasl_VhR(S[2], 1) : S[2], sb = OR(AND(sl, B(0x77)), AND(y, B(0x88))), el = LUT(sb, sfac), eh = LUT(SHR(sb, 4), sfac);
                    DIG(el, x + 12) DIG(eh, x + 15)
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const HVX_Vector p = W[2 * t], q = W[2 * t + 1], p4 = SHR(p, 4), q4 = SHR(q, 4), *a = A + 8 * t;
            HVX_Vector s0, s1, i;
            if (m == 741u) { s0 = Q6_Vw_vrmpy_VubVb(AND(p, l2), a[0]); s1 = Q6_Vw_vrmpy_VubVb(AND(p, h2), a[1]); }
            else if (m == 742u) { s0 = MACU(I[t], AND(p, l2), a[0]); s1 = Q6_Vw_vrmpy_VubVb(AND(p, h2), a[1]); }
            else { s0 = MACU(I[2 * t], AND(p, l2), a[0]); s1 = MACU(I[2 * t + 1], AND(p, h2), a[1]); }
            s0 = MACU(s0, AND(p4, l2), a[2]); s1 = MACU(s1, AND(p4, h2), a[3]);
            s0 = MACU(s0, AND(q, l2), a[4]); s1 = MACU(s1, AND(q, h2), a[5]);
            s0 = MACU(s0, AND(q4, l2), a[6]); s1 = MACU(s1, AND(q4, h2), a[7]);
            __asm__ __volatile__("" ::: "memory"); /* keeps the scheduler inside one tile: fewer vector spills */
            if (m == 742u) { /* one scale per tile */
                const HVX_Vector s = Q6_Vw_vaslacc_VwVwR(s1, s0, 2);
                i = (t & 1) ? Q6_Vw_vmpyio_VwVh(s, F[t >> 1]) : MULE(zero, s, F[t >> 1]);
            } else i = Q6_Vw_vaslacc_VwVwR(Q6_Vw_vmpyio_VwVh(s1, F[t]), MULE(zero, s0, F[t]), 2);
            fs = FADD(fs, FMUL(SF(i), T[t]));
        }
        const HVX_Vector ms = FMUL(SF(Q6_Vw_vaslacc_VwVwR(ml, Q6_Vw_vaslacc_VwVwR(mm, mh, 7), 7)), T[8]);
        if (m == 741u) c = Q6_Vsf_vsub_VsfVsf(FMUL(fs, fp16_sf(D[b], lo16)), FMUL(ms, fp16_sf(Q6_V_vror_VR(D[b], 64), lo16)));
        else { HVX_Vector raw = D[b >> 1]; if (b & 1u) raw = Q6_V_vror_VR(raw, 64); c = FMUL(FADD(fs, ms), fp16_sf(raw, lo16)); }
        acc = FADD(acc, c);
        W += 16; S += sv; A += av_of(m);
    }
#undef DIG
    return FMUL(acc, Q6_V_vsplat_R(0x3E800000)); /* 1/4 */
}
/* 747: grid label per 8 columns, then one sign bit per column */
INL HVX_Vector strip_747(const uint8_t *strip, const uint8_t *act, uint32_t nblk) {
    const HVX_Vector zero = Q6_V_vzero(), lowb = Q6_Vh_vsplat_R(0x00FF), lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), one = B(1), m4 = B(0x0F);
    const HVX_Vector *g0 = (const HVX_Vector *)pk_xxs_t0, *g1 = (const HVX_Vector *)pk_xxs_t1, vt = *(const HVX_Vector *)pk_mag2;
    const HVX_Vector t0a = g0[0], t0b = g0[1], t1a = g1[0], t1b = g1[1];
    const HVX_Vector *W = (const HVX_Vector *)strip, *S = W + nblk * 16u, *D = S + nblk, *A = (const HVX_Vector *)act;
    HVX_Vector acc = zero;
    for (uint32_t b = 0; b < nblk; b++) {
        const HVX_Vector n0 = AND(S[b], m4), n1 = SHR(S[b], 4), L = OR(Q6_Vb_vadd_VbVb(n0, n0), one), H = OR(Q6_Vb_vadd_VbVb(n1, n1), one);
        const HVX_Vector F[4] = { AND(L, lowb), Q6_Vuh_vlsr_VuhR(L, 8), AND(H, lowb), Q6_Vuh_vlsr_VuhR(H, 8) };
        HVX_Vector fs = zero, raw = D[b >> 1]; if (b & 1u) raw = Q6_V_vror_VR(raw, 64);
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const HVX_Vector *a = A + 8 * t, sg = W[2 * t + 1], q0 = lut256(W[2 * t], t0a, t0b), q1 = lut256(W[2 * t], t1a, t1b);
            HVX_Vector s0 = zero, s1 = zero;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const HVX_Vector g = j < 4 ? q0 : q1; HVX_Vector v = LUT((j & 3) ? SHR(g, 2 * (j & 3)) : g, vt);
                v = Q6_Vb_condnac_QVbVb(Q6_Q_vand_VR(sg, (int32_t)(0x01010101u << j)), v, Q6_Vb_vadd_VbVb(v, v));
                if (j & 1) s1 = MAC(s1, v, a[j]); else s0 = MAC(s0, v, a[j]);
            }
            s0 = Q6_Vw_vadd_VwVw(s0, s1);
            fs = FADD(fs, FMUL(SF((t & 1) ? Q6_Vw_vmpyio_VwVh(s0, F[t >> 1]) : MULE(zero, s0, F[t >> 1])), A[64 + t])); /* one input scale per tile */
        }
        acc = FADD(acc, FMUL(fs, fp16_sf(raw, lo16))); W += 16; A += 72;
    }
    return FMUL(acc, Q6_V_vsplat_R(0x3E000000));
}
/* 700, 719: fp16 products of column pairs, summed as sf */
INL HVX_Vector fk_float(const uint32_t m, const uint8_t *strip, const uint8_t *act, uint32_t nblk) {
    const HVX_Vector *W = (const HVX_Vector *)strip, *A = (const HVX_Vector *)act, keep = Q6_Vh_vsplat_R(0xBF80);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t b = 0; b < nblk; b++, A += 129) {
        HVX_VectorPair s = Q6_W_vzero();
        #pragma unroll(4)
        for (int i = 0; i < 64; i++) {
            if (m == 700u) { s = Q6_Wsf_vmpyacc_WsfVhfVhf(s, W[0], A[2 * i]); s = Q6_Wsf_vmpyacc_WsfVhfVhf(s, W[1], A[2 * i + 1]); W += 2; }
            else { /* bytes j0 j2 j1 j3; sign, exponent and mantissa moved to their fp16 places: 1/256 of the value */
                const HVX_Vector v = *W++;
                s = Q6_Wsf_vmpyacc_WsfVhfVhf(s, AND(Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(v, 8), 1), keep), A[2 * i]);
                s = Q6_Wsf_vmpyacc_WsfVhfVhf(s, AND(Q6_Vh_vasr_VhR(v, 1), keep), A[2 * i + 1]);
            }
        }
        acc = FADD(acc, FMUL(FADD(Q6_V_lo_W(s), Q6_V_hi_W(s)), A[128]));
    }
    return m == 719u ? FMUL(acc, Q6_V_vsplat_R(0x43800000)) : acc;
}
/* one block of input as fp16 column pairs, scaled to at most 1 */
static int fk_act_float(const float *x, uint8_t *act, uint32_t b0, uint32_t b1) {
    for (uint32_t b = b0; b < b1; b++) {
        const HVX_Vector *xv = (const HVX_Vector *)(x + b * 256u); HVX_Vector *o = (HVX_Vector *)act + (uint64_t)b * 129u;
        int32_t w[128] __attribute__((aligned(128))); float a; const uint32_t bits = amax_bits(xv, 8u);
        if (bits >= 0x7F800000u) return -55;
        memcpy(&a, &bits, 4);
        const int z = a < 1e-30f; const HVX_Vector is = vsf(z ? 0.0f : 1.0f / a);
        for (uint32_t i = 0; i < 4u; i++) ((HVX_Vector *)w)[i] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(FMUL(xv[2 * i], is), FMUL(xv[2 * i + 1], is)));
        for (uint32_t i = 0; i < 128u; i++) o[i] = Q6_V_vsplat_R(w[i]);
        o[128] = vsf(z ? 0.0f : a);
    }
    return 0;
}
