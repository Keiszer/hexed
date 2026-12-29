#ifndef SC3_PP_INT_H
#define SC3_PP_INT_H
/* Products of 16-bit inputs and 8-bit weights on HMX for the prompt batches (SC3_PP_INT), about twice as fast as fp16. Include after sc3_pp_hvx.h or the same names.
 *
 * Inputs: q = round(x 2^k), k per token from its largest value and its norm (power): |q| < 2^15 and |q| <= 2^17.5 as a vector, stored as q + 2^15. An activation tile
 * (32 tokens, 32 inputs) holds token i at byte 64 i: 32 low bytes, then 32 high bytes, the inputs in the weights' order (sc3_fmt_bytes.inc). Weights: w = round(weight / s),
 * |w| <= 127, s per output, so |sum of q w| <= 2^17.5 127 sqrt(K) stays inside the results' 16 bits with the exponents of int_e: nothing is ever clipped.
 * Results: u16 = floor((sum of (q + 2^15) w + 256 ib) / 2^(24 - e)) in the layout of an fp16 tile; ib takes the 2^15 out by the outputs' sums of w, puts 0 at 2^15 and rounds. */
/* builds with SC3_PP_PROF only: parts that run without integers after all, a bit each, from the upper half of a batch request's R: 1 experts, 2 mixes, 4 GDN's input matrix, 8 the output matrices of GDN and attention, 16 attention's queries, 32 attention over bytes */
#if defined SC3_PP_PROF && !defined SC3_PPX_CTL
extern uint32_t sc3_pp_int_off;
#define INT_ON(part) (!(sc3_pp_int_off & (part)))
#elif !defined INT_ON /* a test may say 0: the old way in a build with integers */
#define INT_ON(part) 1
#endif
#ifndef CV
#define CV(p) (*(const HVX_Vector *)(p))
#endif
INL uint32_t int_e(uint32_t K) { return K <= 512u ? 10u : K <= 2048u ? 9u : 8u; } /* for 256 to 8,192 inputs */
#define SGN16 Q6_Vh_vsplat_R(0x8000)
INL HVX_Vector FMULH(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, b)); }
/* byte orders within a vector, by vdelta and vrdelta (made by sim-test/ppmoe/benes.py): [0], [1]: from 64 halves of a token to two tiles' 32 low and 32 high bytes, for order 0 and 1;
 * [2], [3]: from halves of two tokens in turns to one's low and high bytes, then the other's; [4]: 4 x 4 bytes turned within every 16; [5]: the way back from [2] */
static const uint8_t __attribute__((aligned(128))) turn_a[6][128] = { { 0, 62, 1, 63, 3, 61, 2, 60, 7, 57, 6, 56, 4, 58, 5, 59, 15, 49, 14, 48, 12, 50, 13, 51, 8, 54, 9, 55, 11, 53, 10, 52, 31, 33, 30, 32, 28, 34, 29, 35, 24, 38, 25, 39, 27, 37, 26, 36, 16, 46, 17, 47, 19, 45, 18, 44, 23, 41, 22, 40, 20, 42, 21, 43, 0, 62, 1, 63, 3, 61, 2, 60, 7, 57, 6, 56, 4, 58, 5, 59, 15, 49, 14, 48, 12, 50, 13, 51, 8, 54, 9, 55, 11, 53, 10, 52, 31, 33, 30, 32, 28, 34, 29, 35, 24, 38, 25, 39, 27, 37, 26, 36, 16, 46, 17, 47, 19, 45, 18, 44, 23, 41, 22, 40, 20, 42, 21, 43 }, { 0, 50, 5, 55, 10, 56, 15, 61, 4, 54, 1, 51, 14, 60, 11, 57, 3, 49, 6, 52, 9, 59, 12, 62, 7, 53, 2, 48, 13, 63, 8, 58, 19, 33, 22, 36, 25, 43, 28, 46, 23, 37, 18, 32, 29, 47, 24, 42, 16, 34, 21, 39, 26, 40, 31, 45, 20, 38, 17, 35, 30, 44, 27, 41, 0, 50, 5, 55, 10, 56, 15, 61, 4, 54, 1, 51, 14, 60, 11, 57, 3, 49, 6, 52, 9, 59, 12, 62, 7, 53, 2, 48, 13, 63, 8, 58, 19, 33, 22, 36, 25, 43, 28, 46, 23, 37, 18, 32, 29, 47, 24, 42, 16, 34, 21, 39, 26, 40, 31, 45, 20, 38, 17, 35, 30, 44, 27, 41 }, { 0, 42, 85, 127, 2, 40, 87, 125, 3, 41, 86, 124, 1, 43, 84, 126, 6, 44, 83, 121, 4, 46, 81, 123, 5, 47, 80, 122, 7, 45, 82, 120, 11, 33, 94, 116, 9, 35, 92, 118, 8, 34, 93, 119, 10, 32, 95, 117, 13, 39, 88, 114, 15, 37, 90, 112, 14, 36, 91, 113, 12, 38, 89, 115, 22, 60, 67, 105, 20, 62, 65, 107, 21, 63, 64, 106, 23, 61, 66, 104, 16, 58, 69, 111, 18, 56, 71, 109, 19, 57, 70, 108, 17, 59, 68, 110, 29, 55, 72, 98, 31, 53, 74, 96, 30, 52, 75, 97, 28, 54, 73, 99, 27, 49, 78, 100, 25, 51, 76, 102, 24, 50, 77, 103, 26, 48, 79, 101 }, { 0, 34, 81, 115, 0, 34, 81, 115, 0, 34, 81, 115, 0, 34, 81, 115, 2, 32, 83, 113, 2, 32, 83, 113, 2, 32, 83, 113, 2, 32, 83, 113, 3, 33, 82, 112, 3, 33, 82, 112, 3, 33, 82, 112, 3, 33, 82, 112, 1, 35, 80, 114, 1, 35, 80, 114, 1, 35, 80, 114, 1, 35, 80, 114, 18, 48, 67, 97, 18, 48, 67, 97, 18, 48, 67, 97, 18, 48, 67, 97, 16, 50, 65, 99, 16, 50, 65, 99, 16, 50, 65, 99, 16, 50, 65, 99, 17, 51, 64, 98, 17, 51, 64, 98, 17, 51, 64, 98, 17, 51, 64, 98, 19, 49, 66, 96, 19, 49, 66, 96, 19, 49, 66, 96, 19, 49, 66, 96 }, { 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15 }, { 0, 6, 9, 15, 19, 21, 26, 28, 34, 36, 43, 45, 49, 55, 56, 62, 68, 66, 77, 75, 87, 81, 94, 88, 102, 96, 111, 105, 117, 115, 124, 122, 8, 14, 1, 7, 27, 29, 18, 20, 42, 44, 35, 37, 57, 63, 48, 54, 76, 74, 69, 67, 95, 89, 86, 80, 110, 104, 103, 97, 125, 123, 116, 114, 16, 22, 25, 31, 3, 5, 10, 12, 50, 52, 59, 61, 33, 39, 40, 46, 84, 82, 93, 91, 71, 65, 78, 72, 118, 112, 127, 121, 101, 99, 108, 106, 24, 30, 17, 23, 11, 13, 2, 4, 58, 60, 51, 53, 41, 47, 32, 38, 92, 90, 85, 83, 79, 73, 70, 64, 126, 120, 119, 113, 109, 107, 100, 98 } };
static const uint8_t __attribute__((aligned(128))) turn_b[6][128] = { { 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62 }, { 0, 14, 16, 30, 0, 14, 16, 30, 0, 14, 16, 30, 0, 14, 16, 30, 32, 46, 48, 62, 32, 46, 48, 62, 32, 46, 48, 62, 32, 46, 48, 62, 0, 14, 16, 30, 0, 14, 16, 30, 0, 14, 16, 30, 0, 14, 16, 30, 32, 46, 48, 62, 32, 46, 48, 62, 32, 46, 48, 62, 32, 46, 48, 62, 0, 14, 16, 30, 0, 14, 16, 30, 0, 14, 16, 30, 0, 14, 16, 30, 32, 46, 48, 62, 32, 46, 48, 62, 32, 46, 48, 62, 32, 46, 48, 62, 0, 14, 16, 30, 0, 14, 16, 30, 0, 14, 16, 30, 0, 14, 16, 30, 32, 46, 48, 62, 32, 46, 48, 62, 32, 46, 48, 62, 32, 46, 48, 62 }, { 0, 6, 8, 14, 16, 22, 24, 30, 32, 38, 40, 46, 48, 54, 56, 62, 64, 70, 72, 78, 80, 86, 88, 94, 96, 102, 104, 110, 112, 118, 120, 126, 0, 6, 8, 14, 16, 22, 24, 30, 32, 38, 40, 46, 48, 54, 56, 62, 64, 70, 72, 78, 80, 86, 88, 94, 96, 102, 104, 110, 112, 118, 120, 126, 0, 6, 8, 14, 16, 22, 24, 30, 32, 38, 40, 46, 48, 54, 56, 62, 64, 70, 72, 78, 80, 86, 88, 94, 96, 102, 104, 110, 112, 118, 120, 126, 0, 6, 8, 14, 16, 22, 24, 30, 32, 38, 40, 46, 48, 54, 56, 62, 64, 70, 72, 78, 80, 86, 88, 94, 96, 102, 104, 110, 112, 118, 120, 126 }, { 0, 18, 32, 50, 0, 18, 32, 50, 0, 18, 32, 50, 0, 18, 32, 50, 64, 82, 96, 114, 64, 82, 96, 114, 64, 82, 96, 114, 64, 82, 96, 114, 0, 18, 32, 50, 0, 18, 32, 50, 0, 18, 32, 50, 0, 18, 32, 50, 64, 82, 96, 114, 64, 82, 96, 114, 64, 82, 96, 114, 64, 82, 96, 114, 0, 18, 32, 50, 0, 18, 32, 50, 0, 18, 32, 50, 0, 18, 32, 50, 64, 82, 96, 114, 64, 82, 96, 114, 64, 82, 96, 114, 64, 82, 96, 114, 0, 18, 32, 50, 0, 18, 32, 50, 0, 18, 32, 50, 0, 18, 32, 50, 64, 82, 96, 114, 64, 82, 96, 114, 64, 82, 96, 114, 64, 82, 96, 114 }, { 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12 }, { 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126, 0, 42, 84, 126 } };
INL HVX_Vector bytes_to(HVX_Vector v, uint32_t t) { return Q6_V_vrdelta_VV(Q6_V_vdelta_VV(v, CV(turn_a[t])), CV(turn_b[t])); }
/* k in halves, from the largest magnitude (halves, as bits) and the sum of squares (floats, one for each pair of equal halves or alternating for two tokens) */
INL HVX_Vector power(HVX_Vector top, HVX_Vector sq) {
    const HVX_Vector es = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(sq, 23), Q6_V_vsplat_R(127)), em = Q6_Vuh_vlsr_VuhR(top, 10); /* + 15 */
    return Q6_Vh_vmin_VhVh(Q6_Vh_vmin_VhVh(Q6_Vh_vasr_VhR(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(34), Q6_Vh_vpacke_VwVw(es, es)), 1), Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(29), em)), Q6_Vh_vsplat_R(15));
}
INL HVX_Vector two_to(HVX_Vector k) { return Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(k, Q6_Vh_vsplat_R(15)), 10); } /* 2^k as halves, k from -14 to 15 */
/* The way back: a result times s 2^(24 - e - BACK), an output's scale, times 2^(BACK - k), a token's, which is added to the exponents of the scales. */
#define BACK 6
INL HVX_Vector back(HVX_Vector k) { return Q6_Vh_vasl_VhR(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(BACK), k), 10); }
INL HVX_Vector both(HVX_Vector s, HVX_Vector t) { return Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh(s, t), Q6_V_vzero()); } /* below fp16's range: 0 */
INL HVX_Vector real(HVX_Vector u, HVX_Vector f) { return FMULH(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(u, SGN16)), f); }

/* an output strip's bias bank (256 bytes) from its sums of w, and its scales twice a word as halves, times more (1, or what the caller takes out later) */
INL void int_bank(void *bank, HVX_Vector *scale, const int32_t *sums, const float *s, uint32_t e, float more) {
    HVX_Vector *b = (HVX_Vector *)bank; const HVX_Vector f = MUL(*(const HVX_Vector *)s, fl((float)(1u << (24u - e - BACK)) * more));
    b[0] = Q6_V_vsplat_R(e << 10); b[1] = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R((1u << (31u - e)) + (1u << (15u - e))), Q6_Vw_vasl_VwR(*(const HVX_Vector *)sums, 7)); *scale = Q6_Vhf_vcvt_VsfVsf(f, f);
}
/* the same with an exponent an output, as high as the size of its weights allows (sq: the sum of w^2): for matrices whose largest weight is far above the others, where int_e would leave the results a few steps */
INL void int_bank_fit(void *bank, HVX_Vector *scale, const int32_t *sums, HVX_Vector sq, const float *s) {
    HVX_Vector *b = (HVX_Vector *)bank; const HVX_Vector one = Q6_V_vsplat_R(1), f = MUL(Q6_Vsf_equals_Vw(sq), fl(32.0f * 1.01f)); /* 4^sh above 32 sq: |sum of q w| <= 2^17.5 sqrt(sq) < 2^15 2^sh */
    HVX_Vector sh = Q6_Vw_vasr_VwR(Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(f, 23), Q6_V_vsplat_R(125)), 1); sh = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(sh, Q6_V_vsplat_R(10)), Q6_V_vsplat_R(16));
    b[0] = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), sh), 10); b[1] = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(one, Q6_Vw_vadd_VwVw(sh, Q6_V_vsplat_R(7))), Q6_Vw_vasl_VwVw(one, Q6_Vw_vsub_VwVw(sh, Q6_V_vsplat_R(9)))), Q6_Vw_vasl_VwR(*(const HVX_Vector *)sums, 7));
    const HVX_Vector g = MUL(*(const HVX_Vector *)s, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(sh, Q6_V_vsplat_R(127 - BACK)), 23)); *scale = Q6_Vhf_vcvt_VsfVsf(g, g);
}
INL HVX_Vector two_strips(const HVX_Vector *s) { return Q6_Vh_vpacke_VwVw(s[1], s[0]); } /* the scales of two strips, 64 outputs in order */
/* the largest magnitude and the sum of squares of one token's K halves, all lanes alike */
INL void int_norm(const HVX_Vector *restrict x, uint32_t step, uint32_t nv, HVX_Vector *top_, HVX_Vector *sq) { /* nv vectors, even, step apart */
    const HVX_Vector mag = Q6_Vh_vsplat_R(0x7FFF); HVX_VectorPair p = HMUL(x[0], x[0]), q = HMUL(x[step], x[step]); HVX_Vector a = Q6_V_lo_W(p), b = Q6_V_hi_W(p), c = Q6_V_lo_W(q), e = Q6_V_hi_W(q), top = Q6_Vh_vmax_VhVh(Q6_V_vand_VV(x[0], mag), Q6_V_vand_VV(x[step], mag));
    for (uint32_t j = 2; j < nv; j += 2u) { const HVX_Vector y = x[(size_t)j * step], z = x[(size_t)(j + 1u) * step]; p = HMUL(y, y); q = HMUL(z, z); a = QADD(a, Q6_V_lo_W(p)); b = QADD(b, Q6_V_hi_W(p)); c = QADD(c, Q6_V_lo_W(q)); e = QADD(e, Q6_V_hi_W(q));
        top = Q6_Vh_vmax_VhVh(top, Q6_Vh_vmax_VhVh(Q6_V_vand_VV(y, mag), Q6_V_vand_VV(z, mag))); }
    HVX_Vector s = SF(QADD(QADD(a, b), QADD(c, e))); for (int z = 64; z >= 4; z >>= 1) s = ADD(s, Q6_V_vror_VR(s, z)); for (int z = 64; z >= 2; z >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, z));
    *top_ = top; *sq = s;
}
INL HVX_Vector to16(HVX_Vector x, HVX_Vector f) { return Q6_V_vxor_VV(Q6_Vh_vcvt_Vhf(FMULH(x, f)), SGN16); }
#ifndef SC3_PPM_SOFT_HMX
/* Banks of exponents and zero points: v79 and v81 hold four, chosen by the low bits of the load's address and by bits 12 and 13 of a cvt. v73 holds one, the last
 * loaded, and takes the output tiles of the accumulator in order, as the others do (sim-test/ihmx, on the NPU of an X1E80100, 2026-12-29). There each bank is loaded
 * right before its cvt: BANKS() loads them all up front where there are four, BANK() the one a cvt is about to use where there is one */
#if __HVX_ARCH__ < 75
#define BANKS(...)
#define BANK(b, i) asm volatile("bias = mxmem2(%0)" :: "r"(b) : "memory")
#else
#define BANKS(...) __VA_ARGS__
#define BANK(b, i)
#endif
/* nt output tiles, even; two at a time: their weights lie in turns, 1,024 bytes each for 32 inputs */
static void hmx_int(uint8_t *out, const uint8_t *act, const uint8_t *wgt, const uint8_t *bank, uint32_t mt, uint32_t nt, uint32_t kt) {
    const uint32_t loops = kt / 32u, rem = kt % 32u, rng = rem ? TILE * rem - 1u : 0u;
    asm volatile("mxclracc" ::: "memory");
    for (uint32_t n = 0; n < nt; n += 2u) {
        BANKS(asm volatile("bias = mxmem2(%0)" :: "r"(bank + n * 256u) : "memory"); asm volatile("bias = mxmem2(%0)" :: "r"((uint32_t)(uintptr_t)(bank + (n + 1u) * 256u) | 2u) : "memory");)
        for (uint32_t m = 0; m < mt; m++) { const uint8_t *a = act + m * kt * TILE, *w = wgt + n / 2u * kt * TILE; uint8_t *d = out + (m * nt + n) * TILE;
            for (uint32_t l = 0; l < loops; l++, a += 65536u, w += 65536u) asm volatile("{ activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %1):deep }" :: "r"(a), "r"(65535u), "r"(w) : "memory");
            if (rem) asm volatile("{ activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %1):deep }" :: "r"(a), "r"(rng), "r"(w) : "memory");
            BANK(bank + n * 256u, 0u); asm volatile("cvt.uh = acc(%0):2x1" :: "r"(1u << 15) : "memory"); asm volatile("mxmem(%0, %1) = cvt" :: "r"(d), "r"(0u) : "memory");
            BANK(bank + (n + 1u) * 256u, 2u); asm volatile("cvt.uh = acc(%0):2x1" :: "r"(1u << 15 | 2u << 12) : "memory"); asm volatile("mxmem(%0, %1) = cvt" :: "r"(d + TILE), "r"(0u) : "memory"); }
    }
    asm volatile("syncht" ::: "memory");
}
#else
void hmx_int(uint8_t *out, const uint8_t *act, const uint8_t *wgt, const uint8_t *bank, uint32_t mt, uint32_t nt, uint32_t kt);
#endif
#endif
