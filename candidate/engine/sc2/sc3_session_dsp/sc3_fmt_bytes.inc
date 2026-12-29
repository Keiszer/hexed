/* Weights as signed bytes for integer products on HMX, for the batched prompt path (weight.b with 16-bit inputs, SC3_PP_INT).
 *
 * One strip (32 outputs, K inputs) at a time: every output is scaled by its own largest weight, w = round(weight / scale), |w| <= 127, so a strip also gives 32 scales
 * and the sum of every output's w, which takes the inputs' zero point out of the results.
 * A tile (32 inputs) is 8 vectors, word j = output j, its bytes four inputs, in one of two orders, which the caller gives the activations too: 0: 0 1 2 .. 31;
 * 1: within each half of 16 the transposed 4 x 4: 0 4 8 12, 1 5 9 13, .. (as 761 and 762 store them). The other order costs a few shuffles. */
INL HVX_Vector ib_four(HVX_Vector m) { m = AND(m, Q6_V_vsplat_R(255)); m = Q6_Vw_vaslacc_VwVwR(m, m, 8); return Q6_Vw_vaslacc_VwVwR(m, m, 16); } /* a byte a word -> all four */
INL HVX_Vector ib_mul(HVX_Vector fx, HVX_Vector n) { return Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vmpyio_VwVh(fx, Q6_Vw_vasl_VwR(n, 16)), Q6_V_vsplat_R(32768)), 16); } /* round(fx n / 65536), n a small integer */
INL HVX_Vector ib_wmax(HVX_Vector b) { b = Q6_Vub_vmax_VubVub(b, Q6_Vuw_vlsr_VuwR(b, 16)); b = Q6_Vub_vmax_VubVub(b, Q6_Vuw_vlsr_VuwR(b, 8)); return AND(b, Q6_V_vsplat_R(255)); } /* largest byte of every word */
/* tables for vlut32, segment n: bytes 2 i + n (n < 2), 64 + 2 i + n - 2. Bits 3 and 4 of an index (740), 4 (646) belong to other codes: ignored */
static const int8_t __attribute__((aligned(128))) ib_740_m[128] = { -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, -4, -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3 }, ib_646_m[128] = { -127, -127, -104, -104, -83, -83, -65, -65, -49, -49, -35, -35, -22, -22, -10, -10, 1, 1, 13, 13, 25, 25, 38, 38, 53, 53, 69, 69, 89, 89, 113, 113, -127, -127, -104, -104, -83, -83, -65, -65, -49, -49, -35, -35, -22, -22, -10, -10, 1, 1, 13, 13, 25, 25, 38, 38, 53, 53, 69, 69, 89, 89, 113, 113, -127, -127, -104, -104, -83, -83, -65, -65, -49, -49, -35, -35, -22, -22, -10, -10, 1, 1, 13, 13, 25, 25, 38, 38, 53, 53, 69, 69, 89, 89, 113, 113, -127, -127, -104, -104, -83, -83, -65, -65, -49, -49, -35, -35, -22, -22, -10, -10, 1, 1, 13, 13, 25, 25, 38, 38, 53, 53, 69, 69, 89, 89, 113, 113 };
#ifdef SC3_LOOPS73 /* v73: split for one shift a packet (sim-test/chip/split73.py, CMakeLists.txt) */
#include "v73/sc3_ib_loops.inc"
#else
#include "sc3_ib_loops.inc"
#endif
/* the loops with their constants, each a function: the threads have 16 KB of stack */
#define IB_LOOP(m) static __attribute__((noinline)) void ib_loop_##m(const uint8_t *s, HVX_Vector *out, uint32_t nb, HVX_Vector *sum, uint32_t sh) { HVX_Vector c[] = SC3_IB_C_##m; sc3_ib_##m(s, out, nb, c, sh); *sum = c[sizeof c / sizeof c[0] - 1u]; }
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73) /* 761 and 762 (sc3_quasar_kern.c) */
IB_LOOP(761) IB_LOOP(762)
#endif
IB_LOOP(646) IB_LOOP(646t) IB_LOOP(753) IB_LOOP(753t) IB_LOOP(752) IB_LOOP(752t)
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
#ifdef SC3_LOOPS73 /* v73: split for one shift a packet (sim-test/chip/split73.py, CMakeLists.txt) */
#include "v73/sc3_iq2_bytes.inc"
#else
#include "sc3_iq2_bytes.inc"
#endif
IB_LOOP(765) IB_LOOP(766) IB_LOOP(767) IB_LOOP(768) IB_LOOP(769)
#define IB_S66(s, b) iq2_scales66((const HVX_Vector *)(s) + 16u * (b))
#else
#define IB_S66(s, b) Q6_V_vzero()
#endif
#define IB_LOOP2(m) static __attribute__((noinline)) void ib_loop_##m(const uint8_t *s, HVX_Vector *out, uint32_t nb, HVX_Vector *sum, const HVX_Vector *S, const HVX_Vector *f, uint32_t sh) { \
    struct { HVX_Vector c[sizeof (HVX_Vector[]) SC3_IB_C_##m / sizeof(HVX_Vector)]; const void *p[2]; } k = { SC3_IB_C_##m, { S, f } }; sc3_ib_##m(s, out, nb, k.c, sh); *sum = k.c[sizeof k.c / sizeof k.c[0] - 1u]; }
IB_LOOP2(740) IB_LOOP2(740t) IB_LOOP2(756) IB_LOOP2(756t)
/* The factors of a block's 8 tiles, f n for the scale numbers n = 2 nibble + 1 in S (nibble of tile t: bits 4t + 1 .. 4t + 4, wrapping), as four equal bytes an output, to the last vector of every tile's place. f: below 127.5 / n */
INL void ib_factors(HVX_Vector S, HVX_Vector f, HVX_Vector *out, uint32_t step) {
    const HVX_Vector F = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_equals_Vsf(FMUL(f, vsf(65536.0f))), Q6_V_vsplat_R(128)), 8), f2 = OR(AND(F, Q6_V_vsplat_R(0xFFFF)), Q6_Vw_vasl_VwR(F, 16)), one = Q6_Vh_vsplat_R(128), m = Q6_Vh_vsplat_R(0x0F00);
    S = OR(Q6_Vuw_vlsr_VuwR(S, 1), Q6_Vw_vasl_VwR(S, 31)); const HVX_Vector n[4] = { Q6_Vh_vasl_VhR(S, 8), Q6_Vh_vasl_VhR(S, 4), S, Q6_Vuh_vlsr_VuhR(S, 4) }; HVX_Vector h[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) h[i] = Q6_Vh_vmpy_VhVh_s1_rnd_sat(f2, OR(AND(n[i], m), one)); /* tiles i and 4 + i */
    const HVX_Vector a = Q6_Vb_vshuffe_VbVb(h[1], h[0]), b = Q6_Vb_vshuffe_VbVb(h[3], h[2]); /* 0 1 4 5, 2 3 6 7 */
    #pragma unroll
    for (int t = 0; t < 8; t++) { uint32_t c = 0; for (uint32_t i = 0; i < 4u; i++) c |= (i ^ (uint32_t)((t & 1) | (t >> 2) << 1)) << 8 * i; out[(size_t)t * step + 7u] = Q6_V_vdelta_VV((t & 2) ? b : a, Q6_V_vsplat_R(c)); }
}
/* 752: every tile's number is a (code - 16) + c with a = d times one stored byte and c = 16 a - (d of the minimum) times another */
INL void ib_752(const HVX_Vector *S, HVX_Vector d, HVX_Vector dm, int t, HVX_Vector *a, HVX_Vector *c) {
    *a = FMUL(d, SF(ft_u8(S[t >> 2], t))); *c = Q6_Vsf_vsub_VsfVsf(FMUL(*a, vsf(16.0f)), FMUL(dm, SF(ft_u8(S[2 + (t >> 2)], t))));
}
INL HVX_Vector ib_round(HVX_Vector f) { return Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_equals_Vsf(f), Q6_V_vsplat_R(32768)), 16); } /* round(f / 65536) */
#define VMAX Q6_Vsf_vmax_VsfVsf
#define VABS Q6_Vsf_vabs_Vsf
INL void ib_strip(const uint32_t m, const uint8_t *s, uint32_t nb, uint32_t ord, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sum) { /* a tile every 16 vectors of out */
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), m4 = B(0x0F); const int hv = m == 766u || m == 767u || m == 769u /* two scales a tile */, s66 = m == 768u /* the scale in the sign bytes */, iq2 = m == 765u || s66 || hv, iq3 = m == 761u || m == 762u || iq2, k646 = m == 646u, k753 = m == 753u, k752 = m == 752u, made = m == 740u || m == 756u; /* made: the loop makes its factors */
    const uint32_t bv = m == 769u ? 20u : m == 767u ? 18u : iq2 ? 16u : m == 762u ? 28u : m == 756u ? 48u : k752 ? 40u : 24u, nkt = nb * 8u, ds = k752 ? 128u : 64u; const uint32_t sh = m == 762u || k752 ? 4u : m == 761u || iq2 ? 6u : m == 740u ? 2u : 7u; /* 2^sh: at least the largest code */
    const uint8_t *dp = iq3 ? s + nb * (bv + 1u + hv - s66) * 128u : made || k752 ? s + nb * (bv + 4u) * 128u : k646 ? s + nkt * 544u : s + nkt * 1024u; const HVX_Vector *S = (const HVX_Vector *)(s + nb * bv * 128u);
    HVX_Vector top = Q6_V_vzero(), d[SC3_QK_BYTES_K / 256u];
    for (uint32_t b = 0; b < nb; b++) { HVX_Vector q; /* the largest factor of a block's codes; 752: the largest weight */
        if (k753) { for (uint32_t t = 0; t < 8u; t++) top = VMAX(top, VABS(fp16_sf(ft_uv(dp + (b * 8u + t) * 64u), lo16))); continue; }
        d[b] = fp16_sf(ft_uv(dp + b * ds), lo16);
        if (k752) { const HVX_Vector dm = fp16_sf(ft_uv(dp + b * ds + 64u), lo16);
            #pragma unroll
            for (int t = 0; t < 8; t++) { HVX_Vector a, c; ib_752(S + 4u * b, d[b], dm, t, &a, &c); const HVX_Vector a16 = VABS(FMUL(a, vsf(16.0f))); top = VMAX(top, VMAX(a16, Q6_Vsf_vadd_VsfVsf(a16, VABS(c)))); } /* |a (code - 16) + c| */
            continue; }
        if (iq3) { const HVX_Vector x = hv ? S[2u * b] : s66 ? IB_S66(s, b) : iq2 ? S[b] : OR(Q6_Vuw_vlsr_VuwR(S[b], 1), Q6_Vw_vasl_VwR(S[b], 31)); q = ft_odd(ib_wmax(Q6_Vub_vmax_VubVub(AND(x, m4), AND(SHR(x, 4), m4))));
            if (hv) { const HVX_Vector y = S[2u * b + 1u]; q = Q6_Vsf_vmax_VsfVsf(q, ft_odd(ib_wmax(Q6_Vub_vmax_VubVub(AND(y, m4), AND(SHR(y, 4), m4))))); } }
        else if (made) { const HVX_Vector *x = S + 4u * b; q = SF(ib_wmax(Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(Q6_Vb_vabs_Vb(x[0]), Q6_Vb_vabs_Vb(x[1])), Q6_Vub_vmax_VubVub(Q6_Vb_vabs_Vb(x[2]), Q6_Vb_vabs_Vb(x[3]))))); }
        else { const uint8_t *x = s + nkt * 512u + b * 256u; q = Q6_V_vzero(); for (int i = 0; i < 2; i++) q = Q6_Vub_vmax_VubVub(q, Q6_Vb_vabs_Vb(ft_uv(x + i * 128))); /* 32 bytes a tile, a byte an output */
            q = Q6_Vub_vmax_VubVub(q, Q6_V_vror_VR(q, 64)); q = Q6_Vub_vmax_VubVub(q, Q6_V_vror_VR(q, 32)); q = SF(ft_bw((const uint8_t *)&q)); }
        top = VMAX(top, FMUL(VABS(d[b]), q)); }
    top = VMAX(top, vsf(1e-30f)); HVX_Vector inv = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), top); /* 1 / top: three Newton steps */
    for (int i = 0; i < 3; i++) inv = FMUL(inv, Q6_Vsf_vsub_VsfVsf(vsf(2.0f), FMUL(top, inv)));
    *scale = FMUL(top, vsf((k752 ? 1.0f : m == 761u || m == 756u ? 0.25f * (float)(1 << sh) : iq2 ? 0.125f * (float)(1 << sh) : (float)(1 << sh)) / 126.5f)); inv = FMUL(inv, vsf(126.5f * 65536.0f)); /* w = code n d / scale; the factor on the codes, code n d 2^sh / scale, stays below 127 */
    for (uint32_t b = 0; b < nb; b++) { HVX_Vector *o = out + (size_t)b * 128u; const HVX_Vector f = k753 || k752 ? inv : FMUL(d[b], inv);
        if (hv) { const HVX_Vector f1 = FMUL(f, vsf(1.0f / 65536.0f)); for (int h = 0; h < 2; h++) { const HVX_Vector y = S[2u * b + h]; ib_factors(Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(y, 31), y, 1), f1, o - 4 + 4 * h, 16u); } } /* the halves' factors in vectors 3 and 7 */
        else if (iq3) ib_factors(iq2 ? Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(s66 ? IB_S66(s, b) : S[b], 31), s66 ? IB_S66(s, b) : S[b], 1) : S[b], FMUL(f, vsf(1.0f / 65536.0f)), o, 16u);
        else if (made) { const HVX_Vector F = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_equals_Vsf(f), Q6_V_vsplat_R(256)), 9); d[b] = OR(AND(F, Q6_V_vsplat_R(0xFFFF)), Q6_Vw_vasl_VwR(F, 16)); } /* 2^7 times the factor, twice a word: the loop takes it times the stored numbers */
        else if (k752) { const HVX_Vector dm = fp16_sf(ft_uv(dp + b * ds + 64u), lo16); for (int t = 0; t < 8; t++) { HVX_Vector a, c; ib_752(S + 4u * b, d[b], dm, t, &a, &c); o[t * 16 + 7] = ib_four(ib_round(FMUL(FMUL(a, vsf(16.0f)), f))); o[t * 16 + 3] = ib_four(ib_round(FMUL(c, f))); } }
        else if (k753) { for (uint32_t t = 0; t < 8u; t++) o[t * 16u + 7u] = ib_four(ib_round(FMUL(fp16_sf(ft_uv(dp + (b * 8u + t) * 64u), lo16), f))); }
        else { const HVX_Vector fx = Q6_Vw_equals_Vsf(f); for (uint32_t t = 0; t < 8u; t++) o[t * 16u + 7u] = ib_four(ib_mul(fx, Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(ft_bw(s + nkt * 512u + (b * 8u + t) * 32u), 24), 24))); } }
#define IB_RUN(m) if (ord) ib_loop_##m##t(s, out, nb, sum, sh); else ib_loop_##m(s, out, nb, sum, sh)
#define IB_RUN2(m) if (ord) ib_loop_##m##t(s, out, nb, sum, S, d, sh); else ib_loop_##m(s, out, nb, sum, S, d, sh)
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
    if (m == 761u) ib_loop_761(s, out, nb, sum, sh); else if (m == 762u) ib_loop_762(s, out, nb, sum, sh); /* only order 1 */
    else if (m == 765u) ib_loop_765(s, out, nb, sum, sh); else if (m == 766u) ib_loop_766(s, out, nb, sum, sh); else if (m == 767u) ib_loop_767(s, out, nb, sum, sh); else if (m == 768u) ib_loop_768(s, out, nb, sum, sh); else if (m == 769u) ib_loop_769(s, out, nb, sum, sh);
    else
#endif
    if (k646) { IB_RUN(646); } else if (k753) { IB_RUN(753); } else if (k752) { IB_RUN(752); } else if (m == 756u) { IB_RUN2(756); } else { IB_RUN2(740); }
}
/* strips [r0, r1) of 32 outputs, K inputs (whole blocks of 256, at most 4,096), as pairs of strips for weight.b:deep: tile k of strip r at out + (r / 2 * K / 16 + 2 k + r % 2) * 1,024. scale and sums: [32] a strip */
#define IB_CASE_(m, first) static __attribute__((noinline)) void ib_strips_##m(const uint8_t *strips, uint32_t sb, uint32_t K, uint32_t ord, uint32_t r0, uint32_t r1, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sums) { first \
    for (uint32_t r = r0; r < r1; r++) ib_strip(m##u, strips + (uint64_t)r * sb, K / 256u, ord, out + ((size_t)(r / 2u) * (K / 16u) + r % 2u) * 8u, scale + r, sums + r); }
#define IB_CASE(m) IB_CASE_(m, )
IB_CASE(761) IB_CASE(762) IB_CASE(740) IB_CASE(646) IB_CASE(753) IB_CASE(752) IB_CASE(756)
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
IB_CASE(765) IB_CASE(766) IB_CASE(767) IB_CASE_(768, SC3_OLD_SHIFT(1)) IB_CASE(769)
#define IB_765(m) (m) == 765u ? ib_strips_765 : (m) == 766u ? ib_strips_766 : (m) == 767u ? ib_strips_767 : (m) == 768u ? ib_strips_768 : (m) == 769u ? ib_strips_769 :
#else
#define IB_765(m)
#endif
#ifdef SC3_STEPS
#include "sc3_ib_q4.inc"
#define IB_Q4(m) (m) == 628u ? ib_strips_628 : (m) == 733u ? ib_strips_733 :
#define IB_Q4_OK(m, ord) || (sc3_qk_more && ((m) == 628u || (m) == 733u) && !(ord))
#define IB_K_MAX (sc3_qk_more ? SC3_QK_BYTES_K : 4096u)
uint32_t sc3_qk_more;
#else
#define IB_Q4(m)
#define IB_Q4_OK(m, ord)
#define IB_K_MAX SC3_QK_BYTES_K
#endif
void sc3_qk_bytes(uint32_t mode, const uint8_t *strips, uint32_t K, uint32_t ord, uint32_t r0, uint32_t r1, void *out, float *scale, int32_t *sums) {
    const uint32_t sb = K / 32u * sc3_qk_tile_bytes(mode); void (*const f)(const uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, HVX_Vector *, HVX_Vector *, HVX_Vector *) = IB_765(mode) IB_Q4(mode) mode == 761u ? ib_strips_761 : mode == 762u ? ib_strips_762 : mode == 740u ? ib_strips_740 : mode == 646u ? ib_strips_646 : mode == 752u ? ib_strips_752 : mode == 756u ? ib_strips_756 : ib_strips_753;
    f(strips, sb, K, ord, r0, r1, (HVX_Vector *)out, (HVX_Vector *)scale, (HVX_Vector *)sums);
}
int sc3_qk_bytes_ok(uint32_t mode, uint32_t K, uint32_t ord) { return (((mode == 761u || mode == 762u || (mode >= 765u && mode <= 769u && sc3_qk_tile_bytes(mode))) && ord) || mode == 740u || mode == 646u || mode == 753u || mode == 752u || mode == 756u IB_Q4_OK(mode, ord)) && K && K % 256u == 0u && K <= IB_K_MAX; }
