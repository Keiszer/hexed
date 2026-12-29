/* sc3_qk_bytes for the steps of a few tokens (SC3_PP_SMALL), one strip: the same bytes (752: see there), scales and sums, with less work around the loops. Included after sc3_fmt_bytes.inc.
 * There, 752, 753 and 646 spend more time on their factors than in the loop itself: 752 makes every tile's two numbers twice, for the largest weight and for the bytes, and all three make one tile's
 * after the other's, each waiting for the last result. Here a block's tiles go side by side. */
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
/* 752 with the strip's largest weights known (top, 32 floats). A tile's two numbers are round(a f) and round((a - dm v) f) with a = 16 d u; u and v have six bits, d and dm belong to the block. As whole numbers with 24
 * bits after the point, 16 d f and dm f are made once a block, and a tile takes two multiplications instead of five and no conversion; |a| and |a - dm v| are at most top, so 126.5 and the half stay below 2^31. The
 * fourth byte is the number. sc3_qk_bytes makes them with floats of 24 bits in all, so a number that lies within about 1 / 20,000 of a half may be rounded the other way there: sim-test/ppfew/bytes.sh counts these. */
#define FOURTH Q6_V_vsplat_R(0x00010203)
INL void ib_halves(HVX_Vector *u, HVX_Vector s, HVX_Vector m) { u[0] = AND(s, m); u[1] = Q6_Vuw_vlsr_VuwR(u[0], 16); u[2] = AND(Q6_Vuw_vlsr_VuwR(s, 8), m); u[3] = Q6_Vuw_vlsr_VuwR(s, 24); } /* the bytes 0, 2, 1 and 3 of every word in the lower halves, which are what vmpyie takes */
INL void ib_block(HVX_Vector *restrict p, const HVX_Vector *restrict S, HVX_Vector F, HVX_Vector G, HVX_Vector half, HVX_Vector fourth, HVX_Vector m) { HVX_Vector u[8], v[8], x[8];
    #pragma unroll
    for (uint32_t h = 0; h < 2u; h++) { ib_halves(u + 4u * h, S[h], m); ib_halves(v + 4u * h, S[2u + h], m); }
    EIGHT(t) { x[t] = Q6_Vw_vmpyieacc_VwVwVuh(half, F, u[t]); p[16u * t + 7u] = Q6_V_vdelta_VV(x[t], fourth); }
    EIGHT(t) p[16u * t + 3u] = Q6_V_vdelta_VV(Q6_Vw_vmpyieacc_VwVwVuh(x[t], G, v[t]), fourth); }
static __attribute__((noinline)) void ib_kept_752(const uint8_t *s, uint32_t nb, uint32_t ord, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sum, HVX_Vector top) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), half = Q6_V_vsplat_R(1 << 23), fourth = FOURTH, m = Q6_V_vsplat_R(0x00FF00FF), *restrict S = (const HVX_Vector *)(s + nb * 5120u), *restrict dp = S + 4u * nb; HVX_Vector f, fu, fv, *restrict p = out; ib_scale(top, 1.0f, scale, &f);
    fu = FMUL(f, vsf(4096.0f)); fv = FMUL(f, vsf(-256.0f)); /* f has 2^16; 16 * 2^8 and -2^8 */
    /* the next block's factors, a chain of a dozen steps, are made beside this block's multiplications */
#define FACTORS(b) const HVX_Vector raw = dp[b], F1 = Q6_Vw_equals_Vsf(FMUL(fp16_sf(raw, lo16), fu)), G1 = Q6_Vw_equals_Vsf(FMUL(fp16_sf(Q6_V_vror_VR(raw, 64), lo16), fv))
    HVX_Vector F, G; { FACTORS(0); F = F1; G = G1; }
    for (uint32_t b = 1; b < nb; b++, S += 4, p += 128) { FACTORS(b); ib_block(p, S, F, G, half, fourth, m); F = F1; G = G1; }
    ib_block(p, S, F, G, half, fourth, m);
#undef FACTORS
    if (ord) ib_loop_752t(s, out, nb, sum, 4u); else ib_loop_752(s, out, nb, sum, 4u);
}
/* note: or NULL; gets the largest weights. They are looked for first; the rest is ib_kept_752, so that the bytes do not depend on whether they were known */
static __attribute__((noinline)) void ib_few_752(const uint8_t *s, uint32_t nb, uint32_t ord, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sum, HVX_Vector *note) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), f16 = vsf(16.0f); const HVX_Vector *S = (const HVX_Vector *)(s + nb * 5120u); const uint8_t *dp = s + nb * 5632u; HVX_Vector tp[2] = { Q6_V_vzero(), Q6_V_vzero() };
    for (uint32_t b = 0; b < nb; b++, S += 4, dp += 128) { const HVX_Vector raw = *(const HVX_Vector *)dp, d = fp16_sf(raw, lo16), dm = fp16_sf(Q6_V_vror_VR(raw, 64), lo16);
        #pragma unroll
        for (uint32_t h = 0; h < 2u; h++) { HVX_Vector u[4], v[4], a[4], q[4], c[4], g[4]; ib_u8x4(u, S[h]); ib_u8x4(v, S[2u + h]);
            FOUR(t) a[t] = SFQ(QMULF(d, u[t]));
            FOUR(t) q[t] = QMULF(a[t], f16);
            FOUR(t) a[t] = SFQ(q[t]);
            FOUR(t) c[t] = SFQ(Q6_Vqf32_vsub_Vqf32Vqf32(q[t], QMULF(dm, v[t])));
            FOUR(t) g[t] = Q6_Vsf_vadd_VsfVsf(VABS(a[t]), VABS(c[t]));
            tp[0] = VMAX(tp[0], VMAX(g[0], g[1])); tp[1] = VMAX(tp[1], VMAX(g[2], g[3])); } }
    tp[0] = VMAX(tp[0], tp[1]); if (note) *note = tp[0];
    ib_kept_752(s, nb, ord, out, scale, sum, tp[0]);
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
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), half = Q6_V_vsplat_R(32768), third = THIRD; const HVX_Vector *N = (const HVX_Vector *)(s + nb * 4096u); const uint8_t *dp = s + nb * 4352u; HVX_Vector top = Q6_V_vzero(), d[SC3_QK_BYTES_K / 256u], f;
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
/* The experts' formats: 761 and 762 (a nibble a tile, a half an output and block), 740 and 756 (signed bytes; their loops take the block's factor). In ib_strip one block waits for the other, 12 to 26 % of a
 * strip's time; here all N blocks (8: 2,048 inputs, 2: 512) go side by side. The same operations but for two multiplications that cancel (2^-16, 2^16), so the same bytes. */
#define BLOCKS(b) _Pragma("unroll") for (uint32_t b = 0; b < N; b++)
#define PAIRS(b) _Pragma("unroll") for (uint32_t b = 0; b < N; b += 2u)
/* d: the blocks' factors; q: the largest number of every block; the strip's largest weight */
INL HVX_Vector ib_tops(const uint32_t N, const HVX_Vector *restrict D, HVX_Vector *restrict d, const HVX_Vector *restrict q) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1); HVX_Vector g[8];
    PAIRS(b) { const HVX_Vector raw = D[b / 2u]; d[b] = fp16_sf(raw, lo16); d[b + 1u] = fp16_sf(Q6_V_vror_VR(raw, 64), lo16); }
    BLOCKS(b) g[b] = FMUL(VABS(d[b]), q[b]);
    for (uint32_t n = N / 2u; n; n /= 2u) _Pragma("unroll") for (uint32_t b = 0; b < n; b++) g[b] = VMAX(g[b], g[b + n]);
    return g[0];
}
INL void ib_iq3(const uint32_t m, const uint32_t N, const uint8_t *s, HVX_Vector *restrict out, HVX_Vector *scale, HVX_Vector *sum) {
    const HVX_Vector *restrict S = (const HVX_Vector *)(s + N * (m == 762u ? 28u : 24u) * 128u), m4 = B(0x0F), low = Q6_V_vsplat_R(255), n1 = Q6_V_vsplat_R(1), one = Q6_Vh_vsplat_R(128), mh = Q6_Vh_vsplat_R(0x0F00), r128 = Q6_V_vsplat_R(128); HVX_Vector x[8], q[8], d[8], F[8], f;
    BLOCKS(b) x[b] = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(S[b], 1), Q6_Vw_vasl_VwR(S[b], 31)); /* the number of tile t in bits 4 t to 4 t + 3 */
    BLOCKS(b) q[b] = Q6_Vub_vmax_VubVub(AND(x[b], m4), AND(SHR(x[b], 4), m4));
    BLOCKS(b) q[b] = Q6_Vub_vmax_VubVub(q[b], Q6_Vuw_vlsr_VuwR(q[b], 16));
    BLOCKS(b) q[b] = AND(Q6_Vub_vmax_VubVub(q[b], Q6_Vuw_vlsr_VuwR(q[b], 8)), low);
    BLOCKS(b) q[b] = SF(OR(Q6_Vw_vadd_VwVw(q[b], q[b]), n1)); /* 2 n + 1 */
    ib_scale(ib_tops(N, S + N, d, q), 16.0f, scale, &f);
    BLOCKS(b) F[b] = FMUL(d[b], f);
    BLOCKS(b) F[b] = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_equals_Vsf(F[b]), r128), 8);
    BLOCKS(b) F[b] = Q6_Vh_vshuffe_VhVh(F[b], F[b]);
    const HVX_Vector pick[4] = { Q6_V_vsplat_R(0x03020100), Q6_V_vsplat_R(0x02030001), Q6_V_vsplat_R(0x01000302), Q6_V_vsplat_R(0x00010203) }; /* byte 0, 1, 2 or 3 of every word, four times */
    #pragma clang loop unroll_count(2)
    for (uint32_t b = 0; b < N; b++, out += 128) { HVX_Vector h[4] = { Q6_Vh_vasl_VhR(x[b], 8), Q6_Vh_vasl_VhR(x[b], 4), x[b], Q6_Vuh_vlsr_VuhR(x[b], 4) };
        FOUR(i) h[i] = Q6_Vh_vmpy_VhVh_s1_rnd_sat(F[b], OR(AND(h[i], mh), one)); /* tiles i and 4 + i */
        const HVX_Vector lo = Q6_Vb_vshuffe_VbVb(h[1], h[0]), hi = Q6_Vb_vshuffe_VbVb(h[3], h[2]); /* 0 1 4 5, 2 3 6 7 */
        EIGHT(t) out[16u * t + 7u] = Q6_V_vdelta_VV((t & 2u) ? hi : lo, pick[(t & 1u) | (t >> 2) << 1]); }
}
INL void ib_made(const uint32_t m, const uint32_t N, const uint8_t *s, HVX_Vector *scale, HVX_Vector *F) {
    const HVX_Vector *restrict S = (const HVX_Vector *)(s + N * (m == 756u ? 48u : 24u) * 128u), low = Q6_V_vsplat_R(255), r256 = Q6_V_vsplat_R(256); HVX_Vector q[8], d[8], f;
    BLOCKS(b) q[b] = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(Q6_Vb_vabs_Vb(S[4u * b]), Q6_Vb_vabs_Vb(S[4u * b + 1u])), Q6_Vub_vmax_VubVub(Q6_Vb_vabs_Vb(S[4u * b + 2u]), Q6_Vb_vabs_Vb(S[4u * b + 3u])));
    BLOCKS(b) q[b] = Q6_Vub_vmax_VubVub(q[b], Q6_Vuw_vlsr_VuwR(q[b], 16));
    BLOCKS(b) q[b] = SF(AND(Q6_Vub_vmax_VubVub(q[b], Q6_Vuw_vlsr_VuwR(q[b], 8)), low));
    ib_scale(ib_tops(N, S + 4u * N, d, q), m == 756u ? 32.0f : 4.0f, scale, &f);
    BLOCKS(b) F[b] = FMUL(d[b], f);
    BLOCKS(b) F[b] = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_equals_Vsf(F[b]), r256), 9);
    BLOCKS(b) F[b] = Q6_Vh_vshuffe_VhVh(F[b], F[b]);
}
#ifdef SC3_ALIGN128
#define IB_SHIFT(N) do { if ((N) == 8u) __asm__ __volatile__(".rept 8\n{ nop }\n.endr"); } while (0) /* 32 bytes: the loop of the long strips ends in a bad place without (sim-test/loop-starts.py) */
#else
#define IB_SHIFT(N) do { } while (0)
#endif
#define IB_IQ3(m, N) static __attribute__((noinline)) void ib_few_##m##_##N(const uint8_t *s, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sum) { IB_SHIFT(N##u); ib_iq3(m##u, N##u, s, out, scale, sum); }
#define IB_MADE(m, N) static __attribute__((noinline)) void ib_few_##m##_##N(const uint8_t *s, HVX_Vector *scale, HVX_Vector *F) { ib_made(m##u, N##u, s, scale, F); }
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
IB_IQ3(761, 8) IB_IQ3(761, 2) IB_IQ3(762, 8) IB_IQ3(762, 2)
#endif
IB_MADE(740, 8) IB_MADE(740, 2) IB_MADE(756, 8) IB_MADE(756, 2)
#undef BLOCKS
#undef PAIRS
/* 1: done. Only strips of 2 or 8 blocks */
static int ib_few_expert(uint32_t mode, const uint8_t *s, uint32_t nb, uint32_t ord, HVX_Vector *out, HVX_Vector *scale, HVX_Vector *sum) {
    if (nb != 8u && nb != 2u) return 0;
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
    if (mode == 761u) { if (nb == 8u) ib_few_761_8(s, out, scale, sum); else ib_few_761_2(s, out, scale, sum); ib_loop_761(s, out, nb, sum, 6u); return 1; }
    if (mode == 762u) { if (nb == 8u) ib_few_762_8(s, out, scale, sum); else ib_few_762_2(s, out, scale, sum); ib_loop_762(s, out, nb, sum, 4u); return 1; }
#endif
    if (mode == 740u || mode == 756u) { HVX_Vector F[8]; const HVX_Vector *S = (const HVX_Vector *)(s + nb * (mode == 756u ? 48u : 24u) * 128u);
        if (mode == 740u) { if (nb == 8u) ib_few_740_8(s, scale, F); else ib_few_740_2(s, scale, F); if (ord) ib_loop_740t(s, out, nb, sum, S, F, 2u); else ib_loop_740(s, out, nb, sum, S, F, 2u); }
        else { if (nb == 8u) ib_few_756_8(s, scale, F); else ib_few_756_2(s, scale, F); if (ord) ib_loop_756t(s, out, nb, sum, S, F, 7u); else ib_loop_756(s, out, nb, sum, S, F, 7u); }
        return 1; }
    return 0;
}
/* strip r of strips, as sc3_qk_bytes from r to r + 1 */
void sc3_qk_bytes_few(uint32_t mode, const uint8_t *strips, uint32_t K, uint32_t ord, uint32_t r, void *out, float *scale, int32_t *sums) {
    const uint8_t *s = strips + (size_t)r * (K / 32u * sc3_qk_tile_bytes(mode)); HVX_Vector *o = (HVX_Vector *)out + ((size_t)(r / 2u) * (K / 16u) + r % 2u) * 8u, *c = (HVX_Vector *)scale + r, *u = (HVX_Vector *)sums + r;
    if (mode == 752u) ib_few_752(s, K / 256u, ord, o, c, u, NULL); else if (mode == 753u) ib_few_753(s, K / 256u, ord, o, c, u); else if (mode == 646u) ib_few_646(s, K / 256u, ord, o, c, u); else if (!ib_few_expert(mode, s, K / 256u, ord, o, c, u)) sc3_qk_bytes(mode, strips, K, ord, r, r + 1u, out, scale, sums);
}
/* the same for a strip of 752 whose largest weights are kept at top: have 0: they are written there, 1: they are used. Other formats: sc3_qk_bytes_few */
void sc3_qk_bytes_kept(uint32_t mode, const uint8_t *strips, uint32_t K, uint32_t ord, uint32_t r, void *out, float *scale, int32_t *sums, void *top, uint32_t have) {
    if (mode != 752u) { sc3_qk_bytes_few(mode, strips, K, ord, r, out, scale, sums); return; }
    const uint8_t *s = strips + (size_t)r * (K / 32u * sc3_qk_tile_bytes(mode)); HVX_Vector *o = (HVX_Vector *)out + ((size_t)(r / 2u) * (K / 16u) + r % 2u) * 8u, *c = (HVX_Vector *)scale + r, *u = (HVX_Vector *)sums + r;
    if (have) ib_kept_752(s, K / 256u, ord, o, c, u, *(const HVX_Vector *)top); else ib_few_752(s, K / 256u, ord, o, c, u, (HVX_Vector *)top);
}
#undef EIGHT
#undef FOUR
