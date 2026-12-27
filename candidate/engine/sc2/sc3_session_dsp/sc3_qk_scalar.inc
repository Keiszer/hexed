/* Kernel 740 (Q3_K) with the inputs in scalar registers (SC3_QK_SCALAR, default off), for one to five inputs. Part of sc3_quasar_kern.c; stored weights and results are the
 * same as without it, bit for bit.
 *
 * The ordinary kernel loads every four input bytes as a vector of their own from fast memory: 64 loads a block and input, more than for the weights. vrmpy(Vu.ub, Rt.b) takes them from a
 * scalar register instead. That works for unsigned codes only, which 740's are. A loop also takes two tiles at a time, so that the steps after the sums, each of which waits for the one
 * before, run side by side.
 *
 * Staged input of a block, 26 vectors instead of 88: [2 vectors: the bytes, words 0 4 1 5 2 6 3 7 of every tile][16 starts][8 scales], the last two as before.
 * The bytes are copied to the stack before use: a scalar load from fast memory takes about 50 ns. */
#define SCA(m) ((m) == 740u)
#define SCA_AV 26u
#define SCA_MOST 5u
#ifndef SCA_BUG /* planted by sim-test/qk/many.sh */
#define SCA_BUG 0
#endif
static __attribute__((noinline)) int sca_act(const float *x, uint8_t *act, uint32_t b0, uint32_t b1) {
    for (uint32_t b = b0; b < b1; b++) {
        const HVX_Vector *xv = (const HVX_Vector *)(x + b * 256u); HVX_Vector *o = (HVX_Vector *)act + (uint64_t)b * SCA_AV, w[8], q[2];
#ifdef SC3_QK_ACT_FAST
        if (SC3_QK_ON(SC3_QK_P_ACT)) { if (aw_quant(xv, w, o + 18)) return -55; } else
#endif
        for (uint32_t t = 0; t < 8u; t++) { float is, s; if (scale_of(amax_bits(xv + t, 1u), &is, &s)) return -55; w[t] = quant(xv[t], vsf(is)); o[18u + t] = vsf(s); }
        #pragma unroll
        for (uint32_t i = 0; i < 2u; i++) { const HVX_Vector *p = w + 4u * i; q[i] = Q6_Vb_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(p[3], p[2]), Q6_Vh_vpack_VwVw_sat(p[1], p[0])); }
        const HVX_VectorPair h = Q6_W_vdeal_VVR(q[1], q[0], -16), z = Q6_W_vshuff_VVR(Q6_V_hi_W(h), Q6_V_lo_W(h), -4); /* the halves of 16 of every tile word by word in turns */
        o[0] = Q6_V_lo_W(z); o[1] = Q6_V_hi_W(z);
        int32_t a[64] __attribute__((aligned(128))); /* what each half tile's sum starts from: -4 and -32 times its inputs */
        #pragma unroll
        for (uint32_t i = 0; i < 2u; i++) { HVX_Vector y = Q6_Vw_vrmpy_VbVb(q[i], B(1)); y = Q6_Vw_vadd_VwVw(y, Q6_V_vror_VR(y, 4)); ((HVX_Vector *)a)[i] = Q6_Vw_vadd_VwVw(y, Q6_V_vror_VR(y, 8)); }
        for (uint32_t k = 0; k < 16u; k++) o[2u + k] = Q6_V_vsplat_R(a[4u * k] * ((k & 1u) ? (SCA_BUG == 1 ? -16 : -32) : -4));
    }
    return 0;
}
/* n strips for N inputs, NW tiles side by side; CH blocks of inputs at a time on the stack (256 bytes an input and block). NEAR: they lie in cached memory already, at ext, all blocks
 * of an input one after another (sc3_qk_near_put): a scalar load from a line that was just copied waits about 20 cycles (NPU 2026-12-27: 4.98 against 2.18 cycles a packet) */
INL void sca_strips(const uint8_t *s, const uint8_t *const *act, uint32_t nb, uint32_t n, HVX_Vector *const *out, const int N, const int NW, const uint32_t CH, const int NEAR, const uint8_t *const *ext) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), lo = B(0x07), hi = B(0x38), zero = Q6_V_vzero(), eighth = Q6_V_vsplat_R(0x3E000000);
    int64_t near_[N][NEAR ? 16u : CH * 32u] __attribute__((aligned(128))); const int64_t *from[SCA_MOST];
    for (uint32_t i = 0; i < n; i++, s += (size_t)nb * 8u * 456u) {
        const HVX_Vector *W = (const HVX_Vector *)s, *S = W + nb * 24u, *D = S + nb * 4u; HVX_Vector acc[SCA_MOST];
        #pragma unroll
        for (int k = 0; k < N; k++) acc[k] = zero;
        for (uint32_t c = 0; c < nb; c += CH) {
            const uint32_t m = nb - c < CH ? nb - c : CH;
            #pragma unroll
            for (int k = 0; k < N; k++) from[k] = NEAR ? (const int64_t *)ext[SCA_BUG == 6 ? 0 : k] + c * 32u : near_[k];
            if (!NEAR && (nb > CH || i == 0u)) for (int k = 0; k < N; k++) { const HVX_Vector *a = (const HVX_Vector *)act[k] + c * SCA_AV; HVX_Vector *d = (HVX_Vector *)near_[k]; for (uint32_t b = 0; b < m; b++) { d[2u * b] = a[SCA_AV * b]; d[2u * b + 1u] = a[SCA_AV * b + 1u]; } }
            uint32_t left = m, at = 0u;
            do { /* the count is hidden from the compiler: no hardware loop around so many packets (docs/development.md) */
                HVX_Vector fs[SCA_MOST]; const uint32_t b = c + at;
                #pragma unroll
                for (int k = 0; k < N; k++) fs[k] = zero;
                #pragma unroll
                for (int g = 0; g < 8; g += NW) {
                    HVX_Vector s0[2 * SCA_MOST], s1[2 * SCA_MOST], v[2 * SCA_MOST], F[4]; __asm__ __volatile__("" ::: "memory"); /* keeps the scheduler inside these tiles */
                    if (NW == 1) F[0] = (g & 1) ? Q6_Vh_vasr_VhR(S[g >> 1], 8) : Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(S[g >> 1], 8), 8);
                    else {
                        #pragma unroll
                        for (int u = 0; u < NW / 2; u++) { const HVX_Vector x = S[(g >> 1) + u]; F[2 * u] = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(x, 8), 8); F[2 * u + 1] = Q6_Vh_vasr_VhR(x, 8); } }
                    #pragma unroll
                    for (int u = 0; u < NW; u++) {
                        const int t = g + u; const HVX_Vector *w = W + 3 * t, p = w[0], q = w[1], r = w[2], E = OR(OR(SHR(p, 6), AND(SHR(q, 4), B(0x0C))), AND(SHR(r, 2), B(0x30))), y[4] = { p, q, r, E };
                        #pragma unroll
                        for (int k = 0; k < N; k++) { const HVX_Vector *a = (const HVX_Vector *)act[k] + b * SCA_AV + 2; s0[N * u + k] = a[2 * t]; s1[N * u + k] = a[2 * t + 1]; }
                        #pragma unroll
                        for (int j = 0; j < 4; j++) { const HVX_Vector x = AND(y[j], lo), z = AND(y[j], hi);
                            #pragma unroll
                            for (int k = 0; k < N; k++) { const int64_t d = from[k][32u * at + 4u * t + (SCA_BUG == 2 && t == 5 ? (j ^ 1) : j)]; s0[N * u + k] = Q6_Vw_vrmpyacc_VwVubRb(s0[N * u + k], x, (int32_t)d); s1[N * u + k] = Q6_Vw_vrmpyacc_VwVubRb(s1[N * u + k], z, (int32_t)(d >> 32)); } }
                    }
#define SCA_ALL(e) _Pragma("unroll") for (int u = 0; u < NW; u++) { _Pragma("unroll") for (int k = 0; k < N; k++) { const int h = N * u + k; e; } }
                    SCA_ALL(v[h] = MULE(zero, s0[h], F[u]))
                    SCA_ALL(v[h] = Q6_Vw_vaslacc_VwVwR(Q6_Vw_vmpyio_VwVh(s1[h], F[u]), v[h], 3))
                    SCA_ALL(v[h] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v[h]), ((const HVX_Vector *)act[SCA_BUG == 3 ? 0 : k])[b * SCA_AV + 18u + g + u]))
                    SCA_ALL(fs[k] = Q6_Vsf_vadd_VsfVsf(fs[k], v[h]))
#undef SCA_ALL
                }
                HVX_Vector raw = D[b >> 1]; if (b & 1u) raw = Q6_V_vror_VR(raw, 64);
                const HVX_Vector d = fp16_sf(raw, lo16);
                #pragma unroll
                for (int k = 0; k < N; k++) acc[k] = Q6_Vsf_vadd_VsfVsf(acc[k], Q6_Vsf_vmpy_VsfVsf(fs[k], d));
                W += 24; S += 4; at++; left--; __asm__ __volatile__("" : "+r"(left));
            } while (left);
        }
        #pragma unroll
        for (int k = 0; k < N; k++) out[k][i] = Q6_Vsf_vmpy_VsfVsf(acc[k], eighth);
        if (SCA_BUG == 4 && nb > CH && i) out[0][i] = out[0][i - 1u];
    }
}
#ifndef SCA_W3 /* tiles side by side and blocks of inputs on the stack for three and more */
#define SCA_W3 2
#define SCA_C3 4u
#define SCA_W4 1
#define SCA_C4 4u
#define SCA_W5 1
#define SCA_C5 4u
#endif
#define SCA_N(N, NW, CH) static __attribute__((noinline)) void sca_##N(const uint8_t *s, const uint8_t *const *act, uint32_t nb, uint32_t n, HVX_Vector *const *out) { sca_strips(s, act, nb, n, out, N, NW, CH, 0, NULL); }
/* the same with the bytes at ext */
#define SCN_N(N, NW, CH) static __attribute__((noinline)) void scn_##N(const uint8_t *s, const uint8_t *const *act, const uint8_t *const *ext, uint32_t nb, uint32_t n, HVX_Vector *const *out) { sca_strips(s, act, nb, n, out, N, NW, CH, 1, ext); }
SCN_N(1, 4, 8u) SCN_N(2, 2, 8u)
int sc3_qk_near(uint32_t mode) { return SCA(mode) && SC3_QK_ON(SC3_QK_P_SCALAR); }
void sc3_qk_near_put(const uint8_t *act, uint8_t *near, uint32_t b0, uint32_t b1) {
    for (uint32_t b = b0; b < b1; b++) { const HVX_Vector *a = (const HVX_Vector *)act + (size_t)b * SCA_AV; HVX_Vector *d = (HVX_Vector *)near + 2u * b; d[0] = a[0]; d[1] = a[1]; }
    __asm__ __volatile__("syncht" ::: "memory"); /* other threads read them with scalar loads */
}
void sc3_qk_strips_near(uint32_t mode, const uint8_t *s, const uint8_t *const *act, const uint8_t *const *near, uint32_t K, uint32_t n, HVX_Vector *const *out, uint32_t users) {
    (void)mode; for (; users >= 2u; users -= 2u, act += 2, near += 2, out += 2) scn_2(s, act, near, K / 256u, n, out);
    if (users) scn_1(s, act, near, K / 256u, n, out);
}
SCA_N(1, 4, 8u) SCA_N(2, 2, 8u) SCA_N(3, SCA_W3, SCA_C3) SCA_N(4, SCA_W4, SCA_C4) SCA_N(5, SCA_W5, SCA_C5)
#ifdef SC3_QK_SWITCH /* the other way is there, too: strips_740 above, strips2_740 in sc3_two_tok.inc */
#define SCA_NAME(f) f##_sca
#else
#define SCA_NAME(f) f
#endif
static void SCA_NAME(strips_740)(const uint8_t *s, const uint8_t *act, uint32_t nb, uint32_t n, HVX_Vector *out) { sca_1(s, &act, nb, n, &out); }
#ifdef SC3_TWO_TOK
static void SCA_NAME(strips2_740)(const uint8_t *s, const uint8_t *const act[2], uint32_t nb, uint32_t n, HVX_Vector *out[2]) { sca_2(s, act, nb, n, out); }
#endif
#ifdef SC3_QK_SWITCH
static void strips_740_any(const uint8_t *s, const uint8_t *act, uint32_t nb, uint32_t n, HVX_Vector *out) { if (SC3_QK_ON(SC3_QK_P_SCALAR) || SCA_BUG == 5) strips_740_sca(s, act, nb, n, out); else strips_740(s, act, nb, n, out); }
#define strips_740 strips_740_any
#endif
uint32_t sc3_qk_many(uint32_t mode) { return SCA(mode) && SC3_QK_ON(SC3_QK_P_SCALAR) ? SCA_MOST : 0u; }
void sc3_qk_strips_many(uint32_t mode, const uint8_t *s, const uint8_t *const *act, uint32_t K, uint32_t n, HVX_Vector *const *out, uint32_t users) {
    const uint32_t nb = K / 256u; (void)mode;
    for (; users > SCA_MOST; users -= 4u, act += 4, out += 4) sca_4(s, act, nb, n, out);
    switch (users) { case 1u: sca_1(s, act, nb, n, out); break; case 2u: sca_2(s, act, nb, n, out); break; case 3u: sca_3(s, act, nb, n, out); break; case 4u: sca_4(s, act, nb, n, out); break; case 5u: sca_5(s, act, nb, n, out); break; default: break; }
}
