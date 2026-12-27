#ifndef SC3_BF16_STRIP_H
#define SC3_BF16_STRIP_H
/* 32 outputs of a BF16 matrix (stored layout 701) for one token: strip K / 32 tiles of 16 vectors, act one vector an input. Four sums side by side, so that no
 * product waits for the sum before it: about a third of the cycles of one chain. The rounding differs from the shipped 701 kernel in the last places. */
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
static inline __attribute__((always_inline)) HVX_Vector sc3_bf16_strip_fast(const uint8_t *strip, const uint8_t *act, uint32_t K) {
    const HVX_Vector *restrict w = (const HVX_Vector *)strip, *restrict a = (const HVX_Vector *)act; HVX_Vector sum = Q6_V_vzero(); const HVX_Vector z = Q6_V_vzero();
#define BF_P(i) Q6_W_vshuff_VVR(w[i], z, -2) /* a BF16 number is the upper half of a float */
#define BF_M(x, i) Q6_Vqf32_vmpy_VsfVsf(x, a[i])
#define BF_A(x, y) Q6_Vqf32_vadd_Vqf32Vqf32(x, y)
    for (uint32_t t = 0; t < K / 32u; t++, w += 16, a += 32) {
        HVX_VectorPair p = BF_P(0), r = BF_P(1); HVX_Vector q0 = BF_M(Q6_V_lo_W(p), 0), q1 = BF_M(Q6_V_hi_W(p), 1), q2 = BF_M(Q6_V_lo_W(r), 2), q3 = BF_M(Q6_V_hi_W(r), 3);
        #pragma unroll
        for (int i = 2; i < 16; i += 2) { p = BF_P(i); r = BF_P(i + 1); q0 = BF_A(q0, BF_M(Q6_V_lo_W(p), 2 * i)); q1 = BF_A(q1, BF_M(Q6_V_hi_W(p), 2 * i + 1)); q2 = BF_A(q2, BF_M(Q6_V_lo_W(r), 2 * i + 2)); q3 = BF_A(q3, BF_M(Q6_V_hi_W(r), 2 * i + 3)); }
        sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(BF_A(BF_A(q0, q1), BF_A(q2, q3)), sum));
    }
#undef BF_P
#undef BF_M
#undef BF_A
    return sum;
}
/* The same for two tokens at once, to the last bit: every weight is loaded and widened once, and with eight sums side by side a packet seldom has to wait for one */
static inline __attribute__((always_inline)) void sc3_bf16_strip_two(const uint8_t *strip, const uint8_t *act0, const uint8_t *act1, uint32_t K, HVX_Vector *out0, HVX_Vector *out1) {
    const HVX_Vector *restrict w = (const HVX_Vector *)strip, *restrict a = (const HVX_Vector *)act0, *restrict b = (const HVX_Vector *)act1; const HVX_Vector z = Q6_V_vzero(); HVX_Vector s0 = z, s1 = z;
#define BF_P(i) Q6_W_vshuff_VVR(w[i], z, -2)
#define BF_M(x, y) Q6_Vqf32_vmpy_VsfVsf(x, y)
#define BF_A(x, y) Q6_Vqf32_vadd_Vqf32Vqf32(x, y)
    for (uint32_t t = 0; t < K / 32u; t++, w += 16, a += 32, b += 32) {
        HVX_VectorPair p = BF_P(0), r = BF_P(1); HVX_Vector q0 = BF_M(Q6_V_lo_W(p), a[0]), q1 = BF_M(Q6_V_hi_W(p), a[1]), q2 = BF_M(Q6_V_lo_W(r), a[2]), q3 = BF_M(Q6_V_hi_W(r), a[3]);
        HVX_Vector u0 = BF_M(Q6_V_lo_W(p), b[0]), u1 = BF_M(Q6_V_hi_W(p), b[1]), u2 = BF_M(Q6_V_lo_W(r), b[2]), u3 = BF_M(Q6_V_hi_W(r), b[3]);
        #pragma unroll
        for (int i = 2; i < 16; i += 2) { p = BF_P(i); r = BF_P(i + 1);
            q0 = BF_A(q0, BF_M(Q6_V_lo_W(p), a[2 * i])); q1 = BF_A(q1, BF_M(Q6_V_hi_W(p), a[2 * i + 1])); q2 = BF_A(q2, BF_M(Q6_V_lo_W(r), a[2 * i + 2])); q3 = BF_A(q3, BF_M(Q6_V_hi_W(r), a[2 * i + 3]));
            u0 = BF_A(u0, BF_M(Q6_V_lo_W(p), b[2 * i])); u1 = BF_A(u1, BF_M(Q6_V_hi_W(p), b[2 * i + 1])); u2 = BF_A(u2, BF_M(Q6_V_lo_W(r), b[2 * i + 2])); u3 = BF_A(u3, BF_M(Q6_V_hi_W(r), b[2 * i + 3])); }
        s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(BF_A(BF_A(q0, q1), BF_A(q2, q3)), s0)); s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(BF_A(BF_A(u0, u1), BF_A(u2, u3)), s1));
    }
#undef BF_P
#undef BF_M
#undef BF_A
    *out0 = s0; *out1 = s1;
}
#endif
