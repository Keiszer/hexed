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
#endif
