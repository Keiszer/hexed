#ifndef SC3_PP_HVX_H
#define SC3_PP_HVX_H
/* Small HVX helpers of the prompt batches: half precision in memory, single precision in between. */
#include <string.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#define INL static inline __attribute__((always_inline))
#define MUL(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#define ADD(a, b) Q6_Vsf_vadd_VsfVsf(a, b)
#define SUB(a, b) Q6_Vsf_vsub_VsfVsf(a, b)
/* The three above make the compiler turn every value from the DSP's own format (qf32) to IEEE and back. Inner loops use these instead, and IEEE only in memory and
 * across permutes. Lo and hi of a product of halves are its even and odd lanes; HF puts such a pair back as halves in order. */
#define QMUL(a, b) Q6_Vqf32_vmpy_Vqf32Vqf32(a, b)
#define QADD(a, b) Q6_Vqf32_vadd_Vqf32Vqf32(a, b)
#define QSUB(a, b) Q6_Vqf32_vsub_Vqf32Vqf32(a, b)
#define QF(a) Q6_Vqf32_vadd_VsfVsf(a, Q6_V_vzero())
#define SF(a) Q6_Vsf_equals_Vqf32(a)
#define HF(odd, even) Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(odd, even))
#define HMUL(a, b) Q6_Wqf32_vmpy_VhfVhf(a, b)
INL HVX_Vector fl(float f) { int32_t i; memcpy(&i, &f, 4); return Q6_V_vsplat_R(i); }
INL uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
INL void l2f(const void *p, uint32_t bytes, uint32_t stride, uint32_t n) { Q6_l2fetch_AP((void *)(uintptr_t)p, ((uint64_t)stride << 32) | ((uint64_t)bytes << 16) | n); }
/* the products of 64 halves rounded to halves, in order */
INL HVX_Vector times(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_equals_Wqf32(HMUL(a, b)); }
/* 64 halves in order -> 32 + 32 floats in order, and back */
INL HVX_VectorPair wide(HVX_Vector h) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(h); return Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4); }
INL HVX_Vector pack(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair w = Q6_W_vdeal_VVR(b, a, -4); return Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(w), Q6_V_hi_W(w)); }
INL void flip32(HVX_Vector *a) { /* 32 x 32 words, transposed: five times rows i and i + 16 woven to 2 i and 2 i + 1, three of them at once in registers for rows that differ in their upper three bits, then the other two */
    HVX_Vector b[32];
#define WEAVE(n) do { HVX_Vector y_[n]; _Pragma("unroll") for (uint32_t i_ = 0; i_ < (n) / 2u; i_++) { const HVX_VectorPair w_ = Q6_W_vshuff_VVR(x[i_ + (n) / 2u], x[i_], -4); y_[2u * i_] = Q6_V_lo_W(w_); y_[2u * i_ + 1u] = Q6_V_hi_W(w_); } _Pragma("unroll") for (uint32_t i_ = 0; i_ < (n); i_++) x[i_] = y_[i_]; } while (0)
    for (uint32_t g = 0; g < 4u; g++) { HVX_Vector x[8];
        #pragma unroll
        for (uint32_t k = 0; k < 8u; k++) x[k] = a[4u * k + g];
        WEAVE(8u); WEAVE(8u); WEAVE(8u);
        #pragma unroll
        for (uint32_t k = 0; k < 8u; k++) b[8u * g + k] = x[k]; }
    for (uint32_t g = 0; g < 8u; g++) { HVX_Vector x[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) x[k] = b[8u * k + g];
        WEAVE(4u); WEAVE(4u);
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) a[4u * g + k] = x[k]; }
#undef WEAVE
}
/* n / (1 + exp(-g)) for half precision, as in the MoE block */
INL HVX_Vector over_gate(HVX_Vector n, HVX_Vector g) {
    HVX_Vector z = Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(MUL(g, fl(-1.4426950409f)), fl(-40.0f)), fl(40.0f)); z = ADD(z, fl(128.0f));
    const HVX_Vector e = Q6_Vw_equals_Vsf(z), f = SUB(z, Q6_Vsf_equals_Vw(e));
    HVX_Vector p = ADD(MUL(f, fl(0.013534167781472206f)), fl(0.052011460065841675f));
    p = ADD(MUL(p, f), fl(0.2414427548646927f)); p = ADD(MUL(p, f), fl(0.6930038332939148f)); p = ADD(MUL(p, f), fl(1.0000026226043701f));
    const HVX_Vector d = ADD(Q6_Vw_vadd_VwVw(p, Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(e, Q6_V_vsplat_R(128)), 23)), fl(1.0f)), two = fl(2.0f);
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C3), d); y = MUL(y, SUB(two, MUL(d, y))); y = MUL(y, SUB(two, MUL(d, y)));
    return MUL(n, y);
}
/* The sums of n vectors of 32 floats each, n = 16 or 32: lane t of the result belongs to a[t]. a is used up. */
INL HVX_Vector sums(HVX_Vector *a, uint32_t n) {
    for (uint32_t m = n / 2u; m; m /= 2u) for (uint32_t i = 0; i < m; i++) { const HVX_VectorPair w = Q6_W_vdeal_VVR(a[2u * i + 1u], a[2u * i], -4); a[i] = ADD(Q6_V_lo_W(w), Q6_V_hi_W(w)); }
    if (n == 32u) return a[0];
    const HVX_VectorPair w = Q6_W_vdeal_VVR(Q6_V_vzero(), a[0], -4); return ADD(Q6_V_lo_W(w), Q6_V_hi_W(w));
}
/* 1 / sqrt(m) for m > 0, as elem_rsqrt_f32 */
INL HVX_Vector rsqrt(HVX_Vector m) {
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5F3759DF), Q6_Vuw_vlsr_VuwR(m, 1)); const HVX_Vector h = MUL(m, fl(0.5f)), c = fl(1.5f);
    for (int i = 0; i < 3; i++) y = MUL(y, SUB(c, MUL(MUL(h, y), y)));
    return y;
}
INL float vsum(HVX_Vector a) { for (int r = 64; r >= 4; r >>= 1) a = ADD(a, Q6_V_vror_VR(a, r)); const int32_t i = Q6_R_vextract_VR(a, 0); float f; memcpy(&f, &i, 4); return f; }
#endif
