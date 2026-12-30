#ifndef SC3_PP_RELU2_H
#define SC3_PP_RELU2_H
/* (relu(16 tanh(x / 16)))^2, the activation SC3_ACT_RELU2, without an exponential and a division: up to 16 it is x^2 times (16 tanh(x / 16) / x)^2, above 256 times tanh(x / 16)^2, so min(x, 16)^2 times one curve. The curve
 * comes from a table: a cubic for each eighth of 0 to 128, in Q15. For every half the result is the right one or the one next to it (sim-test/steps/relu2.sh) */
#include <stdint.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#define SC3_R2_ROW(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p) a, a, b, b, c, c, d, d, e, e, f, f, g, g, h, h, i, i, j, j, k, k, l, l, m, m, n, n, o, o, p, p
#define SC3_R2_TWICE(...) { SC3_R2_ROW(__VA_ARGS__), SC3_R2_ROW(__VA_ARGS__) }
static const int16_t sc3_relu2_c[4][64] __attribute__((aligned(128))) = {
    SC3_R2_TWICE(32766, 27993, 19004, 26847, 30453, 31898, 32445, 32649, 32723, 32751, 32760, 32763, 32764, 32764, 32764, 32764),
    SC3_R2_TWICE(127, -8427, 10542, 5350, 2219, 850, 320, 114, 47, 12, 2, -2, -3, -4, -4, -4),
    SC3_R2_TWICE(-6155, -1659, -2878, -2125, -978, -388, -148, -49, -20, -1, -3, -1, 0, 0, 0, 0),
    SC3_R2_TWICE(1248, 1102, 177, 381, 203, 85, 33, 12, 4, 2, 1, 0, 0, 0, 0, 0) };
#define SC3_R2_INL static inline __attribute__((always_inline))
/* the curve at 2 x 64 numbers q = 256 x below 2^15 */
SC3_R2_INL void sc3_relu2_curve(HVX_Vector p[2], HVX_Vector q0, HVX_Vector q1) {
    const HVX_Vector *t = (const HVX_Vector *)sc3_relu2_c, i = Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(q1, q0), 3), m = Q6_Vh_vsplat_R(0x7FFF), q[2] = { q0, q1 };
    const HVX_VectorPair a = Q6_Wh_vlut16_VbVhR(i, t[0], 0), b = Q6_Wh_vlut16_VbVhR(i, t[1], 0), c = Q6_Wh_vlut16_VbVhR(i, t[2], 0), d = Q6_Wh_vlut16_VbVhR(i, t[3], 0);
    const HVX_Vector k[4][2] = { { Q6_V_lo_W(a), Q6_V_hi_W(a) }, { Q6_V_lo_W(b), Q6_V_hi_W(b) }, { Q6_V_lo_W(c), Q6_V_hi_W(c) }, { Q6_V_lo_W(d), Q6_V_hi_W(d) } };
    for (uint32_t v = 0; v < 2u; v++) { const HVX_Vector f = Q6_V_vand_VV(Q6_Vh_vasl_VhR(q[v], 4), m); HVX_Vector y = k[3][v]; for (uint32_t n = 3; n--; ) y = Q6_Vh_vadd_VhVh(k[n][v], Q6_Vh_vmpy_VhVh_s1_rnd_sat(f, y)); p[v] = y; }
}
/* a square times the curve in the upper half of w: times 2^-31 is a step of the exponent, the curve is never 0 */
SC3_R2_INL HVX_Vector sc3_relu2_times(HVX_Vector square, HVX_Vector w) { return Q6_Vqf32_vmpy_Vqf32Vqf32(square, Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vw(w), Q6_V_vsplat_R(31 << 23)), Q6_V_vzero())); }
/* the formula itself, slow, to compare within one load: when this is not 0. It is set before the threads begin a request */
__attribute__((weak)) uint32_t sc3_relu2_formula;
HVX_Vector elem_sigmoid_hvx(HVX_Vector g);
SC3_R2_INL HVX_Vector sc3_relu2_slow(HVX_Vector x) { /* 16 tanh(x / 16) = 32 / (1 + exp(-x / 8)) - 16 */
    const HVX_Vector s = elem_sigmoid_hvx(Q6_Vsf_vmpy_VsfVsf(x, Q6_V_vsplat_R(0x3E000000))), t = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s, Q6_V_vsplat_R(0x42000000)), Q6_V_vsplat_R(0x41800000)), Q6_V_vzero());
    return Q6_Vsf_vmpy_VsfVsf(t, t);
}
static __attribute__((noinline)) void sc3_relu2_slow_halves(HVX_Vector *restrict b, const HVX_Vector *restrict a, uint32_t n) { for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(a[i]); b[i] = Q6_Vhf_vcvt_VsfVsf(sc3_relu2_slow(Q6_V_lo_W(w)), sc3_relu2_slow(Q6_V_hi_W(w))); } }
static __attribute__((noinline)) void sc3_relu2_slow_floats(HVX_Vector *restrict b, const HVX_Vector *restrict a, uint32_t n) { for (uint32_t i = 0; i < n; i++) b[i] = sc3_relu2_slow(a[i]); }
/* n vectors of 64 halves, even. The bits of numbers from 0 up compare as integers do, those of negative ones are below 0. What is no number stays none, in its place, for those who look for it: columns that do not count may hold anything.
 * In a loop of its own, or the first is too long for the compiler to overlap its rounds, three times as slow */
static __attribute__((noinline)) void sc3_relu2_halves(HVX_Vector *restrict b, const HVX_Vector *restrict a, uint32_t n) {
    if (sc3_relu2_formula) { sc3_relu2_slow_halves(b, a, n); return; }
    const HVX_Vector zero = Q6_V_vzero(), top = Q6_Vh_vsplat_R(0x57FF), up = Q6_Vh_vsplat_R(0x2000), one = Q6_Vh_vsplat_R(0x4C00), all = Q6_Vh_vsplat_R(0x7FFF), inf = Q6_Vh_vsplat_R(0x7C00);
    for (uint32_t i = 0; i < n; i += 2u) { HVX_Vector x[2], p[2]; for (uint32_t v = 0; v < 2u; v++) x[v] = Q6_Vh_vmax_VhVh(a[i + v], zero);
        sc3_relu2_curve(p, Q6_Vh_vcvt_Vhf(Q6_Vh_vadd_VhVh(Q6_Vh_vmin_VhVh(x[0], top), up)), Q6_Vh_vcvt_Vhf(Q6_Vh_vadd_VhVh(Q6_Vh_vmin_VhVh(x[1], top), up)));
        for (uint32_t v = 0; v < 2u; v++) { const HVX_Vector m = Q6_Vh_vmin_VhVh(x[v], one); const HVX_VectorPair s = Q6_Wqf32_vmpy_VhfVhf(m, m);
            b[i + v] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(sc3_relu2_times(Q6_V_hi_W(s), p[v]), sc3_relu2_times(Q6_V_lo_W(s), Q6_Vw_vasl_VwR(p[v], 16)))); } }
    for (uint32_t i = 0; i < n; i++) b[i] = Q6_V_vor_VV(b[i], Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(Q6_V_vand_VV(a[i], all), inf), all));
}
/* n vectors of 32 floats, a multiple of 4 */
static __attribute__((noinline)) void sc3_relu2_floats(HVX_Vector *restrict b, const HVX_Vector *restrict a, uint32_t n) {
    if (sc3_relu2_formula) { sc3_relu2_slow_floats(b, a, n); return; }
    const HVX_Vector zero = Q6_V_vzero(), top = Q6_V_vsplat_R(0x42FFE000), up = Q6_V_vsplat_R(8 << 23), one = Q6_V_vsplat_R(0x41800000), all = Q6_V_vsplat_R(0x7FFFFFFF), inf = Q6_V_vsplat_R(0x7F800000);
    for (uint32_t i = 0; i < n; i += 4u) { HVX_Vector x[4], w[4], p[2]; for (uint32_t v = 0; v < 4u; v++) { x[v] = Q6_Vw_vmax_VwVw(a[i + v], zero); w[v] = Q6_Vw_equals_Vsf(Q6_Vw_vadd_VwVw(Q6_Vw_vmin_VwVw(x[v], top), up)); }
        sc3_relu2_curve(p, Q6_Vh_vshuffe_VhVh(w[1], w[0]), Q6_Vh_vshuffe_VhVh(w[3], w[2]));
        for (uint32_t v = 0; v < 4u; v++) { const HVX_Vector m = Q6_Vw_vmin_VwVw(x[v], one); b[i + v] = Q6_Vsf_equals_Vqf32(sc3_relu2_times(Q6_Vqf32_vmpy_VsfVsf(m, m), v & 1u ? p[v / 2u] : Q6_Vw_vasl_VwR(p[v / 2u], 16))); } }
    for (uint32_t i = 0; i < n; i++) b[i] = Q6_V_vor_VV(b[i], Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(a[i], all), inf), all));
}
#endif
