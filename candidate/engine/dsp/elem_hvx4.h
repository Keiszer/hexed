/* elem_hvx4.h: elem_sigmoid_hvx for four vectors side by side. Every vector goes through the same operations in the same order as in elem_hvx.c, so every byte is the same; but there each operation waits for the
 * one before, 76 packets a vector with hardly more than one instruction, and here the other three vectors fill the waiting. */
#ifndef ELEM_HVX4_H
#define ELEM_HVX4_H
#include "elem_hvx.h"
static inline __attribute__((always_inline)) void elem_sigmoid4_hvx(const HVX_Vector *g, HVX_Vector *o) {
    const HVX_Vector k = elem_splatf(-1.4426950409f), top = elem_splatf(126.0f), low = elem_splatf(-126.0f), half = elem_splatf(0.5f), mhalf = elem_splatf(-0.5f), i127 = Q6_V_vsplat_R(127), one = elem_splatf(1.0f), two = elem_splatf(2.0f), magic = Q6_V_vsplat_R((int32_t)0x7EF311C3), up = Q6_V_vsplat_R(1), down = Q6_V_vsplat_R(-1);
    HVX_Vector z[4], n[4], f[4], p[4], d[4], y[4], t[4];
#define E4(...) _Pragma("unroll") for (int i = 0; i < 4; i++) { __VA_ARGS__ }
#define E4_STEP(c) { const HVX_Vector ci = elem_splatf(c); E4(p[i] = Q6_Vsf_vmpy_VsfVsf(p[i], f[i]);) E4(p[i] = Q6_Vsf_vadd_VsfVsf(p[i], ci);) }
    E4(z[i] = Q6_Vsf_vmpy_VsfVsf(g[i], k);) E4(z[i] = Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vfmin_VsfVsf(z[i], top), low);)
    E4(n[i] = Q6_Vw_equals_Vsf(z[i]);) E4(f[i] = Q6_Vsf_equals_Vw(n[i]);) E4(f[i] = Q6_Vsf_vsub_VsfVsf(z[i], f[i]);) /* elem_vround_i */
    E4(n[i] = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VsfVsf(f[i], half), n[i], up);) E4(n[i] = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VsfVsf(mhalf, f[i]), n[i], down);)
    E4(f[i] = Q6_Vsf_equals_Vw(n[i]);) E4(f[i] = Q6_Vsf_vsub_VsfVsf(z[i], f[i]);)
    { const HVX_Vector c = elem_splatf(1.5252734e-05f); E4(p[i] = c;) }
    E4_STEP(0.0001540353f) E4_STEP(0.0013333558f) E4_STEP(0.0096181286f) E4_STEP(0.0555041097f) E4_STEP(0.2402265072f) E4_STEP(0.6931471825f) E4_STEP(1.0f)
    E4(p[i] = Q6_Vsf_vmpy_VsfVsf(p[i], Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n[i], i127), 23));)
    E4(d[i] = Q6_Vsf_vadd_VsfVsf(p[i], one);) E4(y[i] = Q6_Vw_vsub_VwVw(magic, d[i]);) /* elem_recip_hvx */
    _Pragma("unroll") for (int r = 0; r < 3; r++) { E4(t[i] = Q6_Vsf_vmpy_VsfVsf(d[i], y[i]);) E4(t[i] = Q6_Vsf_vsub_VsfVsf(two, t[i]);) E4(y[i] = Q6_Vsf_vmpy_VsfVsf(y[i], t[i]);) }
    E4(o[i] = y[i];)
#undef E4_STEP
#undef E4
}
#endif
