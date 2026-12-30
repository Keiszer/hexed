#ifndef SC3_PP_RELU2_H
#define SC3_PP_RELU2_H
/* (relu(16 tanh(x / 16)))^2 for 32 floats, the activation SC3_ACT_RELU2: 16 tanh(x / 16) = 32 / (1 + exp(-x / 8)) - 16. In single precision: what the subtraction loses near 0 is far below what the square leaves there */
#include "elem_hvx.h"
static inline __attribute__((always_inline)) HVX_Vector sc3_relu2(HVX_Vector x) {
    const HVX_Vector s = elem_sigmoid_hvx(Q6_Vsf_vmpy_VsfVsf(x, Q6_V_vsplat_R(0x3E000000))), t = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s, Q6_V_vsplat_R(0x42000000)), Q6_V_vsplat_R(0x41800000)), Q6_V_vzero());
    return Q6_Vsf_vmpy_VsfVsf(t, t);
}
#endif
