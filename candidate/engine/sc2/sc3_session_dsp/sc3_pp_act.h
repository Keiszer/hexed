#ifndef SC3_PP_ACT_H
#define SC3_PP_ACT_H
/* What sc3_pp_elem.c and sc3_pp_exps.c both do between two matrices: the activations by their number, SC3_PPC_* of sc3_pp_elem.h, and a row times a weight to a sum. After sc3_pp_hvx.h */
#include "sc3_pp_gate.h"
/* a / (1 + exp(-a)) times b; n: vectors of 64 halves, even */
static __attribute__((noinline)) void gated(HVX_Vector *restrict b, const HVX_Vector *restrict a, const HVX_Vector *tab, uint32_t n) {
    const HVX_Vector t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]);
    for (uint32_t i = 0; i < n; i += 2u) { HVX_Vector g[2]; gate_two(g, a + i, tab, t2); b[i] = times(times(a[i], g[0]), b[i]); b[i + 1u] = times(times(a[i + 1u], g[1]), b[i + 1u]); }
}
/* GELU as 0.5 a (1 + tanh(sqrt(2 / pi) (a + 0.044715 a^3))) = a / (1 + exp(-u)), u = a (1.59577 + 0.071355 a^2), times b. Beyond 5 the sigmoid is as good as 1, below -5 it is 0 */
INL void gelu_two(HVX_Vector *restrict b, const HVX_Vector *restrict a, const HVX_Vector *tab, HVX_Vector t2) {
    const HVX_Vector hi = Q6_Vh_vsplat_R(0x4500), lo = Q6_Vh_vsplat_R(0xC500), k0 = Q6_Vh_vsplat_R(0x3E62), k1 = Q6_Vh_vsplat_R(0x2C91); HVX_Vector g[2], u[2];
    for (uint32_t k = 0; k < 2u; k++) { const HVX_Vector x = Q6_Vhf_vfmax_VhfVhf(Q6_Vhf_vfmin_VhfVhf(a[k], hi), lo); u[k] = times(x, Q6_Vhf_vadd_VhfVhf(k0, times(times(x, x), k1))); }
    gate_two(g, u, tab, t2);
    for (uint32_t k = 0; k < 2u; k++) b[k] = times(times(a[k], Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(lo, a[k]), Q6_V_vzero(), g[k])), b[k]);
}
static __attribute__((noinline)) void gated_gelu(HVX_Vector *restrict b, const HVX_Vector *restrict a, const HVX_Vector *tab, uint32_t n) {
    const HVX_Vector t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]); uint32_t i = 0;
#if __HVX_ARCH__ < 81
    if (n <= 4u) { /* apart: hexagon-clang 21.0.04 leaves the overlapped loop wrongly after two rounds (a qf32 read as sf, see sim-test/qf-types.py) */
#pragma clang loop pipeline(disable)
        for (; i < n; i += 2u) gelu_two(b + i, a + i, tab, t2);
        return; }
#endif
    for (; i < n; i += 2u) gelu_two(b + i, a + i, tab, t2);
}
#ifdef SC3_STEPS_MULTI
#include "sc3_pp_relu2.h"
static __attribute__((noinline)) void squared(HVX_Vector *restrict b, const HVX_Vector *restrict a, const HVX_Vector *tab, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair p = wide(a[i]); b[i] = pack(sc3_relu2(Q6_V_lo_W(p)), sc3_relu2(Q6_V_hi_W(p))); }
}
#define SC3_PPC_ACTS SC3_PPC_RELU2
#define ACT_OF(act) ((act) == SC3_PPC_RELU2 ? squared : (act) == SC3_PPC_GELU ? gated_gelu : gated)
#else
#define SC3_PPC_ACTS SC3_PPC_GELU
#define ACT_OF(act) ((act) == SC3_PPC_GELU ? gated_gelu : gated)
#endif
/* d += s times g; n: vectors of 64 halves */
static __attribute__((noinline)) void add_times(HVX_Vector *restrict d, const HVX_Vector *restrict s, HVX_Vector g, uint32_t n) { for (uint32_t j = 0; j < n; j++) { const HVX_VectorPair p = wide(s[j]); d[2u * j] = ADD(d[2u * j], MUL(Q6_V_lo_W(p), g)); d[2u * j + 1u] = ADD(d[2u * j + 1u], MUL(Q6_V_hi_W(p), g)); } }
#endif
