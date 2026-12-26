#ifndef SC3_PP_GATE_H
#define SC3_PP_GATE_H
/* The sigmoid from a table for the prompt batches. INL is the including file's. */
#include <stdint.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#define SC3_PP_GATE_BYTES 384u /* of VTCM, 128-aligned, filled by gate_table */
/* 1 / (1 + exp(-g)) in Q15 for 64 halves: a parabola for each half of 0 to 8, within 1e-4 */
static const int16_t gate_c[3][16] = { { 16381, 20395, 23955, 26791, 28863, 30283, 31215, 31808, 32179, 32408, 32549, 32635, 32687, 32719, 32738, 32750 },
    { 4142, 3879, 3227, 2433, 1704, 1134, 729, 458, 284, 175, 107, 65, 40, 24, 15, 9 }, { -124, -318, -392, -363, -286, -204, -136, -88, -55, -34, -21, -13, -8, -5, -3, -2 } };
static void gate_table(uint8_t *t) { for (uint32_t k = 0; k < 3u; k++) for (uint32_t i = 0; i < 32u; i++) ((int16_t *)t)[k * 64u + 2u * i] = ((int16_t *)t)[k * 64u + 2u * i + 1u] = gate_c[k][i % 16u]; }
INL HVX_Vector gate15(HVX_Vector g, const HVX_Vector *t) {
    const HVX_Vector a = Q6_Vhf_vfmin_VhfVhf(Q6_V_vand_VV(g, Q6_Vh_vsplat_R(0x7FFF)), Q6_Vh_vsplat_R(0x47FF)), u = Q6_Vh_vcvt_Vhf(Q6_Vhf_vmpy_VhfVhf(a, Q6_Vh_vsplat_R(0x6C00))); /* below 8, times 4096 */
    const HVX_Vector i = Q6_Vuh_vlsr_VuhR(u, 11), f = Q6_Vh_vasl_VhR(Q6_V_vand_VV(u, Q6_Vh_vsplat_R(2047)), 4);
    const HVX_Vector k0 = Q6_V_lo_W(Q6_Wh_vlut16_VbVhR(i, t[0], 0)), k1 = Q6_V_lo_W(Q6_Wh_vlut16_VbVhR(i, t[1], 0)), k2 = Q6_V_lo_W(Q6_Wh_vlut16_VbVhR(i, t[2], 0));
    const HVX_Vector p = Q6_Vh_vadd_VhVh(k0, Q6_Vh_vmpy_VhVh_s1_rnd_sat(f, Q6_Vh_vadd_VhVh(k1, Q6_Vh_vmpy_VhVh_s1_rnd_sat(f, k2))));
    return Q6_V_vxor_VV(p, Q6_V_vand_VV(Q6_Vh_vasr_VhR(g, 15), Q6_Vh_vsplat_R(0x7FFF))); /* 1 - p for negative g */
}
/* 1 / (1 + exp(-z)) of 2 x 64 halves as halves; t2 is the table's third row, negated. The tables answer for both vectors at once; times 4096 and times 2^-15 are
 * steps of the exponent (what the table gives is never below 8). */
INL void gate_two(HVX_Vector g[2], const HVX_Vector z[2], const HVX_Vector *t, HVX_Vector t2) {
    const HVX_Vector m = Q6_Vh_vsplat_R(0x7FFF), top = Q6_Vh_vsplat_R(0x47FF), up = Q6_Vh_vsplat_R(0x3000), down = Q6_Vh_vsplat_R(0x3C00); HVX_Vector u[2];
    for (uint32_t k = 0; k < 2u; k++) u[k] = Q6_Vh_vcvt_Vhf(Q6_Vh_vadd_VhVh(Q6_Vh_vmin_VhVh(Q6_V_vand_VV(z[k], m), top), up)); /* |z| below 8, times 4096 */
    const HVX_Vector i = Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(u[1], u[0]), 3); const HVX_VectorPair k0 = Q6_Wh_vlut16_VbVhR(i, t[0], 0), k1 = Q6_Wh_vlut16_VbVhR(i, t[1], 0), k2 = Q6_Wh_vlut16_VbVhR(i, t2, 0);
    const HVX_Vector a[2] = { Q6_V_lo_W(k0), Q6_V_hi_W(k0) }, b[2] = { Q6_V_lo_W(k1), Q6_V_hi_W(k1) }, c[2] = { Q6_V_lo_W(k2), Q6_V_hi_W(k2) };
    for (uint32_t k = 0; k < 2u; k++) { const HVX_Vector f = Q6_Vh_vasl_VhR(u[k], 5), p = Q6_Vh_vadd_VhVh(a[k], Q6_Vuh_vmpy_VuhVuh_rs16(f, Q6_Vh_vsub_VhVh(b[k], Q6_Vuh_vmpy_VuhVuh_rs16(f, c[k]))));
        g[k] = Q6_Vh_vsub_VhVh(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(p, Q6_V_vand_VV(Q6_Vh_vasr_VhR(z[k], 15), m))), down); } /* 1 - p for negative z */
}
#endif
