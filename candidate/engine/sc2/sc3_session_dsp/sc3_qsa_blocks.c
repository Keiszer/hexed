/* See sc3_qsa_blocks.h. */
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <string.h>
#include "sc3_qsa_blocks.h"
/* a + the two products of each word, all in qf32: the compiler's own form goes back to sf at every step */
#define ACC(a, x, y) ({ const HVX_VectorPair p_ = Q6_Wqf32_vmpy_VhfVhf(x, y); Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p_), Q6_V_hi_W(p_))); })
void sc3_qsa_opt_f32_to_f16(const float *in, uint16_t *out);
void sc3_qsab_put(uint16_t *blocks, uint32_t pool, const uint16_t *row) {
    uint32_t *d = (uint32_t *)((uint8_t *)blocks + (size_t)(pool / 32u) * SC3_QSAB_BYTES) + pool % 32u;
    for (uint32_t k = 0; k < 64u; k++) d[32u * k] = row[2u * k] | (uint32_t)row[2u * k + 1u] << 16;
}
void sc3_qsab_get(const uint16_t *blocks, uint32_t pool, uint16_t *row) {
    const uint32_t *s = (const uint32_t *)((const uint8_t *)blocks + (size_t)(pool / 32u) * SC3_QSAB_BYTES) + pool % 32u;
    for (uint32_t k = 0; k < 64u; k++) { row[2u * k] = (uint16_t)s[32u * k]; row[2u * k + 1u] = (uint16_t)(s[32u * k] >> 16); }
}
void sc3_qsab_query(const float *q, uint8_t *out) {
    uint16_t h[512] __attribute__((aligned(128))); HVX_Vector *d = (HVX_Vector *)out;
    for (uint32_t i = 0; i < 4u; i++) sc3_qsa_opt_f32_to_f16(q + i * 128u, h + i * 128u);
    for (uint32_t k = 0; k < 64u; k++) for (uint32_t i = 0; i < 4u; i++) d[4u * k + i] = Q6_V_vsplat_R((int32_t)(h[i * 128u + 2u * k] | (uint32_t)h[i * 128u + 2u * k + 1u] << 16));
}
int sc3_qsab_score(const uint8_t *blocks, uint32_t n, uint32_t pools, const uint8_t *query, float *scores) {
    const HVX_Vector z = Q6_V_vzero(), scale = Q6_V_vsplat_R(0x3DB504F3), e = Q6_V_vsplat_R(0x7F800000); HVX_Vector bad = z;
    for (uint32_t b = 0; b < n; b++) {
        const HVX_Vector *k = (const HVX_Vector *)(blocks + (size_t)b * SC3_QSAB_BYTES), *q = (const HVX_Vector *)query;
        HVX_Vector a0 = z, a1 = z, a2 = z, a3 = z, b0 = z, b1 = z, b2 = z, b3 = z; /* even and odd steps apart: sums do not wait for each other */
        for (uint32_t i = 0; i < 32u; i++, k += 2, q += 8) {
            const HVX_Vector x = k[0], y = k[1];
            a0 = ACC(a0, x, q[0]); a1 = ACC(a1, x, q[1]); a2 = ACC(a2, x, q[2]); a3 = ACC(a3, x, q[3]);
            b0 = ACC(b0, y, q[4]); b1 = ACC(b1, y, q[5]); b2 = ACC(b2, y, q[6]); b3 = ACC(b3, y, q[7]);
        }
        a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, b0)); a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a1, b1)); a2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a2, b2)); a3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a3, b3));
        /* checked before the maximum, which may swallow a NaN */
        HVX_VectorPred nf = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(a0, e), e); nf = Q6_Q_or_QQ(nf, Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(a1, e), e)); nf = Q6_Q_or_QQ(nf, Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(a2, e), e)); nf = Q6_Q_or_QQ(nf, Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(a3, e), e));
        const HVX_Vector s = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmax_VsfVsf(a0, z), Q6_Vsf_vmax_VsfVsf(a1, z)), Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmax_VsfVsf(a2, z), Q6_Vsf_vmax_VsfVsf(a3, z)));
        const HVX_Vector r = Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(s, scale), Q6_V_vsplat_R(0x7FFFFFFF)); /* never -0 */
        nf = Q6_Q_or_QQ(nf, Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(r, e), e));
        const uint32_t left = pools > b * 32u ? pools - b * 32u : 0u;
        if (left && left < 32u) nf = Q6_Q_and_QQ(nf, Q6_Q_vsetq_R((int)(left * 4u)));
        if (left) bad = Q6_V_vor_VV(bad, Q6_V_vand_QR(nf, -1));
        ((HVX_Vector *)scores)[b] = r;
    }
    for (int r = 64; r >= 4; r >>= 1) bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, r));
    return Q6_R_vextract_VR(bad, 0) ? -55 : 0;
}
