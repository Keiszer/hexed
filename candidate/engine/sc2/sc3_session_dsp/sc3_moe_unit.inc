/* The shared expert of a few tokens on the matrix unit: see sc3_moe_few.h. Included at the end of sc3_pp_moe.c, whose helpers for integer products (sc3_pp_int.h) it uses.
 * Everything in the order 0 of the inputs, which 753 has. */
#include "sc3_moe_few.h"
#ifdef SC3_MOEU
#define UMODE 753u
/* strip s (32 outputs, K inputs) of raw, whose first strip is s0, even, to its half of its pair's place */
static void unit_strip(const struct sc3_moef *o, const uint8_t *raw, uint32_t K, uint32_t s, uint32_t h, uint8_t *place, uint32_t at) {
    const uint32_t sb = K / 32u * sc3_qk_tile_bytes(UMODE); float sc[32] __attribute__((aligned(128))); int32_t su[32] __attribute__((aligned(128)));
    sc3_qk_bytes_few(UMODE, raw + (size_t)s * sb - (size_t)h * sb, K, 0u, h, place, (float *)((uintptr_t)sc - h * 128u), (int32_t *)((uintptr_t)su - h * 128u));
    int_bank(o->vtcm + o->u_bank + at * 256u, (HVX_Vector *)(o->vtcm + o->u_scl) + at, su, sc, int_e(K), 1.0f);
}
/* thread t's two strips of gate or up: their pair's place. up's is where the thread's stored gate was; thread 7 has a place more, because others unpack its strips */
INL uint8_t *gu_place(const struct sc3_moef *o, uint32_t t, uint32_t up) { return up && t < 7u ? o->vtcm + o->o_sh + t * 2u * o->sh_b : o->vtcm + o->u_pair + (up ? 8u : t) * 131072u; }
void sc3_moeu_gu_strip(const struct sc3_moef *o, uint32_t t, uint32_t up, uint32_t h) { unit_strip(o, o->vtcm + o->o_sh + (t * 2u + up) * o->sh_b, 2048u, h, h, gu_place(o, t, up), (up * 8u + t) * 2u + h); }
void sc3_moeu_gu_mul(const struct sc3_moef *o) { for (uint32_t p = 0; p < 16u; p++) hmx_int(o->vtcm + o->u_out + p * 2u * TILE, o->vtcm + o->u_ax, gu_place(o, p % 8u, p / 8u), o->vtcm + o->u_bank + p * 512u, 1u, 2u, 64u); }
/* strip h of the eight of thread t */
void sc3_moeu_dn_strip(const struct sc3_moef *o, uint32_t t, uint32_t h) { const uint32_t s = 8u * t + h; unit_strip(o, o->vtcm + o->u_raw + t * o->shd_b, 512u, h, h & 1u, o->vtcm + o->u_dpair + s / 2u * 32768u, s); }
void sc3_moeu_dn_mul(const struct sc3_moef *o) { hmx_int(o->vtcm + o->u_out, o->vtcm + o->u_ah, o->vtcm + o->u_dpair, o->vtcm + o->u_bank, 1u, 64u, 16u); }
/* row r of a row of tiles: 64 inputs, two tiles from t on */
INL void put_row(HVX_Vector *t, uint32_t r, HVX_Vector q) { const HVX_VectorPred a = Q6_Q_vsetq_R(64); const HVX_Vector s = Q6_V_vror_VR(q, 64); /* only the token's own bytes are written: two threads may have the two tokens of a vector */
    if (r & 1u) { Q6_vmem_QnRIV(a, t + r / 2u, s); Q6_vmem_QnRIV(a, t + 16u + r / 2u, q); } else { Q6_vmem_QRIV(a, t + r / 2u, q); Q6_vmem_QRIV(a, t + 16u + r / 2u, s); } }
/* x: nv vectors of halves, a row of the matrix unit's inputs; returns k, their factor 2^k, or -55 */
static int unit_row(const HVX_Vector *x, uint32_t nv, HVX_Vector *t, uint32_t r) {
    HVX_Vector top, sq; int_norm(x, 1u, nv, &top, &sq); if ((Q6_R_vextract_VR(top, 0) & 0xFFFF) >= 0x7C00) return -55;
    const HVX_Vector k = power(top, sq), f = two_to(k); for (uint32_t c = 0; c < nv; c++) put_row(t + 32u * c, r, bytes_to(to16(x[c], f), 0u)); return (int16_t)Q6_R_vextract_VR(k, 0);
}
int sc3_moeu_x(struct sc3_moef *o, uint32_t t) { const int k = unit_row((const HVX_Vector *)(o->x + (size_t)t * 2048u), 32u, (HVX_Vector *)(o->vtcm + o->u_ax), t); if (k == -55) return k; o->u_kx[t] = BACK - k; return 0; }
/* Hidden values are products of two results and can be small, but 2^k ends at 2^15: so they are brought to a largest value of 1 to 2 first */
int sc3_moeu_h(struct sc3_moef *o, uint32_t t, const float *hid) {
    const HVX_Vector *s = (const HVX_Vector *)hid, m = Q6_V_vsplat_R(0x7FFFFFFF); HVX_Vector h[8], top = Q6_V_vzero(); for (uint32_t i = 0; i < 16u; i++) top = Q6_Vw_vmax_VwVw(top, Q6_V_vand_VV(s[i], m)); for (int z = 64; z >= 4; z >>= 1) top = Q6_Vw_vmax_VwVw(top, Q6_V_vror_VR(top, z));
    int j = 127 - (Q6_R_vextract_VR(top, 0) >> 23); if (j < -60) return -55; if (j > 100) j = 100; const uint32_t b = (uint32_t)(127 + j) << 23; float g; memcpy(&g, &b, 4);
    for (uint32_t i = 0; i < 8u; i++) h[i] = pack(MUL(s[2u * i], fl(g)), MUL(s[2u * i + 1u], fl(g))); const int k = unit_row(h, 8u, (HVX_Vector *)(o->vtcm + o->u_ah), t); if (k == -55) return k; o->u_kh[t] = BACK - k - j; return 0;
}
/* The results of token t from strip s on, 64 for every two strips, as floats: also those that halves could not hold. kf: the exponent of the token's factor */
static void unit_out(const struct sc3_moef *o, uint32_t t, uint32_t s, uint32_t n, int kf, HVX_Vector *d) { const uint32_t b = (uint32_t)(127 + kf) << 23; float g; memcpy(&g, &b, 4); const HVX_Vector f = fl(g);
    for (uint32_t i = 0; i < n; i += 2u, d += 2) { const HVX_Vector *a = (const HVX_Vector *)(o->vtcm + o->u_out + (s + i) * TILE) + t / 2u; const HVX_VectorPair w = Q6_W_vdeal_VVR(a[16], a[0], -2), y = wide(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(t & 1u ? Q6_V_hi_W(w) : Q6_V_lo_W(w), SGN16))), c = wide(two_strips((const HVX_Vector *)(o->vtcm + o->u_scl) + s + i));
        d[0] = MUL(MUL(Q6_V_lo_W(y), Q6_V_lo_W(c)), f); d[1] = MUL(MUL(Q6_V_hi_W(y), Q6_V_hi_W(c)), f); } }
void sc3_moeu_gu(const struct sc3_moef *o, uint32_t t, uint32_t up, float *d) { unit_out(o, t, up * 16u, 16u, o->u_kx[t], (HVX_Vector *)d); }
void sc3_moeu_dn(const struct sc3_moef *o, uint32_t t, uint32_t tid, HVX_Vector *d) { unit_out(o, t, 8u * tid, 8u, o->u_kh[t], d); }
#endif
