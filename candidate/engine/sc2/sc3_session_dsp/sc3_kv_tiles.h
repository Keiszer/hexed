#ifndef SC3_KV_TILES_H
#define SC3_KV_TILES_H
/* The packed tiles of the attention's cache (SC3_KV_TILE8, 5, 4 in sc3_kv_rows.h), written row by row and unpacked to halves. For sc3_pp_att.c, after sc3_pp_hvx.h.
 * A tile: 32 positions, 32 numbers of a head. First the 32 scales in f16, a position each: the number of largest magnitude, its sign turned. Then the codes: x = (code - most) / most * scale, most = 128, 16, 8.
 * Rows of keys come here spread (sc3_pp_att.c), values as they are.
 * They follow the tile of halves: byte vector b (of 8) has line 2 b in its even bytes and line 2 b + 1 in the odd ones. A row of keys is so one word of each byte vector, a row of values one byte lane of one.
 * 8 bits: the byte vectors as they are. 4 bits: vector j has byte vector 2 j in the low halves of its bytes and 2 j + 1 in the high ones. 5 bits: the same, then a vector whose bit b of byte i is the fifth bit there. */
#include "sc3_kv_rows.h"
#define KV_MOST(kind) ((kind) == SC3_KV_TILE8 ? 128 : (kind) == SC3_KV_TILE5 ? 16 : 8)
#define KV_WORDS(kind) ((kind) == SC3_KV_TILE8 ? 8u : (kind) == SC3_KV_TILE5 ? 5u : 4u) /* vectors behind the scales */
/* a row, n tiles of 32 halves -> its codes, a vector of words a tile, and its scales. 0: a value is not finite */
static __attribute__((noinline)) int row_codes(const HVX_Vector *restrict x, uint32_t n, uint32_t kind, HVX_Vector *restrict q, uint16_t *restrict s) {
    const int32_t most = KV_MOST(kind); const HVX_Vector mag = Q6_Vh_vsplat_R(0x7FFF), sign = Q6_Vh_vsplat_R(0x8000), half = fl((float)most + 0.5f), last = Q6_V_vsplat_R(2 * most - 1); HVX_Vector top = Q6_V_vzero();
    for (uint32_t t = 0; t < n; t += 2u) { const HVX_Vector a = x[t / 2u]; HVX_Vector hi = a, lo = a; top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(a, mag));
        for (int r = 32; r >= 2; r >>= 1) { hi = Q6_Vhf_vfmax_VhfVhf(hi, Q6_V_vror_VR(hi, r)); lo = Q6_Vhf_vfmin_VhfVhf(lo, Q6_V_vror_VR(lo, r)); } /* lanes 0 and 32: of the 32 halves from there on */
        const HVX_Vector up = Q6_V_vxor_VV(lo, sign), m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(up, hi), up, Q6_V_vxor_VV(hi, sign)), f = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(m)); const HVX_VectorPair w = wide(a);
        for (uint32_t i = 0; i < 2u; i++) { const int32_t b = Q6_R_vextract_VR(f, i * 64u); float d; memcpy(&d, &b, 4); s[t + i] = (uint16_t)Q6_R_vextract_VR(m, i * 64u);
            q[t + i] = Q6_Vw_vmin_VwVw(Q6_Vw_equals_Vsf(ADD(MUL(i ? Q6_V_hi_W(w) : Q6_V_lo_W(w), fl(d != 0.0f ? (float)most / d : 0.0f)), half)), last); } } /* toward zero */
    for (int r = 64; r >= 2; r >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, r));
    return ((uint32_t)Q6_R_vextract_VR(top, 0) & 0xFFFFu) < 0x7C00u;
}
/* the scale of position c; vec: with vectors alone, for VTCM, where single loads and stores are slow */
INL void put_scale(uint8_t *p, uint32_t c, uint16_t s, int vec) {
    static const uint16_t iota[64] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, [32 ... 63] = 99 };
    if (!vec) { ((uint16_t *)p)[c] = s; return; }
    HVX_UVector *v = (HVX_UVector *)p; *v = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(*(const HVX_Vector *)iota, Q6_Vh_vsplat_R(c)), Q6_Vh_vsplat_R(s), *v);
}
/* row x of keys to position c of n packed tiles, the first at p, `far` bytes from one to the next. 0: a value is not finite */
static __attribute__((noinline)) int pack_key(uint8_t *restrict p, uint32_t far, const uint16_t *restrict x, uint32_t c, uint32_t n, uint32_t kind, int vec) {
    static const int32_t iota[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    HVX_Vector q[16]; uint16_t s[16]; uint32_t w[16u * 8u + 32u] __attribute__((aligned(128))); if (!row_codes((const HVX_Vector *)x, n, kind, q, s)) return 0;
    for (uint32_t t = 0; t < n; t += 2u) { const HVX_Vector h = Q6_Vh_vpacke_VwVw(q[t + 1u], q[t]); const HVX_VectorPair d = Q6_W_vdeal_VVR(h, h, -4); *(HVX_UVector *)(w + t * 8u) = Q6_V_vor_VV(Q6_V_lo_W(d), Q6_Vh_vasl_VhR(Q6_V_hi_W(d), 8)); } /* codes 4 b, 4 b + 2, 4 b + 1, 4 b + 3 in word b of a tile */
    const HVX_VectorPred at = Q6_Q_vcmp_eq_VwVw(*(const HVX_Vector *)iota, Q6_V_vsplat_R(c));
    for (uint32_t t = 0; t < n; t++, p += far) { uint32_t *a = w + t * 8u, five = 0u;
        if (kind != SC3_KV_TILE8) { for (uint32_t j = 0; j < 4u; j++) { const uint32_t e = a[2u * j], o = a[2u * j + 1u]; five |= (e >> 4 & 0x01010101u) << 2u * j | (o >> 4 & 0x01010101u) << (2u * j + 1u); a[j] = (e & 0x0F0F0F0Fu) | (o & 0x0F0F0F0Fu) << 4; } a[4] = five; }
        put_scale(p, c, s[t], vec);
        if (vec) for (uint32_t j = 0; j < KV_WORDS(kind); j++) { HVX_UVector *v = (HVX_UVector *)(p + 64u + j * 128u); *v = Q6_V_vmux_QVV(at, Q6_V_vsplat_R(a[j]), *v); }
        else for (uint32_t j = 0; j < KV_WORDS(kind); j++) *(uint32_t *)(p + 64u + j * 128u + c * 4u) = a[j]; }
    return 1;
}
INL void put_bits(uint8_t *p, HVX_Vector x, uint32_t mask, uint32_t sh) { HVX_UVector *v = (HVX_UVector *)p; *v = Q6_V_vor_VV(Q6_V_vand_VV(*v, Q6_V_vsplat_R(~(mask << sh))), Q6_Vw_vasl_VwR(x, sh)); }
/* the same for values */
static __attribute__((noinline)) int pack_value(uint8_t *restrict p, uint32_t far, const uint16_t *restrict x, uint32_t c, uint32_t n, uint32_t kind, int vec) {
    HVX_Vector q[16]; uint16_t s[16]; const uint32_t b = c / 4u, lane = ((c & 1u) << 1 | (c >> 1 & 1u)) * 8u; if (!row_codes((const HVX_Vector *)x, n, kind, q, s)) return 0;
    for (uint32_t t = 0; t < n; t++, p += far) { put_scale(p, c, s[t], vec);
        if (kind == SC3_KV_TILE8) { put_bits(p + 64u + b * 128u, q[t], 0xFFu, lane); continue; }
        put_bits(p + 64u + b / 2u * 128u, Q6_V_vand_VV(q[t], Q6_V_vsplat_R(15)), 0xFu, lane + (b & 1u) * 4u);
        if (kind == SC3_KV_TILE5) put_bits(p + 64u + 512u, Q6_Vuw_vlsr_VuwR(q[t], 4), 1u, lane + b); }
    return 1;
}
/* a packed tile, which lies in the end of the 2,048 bytes at d -> the tile of halves in all of them */
INL void open_tile(uint8_t *d, uint32_t kind, int keys) {
    const uint8_t *p = d + 2048u - SC3_KV_TILE(kind); const HVX_Vector *in = (const HVX_Vector *)(p + 64u), low = Q6_Vb_vsplat_R(15), three = Q6_Vh_vsplat_R(0x4200); const HVX_VectorPair two = Q6_W_vcombine_VV(Q6_Vh_vsplat_R(0x4000), Q6_Vh_vsplat_R(0x4000)); HVX_Vector *out = (HVX_Vector *)d, u[8], t[8], s = *(const HVX_UVector *)p;
    if (kind == SC3_KV_TILE8) for (uint32_t b = 0; b < 8u; b++) u[b] = in[b]; /* everything is read before the first line is written */
    else for (uint32_t j = 0; j < 4u; j++) { const HVX_Vector a = Q6_V_vand_VV(in[j], low), c = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(in[j], 4), low); /* codes to the top of a byte */
        if (kind == SC3_KV_TILE4) { u[2u * j] = Q6_Vh_vasl_VhR(a, 4); u[2u * j + 1u] = Q6_Vh_vasl_VhR(c, 4); continue; }
        const HVX_Vector top = Q6_Vb_vsplat_R(0x80); u[2u * j] = Q6_V_vor_VV(Q6_Vh_vasl_VhR(a, 3), Q6_V_vand_VV(Q6_Vh_vasl_VhR(in[4], 7u - 2u * j), top)); u[2u * j + 1u] = Q6_V_vor_VV(Q6_Vh_vasl_VhR(c, 3), Q6_V_vand_VV(Q6_Vh_vasl_VhR(in[4], 6u - 2u * j), top)); }
    if (keys) s = Q6_V_lo_W(Q6_W_vshuff_VVR(s, s, -2)); /* a scale a position, in pairs like the numbers */
    else { s = Q6_V_lo_W(Q6_W_vshuff_VVR(s, s, -4)); const HVX_VectorPair a = Q6_W_vshuff_VVR(s, s, -8); /* t[b]: the scales of positions 4 b and 4 b + 1 in one half, of 4 b + 2 and 4 b + 3 in the other */
        for (uint32_t i = 0; i < 2u; i++) { const HVX_Vector e = i ? Q6_V_hi_W(a) : Q6_V_lo_W(a); const HVX_VectorPair f = Q6_W_vshuff_VVR(e, e, -16); for (uint32_t j = 0; j < 2u; j++) { const HVX_Vector g = j ? Q6_V_hi_W(f) : Q6_V_lo_W(f); const HVX_VectorPair h = Q6_W_vshuff_VVR(g, g, -32); t[4u * i + 2u * j] = Q6_V_lo_W(h); t[4u * i + 2u * j + 1u] = Q6_V_hi_W(h); } } }
    for (uint32_t b = 0; b < 8u; b++) { const HVX_VectorPair h = Q6_Wuh_vmpyacc_WuhVubRub(two, u[b], 0x04040404), k = keys ? Q6_W_vcombine_VV(s, s) : Q6_W_vshuff_VVR(t[b], t[b], -64); /* as halves 2 + code / 128, exactly; less 3 exactly, too (in qf16 the difference would keep the exponent of 2 and lose bits), so only the product is rounded */
        out[2u * b] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vsub_VhfVhf(Q6_V_lo_W(h), three), Q6_V_lo_W(k)); out[2u * b + 1u] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vsub_VhfVhf(Q6_V_hi_W(h), three), Q6_V_hi_W(k)); }
}
/* n of them, `step` lines from one to the next */
static __attribute__((noinline)) void open_tiles(uint8_t *d, uint32_t n, uint32_t step, uint32_t kind, int keys) {
#define EACH(k, y) for (; n; n--, d += (size_t)step * 128u) open_tile(d, k, y); return
    switch (kind * 2u + (keys != 0)) { case SC3_KV_TILE8 * 2u: EACH(SC3_KV_TILE8, 0); case SC3_KV_TILE8 * 2u + 1u: EACH(SC3_KV_TILE8, 1); case SC3_KV_TILE5 * 2u: EACH(SC3_KV_TILE5, 0); case SC3_KV_TILE5 * 2u + 1u: EACH(SC3_KV_TILE5, 1); case SC3_KV_TILE4 * 2u: EACH(SC3_KV_TILE4, 0); case SC3_KV_TILE4 * 2u + 1u: EACH(SC3_KV_TILE4, 1); default: return; } /* halves lie as they are */
#undef EACH
}
#endif
