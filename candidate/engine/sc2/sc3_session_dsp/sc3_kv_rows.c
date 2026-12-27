/* sc3_kv_rows.c: rows of the attention's cache in 5 and 4 bits (sc3_kv_rows.h) */
#include "sc3_kv_rows.h"
#include "sc3_qwen4_fa.h"
#include <string.h>
#include "elem_hvx.h"
#include <hvx_hexagon_protos.h>
#include <hexagon_protos.h>
#define INL static inline __attribute__((always_inline))
#define ADD Q6_Vsf_vadd_VsfVsf
#define MUL Q6_Vsf_vmpy_VsfVsf
#define LO Q6_V_lo_W
#define HI Q6_V_hi_W
INL HVX_Vector pair_max(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair w = Q6_W_vdeal_VVR(b, a, -4); return Q6_Vsf_vfmax_VsfVsf(LO(w), HI(w)); }
/* bit b in every byte of the b-th 32 bytes, for the numbers 0 to 127; four bits higher for the others */
static const uint8_t bits[128] __attribute__((aligned(128))) = { [0 ... 31] = 1, [32 ... 63] = 2, [64 ... 95] = 4, [96 ... 127] = 8 };

void sc3_kv_store(uint32_t type, const float *src, uint8_t *plane, uint32_t row) {
    uint8_t *g = plane + (size_t)(row >> 2) * sc3_kv_group(type), *codes = g + (row & 3u) * 128u; const int q5 = type == SC3_KV_Q5; const float most = q5 ? 16.0f : 8.0f;
    HVX_Vector x[8], a[16]; const HVX_Vector sign = Q6_V_vsplat_R((int32_t)0x80000000);
    for (int i = 0; i < 8; i++) { x[i] = elem_vload(src + i * 32); a[i] = x[i]; a[8 + i] = Q6_V_vxor_VV(x[i], sign); }
    for (int w = 16; w > 1; w >>= 1) for (int i = 0; i < w; i += 2) a[i >> 1] = pair_max(a[i], a[i + 1]);
    a[0] = pair_max(a[0], a[0]); /* 32 lanes: the largest of each eighth's numbers, then of their negatives, twice */
    float top[32] __attribute__((aligned(128))), sc[32] __attribute__((aligned(128))); *(HVX_Vector *)top = a[0];
    const HVX_Vector half = elem_splatf(most + 0.5f), last = Q6_V_vsplat_R(q5 ? 31 : 15); HVX_Vector q[8];
    for (int i = 0; i < 8; i++) {
        const float m = top[8 + i] > top[i] ? -top[8 + i] : top[i], d = m / -most; sc[i] = d;
        q[i] = Q6_Vw_vmin_VwVw(Q6_Vw_equals_Vsf(ADD(MUL(x[i], elem_splatf(d != 0.0f ? 1.0f / d : 0.0f)), half)), last); /* toward zero */
    }
    const HVX_Vector c0 = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q[3], q[2]), Q6_Vh_vpacke_VwVw(q[1], q[0])), c1 = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q[7], q[6]), Q6_Vh_vpacke_VwVw(q[5], q[4]));
    const HVX_Vector low = Q6_Vb_vsplat_R(15); elem_vstore(codes, Q6_V_vor_VV(Q6_V_vand_VV(c0, low), Q6_Vh_vasl_VhR(Q6_V_vand_VV(c1, low), 4)));
    uint8_t *scales = g + 512u;
    if (q5) { const HVX_Vector m0 = *(const HVX_Vector *)bits, m1 = Q6_Vh_vasl_VhR(m0, 4), z = Q6_V_vzero();
        HVX_Vector h = Q6_V_vor_VV(Q6_V_vmux_QVV(Q6_Q_vand_VR(c0, 0x10101010), m0, z), Q6_V_vmux_QVV(Q6_Q_vand_VR(c1, 0x10101010), m1, z));
        h = Q6_V_vor_VV(h, Q6_V_vror_VR(h, 64)); h = Q6_V_vor_VV(h, Q6_V_vror_VR(h, 32)); uint8_t t[128] __attribute__((aligned(128))); *(HVX_Vector *)t = h; memcpy(g + 512u + (row & 3u) * 32u, t, 32); scales += 128u; }
    const HVX_Vector s = Q6_Vhf_vcvt_VsfVsf(*(const HVX_Vector *)sc, *(const HVX_Vector *)sc); uint16_t t[64] __attribute__((aligned(128))); *(HVX_Vector *)t = Q6_Vh_vpacke_VwVw(s, s); memcpy(scales + (row & 3u) * 16u, t, 16);
}

/* which of a group's 32 scales belongs to each of 128 numbers, for the first half of row 0 */
static const uint8_t which[128] __attribute__((aligned(128))) = { [32 ... 63] = 1, [64 ... 95] = 2, [96 ... 127] = 3 };
/* The readers take a positive scale and codes that use the range of 8 bits (whole-number attention relies on both): codes times 15 (7), the scale divided by as much, its sign in the codes. */
void sc3_kv_full(uint32_t type, const uint8_t *g, uint8_t *full, uint32_t n) {
    if (type == SC3_KV_Q8) { memcpy(full, g, (size_t)n * SC3_KV_FULL); return; }
    const int q5 = type == SC3_KV_Q5, up = q5 ? 3 : 4; const uint32_t size = sc3_kv_group(type); const HVX_Vector low = Q6_Vb_vsplat_R(15), zero = Q6_Vb_vsplat_R(q5 ? 16 : 8), ten = Q6_Vb_vsplat_R(16), none = Q6_V_vzero(), m0 = *(const HVX_Vector *)bits, m1 = Q6_Vh_vasl_VhR(m0, 4);
    const HVX_Vector keep = Q6_Vb_vsplat_R(q5 ? 31 : 15), less = elem_splatf(q5 ? 1.0f / 7.0f : 1.0f / 15.0f), plus = Q6_V_vsplat_R(0x7FFFFFFF), four = Q6_Vb_vsplat_R(4);
    for (; n; n--, g += size, full += SC3_KV_FULL) {
        HVX_Vector f[4]; if (q5) { const HVX_Vector v = elem_vload(g + 512u); const HVX_VectorPair w = Q6_W_vshuff_VVR(v, v, -32), a = Q6_W_vshuff_VVR(LO(w), LO(w), -64), b = Q6_W_vshuff_VVR(HI(w), HI(w), -64); f[0] = LO(a); f[1] = HI(a); f[2] = LO(b); f[3] = HI(b); } /* each row's 32 bytes, four times */
        const HVX_VectorPair hs = Q6_Wsf_vcvt_Vhf(elem_vload(g + size - 64u)); const HVX_Vector s = LO(Q6_W_vshuff_VVR(HI(hs), LO(hs), -4)), signs = Q6_Vh_vpacke_VwVw(Q6_Vw_vasr_VwR(s, 31), Q6_Vw_vasr_VwR(s, 31));
        float sc[32] __attribute__((aligned(128))); *(HVX_Vector *)sc = MUL(Q6_V_vand_VV(s, plus), less);
        HVX_Vector in[4], at = *(const HVX_Vector *)which; for (uint32_t r = 0; r < 4u; r++) in[r] = elem_vload(g + r * 128u); /* all of the group is read before full is written: they may be the same place */
        for (uint32_t r = 0; r < 4u; r++) {
            const HVX_Vector c = in[r]; HVX_Vector x[2] = { Q6_V_vand_VV(c, low), Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(c, 4), low) }; uint8_t *const o = full + r * 288u;
            if (q5) { x[0] = Q6_V_vor_VV(x[0], Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VubVub(Q6_V_vand_VV(f[r], m0), none), ten, none)); x[1] = Q6_V_vor_VV(x[1], Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VubVub(Q6_V_vand_VV(f[r], m1), none), ten, none)); }
            for (uint32_t h = 0; h < 2u; h++, at = Q6_Vb_vadd_VbVb(at, four)) {
                const HVX_Vector y = Q6_Vb_vsub_VbVb(x[h], zero), z = Q6_Vb_vsub_VbVb(Q6_Vh_vasl_VhR(Q6_V_vand_VV(y, keep), up), y), m = Q6_Vb_vlut32_VbVbR(at, signs, 0); /* y times 16 (8) less y, modulo 256 */
                elem_vstore(o + 128u * h, Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(z, m), m)); }
            memcpy(o + 256u, sc + r * 8u, 32);
        }
    }
}

void sc3_fa_kv_append(const float *k_normed, const float *v_buf, uint8_t *k_cache, uint8_t *v_cache, uint32_t pos, uint32_t seq_max, uint32_t kv, uint32_t types) {
    const float *const x[2] = { k_normed + (size_t)kv * 256u, v_buf + (size_t)kv * 256u }; uint8_t *const c[2] = { k_cache, v_cache };
    for (uint32_t m = 0; m < 2u; m++) { const uint32_t t = m ? SC3_KV_V(types) : SC3_KV_K(types); uint8_t *head = c[m] + kv * (size_t)sc3_kv_plane(t, seq_max);
        if (t == SC3_KV_Q8) sc3_fa_opt_row(x[m], head + (size_t)pos * 288u); else sc3_kv_store(t, x[m], head, pos); }
}

struct from { const uint8_t *head[2]; uint32_t type[2]; uint8_t *wide; };
static int take(void *arg, const uint32_t *r, uint32_t first, uint32_t n, const uint8_t **k, const uint8_t **v) {
    const struct from *f = arg;
    for (uint32_t i = 0; i < n; i += 4u) { const uint32_t p = r ? r[i] : first + i; if (p % 4u) return -44; for (uint32_t j = 1; r && j < 4u && i + j < n; j++) if (r[i + j] != p + j) return -44;
        for (uint32_t m = 0; m < 2u; m++) sc3_kv_full(f->type[m], f->head[m] + (size_t)(p / 4u) * sc3_kv_group(f->type[m]), f->wide + m * 4u * SC3_KV_FULL + i * 288u, 1u); }
    *k = f->wide; *v = f->wide + 4u * SC3_KV_FULL; return 0;
}
int sc3_fa_kv_decode_worker(const float *q_normed, const float *qgate_buf, const uint8_t *k_cache, const uint8_t *v_cache, uint32_t n_vis, uint32_t seq_max, float kq_scale, float *pregate_out, float *gated_out,
                            const uint32_t *sel, uint32_t types, uint32_t ti) {
    static uint8_t wide[8][8u * SC3_KV_FULL + SC3_FA_BY_WORK] __attribute__((aligned(128))); /* one a thread: the threads' stacks are small */
    const uint32_t kv = ti >> 2, kt = SC3_KV_K(types), vt = SC3_KV_V(types); if (ti >= 8u) return -44;
    struct from f = { { k_cache + kv * (size_t)sc3_kv_plane(kt, seq_max), v_cache + kv * (size_t)sc3_kv_plane(vt, seq_max) }, { kt, vt }, wide[ti] };
    return sc3_fa_opt_decode_by(q_normed, qgate_buf, n_vis, kq_scale, pregate_out, gated_out, sel, take, &f, ti, wide[ti] + 8u * SC3_KV_FULL);
}
