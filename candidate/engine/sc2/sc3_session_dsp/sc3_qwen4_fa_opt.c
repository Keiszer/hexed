/* Faster dense decode for the 16-query, 2-key/value attention (SC3_QWEN4_FA_OPT, default off).
 * Same cache layout and the same formula as sc3_qwen4_fa.c. That code unpacks every cached row once per head, takes one
 * scalar exp per token and rescales its sums for every token. Here a row is unpacked once for the two heads of a thread,
 * and scores, exp and rescaling go by blocks of 16 tokens. The sums run in another order, so the last bits differ.
 * All float math is IEEE single: no qf32 value is ever stored. */
#include "sc3_qwen4_fa.h"
#include <math.h>
#include <string.h>
#include "elem_hvx.h"
#include "elem_hvx4.h"
#include <hvx_hexagon_protos.h>
#include <hexagon_protos.h>

#define INL static inline __attribute__((always_inline))
#define ADD Q6_Vsf_vadd_VsfVsf
#define MUL Q6_Vsf_vmpy_VsfVsf
enum { ROW = 288, BLK = 16, BLKB = BLK * ROW };

/* 256 int8 and their 8 scales -> 8 vectors of floats */
INL void row_sf(const uint8_t *r, HVX_Vector o[8]) {
    const int32_t *sc = (const int32_t *)(r + 256u);
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        const HVX_VectorPair h = Q6_Wh_vunpack_Vb(elem_vload(r + 128 * k));
        const HVX_VectorPair a = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), b = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
        o[4*k+0] = MUL(Q6_Vsf_equals_Vw(Q6_V_lo_W(a)), Q6_V_vsplat_R(sc[4*k+0]));
        o[4*k+1] = MUL(Q6_Vsf_equals_Vw(Q6_V_hi_W(a)), Q6_V_vsplat_R(sc[4*k+1]));
        o[4*k+2] = MUL(Q6_Vsf_equals_Vw(Q6_V_lo_W(b)), Q6_V_vsplat_R(sc[4*k+2]));
        o[4*k+3] = MUL(Q6_Vsf_equals_Vw(Q6_V_hi_W(b)), Q6_V_vsplat_R(sc[4*k+3]));
    }
}
/* a and b -> sums (or maxima) of neighbouring lanes: 16 of a, then 16 of b */
INL HVX_Vector pair_add(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair w = Q6_W_vdeal_VVR(b, a, -4); return ADD(Q6_V_lo_W(w), Q6_V_hi_W(w)); }
INL HVX_Vector pair_max(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair w = Q6_W_vdeal_VVR(b, a, -4); return Q6_Vsf_vfmax_VsfVsf(Q6_V_lo_W(w), Q6_V_hi_W(w)); }
INL void prefetch(const uint8_t *p) { Q6_l2fetch_AP((void *)p, Q6_P_combine_RR(BLKB, (BLKB << 16) | 1)); }
#ifdef SC3_QWEN4_QSA_ATTN
/* The next n rows of the selection, one request per run of neighbouring rows. The list is ascending and comes in pools
 * of 4, so 16 of its rows are at most a few runs, and one run while the list holds every row. */
INL void prefetch_sel(const uint8_t *k, const uint8_t *v, const uint32_t *sel, uint32_t n) {
    for (uint32_t i = 0, j; i < n; i = j) {
        for (j = i + 1u; j < n && sel[j] == sel[j - 1u] + 1u; j++) ;
        const uint64_t p = Q6_P_combine_RR((j - i) * ROW, (((j - i) * ROW) << 16) | 1);
        Q6_l2fetch_AP((void *)(k + (size_t)sel[i] * ROW), p); Q6_l2fetch_AP((void *)(v + (size_t)sel[i] * ROW), p);
    }
}
#endif

/* One block of n <= 16 rows for two heads: rows r[0..n-1] of kb and vb, or their first n when r is NULL. acc, m and l carry
 * the sums, the top score and the weight so far. Inlined once for each case: a choice per row costs about 8% more time (simulator). */
INL int block(const HVX_Vector q[16], HVX_Vector acc[16], float m[2], float l[2], HVX_Vector scale, HVX_Vector ex,
              const uint8_t *kb, const uint8_t *vb, const uint32_t *r, uint32_t n) {
    /* scores: 16 tokens of the first head, then 16 of the second */
    HVX_Vector d[32];
    for (uint32_t t = 0; t < BLK; t++) {
        if (t >= n) { d[t] = d[16u + t] = Q6_V_vzero(); continue; }
        HVX_Vector k[8]; row_sf(kb + (size_t)(r ? r[t] : t) * ROW, k);
        HVX_Vector x = MUL(q[0], k[0]), y = MUL(q[8], k[0]);
        #pragma unroll
        for (int g = 1; g < 8; g++) { x = ADD(x, MUL(q[g], k[g])); y = ADD(y, MUL(q[8 + g], k[g])); }
        d[t] = x; d[16u + t] = y;
    }
    for (uint32_t w = 32u; w > 1u; w >>= 1) for (uint32_t i = 0; i < w; i += 2u) d[i >> 1] = pair_add(d[i], d[i + 1u]);
    const HVX_Vector s = MUL(d[0], scale);
    float sv[32] __attribute__((aligned(128))), pv[32] __attribute__((aligned(128)));
    *(HVX_Vector *)sv = s;
    uint32_t bad[32] __attribute__((aligned(128))), any = 0;
    *(HVX_Vector *)bad = Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(s, ex), ex), -1);
    for (int i = 0; i < 32; i++) any |= bad[i];
    if (any) return -55; /* a score is not finite */
    float top[2], al[2];
    for (int h = 0; h < 2; h++) {
        top[h] = m[h];
        for (uint32_t t = 0; t < n; t++) if (sv[16 * h + t] > top[h]) top[h] = sv[16 * h + t];
    }
    const HVX_Vector tv = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), elem_splatf(top[0]), elem_splatf(top[1]));
    *(HVX_Vector *)pv = elem_exp2_hvx(MUL(Q6_Vsf_vsub_VsfVsf(s, tv), elem_splatf(1.4426950409f)));
    for (int h = 0; h < 2; h++) {
        al[h] = l[h] > 0.0f ? (top[h] == m[h] ? 1.0f : elem_exp2_f32((m[h] - top[h]) * 1.4426950409f)) : 0.0f;
        float a = 0.0f; for (uint32_t t = 0; t < n; t++) a += pv[16 * h + t];
        l[h] = l[h] * al[h] + a; m[h] = top[h];
        if (al[h] != 1.0f) { const HVX_Vector r = elem_splatf(al[h]); for (int g = 0; g < 8; g++) acc[8 * h + g] = MUL(acc[8 * h + g], r); }
    }
    for (uint32_t t = 0; t < n; t++) {
        HVX_Vector v[8]; row_sf(vb + (size_t)(r ? r[t] : t) * ROW, v);
        const HVX_Vector p = elem_splatf(pv[t]), u = elem_splatf(pv[16u + t]);
        #pragma unroll
        for (int g = 0; g < 8; g++) { acc[g] = ADD(acc[g], MUL(v[g], p)); acc[8 + g] = ADD(acc[8 + g], MUL(v[g], u)); }
    }
    return 0;
}

/* a head's output: the values before the gate times its sigmoid */
INL void gates(const float *pg, const float *gate, float *go) {
    #pragma unroll
    for (int g = 0; g < 8; g += 4) { const HVX_Vector x[4] = { elem_vload(gate + g * 32), elem_vload(gate + g * 32 + 32), elem_vload(gate + g * 32 + 64), elem_vload(gate + g * 32 + 96) }; HVX_Vector y[4]; elem_sigmoid4_hvx(x, y);
        #pragma unroll
        for (int k = 0; k < 4; k++) elem_vstore(go + (g + k) * 32, MUL(elem_vload(pg + (g + k) * 32), y[k])); }
}
__attribute__((aligned(128))) /* its long loops then end in good places anywhere: sim-test/loop-starts.py */
int sc3_fa_opt_decode_worker(const float *q_normed, const float *qgate_buf,
                             const uint8_t *k_cache, const uint8_t *v_cache,
                             uint32_t n_vis, uint32_t kv_seq_max, float kq_scale,
                             float *pregate_out, float *gated_out,
#ifdef SC3_QWEN4_QSA_ATTN
                             const uint32_t *sel, /* ascending rows to attend to, n_vis of them; NULL: rows 0 .. n_vis-1 */
#endif
                             uint32_t ti, uint32_t nth) {
    (void)nth;
    const size_t base = (size_t)(ti >> 2) * (kv_seq_max / BLK) * BLKB;
    const uint8_t *kb = k_cache + base, *vb = v_cache + base;
    const uint32_t h0 = ti * 2u, nb = (n_vis + BLK - 1u) / BLK;
#ifdef SC3_QWEN4_QSA_ATTN
    const uint8_t *const k0 = kb, *const v0 = vb;
#endif
    HVX_Vector q[16], acc[16];
    for (int g = 0; g < 16; g++) { q[g] = elem_vload(q_normed + (size_t)h0 * 256u + g * 32); acc[g] = Q6_V_vzero(); }
    float m[2] = { -1e30f, -1e30f }, l[2] = { 0.0f, 0.0f };
    const HVX_Vector scale = elem_splatf(kq_scale), ex = Q6_V_vsplat_R(0x7F800000);
    for (uint32_t b = 0; b < nb; b++, kb += BLKB, vb += BLKB) {
        const uint32_t n = n_vis - b * BLK < BLK ? n_vis - b * BLK : BLK;
#ifdef SC3_QWEN4_QSA_ATTN
        if (sel) {
            if (b == 0) prefetch_sel(k0, v0, sel, n);
            if (b + 1u < nb) prefetch_sel(k0, v0, sel + (b + 1u) * BLK, n_vis - (b + 1u) * BLK < BLK ? n_vis - (b + 1u) * BLK : BLK);
        } else
#endif
        {
            if (b == 0) { prefetch(kb); prefetch(vb); }
            if (b + 1u < nb) { prefetch(kb + BLKB); prefetch(vb + BLKB); }
        }
#ifdef SC3_QWEN4_QSA_ATTN
        int rc;
        if (!sel) rc = block(q, acc, m, l, scale, ex, kb, vb, NULL, n);
        else { const uint32_t *r = sel + b * BLK;
            /* neighbouring rows, as most of a list is: read like the cache itself. Three separate calls: sharing one is slower. */
            if (r[n - 1u] - r[0] == n - 1u) rc = block(q, acc, m, l, scale, ex, k0 + (size_t)r[0] * ROW, v0 + (size_t)r[0] * ROW, NULL, n);
            else rc = block(q, acc, m, l, scale, ex, k0, v0, r, n); }
#else
        const int rc = block(q, acc, m, l, scale, ex, kb, vb, NULL, n);
#endif
        if (rc) return rc;
    }
    for (int h = 0; h < 2; h++) {
        if (!(l[h] > 0.0f) || (elem_fbits(l[h]) & 0x7F800000u) == 0x7F800000u) return -55;
        const HVX_Vector il = elem_splatf(1.0f / l[h]);
        const float *gate = qgate_buf + (size_t)(h0 + h) * 512u + 256u;
        float *pg = pregate_out + (size_t)(h0 + h) * 256u, *go = gated_out + (size_t)(h0 + h) * 256u;
        for (int g = 0; g < 8; g++) {
            const HVX_Vector o = MUL(acc[8 * h + g], il);
            elem_vstore(pg + g * 32, o);
        }
        gates(pg, gate, go);
    }
    return 0;
}

/* The same over rows that rows() hands out, 16 at a time, side by side and in 8 bits: for a cache that is stored in another way (sc3_kv_rows.c). sel: NULL or ascending rows, n_vis of them.
 * work: SC3_FA_BY_WORK bytes, aligned to 128, for what would not fit on a thread's stack. */
int sc3_fa_opt_decode_by(const float *q_normed, const float *qgate_buf, uint32_t n_vis, float kq_scale, float *pregate_out, float *gated_out, const uint32_t *sel, sc3_fa_rows_fn rows, void *arg, uint32_t ti, void *work) {
    HVX_Vector *const q = work, *const acc = q + 16; const uint32_t h0 = ti * 2u; float m[2] = { -1e30f, -1e30f }, l[2] = { 0.0f, 0.0f }; const HVX_Vector scale = elem_splatf(kq_scale), ex = Q6_V_vsplat_R(0x7F800000);
    for (int g = 0; g < 16; g++) { q[g] = elem_vload(q_normed + (size_t)h0 * 256u + g * 32); acc[g] = Q6_V_vzero(); }
    for (uint32_t b = 0; b < n_vis; b += BLK) { const uint32_t n = n_vis - b < BLK ? n_vis - b : BLK; const uint8_t *k, *v; int rc;
        if ((rc = rows(arg, sel ? sel + b : NULL, b, n, &k, &v)) != 0 || (rc = block(q, acc, m, l, scale, ex, k, v, NULL, n)) != 0) return rc; }
    for (int h = 0; h < 2; h++) {
        if (!(l[h] > 0.0f) || (elem_fbits(l[h]) & 0x7F800000u) == 0x7F800000u) return -55;
        const HVX_Vector il = elem_splatf(1.0f / l[h]); const float *gate = qgate_buf + (size_t)(h0 + h) * 512u + 256u; float *pg = pregate_out + (size_t)(h0 + h) * 256u, *go = gated_out + (size_t)(h0 + h) * 256u;
        for (int g = 0; g < 8; g++) { const HVX_Vector o = MUL(acc[8 * h + g], il); elem_vstore(pg + g * 32, o); }
        gates(pg, gate, go);
    }
    return 0;
}

/* One cache row, byte for byte as fa_quant_row_q80_256: amax/127 per 32 numbers, ties to even. */
static void quant_row(const float *src, uint8_t *dst) {
    HVX_Vector x[8], a[8]; const HVX_Vector sign = Q6_V_vsplat_R((int32_t)0x80000000), one = Q6_V_vsplat_R(1), half = elem_splatf(0.5f);
    for (int g = 0; g < 8; g++) { x[g] = elem_vload(src + g * 32); a[g] = Q6_V_vand_VV(x[g], Q6_V_vnot_V(sign)); }
    for (int w = 8; w > 1; w >>= 1) for (int i = 0; i < w; i += 2) a[i >> 1] = pair_max(a[i], a[i + 1]);
    a[0] = pair_max(a[0], a[0]); a[0] = pair_max(a[0], a[0]);
    float top[32] __attribute__((aligned(128))), sc[8]; *(HVX_Vector *)top = a[0];
    HVX_Vector q[8];
    for (int g = 0; g < 8; g++) {
        const float dd = top[g] * (1.0f / 127.0f); sc[g] = dd;
        const HVX_Vector z = MUL(x[g], elem_splatf(dd > 0.0f ? 1.0f / dd : 0.0f));
        const HVX_Vector i = Q6_Vw_equals_Vsf(z), f = Q6_Vsf_vsub_VsfVsf(z, Q6_Vsf_equals_Vw(i)); /* toward zero, and the rest */
        const HVX_Vector fa = Q6_V_vand_VV(f, Q6_V_vnot_V(sign));
        const HVX_VectorPred odd = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(i, one), one);
        const HVX_VectorPred up = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VsfVsf(fa, half), Q6_Q_and_QQ(Q6_Q_vcmp_eq_VwVw(fa, half), odd));
        const HVX_Vector st = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), z), Q6_V_vsplat_R(-1), one);
        q[g] = Q6_Vw_vadd_VwVw(i, Q6_V_vmux_QVV(up, st, Q6_V_vzero()));
        q[g] = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(q[g], Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));
    }
    for (int k = 0; k < 2; k++)
        elem_vstore(dst + 128 * k, Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q[4*k+3], q[4*k+2]), Q6_Vh_vpacke_VwVw(q[4*k+1], q[4*k+0])));
    memcpy(dst + 256u, sc, 32);
}
void sc3_fa_opt_row(const float *src, uint8_t *dst) { quant_row(src, dst); }
/* Threads 0 and 1: this token's key and value rows of one key/value head. */
void sc3_fa_opt_append(const float *k_normed, const float *v_buf, uint8_t *k_cache, uint8_t *v_cache,
                       uint32_t pos, uint32_t kv_seq_max, uint32_t kv) {
    const size_t off = ((size_t)kv * (kv_seq_max / BLK) + (pos >> 4)) * BLKB + (size_t)(pos & 15u) * ROW;
    quant_row(k_normed + (size_t)kv * 256u, k_cache + off);
    quant_row(v_buf + (size_t)kv * 256u, v_cache + off);
}
