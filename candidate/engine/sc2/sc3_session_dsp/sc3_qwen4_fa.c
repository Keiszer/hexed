#ifdef SC3_QWEN4_FA

#include "sc3_qwen4_fa.h"
#include <math.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

/* Re-use elem_hvx.h helpers via decls (never editing elem_hvx.{c,h}) */
extern float elem_sigmoid_f32(float x);

static inline HVX_Vector fa_vload_u(const void *p) {
    HVX_Vector v;
    memcpy(&v, p, 128);
    return v;
}
static inline void fa_vstore_u(void *p, HVX_Vector v) {
    memcpy(p, &v, 128);
}

static inline float fa_hsum_vqf32(HVX_Vector vqf) {
    HVX_Vector vsf = Q6_Vsf_equals_Vqf32(vqf);
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = vsf;
    float s = 0.0f;
    for (int i = 0; i < 32; i++) s += tmp[i];
    return s;
}

static inline void fa_rmsnorm_256(const float *x, const float *w, float eps, float *y) {
    HVX_Vector vsum = Q6_V_vzero();
    for (int sb = 0; sb < 8; sb++) {
        HVX_Vector vx = fa_vload_u(x + sb * 32);
        HVX_Vector vx2 = Q6_Vqf32_vmpy_VsfVsf(vx, vx);
        vsum = Q6_Vqf32_vadd_Vqf32Vqf32(vsum, vx2);
    }
    float ss = fa_hsum_vqf32(vsum);
    float inv = 1.0f / sqrtf(ss * (1.0f / 256.0f) + eps);
    uint32_t inv_u; memcpy(&inv_u, &inv, 4);
    HVX_Vector vinv = Q6_V_vsplat_R((int32_t)inv_u);
    for (int sb = 0; sb < 8; sb++) {
        HVX_Vector vx = fa_vload_u(x + sb * 32);
        HVX_Vector vw = fa_vload_u(w + sb * 32);
        HVX_Vector vscaled = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, vinv));
        HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vscaled, vw));
        fa_vstore_u(y + sb * 32, vo);
    }
}

void sc3_fa_rope_head256(const float *in, const float *rope_cos, const float *rope_sin, float *out) {
    /* NEOX split-half partial IMRoPE: rotate pairs (i, i+32) for i=0..31;
     * dims 64..255 are bit-untouched (exact memcpy). */
    HVX_Vector vx0 = fa_vload_u(in);
    HVX_Vector vx1 = fa_vload_u(in + 32);
    HVX_Vector vc  = fa_vload_u(rope_cos);
    HVX_Vector vs  = fa_vload_u(rope_sin);
    HVX_Vector vo0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                         Q6_Vqf32_vmpy_VsfVsf(vx0, vc),
                         Q6_Vqf32_vmpy_VsfVsf(vx1, vs)));
    HVX_Vector vo1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                         Q6_Vqf32_vmpy_VsfVsf(vx0, vs),
                         Q6_Vqf32_vmpy_VsfVsf(vx1, vc)));
    fa_vstore_u(out, vo0);
    fa_vstore_u(out + 32, vo1);
    if (out != in) {
        memcpy(out + 64, in + 64, 192u * sizeof(float));
    }
}

void sc3_fa_qk_norm_rope_worker(const float *qgate_buf, const float *k_buf,
                                const float *q_norm, const float *k_norm,
                                const float *rope_cos, const float *rope_sin,
                                float eps,
                                float *q_normed, float *k_normed,
                                uint32_t ti, uint32_t nth) {
    (void)nth;
    /* 2 Q heads per thread (8 threads * 2 = 16 Q heads) */
    for (uint32_t j = 0; j < 2u; j++) {
        uint32_t h = ti * 2u + j;
        const float *q_in = qgate_buf + (size_t)h * 512u;
        float *q_out = q_normed + (size_t)h * 256u;
        fa_rmsnorm_256(q_in, q_norm, eps, q_out);
        sc3_fa_rope_head256(q_out, rope_cos, rope_sin, q_out);
    }
    /* KV heads 0 and 1 handled by threads 0 and 1 */
    if (ti < 2u) {
        const float *k_in = k_buf + (size_t)ti * 256u;
        float *k_out = k_normed + (size_t)ti * 256u;
        fa_rmsnorm_256(k_in, k_norm, eps, k_out);
        sc3_fa_rope_head256(k_out, rope_cos, rope_sin, k_out);
    }
}

static inline void fa_quant_row_q80_256(const float *src, uint8_t *dst_row) {
    int8_t *qs = (int8_t *)dst_row;
    float *sc = (float *)(dst_row + 256u);
    for (int sb = 0; sb < 8; sb++) {
        const float *p = src + sb * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(p[i]);
            if (a > amax) amax = a;
        }
        float d = amax * (1.0f / 127.0f);
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        sc[sb] = d;
        int8_t *q = qs + sb * 32;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(p[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q[i] = (int8_t)v;
        }
    }
}

void sc3_fa_kv_append_q80(const float *k_normed, const float *v_buf,
                          uint8_t *k_cache, uint8_t *v_cache,
                          uint32_t pos, uint32_t kv_seq_max) {
    const uint32_t n_blocks = kv_seq_max / 16u;
    const uint32_t blk = pos >> 4;
    const uint32_t slt = pos & 15u;
    for (uint32_t kv = 0; kv < 2u; kv++) {
        size_t off = ((size_t)kv * n_blocks + blk) * 4608u + (size_t)slt * 288u;
        fa_quant_row_q80_256(k_normed + (size_t)kv * 256u, k_cache + off);
        fa_quant_row_q80_256(v_buf    + (size_t)kv * 256u, v_cache + off);
    }
}

/* Sign-extend 32 int8s at p -> 32 floats in 1 HVX vector, multiplied by scalar scale */
static inline HVX_Vector fa_dequant_sb32(const int8_t *p, float scale) {
    /* Load 32 bytes into low 32 lanes of a 128B vector, unpack b->h->w->sf */
    uint8_t tmp[128] __attribute__((aligned(128)));
    memcpy(tmp, p, 32);
    HVX_Vector vb = *(const HVX_Vector *)tmp;
    HVX_VectorPair vh = Q6_Wh_vunpack_Vb(vb);
    HVX_VectorPair vw = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vh));
    HVX_Vector vsf = Q6_Vsf_equals_Vw(Q6_V_lo_W(vw));
    uint32_t su; memcpy(&su, &scale, 4);
    HVX_Vector vsc = Q6_V_vsplat_R((int32_t)su);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vsf, vsc));
}

int sc3_fa_dense_decode_worker(const float *q_normed, const float *qgate_buf,
                               const uint8_t *k_cache, const uint8_t *v_cache,
                               uint32_t n_vis, uint32_t kv_seq_max, float kq_scale,
                               float *pregate_out, float *gated_out,
                               uint32_t ti, uint32_t nth) {
    (void)nth;
    const uint32_t n_blocks = kv_seq_max / 16u;
    const uint32_t kv = ti >> 2; /* ti 0..3 -> kv=0 (h 0..7); ti 4..7 -> kv=1 (h 8..15) */
    const uint8_t *k_kv_base = k_cache + (size_t)kv * n_blocks * 4608u;
    const uint8_t *v_kv_base = v_cache + (size_t)kv * n_blocks * 4608u;

    for (uint32_t j = 0; j < 2u; j++) {
        uint32_t h = ti * 2u + j;
        const float *qh = q_normed + (size_t)h * 256u;
        const float *gh = qgate_buf + (size_t)h * 512u + 256u;

        /* Preload Q head (256 floats = 8 HVX vectors) and zero accumulator */
        HVX_Vector qv[8], acc[8];
        for (int sb = 0; sb < 8; sb++) {
            qv[sb]  = fa_vload_u(qh + sb * 32);
            acc[sb] = Q6_V_vzero();
        }
        float m = -1e30f;
        float l = 0.0f;

        for (uint32_t t = 0; t < n_vis; t++) {
            const uint32_t blk = t >> 4;
            const uint32_t slt = t & 15u;
            const size_t row_off = (size_t)blk * 4608u + (size_t)slt * 288u;
            const uint8_t *krow = k_kv_base + row_off;
            const uint8_t *vrow = v_kv_base + row_off;
            const int8_t *kq = (const int8_t *)krow;
            const float  *ks = (const float *)(krow + 256u);

            HVX_Vector vdot = Q6_V_vzero();
            for (int sb = 0; sb < 8; sb++) {
                HVX_Vector kv_f = fa_dequant_sb32(kq + sb * 32, ks[sb]);
                vdot = Q6_Vqf32_vadd_Vqf32Vqf32(vdot, Q6_Vqf32_vmpy_VsfVsf(qv[sb], kv_f));
            }
            float score = fa_hsum_vqf32(vdot) * kq_scale;
            uint32_t sb_u; memcpy(&sb_u, &score, 4);
            if ((sb_u & 0x7F800000u) == 0x7F800000u) return -55;

            float m_new = (score > m) ? score : m;
            float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            float p     = expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            uint32_t au, pu;
            memcpy(&au, &alpha, 4);
            memcpy(&pu, &p, 4);
            HVX_Vector va = Q6_V_vsplat_R((int32_t)au);
            HVX_Vector vp = Q6_V_vsplat_R((int32_t)pu);

            const int8_t *vq = (const int8_t *)vrow;
            const float  *vs = (const float *)(vrow + 256u);
            for (int sb = 0; sb < 8; sb++) {
                HVX_Vector vv_f = fa_dequant_sb32(vq + sb * 32, vs[sb]);
                HVX_Vector t0 = Q6_Vqf32_vmpy_VsfVsf(acc[sb], va);
                HVX_Vector t1 = Q6_Vqf32_vmpy_VsfVsf(vv_f, vp);
                acc[sb] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t0, t1));
            }
        }

        uint32_t lu; memcpy(&lu, &l, 4);
        if (!(l > 0.0f) || (lu & 0x7F800000u) == 0x7F800000u) return -55;
        float inv_l = 1.0f / l;
        uint32_t ilu; memcpy(&ilu, &inv_l, 4);
        HVX_Vector vil = Q6_V_vsplat_R((int32_t)ilu);

        float *pg = pregate_out + (size_t)h * 256u;
        float *go = gated_out   + (size_t)h * 256u;
        for (int sb = 0; sb < 8; sb++) {
            HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc[sb], vil));
            fa_vstore_u(pg + sb * 32, vo);
        }
        /* Sigmoid output gate inside Q4a */
        for (int i = 0; i < 256; i++) {
            go[i] = pg[i] * elem_sigmoid_f32(gh[i]);
        }
    }
    return 0;
}

#endif /* SC3_QWEN4_FA */
