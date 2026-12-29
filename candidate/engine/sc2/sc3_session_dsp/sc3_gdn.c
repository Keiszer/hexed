#include "sc3_gdn.h"
#include "elem_hvx4.h"
#include <string.h>
#include <math.h>

static inline HVX_Vector gdn_splatf(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return Q6_V_vsplat_R((int32_t)u);
}

static inline HVX_Vector gdn_vload(const float *p) {
    return elem_vload(p);
}

static inline void gdn_vstore(float *p, HVX_Vector v) {
    elem_vstore(p, v);
}

static inline float gdn_vhsum(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = v;
    return tmp[0];
}

static inline int gdn_is_bad_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return ((u & 0x7F800000u) == 0x7F800000u);
}

static inline float gdn_fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof out);
    return out;
}

/* Softplus stable form: exact x return for x > 20.0f; fp64 log1p(exp(x)) cast to f32 for 32-wide scalar loop. */
float sc3_gdn_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -80.0f) return 0.0f;
    return (float)log1p(exp((double)x));
}

/* Op 2a: Session-local 510-class Q8_0 GEMV (20gbfit, native 34B blocks, direct f32 act x Q8_0). */
void sc3_gdn_q80_gemv_worker(const uint8_t *w_q80, const float *x, float *y,
                             uint32_t R, uint32_t K, uint32_t tid, uint32_t nth) {
    const uint32_t nb = K >> 5;
    const uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint32_t r_per = R / nth;
    const uint32_t r0 = tid * r_per;
    const uint32_t r1 = (tid + 1u == nth) ? R : (r0 + r_per);
    int32_t qbuf[32] __attribute__((aligned(128)));

    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *rp = w_q80 + (uint64_t)r * row_bytes;
        HVX_Vector vacc = Q6_V_vzero();
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (uint64_t)b * 34ull;
            uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = gdn_fp16_to_f32(d16);
            const int8_t *qs = (const int8_t *)(blk + 2);
            for (int i = 0; i < 32; i++) qbuf[i] = (int32_t)qs[i];
            HVX_Vector vw = *(const HVX_Vector *)qbuf;
            HVX_Vector vwf = Q6_Vsf_equals_Vw(vw);
            HVX_Vector vx = gdn_vload(x + (b << 5));
            HVX_Vector vd = gdn_splatf(d);
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vwf, vx), vd));
        }
        y[r] = gdn_vhsum(vacc);
    }
}

/* Op 2b: Session-local 701-class BF16 GEMV (Quasar deployment target, R=64, K=2048). */
void sc3_gdn_bf16_gemv_worker(const uint16_t *w_bf16, const float *x, float *y,
                              uint32_t R, uint32_t K, uint32_t tid, uint32_t nth) {
    const uint32_t r_per = R / nth;
    const uint32_t r0 = tid * r_per;
    const uint32_t r1 = (tid + 1u == nth) ? R : (r0 + r_per);
    uint32_t fbuf[32] __attribute__((aligned(128)));

    for (uint32_t r = r0; r < r1; r++) {
        const uint16_t *rp = w_bf16 + (uint64_t)r * K;
        HVX_Vector vacc = Q6_V_vzero();
        for (uint32_t k = 0; k < K; k += 32u) {
            for (int i = 0; i < 32; i++) fbuf[i] = ((uint32_t)rp[k + (uint32_t)i]) << 16;
            HVX_Vector vwf = *(const HVX_Vector *)fbuf;
            HVX_Vector vx = gdn_vload(x + k);
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vwf, vx));
        }
        y[r] = gdn_vhsum(vacc);
    }
}

/* Op 3: Scalar gate-prep (32 V-heads). */
int sc3_gdn_gate_prep_scalar(const float *ba_raw, const float *dt_bias, const float *ssm_a,
                             float *beta_out, float *g_out) {
    for (uint32_t h = 0; h < 32u; h++) {
        float br = ba_raw[h];
        float ar = ba_raw[32u + h];
        float dt = dt_bias[h];
        float sa = ssm_a[h];
        if (gdn_is_bad_f32(br) || gdn_is_bad_f32(ar) || gdn_is_bad_f32(dt) || gdn_is_bad_f32(sa)) {
            return -55;
        }
        if (!(sa < 0.0f)) {
            return -56; /* positive/zero ssm_a -> decay >= 1 refusal */
        }
        beta_out[h] = elem_sigmoid_f32(br);
        g_out[h] = sc3_gdn_softplus_f32(ar + dt) * sa;
    }
    return 0;
}

/* Op 4+5+6: Depthwise causal conv K=4 + Shared-SiLU + ring store-back (8192 ch).
 * conv_ring is tap-major f32[3][8192] (row 0 = oldest tap); conv_w is tap-major f32[4][8192]. */
void sc3_gdn_conv_silu_worker(float *conv_ring, const float *qkv_in, const float *conv_w,
                              float *conv_out, uint32_t tid, uint32_t nth) {
    const uint32_t ch_per = 8192u / nth;
    const uint32_t c0 = tid * ch_per;
    const uint32_t c1 = (tid + 1u == nth) ? 8192u : (c0 + ch_per);

    float *r0 = conv_ring + 0u * 8192u;
    float *r1 = conv_ring + 1u * 8192u;
    float *r2 = conv_ring + 2u * 8192u;
    const float *w0 = conv_w + 0u * 8192u;
    const float *w1 = conv_w + 1u * 8192u;
    const float *w2 = conv_w + 2u * 8192u;
    const float *w3 = conv_w + 3u * 8192u;

    /* four vectors at a time: c1 - c0 is a multiple of 128 for up to 64 threads */
    for (uint32_t c = c0; c < c1; c += 128u) {
        HVX_Vector acc[4], g[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; i++) { const uint32_t v = c + 32u * i;
            const HVX_Vector x0 = gdn_vload(r0 + v), x1 = gdn_vload(r1 + v), x2 = gdn_vload(r2 + v), x3 = gdn_vload(qkv_in + v);
            HVX_Vector a = Q6_Vsf_vmpy_VsfVsf(x0, gdn_vload(w0 + v));
            a = Q6_Vsf_vadd_VsfVsf(a, Q6_Vsf_vmpy_VsfVsf(x1, gdn_vload(w1 + v)));
            a = Q6_Vsf_vadd_VsfVsf(a, Q6_Vsf_vmpy_VsfVsf(x2, gdn_vload(w2 + v)));
            acc[i] = Q6_Vsf_vadd_VsfVsf(a, Q6_Vsf_vmpy_VsfVsf(x3, gdn_vload(w3 + v)));
            /* Ring store-back: shift oldest tap out, store last 3 rows */
            gdn_vstore(r0 + v, x1); gdn_vstore(r1 + v, x2); gdn_vstore(r2 + v, x3); }
        elem_sigmoid4_hvx(acc, g); /* the shared SiLU of sc3_gdn.h */
        #pragma unroll
        for (uint32_t i = 0; i < 4u; i++) gdn_vstore(conv_out + c + 32u * i, Q6_Vsf_vmpy_VsfVsf(acc[i], g[i]));
    }
}

/* Op 7+8: Per-head L2-norm on q (16x128) and k (16x128): x / sqrt(sum(x^2) + eps). */
void sc3_gdn_l2norm_qk_worker(float *q_base, float *k_base, float eps,
                              uint32_t tid, uint32_t nth) {
    /* 32 heads total: 0..15 = q, 16..31 = k */
    for (uint32_t idx = tid; idx < 32u; idx += nth) {
        float *p = (idx < 16u) ? (q_base + idx * 128u) : (k_base + (idx - 16u) * 128u);
        HVX_Vector v0 = gdn_vload(p + 0);
        HVX_Vector v1 = gdn_vload(p + 32);
        HVX_Vector v2 = gdn_vload(p + 64);
        HVX_Vector v3 = gdn_vload(p + 96);
        HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, v0), Q6_Vsf_vmpy_VsfVsf(v1, v1));
        HVX_Vector s1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2, v2), Q6_Vsf_vmpy_VsfVsf(v3, v3));
        float sum_sq = gdn_vhsum(Q6_Vsf_vadd_VsfVsf(s0, s1));
        float inv = elem_rsqrt_f32(sum_sq + eps);
        HVX_Vector vinv = gdn_splatf(inv);
        gdn_vstore(p + 0,  Q6_Vsf_vmpy_VsfVsf(v0, vinv));
        gdn_vstore(p + 32, Q6_Vsf_vmpy_VsfVsf(v1, vinv));
        gdn_vstore(p + 64, Q6_Vsf_vmpy_VsfVsf(v2, vinv));
        gdn_vstore(p + 96, Q6_Vsf_vmpy_VsfVsf(v3, vinv));
    }
}

/* Op 9 core: Scalar recurrent step over one 128x128 head state M[j][i] = S[i][j]. */
static inline void gdn_step_head_hvx(float *M,
                                     const float *qh, const float *kh,
                                     const float *vh, float g_h, float beta_h,
                                     float *oh) {
    const float inv_sqrt_128 = 0.08838834764831845f;
    const float log2e = 1.4426950408889634f;
    const float decay = elem_exp2_f32(g_h * log2e);
    const HVX_Vector vdec = gdn_splatf(decay);

    const HVX_Vector k0 = gdn_vload(kh + 0);
    const HVX_Vector k1 = gdn_vload(kh + 32);
    const HVX_Vector k2 = gdn_vload(kh + 64);
    const HVX_Vector k3 = gdn_vload(kh + 96);

    const HVX_Vector q0 = gdn_vload(qh + 0);
    const HVX_Vector q1 = gdn_vload(qh + 32);
    const HVX_Vector q2 = gdn_vload(qh + 64);
    const HVX_Vector q3 = gdn_vload(qh + 96);

    for (uint32_t j = 0; j < 128u; j++) {
        float *row = M + (j << 7);
        HVX_Vector m0 = Q6_Vsf_vmpy_VsfVsf(gdn_vload(row + 0),  vdec);
        HVX_Vector m1 = Q6_Vsf_vmpy_VsfVsf(gdn_vload(row + 32), vdec);
        HVX_Vector m2 = Q6_Vsf_vmpy_VsfVsf(gdn_vload(row + 64), vdec);
        HVX_Vector m3 = Q6_Vsf_vmpy_VsfVsf(gdn_vload(row + 96), vdec);

        HVX_Vector dk0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(m0, k0), Q6_Vsf_vmpy_VsfVsf(m1, k1));
        HVX_Vector dk1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(m2, k2), Q6_Vsf_vmpy_VsfVsf(m3, k3));
        float dot_k = gdn_vhsum(Q6_Vsf_vadd_VsfVsf(dk0, dk1));

        float delta = (vh[j] - dot_k) * beta_h;
        HVX_Vector vdel = gdn_splatf(delta);

        m0 = Q6_Vsf_vadd_VsfVsf(m0, Q6_Vsf_vmpy_VsfVsf(vdel, k0));
        m1 = Q6_Vsf_vadd_VsfVsf(m1, Q6_Vsf_vmpy_VsfVsf(vdel, k1));
        m2 = Q6_Vsf_vadd_VsfVsf(m2, Q6_Vsf_vmpy_VsfVsf(vdel, k2));
        m3 = Q6_Vsf_vadd_VsfVsf(m3, Q6_Vsf_vmpy_VsfVsf(vdel, k3));

        gdn_vstore(row + 0,  m0);
        gdn_vstore(row + 32, m1);
        gdn_vstore(row + 64, m2);
        gdn_vstore(row + 96, m3);

        HVX_Vector dq0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(m0, q0), Q6_Vsf_vmpy_VsfVsf(m1, q1));
        HVX_Vector dq1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(m2, q2), Q6_Vsf_vmpy_VsfVsf(m3, q3));
        oh[j] = gdn_vhsum(Q6_Vsf_vadd_VsfVsf(dq0, dq1)) * inv_sqrt_128;
    }
}

/* Op 9: DMA-stage recurrent step (the chosen layout: 72 KiB/thread = 576 KiB/8T VTCM). */
int sc3_gdn_step_dma_worker(dma_ring *r, uint8_t *vtcm_slot,
                            float *state_base,
                            const float *q_base, const float *k_base,
                            const float *v_base, const float *g_base,
                            const float *beta_base, float *out_base,
                            uint32_t tid, uint32_t nth) {
    float *M_vtcm = (float *)vtcm_slot;
    for (uint32_t h = tid; h < 32u; h += nth) {
        const uint32_t qkh = h & 15u; /* h % 16 */
        float *M_ddr = state_base + (uint64_t)h * 16384ull;
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)M_vtcm, (dma_addr_t)(uintptr_t)M_ddr, 512u, 512u, 512u, 128u)) return -41;
        if (gg_pop_timeout(r, 2000000ull) < 0) return -41;

        gdn_step_head_hvx(M_vtcm, q_base + qkh * 128u, k_base + qkh * 128u,
                          v_base + h * 128u, g_base[h], beta_base[h],
                          out_base + h * 128u);

        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)M_ddr, (dma_addr_t)(uintptr_t)M_vtcm, 512u, 512u, 512u, 128u)) return -41;
        if (gg_pop_timeout(r, 2000000ull) < 0) return -41;
    }
    return 0;
}

/* Op 10: Gated RMSNorm with sigmoid(z) (NOT SiLU!), 32 V-heads x 128-dim. */
void sc3_gdn_gated_rmsnorm_worker(const float *step_out, const float *z_in,
                                  const float *ssm_norm, float *gated_out,
                                  float eps, uint32_t tid, uint32_t nth) {
    const HVX_Vector gn0 = gdn_vload(ssm_norm + 0);
    const HVX_Vector gn1 = gdn_vload(ssm_norm + 32);
    const HVX_Vector gn2 = gdn_vload(ssm_norm + 64);
    const HVX_Vector gn3 = gdn_vload(ssm_norm + 96);

    for (uint32_t h = tid; h < 32u; h += nth) {
        const float *oh = step_out + h * 128u;
        const float *zh = z_in + h * 128u;
        float *gh = gated_out + h * 128u;

        float inv = elem_rmsnorm_inv(oh, 128u, eps);
        HVX_Vector vinv = gdn_splatf(inv);

        HVX_Vector o0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gdn_vload(oh + 0),  vinv), gn0);
        HVX_Vector o1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gdn_vload(oh + 32), vinv), gn1);
        HVX_Vector o2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gdn_vload(oh + 64), vinv), gn2);
        HVX_Vector o3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gdn_vload(oh + 96), vinv), gn3);

        asm("" : "+v"(o0), "+v"(o1), "+v"(o2), "+v"(o3)); /* floats from here on: beside four sigmoids not all of them find a register, and a qf32 on the stack loses bits (v79, sim-test/twins/spills.py --all) */
        const HVX_Vector z[4] = { gdn_vload(zh + 0), gdn_vload(zh + 32), gdn_vload(zh + 64), gdn_vload(zh + 96) }; HVX_Vector g[4]; elem_sigmoid4_hvx(z, g);
        gdn_vstore(gh + 0,  Q6_Vsf_vmpy_VsfVsf(o0, g[0]));
        gdn_vstore(gh + 32, Q6_Vsf_vmpy_VsfVsf(o1, g[1]));
        gdn_vstore(gh + 64, Q6_Vsf_vmpy_VsfVsf(o2, g[2]));
        gdn_vstore(gh + 96, Q6_Vsf_vmpy_VsfVsf(o3, g[3]));
    }
}
