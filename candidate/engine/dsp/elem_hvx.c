/* M4-3 production-shaped DSP elementwise kernels W3-W6 (engine/dsp).
 * See elem_hvx.h for the contract, wiring status (linked into e1-v81,
 * uncalled by default) and preconditions.
 *
 * Algorithms are the E5-probe-proven forms (e5_impl.c,
 * a kernel harness log) refactored to production names/signatures:
 *  - HVX has no vector exp/rsqrt/div on v81 -> software exp2 polynomial
 *    (trunc+frac-adjust round, NOT the measured-wrong 2^23 magic) +
 *    bit-seed Newton reciprocal/rsqrt.
 *  - Horizontal sum via scalar reduce of an aligned(128) STACK scratch
 *    (NOT the measured-wrong vror tree; NOT malloc'd structs -- E5
 *    pitfall #1: malloc 16B alignment silently corrupts HVX_Vector
 *    state. All vector scratch here is stack locals / aligned stack.)
 *  - Loads/stores via aligned(1) may_alias types: correct at any float
 *    alignment, fastest at 128B-aligned bases.
 * Scalar tails handle every n (no multiple-of-32 precondition). */
#include "elem_hvx.h"

/* ---------- scalar helpers ---------- */
float elem_recip_f32(float d) {
    float y = elem_frd32(0x7EF311C3u - elem_fbits(d));
    for (int i = 0; i < 3; i++) y = y * (2.0f - d * y);
    return y;
}
float elem_rsqrt_f32(float m) {
    if (!(m > 0.0f)) return 0.0f;
    float y = elem_frd32(0x5F3759DFu - (elem_fbits(m) >> 1));
    for (int i = 0; i < 3; i++) y = y * (1.5f - 0.5f * m * y * y);
    return y;
}
float elem_exp2_f32(float z) {
    if (z > 126.0f) z = 126.0f; else if (z < -126.0f) z = -126.0f;
    int n = (int)z; /* trunc toward zero */
    float f = z - (float)n;
    if (f > 0.5f) { n += 1; f -= 1.0f; } else if (f < -0.5f) { n -= 1; f += 1.0f; }
    float p = 1.5252734e-05f;
    p = p * f + 0.0001540353f;
    p = p * f + 0.0013333558f;
    p = p * f + 0.0096181286f;
    p = p * f + 0.0555041097f;
    p = p * f + 0.2402265072f;
    p = p * f + 0.6931471825f;
    p = p * f + 1.0f;
    return p * elem_frd32((uint32_t)(n + 127) << 23);
}
float elem_sigmoid_f32(float g) {
    return elem_recip_f32(1.0f + elem_exp2_f32(-g * 1.4426950409f));
}

/* ---------- vector helpers ---------- */
static inline HVX_Vector elem_vround_i(HVX_Vector z) {
    HVX_Vector nv = Q6_Vw_equals_Vsf(z); /* trunc */
    HVX_Vector nf = Q6_Vsf_equals_Vw(nv);
    HVX_Vector fr = Q6_Vsf_vsub_VsfVsf(z, nf);
    HVX_Vector adj = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(fr, elem_splatf(0.5f)),
                                  Q6_V_vsplat_R(1), Q6_V_vzero());
    adj = Q6_Vw_vadd_VwVw(adj, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(elem_splatf(-0.5f), fr),
                                             Q6_V_vsplat_R(-1), Q6_V_vzero()));
    return Q6_Vw_vadd_VwVw(nv, adj);
}
HVX_Vector elem_exp2_hvx(HVX_Vector z) {
    z = Q6_Vsf_vfmin_VsfVsf(z, elem_splatf(126.0f));
    z = Q6_Vsf_vfmax_VsfVsf(z, elem_splatf(-126.0f));
    HVX_Vector ni = elem_vround_i(z);
    HVX_Vector f = Q6_Vsf_vsub_VsfVsf(z, Q6_Vsf_equals_Vw(ni));
    HVX_Vector p = elem_splatf(1.5252734e-05f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, f), elem_splatf(0.0001540353f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, f), elem_splatf(0.0013333558f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, f), elem_splatf(0.0096181286f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, f), elem_splatf(0.0555041097f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, f), elem_splatf(0.2402265072f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, f), elem_splatf(0.6931471825f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, f), elem_splatf(1.0f));
    HVX_Vector ebits = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni, Q6_V_vsplat_R(127)), 23);
    return Q6_Vsf_vmpy_VsfVsf(p, ebits);
}
HVX_Vector elem_recip_hvx(HVX_Vector d) {
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R((int32_t)0x7EF311C3), d);
    HVX_Vector two = elem_splatf(2.0f);
    for (int i = 0; i < 3; i++) {
        HVX_Vector t = Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, y));
        y = Q6_Vsf_vmpy_VsfVsf(y, t);
    }
    return y;
}
HVX_Vector elem_sigmoid_hvx(HVX_Vector g) {
    HVX_Vector t = elem_exp2_hvx(Q6_Vsf_vmpy_VsfVsf(g, elem_splatf(-1.4426950409f)));
    return elem_recip_hvx(Q6_Vsf_vadd_VsfVsf(t, elem_splatf(1.0f)));
}

/* Horizontal sum: scalar reduce of stored lanes via aligned(128) stack
 * scratch (E5/W2: vror tree is wrong on non-uniform vectors). */
static inline float elem_vhsum(HVX_Vector v) {
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = v;
    float s = 0.0f;
    for (int j = 0; j < 32; j++) s += tmp[j];
    return s;
}

/* ---------- W3: RMSNorm ---------- */
float elem_rmsnorm_inv(const float *x, uint32_t n, float eps) {
    if (n == 0) return 0.0f;
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    uint32_t i = 0;
    for (; i + 128 <= n; i += 128) {
        HVX_Vector v0 = elem_vload(x + i), v1 = elem_vload(x + i + 32);
        HVX_Vector v2 = elem_vload(x + i + 64), v3 = elem_vload(x + i + 96);
        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(v0, v0));
        a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(v1, v1));
        a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(v2, v2));
        a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_Vsf_vmpy_VsfVsf(v3, v3));
    }
    for (; i + 32 <= n; i += 32) {
        HVX_Vector v = elem_vload(x + i);
        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(v, v));
    }
    float ss = (elem_vhsum(a0) + elem_vhsum(a1)) + (elem_vhsum(a2) + elem_vhsum(a3));
    for (; i < n; i++) ss += x[i] * x[i];
    return elem_rsqrt_f32(ss / (float)n + eps);
}
void elem_rmsnorm_apply(const float *x, const float *gamma, float *out,
                        uint32_t n, float inv) {
    HVX_Vector iv = elem_splatf(inv);
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        HVX_Vector o = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(elem_vload(x + i), iv),
                                          elem_vload(gamma + i));
        elem_vstore(out + i, o);
    }
    for (; i < n; i++) out[i] = x[i] * inv * gamma[i];
}
void elem_rmsnorm(const float *x, const float *gamma, float *out,
                  uint32_t n, float eps) {
    float inv = elem_rmsnorm_inv(x, n, eps);
    elem_rmsnorm_apply(x, gamma, out, n, inv);
}

/* M4-3fix C3: fused RMSNorm -> Q8 act-prep (see header contract).
 * Three passes over the inputs (inv/ss, amax, quantize); y[i] is
 * recomputed per pass with the identical association
 * ((x[i]*inv)*gamma[i]) as elem_rmsnorm_apply, so the fused y stream
 * is bit-identical to the unfused two-phase output and the fused qa
 * is bit-identical to quantizing that unfused y with scalar-exact
 * rounding -- the probe verifies both on-device. Passes are scalar
 * for exactness of the reference form; Slice-C may vectorize the
 * amax/quantize chunk loops (register-resident y) under the same
 * guard-band semantics as w2_quant32. */
static int32_t elem_q8_round_halfaway(float q) {
    int32_t nn = (int32_t)q; /* trunc toward zero */
    float frac = q - (float)nn;
    if (frac >= 0.5f) nn += 1;
    else if (frac <= -0.5f) nn -= 1;
    return nn;
}
int32_t elem_rmsnorm_actprep_q8(const float *x, const float *gamma,
                                int8_t *qa, uint32_t n, float eps,
                                elem_rmsnorm_actprep_stats *stats,
                                float *out_y) {
    if (stats) { stats->inv = 0.0f; stats->amax = 0.0f; stats->asc = 0.0f; }
    if (n == 0) return ELEM_ROPE_OK;
    if (!x || !gamma || !qa) return ELEM_ROPE_ERR_BAD_ARG;
    float inv = elem_rmsnorm_inv(x, n, eps);
    uint32_t amax_bits = 0;
    for (uint32_t i = 0; i < n; i++) {
        float y = x[i] * inv * gamma[i];
        uint32_t ab = elem_fbits(y) & 0x7fffffffu;
        if (ab > amax_bits) amax_bits = ab;
    }
    float amax = elem_frd32(amax_bits);
    float asc = (amax > 0.0f) ? amax / 127.0f : 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float y = x[i] * inv * gamma[i];
        if (out_y) out_y[i] = y;
        if (asc > 0.0f) {
            int32_t q = elem_q8_round_halfaway(y / asc);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            qa[i] = (int8_t)q;
        } else {
            qa[i] = 0;
        }
    }
    if (stats) { stats->inv = inv; stats->amax = amax; stats->asc = asc; }
    return ELEM_ROPE_OK;
}

/* ---------- W4: RoPE ---------- */
void elem_rope_apply_table(float *v, uint32_t n_head, uint32_t head_dim,
                           const float *cos_tab, const float *sin_tab) {
    uint32_t half = head_dim / 2;
    if (half == 0) return;
    for (uint32_t h = 0; h < n_head; h++) {
        float *vh = v + (size_t)h * head_dim;
        uint32_t i = 0;
        for (; i + 32 <= half; i += 32) {
            HVX_Vector a = elem_vload(vh + i), b = elem_vload(vh + i + half);
            HVX_Vector c = elem_vload(cos_tab + i), s = elem_vload(sin_tab + i);
            elem_vstore(vh + i, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a, c),
                                                    Q6_Vsf_vmpy_VsfVsf(b, s)));
            elem_vstore(vh + i + half, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a, s),
                                                          Q6_Vsf_vmpy_VsfVsf(b, c)));
        }
        for (; i < half; i++) {
            float a = vh[i], b = vh[i + half];
            vh[i] = a * cos_tab[i] - b * sin_tab[i];
            vh[i + half] = a * sin_tab[i] + b * cos_tab[i];
        }
    }
}

/* f32 sincos: float range reduction + quadrant + Taylor on [-pi/4,pi/4]
 * (E5 ssincos). Reduction error grows with |ang| -- see header warning. */
static void elem_ssincos(float ang, float *sn, float *cs) {
    const float inv2pi = 0.1591549431f, pi = 3.1415926536f, halfpi = 1.5707963268f;
    float kd = ang * inv2pi;
    int k = (int)kd;
    float kf = kd - (float)k;
    if (kf > 0.5f) k += 1; else if (kf < -0.5f) k -= 1;
    float r = ang - (float)k * (2.0f * pi);
    float kd2 = r * (2.0f / pi);
    int q = (int)kd2;
    float qf = kd2 - (float)q;
    if (qf > 0.5f) q += 1; else if (qf < -0.5f) q -= 1;
    float u = r - (float)q * halfpi;
    float u2 = u * u;
    float sinu = u * (1.0f + u2 * (-0.16666667f + u2 * (0.008333333f + u2 * (-0.0001984127f))));
    float cosu = 1.0f + u2 * (-0.5f + u2 * (0.041666668f + u2 * (-0.0013888889f + u2 * 0.000024801588f)));
    int quad = q & 3;
    if (quad == 0) { *sn = sinu; *cs = cosu; }
    else if (quad == 1) { *sn = cosu; *cs = -sinu; }
    else if (quad == 2) { *sn = -sinu; *cs = -cosu; }
    else { *sn = -cosu; *cs = sinu; }
}
int32_t elem_rope_apply_selftrig_f32(float *v, uint32_t n_head, uint32_t head_dim,
                                     const float *freq, uint32_t pos) {
    /* C1 runtime guard FIRST: never read/write v, never compute trig
     * for an out-of-range position (silent degradation was the
     * pre-fix behavior). Caller falls back to the host-table path. */
    if (pos > ELEM_ROPE_SELFTRIG_POS_MAX) return ELEM_ROPE_ERR_POS_LIMIT;
    if (!v || !freq) return ELEM_ROPE_ERR_BAD_ARG;
    uint32_t half = head_dim / 2;
    if (half == 0 || half > 1024) return ELEM_ROPE_ERR_BAD_DIM; /* stack-table bound (8KB); use table path */
    float ctab[1024] __attribute__((aligned(128)));
    float stab[1024] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < half; i++) {
        float s, c;
        elem_ssincos((float)pos * freq[i], &s, &c);
        ctab[i] = c; stab[i] = s;
    }
    elem_rope_apply_table(v, n_head, head_dim, ctab, stab);
    return ELEM_ROPE_OK;
}

/* ---------- W5: SwiGLU ---------- */
void elem_swiglu(const float *gate, const float *up, float *out, uint32_t n) {
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        HVX_Vector gv = elem_vload(gate + i), uv = elem_vload(up + i);
        HVX_Vector silu = Q6_Vsf_vmpy_VsfVsf(gv, elem_sigmoid_hvx(gv));
        elem_vstore(out + i, Q6_Vsf_vmpy_VsfVsf(silu, uv));
    }
    for (; i < n; i++) out[i] = (gate[i] * elem_sigmoid_f32(gate[i])) * up[i];
}

/* ---------- W6: residual ---------- */
void elem_residual_add(const float *a, const float *b, float *out, uint32_t n) {
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32)
        elem_vstore(out + i, Q6_Vsf_vadd_VsfVsf(elem_vload(a + i), elem_vload(b + i)));
    for (; i < n; i++) out[i] = a[i] + b[i];
}
void elem_residual_add_inplace(float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32)
        elem_vstore(a + i, Q6_Vsf_vadd_VsfVsf(elem_vload(a + i), elem_vload(b + i)));
    for (; i < n; i++) a[i] = a[i] + b[i];
}

/* ---------- W6: fused GEMV epilogues (M4-3fix C2) ---------- */
void elem_epilogue_resid_add_fused(const float *vacc, const float *resid,
                                   float *out, uint32_t n) {
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32)
        elem_vstore(out + i, elem_epilogue_add_resid_vacc(elem_vload(vacc + i), resid + i));
    for (; i < n; i++) out[i] = vacc[i] + resid[i];
}
void elem_epilogue_resid_scaled_fused(const float *resid, const float *vacc,
                                      float scale, float *out, uint32_t n) {
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32)
        elem_vstore(out + i, elem_epilogue_resid_plus_scaled(resid + i, elem_vload(vacc + i), scale));
    for (; i < n; i++) out[i] = resid[i] + vacc[i] * scale;
}
