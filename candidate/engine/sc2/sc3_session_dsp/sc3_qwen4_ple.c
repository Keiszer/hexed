/* See sc3_qwen4_ple.h. DSP-only. */
#include "sc3_qwen4_ple.h"
#include "elem_hvx.h"
#include <string.h>

#define SF(q)      Q6_Vsf_equals_Vqf32(q)
#define MUL(a, b)  SF(Q6_Vqf32_vmpy_VsfVsf(a, b))
#define ADDS(a, b) SF(Q6_Vqf32_vadd_VsfVsf(a, b))
#define NV 64u /* vectors per stream */

static inline HVX_Vector splat_sf(float f) { int32_t b; memcpy(&b, &f, 4); return Q6_V_vsplat_R(b); }
static inline int bad_f32(float x) { uint32_t u; memcpy(&u, &x, 4); return (u & 0x7F800000u) == 0x7F800000u; }
static inline float hsum(HVX_Vector v) {
    float t[32] __attribute__((aligned(128)));
    for (int s = 64; s >= 4; s >>= 1) v = ADDS(v, Q6_V_vror_VR(v, s));
    *(HVX_Vector *)t = v;
    return t[0];
}
int sc3_ple_step(const struct sc3_ple_job *j) {
    const HVX_Vector *val = (const HVX_Vector *)j->val;
    float gate[4], norm[4];
    HVX_Vector a = Q6_V_vzero();
    for (uint32_t i = 0; i < NV; i++) a = ADDS(a, MUL(val[i], val[i]));
    const float vv = hsum(a);
    if (bad_f32(vv)) return -55;
    for (uint32_t s = 0; s < 4u; s++) {
        const HVX_Vector *k = (const HVX_Vector *)j->key + s * NV, *q = (const HVX_Vector *)j->res + s * NV;
        const HVX_Vector *nk = (const HVX_Vector *)j->nk + s * NV, *nq = (const HVX_Vector *)j->nq + s * NV;
        HVX_Vector kk = Q6_V_vzero(), qq = kk, kq = kk;
        for (uint32_t i = 0; i < NV; i++) {
            kk = ADDS(kk, MUL(k[i], k[i]));
            qq = ADDS(qq, MUL(q[i], q[i]));
            kq = ADDS(kq, MUL(MUL(k[i], nk[i]), MUL(q[i], nq[i])));
        }
        const float ks = hsum(kk), qs = hsum(qq), d0 = hsum(kq);
        if (bad_f32(ks) || bad_f32(qs) || bad_f32(d0)) return -55;
        const float d = d0 / (__builtin_sqrtf(ks / 2048.0f + j->eps) * __builtin_sqrtf(qs / 2048.0f + j->eps) * 45.254833995939045f);
        const float mag = __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(d), 1e-6f));
        gate[s] = elem_sigmoid_f32(d > 0.0f ? mag : d < 0.0f ? -mag : 0.0f);
        norm[s] = gate[s] / __builtin_sqrtf(gate[s] * gate[s] * (vv / 2048.0f) + j->eps);
        if (bad_f32(gate[s]) || bad_f32(norm[s])) return -55;
    }
    HVX_Vector *h0 = (HVX_Vector *)j->hist + j->slot * 4u * NV;
    const HVX_Vector *h1 = (const HVX_Vector *)j->hist + (j->slot + 3u) % 9u * 4u * NV, *h2 = (const HVX_Vector *)j->hist + (j->slot + 6u) % 9u * 4u * NV;
    const HVX_Vector *w = (const HVX_Vector *)j->conv, *nc = (const HVX_Vector *)j->nc;
    HVX_Vector *res = (HVX_Vector *)j->res;
    for (uint32_t s = 0, i = 0; s < 4u; s++) {
        const HVX_Vector g = splat_sf(gate[s]), n = splat_sf(norm[s]);
        for (uint32_t e = 0; e < NV; e++, i++) {
            const HVX_Vector x = MUL(MUL(val[e], n), nc[i]);
            HVX_Vector y = ADDS(ADDS(MUL(w[i], h0[i]), MUL(w[i + 4u * NV], h1[i])), ADDS(MUL(w[i + 8u * NV], h2[i]), MUL(w[i + 12u * NV], x)));
            y = MUL(y, elem_sigmoid_hvx(y));
            res[i] = ADDS(res[i], ADDS(MUL(val[e], g), y));
            h0[i] = x;
        }
    }
    return 0;
}
#ifdef SC3_TWO_TOK
/* The loops of sc3_ple_step for one stream; a change there needs the same change here (sim-test/ple-two compares them). */
static int ple2_gate(const struct sc3_ple_job *j, uint32_t s, float *gate, float *norm) {
    const HVX_Vector *val = (const HVX_Vector *)j->val;
    HVX_Vector a = Q6_V_vzero();
    for (uint32_t i = 0; i < NV; i++) a = ADDS(a, MUL(val[i], val[i]));
    const float vv = hsum(a);
    if (bad_f32(vv)) return -55;
    const HVX_Vector *k = (const HVX_Vector *)j->key + s * NV, *q = (const HVX_Vector *)j->res + s * NV;
    const HVX_Vector *nk = (const HVX_Vector *)j->nk + s * NV, *nq = (const HVX_Vector *)j->nq + s * NV;
    HVX_Vector kk = Q6_V_vzero(), qq = kk, kq = kk;
    for (uint32_t i = 0; i < NV; i++) {
        kk = ADDS(kk, MUL(k[i], k[i]));
        qq = ADDS(qq, MUL(q[i], q[i]));
        kq = ADDS(kq, MUL(MUL(k[i], nk[i]), MUL(q[i], nq[i])));
    }
    const float ks = hsum(kk), qs = hsum(qq), d0 = hsum(kq);
    if (bad_f32(ks) || bad_f32(qs) || bad_f32(d0)) return -55;
    const float d = d0 / (__builtin_sqrtf(ks / 2048.0f + j->eps) * __builtin_sqrtf(qs / 2048.0f + j->eps) * 45.254833995939045f);
    const float mag = __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(d), 1e-6f));
    *gate = elem_sigmoid_f32(d > 0.0f ? mag : d < 0.0f ? -mag : 0.0f);
    *norm = *gate / __builtin_sqrtf(*gate * *gate * (vv / 2048.0f) + j->eps);
    return bad_f32(*gate) || bad_f32(*norm) ? -55 : 0;
}
static void ple2_apply(const struct sc3_ple_job *j, uint32_t s, float gate, float norm) {
    const HVX_Vector *val = (const HVX_Vector *)j->val, g = splat_sf(gate), n = splat_sf(norm);
    HVX_Vector *h0 = (HVX_Vector *)j->hist + j->slot * 4u * NV, *res = (HVX_Vector *)j->res;
    const HVX_Vector *h1 = (const HVX_Vector *)j->hist + (j->slot + 3u) % 9u * 4u * NV, *h2 = (const HVX_Vector *)j->hist + (j->slot + 6u) % 9u * 4u * NV;
    const HVX_Vector *w = (const HVX_Vector *)j->conv, *nc = (const HVX_Vector *)j->nc;
    for (uint32_t e = 0, i = s * NV; e < NV; e++, i++) {
        const HVX_Vector x = MUL(MUL(val[e], n), nc[i]);
        HVX_Vector y = ADDS(ADDS(MUL(w[i], h0[i]), MUL(w[i + 4u * NV], h1[i])), ADDS(MUL(w[i + 8u * NV], h2[i]), MUL(w[i + 12u * NV], x)));
        y = MUL(y, elem_sigmoid_hvx(y));
        res[i] = ADDS(res[i], ADDS(MUL(val[e], g), y));
        h0[i] = x;
    }
}
void sc3_ple2_share(struct sc3_ple2 *p, uint32_t tid) {
    const struct sc3_ple_job *j = &p->j[tid >> 2 & 1u]; const uint32_t s = tid & 3u;
    if (p->phase == 0u) p->rc[tid] = ple2_gate(j, s, &p->gate[tid], &p->norm[tid]);
    else ple2_apply(j, s, p->gate[tid], p->norm[tid]);
}
#endif
