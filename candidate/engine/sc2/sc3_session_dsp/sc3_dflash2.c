/* See sc3_dflash2.h. */
#include <string.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "sc3_pp_hvx.h"
#include "sc3_dflash2.h"
#ifndef TILE
#define TILE 2048u
#endif
#include "sc3_pp_hmx.h"
#include "sc3_pp_int.h"
#define V(p) (*(HVX_Vector *)(p))
/* ---- places in fast memory ---- */
#define O_RING 0x000000u  /* 64 blocks of the stream: block s at s % 64 */
#define O_PAR  0x400000u  /* two sections: s at s % 2 */
#define O_KEY  0x4C0000u  /* [2][1 + 64 groups][4]: the block's own places first */
#define O_VAL  0x5C4000u  /* [2][4][kt] */
#define O_UG   0x4C0000u  /* results of up and gate, inputs of down: when the attention is done */
#define O_DIN  0x580000u
#define O_AOUT 0x4C0000u  /* at the end: results of A, 64 blocks of 8 KB */
#define O_XS   0x560000u  /* rows staged for the output matrix, 7 of 128 KB */
#define O_Z16  0x6D0000u  /* inputs of q, k, v: rows M .. M + n - 1 are the context's and stay from layer to layer; at the end the short numbers */
#define O_IN   0x6F0000u
#define O_OUT  0x710000u
#define O_SC   0x730000u  /* [2][2][kt] scores, then weights */
#define O_QT   0x7B2000u  /* [2][2][4] */
#define O_KVO  0x7BA000u  /* results of k and v; [2][2][4] sums of values */
#define O_FCIN 0x730000u  /* at the start only */
#define O_Z    0x7C2000u  /* [8][2048] halves */
#define O_DYN  0x7CA000u  /* [8][512] halves */
#define O_TMP  0x7CC000u  /* 12 KB a thread */
#define O_X    0x7E1000u  /* [8][2048] floats: the residual */
#define O_SCL  0x7F1000u
#define SLOTS  64u
#define SBUF   49152u     /* a strip of the output matrix, 4 a thread, over the ring */
#ifndef SC3_DF2_RUN /* layers that run; tests take 1 (it must be odd: buffers of the sections) */
#define SC3_DF2_RUN SC3_DF2_NL
#endif
#define TURN(s) ((s) == 6u ? SC3_DF2_RUN + 1u : (s)) /* sections in the order of use */
enum { KF_FC, KF_NORM, KF_Z, KF_O, KF_NORM2, KF_GLU, KF_D, KF_END };
INL uint32_t get(struct sc3_df2_ctr *c) { return atomic_load_explicit(&c->v, memory_order_acquire); }
INL void put(struct sc3_df2_ctr *c, uint32_t v) { asm volatile("syncht" ::: "memory"); atomic_store_explicit(&c->v, v, memory_order_release); }
enum { TAG_BLK, TAG_PAR, TAG_KV, TAG_STORE }; /* what a transfer brings; the block, section or layer behind it */
#define TAG(k, v) ((uint32_t)(k) << 28 | (v))
#ifndef SC3_DF2_LANDED /* tests have their own transfers */
#define SC3_DF2_LANDED(r) (gg_dmpoll(), ((volatile dma_descriptor_2d *)&(r)->desc[(r)->pop_idx])->done)
#endif
void sc3_df2_copy(__fp16 *y, const __fp16 *x) { HVX_Vector *d = (HVX_Vector *)y; const HVX_Vector *s = (const HVX_Vector *)x; l2f(x + 2048, 128u, 128u, 32u); for (uint32_t i = 0; i < 32u; i++) d[i] = s[i]; }

/* ---- numbers of one row ---- */
INL float *x_of(const struct sc3_df2 *o, uint32_t t) { return (float *)(o->vtcm + O_X) + t * 2048u; }
INL HVX_Vector *z_of(const struct sc3_df2 *o, uint32_t t) { return (HVX_Vector *)(o->vtcm + O_Z) + t * 32u; }
INL HVX_Vector *dyn_of(const struct sc3_df2 *o, uint32_t t) { return (HVX_Vector *)(o->vtcm + O_DYN) + t * 8u; }
INL HVX_Vector *tmp_of(const struct sc3_df2 *o, uint32_t tid) { return (HVX_Vector *)(o->vtcm + O_TMP) + tid * 96u; }
INL const uint8_t *sec(const struct sc3_df2 *o, uint32_t s) { return o->vtcm + O_PAR + (s & 1u) * SC3_DF2_PAR_B; }
INL const HVX_Vector *scales(const struct sc3_df2 *o, uint32_t m) { return (const HVX_Vector *)(sec(o, sc3_df2_sec(m)) + o->f->m[m].scale); }
INL const struct sc3_df2_floats *fl_of(const struct sc3_df2 *o, uint32_t l) { return (const struct sc3_df2_floats *)sec(o, 1u + l); }
/* 64 np results of row r in order, as halves; np pairs of tiles from tile on */
INL HVX_Vector two(const uint8_t *tile, uint32_t r, uint32_t p) { const HVX_Vector *a = (const HVX_Vector *)(tile + (size_t)p * 2u * TILE) + r; return Q6_Vh_vpacke_VwVw(a[16], a[0]); }
INL void results(const uint8_t *tile, uint32_t r, const HVX_Vector *s, uint32_t kf, uint32_t np, HVX_Vector *y) { const HVX_Vector f = Q6_Vh_vsplat_R(kf); for (uint32_t p = 0; p < np; p++) y[p] = real(two(tile, r, p), both(two_strips(s + 2u * p), f)); }
/* a row of nv vectors of halves as 16-bit inputs; its factor to kf. -55 if a number is not finite */
INL int inputs(uint8_t *act, uint32_t r, const HVX_Vector *x, uint32_t nv, uint16_t *kf) {
    HVX_Vector top, sq; int_norm(x, 1u, nv, &top, &sq); if ((Q6_R_vextract_VR(top, 0) & 0xFFFF) >= 0x7C00) return -55;
    const HVX_Vector k = power(top, sq), f = two_to(k), da = CV(turn_a[0]), db = CV(turn_b[0]); *kf = (uint16_t)Q6_R_vextract_VR(back(k), 0); HVX_Vector *t = (HVX_Vector *)act + r;
    #pragma clang loop unroll_count(2)
    for (uint32_t c = 0; c < nv; c++, t += 32) { const HVX_Vector w = Q6_V_vrdelta_VV(Q6_V_vdelta_VV(to16(x[c], f), da), db); t[0] = w; t[16] = Q6_V_vror_VR(w, 64); }
    return 0;
}
/* 1 / sqrt(mean of squares + 1e-6) of 64 floats' vectors, everywhere */
INL HVX_Vector over_rms(HVX_Vector sum, float n) { return rsqrt(ADD(MUL(sum, fl(1.0f / n)), fl(1e-6f))); }
INL HVX_Vector all(HVX_Vector q) { HVX_Vector a = SF(q); for (int z = 64; z >= 4; z >>= 1) a = ADD(a, Q6_V_vror_VR(a, z)); return a; }
/* z = x / rms(x) * g in halves, 2,048 numbers; x may be in halves, too */
static void norm_row(const float *x, const float *g, HVX_Vector *z) {
    const HVX_Vector *v = (const HVX_Vector *)x, *w = (const HVX_Vector *)g; HVX_Vector a = Q6_V_vzero(), b = a, c = a, d = a;
    for (uint32_t i = 0; i < 64u; i += 4u) { a = QADD(a, Q6_Vqf32_vmpy_VsfVsf(v[i], v[i])); b = QADD(b, Q6_Vqf32_vmpy_VsfVsf(v[i + 1u], v[i + 1u])); c = QADD(c, Q6_Vqf32_vmpy_VsfVsf(v[i + 2u], v[i + 2u])); d = QADD(d, Q6_Vqf32_vmpy_VsfVsf(v[i + 3u], v[i + 3u])); }
    const HVX_Vector f = over_rms(all(QADD(QADD(a, b), QADD(c, d))), 2048.0f);
    for (uint32_t i = 0; i < 32u; i++) z[i] = pack(MUL(MUL(v[2u * i], w[2u * i]), f), MUL(MUL(v[2u * i + 1u], w[2u * i + 1u]), f));
}
/* the four numbers from i on in v, each 16 times */
INL HVX_Vector by16(const HVX_Vector *v, uint32_t i) { HVX_Vector c = Q6_V_vror_VR(v[i / 64u], i % 64u * 2u); for (int n = 0; n < 4; n++) c = Q6_V_lo_W(Q6_W_vshuff_VVR(c, c, -2)); return c; }
/* vector j (64 numbers) of the two-tap convolution: (dyn + base) times this token's numbers, and times those of the token before it, if there is one. side: 0 before, 1 after */
INL HVX_VectorPair conv64(const HVX_Vector *dyn, const float *base, uint32_t side, uint32_t j, HVX_Vector now, HVX_Vector prev, uint32_t has) {
    const HVX_Vector *d = dyn + side * 4u, *b = (const HVX_Vector *)(base + side * 4096u) + 2u * j; const HVX_VectorPair c = wide(by16(d, 4u * j)), x = wide(now);
    HVX_Vector lo = Q6_Vqf32_vmpy_VsfVsf(ADD(Q6_V_lo_W(c), b[0]), Q6_V_lo_W(x)), hi = Q6_Vqf32_vmpy_VsfVsf(ADD(Q6_V_hi_W(c), b[1]), Q6_V_hi_W(x));
    if (has) { const HVX_VectorPair e = wide(by16(d + 2, 4u * j)), y = wide(prev); lo = QADD(lo, Q6_Vqf32_vmpy_VsfVsf(ADD(Q6_V_lo_W(e), b[64]), Q6_V_lo_W(y))); hi = QADD(hi, Q6_Vqf32_vmpy_VsfVsf(ADD(Q6_V_hi_W(e), b[65]), Q6_V_hi_W(y))); }
    return Q6_W_vcombine_VV(hi, lo); /* qf32 */
}
/* the convolution in front of a step: from z of rows t and t - 1 to inputs at act */
static int conv_in(struct sc3_df2 *o, uint32_t t, const float *base, uint8_t *act, uint16_t *kf, HVX_Vector *tmp) {
    const HVX_Vector *z = z_of(o, t), *d = dyn_of(o, t);
    for (uint32_t j = 0; j < 32u; j++) { const HVX_VectorPair s = conv64(d, base, 0u, j, z[j], t ? z[(int)j - 32] : Q6_V_vzero(), t != 0u); tmp[j] = pack(SF(Q6_V_lo_W(s)), SF(Q6_V_hi_W(s))); }
    return inputs(act, t, tmp, 32u, kf);
}
/* the convolution behind a step, added to the residual: matrix m's results of rows t and t - 1 lie at O_OUT */
static void conv_add(struct sc3_df2 *o, uint32_t t, const float *base, uint32_t m, const uint16_t *kf) {
    const uint8_t *out = o->vtcm + O_OUT; const HVX_Vector *s = scales(o, m), *d = dyn_of(o, t), f = Q6_Vh_vsplat_R(kf[t]), g = Q6_Vh_vsplat_R(t ? kf[t - 1u] : 0); HVX_Vector *x = (HVX_Vector *)x_of(o, t);
    for (uint32_t j = 0; j < 32u; j++) { const HVX_Vector sd = two_strips(s + 2u * j); const HVX_VectorPair y = conv64(d, base, 1u, j, real(two(out, t, j), both(sd, f)), t ? real(two(out, t - 1u, j), both(sd, g)) : Q6_V_vzero(), t != 0u);
        x[2u * j] = SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(y), x[2u * j])); x[2u * j + 1u] = SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(y), x[2u * j + 1u])); }
}
/* a head's 128 numbers (two vectors of halves): / rms * g, then turned by the position's angles */
INL void head_row(const HVX_Vector *h, const float *g, const float *cs, HVX_Vector *y) {
    const HVX_Vector *w = (const HVX_Vector *)g, *c = (const HVX_Vector *)cs, *s = c + 2; const HVX_VectorPair a = HMUL(h[0], h[0]), b = HMUL(h[1], h[1]);
    const HVX_Vector f = over_rms(all(QADD(QADD(Q6_V_lo_W(a), Q6_V_hi_W(a)), QADD(Q6_V_lo_W(b), Q6_V_hi_W(b)))), 128.0f); const HVX_VectorPair p = wide(h[0]), q = wide(h[1]); HVX_Vector lo[2], hi[2];
    for (uint32_t i = 0; i < 2u; i++) { const HVX_Vector u = MUL(MUL(i ? Q6_V_hi_W(p) : Q6_V_lo_W(p), w[i]), f), v = MUL(MUL(i ? Q6_V_hi_W(q) : Q6_V_lo_W(q), w[2u + i]), f);
        lo[i] = SF(QSUB(Q6_Vqf32_vmpy_VsfVsf(u, c[i]), Q6_Vqf32_vmpy_VsfVsf(v, s[i]))); hi[i] = SF(QADD(Q6_Vqf32_vmpy_VsfVsf(u, s[i]), Q6_Vqf32_vmpy_VsfVsf(v, c[i]))); }
    y[0] = pack(lo[0], lo[1]); y[1] = pack(hi[0], hi[1]);
}
/* e^(c x) for c x <= 0, x in qf32 already times log2 e */
INL HVX_Vector two_pow(HVX_Vector q) {
    const HVX_Vector z = ADD(Q6_Vsf_vfmax_VsfVsf(SF(q), fl(-40.0f)), fl(128.0f)), e = Q6_Vw_equals_Vsf(z), f = Q6_Vqf32_vsub_VsfVsf(z, Q6_Vsf_equals_Vw(e));
    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(QMUL(f, QF(fl(0.013534167781472206f))), fl(0.052011460065841675f));
    p = Q6_Vqf32_vadd_Vqf32Vsf(QMUL(p, f), fl(0.2414427548646927f)); p = Q6_Vqf32_vadd_Vqf32Vsf(QMUL(p, f), fl(0.6930038332939148f)); p = Q6_Vqf32_vadd_Vqf32Vsf(QMUL(p, f), fl(1.0000026226043701f));
    return Q6_Vw_vadd_VwVw(SF(p), Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(e, Q6_V_vsplat_R(128)), 23));
}

/* ---- phases ---- */
#define OWN(r) ((r) % SC3_DF2_HVX == tid)
#define TRY(e) do { const int rc_ = (e); if (rc_) return rc_; } while (0)
static int p_init(struct sc3_df2 *o, uint32_t tid) {
    if (tid == 0u) { V(o->vtcm + O_SCL) = Q6_V_vsplat_R(0x3C00); V(o->vtcm + O_SCL + 128u) = Q6_V_vzero(); }
    for (uint32_t t = 0; t < o->M; t++) if (OWN(t)) { const HVX_Vector *e = (const HVX_Vector *)(o->emb + (t ? 2048u : 0u)); HVX_Vector *x = (HVX_Vector *)x_of(o, t); l2f(e, 128u, 128u, 64u); for (uint32_t i = 0; i < 64u; i++) x[i] = e[i]; }
    for (uint32_t i = 0; i < o->n; i++) if (OWN(o->M + i)) { const __fp16 *x = o->taps + (size_t)((o->base + o->pos - o->n + i) % 2048u) * 10240u; l2f(x, 128u, 128u, 160u); TRY(inputs(o->vtcm + O_FCIN, o->M + i, (const HVX_Vector *)x, 160u, &o->kf[KF_FC][o->M + i])); }
    return 0;
}
/* the block before is finished; this layer's first norm */
static int p_norm(struct sc3_df2 *o, uint32_t l, uint32_t tid) {
    HVX_Vector *tmp = tmp_of(o, tid);
    if (tid == 0u && o->M) for (uint32_t kh = 0; kh < 2u; kh++) for (uint32_t d = 0; d < 4u; d++) { HVX_Vector *v = (HVX_Vector *)(o->vtcm + O_VAL + (kh * 4u + d) * o->kt * TILE); for (uint32_t i = 0; i < 16u; i++) v[i] = Q6_V_vzero(); } /* rows without a token: weight 0, but it must be 0 times a number */
    for (uint32_t t = 0; t < o->M; t++) if (OWN(t)) {
        if (l) conv_add(o, t, &fl_of(o, l - 1u)->mb[0][0][0], SC3_DF2_M(l - 1u, SC3_DF2_DOWN), o->kf[KF_D]);
        norm_row(x_of(o, t), fl_of(o, l)->in, z_of(o, t)); TRY(inputs(o->vtcm + O_IN, t, z_of(o, t), 32u, &o->kf[KF_NORM][t])); }
    if (l == 0u) for (uint32_t r = o->M; r < o->M + o->n; r++) if (OWN(r)) { /* the context's hidden values. Only their direction matters: 2^-6 keeps them inside half precision */
        results(o->vtcm + O_OUT, r, scales(o, SC3_DF2_FC), o->kf[KF_FC][r] - (6u << 10), 32u, tmp); HVX_Vector *x = tmp + 32; for (uint32_t i = 0; i < 32u; i++) { const HVX_VectorPair w = wide(tmp[i]); x[2u * i] = Q6_V_lo_W(w); x[2u * i + 1u] = Q6_V_hi_W(w); }
        norm_row((const float *)x, (const float *)sec(o, 0u), tmp); TRY(inputs(o->vtcm + O_Z16, r, tmp, 32u, &o->kf[KF_Z][r])); }
    return 0;
}
static int p_conv(struct sc3_df2 *o, uint32_t l, uint32_t tid, uint32_t mlp) {
    const uint32_t m = SC3_DF2_M(l, mlp ? SC3_DF2_MP : SC3_DF2_AP); const struct sc3_df2_floats *f = fl_of(o, l);
    for (uint32_t t = 0; t < o->M; t++) if (OWN(t)) { results(o->vtcm + O_OUT, t, scales(o, m), o->kf[mlp ? KF_NORM2 : KF_NORM][t], 8u, dyn_of(o, t));
        TRY(conv_in(o, t, mlp ? &f->mb[0][0][0] : &f->ab[0][0][0], o->vtcm + (mlp ? O_IN : O_Z16), &o->kf[mlp ? KF_GLU : KF_Z][t], tmp_of(o, tid))); }
    return 0;
}
/* queries, keys and values: norms, positions, and their places. A key is a column of its group's 4 tiles, a value a row of 4 tiles */
static int p_heads(struct sc3_df2 *o, uint32_t l, uint32_t tid) {
    HVX_Vector *q = tmp_of(o, tid), y[4]; uint32_t w[64] __attribute__((aligned(128))); const struct sc3_df2_floats *f = fl_of(o, l); const HVX_VectorPred odd = Q6_Q_vand_VR(Q6_V_vsplat_R(0xFFFF0000), -1);
    for (uint32_t r = 0; r < o->M + o->n; r++) if (OWN(r)) {
        const float *cs = o->cs + (r < o->M ? o->n + r : r - o->M) * 128u; const uint32_t slot = (o->pos - o->n + r - o->M) % 2048u, c = r < o->M ? r : slot % 32u; uint32_t g = 0u; /* place c of group g */
        if (r >= o->M) { while (o->gl[g] != slot / 32u) g++; g++; }
        if (r < o->M) { results(o->vtcm + O_OUT, r, scales(o, SC3_DF2_M(l, SC3_DF2_Q)), o->kf[KF_Z][r], 32u, q);
            for (uint32_t h = 0; h < 16u; h += 2u) { head_row(q + 2u * h, f->qn, cs, y); head_row(q + 2u * h + 2u, f->qn, cs, y + 2); const uint32_t row = r * 8u + h % 8u; HVX_Vector *t = (HVX_Vector *)(o->vtcm + O_QT + ((h / 8u) * o->mt + row / 32u) * 4u * TILE) + row % 32u / 2u;
                for (uint32_t i = 0; i < 2u; i++) { const HVX_VectorPair p = Q6_W_vshuff_VVR(y[2u + i], y[i], -2); t[32u * i] = Q6_V_lo_W(p); t[32u * i + 16u] = Q6_V_hi_W(p); } } }
        const uint8_t *kvo = o->vtcm + O_KVO; results(kvo, r, scales(o, SC3_DF2_M(l, SC3_DF2_K)), o->kf[KF_Z][r], 4u, q); results(kvo + 8u * TILE, r, scales(o, SC3_DF2_M(l, SC3_DF2_V)), o->kf[KF_Z][r], 4u, q + 4);
        for (uint32_t kh = 0; kh < 2u; kh++) {
            head_row(q + 2u * kh, f->kn, cs, (HVX_Vector *)w); uint8_t *k = o->vtcm + O_KEY + (kh * o->kt + g) * 4u * TILE + c * 4u; for (uint32_t i = 0; i < 64u; i++) *(volatile uint32_t *)(k + i * 128u) = w[i]; /* two inputs a word */
            for (uint32_t i = 0; i < 2u; i++) { const HVX_VectorPair p = Q6_W_vshuff_VVR(q[4u + 2u * kh + i], q[4u + 2u * kh + i], -2); for (uint32_t d = 0; d < 2u; d++) { HVX_Vector *v = (HVX_Vector *)(o->vtcm + O_VAL + ((kh * 4u + 2u * i + d) * o->kt + g) * TILE) + c / 2u; const HVX_Vector a = d ? Q6_V_hi_W(p) : Q6_V_lo_W(p);
                if (c & 1u) Q6_vmem_QRIV(odd, v, a); else Q6_vmem_QnRIV(odd, v, a); } } /* another thread may write the other row of the vector */
        } }
    return 0;
}
/* rows 2 q and 2 q + 1 of one key head: scores to weights */
static void soft_pair(struct sc3_df2 *o, uint32_t kh, uint32_t q) {
    const uint32_t t = q / 4u, row = 2u * q, kt = o->kt; HVX_Vector *s = (HVX_Vector *)(o->vtcm + O_SC + (kh * o->mt + row / 32u) * kt * TILE) + row % 32u / 2u, top = Q6_Vh_vsplat_R(0xFBFF); const HVX_Vector none = top, z = Q6_V_vzero();
    HVX_VectorPred ok[2]; uint32_t part[2] = { 0u, kt }; /* the block's own places, and the one group with invalid ones, if any */
    ok[0] = Q6_Q_vsetq2_R(4u * (t + 1u)); ok[1] = ok[0];
    for (uint32_t g = 1; g < kt; g++) if (o->lim[g][0] < 32u || o->lim[g][1] < 32u) { part[1] = g; ok[1] = Q6_Q_vsetq2_R(4u * o->lim[g][0]); if (o->lim[g][1] < 32u) ok[1] = Q6_Q_and_QQn(ok[1], Q6_Q_and_QQn(Q6_Q_vsetq2_R(4u * (o->lim[g][1] + 1u)), Q6_Q_vsetq_R(4u * o->lim[g][1])) /* vsetq2 of 0 would be all */); }
    for (uint32_t g = 0; g < kt; g++) { HVX_Vector v = s[(size_t)g * 16u]; if (g == part[0]) v = Q6_V_vmux_QVV(ok[0], v, none); else if (g == part[1]) v = Q6_V_vmux_QVV(ok[1], v, none); top = Q6_Vhf_vmax_VhfVhf(top, v); }
    for (int r = 64; r >= 4; r >>= 1) top = Q6_Vhf_vmax_VhfVhf(top, Q6_V_vror_VR(top, r)); /* words: both rows */
    HVX_Vector a = z, b = z; const HVX_Vector c = Q6_Vhf_vcvt_VsfVsf(fl(0.12751743074602467f), fl(0.12751743074602467f)); /* log2(e) / sqrt(128) */
    for (uint32_t g = 0; g < kt; g++) { const HVX_VectorPair p = HMUL(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(s[(size_t)g * 16u], top)), c); HVX_Vector x = two_pow(Q6_V_lo_W(p)), y = two_pow(Q6_V_hi_W(p));
        if (g == part[0] || g == part[1]) { const HVX_VectorPred k = ok[g != 0u]; x = Q6_V_vmux_QVV(k, x, z); y = Q6_V_vmux_QVV(k, y, z); }
        a = Q6_Vqf32_vadd_Vqf32Vsf(a, x); b = Q6_Vqf32_vadd_Vqf32Vsf(b, y); s[(size_t)g * 16u] = Q6_Vhf_vcvt_VsfVsf(x, y); }
    const HVX_Vector n = Q6_Vhf_vcvt_VsfVsf(fl(1.0f / vsum(SF(a))), fl(1.0f / vsum(SF(b))));
    for (uint32_t g = 0; g < kt; g++) s[(size_t)g * 16u] = FMULH(s[(size_t)g * 16u], n);
}
static int p_soft(struct sc3_df2 *o, dma_ring *r, uint32_t l, uint32_t tid) {
    if (tid == 1u) for (uint32_t i = 0; i < o->ntg; i++) for (uint32_t kh = 0; kh < 2u; kh++) { /* the groups with new keys and values go back to memory */
        const uint32_t g = o->tg[i], at = o->gl[g]; const uint64_t to = o->kv + l * SC3_DF2_KV_LAYER;
        if (!gg_push2d(r, (dma_addr_t)(to + kh * 524288ull + at * 8192ull), (dma_addr_t)(uintptr_t)(o->vtcm + O_KEY + (kh * o->kt + g + 1u) * 4u * TILE), 2048u, 2048u, 2048u, 4u)) return -41;
        o->th[tid].tag[o->th[tid].in++ & 255u] = TAG(TAG_STORE, 0u); o->th[tid].store++;
        if (!gg_push2d(r, (dma_addr_t)(to + 1048576ull + kh * 524288ull + at * 2048ull), (dma_addr_t)(uintptr_t)(o->vtcm + O_VAL + (kh * 4u * o->kt + g + 1u) * TILE), 2048u, o->kt * TILE, 131072u, 4u)) return -41;
        o->th[tid].tag[o->th[tid].in++ & 255u] = TAG(TAG_STORE, 0u); o->th[tid].store++; }
    for (uint32_t p = tid; p < 8u * o->M; p += SC3_DF2_HVX) soft_pair(o, p / (4u * o->M), p % (4u * o->M));
    return 0;
}
static int p_sums(struct sc3_df2 *o, uint32_t tid) {
    HVX_Vector *y = tmp_of(o, tid);
    for (uint32_t t = 0; t < o->M; t++) if (OWN(t)) {
        for (uint32_t h = 0; h < 16u; h += 2u) { const uint32_t row = t * 8u + h % 8u; const HVX_Vector *s = (const HVX_Vector *)(o->vtcm + O_KVO + ((h / 8u) * o->mt + row / 32u) * 4u * TILE) + row % 32u / 2u; for (uint32_t i = 0; i < 2u; i++) { const HVX_VectorPair w = Q6_W_vdeal_VVR(s[32u * i + 16u], s[32u * i], -2); y[2u * h + i] = Q6_V_lo_W(w); y[2u * h + 2u + i] = Q6_V_hi_W(w); } }
        TRY(inputs(o->vtcm + O_IN, t, y, 32u, &o->kf[KF_O][t])); }
    return 0;
}
static int p_norm2(struct sc3_df2 *o, uint32_t l, uint32_t tid) {
    for (uint32_t t = 0; t < o->M; t++) if (OWN(t)) { conv_add(o, t, &fl_of(o, l)->ab[0][0][0], SC3_DF2_M(l, SC3_DF2_O), o->kf[KF_O]); norm_row(x_of(o, t), fl_of(o, l)->post, z_of(o, t)); TRY(inputs(o->vtcm + O_IN, t, z_of(o, t), 32u, &o->kf[KF_NORM2][t])); }
    return 0;
}
static int p_glu(struct sc3_df2 *o, uint32_t l, uint32_t tid) { /* up x silu(gate) */
    const uint8_t *u = o->vtcm + O_UG, *g = u + 192u * TILE; const HVX_Vector *su = scales(o, SC3_DF2_M(l, SC3_DF2_UP)), *sg = scales(o, SC3_DF2_M(l, SC3_DF2_GATE)); HVX_Vector *y = tmp_of(o, tid);
    for (uint32_t t = 0; t < o->M; t++) if (OWN(t)) { const HVX_Vector f = Q6_Vh_vsplat_R(o->kf[KF_GLU][t]);
        for (uint32_t p = 0; p < 96u; p++) { const HVX_Vector a = real(two(u, t, p), both(two_strips(su + 2u * p), f)), b = real(two(g, t, p), both(two_strips(sg + 2u * p), f)); const HVX_VectorPair n = HMUL(a, b), w = Q6_Wsf_vcvt_Vhf(b); y[p] = Q6_Vhf_vcvt_VsfVsf(over_gate(SF(Q6_V_lo_W(n)), Q6_V_lo_W(w)), over_gate(SF(Q6_V_hi_W(n)), Q6_V_hi_W(w))); }
        TRY(inputs(o->vtcm + O_DIN, t, y, 96u, &o->kf[KF_D][t])); }
    return 0;
}
/* the last norm: of the masks only */
static int p_last(struct sc3_df2 *o, uint32_t tid) {
    const uint32_t l = SC3_DF2_RUN - 1u;
    for (uint32_t t = 1; t < o->M; t++) if (OWN(t)) { conv_add(o, t, &fl_of(o, l)->mb[0][0][0], SC3_DF2_M(l, SC3_DF2_DOWN), o->kf[KF_D]); HVX_Vector *z = z_of(o, t), *x = (HVX_Vector *)x_of(o, t); norm_row(x_of(o, t), (const float *)sec(o, 6u), z);
        for (uint32_t i = 0; i < 32u; i++) { const HVX_VectorPair w = wide(z[i]); x[2u * i] = Q6_V_lo_W(w); x[2u * i + 1u] = Q6_V_hi_W(w); } TRY(inputs(o->vtcm + O_IN, t, z, 32u, &o->kf[KF_END][t])); }
    return 0;
}
static int p_short(struct sc3_df2 *o, uint32_t tid) {
    HVX_Vector *y = tmp_of(o, tid); const uint32_t np = o->f->rank / 64u; uint16_t kf;
    for (uint32_t t = 1; t < o->M; t++) if (OWN(t)) {
        results(o->vtcm + O_KVO, t, scales(o, SC3_DF2_SEL), o->kf[KF_END][t], 4u, y); HVX_Vector *g = (HVX_Vector *)(o->gate + t * SC3_DF2_RANK); for (uint32_t i = 0; i < 4u; i++) { const HVX_VectorPair w = wide(y[i]); g[2u * i] = Q6_V_lo_W(w); g[2u * i + 1u] = Q6_V_hi_W(w); }
        results(o->vtcm + O_OUT, t, scales(o, SC3_DF2_P), o->kf[KF_END][t], np, y); TRY(inputs(o->vtcm + O_Z16, t, y, np, &kf));
        TRY(sc3_qk_act(o->head_mode, x_of(o, t), o->vtcm + O_XS + (t - 1u) * 131072u, 0u, 8u)); }
    return 0;
}
/* ---- the best of the rough scores ---- */
INL uint32_t rank_of(uint32_t h) { return h & 0x8000u ? 0xFFFFu - h : h | 0x8000u; } /* halves in order as numbers from 0 to 65,535, and back */
INL uint32_t half_of(uint32_t v) { return v & 0x8000u ? v & 0x7FFFu : 0xFFFFu - v; }
static void largest(uint32_t *a, uint32_t n, uint32_t k) { /* the k largest to the front */
    int lo = 0, hi = (int)n - 1; const int last = (int)k - 1;
    while (lo < hi) { const uint32_t p = a[(lo + hi) / 2]; int i = lo, j = hi; while (i <= j) { while (a[i] > p) i++; while (a[j] < p) j--; if (i <= j) { const uint32_t x = a[i]; a[i++] = a[j]; a[j--] = x; } } if (last <= j) hi = j; else if (last >= i) lo = i; else return; }
}
static void thin(struct sc3_df2 *o, uint32_t t, uint32_t *to) { /* row t's list back to its best, whose worst is the limit from now on. to: only their numbers, there */
    uint32_t k[SC3_DF2_CAP], id[SC3_DF2_CAND]; const uint32_t n = o->nc[t]; for (uint32_t i = 0; i < n; i++) k[i] = (uint32_t)o->cv[t][i] << 16 | i;
    largest(k, n, SC3_DF2_CAND); uint32_t low = 0xFFFFu; for (uint32_t i = 0; i < SC3_DF2_CAND; i++) { id[i] = o->ci[t][k[i] & 0xFFFFu]; if (k[i] >> 16 < low) low = k[i] >> 16; }
    if (to) { memcpy(to, id, sizeof id); return; }
    for (uint32_t i = 0; i < SC3_DF2_CAND; i++) { o->cv[t][i] = (uint16_t)(k[i] >> 16); o->ci[t][i] = id[i]; } o->nc[t] = SC3_DF2_CAND; o->thr[t] = low;
}
/* thread t - 1 looks through row t: one block of the short matrix, 128 tokens at rank 512. 2: all done */
static int select_step(struct sc3_df2 *o, uint32_t tid) {
    const uint32_t b = get(&o->anext[tid]), t = tid + 1u; if (b >= o->nb) return 2; if (get(&o->adone) <= b) return 0;
    const uint32_t gr = sc3_df2_group(o->f), per = (gr - 1u) << sc3_df2_four(o->f, SC3_DF2_A), first = o->nseq - o->f->m[SC3_DF2_A].nblk, nt = o->f->m[SC3_DF2_A].R / 64u; const HVX_Vector *s = (const HVX_Vector *)(o->vtcm + O_RING + (first + b / per * gr) % SLOTS * SC3_DF2_BLK + SC3_DF2_BLK / 2u) + b % per * o->sb; const uint8_t *out = o->vtcm + O_AOUT + b % SLOTS * 8192u;
    HVX_Vector v[2], m[2] = { Q6_V_vzero(), Q6_V_vzero() }; const HVX_Vector lim = Q6_Vh_vsplat_R(half_of(o->thr[t])); /* one or two times 64 tokens */
    for (uint32_t p = 0; p < o->pb && b * o->pb + p < nt; p++) { v[p] = real(two(out, t, p), two_strips(s + 2u * p)); m[p] = Q6_V_vand_QR(Q6_Q_vcmp_gt_VhfVhf(v[p], lim), -1); }
    HVX_Vector any = Q6_V_vor_VV(m[0], m[1]); for (int r = 64; r >= 4; r >>= 1) any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, r));
    if (Q6_R_vextract_VR(any, 0)) { uint16_t h[128] __attribute__((aligned(128))); uint64_t w[16] __attribute__((aligned(128))); V(h) = v[0]; V(h + 64) = v[1]; V(w) = Q6_Vb_vpacke_VhVh(m[1], m[0]); /* a byte a token */
        for (uint32_t q = 0; q < 16u; q++) for (uint64_t x = w[q]; x;) { const uint32_t i = (uint32_t)__builtin_ctzll(x) >> 3, c = rank_of(h[8u * q + i]); x &= ~(0xFFull << 8u * i); if (c <= o->thr[t]) continue; const uint32_t at = o->nc[t]++; o->cv[t][at] = (uint16_t)c; o->ci[t][at] = b * o->pb * 64u + 8u * q + i; if (at + 1u == SC3_DF2_CAP) thin(o, t, NULL); } }
    put(&o->anext[tid], b + 1u); return 1;
}
static void p_strips(struct sc3_df2 *o) { /* which strips of the output matrix, and for which rows */
    uint32_t n = 0; if (o->at) memset(o->at, 0xFF, o->f->vocab / 32u * 2u);
    for (uint32_t t = 1; t < o->M; t++) for (uint32_t q = 0; q < SC3_DF2_CAND; q++) { const uint32_t s = o->best[t][q] / 32u; if (o->at && o->at[s] != 0xFFFFu) { o->item[o->at[s]].rows |= (uint8_t)(1u << t); continue; }
        if (o->at) o->at[s] = (uint16_t)n; else { uint32_t i = 0; while (i < n && o->item[i].strip != s) i++; if (i < n) { o->item[i].rows |= (uint8_t)(1u << t); continue; } } o->item[n].strip = (uint16_t)s; o->item[n++].rows = (uint8_t)(1u << t); }
    o->nitem = n;
}
INL void top_add(struct sc3_df2_top *b, float v, uint32_t id) { uint32_t i = b->n < SC3_DF2_TOPK ? b->n++ : SC3_DF2_TOPK - 1u; while (i && b->v[i - 1u] < v) { b->v[i] = b->v[i - 1u]; b->id[i] = b->id[i - 1u]; i--; } b->v[i] = v; b->id[i] = id; }
static int p_exact(struct sc3_df2 *o, dma_ring *r, uint32_t tid) { /* the queue is empty: every transfer of the stream has landed */
    const uint32_t bytes = 64u * sc3_qk_tile_bytes(o->head_mode); uint8_t *buf = o->vtcm + O_RING + tid * 4u * SBUF; uint32_t in = tid; HVX_Vector y[2]; for (uint32_t t = 1; t < o->M; t++) o->top[tid][t].n = 0u;
    for (uint32_t k = 0; k < 4u && in < o->nitem; k++, in += SC3_DF2_HVX) if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(buf + k * SBUF), (dma_addr_t)(o->head + (uint64_t)o->item[in].strip * bytes), bytes / 64u, bytes / 64u, bytes / 64u, 64u)) return -41;
    for (uint32_t i = tid, k = 0; i < o->nitem; i += SC3_DF2_HVX, k = (k + 1u) & 3u) {
        if (gg_pop_timeout(r, 2000000ull) <= 0) return -41;
        const uint8_t *a[2]; uint32_t rows = o->item[i].rows, t[2], n; HVX_Vector *out[2] = { y, y + 1 }; const uint8_t *w = buf + k * SBUF;
        while (rows) { for (n = 0; n < 2u && rows; n++) { t[n] = (uint32_t)Q6_R_ct0_R((int)rows); rows &= rows - 1u; a[n] = o->vtcm + O_XS + (t[n] - 1u) * 131072u; }
            if (n == 2u && sc3_qk_two_ok(o->head_mode)) sc3_qk_strips2(o->head_mode, w, a, 2048u, 1u, out); else for (uint32_t q = 0; q < n; q++) sc3_qk_strips(o->head_mode, w, a[q], 2048u, 1u, out[q]);
            for (uint32_t q = 0; q < n; q++) { float v[32] __attribute__((aligned(128))); V(v) = y[q]; struct sc3_df2_top *b = &o->top[tid][t[q]]; for (uint32_t j = 0; j < 32u; j++) if (b->n < SC3_DF2_TOPK || v[j] > b->v[SC3_DF2_TOPK - 1u]) top_add(b, v[j], o->item[i].strip * 32u + j); } }
        if (in < o->nitem) { if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(buf + k * SBUF), (dma_addr_t)(o->head + (uint64_t)o->item[in].strip * bytes), bytes / 64u, bytes / 64u, bytes / 64u, 64u)) return -41; in += SC3_DF2_HVX; }
    }
    return 0;
}
static void p_out(struct sc3_df2 *o, uint32_t tid) {
    for (uint32_t t = 1; t < o->M; t++) if (t - 1u == tid) { struct sc3_df2_top b; b.n = 0u; for (uint32_t i = 0; i < SC3_DF2_HVX; i++) { const struct sc3_df2_top *a = &o->top[i][t]; for (uint32_t j = 0; j < a->n; j++) if (b.n < SC3_DF2_TOPK || a->v[j] > b.v[SC3_DF2_TOPK - 1u]) top_add(&b, a->v[j], a->id[j]); }
        memcpy(o->ids + t * SC3_DF2_TOPK, b.id, sizeof b.id); memcpy(o->score + t * SC3_DF2_TOPK, b.v, sizeof b.v); }
}

/* ---- the stream ---- */
static uint32_t blk_of(const struct sc3_df2 *o, uint32_t s) { for (uint32_t i = 0; i < o->nrg; i++) { if (s < o->rg[i][1]) return o->rg[i][0] + s; s -= o->rg[i][1]; } return 0u; }
static uint32_t seq_of(const struct sc3_df2 *o, uint32_t blk) { uint32_t s = 0; for (uint32_t i = 0; i < o->nrg; i++) { if (blk - o->rg[i][0] < o->rg[i][1]) return s + blk - o->rg[i][0]; s += o->rg[i][1]; } return 0u; }
static void sent(struct sc3_df2 *o, uint32_t tid, uint32_t tag) { o->th[tid].tag[o->th[tid].in++ & 255u] = tag; }
/* what has arrived; then everything that has room */
static int pump(struct sc3_df2 *o, dma_ring *r, uint32_t tid) {
    uint32_t moved = 0; const struct sc3_df2_file *f = o->f;
    while (r->pop_idx != r->push_idx && SC3_DF2_LANDED(r)) { if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; const uint32_t t = o->th[tid].tag[o->th[tid].out++ & 255u], v = t & 0xFFFFFFFu; moved = 1u;
        switch (t >> 28) { case TAG_BLK: atomic_store_explicit(&o->landed[v % SLOTS].v, v + 1u, memory_order_release); break; case TAG_PAR: atomic_fetch_add_explicit(&o->par_in[v].v, 1u, memory_order_release); break; case TAG_KV: atomic_fetch_add_explicit(&o->kv_in[v].v, 1u, memory_order_release); break; default: o->th[tid].store--; } }
    while (o->th[tid].par < (o->M ? 7u : 6u) && TURN(o->th[tid].par) <= get(&o->secs) + 1u) { const uint32_t s = o->th[tid].par, b = (f->sec_b[s] / SC3_DF2_HVX + 128u) & ~127u, at = tid * b, n = at >= f->sec_b[s] ? 0u : le(b, f->sec_b[s] - at);
        if (n) { if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(sec(o, s) + at), (dma_addr_t)(o->w + f->sec[s] + at), 128u, 128u, 128u, n / 128u)) return 0; sent(o, tid, TAG(TAG_PAR, s)); } else atomic_fetch_add_explicit(&o->par_in[s].v, 1u, memory_order_release);
        o->th[tid].par = s == SC3_DF2_RUN ? 6u : s + 1u; }
    while (o->th[tid].kv < SC3_DF2_RUN * o->pieces && o->th[tid].kv / o->pieces < get(&o->kvgo)) { const uint32_t l = o->th[tid].kv / o->pieces, p = o->th[tid].kv % o->pieces; if (p % SC3_DF2_HVX != tid) { o->th[tid].kv++; continue; }
        const uint64_t from = o->kv + l * SC3_DF2_KV_LAYER; int ok;
        if (p < 2u * o->nk) { const uint32_t kh = p / o->nk, g = p % o->nk * o->ku, n = le(o->ku, o->ng - g); ok = gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vtcm + O_KEY + (kh * o->kt + g + 1u) * 4u * TILE), (dma_addr_t)(from + kh * 524288ull + o->gl[g] * 8192ull), 2048u, 2048u, 2048u, 4u * n); }
        else { const uint32_t q = p - 2u * o->nk, hd = q / o->nv, g = q % o->nv * o->vu, n = le(o->vu, o->ng - g); ok = gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vtcm + O_VAL + (hd * o->kt + g + 1u) * TILE), (dma_addr_t)(from + 1048576ull + hd * 131072ull + o->gl[g] * 2048ull), 2048u, 2048u, 2048u, n); }
        if (!ok) return 0; sent(o, tid, TAG(TAG_KV, l)); o->th[tid].kv++; moved = 1u; }
    while (o->th[tid].blk < o->nseq && o->th[tid].blk < get(&o->freed) + SLOTS) { const uint32_t s = o->th[tid].blk;
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vtcm + O_RING + s % SLOTS * SC3_DF2_BLK), (dma_addr_t)(o->w + f->stream + (uint64_t)blk_of(o, s) * SC3_DF2_BLK), 1024u, 1024u, 1024u, 64u)) return 0; sent(o, tid, TAG(TAG_BLK, s)); o->th[tid].blk += SC3_DF2_HVX; moved = 1u; }
    return (int)moved;
}
/* ---- the matrix unit ---- */
INL int here(struct sc3_df2 *o, uint32_t s) { return get(&o->landed[s % SLOTS]) == s + 1u; }
#ifndef SC3_PPM_SOFT_HMX
/* two tiles of results from one row of input tiles; the weights in pieces of 64 KB (32 tiles), or one shorter piece; four: 4 bits a weight, pieces half as large */
static void df2_pair(uint8_t *out, const uint8_t *act, uint8_t *const *w, uint32_t loops, uint32_t range, const uint8_t *bank, uint32_t four) {
    asm volatile("mxclracc" ::: "memory");
    BANKS(asm volatile("bias = mxmem2(%0)" :: "r"(bank) : "memory"); asm volatile("bias = mxmem2(%0)" :: "r"((uint32_t)(uintptr_t)(bank + 256u) | 2u) : "memory");)
    if (four) for (uint32_t l = 0; l < loops; l++, act += 65536u) asm volatile("{ activation.ub = mxmem(%0, %1):deep:cm\n weight.n = mxmem(%2, %3):deep }" :: "r"(act), "r"(range - 1u), "r"(w[l]), "r"(range / 2u - 1u) : "memory");
    else for (uint32_t l = 0; l < loops; l++, act += 65536u) asm volatile("{ activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %1):deep }" :: "r"(act), "r"(range - 1u), "r"(w[l]) : "memory");
    BANK(bank, 0u); asm volatile("cvt.uh = acc(%0):2x1" :: "r"(1u << 15) : "memory"); asm volatile("mxmem(%0, %1) = cvt" :: "r"(out), "r"(0u) : "memory");
    BANK(bank + 256u, 2u); asm volatile("cvt.uh = acc(%0):2x1" :: "r"(1u << 15 | 2u << 12) : "memory"); asm volatile("mxmem(%0, %1) = cvt" :: "r"(out + TILE), "r"(0u) : "memory");
}
#else
void df2_pair(uint8_t *out, const uint8_t *act, uint8_t *const *w, uint32_t loops, uint32_t range, const uint8_t *bank, uint32_t four);
#endif
/* matrix m, pair by pair as its weights arrive: 1 when done. th[7].mat counts the pairs */
static int mul(struct sc3_df2 *o, uint32_t m, uint32_t act, uint32_t out) {
    const struct sc3_df2_mat *q = &o->f->m[m]; const uint32_t loops = q->K / 1024u, four = sc3_df2_four(o->f, m), bl = loops >> four /* blocks a pair */, np = q->R / 64u, s0 = seq_of(o, q->blk); uint32_t *p = &o->th[7].mat; const uint8_t *bank = sec(o, sc3_df2_sec(m)) + q->bank; uint32_t done = 0;
    for (; *p < np; ++*p, done++) { uint8_t *w[10]; const uint32_t s = s0 + *p * bl; for (uint32_t l = 0; l < loops; l++) { const uint32_t x = s + (l >> four); if (!here(o, x)) { if (done) put(&o->freed, s); return 0; } w[l] = o->vtcm + O_RING + x % SLOTS * SC3_DF2_BLK + (l & four) * (SC3_DF2_BLK / 2u); }
        df2_pair(o->vtcm + out + *p * 2u * TILE, o->vtcm + act, w, loops, SC3_DF2_BLK, bank + *p * 512u, four);
        if (done == 7u) { put(&o->freed, s + bl); done = 0; } }
    put(&o->freed, s0 + np * bl); *p = 0u; return 1;
}
static int mul_short(struct sc3_df2 *o) { /* A, block by block (with 4 bits half a block at a time, so that a step has as many results); the threads take the results while it runs */
    const uint32_t first = o->nseq - o->f->m[SC3_DF2_A].nblk, four = sc3_df2_four(o->f, SC3_DF2_A), gr = sc3_df2_group(o->f), per = (gr - 1u) << four, kt = o->f->rank / 32u, nt = o->f->m[SC3_DF2_A].R / 64u; uint32_t *b = &o->th[7].mat, low = ~0u, k = 0;
    for (uint32_t t = 0; t < SC3_DF2_HVX; t++) low = le(low, get(&o->anext[t])); /* all blocks before low are looked through; a group's place is free when its last one is */
    const uint32_t fr = first + low / per * gr; if (fr > get(&o->freed) && fr <= o->nseq) put(&o->freed, fr);
    for (; *b < o->nb && k < 4u; ++*b, k++) { const uint32_t g = first + *b / per * gr, s = g + 1u + (*b % per >> four); if (!here(o, g) || !here(o, s) || *b >= low + SLOTS) break;
        for (uint32_t p = 0; p < o->pb && *b * o->pb + p < nt; p++) { uint8_t *w = o->vtcm + O_RING + s % SLOTS * SC3_DF2_BLK + (*b % per & four) * (SC3_DF2_BLK / 2u) + p * (kt * TILE >> four); df2_pair(o->vtcm + O_AOUT + *b % SLOTS * 8192u + p * 2u * TILE, o->vtcm + O_Z16, &w, 1u, kt * TILE, o->vtcm + O_RING + g % SLOTS * SC3_DF2_BLK + (*b % per * o->pb + p) * 512u, four); } }
    if (k) put(&o->adone, *b);
    if (*b == o->nb && low >= o->nb) { *b = 0u; put(&o->freed, o->nseq); return 1; }
    return k ? 2 : 0;
}
static int hmx_phase(struct sc3_df2 *o, uint32_t k, uint32_t l) { /* 1 done, 0 weights are missing, 2 go on */
    static const struct { uint8_t k, m; uint32_t act, out; } T[] = { { SC3_DF2P_NORM, SC3_DF2_AP, O_IN, O_OUT }, { SC3_DF2P_CONV, SC3_DF2_Q, O_Z16, O_OUT }, { SC3_DF2P_CONV, SC3_DF2_K, O_Z16, O_KVO }, { SC3_DF2P_CONV, SC3_DF2_V, O_Z16, O_KVO + 8u * TILE }, { SC3_DF2P_SUMS, SC3_DF2_O, O_IN, O_OUT },
        { SC3_DF2P_NORM2, SC3_DF2_MP, O_IN, O_OUT }, { SC3_DF2P_CONV2, SC3_DF2_UP, O_IN, O_UG }, { SC3_DF2P_CONV2, SC3_DF2_GATE, O_IN, O_UG + 192u * TILE }, { SC3_DF2P_GLU, SC3_DF2_DOWN, O_DIN, O_OUT } };
    uint32_t *sub = &o->th[7].sub, i = 0; uint8_t *v = o->vtcm;
    if (k == SC3_DF2P_INIT) return o->n ? mul(o, SC3_DF2_FC, O_FCIN, O_OUT) : 1;
    if (k == SC3_DF2P_SHORT) return mul_short(o);
    if (k == SC3_DF2P_LAST) { if (*sub == 0u) { if (!mul(o, SC3_DF2_SEL, O_IN, O_KVO)) return 0; *sub = 1u; } if (!mul(o, SC3_DF2_P, O_IN, O_OUT)) return 0; *sub = 0u; return 1; }
    if (k > SC3_DF2P_LAST) return 1;
    if (k == SC3_DF2P_HEADS && o->M) for (uint32_t h = 0; h < 2u; h++) hmx_mul(v + O_SC + h * o->mt * o->kt * TILE, v + O_QT + h * o->mt * 4u * TILE, v + O_KEY + h * o->kt * 4u * TILE, v + O_SCL, o->mt, o->kt, 4u);
    if (k == SC3_DF2P_SOFT && o->M) for (uint32_t h = 0; h < 2u; h++) hmx_mul(v + O_KVO + h * o->mt * 4u * TILE, v + O_SC + h * o->mt * o->kt * TILE, v + O_VAL + h * 4u * o->kt * TILE, v + O_SCL, o->mt, 4u, o->kt);
    for (uint32_t j = 0; j < sizeof T / sizeof T[0]; j++) if (T[j].k == k && (o->M || T[j].m == SC3_DF2_K || T[j].m == SC3_DF2_V)) { if (i++ < *sub) continue; if (!mul(o, SC3_DF2_M(l, T[j].m), T[j].act, T[j].out)) return 0; ++*sub; }
    *sub = 0u; return 1;
}
/* ---- the list of phases ---- */
int sc3_df2_file_ok(const struct sc3_df2_file *f, uint64_t bytes) {
    struct sc3_df2_file g; memset(&g, 0, sizeof g); g.magic = SC3_DF2_MAGIC; g.version = SC3_DF2_VERSION; g.four[0] = f->four[0]; g.four[1] = f->four[1]; if (f->four[1] >> (SC3_DF2_NM - 32u)) return 0;
    return f->magic == SC3_DF2_MAGIC && f->version == SC3_DF2_VERSION && f->bytes == bytes && sc3_df2_layout(&g, f->vocab, f->rank) && !memcmp(f, &g, sizeof g);
}
int sc3_df2_reset(struct sc3_df2 *o) {
    if (o->M == 1u || o->M > SC3_DF2_MAX_M || o->n + o->M > SC3_DF2_ROWS || !(o->n + o->M) || o->n > o->pos || o->vtcm_size < SC3_DF2_VTCM) return -77;
    if (((uintptr_t)o->vtcm | (uintptr_t)o->taps | (uintptr_t)o->cs | (uintptr_t)o->emb | (uintptr_t)o->gate | (uintptr_t)o->w | (uintptr_t)o->kv | (uintptr_t)o->head) & 127u) return -77;
    if (o->M && (sc3_qk_act_bytes(o->head_mode, 2048u) == 0u || sc3_qk_act_bytes(o->head_mode, 2048u) > 131072u || !sc3_qk_tile_bytes(o->head_mode) || 64u * sc3_qk_tile_bytes(o->head_mode) > SBUF)) return -77;
    /* places: the block sees the 2,048 positions up to its last known one; the ring's slot of position pos - 2,048 is still there and does not count */
    o->mt = (o->M * 8u + 31u) / 32u; o->ntg = 0u;
    for (uint32_t i = 0; i < o->n; i++) { const uint32_t g = (o->pos - o->n + i) % 2048u / 32u; if (!o->ntg || o->tg[o->ntg - 1u] != g) o->tg[o->ntg++] = g; }
    if (o->M) { o->ng = o->pos >= 2048u ? 64u : (o->pos + 31u) / 32u; for (uint32_t g = 0; g < o->ng; g++) o->gl[g] = g; o->ku = 8u; o->vu = 32u; } /* tg stays: groups lie in order */
    else { o->ng = o->ntg; for (uint32_t i = 0; i < o->ntg; i++) { o->gl[i] = o->tg[i]; o->tg[i] = i; } o->ku = o->vu = 1u; }
    o->kt = o->ng + 1u; o->nk = (o->ng + o->ku - 1u) / o->ku; o->nv = (o->ng + o->vu - 1u) / o->vu; o->pieces = 2u * o->nk + 8u * o->nv; if (!o->pieces) o->pieces = 1u;
    for (uint32_t g = 0; g <= 64u; g++) o->lim[g][0] = o->lim[g][1] = 32u;
    if (o->pos >= 2048u) o->lim[1u + o->pos % 2048u / 32u][1] = o->pos % 32u; else if (o->pos % 32u) o->lim[o->ng][0] = o->pos % 32u;
    /* the stream */
    const struct sc3_df2_mat *m = o->f->m; o->nrg = 0u; o->nseq = 0u;
    if (o->M) { const uint32_t a = o->n ? 0u : m[1].blk, e = m[SC3_DF2_SEL].blk; o->rg[0][0] = a; o->rg[0][1] = (SC3_DF2_RUN < SC3_DF2_NL ? m[SC3_DF2_M(SC3_DF2_RUN, 0u)].blk : e) - a; o->rg[1][0] = e; o->rg[1][1] = o->f->nblk - e; o->nrg = 2u; }
    else { o->rg[o->nrg][0] = 0u; o->rg[o->nrg++][1] = m[SC3_DF2_FC].nblk; for (uint32_t l = 0; l < SC3_DF2_RUN; l++) { o->rg[o->nrg][0] = m[SC3_DF2_M(l, SC3_DF2_K)].blk; o->rg[o->nrg++][1] = m[SC3_DF2_M(l, SC3_DF2_K)].nblk + m[SC3_DF2_M(l, SC3_DF2_V)].nblk; } }
    for (uint32_t i = 0; i < o->nrg; i++) o->nseq += o->rg[i][1];
    { const uint32_t kt = o->f->rank / 32u; o->pb = 32u / kt; o->sb = 2u * o->pb; o->nb = (m[SC3_DF2_A].R / 64u + o->pb - 1u) / o->pb; }
    o->nph = 0u;
#define PH(k, l) do { o->ph[o->nph][0] = (uint8_t)(k); o->ph[o->nph++][1] = (uint8_t)(l); } while (0)
    PH(SC3_DF2P_INIT, 0); for (uint32_t l = 0; l < SC3_DF2_RUN; l++) for (uint32_t k = SC3_DF2P_NORM; k <= (o->M ? SC3_DF2P_GLU : SC3_DF2P_SUMS); k++) PH(k, l);
    if (o->M) for (uint32_t k = SC3_DF2P_LAST; k < SC3_DF2P_N; k++) PH(k, SC3_DF2_RUN - 1u);
    memset(o->th, 0, sizeof o->th); atomic_store(&o->err, 0); atomic_store(&o->hmx.v, 0u); atomic_store(&o->freed.v, 0u); atomic_store(&o->adone.v, 0u); atomic_store(&o->kvgo.v, o->ng ? 1u : 0u);
    atomic_store(&o->secs.v, o->n ? 0u : 1u); for (uint32_t t = 0; t < SC3_DF2_HVX; t++) { atomic_store(&o->prog[t].v, 0u); atomic_store(&o->anext[t].v, t + 1u < o->M ? 0u : ~0u); /* rows without a thread, threads without a row */ o->th[t].blk = t; o->th[t].par = o->n ? 0u : 1u; if (!o->ng) o->th[t].kv = SC3_DF2_NL; }
    for (uint32_t i = 0; i < SLOTS; i++) atomic_store(&o->landed[i].v, 0u); for (uint32_t i = 0; i < SC3_DF2_NSEC; i++) atomic_store(&o->par_in[i].v, 0u); for (uint32_t i = 0; i < SC3_DF2_NL; i++) atomic_store(&o->kv_in[i].v, 0u);
    for (uint32_t t = 0; t < SC3_DF2_MAX_M; t++) o->thr[t] = 0x3FFu; /* minus infinity */ memset(o->nc, 0, sizeof o->nc); o->nitem = 0u; return 0;
}
void sc3_df2_fail(struct sc3_df2 *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
/* transfers that a phase needs */
static int ready(struct sc3_df2 *o, uint32_t tid, uint32_t k, uint32_t l) {
    if (k == SC3_DF2P_INIT) return !o->n || get(&o->par_in[0]) == SC3_DF2_HVX;
    if (k == SC3_DF2P_NORM) return get(&o->par_in[1u + l]) == SC3_DF2_HVX;
    if (k == SC3_DF2P_LAST) return get(&o->par_in[6]) == SC3_DF2_HVX;
    if (k == SC3_DF2P_HEADS) return !o->ng || get(&o->kv_in[l]) == o->pieces;
    if (k == SC3_DF2P_SUMS) return !o->th[tid].store; /* the new keys and values are in memory; their place is needed soon */
    return 1;
}
static int vec_phase(struct sc3_df2 *o, dma_ring *r, uint32_t tid, uint32_t k, uint32_t l) { /* 1 done */
    int rc = 0;
    switch (k) {
    case SC3_DF2P_INIT: rc = p_init(o, tid); break; case SC3_DF2P_NORM: rc = p_norm(o, l, tid); break; case SC3_DF2P_CONV: rc = p_conv(o, l, tid, 0u); break; case SC3_DF2P_HEADS: rc = p_heads(o, l, tid); break;
    case SC3_DF2P_SOFT: rc = p_soft(o, r, l, tid); break; case SC3_DF2P_SUMS: rc = p_sums(o, tid); break; case SC3_DF2P_NORM2: rc = p_norm2(o, l, tid); break; case SC3_DF2P_CONV2: rc = p_conv(o, l, tid, 1u); break; case SC3_DF2P_GLU: rc = p_glu(o, l, tid); break;
    case SC3_DF2P_LAST: rc = p_last(o, tid); break; case SC3_DF2P_SHORT: rc = p_short(o, tid); break; case SC3_DF2P_MERGE: if (tid + 1u < o->M) thin(o, tid + 1u, o->best[tid + 1u]); break; case SC3_DF2P_STRIPS: if (tid == 0u) p_strips(o); break; case SC3_DF2P_EXACT: rc = p_exact(o, r, tid); break; case SC3_DF2P_OUT: p_out(o, tid); break;
    default: { const int q = select_step(o, tid); return q == 2 ? 1 : q == 1 ? 2 : 0; } }
    return rc ? rc : 1;
}
int sc3_df2_poll(struct sc3_df2 *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    const uint32_t s = o->th[tid].s, k = s < o->nph ? o->ph[s][0] : SC3_DF2P_N, l = s < o->nph ? o->ph[s][1] : 0u;
    if (tid == SC3_DF2_HVX) {
        if (s == o->nph) return 2; for (uint32_t t = 0; t < SC3_DF2_HVX; t++) if (get(&o->prog[t]) <= s) return 0;
        rc = hmx_phase(o, k, l); if (rc != 1) return rc ? 1 : 0;
        if (k == SC3_DF2P_NORM) put(&o->secs, l + 1u); /* sections up to the layer before are done with */
        if (o->ng && k == (o->M ? SC3_DF2P_GLU : SC3_DF2P_SUMS)) put(&o->kvgo, le(l + 2u, SC3_DF2_RUN));
        o->th[tid].s = s + 1u; put(&o->hmx, s + 1u); return 1; }
    const int moved = pump(o, r, tid); if (moved < 0) { sc3_df2_fail(o, moved); return moved; }
    if (s == o->nph) return r->pop_idx == r->push_idx ? 2 : moved; /* nothing stays in the queue */
    if (get(&o->hmx) + (k == SC3_DF2P_SELECT) < s || !ready(o, tid, k, l)) return moved;
    if (k == SC3_DF2P_EXACT && r->pop_idx != r->push_idx) return moved;
    rc = vec_phase(o, r, tid, k, l); if (rc < 0) { sc3_df2_fail(o, rc); return rc; }
    if (rc == 1) { o->th[tid].s = s + 1u; put(&o->prog[tid], s + 1u); }
    return rc ? 1 : moved;
}
