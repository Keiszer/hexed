/* See sc3_pp_norm.h. */
#include <string.h>
#include "sc3_pp_norm.h"
#include "sc3_quasar_kern.h"
#include "sc3_pp_hvx.h"
/* 1 / rms from a sum of squares; 0: not finite */
static float inv_of(float ss, uint32_t W, float eps) { uint32_t b; memcpy(&b, &ss, 4); return (b & 0x7F800000u) == 0x7F800000u ? 0.0f : 1.0f / __builtin_sqrtf(ss / (float)W + eps); }
/* Each loop is a function of its own, as in sc3_pp_hc.c: a loop inlined into a long function has failed on the DSP before (development.md, "Loops the DSP does not always end correctly"). n: vectors of 32 floats, even */
static __attribute__((noinline)) float widen(HVX_Vector *restrict v, const HVX_Vector *restrict y, uint32_t n) {
    HVX_Vector a = Q6_V_vzero(), b = a;
    for (uint32_t i = 0; i < n; i += 2u) { const HVX_VectorPair p = wide(y[i / 2u]); const HVX_Vector l = Q6_V_lo_W(p), h = Q6_V_hi_W(p); v[i] = l; v[i + 1u] = h; a = QADD(a, Q6_Vqf32_vmpy_VsfVsf(l, l)); b = QADD(b, Q6_Vqf32_vmpy_VsfVsf(h, h)); }
    return vsum(SF(QADD(a, b)));
}
static __attribute__((noinline)) float squares(const HVX_Vector *v, uint32_t n) {
    HVX_Vector a = Q6_V_vzero(), b = a; for (uint32_t i = 0; i < n; i += 2u) { a = QADD(a, Q6_Vqf32_vmpy_VsfVsf(v[i], v[i])); b = QADD(b, Q6_Vqf32_vmpy_VsfVsf(v[i + 1u], v[i + 1u])); }
    return vsum(SF(QADD(a, b)));
}
static __attribute__((noinline)) void times_gamma(HVX_Vector *restrict d, const HVX_Vector *v, const HVX_Vector *restrict g, float inv, uint32_t n) { const HVX_Vector c = fl(inv); for (uint32_t i = 0; i < n; i++) d[i] = MUL(MUL(v[i], c), g[i]); }
static __attribute__((noinline)) void plus(HVX_Vector *restrict d, const HVX_Vector *restrict v, uint32_t n) { for (uint32_t i = 0; i < n; i++) d[i] = ADD(d[i], v[i]); }
/* r = (r + v) s; the sum of its squares. Without v only that sum, s unused */
static __attribute__((noinline)) float add_scaled(HVX_Vector *restrict r, const HVX_Vector *restrict v, float s, uint32_t n) {
    HVX_Vector a = Q6_V_vzero(), b = a; const HVX_Vector c = fl(s);
    for (uint32_t i = 0; i < n; i += 2u) { const HVX_Vector p = MUL(ADD(r[i], v[i]), c), q = MUL(ADD(r[i + 1u], v[i + 1u]), c); r[i] = p; r[i + 1u] = q; a = QADD(a, Q6_Vqf32_vmpy_VsfVsf(p, p)); b = QADD(b, Q6_Vqf32_vmpy_VsfVsf(q, q)); }
    return vsum(SF(QADD(a, b)));
}
/* the next step's input in halves; the largest of them, as its bits */
static __attribute__((noinline)) uint32_t narrow(HVX_Vector *restrict x, const HVX_Vector *restrict r, const HVX_Vector *restrict g, float inv, uint32_t n) {
    HVX_Vector top = Q6_V_vzero(); const HVX_Vector mag = Q6_Vh_vsplat_R(0x7FFF), c = fl(inv);
    if (g) for (uint32_t i = 0; i < n; i += 2u) { const HVX_Vector h = pack(MUL(MUL(r[i], c), g[i]), MUL(MUL(r[i + 1u], c), g[i + 1u])); x[i / 2u] = h; top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(h, mag)); }
    else for (uint32_t i = 0; i < n; i += 2u) { const HVX_Vector h = pack(r[i], r[i + 1u]); x[i / 2u] = h; top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(h, mag)); }
    for (int k = 64; k >= 2; k >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, k));
    return (uint32_t)Q6_R_vextract_VR(top, 0) & 0xFFFFu;
}
static int token(const struct sc3_ppn *o, uint32_t t, uint32_t tid) {
    const uint32_t n = o->W / 32u; const size_t at = (size_t)t * o->W; HVX_Vector *const r = (HVX_Vector *)(o->res + at), *const held = o->held ? (HVX_Vector *)(o->held + at) : NULL, *v = (HVX_Vector *)(o->vtcm + tid * SC3_PPN_ROW_B); float ss = -1.0f, c;
    if (o->what & SC3_PPN_KEEP) v = held; /* made where it stays: memcpy() out of VTCM reads 8 bytes at a time, about 50 ns each */
    if (o->what) {
        if (o->y) c = widen(v, (const HVX_Vector *)(o->y + at), n); else c = squares(v = held, n);
        if ((c = inv_of(c, o->W, o->eps_out)) == 0.0f) return -55;
        if (o->g_out) times_gamma(v, v, (const HVX_Vector *)o->g_out, c, n);
        if (o->what & SC3_PPN_MORE) plus(held, v, n);
        if (o->what & SC3_PPN_HELD) plus(v, held, n);
        if (o->what & SC3_PPN_ADD) ss = add_scaled(r, v, o->scale != 0.0f ? o->scale : 1.0f, n);
    }
    if (!o->x && !(o->what & SC3_PPN_ADD)) return 1; /* the residual is as it was */
    if (ss < 0.0f) ss = squares(r, n); /* also when it is not a number: then the next line sees it */
    if ((c = inv_of(ss, o->W, o->eps_in)) == 0.0f) return -55;
    if (!o->x) return 1;
    if (o->x2 && o->M == 1u) sc3_ppn_near(o->g_in2, o->W); /* not sooner: two requests are under way already */
    if (narrow((HVX_Vector *)(o->x + at), r, (const HVX_Vector *)o->g_in, c, n) >= 0x7C00u) return -55; /* the matrix unit does not hand infinities on */
    return o->x2 && narrow((HVX_Vector *)(o->x2 + at), r, (const HVX_Vector *)o->g_in2, c, n) >= 0x7C00u ? -55 : 1;
}
#ifdef SC3_STEPS_MULTI
/* S = mix S + write v for n streams, a vector of every stream at a time */
static __attribute__((noinline)) void mix_three(HVX_Vector *restrict a, HVX_Vector *restrict b, HVX_Vector *restrict c, const HVX_Vector *restrict v, const float *m, uint32_t n) {
    const HVX_Vector w0 = fl(m[3]), w1 = fl(m[4]), w2 = fl(m[5]), m0 = fl(m[6]), m1 = fl(m[7]), m2 = fl(m[8]), m3 = fl(m[9]), m4 = fl(m[10]), m5 = fl(m[11]), m6 = fl(m[12]), m7 = fl(m[13]), m8 = fl(m[14]);
#define QM(x, y) Q6_Vqf32_vmpy_VsfVsf(x, y)
#define ROW3(x, y, z, u) SF(QADD(QADD(QM(p, x), QM(q, y)), QADD(QM(r, z), QM(v[i], u))))
    for (uint32_t i = 0; i < n; i++) { const HVX_Vector p = a[i], q = b[i], r = c[i]; a[i] = ROW3(m0, m1, m2, w0); b[i] = ROW3(m3, m4, m5, w1); c[i] = ROW3(m6, m7, m8, w2); }
#undef ROW3
}
static __attribute__((noinline)) void mix_two(HVX_Vector *restrict a, HVX_Vector *restrict b, const HVX_Vector *restrict v, const float *m, uint32_t n) {
    const HVX_Vector w0 = fl(m[3]), w1 = fl(m[4]), m0 = fl(m[6]), m1 = fl(m[7]), m3 = fl(m[9]), m4 = fl(m[10]);
    for (uint32_t i = 0; i < n; i++) { const HVX_Vector p = a[i], q = b[i]; a[i] = SF(QADD(QADD(QM(p, m0), QM(q, m1)), QM(v[i], w0))); b[i] = SF(QADD(QADD(QM(p, m3), QM(q, m4)), QM(v[i], w1))); }
}
/* d = sum of rd[j] S_j; the sum of its squares. c NULL: two streams */
static __attribute__((noinline)) float read_streams(HVX_Vector *d, const HVX_Vector *a, const HVX_Vector *b, const HVX_Vector *c, const float *rd, uint32_t n) {
    HVX_Vector s = Q6_V_vzero(); const HVX_Vector r0 = fl(rd[0]), r1 = fl(rd[1]), r2 = fl(c ? rd[2] : 0.0f); if (!c) c = b;
    for (uint32_t i = 0; i < n; i++) { const HVX_Vector x = SF(QADD(QADD(QM(a[i], r0), QM(b[i], r1)), QM(c[i], r2))); d[i] = x; s = QADD(s, QM(x, x)); }
    return vsum(SF(s));
}
#undef QM
static int streams_token(const struct sc3_ppn *o, uint32_t t, uint32_t tid) {
    const uint32_t n = o->W / 32u; const size_t at = (size_t)t * o->W; HVX_Vector *const held = o->held ? (HVX_Vector *)(o->held + at) : NULL, *const row = (HVX_Vector *)(o->vtcm + tid * SC3_PPN_ROW_B), *v = row, *S[3] = { NULL, NULL, NULL }; float c;
    for (uint32_t j = 0; j < o->streams; j++) S[j] = (HVX_Vector *)(o->res + j * o->far + at);
    if (o->spread) for (uint32_t j = 1; j < o->streams; j++) memcpy(S[j], S[0], o->W * 4u);
    if (o->what & SC3_PPN_KEEP) v = held;
    if (o->what) {
        if (o->y) c = widen(v, (const HVX_Vector *)(o->y + at), n); else c = squares(v = held, n);
        if ((c = inv_of(c, o->W, o->eps_out)) == 0.0f) return -55;
        if (o->g_out) times_gamma(v, v, (const HVX_Vector *)o->g_out, c, n);
        if (o->what & SC3_PPN_MORE) plus(held, v, n);
        if (o->what & SC3_PPN_HELD) plus(v, held, n);
        if (o->what & SC3_PPN_ADD) { if (S[2]) mix_three(S[0], S[1], S[2], v, o->mixed, n); else mix_two(S[0], S[1], v, o->mixed, n); }
    }
    if (!o->reads) return 1;
    c = inv_of(read_streams(o->x ? row : S[0], S[0], S[1], S[2], o->reads, n), o->W, o->eps_in); if (c == 0.0f) return -55;
    return o->x && narrow((HVX_Vector *)(o->x + at), row, (const HVX_Vector *)o->g_in, c, n) >= 0x7C00u ? -55 : 1;
}
#endif
void sc3_ppn_near(const float *g, uint32_t W) { if (g) l2f(g, 128u, 128u, W / 32u); }
void sc3_ppn_scale(float *r, float s, uint32_t W) { HVX_Vector *v = (HVX_Vector *)r; const HVX_Vector c = fl(s); for (uint32_t i = 0; i < W / 32u; i++) v[i] = MUL(v[i], c); }
int sc3_ppn_reset(struct sc3_ppn *o) {
    const uint32_t w = o->what, keeps = w & (SC3_PPN_KEEP | SC3_PPN_MORE), adds = w & SC3_PPN_ADD;
#ifdef SC3_STEPS_MULTI
    const int last = o->streams > 1u && o->reads; /* a reading without x is something to do */
#else
    const int last = 0;
#endif
    if (!o->M || o->M > 8192u || o->W < 64u || o->W % 64u || o->W > SC3_PPN_MAX_W || !o->res || o->vtcm_size < SC3_PPN_VTCM || w > 15u || (!w && !o->x && !last)) return -77;
    if (w && (!(keeps || adds) || (keeps && adds) || keeps == (SC3_PPN_KEEP | SC3_PPN_MORE) || ((w & SC3_PPN_HELD) && !adds))) return -77;
    if ((keeps || (w & SC3_PPN_HELD) || (w && !o->y)) && !o->held) return -77;
    if (w && !o->y && (keeps || (w & SC3_PPN_HELD))) return -77; /* what is held, added to itself */
    if (o->x2 && (!o->x || !o->g_in2 || ((uintptr_t)o->x2 | (uintptr_t)o->g_in2) & 127u)) return -77;
    if (((uintptr_t)o->vtcm | (uintptr_t)o->y | (uintptr_t)o->res | (uintptr_t)o->held | (uintptr_t)o->x | (uintptr_t)o->g_out | (uintptr_t)o->g_in) & 127u) return -77;
#ifdef SC3_STEPS_MULTI
    if (o->streams > 1u && (o->streams > 3u || o->x2 || o->far < (size_t)o->M * o->W || o->far % 32u || (o->x && !o->reads) || ((w & SC3_PPN_ADD) && !o->mixed))) return -77;
#endif
    atomic_store(&o->err, 0); atomic_store(&o->next, 0u); return 0;
}
void sc3_ppn_fail(struct sc3_ppn *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
int sc3_ppn_poll(struct sc3_ppn *o, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    if (tid >= SC3_PPN_HVX) return 2;
    const uint32_t t = 2u * atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed); if (t >= o->M) return 2;
    const uint32_t m = le(2u, o->M - t), b = o->W * 4u, w = o->what, reads_res = o->x || w & SC3_PPN_ADD; const size_t at = (size_t)t * o->W;
    if (reads_res) l2f(o->res + at, 128u, 128u, m * b / 128u);
    if (w && o->y) l2f(o->y + at, 128u, 128u, m * b / 256u); else if (!w && o->M == 1u) sc3_ppn_near(o->g_in, o->W); /* a norm on its own: nobody has asked for its weights */
    if (w && !(reads_res && o->y)) l2f(o->held + at, 128u, 128u, m * b / 128u); /* a sum, or a branch before one. Never a third request in a row */
#ifdef SC3_STEPS_MULTI
    if (o->streams > 1u) { if (reads_res || o->reads) for (uint32_t j = 1; j < o->streams; j++) l2f(o->res + j * o->far + at, 128u, 128u, m * b / 128u);
        for (uint32_t k = 0; k < m; k++) if ((rc = streams_token(o, t + k, tid)) < 0) { sc3_ppn_fail(o, rc); return rc; }
        return 1; }
#endif
    for (uint32_t k = 0; k < m; k++) if ((rc = token(o, t + k, tid)) < 0) { sc3_ppn_fail(o, rc); return rc; }
    return 1;
}
