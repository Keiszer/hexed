/* See sc3_pp_gdn.h. */
#include <string.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "sc3_pp_gdn.h"
#include "sc3_pp_hmx.h"
#include "elem_hvx.h"
#ifdef SC3_PP_SMALL
#include "sc3_gdn_opt.h" /* the lists of postponed updates */
#endif
#define T 32u
#ifdef SC3_STEPS_MULTI
#define KEY(o, h) ((o)->own ? (h) : (h) & 15u) /* the key head that value head h reads */
#define EVERY(o) ((o)->every)
/* The values' tiles, of 32 numbers each: 4, or 2 for values of 64. The parts that touch values are compiled for both, each with its own number. */
#define NVP , const uint32_t nv
#define VT(o) ((o)->every ? 2u : 4u)
#define PART_ INL
#define BOTH(f, params, ...) static void f##4 params { f(__VA_ARGS__, 4u); } static void f##2 params { f(__VA_ARGS__, 2u); }
#define BY(o, f, ...) do { if ((o)->every) f##2(__VA_ARGS__); else f##4(__VA_ARGS__); } while (0)
#else
#define KEY(o, h) ((h) & 15u)
#define EVERY(o) 0u
#define NVP
#define nv 4u
#define VT(o) 4u
#define PART_ static
#define BOTH(f, params, ...)
#define BY(o, f, ...) f(__VA_ARGS__)
#endif
/* a head's VTCM. Tiles as in sc3_pp_hmx.h, rows x columns; i runs over v (128), j over k and q (128) */
enum { S32 = 0, S16 = 0x10000, KQ = 0x18000, KT = 0x1C000, AC = 0x1E000, GH = 0x22000, HD = 0x23000, DL = 0x23800, DS = 0x25800, XO = 0x27800, U = 0x29800, DF = 0x31800,
    KB = 0x35800, QB = 0x37800, VB = 0x39800, ZB = 0x3B800, OB = 0x3D800, END = 0x3F800 }; /* rows of the chunk, 128 halves each */
_Static_assert(END == SC3_PPG_HEAD && SC3_PPG_VTCM <= 0x800000u, "batched GDN map");
#include "sc3_pp_hvx.h"
#include "sc3_pp_gate.h"
/* What this thread stored, vectors included, is there for whoever reads the value stored next; the compiler makes a plain store of memory_order_release. Transfers need nothing: gg_push2d does the same. */
#define RELEASE(p) asm volatile("release(%0):at" :: "r"(p) : "memory")
/* The state between memory, rows i, and VTCM: row j of tile column i / 32 is one vector of S32; S16 is the same in half precision as weights. */
PART_ void state_in(const float *s, uint8_t *w NVP) {
    HVX_Vector *a = (HVX_Vector *)(w + U), *f = (HVX_Vector *)(w + S32), *h = (HVX_Vector *)(w + S16); /* U is free before the first chunk and after the last; the stack has no room */
    for (uint32_t ib = 0; ib < nv; ib++) for (uint32_t jb = 0; jb < 4u; jb++) {
        const HVX_Vector *p = (const HVX_Vector *)s + ib * 128u + jb; for (int r = 0; r < 32; r++) a[r] = p[4 * r];
        flip32(a); for (uint32_t r = 0; r < 32u; r++) f[(jb * nv + ib) * 32u + r] = a[r];
        for (uint32_t r = 0; r < 16u; r++) h[(ib * 4u + jb) * 16u + r] = Q6_Vhf_vcvt_VsfVsf(a[2u * r], a[2u * r + 1u]); }
}
PART_ void state_out(float *s, uint8_t *w NVP) {
    HVX_Vector *a = (HVX_Vector *)(w + U); const HVX_Vector *f = (const HVX_Vector *)(w + S32);
    for (uint32_t ib = 0; ib < nv; ib++) for (uint32_t jb = 0; jb < 4u; jb++) { for (uint32_t r = 0; r < 32u; r++) a[r] = f[(jb * nv + ib) * 32u + r]; flip32(a); HVX_Vector *p = (HVX_Vector *)s + ib * 128u + jb; for (int r = 0; r < 32; r++) p[4 * r] = a[r]; }
}
BOTH(state_in, (const float *s, uint8_t *w), s, w) BOTH(state_out, (float *s, uint8_t *w), s, w)
/* keys and queries of a chunk as activations, the keys as weights too; missing tokens are zero */
static void prep(const struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t t0, uint32_t n) {
    const HVX_Vector z = Q6_V_vzero(); HVX_Vector (*a)[32] = (HVX_Vector (*)[32])(w + KT); /* turned in place: no room for them on the stack */
    for (uint32_t m = 0; m < 2u; m++) { const HVX_Vector *p = (const HVX_Vector *)(w + (m ? QB : KB)); HVX_Vector *d = (HVX_Vector *)(w + KQ + m * 4u * TILE);
        for (uint32_t t = 0; t < T; t += 2u, d++) { const HVX_Vector *x = p + 2u * t, *y = x + 2;
            for (uint32_t c = 0; c < 2u; c++) { const HVX_Vector x0 = t < n ? x[c] : z, y0 = t + 1u < n ? y[c] : z; const HVX_VectorPair v = Q6_W_vshuff_VVR(y0, x0, -2); d[32u * c] = Q6_V_lo_W(v); d[32u * c + 16u] = Q6_V_hi_W(v); if (!m) { a[c][t] = x0; a[c][t + 1u] = y0; } } } }
    flip32(a[0]); flip32(a[1]);
}
static const int32_t lane[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
/* 32 floats as halves, two in a word */
INL void pairs(int32_t *d, const float *p) { *(HVX_Vector *)d = pack(*(const HVX_UVector *)p, Q6_V_vzero()); }
/* The changes a_t in the order of t. A sum over earlier tokens takes two of them per instruction, in half precision: DL holds a_t and a_t+1
 * side by side, as the weights of HMX 2 need them, and c the factors D(j,t) G_tj in the same pairs. First all factors, which do not depend on
 * the changes; then two tokens at a time, which share the loads, the second with the first one's change added. */
PART_ void solve(struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t t0, uint32_t n NVP) {
    HVX_Vector *restrict hd = (HVX_Vector *)(w + HD), *restrict dl = (HVX_Vector *)(w + DL), *restrict ds = (HVX_Vector *)(w + DS); const HVX_Vector *A = (const HVX_Vector *)(w + AC), *G = (const HVX_Vector *)(w + GH), *Hq = G + 16;
    const HVX_Vector one = fl(1.0f), oneh = Q6_Vh_vsplat_R(0x3C00), z = Q6_V_vzero(), ln = *(const HVX_Vector *)lane; const HVX_VectorPred live = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t)n), ln);
    int32_t c[512] __attribute__((aligned(128))); float d[32] __attribute__((aligned(128))), b[32] __attribute__((aligned(128))), f[32] __attribute__((aligned(128))), p = 1.0f, *P = o->h[h].p;
    const size_t at = (size_t)t0 * 32u + h * 32u; /* missing tokens change nothing */
    *(HVX_Vector *)d = Q6_V_vmux_QVV(live, *(const HVX_Vector *)(o->d + at), one); *(HVX_Vector *)b = Q6_V_vmux_QVV(live, *(const HVX_Vector *)(o->beta + at), z);
    HVX_Vector D = z, no = z; /* lane j < t of D: the decays after j */
    for (uint32_t tv = 0; tv < T / 2u; tv++, no = Q6_Vw_vadd_VwVw(no, Q6_V_vsplat_R(2))) { const uint32_t t = 2u * tv;
        P[t] = p *= d[t]; const HVX_Vector D0 = Q6_Vqf32_vmpy_VsfVsf(D, fl(d[t])), D1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ln, no), one, SF(D0));
        P[t + 1u] = p *= d[t + 1u]; const HVX_Vector D2 = Q6_Vqf32_vmpy_VsfVsf(D1, fl(d[t + 1u])); D = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ln, Q6_Vw_vadd_VwVw(no, Q6_V_vsplat_R(1))), one, SF(D2));
        ((HVX_Vector *)c)[tv] = Q6_Vh_vdeal_Vh(times(HF(D2, D0), G[tv])); hd[tv] = times(Q6_Vhf_vcvt_VsfVsf(D1, D), Hq[tv]); }
    int32_t pp[32] __attribute__((aligned(128))), ff[32] __attribute__((aligned(128))); pairs(pp, P); *(HVX_Vector *)ff = pack(D, z); /* factors of tokens t and t + 1 as two halves in a word */
#define ACC(s, y, k) do { const HVX_VectorPair m_ = HMUL(y, k); s = QADD(s, QADD(Q6_V_lo_W(m_), Q6_V_hi_W(m_))); } while (0)
    for (uint32_t tv = 0; tv < T / 2u; tv++) { const uint32_t t = 2u * tv; const int32_t *c0 = c + 32u * tv, *c1 = c0 + 16; const HVX_Vector *y = dl;
        HVX_Vector a0 = z, a1 = z, a2 = z, a3 = z, e0 = z, e1 = z, e2 = z, e3 = z; uint32_t j = 0; /* a: token t; e: token t + 1; j counts pairs of earlier tokens */
        for (; j + 2u <= tv; j += 2u, y += 2) { const HVX_Vector k0 = Q6_V_vsplat_R(c0[j]), k1 = Q6_V_vsplat_R(c1[j]), l0 = Q6_V_vsplat_R(c0[j + 1u]), l1 = Q6_V_vsplat_R(c1[j + 1u]);
            ACC(a0, y[0], k0); ACC(e0, y[0], k1); ACC(a1, y[16], k0); ACC(e1, y[16], k1); ACC(a2, y[32], k0); ACC(e2, y[32], k1); ACC(a3, y[48], k0); ACC(e3, y[48], k1);
            ACC(a0, y[1], l0); ACC(e0, y[1], l1); ACC(a1, y[17], l0); ACC(e1, y[17], l1); ACC(a2, y[33], l0); ACC(e2, y[33], l1); ACC(a3, y[49], l0); ACC(e3, y[49], l1); }
        if (j < tv) { const HVX_Vector k0 = Q6_V_vsplat_R(c0[j]), k1 = Q6_V_vsplat_R(c1[j]); ACC(a0, y[0], k0); ACC(e0, y[0], k1); ACC(a1, y[16], k0); ACC(e1, y[16], k1); ACC(a2, y[32], k0); ACC(e2, y[32], k1); ACC(a3, y[48], k0); ACC(e3, y[48], k1); }
        const HVX_Vector be0 = QF(fl(b[t])), be1 = QF(fl(b[t + 1u])), pq = Q6_V_vsplat_R(pp[tv]), fq = Q6_V_vsplat_R(ff[tv]), last = Q6_V_lo_W(HMUL(Q6_V_vsplat_R(c1[tv]), oneh)); /* the first token's change in the second */
        const HVX_Vector *v = (const HVX_Vector *)(w + VB), *v0 = v + nv / 2u * le(t, n - 1u), *v1 = v + nv / 2u * le(t + 1u, n - 1u); const HVX_VectorPair x0 = Q6_W_vshuff_VVR(v1[0], v0[0], -2), x1 = Q6_W_vshuff_VVR(v1[1], v0[1], -2); /* both tokens' channels side by side, as in A */
        const HVX_Vector x[4] = { Q6_V_lo_W(x0), Q6_V_hi_W(x0), Q6_V_lo_W(x1), Q6_V_hi_W(x1) }, sa[4] = { a0, a1, a2, a3 }, se[4] = { e0, e1, e2, e3 };
        #pragma unroll
        for (uint32_t i = 0; i < nv; i++) { const HVX_VectorPair q = HMUL(A[16u * i + tv], pq), vx = HMUL(x[i], oneh); const HVX_Vector a = QMUL(QSUB(Q6_V_lo_W(vx), QADD(sa[i], Q6_V_lo_W(q))), be0);
            const HVX_Vector e = QMUL(QSUB(Q6_V_hi_W(vx), QADD(QADD(se[i], QMUL(a, last)), Q6_V_hi_W(q))), be1), ae = HF(e, a); dl[16u * i + tv] = ae; ds[16u * i + tv] = times(ae, fq); }
    }
}
BOTH(solve, (struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t t0, uint32_t n), o, w, h, t0, n)
/* A chunk's outputs, D(-1,t) C_t + X_t, normalized and gated. The norms of all its tokens at once; solve's space holds the values, tokens t and t + 1 side by side, and their squares meanwhile. */
/* nr: what the thread only rereads itself, in cached memory: in VTCM this took half as long again, because HMX uses it at the same time */
static void outputs(struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t t0, uint32_t n, uint8_t *nr) {
    const HVX_Vector *C = (const HVX_Vector *)(w + AC + 4u * TILE), *X = (const HVX_Vector *)(w + XO), *gm = (const HVX_Vector *)o->norm, *gt = (const HVX_Vector *)(o->vtcm + SC3_PPG_SCL + 256u), oneh = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector *restrict y = (HVX_Vector *)nr, *restrict q = (HVX_Vector *)nr + 64; int32_t pp[32] __attribute__((aligned(128))); pairs(pp, o->h[h].p);
    for (uint32_t tv = 0; tv < T / 2u; tv++) { const HVX_Vector pq = Q6_V_vsplat_R(pp[tv]); HVX_Vector a = Q6_V_vzero(), b = a;
        #pragma unroll
        for (uint32_t i = 0; i < 4u; i++) { const HVX_VectorPair c = HMUL(C[16u * i + tv], pq), x = HMUL(X[16u * i + tv], oneh); const HVX_Vector u = HF(QADD(Q6_V_hi_W(c), Q6_V_hi_W(x)), QADD(Q6_V_lo_W(c), Q6_V_lo_W(x))); y[4u * tv + i] = u;
            const HVX_VectorPair s = HMUL(u, u); a = QADD(a, Q6_V_lo_W(s)); b = QADD(b, Q6_V_hi_W(s)); }
        q[2u * tv] = SF(a); q[2u * tv + 1u] = SF(b); }
    const HVX_Vector r = MUL(rsqrt(ADD(MUL(sums(q, T), fl(1.0f / 16384.0f)), fl(o->eps))), fl(0.08838834764831845f)), g[2] = { pack(gm[0], gm[1]), pack(gm[2], gm[3]) }, t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), gt[2]);
    q[0] = Q6_Vhf_vcvt_VsfVsf(r, r); const int32_t *inv = (const int32_t *)q; const HVX_Vector *z = (const HVX_Vector *)(w + ZB); HVX_Vector *restrict d = (HVX_Vector *)(w + OB);
#define PUT(t, y0, y1) do { HVX_Vector s_[2]; gate_two(s_, z + 2u * (t), gt, t2); const HVX_Vector k_ = Q6_V_vsplat_R(inv[t]); d[2u * (t)] = times(times(y0, k_), times(g[0], s_[0])); d[2u * (t) + 1u] = times(times(y1, k_), times(g[1], s_[1])); } while (0)
    for (uint32_t t = 0; t < n; t += 2u, y += 4) { const HVX_VectorPair a = Q6_W_vdeal_VVR(y[1], y[0], -2), b = Q6_W_vdeal_VVR(y[3], y[2], -2);
        PUT(t, Q6_V_lo_W(a), Q6_V_lo_W(b)); if (t + 1u < n) PUT(t + 1u, Q6_V_hi_W(a), Q6_V_hi_W(b)); }
#undef PUT
}
#ifdef SC3_STEPS_MULTI
/* D(-1,t) C_t + X_t of the rows that end a token, one behind the other; values of 64 */
static void raw_outputs(struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t t0, uint32_t n) {
    const HVX_Vector *C = (const HVX_Vector *)(w + AC + 2u * TILE), *X = (const HVX_Vector *)(w + XO), oneh = Q6_Vh_vsplat_R(0x3C00); HVX_Vector *d = (HVX_Vector *)(w + OB); int32_t pp[32] __attribute__((aligned(128))); pairs(pp, o->h[h].p);
    for (uint32_t i = t0 / o->every; i < (t0 + n) / o->every; i++, d++) { const uint32_t t = i * o->every + o->every - 1u - t0, tv = t / 2u; const HVX_Vector pq = Q6_V_vsplat_R(pp[tv]); HVX_Vector y[2];
        #pragma unroll
        for (uint32_t k = 0; k < 2u; k++) { const HVX_VectorPair c = HMUL(C[16u * k + tv], pq), x = HMUL(X[16u * k + tv], oneh); y[k] = HF(QADD(Q6_V_hi_W(c), Q6_V_hi_W(x)), QADD(Q6_V_lo_W(c), Q6_V_lo_W(x))); }
        const HVX_VectorPair a = Q6_W_vdeal_VVR(y[1], y[0], -2); d[0] = t & 1u ? Q6_V_hi_W(a) : Q6_V_lo_W(a); }
}
#endif
PART_ void update(struct sc3_ppg *o, uint8_t *w, uint32_t h NVP) { /* S = D S0 + U */
    const HVX_Vector pe = fl(o->h[h].p[T - 1u]), oneh = Q6_Vh_vsplat_R(0x3C00);
    for (uint32_t a = 0; a < 4u * nv; a++) { HVX_Vector *restrict f = (HVX_Vector *)(w + S32) + a * 32u, *restrict s = (HVX_Vector *)(w + S16) + (a % nv * 4u + a / nv) * 16u; const HVX_Vector *restrict u = (const HVX_Vector *)(w + U) + a * 16u;
        for (uint32_t r = 0; r < 16u; r += 4u) { HVX_VectorPair y[4]; HVX_Vector e[4], d[4]; /* four rounds side by side, in the DSP's own format up to the results */
#define ALL _Pragma("unroll") for (uint32_t k = 0; k < 4u; k++)
            ALL { y[k] = HMUL(u[r + k], oneh); e[k] = Q6_Vqf32_vmpy_VsfVsf(f[2u * (r + k)], pe); d[k] = Q6_Vqf32_vmpy_VsfVsf(f[2u * (r + k) + 1u], pe); }
            ALL { e[k] = QADD(e[k], Q6_V_lo_W(y[k])); d[k] = QADD(d[k], Q6_V_hi_W(y[k])); }
            ALL { f[2u * (r + k)] = SF(e[k]); f[2u * (r + k) + 1u] = SF(d[k]); s[r + k] = HF(d[k], e[k]); }
#undef ALL
        } }
}
BOTH(update, (struct sc3_ppg *o, uint8_t *w, uint32_t h), o, w, h)
#define STATE(o, h) ((o)->state + (size_t)(h) * (4096u * VT(o))) /* of a head: rows i of 128 floats */
static void ask_state(const struct sc3_ppg *o, uint32_t h) { if (h < o->heads) l2f(STATE(o, h), 512u, 512u, 32u * VT(o)); }
#define BEGIN 3u /* the stage before the first chunk */
int sc3_ppg_check(const struct sc3_ppg *o, uint32_t vtcm_size) {
    if (!o->M || o->M > 16384u || !o->heads || o->heads > 32u || vtcm_size < SC3_PPG_VTCM || (o->qs | o->os) % 64u) return -77;
    if (((uintptr_t)o->vtcm | (uintptr_t)o->state | (uintptr_t)o->q | (uintptr_t)o->k | (uintptr_t)o->v | (uintptr_t)o->z | (uintptr_t)o->norm | (uintptr_t)o->out) & 127u) return -77;
#ifdef SC3_STEPS_MULTI
    if (o->every && (o->M % o->every || o->every > 8u)) return -77;
#ifdef SC3_PP_SMALL
    if ((o->own || o->every) && (o->load || ((o->past || o->next) && !(o->own && o->every && SC3_PPG_SMALL(o->M))))) return -77;
    if (o->n_past > SC3_PPG_FEW || (o->n_past && !o->past)) return -77;
#endif
#endif
    return 0;
}
int sc3_ppg_reset(struct sc3_ppg *o, uint32_t vtcm_size) {
    const int rc = sc3_ppg_check(o, vtcm_size); if (rc) return rc;
    atomic_store(&o->err, 0); memset(o->h, 0, sizeof o->h); memset(o->th, 0, sizeof o->th); for (uint32_t i = 0; i < SC3_PPG_HVX; i++) o->th[i].next = i * o->heads / SC3_PPG_HVX;
#ifdef SC3_PP_SMALL
    if (SC3_PPG_SMALL(o->M)) memset(o->th, 0, sizeof o->th);
#endif
    atomic_store(&o->ready, 0u); for (uint32_t h = 0; h < 32u; h++) o->h[h].stage = BEGIN; return 0;
}
/* ---- transfers of a head's rows; only the thread that has the head asks for them or looks at them ---- */
enum { LK, LQ, LV, LZ, LO };
#ifndef SC3_PPG_LANDED /* tests have their own transfers */
#define SC3_PPG_LANDED(r, k) (((volatile dma_descriptor_2d *)&(r)->desc[k])->done)
#endif
/* Every thread runs dmpoll at each step while it waits. Looking only at the done bits, batches stopped on the DSP (code 38, 2026-12-24): a transfer can pause until
 * the thread that asked for it runs dmpoll, probably at a page outside the TLB, and with all threads waiting nobody did. */
#ifdef SC3_STEPS_MULTI
#define ROW_B(o, e) ((o)->every && ((e) == LV || (e) == LO) ? 128u : 256u)
#else
#define ROW_B(o, e) 256u
#endif
/* the rows of the chunk at token t0, if there are any; e = LO stores them */
static int move(struct sc3_ppg *o, dma_ring *r, uint32_t h, uint32_t e, uint32_t t0) {
    if (t0 >= o->M) return 0;
#ifdef SC3_STEPS_MULTI
    if (o->every && e == LZ) return 0;
    const uint32_t first = o->every && e == LO ? t0 / o->every : t0, end = le(t0 + T, o->M), rows = o->every && e == LO ? end / o->every - first : end - t0;
#else
    const uint32_t first = t0;
#endif
    static const uint32_t buf[5] = { KB, QB, VB, ZB, OB };
#ifdef SC3_STEPS_MULTI
    const uint32_t n = rows;
#else
    const uint32_t n = le(T, o->M - t0);
#endif
    const size_t at = (size_t)first * (e == LO ? o->os : o->qs) + (e == LK || e == LQ ? KEY(o, h) : h) * (ROW_B(o, e) / 2u);
    const dma_addr_t v = (dma_addr_t)(uintptr_t)(o->vtcm + h * SC3_PPG_HEAD + buf[e]), m = (dma_addr_t)(uintptr_t)((e == LK ? o->k : e == LQ ? o->q : e == LV ? o->v : e == LZ ? o->z : o->out) + at);
    while (r->pop_idx != r->push_idx && SC3_PPG_LANDED(r, r->pop_idx)) r->pop_idx = (r->pop_idx + 1u) & r->idx_mask; /* at most 5 a head are under way: the ring has room */
    o->h[h].r[e] = r; o->h[h].k[e] = r->push_idx;
    return (e == LO ? gg_push2d(r, m, v, ROW_B(o, e), ROW_B(o, e), 2u * o->os, n) : gg_push2d(r, v, m, ROW_B(o, e), 2u * o->qs, ROW_B(o, e), n)) ? 0 : -41;
}
/* An entry of a ring is only used again after its transfer has landed: a later one in the same place can delay the answer, but not make it wrong. */
INL int landed(const struct sc3_ppg *o, uint32_t h, uint32_t e) { return SC3_PPG_LANDED(o->h[h].r[e], o->h[h].k[e]); }
/* the next stage of the head has its rows, and the outputs have their buffer back */
static int can(const struct sc3_ppg *o, uint32_t h) {
    switch (o->h[h].stage) {
    case 0u: return landed(o, h, LK) && landed(o, h, LQ);
    case 1u: return landed(o, h, LV);
    case 2u: return (EVERY(o) || landed(o, h, LZ)) && (!o->h[h].chunk || landed(o, h, LO));
    default: return 1; }
}
static int hmx_step(struct sc3_ppg *o) {
    const uint32_t all = 2u * ((o->M + T - 1u) / T); uint32_t left = 0; const uint8_t *scl = o->vtcm + SC3_PPG_SCL;
    for (uint32_t i = 0; i < o->heads; i++) { const uint32_t h = (o->th[SC3_PPG_HVX].next + i) % o->heads, d = atomic_load_explicit(&o->h[h].done, memory_order_relaxed); uint8_t *w = o->vtcm + h * SC3_PPG_HEAD;
        left += d != all; if (atomic_load_explicit(&o->h[h].want, memory_order_acquire) == d) continue;
        if (d & 1u) { hmx_mul(w + XO, w + HD, w + DL, scl, 1u, VT(o), 1u); hmx_mul(w + U, w + KT, w + DS, scl, 4u, VT(o), 1u); }
        else { hmx_mul(w + AC, w + KQ, w + S16, scl, 2u, VT(o), 4u); hmx_mul(w + GH, w + KQ, w + KT, scl, 2u, 1u, 4u); }
        asm volatile("syncht" ::: "memory"); atomic_store_explicit(&o->h[h].done, d + 1u, memory_order_release); o->th[SC3_PPG_HVX].next = h + 1u; return 1; }
    return left ? 0 : 2;
}
#ifdef SC3_PP_SMALL
/* A few tokens (SC3_PPG_FEW), to check a draft. Above, the states become weights, for which every one of them is transposed on its way in and out; that pays off over many chunks.
 * Here a state stays as it lies in memory, rows i of 128 columns j in single precision, and goes to the matrix unit as activations, whose layout keeps the rows:
 *   IN   the state by DMA, a copy in half precision as activations; k and q of the tokens as weights        HMX 1: S0 k_t and S0 q_t
 *   MID  the changes a_t and the outputs, normalized and gated; a_t D(t, end) as activations, k as weights   HMX 2: U = sum of a_t D(t, end) k_t^T
 *   END  S = D S0 + U in single precision, back by DMA
 * (All on the vector threads took 330 us instead of 190 with 8 threads, 6 tokens: they wait for each other at VTCM, and every token read the whole state twice.)
 * A vector thread keeps its heads, so nobody waits for another one but the unit. q, k, v and z come through the cache. */
enum { FS = 0, FX = 0x10000, FW = 0x18000, FA = 0x1A000, FP = 0x1C000, FK = 0x1E000, FU = 0x20000, FV = 0x28000, FEW_HEAD = 0x2C000 }; /* a head's VTCM: state, activations, weights and result of HMX 1, of HMX 2 (FP, FK, FU), vectors */
_Static_assert(32u * FEW_HEAD <= SC3_PPG_SCL, "GDN map for a few tokens");
/* A draft has no HMX 2. With load its three places are left out, FV follows FA: 128 KB a head */
_Static_assert(32u * (FP + FEW_HEAD - FV) == SC3_PPG_TIGHT_B, "GDN map of a draft");
INL uint32_t few_size(const struct sc3_ppg *o) { return o->load ? FP + FEW_HEAD - FV : FEW_HEAD; }
INL uint32_t few_v(const struct sc3_ppg *o) { return o->load ? FP : FV; }
#define FMUL(a, b) Q6_Vqf32_vmpy_VsfVsf(a, b)
#define SIDE(n) _Pragma("unroll") for (uint32_t u = 0; u < n; u++) /* side by side: a product or sum is there only some packets later */
INL HVX_Vector dot4q(const HVX_Vector *a, const HVX_Vector *b) { return SF(QADD(QADD(FMUL(a[0], b[0]), FMUL(a[1], b[1])), QADD(FMUL(a[2], b[2]), FMUL(a[3], b[3])))); }
/* d[r] gets word r of a[0] to a[15] in its first 16 words */
INL void spread16(HVX_Vector *restrict d, const HVX_Vector a[16]) { HVX_Vector b[16], c[16], e[16], f[16];
#define ZIP(to, from) SIDE(8) { const HVX_VectorPair w = Q6_W_vshuff_VVR(from[u + 8u], from[u], -4); to[2u * u] = Q6_V_lo_W(w); to[2u * u + 1u] = Q6_V_hi_W(w); }
    ZIP(b, a) ZIP(c, b) ZIP(e, c) ZIP(f, e)
    SIDE(16) { d[2u * u] = f[u]; d[2u * u + 1u] = Q6_V_vror_VR(f[u], 64); } }
/* and back: a[o] gets word o of d[0] to d[31] */
INL void gather16(HVX_Vector a[16], const HVX_Vector *restrict d) { HVX_Vector b[16], c[16], e[16], f[16]; const HVX_VectorPred half = Q6_Q_vsetq_R(64);
#define UNZIP(to, from) SIDE(8) { const HVX_VectorPair w = Q6_W_vdeal_VVR(from[2u * u + 1u], from[2u * u], -4); to[u] = Q6_V_lo_W(w); to[u + 8u] = Q6_V_hi_W(w); }
    SIDE(16) f[u] = Q6_V_vmux_QVV(half, d[2u * u], Q6_V_vror_VR(d[2u * u + 1u], 64));
    UNZIP(e, f) UNZIP(c, e) UNZIP(b, c) UNZIP(a, b) }
/* d[r] gets word r of a[0] to a[7] in its first 8 words; what the others hold meets weights of zero */
INL void spread8(HVX_Vector *restrict d, const HVX_Vector a[8]) { HVX_Vector b[8], c[8], e[8];
#define ZIP4(to, from) SIDE(4) { const HVX_VectorPair w = Q6_W_vshuff_VVR(from[u + 4u], from[u], -4); to[2u * u] = Q6_V_lo_W(w); to[2u * u + 1u] = Q6_V_hi_W(w); }
    ZIP4(b, a) ZIP4(c, b) ZIP4(e, c)
    SIDE(8) { d[4u * u] = e[u]; d[4u * u + 1u] = Q6_V_vror_VR(e[u], 32); d[4u * u + 2u] = Q6_V_vror_VR(e[u], 64); d[4u * u + 3u] = Q6_V_vror_VR(e[u], 96); } }
INL const HVX_Vector *row_of(const struct sc3_ppg *o, const __fp16 *p, uint32_t t, uint32_t h) { return (const HVX_Vector *)(p + (size_t)t * o->qs + h * 128u); }
#ifdef SC3_STEPS_MULTI
#define VALUES(o, p, t, h) ((const HVX_Vector *)((p) + (size_t)(t) * (o)->qs + (h) * (32u * nv)))
#else
#define VALUES(o, p, t, h) row_of(o, p, t, h)
#endif
#ifdef SC3_STEPS_MULTI
#define PASTS(o) ((o)->n_past ? (o)->n_past : 1u)
#define HOLD(o) ((o)->hold)
#else
#define PASTS(o) 1u
#define HOLD(o) 0
#endif
PART_ void few_in(const struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t n NVP) {
#ifdef SC3_STEPS_MULTI
    if (o->past) for (uint32_t i = 0; i < PASTS(o); i++) if (o->past[i].n) { if (nv == 2u) sc3_gdn_lazy_fold_half((HVX_Vector *)(w + FS), o->past + i, h, o->past[i].n); else sc3_gdn_lazy_fold((HVX_Vector *)(w + FS), o->past + i, h, o->past[i].n, NULL, NULL); }
#else
    if (o->past && o->past->n) sc3_gdn_lazy_fold((HVX_Vector *)(w + FS), o->past, h, o->past->n, NULL, NULL);
#endif
    const HVX_Vector *restrict S = (const HVX_Vector *)(w + FS); HVX_Vector *restrict X = (HVX_Vector *)(w + FX);
    for (uint32_t ib = 0; ib < nv; ib++, X += 64) for (uint32_t r = 0; r < 16u; r += 2u, S += 16) { HVX_Vector x[8]; /* rows 2 r and 2 r + 1 side by side, 32 columns a tile */
        SIDE(8) x[u] = pack(S[2u * u], S[2u * u + 1u]);
        SIDE(4) { const uint32_t c = u & 1u, q = u >> 1; const HVX_VectorPair p = Q6_W_vshuff_VVR(x[4u * q + 2u + c], x[4u * q + c], -2); X[32u * c + r + q] = Q6_V_lo_W(p); X[32u * c + 16u + r + q] = Q6_V_hi_W(p); } }
    for (uint32_t c = 0; c < 2u; c++) { HVX_Vector a[16]; for (uint32_t t = 0; t < 8u; t++) { a[t] = t < n ? row_of(o, o->k, t, KEY(o, h))[c] : Q6_V_vzero(); a[8u + t] = t < n ? row_of(o, o->q, t, KEY(o, h))[c] : Q6_V_vzero(); }
        spread16((HVX_Vector *)(w + FW) + 32u * c, a); }
}
BOTH(few_in, (const struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t n), o, w, h, n)
PART_ void few_mid(struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t n NVP) {
    HVX_Vector *k = (HVX_Vector *)(w + few_v(o)), *q = k + 32, *A = k + 64, *C = A + 32, *s, *out = k; const HVX_Vector *gt = (const HVX_Vector *)(o->vtcm + SC3_PPG_SCL + 256u), *gm = nv == 4u ? (const HVX_Vector *)o->norm : gt /* not read */;
    HVX_Vector ch[32], y[4]; float g[64] __attribute__((aligned(128))), D[8][8], *P = o->h[h].p, p = 1.0f; const float *d = o->d + h * 32u, *be = o->beta + h * 32u; uint32_t at = 0u; s = (HVX_Vector *)(w + FX); /* read by HMX 1 already */
    for (uint32_t t = 0; t < n; t++) { const HVX_Vector *kh = row_of(o, o->k, t, KEY(o, h)), *qh = row_of(o, o->q, t, KEY(o, h));
        SIDE(2) { const HVX_VectorPair x = wide(kh[u]), z = wide(qh[u]); k[4u * t + 2u * u] = Q6_V_lo_W(x); k[4u * t + 2u * u + 1u] = Q6_V_hi_W(x); q[4u * t + 2u * u] = Q6_V_lo_W(z); q[4u * t + 2u * u + 1u] = Q6_V_hi_W(z); }
        P[t] = p *= d[t]; for (uint32_t j = 0; j < t; j++) D[j][t] = D[j][t - 1u] * d[t]; D[t][t] = 1.0f; } /* D[j][t]: the decays after j up to t */
    for (uint32_t c = 0; c < nv / 2u; c++) { HVX_Vector r[16]; gather16(r, (const HVX_Vector *)(w + FA) + 32u * c);
        for (uint32_t t = 0; t < n; t++) { const HVX_VectorPair x = wide(r[t]), z = wide(r[8u + t]); A[4u * t + 2u * c] = Q6_V_lo_W(x); A[4u * t + 2u * c + 1u] = Q6_V_hi_W(x); C[4u * t + 2u * c] = Q6_V_lo_W(z); C[4u * t + 2u * c + 1u] = Q6_V_hi_W(z); } }
    /* k_j . k_t for j < t, then k_j . q_t for j <= t: at most 28 and 36 */
    for (uint32_t v = 0; v < 2u; v++) for (uint32_t t = 0; t < n; t++) for (uint32_t j = 0; j < t + v; j++, at++) { s[at & 31u] = dot4q(k + 4u * j, (v ? q : k) + 4u * t); if ((at & 31u) == 31u) ((HVX_Vector *)g)[at / 32u] = sums(s, 32u); }
    if (at & 31u) { for (uint32_t i = at & 31u; i < 32u; i++) s[i] = Q6_V_vzero(); ((HVX_Vector *)g)[at / 32u] = sums(s, 32u); }
    const float *gk = g, *gq = g + n * (n - 1u) / 2u; HVX_Vector *Y = s + 32; /* the outputs before their norms */
    for (uint32_t t = 0; t < n; gk += t, gq += t + 1u, t++) { const HVX_Vector *v = VALUES(o, o->v, t, h), pt = fl(P[t]), bt = fl(be[t]); const HVX_VectorPair v0 = wide(v[0]), v1 = nv == 4u ? wide(v[1]) : v0; const HVX_Vector vf[4] = { Q6_V_lo_W(v0), Q6_V_hi_W(v0), Q6_V_lo_W(v1), Q6_V_hi_W(v1) }; HVX_Vector e[4], f[4];
        SIDE(nv) { e[u] = QSUB(QF(vf[u]), FMUL(A[4u * t + u], pt)); f[u] = FMUL(C[4u * t + u], pt); }
        for (uint32_t j = 0; j < t; j++) { const HVX_Vector c0 = fl(D[j][t] * gk[j]), c1 = fl(D[j][t] * gq[j]); SIDE(nv) { e[u] = QSUB(e[u], FMUL(ch[4u * j + u], c0)); f[u] = QADD(f[u], FMUL(ch[4u * j + u], c1)); } }
        const HVX_Vector last = fl(gq[t]); SIDE(nv) { ch[4u * t + u] = SF(FMUL(SF(e[u]), bt)); Y[4u * t + u] = y[u] = SF(QADD(f[u], FMUL(ch[4u * t + u], last))); }
        if (nv == 4u) s[t] = dot4q(y, y); }
    /* normalized and gated, as outputs() */
    for (uint32_t i = n; i < 32u; i++) s[i] = Q6_V_vzero();
    *(HVX_Vector *)g = MUL(rsqrt(ADD(MUL(sums(s, 32u), fl(1.0f / 16384.0f)), fl(o->eps))), fl(0.08838834764831845f)); const HVX_Vector g0 = pack(gm[0], gm[1]), g1 = pack(gm[2], gm[3]), t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), gt[2]);
    if (o->next) { struct sc3_gdn_lazy *z = o->next; /* the updates wait there */
        if (nv == 2u) for (uint32_t t = 0; t < n; t++) { HVX_Vector *x = (HVX_Vector *)(z->del[t] + h * 128u), *y2 = (HVX_Vector *)(z->k[t] + h * 64u); SIDE(4) x[u] = k[4u * t + u]; SIDE(2) y2[u] = ch[4u * t + u]; z->dec[h][t] = d[t]; }
        else for (uint32_t t = 0; t < n; t++) { HVX_Vector *x = (HVX_Vector *)(z->del[t] + h * 128u); SIDE(4) x[u] = ch[4u * t + u]; z->dec[h][t] = d[t]; if (h < 16u) { x = (HVX_Vector *)(z->k[t] + h * 128u); SIDE(4) x[u] = k[4u * t + u]; } } }
    else {
    /* HMX 2: the changes, decayed to the end, as activations; the keys as weights, two tokens a vector */
    HVX_Vector *K = (HVX_Vector *)(w + FK); for (uint32_t i = 0; i < 64u; i++) K[i] = Q6_V_vzero();
    for (uint32_t t = 0; t < n; t += 2u) for (uint32_t c = 0; c < 2u; c++) { const HVX_VectorPair x = Q6_W_vshuff_VVR(t + 1u < n ? row_of(o, o->k, t + 1u, KEY(o, h))[c] : Q6_V_vzero(), row_of(o, o->k, t, KEY(o, h))[c], -2); K[32u * c + t / 2u] = Q6_V_lo_W(x); K[32u * c + 16u + t / 2u] = Q6_V_hi_W(x); }
    for (uint32_t c = 0; c < nv / 2u; c++) { HVX_Vector x[8]; for (uint32_t t = 0; t < 8u; t++) { const HVX_Vector e = fl(t < n ? D[t][n - 1u] : 0.0f); x[t] = t < n ? pack(MUL(ch[4u * t + 2u * c], e), MUL(ch[4u * t + 2u * c + 1u], e)) : Q6_V_vzero(); } spread8((HVX_Vector *)(w + FP) + 32u * c, x); }
    }
#ifdef SC3_STEPS_MULTI
    if (o->every) { for (uint32_t i = 0; i < n / o->every; i++) { const HVX_Vector *Yt = Y + 4u * (i * o->every + o->every - 1u); out[i] = pack(Yt[0], Yt[1]); } return; }
#endif
    for (uint32_t t = 0; t < n; t++) { HVX_Vector z[2]; const HVX_Vector *Yt = Y + 4u * t, r = fl(g[t]); gate_two(z, row_of(o, o->z, t, h), gt, t2);
        out[2u * t] = times(pack(MUL(Yt[0], r), MUL(Yt[1], r)), times(g0, z[0])); out[2u * t + 1u] = times(pack(MUL(Yt[2], r), MUL(Yt[3], r)), times(g1, z[1])); }
}
BOTH(few_mid, (struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t n), o, w, h, n)
PART_ void few_end(const struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t n NVP) {
    HVX_Vector *restrict S = (HVX_Vector *)(w + FS); const HVX_Vector *restrict U_ = (const HVX_Vector *)(w + FU), pe = fl(o->h[h].p[n - 1u]);
    for (uint32_t ib = 0; ib < nv; ib++, U_ += 64) for (uint32_t r = 0; r < 16u; r++, S += 8) { HVX_Vector x[8], e[8];
        const HVX_VectorPair a = Q6_W_vdeal_VVR(U_[16u + r], U_[r], -2), b = Q6_W_vdeal_VVR(U_[48u + r], U_[32u + r], -2); const HVX_VectorPair x0 = wide(Q6_V_lo_W(a)), x1 = wide(Q6_V_lo_W(b)), x2 = wide(Q6_V_hi_W(a)), x3 = wide(Q6_V_hi_W(b));
        x[0] = Q6_V_lo_W(x0); x[1] = Q6_V_hi_W(x0); x[2] = Q6_V_lo_W(x1); x[3] = Q6_V_hi_W(x1); x[4] = Q6_V_lo_W(x2); x[5] = Q6_V_hi_W(x2); x[6] = Q6_V_lo_W(x3); x[7] = Q6_V_hi_W(x3);
        SIDE(8) e[u] = FMUL(S[u], pe);
        SIDE(8) e[u] = Q6_Vqf32_vadd_Vqf32Vsf(e[u], x[u]);
        SIDE(8) S[u] = SF(e[u]); }
}
BOTH(few_end, (const struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t n), o, w, h, n)
static int few_hmx(struct sc3_ppg *o, dma_ring *r) {
    uint32_t left = 0; const uint8_t *scl = o->vtcm + SC3_PPG_SCL;
    for (uint32_t i = 0; i < o->heads; i++) { const uint32_t h = (o->th[SC3_PPG_HVX].next + i) % o->heads, d = atomic_load_explicit(&o->h[h].done, memory_order_relaxed); uint8_t *w = o->vtcm + h * few_size(o);
        left += d != (o->next ? 1u : 2u); if (atomic_load_explicit(&o->h[h].want, memory_order_acquire) == d) continue;
        if (d) hmx_mul(w + FU, w + FP, w + FK, scl, VT(o), 4u, 1u); else hmx_mul(w + FA, w + FX, w + FW, scl, VT(o), 1u, 4u);
        asm volatile("syncht" ::: "memory"); atomic_store_explicit(&o->h[h].done, d + 1u, memory_order_release); o->th[SC3_PPG_HVX].next = h + 1u;
        if (o->load && o->load(o->arg, r, SC3_PPG_HVX) < 0) return -41;
        return 1; }
    return left ? 0 : 2;
}
static int few_poll(struct sc3_ppg *o, dma_ring *r, uint32_t tid) {
    if (tid == SC3_PPG_HVX) return few_hmx(o, r);
    const uint32_t n = o->M; uint32_t left = 0; int rc;
    if (!o->th[tid].next) { o->th[tid].next = 1u;
        if (tid == 0u) { *(HVX_Vector *)(o->vtcm + SC3_PPG_SCL) = Q6_V_vsplat_R(0x3C00); *(HVX_Vector *)(o->vtcm + SC3_PPG_SCL + 128u) = Q6_V_vzero(); gate_table(o->vtcm + SC3_PPG_SCL + 256u); asm volatile("syncht" ::: "memory"); atomic_store_explicit(&o->ready, 1u, memory_order_release); }
        for (uint32_t h = tid; h < o->heads; h += SC3_PPG_HVX) { if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vtcm + h * few_size(o) + FS), (dma_addr_t)(uintptr_t)STATE(o, h), 512u, 512u, 512u, 32u * VT(o))) return -41; o->h[h].stage = 0u; }
        return 1; }
    for (uint32_t h = tid; h < o->heads; h += SC3_PPG_HVX) { uint8_t *w = o->vtcm + h * few_size(o); uint32_t *st = &o->h[h].stage; const size_t c = h * (32u * VT(o)), kq = KEY(o, h) * 128u;
        if (*st == 3u) continue;
        left++;
        if (*st == 0u) { /* the first of the thread's heads that has not begun; its load is the next to land */
            if (!atomic_load_explicit(&o->ready, memory_order_acquire)) return 0;
            if (o->past && o->past->n) for (uint32_t i = 0; i < PASTS(o); i++) { const struct sc3_gdn_lazy *z = o->past + i; if (!z->n) continue; if (EVERY(o)) { l2f(z->del[0] + kq, 512u, 16384u, z->n); l2f(z->k[0] + h * 64u, 256u, 8192u, z->n); } else { l2f(z->del[0] + c, 512u, 16384u, z->n); l2f(z->k[0] + kq, 512u, 8192u, z->n); } }
            l2f(o->k + kq, 256u, 2u * o->qs, n); l2f(o->q + kq, 256u, 2u * o->qs, n); l2f(o->v + c, 64u * VT(o), 2u * o->qs, n); if (!EVERY(o)) l2f(o->z + c, 256u, 2u * o->qs, n);
            SC3_PPG_PART(o->pf, tid, SC3_PPG_D_IN, rc = gg_pop_timeout(r, 2000000ull)); if (rc <= 0) return -41;
            SC3_PPG_PART(o->pf, tid, SC3_PPG_D_PREP, BY(o, few_in, o, w, h, n));
            if (o->past && o->past->n && !HOLD(o) && !gg_push2d(r, (dma_addr_t)(uintptr_t)STATE(o, h), (dma_addr_t)(uintptr_t)(w + FS), 512u, 512u, 512u, 32u * VT(o))) return -41;
            if (o->load && o->load(o->arg, r, tid) < 0) return -41; /* behind the state on its way out, before the outputs */
        } else { if (atomic_load_explicit(&o->h[h].done, memory_order_acquire) != *st) continue;
            if (*st == 1u) { if (o->next) *st = 2u; /* nothing to come behind it */ SC3_PPG_PART(o->pf, tid, SC3_PPG_D_SOLVE, BY(o, few_mid, o, w, h, n));
                if (EVERY(o)) { /* 128 bytes a token, through the cache as they are read: nothing but states moves by DMA here */ for (uint32_t i = 0; i < n / EVERY(o); i++) *(HVX_Vector *)(o->out + (size_t)i * o->os + c) = ((const HVX_Vector *)(w + few_v(o)))[i]; }
                else if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->out + c), (dma_addr_t)(uintptr_t)(w + few_v(o)), 64u * VT(o), 64u * VT(o), 2u * o->os, n)) return -41; }
            else { SC3_PPG_PART(o->pf, tid, SC3_PPG_D_UPD, BY(o, few_end, o, w, h, n)); if (!gg_push2d(r, (dma_addr_t)(uintptr_t)STATE(o, h), (dma_addr_t)(uintptr_t)(w + FS), 512u, 512u, 512u, 32u * VT(o))) return -41; } }
        if (++*st < 3u) { RELEASE(&o->h[h].want); atomic_store_explicit(&o->h[h].want, *st, memory_order_release); }
        return 1; }
    if (left) return 0;
    SC3_PPG_PART(o->pf, tid, SC3_PPG_D_BACK, while ((rc = gg_pop_timeout(r, 2000000ull)) > 0) ;);
    return rc < 0 ? -41 : 2;
}
#endif
int sc3_ppg_poll(struct sc3_ppg *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
#ifdef SC3_PP_SMALL
    if (SC3_PPG_SMALL(o->M)) return few_poll(o, r, tid);
#endif
    if (tid == SC3_PPG_HVX) return hmx_step(o);
    gg_dmpoll();
    const uint32_t nc = (o->M + T - 1u) / T; uint32_t left = 0;
    for (uint32_t i = 0; i < o->heads; i++) {
        const uint32_t h = (o->th[tid].next + i) % o->heads, was = atomic_load_explicit(&o->h[h].busy, memory_order_acquire); uint8_t *w = o->vtcm + h * SC3_PPG_HEAD;
        if (was == 2u) continue;
        left++; uint32_t z = 0u;
        if (was || atomic_load_explicit(&o->h[h].want, memory_order_relaxed) != atomic_load_explicit(&o->h[h].done, memory_order_relaxed)) continue;
        if (h && !atomic_load_explicit(&o->ready, memory_order_acquire)) continue; /* head 0 writes the scale and the gate's table */
        if (!atomic_compare_exchange_strong_explicit(&o->h[h].busy, &z, 1u, memory_order_acquire, memory_order_relaxed)) continue;
        if (atomic_load_explicit(&o->h[h].want, memory_order_relaxed) != atomic_load_explicit(&o->h[h].done, memory_order_acquire) || !can(o, h)) { atomic_store_explicit(&o->h[h].busy, 0u, memory_order_release); continue; }
        const uint32_t c = o->h[h].chunk, t0 = c * T, n = le(T, o->M - t0); uint32_t fin = 0u; rc = 0;
        if (o->h[h].stage == BEGIN) {
            if (h == 0u) { *(HVX_Vector *)(o->vtcm + SC3_PPG_SCL) = Q6_V_vsplat_R(0x3C00); *(HVX_Vector *)(o->vtcm + SC3_PPG_SCL + 128u) = Q6_V_vzero(); gate_table(o->vtcm + SC3_PPG_SCL + 256u);
                asm volatile("syncht" ::: "memory"); atomic_store_explicit(&o->ready, 1u, memory_order_release); }
            for (uint32_t e = LK; e < LO && !rc; e++) rc = move(o, r, h, e, 0u);
            ask_state(o, h); SC3_PPG_PART(o->pf, tid, SC3_PPG_D_IN, BY(o, state_in, STATE(o, h), w)); o->h[h].stage = 0u;
        } else if (o->h[h].stage == 0u) { SC3_PPG_PART(o->pf, tid, SC3_PPG_D_PREP, prep(o, w, h, t0, n)); if (!(rc = move(o, r, h, LK, t0 + T))) rc = move(o, r, h, LQ, t0 + T); o->h[h].stage = 1u;
        } else if (o->h[h].stage == 1u) { SC3_PPG_PART(o->pf, tid, SC3_PPG_D_SOLVE, BY(o, solve, o, w, h, t0, n)); rc = move(o, r, h, LV, t0 + T); if (c + 1u == nc) ask_state(o, h); o->h[h].stage = 2u; }
#ifdef SC3_STEPS_MULTI
        else if (o->every) { SC3_PPG_PART(o->pf, tid, SC3_PPG_D_OUT, raw_outputs(o, w, h, t0, n)); rc = move(o, r, h, LO, t0);
            SC3_PPG_PART(o->pf, tid, SC3_PPG_D_UPD, update2(o, w, h)); o->h[h].stage = 0u; o->h[h].chunk = c + 1u;
            if (c + 1u == nc) { SC3_PPG_PART(o->pf, tid, SC3_PPG_D_BACK, state_out2(STATE(o, h), w)); fin = 2u; } }
#endif
        else { SC3_PPG_PART(o->pf, tid, SC3_PPG_D_OUT, outputs(o, w, h, t0, n, o->near + tid * SC3_PPG_NEAR_B)); if (!(rc = move(o, r, h, LO, t0))) rc = move(o, r, h, LZ, t0 + T);
            SC3_PPG_PART(o->pf, tid, SC3_PPG_D_UPD, BY(o, update, o, w, h)); o->h[h].stage = 0u; o->h[h].chunk = c + 1u;
            if (c + 1u == nc) { SC3_PPG_PART(o->pf, tid, SC3_PPG_D_BACK, BY(o, state_out, STATE(o, h), w)); fin = 2u; } }
        if (rc) return rc;
        if (o->h[h].stage) { RELEASE(&o->h[h].want); atomic_store_explicit(&o->h[h].want, 2u * c + o->h[h].stage, memory_order_release); }
        RELEASE(&o->h[h].busy); atomic_store_explicit(&o->h[h].busy, fin, memory_order_release);
        o->th[tid].next = h + 1u; return 1;
    }
    if (left) return 0;
    while ((rc = gg_pop_timeout(r, 2000000ull)) > 0) ; /* the thread's last outputs are in memory */
    return rc < 0 ? -41 : 2;
}
