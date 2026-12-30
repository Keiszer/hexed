/* See sc3_pp_exps.h. */
#include <string.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "sc3_pp_elem.h"
#include "sc3_pp_mat.h"
#include "sc3_pp_exps.h"
#define TILE 2048u
#include "sc3_pp_hvx.h"
#include "sc3_pp_int.h"
#include "sc3_pp_act.h"
#define HVX SC3_PP_VEC
#define NF  SC3_PPS_NF
#define GET(a) atomic_load_explicit(&(a), memory_order_acquire)
#define ALL(o, what, v) ({ uint32_t t_ = 0; while (t_ < HVX && GET((o)->prog[t_].what) > (v)) t_++; t_ == HVX; }) /* has every thread done task v of that kind? */
INL uint32_t nup(const struct sc3_pps *o) { return o->ng + o->nu; }
/* the chunk with which gate and up of p begin, the one after them, the first of down, the one after that */
INL uint32_t up_from(const struct sc3_pps *o, uint32_t p) { return !o->turns ? p * o->nc : p ? nup(o) + (p - 1u) * o->nc : 0u; }
INL uint32_t up_to(const struct sc3_pps *o, uint32_t p) { return up_from(o, p) + nup(o); }
INL uint32_t down_from(const struct sc3_pps *o, uint32_t p) { return !o->turns ? up_to(o, p) : p + 1u == o->np ? o->np * o->nc - o->nd : up_to(o, p + 1u); } /* down of the last pass comes behind down of the one before it */
INL uint32_t down_to(const struct sc3_pps *o, uint32_t p) { return down_from(o, p) + o->nd; }
/* without turns: the chunk before which HID p and OUT p have their place */
INL uint32_t hid_at(const struct sc3_pps *o, uint32_t p) { return le(p * o->nc + nup(o) + NF, (p + 2u) * o->nc); }
INL uint32_t out_at(const struct sc3_pps *o, uint32_t p) { return le((p + 1u) * o->nc + NF, hid_at(o, p + 1u)); }
static uint32_t next_of(const struct sc3_pps *o, uint32_t tid) {
    const uint32_t c = o->th[tid].c, h = o->th[tid].hid, u = o->th[tid].out, end = c == o->np * o->nc;
    if (o->turns) { const uint32_t hm = GET(o->hmx.v);
        if (u < h && hm >= down_to(o, u)) return SC3_PPS_OUT;
        if (h < o->np && (end || h < o->th[tid].act) && hm >= up_to(o, h)) return SC3_PPS_HID;
        if (end) return h < o->np ? SC3_PPS_HID : u < o->np ? SC3_PPS_OUT : SC3_PPS_END;
        return o->th[tid].act < o->np && up_from(o, o->th[tid].act) == c ? SC3_PPS_ACT : SC3_PPS_DEC; }
    if (u < h && (end || out_at(o, u) <= c)) return SC3_PPS_OUT;
    if (h < o->np && (end || hid_at(o, h) <= c)) return SC3_PPS_HID;
    if (end) return SC3_PPS_END;
    return o->th[tid].act * o->nc == c ? SC3_PPS_ACT : SC3_PPS_DEC;
}
/* chunk c: which matrix (0 gate, 1 up, 2 down), its first strip, how many */
struct part { uint32_t p, m, s0, n; };
INL struct part part_of(const struct sc3_pps *o, uint32_t c) {
    uint32_t p = c / o->nc, j = c % o->nc;
    if (o->turns) { if (c < nup(o)) p = 0u, j = c; else { p = 1u + (c - nup(o)) / o->nc; j = (c - nup(o)) % o->nc; if (p == o->np) j += nup(o); if (j >= nup(o)) p--; } }
    const uint32_t m = j < o->ng ? 0u : j < nup(o) ? 1u : 2u, i = j - (m == 0u ? 0u : m == 1u ? o->ng : nup(o)), nt = o->nt[m == 2u], all = (m == 2u ? o->W : o->own) / 32u;
    return (struct part){ p, m, i * nt, le(nt, all - i * nt) };
}
INL void put(atomic_uint *c, uint32_t v) { asm volatile("syncht" ::: "memory"); atomic_store_explicit(c, v, memory_order_release); }
INL uint32_t inputs(const struct sc3_pps *o, uint32_t m) { return m == 2u ? o->F : o->W; }
INL uint32_t gap(const struct sc3_pps *o, uint32_t m) { return 0u - inputs(o, m) / 32u * o->tb[m] & 127u; } /* a strip begins on a vector */
INL uint8_t *raw_at(const struct sc3_pps *o, uint32_t c) { return o->vtcm + NF * SC3_PPS_F16_B + c % SC3_PPS_NRAW * SC3_PPS_RAW_B; }
INL uint8_t *f16_at(const struct sc3_pps *o, uint32_t c) { return o->vtcm + c % NF * SC3_PPS_F16_B; }
INL uint8_t *bank_at(const struct sc3_pps *o, uint32_t c) { return o->vtcm + o->at_bank + c % NF * SC3_PPS_NT * 256u; }
/* a vector a strip: every output's scale twice, as halves */
INL HVX_Vector *scales(const struct sc3_pps *o, uint32_t p, uint32_t m) { return (HVX_Vector *)(o->vtcm + o->at_scale) + p % SC3_PPS_KEEP * ((2u * o->F + o->W) / 32u) + m * (o->F / 32u); }
INL uint8_t *act_at(const struct sc3_pps *o, uint32_t p) { return o->vtcm + o->at_act + (p & 1u) * o->act_b; }
INL uint8_t *hid_place(const struct sc3_pps *o, uint32_t p) { return o->vtcm + o->at_hid + (p & 1u) * o->hid_b; }
INL uint8_t *gate_place(const struct sc3_pps *o, uint32_t p) { return o->vtcm + o->at_gate + (p & 1u) * o->hid_b; }
INL HVX_Vector *rows_at(const struct sc3_pps *o, uint32_t tid) { return (HVX_Vector *)(o->vtcm + o->at_rows + tid * 8u * (o->F > o->W ? o->F : o->W)); } /* four rows of halves */

/* two rows of halves, one vector after the other, to 16 bits as activations: vector r / 2 of the tiles of row d. As act_int() of sc3_pp_mat.c does it. 0: a value is not finite */
INL int to_tiles(const HVX_Vector *restrict a, const HVX_Vector *restrict b, uint32_t kv, uint32_t ord, HVX_Vector *restrict t, uint16_t k[2]) {
    const HVX_Vector da = CV(turn_a[ord]), db = CV(turn_b[ord]); HVX_Vector ta, tb, qa, qb; int_norm(a, 1u, kv, &ta, &qa); int_norm(b, 1u, kv, &tb, &qb);
    if ((Q6_R_vextract_VR(ta, 0) & 0xFFFF) >= 0x7C00 || (Q6_R_vextract_VR(tb, 0) & 0xFFFF) >= 0x7C00) return 0;
    const HVX_Vector ka = power(ta, qa), kb = power(tb, qb), fa = two_to(ka), fb = two_to(kb); k[0] = (uint16_t)Q6_R_vextract_VR(back(ka), 0); k[1] = (uint16_t)Q6_R_vextract_VR(back(kb), 0);
    #pragma clang loop unroll_count(2)
    for (uint32_t c = 0; c < kv; c++, t += 32) { const HVX_Vector u = Q6_V_vrdelta_VV(Q6_V_vdelta_VV(to16(a[c], fa), da), db), v = Q6_V_vrdelta_VV(Q6_V_vdelta_VV(to16(b[c], fb), da), db); const HVX_VectorPair w = Q6_W_vshuff_VVR(v, u, -64); t[0] = Q6_V_lo_W(w); t[16] = Q6_V_hi_W(w); }
    return 1;
}
/* results of two tokens, nv pairs of strips, as halves again */
INL void from_tiles(const HVX_Vector *restrict t, const HVX_Vector *restrict s, const uint16_t k[2], uint32_t nv, HVX_Vector *restrict a, HVX_Vector *restrict b) {
    const HVX_Vector fa = Q6_Vh_vsplat_R(k[0]), fb = Q6_Vh_vsplat_R(k[1]);
    #pragma clang loop unroll_count(2)
    for (uint32_t c = 0; c < nv; c++, t += 32) { const HVX_Vector sd = two_strips(s + 2u * c); const HVX_VectorPair w = Q6_W_vdeal_VVR(t[16], t[0], -2); a[c] = real(Q6_V_lo_W(w), both(sd, fa)); b[c] = real(Q6_V_hi_W(w), both(sd, fb)); }
}
/* a thread's pairs of tokens of pass p: they go round the threads */
#define PAIRS(o, p, tid, r) for (uint32_t r = 2u * (((tid) + (p)) % HVX); r < (o)->pass[p].n; r += 2u * HVX)
static __attribute__((noinline)) int pps_act_share(struct sc3_pps *o, uint32_t p, uint32_t tid) {
    const struct sc3_pps_pass *q = o->pass + p; const uint32_t *tok = o->list + q->first, kv = o->W / 64u; uint8_t *d = act_at(o, p);
    PAIRS(o, p, tid, r) { const uint32_t nx = r + 2u * HVX; const HVX_Vector *a = (const HVX_Vector *)(o->x + (size_t)tok[r] * o->W), *b = r + 1u < q->n ? (const HVX_Vector *)(o->x + (size_t)tok[r + 1u] * o->W) : a;
        if (nx < q->n) l2f(o->x + (size_t)tok[nx] * o->W, 128u, 128u, kv);
        if (nx + 1u < q->n) l2f(o->x + (size_t)tok[nx + 1u] * o->W, 128u, 128u, kv);
        if (!to_tiles(a, b, kv, o->ord[0], (HVX_Vector *)(d + (size_t)(r / 32u) * (o->W / 32u) * TILE) + (r % 32u >> 1), o->kx[p % SC3_PPS_KEEP] + r)) return -55; }
    return 0;
}
static __attribute__((noinline)) int hid_share(struct sc3_pps *o, uint32_t p, uint32_t tid) {
    const uint32_t n = o->pass[p].n, F = o->F, nv = F / 64u, own = o->own / 64u; HVX_Vector *const g0 = rows_at(o, tid), *const g1 = g0 + nv, *const u0 = g1 + nv, *const u1 = u0 + nv; const HVX_Vector *tab = (const HVX_Vector *)(o->vtcm + SC3_PPS_TAB);
    const uint32_t acts = own < nv ? (o->own + 127u) / 128u * 2u : nv;
    if (own < nv) for (uint32_t i = own; i < nv; i++) g0[i] = g1[i] = u0[i] = u1[i] = Q6_V_vzero();
    PAIRS(o, p, tid, r) { const size_t at = (size_t)(r / 32u) * (F / 32u) * TILE + (r % 32u >> 1) * 128u; HVX_Vector *h = (HVX_Vector *)(hid_place(o, p) + at); const uint16_t *k = o->kx[p % SC3_PPS_KEEP] + r;
        if (o->ng) { from_tiles((const HVX_Vector *)(gate_place(o, p) + at), scales(o, p, 0u), k, own, g0, g1); from_tiles(h, scales(o, p, 1u), k, own, u0, u1); }
        else from_tiles(h, scales(o, p, 1u), k, own, g0, g1);
        ACT_OF(o->act)(u0, g0, tab, acts); if (r + 1u < n) ACT_OF(o->act)(u1, g1, tab, acts);
        if (own < nv) for (uint32_t i = own; i < acts; i++) u0[i] = u1[i] = Q6_V_vzero();
        if (!to_tiles(u0, r + 1u < n ? u1 : u0, nv, o->ord[1], h, o->kh[p % SC3_PPS_KEEP] + r)) return -55; }
    return 0;
}
static __attribute__((noinline)) void out_share(struct sc3_pps *o, uint32_t p, uint32_t tid) {
    const struct sc3_pps_pass *q = o->pass + p; const uint32_t *tok = o->list + q->first, W = o->W, nv = W / 64u; const float *wg = o->wgt + q->first; HVX_Vector *const a = rows_at(o, tid), *const b = a + nv;
    PAIRS(o, p, tid, r) { const uint32_t nx = r + 2u * HVX;
        if (r < 2u * HVX) { l2f(o->sum + (size_t)tok[r] * W, 128u, 128u, 2u * nv); if (r + 1u < q->n) l2f(o->sum + (size_t)tok[r + 1u] * W, 128u, 128u, 2u * nv); }
        if (nx < q->n) l2f(o->sum + (size_t)tok[nx] * W, 128u, 128u, 2u * nv);
        if (nx + 1u < q->n) l2f(o->sum + (size_t)tok[nx + 1u] * W, 128u, 128u, 2u * nv);
        from_tiles((const HVX_Vector *)(o->vtcm + o->at_out + (size_t)(r / 32u) * (W / 32u) * TILE) + (r % 32u >> 1), scales(o, p, 2u), o->kh[p % SC3_PPS_KEEP] + r, nv, a, b);
        add_times((HVX_Vector *)(o->sum + (size_t)tok[r] * W), a, fl(wg[r]), nv); if (r + 1u < q->n) add_times((HVX_Vector *)(o->sum + (size_t)tok[r + 1u] * W), b, fl(wg[r + 1u]), nv); }
}
static int load_chunk(struct sc3_pps *o, dma_ring *r, uint32_t c, uint32_t tid) {
    const struct part q = part_of(o, c); const uint32_t sb = inputs(o, q.m) / 32u * o->tb[q.m], g = gap(o, q.m), n = q.n * sb; const dma_addr_t d = (dma_addr_t)(uintptr_t)raw_at(o, c), s = (dma_addr_t)(o->pass[q.p].w[q.m] + (uint64_t)q.s0 * sb);
    if (!(g ? gg_push2d(r, d, s, sb, sb, sb + g, q.n) : gg_push2d(r, d, s, n / 64u, n / 64u, n / 64u, 64u))) return -41;
    o->th[tid].wq[c % SC3_PPS_NRAW] = ++o->th[tid].pushed; return 0;
}
static __attribute__((noinline)) void dec_share(struct sc3_pps *o, uint32_t c, uint32_t tid) {
    const struct part q = part_of(o, c); const uint32_t K = inputs(o, q.m), first = (q.p % HVX * ((2u * o->own + o->W) / 32u % HVX) + (q.m ? q.m * (o->own / 32u) : 0u) + q.s0) % HVX; HVX_Vector *sw = scales(o, q.p, q.m) + q.s0; /* the strips of all chunks go round the threads */
    for (uint32_t s = (tid + HVX - first) % HVX; s < q.n; s += HVX) { float sc[32] __attribute__((aligned(128))); int32_t su[32] __attribute__((aligned(128)));
        SC3_QK_BYTES_ONE(o->mode[q.m], raw_at(o, c) + s * gap(o, q.m), K, o->ord[q.m == 2u], s, f16_at(o, c), (float *)((uintptr_t)sc - s * 128u), (int32_t *)((uintptr_t)su - s * 128u));
        int_bank(bank_at(o, c) + s * 256u, sw + s, su, sc, int_e(K), 1.0f); }
}
static void mul_chunk(struct sc3_pps *o, uint32_t c) {
    const struct part q = part_of(o, c); const uint32_t mt = (o->pass[q.p].n + 31u) / 32u; uint8_t *v = o->vtcm;
    if (q.m < 2u) hmx_int_to((q.m ? hid_place(o, q.p) : gate_place(o, q.p)) + q.s0 * TILE, act_at(o, q.p), f16_at(o, c), bank_at(o, c), mt, q.n, o->W / 32u, o->F / 32u);
    else hmx_int_to(v + o->at_out + q.s0 * TILE, hid_place(o, q.p), f16_at(o, c), bank_at(o, c), mt, q.n, o->F / 32u, o->W / 32u);
}
static int pop_to(struct sc3_pps *o, dma_ring *r, uint32_t tid, uint32_t k) { for (; o->th[tid].popped < k; o->th[tid].popped++) if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; return 0; }

int sc3_pps_plan(struct sc3_pps *o, uint32_t vtcm_size) {
    const uint32_t gated = o->act != SC3_PPC_RELU2, wide = o->F > o->W ? o->F : o->W; uint32_t at = SC3_PPS_TAB + 512u;
    if (o->W < 256u || o->W > 4096u || o->W % 256u || o->F < 256u || o->F > 4096u || o->F % 256u || !o->own || o->own > o->F || o->own % 64u || o->act > SC3_PPC_ACTS) return -77;
    o->ord[0] = !((!gated || sc3_qk_bytes_ok(o->mode[0], o->W, 0u)) && sc3_qk_bytes_ok(o->mode[1], o->W, 0u)); o->ord[1] = !sc3_qk_bytes_ok(o->mode[2], o->F, 0u);
    for (uint32_t m = !gated; m < 3u; m++) { const uint32_t K = m == 2u ? o->F : o->W, R = m == 2u ? o->W : o->own; if (SC3_QK_ROW_SCALED(o->mode[m]) || !sc3_ppx_ints(o->mode[m], K, R) || !sc3_qk_bytes_ok(o->mode[m], K, o->ord[m == 2u])) return -77;
        o->tb[m] = sc3_qk_tile_bytes(o->mode[m]); }
    o->nt[0] = o->nt[1] = SC3_PPS_NT;
    for (uint32_t m = !gated; m < 3u; m++) { const uint32_t kt = (m == 2u ? o->F : o->W) / 32u, sb = kt * o->tb[m], g = 0u - sb & 127u; uint32_t *nt = &o->nt[m == 2u]; *nt = le(*nt, le(256u / kt, SC3_PPS_RAW_B / (sb + g))) & ~1u; if (!*nt || (g && sb >> 16)) return -77; }
    o->nu = (o->own / 32u + o->nt[0] - 1u) / o->nt[0]; o->ng = gated ? o->nu : 0u; o->nd = (o->W / 32u + o->nt[1] - 1u) / o->nt[1]; o->nc = o->ng + o->nu + o->nd;
    o->at_bank = at; at += NF * SC3_PPS_NT * 256u; o->at_scale = at; at += SC3_PPS_KEEP * (2u * o->F + o->W) / 32u * 128u; o->at_rows = at; at += SC3_PP_VEC_MOST * 8u * wide; at = (at + TILE - 1u) & ~(TILE - 1u);
    const uint32_t row = 6u * o->W + (gated ? 4u : 2u) * (o->turns ? 2u : 1u) * o->F; if (vtcm_size < at) return -77; /* bytes a token */
    o->P = le(SC3_PPS_MAX_P, (vtcm_size - at) / row) & ~31u; if (!o->P) return -77;
    o->at_act = at; o->act_b = o->P * o->W * 2u; at += 2u * o->act_b; o->at_gate = at; o->hid_b = o->turns ? o->P * o->F * 2u : 0u; const uint32_t two = (o->turns ? 2u : 1u) * o->P * o->F * 2u; at += gated ? two : 0u; o->at_hid = at; at += two; o->at_out = at;
    return 0;
}
int sc3_pps_reset(struct sc3_pps *o) {
    if (!o->np || !o->pass || !o->list || !o->wgt || ((uintptr_t)o->x | (uintptr_t)o->sum | (uintptr_t)o->vtcm) & 127u || !o->x || !o->sum || !o->vtcm) return -77;
    for (uint32_t p = 0; p < o->np; p++) { const struct sc3_pps_pass *q = o->pass + p; if (!q->n || q->n > o->P || (!o->fetch && ((o->ng ? q->w[0] : 0u) | q->w[1] | q->w[2]) & 127u)) return -77; }
    atomic_store(&o->err, 0); atomic_store(&o->hmx.v, 0u); memset(o->th, 0, sizeof o->th); memset(o->prog, 0, sizeof o->prog); for (uint32_t i = 0; i < SC3_PPS_NRAW; i++) atomic_store(&o->raw[i].v, 0u);
    atomic_store(&o->here.v, o->fetch ? 0u : o->np); atomic_store(&o->busy, 0u); o->gone = 0u;
    gate_table(o->vtcm + SC3_PPS_TAB); return 0;
}
/* tells which passes have been read and asks for the next one, unless another thread is at it. 1: something came of it */
static int supply(struct sc3_pps *o) {
    /* never atomic_exchange: it writes 1 over 1 as well, and on the NPU such a write came after the holder's 0, so the lock stayed taken with nobody in it (NemoChonk, 2026-12-29) */
    uint32_t none = 0u; if (atomic_load_explicit(&o->busy, memory_order_relaxed) || !atomic_compare_exchange_strong_explicit(&o->busy, &none, 1u, memory_order_acquire, memory_order_relaxed)) return 0;
    const uint32_t h = GET(o->here.v), g0 = o->gone; uint32_t g = g0; int rc = 0;
    while (g < h && ALL(o, dec, down_to(o, g) - 1u)) o->spent(o->who, g++);
    o->gone = g;
    if (h < o->np && h - g < SC3_PPS_AHEAD) { uint64_t *w = o->pass[h].w; rc = o->fetch(o->who, h, w); if (!rc && ((o->ng ? w[0] : 0u) | w[1] | w[2]) & 127u) rc = -77; if (!rc) put(&o->here.v, h + 1u); rc = rc < 0 ? rc : !rc; }
    atomic_store_explicit(&o->busy, 0u, memory_order_release); return rc ? rc : g != g0;
}
INL int is_here(const struct sc3_pps *o, uint32_t c) { return GET(o->here.v) > part_of(o, c).p; }
static int hvx_step(struct sc3_pps *o, dma_ring *r, uint32_t tid) {
    const uint32_t kind = next_of(o, tid), c = o->th[tid].c, n = o->np * o->nc, hm = GET(o->hmx.v); int rc;
    if (kind == SC3_PPS_END) return 2;
    if (kind == SC3_PPS_ACT) { const uint32_t p = o->th[tid].act;
        if (o->turns && ((p > 1u && hm < up_to(o, p - 2u)) || (p >= SC3_PPS_KEEP && !ALL(o, hid, p - SC3_PPS_KEEP)))) return 0; /* its place is still read, or the factors there */
        if (p == 0u && o->th[tid].sub == 0u) { if (tid < 2u && !is_here(o, tid)) return 0; if (tid < 2u && tid < n && (rc = load_chunk(o, r, tid, tid)) != 0) return rc; o->th[tid].sub = 1u; } /* the first two; every later one is asked for two chunks ahead */
        if ((rc = pps_act_share(o, p, tid)) != 0) return rc;
        o->th[tid].sub = 0u; put(&o->prog[tid].act, ++o->th[tid].act); return 1; }
    if (kind == SC3_PPS_HID) { const uint32_t p = o->th[tid].hid; if (hm < up_to(o, p)) return 0;
        if ((rc = hid_share(o, p, tid)) != 0) return rc;
        put(&o->prog[tid].hid, ++o->th[tid].hid); return 1; }
    if (kind == SC3_PPS_OUT) { const uint32_t p = o->th[tid].out; if (hm < down_to(o, p)) return 0;
        out_share(o, p, tid); put(&o->prog[tid].out, ++o->th[tid].out); return 1; }
    if (o->th[tid].sub == 0u) { const uint32_t a = c + 2u;
        if (a < n && a % HVX == tid) { if (a >= SC3_PPS_NRAW && !ALL(o, dec, a - SC3_PPS_NRAW)) return 0; if (!is_here(o, a)) return 0; if ((rc = load_chunk(o, r, a, tid)) != 0) return rc; }
        o->th[tid].sub = 1u; }
    if (o->th[tid].sub == 1u) { if (c % HVX == tid) { if ((rc = pop_to(o, r, tid, o->th[tid].wq[c % SC3_PPS_NRAW])) != 0) return rc; put(&o->raw[c % SC3_PPS_NRAW].v, c + 1u); } o->th[tid].sub = 2u; }
    if (GET(o->raw[c % SC3_PPS_NRAW].v) != c + 1u || hm + NF <= c) return 0;
    const uint32_t of = part_of(o, c).p; if (of >= SC3_PPS_KEEP && !ALL(o, out, of - SC3_PPS_KEEP)) return 0; /* the scales there are still read */
    dec_share(o, c, tid); o->th[tid].sub = 0u; put(&o->prog[tid].dec, ++o->th[tid].c); return 1;
}
static int hvx_task(struct sc3_pps *o, dma_ring *r, uint32_t tid) { const int rc = hvx_step(o, r, tid); if (rc < 0 || rc == 2 || !o->fetch || GET(o->here.v) == o->np) return rc; const int s = supply(o); return s ? s : rc; }
static int hmx_task(struct sc3_pps *o) {
    const uint32_t c = o->th[HVX].c; if (c == o->np * o->nc) return 2;
    if (!ALL(o, dec, c)) return 0;
    const struct part q = part_of(o, c); if (q.m == 2u && q.s0 == 0u && (!ALL(o, hid, q.p) || (q.p && !ALL(o, out, q.p - 1u)))) return 0;
    mul_chunk(o, c); put(&o->hmx.v, ++o->th[HVX].c); return 1;
}
void sc3_pps_fail(struct sc3_pps *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
uint32_t sc3_pps_kind(const struct sc3_pps *o, uint32_t tid) { if (tid == HVX) return SC3_PPS_HMX; const uint32_t k = next_of(o, tid); return k == SC3_PPS_END ? SC3_PPS_WAIT : k; }
int sc3_pps_poll(struct sc3_pps *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    rc = tid == HVX ? hmx_task(o) : hvx_task(o, r, tid); if (rc < 0) sc3_pps_fail(o, rc);
    return rc;
}
