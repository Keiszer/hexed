/* See sc3_pp_mat.h. */
#include <string.h>
#include <stddef.h>
#ifndef SC3_PPX_CTL
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif
#include "sc3_pp_mat.h"
#ifndef SC3_OLD_SHIFT /* before v81 some functions are longer (sc3_chip_old.h), and a long loop then ends on a 128-byte line: n * 32 bytes of nop in front (sim-test/loop-starts.py). Nothing on v81 */
#if defined SC3_ALIGN128 && __HVX_ARCH__ < 81
#define SC3_OLD_SHIFT(n) __asm__ __volatile__(".rept 8 * " #n "\n{ nop }\n.endr");
#else
#define SC3_OLD_SHIFT(n)
#endif
#endif
#if defined SC3_PP_INT && !defined SC3_PPX_CTL
#include "sc3_pp_hvx.h" /* INL, le, l2f, too */
#else
#define INL static inline __attribute__((always_inline))
#endif
#ifndef TILE
#define TILE 2048u
#endif
#ifndef SC3_PP_HVX_H
INL uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
#endif
INL uint32_t get(struct sc3_ppx_ctr *c) { return atomic_load_explicit(&c->v, memory_order_acquire); }
/* a chunk is chunk j = c % nc of pass p = c / nc; its strips and the pass's tokens */
INL uint32_t strips(const struct sc3_ppx *o, uint32_t c) { return le(o->nt, o->R / 32u - c % o->nc * o->nt); }
INL uint32_t rows(const struct sc3_ppx *o, uint32_t p) { return le(o->P, o->M - p * o->P); }
/* the activation buffer of pass p, and how many chunks must be multiplied before it is free */
#if defined SC3_STEPS && defined SC3_PP_INT
#define WIDE(o) ((o)->wide)
#define RAW_AT(o, c) ((o)->vtcm + SC3_PPX_RAW + (c) % SC3_PPX_NRAW * ((o)->wide ? SC3_PPX_WRAW_B : SC3_PPX_RAW_B))
#define BK_AT(o, c) ((o)->vtcm + ((o)->wide ? SC3_PPX_WBK + (c) % SC3_PPX_NF * 512u : SC3_PPX_BK(c)))
#define SW_AT(o, c) ((o)->vtcm + ((o)->wide ? SC3_PPX_WSW + (c) % SC3_PPX_KEEP * 256u : SC3_PPX_SW(c)))
#else
#define WIDE(o) 0
#define RAW_AT(o, c) ((o)->vtcm + SC3_PPX_RAW + (c) % SC3_PPX_NRAW * SC3_PPX_RAW_B)
#define BK_AT(o, c) ((o)->vtcm + SC3_PPX_BK(c))
#define SW_AT(o, c) ((o)->vtcm + SC3_PPX_SW(c))
#endif
INL uint32_t buf(const struct sc3_ppx *o, uint32_t p) { return o->one ? 0u : p & 1u; }
INL uint32_t free_at(const struct sc3_ppx *o, uint32_t p) { return o->one ? p * o->nc : p < 2u ? 0u : (p - 1u) * o->nc; }

#ifdef SC3_PPX_CTL
#include "ctl_shares.h" /* sim-test/ppmat: the order of the steps, without the data */
#else
INL void put(struct sc3_ppx_ctr *c, uint32_t v) { asm volatile("syncht" ::: "memory"); atomic_store_explicit(&c->v, v, memory_order_release); }
#define V(p) (*(HVX_Vector *)(p))
#ifndef SC3_PP_HVX_H
INL void l2f(const void *p, uint32_t bytes, uint32_t stride, uint32_t n) { Q6_l2fetch_AP((void *)(uintptr_t)p, ((uint64_t)stride << 32) | ((uint64_t)bytes << 16) | n); }
#endif
#include "sc3_pp_hmx.h"
#ifdef SC3_PP_INT
#include "sc3_pp_int.h"
#endif
/* ---- shares ---- */
/* The tokens of a pass as activation tiles, two at a time; missing ones of the last tile are zero. dma: load_pair has put them in place, still one after the other. 0: a value is not finite */
INL int act_rows(const struct sc3_ppx *o, uint32_t p, uint32_t tid, const int check, const int dma) {
    const uint32_t n = rows(o, p), kv = o->K / 64u, pairs = (n + 31u) / 32u * 16u; uint8_t *dst = o->vtcm + buf(o, p) * SC3_PPX_ACT_B; const __fp16 *x = o->x + (size_t)p * o->P * o->xs;
    const HVX_Vector z = Q6_V_vzero(), mag = Q6_Vh_vsplat_R(0x7FFF); HVX_Vector top = z;
    for (uint32_t q = tid; q < pairs; q += SC3_PPX_HVX) {
        const uint32_t r = 2u * q, nx = r + 2u * SC3_PPX_HVX; HVX_Vector *t = (HVX_Vector *)(dst + (size_t)(q / 16u) * (o->K / 32u) * TILE) + q % 16u;
        const HVX_Vector *a = r < n ? (const HVX_Vector *)(x + (size_t)r * o->xs) : NULL, *b = r + 1u < n ? (const HVX_Vector *)(x + (size_t)(r + 1u) * o->xs) : NULL;
        if (!dma && nx < n) l2f(x + (size_t)nx * o->xs, 128u, 128u, kv);
        if (!dma && nx + 1u < n) l2f(x + (size_t)(nx + 1u) * o->xs, 128u, 128u, kv);
        for (uint32_t c = 0; c < kv; c++, t += 32) { const HVX_Vector x0 = a ? dma ? t[0] : a[c] : z, x1 = b ? dma ? t[16] : b[c] : z; const HVX_VectorPair w = Q6_W_vshuff_VVR(x1, x0, -2); t[0] = Q6_V_lo_W(w); t[16] = Q6_V_hi_W(w);
            if (check) top = Q6_Vh_vmax_VhVh(top, Q6_Vh_vmax_VhVh(Q6_V_vand_VV(x0, mag), Q6_V_vand_VV(x1, mag))); }
    }
    if (check) { int16_t m[64] __attribute__((aligned(128))); V(m) = top; for (int i = 0; i < 64; i++) if (m[i] >= 0x7C00) return 0; }
    return 1;
}
#ifdef SC3_PP_INT
/* the same with 16-bit inputs; the threads leave each token's factor in kf */
static int act_int(struct sc3_ppx *o, uint32_t p, uint32_t tid) {
    const uint32_t n = rows(o, p), kv = o->K / 64u, dma = o->dma; uint8_t *dst = o->vtcm + buf(o, p) * SC3_PPX_ACT_B; const __fp16 *x = o->x + (size_t)p * o->P * o->xs; const HVX_Vector da = CV(turn_a[o->ord]), db = CV(turn_b[o->ord]), sgn = SGN16;
    for (uint32_t r = 2u * tid; r < n; r += 2u * SC3_PPX_HVX) {
        const uint32_t nx = r + 2u * SC3_PPX_HVX, two = r + 1u < n, sa = dma ? 32u : 1u; HVX_Vector *t = (HVX_Vector *)(dst + (size_t)(r / 32u) * (o->K / 32u) * TILE) + (r % 32u >> 1);
        const HVX_Vector *a = dma ? t : (const HVX_Vector *)(x + (size_t)r * o->xs), *b = !two ? a : dma ? t + 16 : (const HVX_Vector *)(x + (size_t)(r + 1u) * o->xs); HVX_Vector ta, tb, qa, qb;
        if (!dma && nx < n) l2f(x + (size_t)nx * o->xs, 128u, 128u, kv);
        if (!dma && nx + 1u < n) l2f(x + (size_t)(nx + 1u) * o->xs, 128u, 128u, kv);
        int_norm(a, sa, kv, &ta, &qa); int_norm(b, sa, kv, &tb, &qb); if (o->check && ((Q6_R_vextract_VR(ta, 0) & 0xFFFF) >= 0x7C00 || (Q6_R_vextract_VR(tb, 0) & 0xFFFF) >= 0x7C00)) return -55;
        const HVX_Vector ka = power(ta, qa), kb = power(tb, qb), fa = two_to(ka), fb = two_to(kb); o->kf[SC3_PPX_KF(p)][r] = (uint16_t)Q6_R_vextract_VR(back(ka), 0); o->kf[SC3_PPX_KF(p)][r + 1u] = (uint16_t)Q6_R_vextract_VR(back(kb), 0);
        #pragma clang loop unroll_count(2)
        for (uint32_t c = 0; c < kv; c++, t += 32) { const HVX_Vector u = Q6_V_vrdelta_VV(Q6_V_vdelta_VV(to16(a[c * sa], fa), da), db), v = Q6_V_vrdelta_VV(Q6_V_vdelta_VV(to16(b[c * sa], fb), da), db); const HVX_VectorPair w = Q6_W_vshuff_VVR(v, u, -64); t[0] = Q6_V_lo_W(w); t[16] = Q6_V_hi_W(w); }
        (void)sgn;
    }
    return 1;
}
#endif
static int act_share(struct sc3_ppx *o, uint32_t p, uint32_t tid) {
#ifdef SC3_PP_INT
    if (o->ints) return act_int(o, p, tid);
#endif
    return (o->dma ? o->check ? act_rows(o, p, tid, 1, 1) : act_rows(o, p, tid, 0, 1) : o->check ? act_rows(o, p, tid, 1, 0) : act_rows(o, p, tid, 0, 0)) ? 1 : -55;
}
/* tokens 2 q and 2 q + 1 of pass p to where they stand as activations: the first in the even tiles of the row, the second behind it. Returns how many transfers */
static int load_pair(const struct sc3_ppx *o, dma_ring *r, uint32_t p, uint32_t q) {
    const uint32_t k = le(2u, rows(o, p) - 2u * q); const __fp16 *x = o->x + ((size_t)p * o->P + 2u * q) * o->xs; uint8_t *t = o->vtcm + buf(o, p) * SC3_PPX_ACT_B + (size_t)(q / 16u) * (o->K / 32u) * TILE + q % 16u * 128u;
    for (uint32_t i = 0; i < k; i++) if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(t + i * TILE), (dma_addr_t)(uintptr_t)(x + (size_t)i * o->xs), 128u, 128u, 2u * TILE, o->K / 64u)) return -41;
    return (int)k;
}
#ifdef SC3_STEPS
/* Strips of some formats are no multiple of 128 bytes when K is none of 512 (756 at 1,792 inputs: 367.5 vectors). Then each begins on a vector of its own, GAP bytes behind the one before; a transfer with gaps takes rows below 64 KiB, so of wider strips each is a transfer of its own */
#define GAP(o) (0u - (o)->K / 32u * (o)->tb & 127u)
#define TILES_OK(m, K) (sc3_qk_tile_bytes(m) != 0u && (m) != 754u && (K) % 256u == 0u)
#else
#define GAP(o) 0u
#define TILES_OK(m, K) sc3_qk_tiles_ok(m, K)
#endif
/* how many transfers, or negative */
static int load_chunk(struct sc3_ppx *o, dma_ring *r, uint32_t c) {
    const uint32_t sb = o->K / 32u * o->tb, n = strips(o, c) * sb;
#ifdef SC3_STEPS
    if (GAP(o) && sb >> 16) { const uint32_t k = strips(o, c); const uint64_t w = o->w + (uint64_t)(c % o->nc) * o->nt * sb;
        for (uint32_t s = 0; s < k; s++) if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(RAW_AT(o, c) + s * (sb + GAP(o))), (dma_addr_t)(w + (uint64_t)s * sb), sb / 64u, sb / 64u, sb / 64u, 64u)) return -41;
        return (int)k; }
    if (GAP(o)) return gg_push2d(r, (dma_addr_t)(uintptr_t)(RAW_AT(o, c)), (dma_addr_t)(o->w + (uint64_t)(c % o->nc) * o->nt * sb), o->nt > 1u ? sb : sb / 64u, o->nt > 1u ? sb : sb / 64u, o->nt > 1u ? sb + GAP(o) : sb / 64u, o->nt > 1u ? strips(o, c) : 64u) ? 1 : -41;
#endif
    return gg_push2d(r, (dma_addr_t)(uintptr_t)(RAW_AT(o, c)), (dma_addr_t)(o->w + (uint64_t)(c % o->nc) * o->nt * sb), n / 64u, n / 64u, n / 64u, 64u) ? 1 : -41;
}
static int pop_one(struct sc3_ppx *o, dma_ring *r) { return gg_pop_timeout(r, 2000000ull) <= 0 ? -41 : 0; }
static void decode_share(struct sc3_ppx *o, uint32_t c, uint32_t tid) {
    const uint32_t b = strips(o, c) * (o->K / 256u);
    if (!WIDE(o) && c < SC3_PPX_HVX && c == tid) { V(o->vtcm + SC3_PPX_SCL) = Q6_V_vsplat_R(0x3C00); V(o->vtcm + SC3_PPX_SCL + 128u) = Q6_V_vzero(); }
#ifdef SC3_PP_INT
    if (o->ints) { const uint32_t ns = strips(o, c), first = c % (SC3_PPX_HVX * 8u) * o->nt % SC3_PPX_HVX; /* the strips go round the threads */
        for (uint32_t s = (tid + SC3_PPX_HVX - first) % SC3_PPX_HVX; s < ns; s += SC3_PPX_HVX) { float sc[32] __attribute__((aligned(128))); int32_t su[32] __attribute__((aligned(128)));
            SC3_QK_BYTES_ONE(o->mode, RAW_AT(o, c) + s * GAP(o), o->K, o->ord, s, o->vtcm + SC3_PPX_F16 + c % SC3_PPX_NF * SC3_PPX_F16_B, (float *)((uintptr_t)sc - s * 128u), (int32_t *)((uintptr_t)su - s * 128u));
            int_bank(BK_AT(o, c) + s * 256u, (HVX_Vector *)SW_AT(o, c) + s, su, sc, int_e(o->K), 1.0f); }
        return; }
#endif
#ifdef SC3_STEPS
    if (GAP(o)) { const uint32_t nb = o->K / 256u, q1 = b * (tid + 1u) / SC3_PPX_HVX; for (uint32_t q = b * tid / SC3_PPX_HVX; q < q1; ) { const uint32_t s = q / nb, e = le((s + 1u) * nb, q1); /* strip by strip */
            sc3_qk_tiles_f16(o->mode, RAW_AT(o, c) + s * GAP(o), o->K, NULL, q, e, o->vtcm + SC3_PPX_F16 + c % SC3_PPX_NF * SC3_PPX_F16_B); q = e; }
        return; }
#endif
    sc3_qk_tiles_f16(o->mode, RAW_AT(o, c), o->K, NULL, b * tid / SC3_PPX_HVX, b * (tid + 1u) / SC3_PPX_HVX, o->vtcm + SC3_PPX_F16 + c % SC3_PPX_NF * SC3_PPX_F16_B);
}
static void mul_chunk(struct sc3_ppx *o, uint32_t c) {
    const uint32_t p = c / o->nc;
#ifdef SC3_PP_INT
    if (o->ints) { hmx_int(o->vtcm + SC3_PPX_OUT + c % SC3_PPX_NO * SC3_PPX_OUT_B, o->vtcm + buf(o, p) * SC3_PPX_ACT_B, o->vtcm + SC3_PPX_F16 + c % SC3_PPX_NF * SC3_PPX_F16_B, BK_AT(o, c), (rows(o, p) + 31u) / 32u, strips(o, c), o->K / 32u); return; }
#endif
    hmx_mul(o->vtcm + SC3_PPX_OUT + c % SC3_PPX_NO * SC3_PPX_OUT_B, o->vtcm + buf(o, p) * SC3_PPX_ACT_B, o->vtcm + SC3_PPX_F16 + c % SC3_PPX_NF * SC3_PPX_F16_B, o->vtcm + SC3_PPX_SCL, (rows(o, p) + 31u) / 32u, strips(o, c), o->K / 32u);
}
static void out_share(struct sc3_ppx *o, uint32_t c, uint32_t tid) { /* two tokens at a time; a strip is half a vector of each */
    const uint32_t p = c / o->nc, n = rows(o, p), nt = strips(o, c); const uint8_t *src = o->vtcm + SC3_PPX_OUT + c % SC3_PPX_NO * SC3_PPX_OUT_B;
    __fp16 *y = o->y + (size_t)p * o->P * o->ys + (size_t)(c % o->nc) * o->nt * 32u;
#ifdef SC3_PP_INT
    if (o->ints) { const uint16_t *kf = o->kf[SC3_PPX_KF(p)]; HVX_Vector sd[4]; for (uint32_t s = 0; s < nt; s += 2u) sd[s / 2u] = two_strips((const HVX_Vector *)SW_AT(o, c) + s);
        for (uint32_t q = tid; q < (n + 1u) / 2u; q += SC3_PPX_HVX) { const uint32_t r = 2u * q; HVX_Vector *a = (HVX_Vector *)(y + (size_t)r * o->ys), *b = r + 1u < n ? (HVX_Vector *)(y + (size_t)(r + 1u) * o->ys) : NULL; const HVX_Vector *t = (const HVX_Vector *)(src + (size_t)(r / 32u) * nt * TILE) + (r % 32u >> 1), fa = Q6_Vh_vsplat_R(kf[r]), fb = Q6_Vh_vsplat_R(kf[r + 1u]);
            for (uint32_t s = 0; s < nt / 2u; s++, t += 32) { const HVX_VectorPair w = Q6_W_vdeal_VVR(t[16], t[0], -2); a[s] = real(Q6_V_lo_W(w), both(sd[s], fa)); if (b) b[s] = real(Q6_V_hi_W(w), both(sd[s], fb)); } }
        return; }
#endif
    for (uint32_t q = tid; q < (n + 1u) / 2u; q += SC3_PPX_HVX) {
        const uint32_t r = 2u * q; __fp16 *a = y + (size_t)r * o->ys, *b = r + 1u < n ? a + o->ys : NULL; const HVX_Vector *t = (const HVX_Vector *)(src + (size_t)(r / 32u) * nt * TILE) + (r % 32u >> 1); uint32_t s = 0;
        for (; s + 2u <= nt; s += 2u, t += 32, a += 64) { const HVX_VectorPair w = Q6_W_vdeal_VVR(t[16], t[0], -2); *(HVX_UVector *)a = Q6_V_lo_W(w); if (b) { *(HVX_UVector *)b = Q6_V_hi_W(w); b += 64; } }
        if (s < nt) { __fp16 h[64] __attribute__((aligned(128))); const HVX_VectorPair w = Q6_W_vdeal_VVR(Q6_V_vzero(), t[0], -2); V(h) = Q6_V_lo_W(w); memcpy(a, h, 64); if (b) { V(h) = Q6_V_hi_W(w); memcpy(b, h, 64); } }
    }
}
/* the second matrix: its product with the inputs of pass p, and a thread's share of the results */
static void mul_second(struct sc3_ppx *o, uint32_t p) {
#ifdef SC3_PP_INT
    if (o->ints) { hmx_int(o->out2, o->vtcm + buf(o, p) * SC3_PPX_ACT_B, o->w2, o->bank2, (rows(o, p) + 31u) / 32u, 2u, o->K / 32u);
        if (o->w3) hmx_int(o->out3, o->vtcm + buf(o, p) * SC3_PPX_ACT_B, o->w3, o->bank2 + 512u, (rows(o, p) + 31u) / 32u, 2u, o->K / 32u); return; }
#endif
    hmx_mul(o->out2, o->vtcm + buf(o, p) * SC3_PPX_ACT_B, o->w2, o->vtcm + SC3_PPX_SCL, (rows(o, p) + 31u) / 32u, 2u, o->K / 32u);
}
static void second_share(struct sc3_ppx *o, uint32_t p, uint32_t tid) {
    const uint32_t n = rows(o, p);
#ifdef SC3_PP_INT
    if (o->ints) { const HVX_Vector sd = two_strips((const HVX_Vector *)o->scale2), se = o->w3 ? two_strips((const HVX_Vector *)o->scale2 + 2) : sd; const uint16_t *kf = o->kf[SC3_PPX_KF(p)];
        for (uint32_t r = 2u * tid; r < n; r += 2u * SC3_PPX_HVX) { const HVX_Vector *t = (const HVX_Vector *)(o->out2 + (size_t)(r / 32u) * 2u * TILE) + (r % 32u >> 1); __fp16 *y = o->y2 + ((size_t)p * o->P + r) * o->ys2;
            const HVX_VectorPair w = Q6_W_vdeal_VVR(t[16], t[0], -2); HVX_Vector a = real(Q6_V_lo_W(w), both(sd, Q6_Vh_vsplat_R(kf[r]))), b = real(Q6_V_hi_W(w), both(sd, Q6_Vh_vsplat_R(kf[r + 1u])));
            if (o->w3) { const HVX_Vector *f = (const HVX_Vector *)(o->out3 + ((const uint8_t *)t - o->out2)); const HVX_VectorPair x = Q6_W_vdeal_VVR(f[16], f[0], -2); a = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, real(Q6_V_lo_W(x), both(se, Q6_Vh_vsplat_R(kf[r]))))); b = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b, real(Q6_V_hi_W(x), both(se, Q6_Vh_vsplat_R(kf[r + 1u]))))); }
            V(y) = a; if (r + 1u < n) V(y + o->ys2) = b; }
        return; }
#endif
    for (uint32_t r = 2u * tid; r < n; r += 2u * SC3_PPX_HVX) { const HVX_Vector *t = (const HVX_Vector *)(o->out2 + (size_t)(r / 32u) * 2u * TILE) + (r % 32u >> 1); HVX_Vector *y = (HVX_Vector *)(o->y2 + ((size_t)p * o->P + r) * o->ys2);
        const HVX_VectorPair w = Q6_W_vdeal_VVR(t[16], t[0], -2); y[0] = Q6_V_lo_W(w); if (r + 1u < n) *(HVX_Vector *)((__fp16 *)y + o->ys2) = Q6_V_hi_W(w); }
}
#endif
/* ---- the list ---- */
/* Tasks of every HVX thread for chunk c, in this order: 0 the activations of a pass (first chunk of a pass only), 1 unpack chunk c, 2 store
 * the results of chunk c - LAG. LAG more chunks at the end have only the last. */
#define NTASK 3u
INL uint32_t total(const struct sc3_ppx *o) { return o->np * o->nc; }
INL int all_past(struct sc3_ppx *o, uint32_t s) { for (uint32_t t = 0; t < SC3_PPX_HVX; t++) if (get(&o->prog[t]) <= s) return 0; return 1; }
/* a thread's transfers finish in the order it asked for them */
static int pop_to(struct sc3_ppx *o, dma_ring *r, uint32_t tid, uint32_t k) { int rc; while (o->th[tid].popped < k) { if ((rc = pop_one(o, r))) return rc; o->th[tid].popped++; } return 0; }
static int push_chunk(struct sc3_ppx *o, dma_ring *r, uint32_t tid, uint32_t c) { const int rc = load_chunk(o, r, c); if (rc < 0) return rc; o->th[tid].wq[c % SC3_PPX_NRAW] = o->th[tid].pushed += (uint32_t)rc; return 0; }
/* with dma: up to k more of the thread's pairs of pass p, whose buffer is free */
static int feed(struct sc3_ppx *o, dma_ring *r, uint32_t tid, uint32_t p, uint32_t k) {
    uint32_t *q = &o->th[tid].next[buf(o, p)];
    for (; k && 2u * *q < rows(o, p); k--, *q += SC3_PPX_HVX) { const int rc = load_pair(o, r, p, *q); if (rc < 0) return rc; o->th[tid].pushed += (uint32_t)rc; o->th[tid].in[buf(o, p)] = o->th[tid].pushed; }
    return 0;
}
#ifdef SC3_PP_INT
#if defined SC3_PP_PROF && !defined SC3_PPX_CTL
uint32_t sc3_pp_int_off;
#endif
#ifndef SC3_PP_INT_GDN /* 0: GDN's input matrix in half precision after all, 28 us per token slower. In integers it needs beta and alpha, the second matrix, in two digits: with one, KLD from llama.cpp rose by 0.0017 +- 0.0010 on eight texts, with two by 0.0006 +- 0.0006 */
#define SC3_PP_INT_GDN 1
#endif
int sc3_ppx_ints(uint32_t mode, uint32_t K, uint32_t R) { return (SC3_PP_INT_GDN || R != 12288u) && INT_ON(R == 12288u ? 4u : K == 4096u ? 8u : 16u) && K >= 256u && K <= SC3_QK_BYTES_K && R % 64u == 0u && (sc3_qk_bytes_ok(mode, K, 0u) || sc3_qk_bytes_ok(mode, K, 1u)); }
#endif
#ifdef SC3_STEPS
#define K_BAD(K) ((K) % 256u) /* nothing here needs a power of two */
#else
#define K_BAD(K) ((K) & ((K) - 1u))
#endif
#if defined SC3_STEPS && defined SC3_PP_INT
#define HALF_OK(o) && !(o)->half && ((o)->K <= 4096u || (o)->wide)
#else
#define HALF_OK(o)
#endif
#ifdef SC3_STEPS
#ifdef SC3_PP_INT
#define ODD(o) (o)->odd
#else
#define ODD(o) 0u
#endif
#endif
int sc3_ppx_reset(struct sc3_ppx *o, uint32_t vtcm_size) {
    const uint32_t kt = o->K / 32u; o->out = NULL; o->dma = 0u; o->w2 = NULL; o->one = 0u;
    if (!o->M || o->M > SC3_PPX_MAX_M || o->K < 256u || o->K > 8192u || K_BAD(o->K) || !o->R || o->R % 32u || o->R > 65536u || o->xs < o->K || o->ys < o->R || (o->xs | o->ys) % 64u || vtcm_size < SC3_PPX_VTCM) return -77;
    if (((uintptr_t)o->x | (uintptr_t)o->y | (uintptr_t)o->vtcm | (uintptr_t)o->w) & 127u || SC3_QK_ROW_SCALED(o->mode) || !TILES_OK(o->mode, o->K)) return -77;
    o->tb = sc3_qk_tile_bytes(o->mode); o->nt = le(le(8u, 256u / kt), SC3_PPX_RAW_B / (kt * o->tb)); if (!o->nt) return -77;
#ifdef SC3_STEPS
    if (GAP(o)) { const uint32_t sb = kt * o->tb; o->nt = sb >> 16 && ODD(o) ? 1u : le(o->nt, SC3_PPX_RAW_B / (sb + GAP(o))); if (!o->nt) return -77; }
#endif
#if defined SC3_STEPS && defined SC3_PP_INT
    if (sc3_qk_more && o->nt > 1u && o->nt % 2u && !o->odd && !o->half && o->ys % 64u == 0u && sc3_ppx_ints(o->mode, o->K, o->R)) o->nt--; /* integers take strips in pairs: at 1,152, 1,408, 1,536 and 2,560 inputs a chunk would have 7, 5, 5 and 3 */
    { const uint32_t sb = kt * o->tb; o->wide = o->K > 4096u && !o->half && sc3_ppx_ints(o->mode, o->K, o->R) && o->ys % 64u == 0u && vtcm_size >= SC3_PPX_WEND && 2u * (sb + GAP(o)) <= SC3_PPX_WRAW_B && (!GAP(o) || !(sb >> 16) || !o->odd); if (o->wide) o->nt = 2u; }
#endif
    o->P = le(SC3_PPX_MAX_P, SC3_PPX_ACT_B / (o->K * 64u) * 32u);
    o->np = (o->M + o->P - 1u) / o->P; o->nc = (o->R / 32u + o->nt - 1u) / o->nt;
    { const uint32_t half = o->nc > 1u ? o->nc / 2u : 1u; o->feed = (o->P / 2u / SC3_PPX_HVX + half) / half; } /* all of the next pass within half of this one */
#ifdef SC3_PP_INT
    o->ints = (uint32_t)(sc3_ppx_ints(o->mode, o->K, o->R) && o->nt % 2u == 0u && o->ys % 64u == 0u HALF_OK(o)); o->ord = !sc3_qk_bytes_ok(o->mode, o->K, 0u); o->bank2 = o->scale2 = o->w3 = NULL; o->out3 = NULL;
#endif
    atomic_store(&o->err, 0); atomic_store(&o->hmx.v, 0u);
    for (uint32_t i = 0; i < SC3_PPX_HVX; i++) atomic_store(&o->prog[i].v, 0u);
    for (uint32_t i = 0; i < SC3_PPX_NRAW; i++) atomic_store(&o->raw[i].v, 0u);
    memset(o->th, 0, sizeof o->th); for (uint32_t t = 0; t < SC3_PPX_HVX; t++) o->th[t].next[0] = o->th[t].next[1] = t;
    return 0;
}
void sc3_ppx_long(struct sc3_ppx *o) {
    const uint32_t P = le(2u * o->P, SC3_PPX_OUT_B / (o->nt * TILE) * 32u); if (o->nc < 3u || P <= o->P) return;
    o->one = 1u; o->P = P; o->np = (o->M + P - 1u) / P;
}
static int task(struct sc3_ppx *o, dma_ring *r, uint32_t tid, uint32_t s) { SC3_OLD_SHIFT(1)
    const uint32_t c = s / NTASK, k = s % NTASK, n = total(o), done = get(&o->hmx); uint32_t *sub = &o->th[tid].sub; int rc;
    if (k == 0u) { const uint32_t p = c / o->nc;
        if (c == 0u && tid < 2u && tid < n && (rc = push_chunk(o, r, tid, tid))) return rc; /* the first two; every later one is queued two chunks ahead */
        if (c == 0u && o->one && o->dma && (rc = feed(o, r, tid, 0u, ~0u))) return rc;
        if (c % o->nc != (o->one ? 2u : 0u) || c >= n) return 1; /* one buffer: when the results of the pass before are stored */
        if (done < free_at(o, p)) return 0; /* the buffer's last pass is multiplied */
        if (o->dma) { if ((rc = feed(o, r, tid, p, ~0u)) || (rc = pop_to(o, r, tid, o->th[tid].in[buf(o, p)]))) return rc; o->th[tid].next[buf(o, p)] = tid; }
        return act_share(o, p, tid); }
    if (k == 2u) { if (c < SC3_PPX_LAG || c - SC3_PPX_LAG >= n) return 1; if (done <= c - SC3_PPX_LAG) return 0;
        if (o->one && o->dma && c < n && c % o->nc == 1u && (rc = feed(o, r, tid, c / o->nc, ~0u))) return rc; /* the last chunk of the pass before is multiplied: load while its results are stored */
        if (o->out && (c - SC3_PPX_LAG) % o->nc < o->nout) o->out(o, c - SC3_PPX_LAG, tid); else out_share(o, c - SC3_PPX_LAG, tid);
        if (o->w2 && (c - SC3_PPX_LAG) % o->nc == o->nc - 1u) second_share(o, (c - SC3_PPX_LAG) / o->nc, tid);
        return 1; }
    if (c >= n) return 1;
    if (*sub == 0u) { const uint32_t a = c + 2u;
        if (a < n && a % SC3_PPX_HVX == tid) { if (a >= SC3_PPX_NRAW && !all_past(o, (a - SC3_PPX_NRAW) * NTASK + 1u)) return 0; if ((rc = push_chunk(o, r, tid, a))) return rc; }
        if (o->dma) { const uint32_t p = c / o->nc + 1u; if (p < o->np && done >= free_at(o, p) && (rc = feed(o, r, tid, p, o->feed))) return rc; }
        *sub = 1u; }
    if (*sub == 1u) { if (c % SC3_PPX_HVX == tid) { if ((rc = pop_to(o, r, tid, o->th[tid].wq[c % SC3_PPX_NRAW]))) return rc; put(&o->raw[c % SC3_PPX_NRAW], c + 1u); } *sub = 2u; }
    if (get(&o->raw[c % SC3_PPX_NRAW]) != c + 1u) return 0; /* its buffer is free: chunk c - LAG - 1 is stored, so everything before is multiplied */
    decode_share(o, c, tid); return 1;
}
static int hmx_task(struct sc3_ppx *o, uint32_t c) {
    if (c == total(o)) return 2;
    if (!all_past(o, c * NTASK + 1u)) return 0; /* unpacked; before that every thread has loaded the pass's activations and stored chunk c - LAG - 1, whose result buffer this one takes */
    if (o->one && c % o->nc < 2u && !all_past(o, (c - c % o->nc + 2u) * NTASK)) return 0; /* the activations come after two chunks of weights */
    mul_chunk(o, c); if (o->w2 && c % o->nc == o->nc - 1u) mul_second(o, c / o->nc); /* its results are stored two chunks later, before the next pass has as many */
    return 1;
}
void sc3_ppx_fail(struct sc3_ppx *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
uint32_t sc3_ppx_kind(const struct sc3_ppx *o, uint32_t tid) { static const uint8_t k[NTASK] = { SC3_PPX_T_ACT, SC3_PPX_T_DEC, SC3_PPX_T_OUT }; return tid == SC3_PPX_HVX ? SC3_PPX_T_HMX : k[o->th[tid].seq % NTASK]; }
int sc3_ppx_poll(struct sc3_ppx *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    uint32_t *s = &o->th[tid].seq;
    if (tid == SC3_PPX_HVX) { rc = hmx_task(o, *s); if (rc == 1) { ++*s; put(&o->hmx, *s); } return rc; }
    if (*s == (total(o) + SC3_PPX_LAG) * NTASK) return 2;
    rc = task(o, r, tid, *s);
    if (rc == 1) { o->th[tid].sub = 0u; ++*s; put(&o->prog[tid], *s); }
    else if (rc < 0) sc3_ppx_fail(o, rc);
    return rc;
}
#ifdef SC3_PXF
#include "sc3_pp_mat_few.inc"
#endif
