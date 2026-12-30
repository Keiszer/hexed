/* See sc3_pp_att.h. */
#ifndef SC3_LOOP_SHIFT /* with SC3_ALIGN128 every function begins on a 128-byte line; 32 bytes of nop then keep the ends of these functions' long loops off such lines (sim-test/loop-starts.py --128) */
#ifdef SC3_ALIGN128
#define SC3_LOOP_SHIFT __asm__ __volatile__(".rept 8\n{ nop }\n.endr");
#else
#define SC3_LOOP_SHIFT
#endif
#endif
#include <string.h>
#include "sc3_pp_att.h"
#include "sc3_pp_hvx.h"
#include "elem_hvx.h"
#include "sc3_pp_hmx.h"
#include "sc3_kv_tiles.h"
#ifndef TILE
#define TILE 2048u
#endif
#define SYNC() asm volatile("syncht" ::: "memory")
#define PLACE(o, u) ((o)->vtcm + SC3_PPT_UNITS + (size_t)((u) % SC3_PPT_RING) * SC3_PPT_UNIT_B)
INL uint32_t get(struct sc3_ppt_at *a) { return atomic_load_explicit(&a->v, memory_order_acquire); }
INL void put(struct sc3_ppt_at *a, uint32_t v) { SYNC(); atomic_store_explicit(&a->v, v, memory_order_release); }
INL uint32_t bad(float f) { uint32_t b; memcpy(&b, &f, 4); return (b & 0x7F800000u) == 0x7F800000u; }
/* 2^z of 32 floats, z at most 0; below 2^-40 as 2^-40 */
INL HVX_Vector two_to_the(HVX_Vector z) {
    z = ADD(Q6_Vsf_vfmax_VsfVsf(z, fl(-40.0f)), fl(128.0f)); const HVX_Vector e = Q6_Vw_equals_Vsf(z), f = SUB(z, Q6_Vsf_equals_Vw(e));
    HVX_Vector p = ADD(MUL(f, fl(0.013534167781472206f)), fl(0.052011460065841675f)); p = ADD(MUL(p, f), fl(0.2414427548646927f)); p = ADD(MUL(p, f), fl(0.6930038332939148f)); p = ADD(MUL(p, f), fl(1.0000026226043701f));
    return Q6_Vw_vadd_VwVw(p, Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(e, Q6_V_vsplat_R(128)), 23));
}
/* exp(s - top) of 64 halves, s at most top, as halves (small ones as denormal numbers), in 16-bit integers: the scores are no finer than halves anyway. Off by at most 6e-4 of the value, about a half's own rounding */
struct expo { HVX_Vector far, up, k, low, a, b, c, eight, one, e13; };
INL struct expo expo_of(void) { return (struct expo){ Q6_Vh_vsplat_R(0x4D00) /* 20.0: e is 28 at most, so the shift below at most 15. From 16 on the instruction shifts the other way; halves end at 17.3 anyway */, Q6_Vh_vsplat_R(10 << 10), Q6_Vh_vsplat_R(14506) /* log2(e) - 1 */, Q6_Vh_vsplat_R(1023), Q6_Vh_vsplat_R(22712), Q6_Vh_vsplat_R(7699), Q6_Vh_vsplat_R(1372), Q6_Vh_vsplat_R(8), Q6_Vh_vsplat_R(2048), Q6_Vh_vsplat_R(13) }; }
#define M16(x, y) Q6_Vh_vmpy_VhVh_s1_rnd_sat(x, y)
INL HVX_Vector exp_of(HVX_Vector s, HVX_Vector top, const struct expo *c) {
    const HVX_Vector d = Q6_Vhf_vfmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(top, s)), c->far), n = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(d, c->up)); /* times 1,024 by the exponent; nothing becomes 1/32, which is 0 again */
    const HVX_Vector t = Q6_Vh_vadd_VhVh(n, M16(n, c->k)), e = Q6_Vh_vasr_VhR(t, 10), f = Q6_Vh_vasl_VhR(Q6_V_vand_VV(t, c->low), 5); /* 2^-(e + f), e up to 28 */
    const HVX_Vector y = M16(f, Q6_Vh_vsub_VhVh(c->a, M16(f, Q6_Vh_vsub_VhVh(c->b, M16(f, c->c))))), m = Q6_Vh_vsub_VhVh(c->one, Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(y, c->eight), 4)), z = Q6_Vh_vsub_VhVh(c->e13, e); /* m: 1,024 to 2,048 */
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(e, c->e13), Q6_Vh_vlsr_VhVh(m, Q6_Vh_vsub_VhVh(e, c->e13)), Q6_Vh_vadd_VhVh(m, Q6_Vh_vasl_VhR(z, 10)));
}
INL uint32_t ticks(void) { uint64_t t; __asm__ volatile("%0 = c31:30" : "=r"(t)); return (uint32_t)t; } /* as HAP_perf_get_qtimer_count */
static float small_exp(float x) { float z = x * 1.4426950409f; if (!(z > -120.0f)) return 0.0f; const int32_t e = (int32_t)z - (z < 0.0f); const float f = z - (float)e; float p = (((0.013534167781472206f * f + 0.052011460065841675f) * f + 0.2414427548646927f) * f + 0.6930038332939148f) * f + 1.0000026226043701f; uint32_t b; memcpy(&b, &p, 4); b += (uint32_t)e << 23; memcpy(&p, &b, 4); return p; }
/* a value that is no number; the error says where: -551 queries, -552 keys, -553 gates, -554 values, -555 a score, -556 a sum that is not above 0 */
#define NOT_FINITE(n) (-550 - (n))
/* ---- norms, positions, gates ---- */
/* n vectors of floats, 64 to 512 numbers, through a Walsh-Hadamard matrix: sums of all with signs, sqrt(their count) times too large. For keys that get packed and the queries that meet them: products of two
 * such rows stay what they were, and a few large numbers no longer take the codes from the others under their scale (llama.cpp turns both, too) */
static __attribute__((noinline)) void spread(HVX_Vector *y, uint32_t n) {
    for (uint32_t s = n / 2u; s >= 2u; s /= 2u) for (uint32_t i = 0; i < n; i++) if (!(i & s)) { const HVX_Vector a = y[i], b = y[i + s]; y[i] = ADD(a, b); y[i + s] = SUB(a, b); }
    for (uint32_t i = 0; i < n; i += 2u) { HVX_Vector a = y[i], b = y[i + 1u]; for (int r = 0; r < 6; r++) { const HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -4); a = ADD(Q6_V_lo_W(p), Q6_V_hi_W(p)); b = SUB(Q6_V_lo_W(p), Q6_V_hi_W(p)); } y[i] = a; y[i + 1u] = b; }
}
/* a head's hd halves -> normalized, times w (w NULL: neither), the first rot of them turned, times f; even: 1 / sqrt(hd) to spread them, or 0. 0: not finite */
static __attribute__((noinline)) int norm_turn(__fp16 *x, const float *w, const float *cs, uint32_t hd, uint32_t rot, float eps, float f, float even, HVX_Vector *y) {
    const uint32_t n = hd / 32u, h = rot / 64u; HVX_Vector s = Q6_V_vzero(); const HVX_Vector *g = (const HVX_Vector *)w; HVX_Vector *d = (HVX_Vector *)x;
    for (uint32_t i = 0; i < n; i += 2u) { const HVX_VectorPair p = wide(d[i / 2u]); y[i] = Q6_V_lo_W(p); y[i + 1u] = Q6_V_hi_W(p); s = ADD(s, ADD(MUL(y[i], y[i]), MUL(y[i + 1u], y[i + 1u]))); }
    const float e = vsum(s); if (bad(e)) return 0; if (even != 0.0f) f *= even; const HVX_Vector c = fl(w ? f / __builtin_sqrtf(e / (float)hd + eps) : f);
    if (w) for (uint32_t i = 0; i < n; i++) y[i] = MUL(MUL(y[i], c), g[i]); else for (uint32_t i = 0; i < n; i++) y[i] = MUL(y[i], c);
    const HVX_UVector *co = (const HVX_UVector *)cs, *si = co + h;
    for (uint32_t i = 0; i < h; i++) { const HVX_Vector a = y[i], b = y[i + h], u = co[i], v = si[i]; y[i] = SUB(MUL(a, u), MUL(b, v)); y[i + h] = ADD(MUL(a, v), MUL(b, u)); }
    if (even != 0.0f) spread(y, n);
    for (uint32_t i = 0; i < n; i += 2u) d[i / 2u] = pack(y[i], y[i + 1u]);
    return 1;
}
#define SC3_KIT_DOT
#include "sc3_pp_att_kit.h"
/* few tokens: every head by itself, query heads first, and the gates' weights fetched ahead (128 KB for 16 heads of width 2,048) */
#define PARTS(o) ((o)->M < SC3_PPT_HVX ? (o)->H + ((o)->reads ? 0u : (o)->G) : 1u)
static int norm_token(struct sc3_ppt *o, uint32_t i, uint32_t tid) {
    const uint32_t n = PARTS(o), t = i / n, k = i % n, h0 = n > 1u ? le(k, o->H) : 0u, h1 = n > 1u ? le(k + 1u, o->H) : o->H, g0 = n > 1u ? k - h0 : 0u, g1 = n > 1u ? k + 1u - h1 : o->G; if (n > 1u && o->gate == SC3_PPT_GATE_HEAD) for (uint32_t h = h0; h < h1; h++) l2f(o->gate_w + (size_t)h * o->W, 128u, 128u, o->W / 32u);
    HVX_Vector *y = (HVX_Vector *)(o->vtcm + SC3_PPT_UNITS + tid * 4096u); const float *cs = o->rope + (size_t)t * o->rot;
    for (uint32_t h = h0; h < h1; h++) if (!norm_turn(o->q + (size_t)t * o->qs + h * o->hd, o->q_norm, cs, o->hd, o->rot, o->eps, o->scale, o->even, y)) return NOT_FINITE(1);
    if (o->reads) goto gates;
    for (uint32_t g = g0; g < g1; g++) if (!norm_turn(o->k + ((size_t)t * o->G + g) * o->hd, o->k_norm, cs, o->hd, o->rot, o->eps, 1.0f, o->even, y)) return NOT_FINITE(2);
    if (o->v_norm) { HVX_Vector *one = y + 16; for (uint32_t i = 0; i < o->hd / 32u; i++) one[i] = fl(1.0f); /* y takes 512 floats at most, half of the thread's place */
        for (uint32_t g = g0; g < g1; g++) if (!norm_turn((__fp16 *)o->v + ((size_t)t * o->G + g) * o->hd, (const float *)one, cs, o->hd, 0u, o->eps, 1.0f, 0.0f, y)) return NOT_FINITE(4); }
gates:
    if (o->gate == SC3_PPT_GATE_HEAD) for (uint32_t h = h0; h < h1; h++) { const float z = dot(o->x + (size_t)t * o->W, o->gate_w + (size_t)h * o->W, o->W); if (bad(z)) return NOT_FINITE(3); o->gates[t * 32u + h] = z >= 0.0f ? 1.0f / (1.0f + small_exp(-z)) : small_exp(z) / (1.0f + small_exp(z)); }
    if (o->gate == SC3_PPT_GATE_VALUE) { const HVX_Vector e = Q6_Vh_vsplat_R(0x7FFF), *z = (const HVX_Vector *)(o->z + (size_t)t * o->qs); HVX_Vector m = Q6_V_vzero(); for (uint32_t i = h0 * o->hd / 64u; i < h1 * o->hd / 64u; i++) m = Q6_Vh_vmax_VhVh(m, Q6_V_vand_VV(z[i], e)); for (uint32_t r = 64u; r > 1u; r /= 2u) m = Q6_Vh_vmax_VhVh(m, Q6_V_vror_VR(m, r)); if ((Q6_R_vextract_VR(m, 0) & 0xFFFF) >= 0x7C00) return NOT_FINITE(3); }
    return 1;
}
/* the batch's rows of block b into the cache, which is then written back: chunks are loaded by DMA */
/* where block b of 32 positions lies in a plane, in blocks */
INL uint32_t rows_of(const struct sc3_ppt *o) { return o->wrap ? o->wrap : o->seq_max; }
INL uint32_t slot_of(const struct sc3_ppt *o, uint32_t b) { return o->wrap ? b % (o->wrap / 32u) : b; }
/* and a plane; value: 0 keys, 1 values */
INL uint64_t plane_of(const struct sc3_ppt *o, uint32_t value) { return SC3_PPT_PLANE(rows_of(o), o->hd, o->kind[value]); }
INL uint64_t block_at(const struct sc3_ppt *o, uint32_t value, uint32_t g, uint32_t b) { return g * plane_of(o, value) + (uint64_t)slot_of(o, b) * (o->hd / 32u) * o->tile[value]; }
/* position c of a block. Values: every other half of one line a tile, tiles `step` lines apart. 0: a value is not finite */
INL int store_values(HVX_Vector *restrict b, const uint16_t *restrict v, uint32_t c, uint32_t n, uint32_t step) {
    HVX_Vector top = Q6_V_vzero(); const HVX_Vector *q = (const HVX_Vector *)v, mag = Q6_Vh_vsplat_R(0x7FFF), keep = Q6_V_vsplat_R(c & 1u ? 0x0000FFFF : (int32_t)0xFFFF0000u); b += c / 2u;
    for (uint32_t t = 0; t < n; t += 2u) { const HVX_Vector x = q[t / 2u]; const HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(x); HVX_Vector l = Q6_V_lo_W(w), h = Q6_V_hi_W(w); if (c & 1u) { l = Q6_Vw_vasl_VwR(l, 16); h = Q6_Vw_vasl_VwR(h, 16); }
        b[t * step] = Q6_V_vor_VV(Q6_V_vand_VV(b[t * step], keep), l); b[(t + 1u) * step] = Q6_V_vor_VV(Q6_V_vand_VV(b[(t + 1u) * step], keep), h); top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(x, mag)); }
    for (int r = 64; r >= 2; r >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, r));
    return ((uint32_t)Q6_R_vextract_VR(top, 0) & 0xFFFFu) < 0x7C00u;
}
#define SC3_KIT_KEYS
#include "sc3_pp_att_kit.h"
static int store_block(struct sc3_ppt *o, uint32_t b, uint32_t g0, uint32_t g1) { /* the key/value heads g0 to g1 - 1 */
    const uint32_t n = o->hd / 32u, p0 = b * 32u < o->pos ? o->pos : b * 32u, p1 = le(b * 32u + 32u, o->pos + o->M), kk = o->kind[0], vk = o->kind[1], kn = n * o->tile[0], vn = n * o->tile[1];
    const uint32_t l0 = p0 % 32u / 2u, l1 = (p1 - 1u) % 32u / 2u + 1u; /* of a tile of values, only these lines change; of keys, all, and of packed tiles */
    for (uint32_t g = g0; g < g1; g++) {
        uint8_t *kt = o->kc + block_at(o, 0u, g, b), *vt = o->vc + block_at(o, 1u, g, b);
        l2f(kt, 128u, 128u, kn / 128u); if (vk) l2f(vt, 128u, 128u, vn / 128u); else l2f(vt + l0 * 128u, (l1 - l0) * 128u, TILE, n);
        for (uint32_t p = p0; p < p1; p++) { const uint32_t c = p % 32u; const uint16_t *k = (const uint16_t *)(o->k + ((size_t)(p - o->pos) * o->G + g) * o->hd), *v = (const uint16_t *)(o->v + ((size_t)(p - o->pos) * o->G + g) * o->hd);
            if (!kk) store_keys((uint16_t *)kt, k, c, n); else if (!pack_key(kt, o->tile[0], k, c, n, kk, 0)) return NOT_FINITE(2);
            if (!(vk ? pack_value(vt, o->tile[1], v, c, n, vk, 0) : store_values((HVX_Vector *)vt, v, c, n, 16u))) return NOT_FINITE(4); }
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)kt, kn, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        if (vk) qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)vt, vn, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        else for (uint32_t t = 0; t < n; t++) qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)vt + (size_t)t * TILE + l0 * 128u), (l1 - l0) * 128u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
    return 1;
}
/* one token's keys into their block in VTCM, with vectors alone: single loads and stores are slow there */
static __attribute__((noinline)) void own_keys(HVX_Vector *restrict kt, const uint32_t *restrict k, uint32_t c, uint32_t n) { SC3_LOOP_SHIFT
    static const int32_t iota[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    const HVX_VectorPred at = Q6_Q_vcmp_eq_VwVw(*(const HVX_Vector *)iota, Q6_V_vsplat_R(c)); for (uint32_t i = 0; i < 16u * n; i++) kt[i] = Q6_V_vmux_QVV(at, Q6_V_vsplat_R(k[i]), kt[i]);
}
/* until this many of the thread's transfers have landed */
#define ALL_SENT(o, tid) ((o)->th[tid].gone + (o)->th[tid].sent)
static int landed(struct sc3_ppt *o, dma_ring *r, uint32_t tid, uint32_t upto) { for (; (int32_t)(upto - o->th[tid].gone) > 0; o->th[tid].gone++, o->th[tid].sent--) if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; return 0; }
/* the token's row of keys or values of head g into the packed tiles, which have just landed in the ends of those at t; a copy of them goes back to memory */
static int own_packed(struct sc3_ppt *o, dma_ring *r, uint32_t tid, uint32_t g, uint32_t value, uint8_t *t, uint32_t far) {
    const uint32_t n = o->hd / 32u, b = o->tile[value], c = o->pos % 32u; const uint16_t *x = (const uint16_t *)((value ? o->v : o->k) + (size_t)g * o->hd); uint8_t *p = t + TILE - b, *d = o->vtcm + o->back + (size_t)(2u * g + value) * SC3_PPT_BACK_B(o->hd);
    if (!(value ? pack_value(p, far, x, c, n, o->kind[1], 1) : pack_key(p, far, x, c, n, o->kind[0], 1))) return NOT_FINITE(value ? 4 : 2);
    for (uint32_t i = 0; i < n; i++) for (uint32_t j = 0; j < b; j += 128u) *(HVX_UVector *)(d + (size_t)i * b + j) = *(const HVX_UVector *)(p + (size_t)i * far + j); /* 64 bytes too many; the next tile, or nothing, lies there */
    SYNC(); if (!gg_push2d(r, (dma_addr_t)(uintptr_t)((value ? o->vc : o->kc) + block_at(o, value, g, o->pos / 32u)), (dma_addr_t)(uintptr_t)d, b, b, b, n)) return -41; o->th[tid].sent++; return 1;
}
/* key/value head g of one token: the row into the block, which has just landed at kt and vt, and the block back to memory. Tiles of values lie `step` lines apart */
static int own_store(struct sc3_ppt *o, dma_ring *r, uint32_t tid, uint32_t g, uint8_t *kt, uint8_t *vt, uint32_t step) {
    const uint32_t n = o->hd / 32u, c = o->pos % 32u, line = c / 2u * 128u; int rc;
    if (o->kind[0]) { if ((rc = own_packed(o, r, tid, g, 0u, kt, TILE)) < 0) return rc; }
    else { own_keys((HVX_Vector *)kt, (const uint32_t *)(o->k + (size_t)g * o->hd), c, n); SYNC(); if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->kc + block_at(o, 0u, g, o->pos / 32u)), (dma_addr_t)(uintptr_t)kt, TILE, TILE, TILE, n)) return -41; o->th[tid].sent++; }
    if (o->kind[1]) return own_packed(o, r, tid, g, 1u, vt, step * 128u);
    if (!store_values((HVX_Vector *)vt, (const uint16_t *)(o->v + (size_t)g * o->hd), c, n, step)) return NOT_FINITE(4);
    SYNC(); if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vc + block_at(o, 1u, g, o->pos / 32u) + line), (dma_addr_t)(uintptr_t)(vt + line), 128u, step * 128u, TILE, n)) return -41; o->th[tid].sent++; return 1;
}
/* ---- a unit ---- */
INL uint32_t row_of(const struct sc3_ppt *o, uint32_t u) { return o->r0 + u / o->each; }
INL uint32_t head_of(const struct sc3_ppt *o, uint32_t u) { return o->kv * o->each + u % o->each; }
static void queries(const struct sc3_ppt *o, uint32_t u) {
    const uint32_t t0 = row_of(o, u) * 32u, h = head_of(o, u), n = o->hd / 64u; HVX_Vector *t = (HVX_Vector *)(PLACE(o, u) + SC3_PPT_Q); const HVX_Vector z = Q6_V_vzero();
    for (uint32_t j = 0; j < 16u; j++) { const uint32_t a = t0 + 2u * j; const HVX_Vector *p = a < o->rows ? (const HVX_Vector *)(o->q + (size_t)a * o->rs + h * o->hs) : NULL, *q = a + 1u < o->rows ? (const HVX_Vector *)(o->q + (size_t)(a + 1u) * o->rs + h * o->hs) : NULL;
        for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(q ? q[i] : z, p ? p[i] : z, -2); t[32u * i + j] = Q6_V_lo_W(w); t[32u * i + 16u + j] = Q6_V_hi_W(w); } }
}
INL float vtop(HVX_Vector a) { for (int r = 64; r >= 4; r >>= 1) a = Q6_Vsf_vfmax_VsfVsf(a, Q6_V_vror_VR(a, r)); const int32_t i = Q6_R_vextract_VR(a, 0); float f; memcpy(&f, &i, 4); return f; }
/* scores of two tokens (even and odd halves) to weights exp(score - largest); lo to hi: the rows of the chunk they see. Blocks that both see whole go without masks, by the same arithmetic */
static __attribute__((noinline)) void soft_pair(HVX_Vector *v, uint32_t nb, const int32_t lo[2], const int32_t hi[2], float top[2], float sum[2]) { SC3_LOOP_SHIFT
    static const int32_t iota[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    const HVX_Vector l0 = Q6_V_vsplat_R(lo[0] - 1), l1 = Q6_V_vsplat_R(lo[1] - 1), h0 = Q6_V_vsplat_R(hi[0]), h1 = Q6_V_vsplat_R(hi[1]), none = Q6_Vh_vsplat_R(0xFBFF), i0 = *(const HVX_Vector *)iota, even = Q6_V_vsplat_R(0xFFFF), odd = Q6_V_vnot_V(even), abs = Q6_Vh_vsplat_R(0x7FFF); const struct expo c = expo_of();
    const int32_t lm = lo[0] > lo[1] ? lo[0] : lo[1], hm = hi[0] < hi[1] ? hi[0] : hi[1]; uint32_t fa = (uint32_t)(lm + 31) / 32u, fb = (uint32_t)hm / 32u; if (fb <= fa) fa = fb = nb; /* fa to fb: whole for both */
    HVX_Vector top2 = none, big = Q6_V_vzero(), s0 = big, s1 = big;
#define SEEN(b) const HVX_Vector at = Q6_Vw_vadd_VwVw(i0, Q6_V_vsplat_R((int32_t)(32u * (b)))), see = Q6_V_vor_VV(Q6_V_vand_QV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(at, l0), Q6_Q_vcmp_gt_VwVw(h0, at)), even), Q6_V_vand_QV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(at, l1), Q6_Q_vcmp_gt_VwVw(h1, at)), odd))
#define EDGE_TOP(b) { SEEN(b); const HVX_Vector x = v[16u * (b)]; top2 = Q6_Vhf_vfmax_VhfVhf(top2, Q6_V_vor_VV(Q6_V_vand_VV(x, see), Q6_V_vand_VV(none, Q6_V_vnot_V(see)))); big = Q6_Vh_vmax_VhVh(big, Q6_V_vand_VV(Q6_V_vand_VV(x, abs), see)); }
#define EDGE(b) { SEEN(b); const HVX_Vector e = Q6_V_vand_VV(exp_of(v[16u * (b)], t, &c), see); const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(e); s0 = Q6_Vqf32_vadd_Vqf32Vsf(s0, Q6_V_lo_W(w)); s1 = Q6_Vqf32_vadd_Vqf32Vsf(s1, Q6_V_hi_W(w)); v[16u * (b)] = e; }
    for (uint32_t b = 0; b < fa; b++) EDGE_TOP(b)
    for (uint32_t b = fa; b < fb; b++) { const HVX_Vector x = v[16u * b]; top2 = Q6_Vhf_vfmax_VhfVhf(top2, x); big = Q6_Vh_vmax_VhVh(big, Q6_V_vand_VV(x, abs)); }
    for (uint32_t b = fb; b < nb; b++) EDGE_TOP(b)
    for (int r = 64; r >= 4; r >>= 1) top2 = Q6_Vhf_vfmax_VhfVhf(top2, Q6_V_vror_VR(top2, r));
    for (int r = 64; r >= 2; r >>= 1) big = Q6_Vh_vmax_VhVh(big, Q6_V_vror_VR(big, r));
    const uint32_t both = (uint32_t)Q6_R_vextract_VR(top2, 0); __fp16 two[2]; memcpy(two, &both, 4); top[0] = two[0]; top[1] = two[1]; const HVX_Vector t = Q6_V_vsplat_R(both);
    if (((uint32_t)Q6_R_vextract_VR(big, 0) & 0xFFFFu) >= 0x7C00u) { sum[0] = sum[1] = __builtin_inff(); return; } /* integers would hide it: a score that is no number */
    for (uint32_t b = 0; b < fa; b++) EDGE(b)
    for (uint32_t b = fa; b < fb; b++) { const HVX_Vector e = exp_of(v[16u * b], t, &c); const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(e); s0 = Q6_Vqf32_vadd_Vqf32Vsf(s0, Q6_V_lo_W(w)); s1 = Q6_Vqf32_vadd_Vqf32Vsf(s1, Q6_V_hi_W(w)); v[16u * b] = e; }
    for (uint32_t b = fb; b < nb; b++) EDGE(b)
    sum[0] = vsum(Q6_Vsf_equals_Vqf32(s0)); sum[1] = vsum(Q6_Vsf_equals_Vqf32(s1));
#undef SEEN
#undef EDGE_TOP
#undef EDGE
}
#ifdef SC3_STEPS_MULTI
/* the same where a bit says which rows count: kp, a word a block for each of the two tokens. A sum of 0: none of the chunk. Blocks without any are not worked on */
static __attribute__((noinline)) void soft_kept(HVX_Vector *v, uint32_t nb, const uint32_t *kp[2], float top[2], float sum[2]) { SC3_LOOP_SHIFT
    static const uint32_t bit[32] __attribute__((aligned(128))) = { 1u, 1u << 1, 1u << 2, 1u << 3, 1u << 4, 1u << 5, 1u << 6, 1u << 7, 1u << 8, 1u << 9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15, 1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23, 1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31 };
    const HVX_Vector p = *(const HVX_Vector *)bit, zero = Q6_V_vzero(), none = Q6_Vh_vsplat_R(0xFBFF), abs = Q6_Vh_vsplat_R(0x7FFF), even = Q6_V_vsplat_R(0xFFFF), odd = Q6_V_vnot_V(even); const struct expo c = expo_of(); HVX_Vector top2 = none, big = zero, s0 = zero, s1 = zero;
#define KEPT(b) const HVX_Vector see = Q6_V_vor_VV(Q6_V_vand_QnV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R(kp[0][b]), p), zero), even), Q6_V_vand_QnV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R(kp[1][b]), p), zero), odd))
    for (uint32_t b = 0; b < nb; b++) { if (!(kp[0][b] | kp[1][b])) continue; KEPT(b); const HVX_Vector x = v[16u * b]; top2 = Q6_Vhf_vfmax_VhfVhf(top2, Q6_V_vor_VV(Q6_V_vand_VV(x, see), Q6_V_vand_VV(none, Q6_V_vnot_V(see)))); big = Q6_Vh_vmax_VhVh(big, Q6_V_vand_VV(Q6_V_vand_VV(x, abs), see)); }
    for (int r = 64; r >= 4; r >>= 1) top2 = Q6_Vhf_vfmax_VhfVhf(top2, Q6_V_vror_VR(top2, r));
    for (int r = 64; r >= 2; r >>= 1) big = Q6_Vh_vmax_VhVh(big, Q6_V_vror_VR(big, r));
    const uint32_t both = (uint32_t)Q6_R_vextract_VR(top2, 0); __fp16 two[2]; memcpy(two, &both, 4); top[0] = two[0]; top[1] = two[1]; const HVX_Vector t = Q6_V_vsplat_R(both);
    if (((uint32_t)Q6_R_vextract_VR(big, 0) & 0xFFFFu) >= 0x7C00u) { sum[0] = sum[1] = __builtin_inff(); return; }
    for (uint32_t b = 0; b < nb; b++) { if (!(kp[0][b] | kp[1][b])) { v[16u * b] = zero; continue; } KEPT(b); const HVX_Vector e = Q6_V_vand_VV(exp_of(v[16u * b], t, &c), see); const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(e); s0 = Q6_Vqf32_vadd_Vqf32Vsf(s0, Q6_V_lo_W(w)); s1 = Q6_Vqf32_vadd_Vqf32Vsf(s1, Q6_V_hi_W(w)); v[16u * b] = e; }
    sum[0] = vsum(Q6_Vsf_equals_Vqf32(s0)); sum[1] = vsum(Q6_Vsf_equals_Vqf32(s1));
#undef KEPT
}
static int soften_kept(const struct sc3_ppt *o, uint32_t u) {
    static const uint32_t nothing[SC3_PPT_BLK]; uint8_t *w = PLACE(o, u); HVX_Vector *v = (HVX_Vector *)(w + SC3_PPT_S); HVX_Vector meta[2]; float *top = (float *)meta, *sum = top + 32; const uint32_t t0 = row_of(o, u) * 32u;
    for (uint32_t j = 0; j < 16u; j++) { if (t0 + 2u * j >= o->rows) { sum[2u * j] = sum[2u * j + 1u] = 0.0f; continue; }
        const uint32_t *kp[2]; for (uint32_t i = 0; i < 2u; i++) { const uint32_t t = t0 + 2u * j + i; kp[i] = t < o->rows ? o->keep + (size_t)(o->few ? 0u : t) * o->kw + o->c0 / 32u : nothing; }
        soft_kept(v + j, o->nb, kp, top + 2u * j, sum + 2u * j); if (bad(sum[2u * j]) || bad(sum[2u * j + 1u])) return NOT_FINITE(5); }
    HVX_Vector *m = (HVX_Vector *)(w + SC3_PPT_META); m[0] = meta[0]; m[1] = meta[1]; return 1;
}
#define SOFTEN(o, u) ((o)->keep ? soften_kept(o, u) : soften(o, u))
#define ALL_ROWS(o) (!(o)->keep)
#else
#define SOFTEN(o, u) soften(o, u)
#define ALL_ROWS(o) 1
#endif
static int soften(const struct sc3_ppt *o, uint32_t u) {
    uint8_t *w = PLACE(o, u); HVX_Vector *v = (HVX_Vector *)(w + SC3_PPT_S); HVX_Vector meta[2]; float *top = (float *)meta, *sum = top + 32; /* cached; add_up gets them as vectors, see there */ const uint32_t t0 = row_of(o, u) * 32u; const int32_t len = (int32_t)(o->nb * 32u);
    for (uint32_t j = 0; j < 16u; j++) { int32_t lo[2], hi[2]; if (t0 + 2u * j >= o->rows) { sum[2u * j] = sum[2u * j + 1u] = 0.0f; continue; } /* no such tokens: add_up leaves them out */
        for (uint32_t i = 0; i < 2u; i++) { const uint32_t t = t0 + 2u * j + i; const int32_t p = (int32_t)(o->pos + (o->few ? 0u : t)) - (int32_t)o->c0; /* where the token itself stands in the chunk */
            hi[i] = t >= o->rows || p < 0 ? 0 : p + 1 < len ? p + 1 : len; lo[i] = o->window && p - (int32_t)o->window + 1 > 0 ? p - (int32_t)o->window + 1 : 0; if (lo[i] > hi[i]) lo[i] = hi[i]; }
        soft_pair(v + j, o->nb, lo, hi, top + 2u * j, sum + 2u * j);
        for (uint32_t i = 0; i < 2u; i++) { if (lo[i] == hi[i]) sum[2u * j + i] = 0.0f; else if (bad(sum[2u * j + i]) || !(sum[2u * j + i] > 0.0f)) return bad(sum[2u * j + i]) ? NOT_FINITE(5) : NOT_FINITE(6); } }
    HVX_Vector *m = (HVX_Vector *)(w + SC3_PPT_META); m[0] = meta[0]; m[1] = meta[1]; return 1;
}
/* what this chunk gives the unit's tokens, on the scale of the largest score so far */
static __attribute__((noinline)) void add_rows(HVX_Vector *restrict a, HVX_Vector *restrict b, const HVX_Vector *restrict t, uint32_t n, const float f[4]) {
    const HVX_Vector fa = fl(f[0]), fp = fl(f[1]), ga = fl(f[2]), gp = fl(f[3]), ka = Q6_V_vsplat_R(f[0] == 0.0f ? 0 : -1), kb = Q6_V_vsplat_R(f[2] == 0.0f ? 0 : -1); /* 0: nothing yet, and what lies there may be no number */
    for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[16u * i]); a[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vand_VV(a[i], ka), fa), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w), fp))); b[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vand_VV(b[i], kb), ga), Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w), gp))); }
}
static void add_up(struct sc3_ppt *o, uint32_t u) {
    const uint8_t *w = PLACE(o, u); HVX_Vector meta[2]; meta[0] = ((const HVX_Vector *)(w + SC3_PPT_META))[0]; meta[1] = ((const HVX_Vector *)(w + SC3_PPT_META))[1]; const float *top = (const float *)meta, *sum = top + 32; /* scalar reads from VTCM are slow */ const HVX_Vector *t = (const HVX_Vector *)(w + SC3_PPT_O); const uint32_t r = row_of(o, u), h = head_of(o, u), n = o->hd / 32u;
    float *acc = o->acc + ((size_t)r * o->heads + h) * 32u * o->hd, *best = o->best + ((size_t)r * o->heads + h) * 64u, *all = best + 32;
    for (uint32_t j = 0; j < 16u; j++) { float f[4];
        for (uint32_t i = 0; i < 2u; i++) { const uint32_t k = 2u * j + i; f[2u * i] = 1.0f; f[2u * i + 1u] = 0.0f; if (sum[k] <= 0.0f) continue;
            if (all[k] <= 0.0f) { f[2u * i] = 0.0f; f[2u * i + 1u] = 1.0f; best[k] = top[k]; all[k] = sum[k]; }
            else if (top[k] > best[k]) { const float e = small_exp(best[k] - top[k]); f[2u * i] = e; f[2u * i + 1u] = 1.0f; best[k] = top[k]; all[k] = all[k] * e + sum[k]; }
            else { const float e = small_exp(top[k] - best[k]); f[2u * i + 1u] = e; all[k] += sum[k] * e; } }
        if (f[1] != 0.0f || f[3] != 0.0f) add_rows((HVX_Vector *)acc + 2u * j * n, (HVX_Vector *)acc + (2u * j + 1u) * n, t + j, n, f); }
}
/* a head's result: its sums times f, and with GATE_VALUE times the sigmoid of its gates */
INL void gated(const struct sc3_ppt *o, HVX_Vector *d, const HVX_Vector *a, HVX_Vector f, uint32_t t, uint32_t h) {
    const uint32_t n = o->hd / 64u; if (o->gate != SC3_PPT_GATE_VALUE) { for (uint32_t i = 0; i < n; i++) d[i] = pack(MUL(a[2u * i], f), MUL(a[2u * i + 1u], f)); return; }
    const HVX_Vector *z = (const HVX_Vector *)(o->z + (size_t)t * o->rs + h * o->hs); for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair w = wide(z[i]); d[i] = pack(MUL(MUL(a[2u * i], f), elem_sigmoid_hvx(Q6_V_lo_W(w))), MUL(MUL(a[2u * i + 1u], f), elem_sigmoid_hvx(Q6_V_hi_W(w)))); }
}
static void finish_token(struct sc3_ppt *o, uint32_t t) {
    const uint32_t n = o->hd / 32u, k = t % 32u; for (uint32_t h = 0; h < o->heads; h++) { const size_t u = (size_t)(t / 32u) * o->heads + h; const HVX_Vector *a = (const HVX_Vector *)(o->acc + (u * 32u + k) * o->hd); HVX_Vector *d = (HVX_Vector *)(o->q + (size_t)t * o->rs + h * o->hs);
        const HVX_Vector f = fl((o->gate == SC3_PPT_GATE_HEAD ? o->gates[o->few ? h * o->rows + t : t * 32u + h] : 1.0f) / o->best[u * 64u + 32u + k]); gated(o, d, a, f, t, h); }
}
#include "sc3_pp_att_one.inc"
/* ---- order ---- */
INL uint32_t kind(const struct sc3_ppt *o, uint32_t p) { return p < 2u ? p : p < o->last ? (o->one ? SC3_PPT_ONE : SC3_PPT_LOAD + (p & 1u)) : p == o->last ? SC3_PPT_END : SC3_PPT_DONE; }
static void chunk_of(struct sc3_ppt *o, uint32_t p) { /* by the last thread before a LOAD */
    const uint32_t i = (p - 2u) / 2u, c = i % o->chunks, end = (o->pos + o->M + 31u) & ~31u; o->kv = i / o->chunks; o->c0 = o->first + c * SC3_PPT_BLK * 32u; o->nb = le(SC3_PPT_BLK, (end - o->c0) / 32u);
    const uint32_t ce = o->c0 + o->nb * 32u, rows = (o->rows + 31u) / 32u; o->r0 = o->c0 > o->pos ? (o->c0 - o->pos) / 32u : 0u; /* the first tokens that see a row of it, and with a window the last */
    uint32_t r1 = rows; if (o->window) { const uint32_t lim = ce - 1u + o->window; r1 = lim <= o->pos ? 0u : le(rows, (lim - o->pos + 31u) / 32u); }
    o->units = r1 > o->r0 ? (r1 - o->r0) * o->each : 0u;
}
#ifdef SC3_STEPS_MULTI
#define NO_ROT(o) 0 /* rot 0: positions change nothing, rope is not read */
#else
#define NO_ROT(o) !(o)->rot
#endif
int sc3_ppt_reset(struct sc3_ppt *o) {
    if (!o->qs) o->qs = o->H * o->hd;
    if (!o->M || o->M > 8192u || !o->H || !o->G || o->H > 64u || o->H % o->G || (o->hd != 64u && o->hd != 128u && o->hd != 256u && o->hd != 512u) || NO_ROT(o) || o->rot % 64u || o->rot > o->hd || o->vtcm_size < SC3_PPT_VTCM(o->hd) || o->pos > o->seq_max || o->M > o->seq_max - o->pos || o->seq_max % 32u || SC3_KV_K(o->kinds) >= SC3_KV_TILES || SC3_KV_V(o->kinds) >= SC3_KV_TILES) return -77;
    for (uint32_t i = 0; i < 2u; i++) { o->kind[i] = i ? SC3_KV_V(o->kinds) : SC3_KV_K(o->kinds); o->tile[i] = SC3_KV_TILE(o->kind[i]); }
    o->even = o->kind[0] && !o->plain ? 1.0f / __builtin_sqrtf((float)o->hd) : 0.0f;
    if (o->gate > SC3_PPT_GATE_HEAD || (o->gate == SC3_PPT_GATE_HEAD && (o->H > 32u || !o->x || !o->gate_w || !o->W || o->W % 64u)) || (o->gate == SC3_PPT_GATE_VALUE && !o->z) || o->qs < o->H * o->hd || o->qs % 64u || ((uintptr_t)o->z & 127u)) return -77;
    if (((uintptr_t)o->vtcm | (uintptr_t)o->q | (uintptr_t)o->k | (uintptr_t)o->v | (uintptr_t)o->q_norm | (uintptr_t)o->k_norm | (uintptr_t)o->x | (uintptr_t)o->gate_w | (uintptr_t)o->kc | (uintptr_t)o->vc | (uintptr_t)o->work) & 127u) return -77;
#ifdef SC3_STEPS_MULTI
    if (o->keep && (o->window || ((uintptr_t)o->keep & 127u) || o->kw % 32u || o->kw < (o->pos + o->M + 31u) / 32u)) return -77;
#endif
    o->each = o->H / o->G; o->rows = o->M; o->rs = o->qs; o->hs = o->hd; o->heads = o->H; /* a unit: 32 tokens of one query head */
    o->few = o->M == 1u && !o->apart && o->each >= (o->few_from ? o->few_from : SC3_PPT_FEW) && o->each <= 32u && o->vtcm_size >= SC3_PPT_FEW_VTCM(o->hd) && o->work_size >= SC3_PPT_WORK(o->each, o->G, o->hd);
    if (o->few) { o->rows = o->each; o->rs = o->hd; o->hs = o->each * o->hd; o->heads = o->G; o->each = 1u; } /* or the query heads of one key/value head, for one token */
    const uint32_t rows = (o->rows + 31u) / 32u, end = (o->pos + o->M + 31u) & ~31u; o->acc = (float *)o->work; o->best = o->acc + (size_t)rows * 32u * o->heads * o->hd; o->gates = o->best + (size_t)rows * o->heads * 64u; o->one = !o->few && ALL_ROWS(o) && o->M == 1u && o->vtcm_size >= SC3_PPT_ONE_VTCM && o->work_size >= SC3_PPT_ONE_WORK(o->pos, o->H, o->hd); if (!o->one) memset(o->best, 0, (size_t)rows * o->heads * 256u);
    o->first = o->window && o->pos + 1u > o->window ? (o->pos + 1u - o->window) & ~31u : 0u; o->chunks = (end - o->first + SC3_PPT_BLK * 32u - 1u) / (SC3_PPT_BLK * 32u); o->last = 2u + 2u * o->G * o->chunks;
    if (o->wrap && (o->wrap % 32u || !o->window || end - o->first > o->wrap)) return -77; /* a batch must not overwrite what its first token still sees */
    if (o->one) { o->last = 3u; o->gates = one_place(o, one_chunks(o), 0u); }
    o->back = o->few ? SC3_PPT_FEW_VTCM(o->hd) : SC3_PPT_ONE_VTCM; o->own = (o->one || o->few) && !o->late && (!o->kinds || (o->vtcm_size >= o->back && o->vtcm_size - o->back >= SC3_PPT_BACK(o->G, o->hd)));
    atomic_store(&o->err, 0); atomic_store(&o->phase.v, 0u); atomic_store(&o->here.v, 0u); atomic_store(&o->next.v, 0u); atomic_store(&o->take.v, 0u); o->score = o->sum = 0u; memset(o->th, 0, sizeof o->th); return 0;
}
void sc3_ppt_fail(struct sc3_ppt *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
/* the next unit of counter c, if its place in the ring has come to step k. Rounds of 5 steps: 0 free, 1 queries, 2 scores, 3 weights, 4 sums */
static int claim(struct sc3_ppt *o, struct sc3_ppt_at *c, uint32_t k, uint32_t *u) {
    uint32_t n = atomic_load_explicit(&c->v, memory_order_relaxed);
    while (n < o->units && get(&o->ring[n % SC3_PPT_RING]) == n / SC3_PPT_RING * 5u + k) if (atomic_compare_exchange_weak_explicit(&c->v, &n, n + 1u, memory_order_acq_rel, memory_order_relaxed)) { *u = n; return 1; }
    return 0;
}
static int run_vector(struct sc3_ppt *o) {
    uint32_t u; if (claim(o, &o->add, 4u, &u)) { add_up(o, u); put(&o->ring[u % SC3_PPT_RING], (u / SC3_PPT_RING + 1u) * 5u); return 1; }
    if (claim(o, &o->soft, 2u, &u)) { const int rc = SOFTEN(o, u); if (rc < 0) return rc; put(&o->ring[u % SC3_PPT_RING], u / SC3_PPT_RING * 5u + 3u); return 1; }
    if (claim(o, &o->prep, 0u, &u)) { queries(o, u); put(&o->ring[u % SC3_PPT_RING], u / SC3_PPT_RING * 5u + 1u); return 1; }
    return atomic_load_explicit(&o->add.v, memory_order_relaxed) >= o->units ? 2 : 0; /* what is left belongs to the threads that took it; the phase ends when they arrive */
}
/* where the chunk of phase p lies: with few queries the next one arrives beside the one at work */
INL uint8_t *room_of(const struct sc3_ppt *o, uint32_t p) { return o->vtcm + SC3_PPT_KV + (o->few && (p - 2u) / 2u % 2u ? 2u * SC3_PPT_KV_B(o->hd) : 0u); }
static int run_matrix(struct sc3_ppt *o) {
    const uint32_t n = o->hd / 32u; uint8_t *k = room_of(o, get(&o->phase)), *v = k + SC3_PPT_KV_B(o->hd), *bias = o->vtcm + SC3_PPT_BIAS; if (o->sum == o->units) return 2;
    if (o->sum < o->score && get(&o->ring[o->sum % SC3_PPT_RING]) == o->sum / SC3_PPT_RING * 5u + 3u) { uint8_t *w = PLACE(o, o->sum); hmx_mul(w + SC3_PPT_O, w + SC3_PPT_S, v, bias, 1u, n, o->nb); put(&o->ring[o->sum % SC3_PPT_RING], o->sum / SC3_PPT_RING * 5u + 4u); o->sum++; return 1; }
    if (o->score < o->units && get(&o->ring[o->score % SC3_PPT_RING]) == o->score / SC3_PPT_RING * 5u + 1u) { uint8_t *w = PLACE(o, o->score); hmx_mul(w + SC3_PPT_S, w + SC3_PPT_Q, k, bias, 1u, o->nb, n); put(&o->ring[o->score % SC3_PPT_RING], o->score / SC3_PPT_RING * 5u + 2u); o->score++; return 1; }
    return 0;
}
/* a thread's blocks of the chunk: keys as they lie, values strip by strip */
static int load_start(struct sc3_ppt *o, dma_ring *r, uint32_t tid, uint32_t p) {
    const uint32_t n = o->hd / 32u, i = (p - 2u) / 2u, c0 = o->first / 32u + i % o->chunks * SC3_PPT_BLK, nb = le(SC3_PPT_BLK, (o->pos + o->M + 31u) / 32u - c0), g = i / o->chunks, kb = o->tile[0], vb = o->tile[1]; uint8_t *k = room_of(o, p), *v = k + SC3_PPT_KV_B(o->hd);
    if (tid == 0u) { *(HVX_Vector *)(o->vtcm + SC3_PPT_BIAS) = Q6_V_vsplat_R(0x3C00); *(HVX_Vector *)(o->vtcm + SC3_PPT_BIAS + 128u) = Q6_V_vzero(); }
    for (uint32_t b = tid; b < nb; b += SC3_PPT_HVX) { /* packed tiles to the ends of theirs */
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(k + (size_t)b * n * TILE + TILE - kb), (dma_addr_t)(uintptr_t)(o->kc + block_at(o, 0u, g, c0 + b)), kb, kb, TILE, n) || !gg_push2d(r, (dma_addr_t)(uintptr_t)(v + (size_t)b * TILE + TILE - vb), (dma_addr_t)(uintptr_t)(o->vc + block_at(o, 1u, g, c0 + b)), vb, vb, nb * TILE, n)) return -41; o->th[tid].sent += 2u; }
    o->th[tid].ahead = p; return 0;
}
static int load_blocks(struct sc3_ppt *o, dma_ring *r, uint32_t tid, uint32_t p) {
    if (o->th[tid].ahead != p && load_start(o, r, tid, p)) return -41; const uint32_t t0 = ticks();
    if (landed(o, r, tid, ALL_SENT(o, tid))) return -41; o->th[tid].wait += ticks() - t0;
    const uint32_t i = (p - 2u) / 2u, b = o->pos / 32u - o->c0 / 32u, n = o->hd / 32u; uint8_t *k = room_of(o, p), *v = k + SC3_PPT_KV_B(o->hd);
    if (o->own && !o->reads && i % o->chunks == o->chunks - 1u && b % SC3_PPT_HVX == tid) { /* the token's own block came to this thread */
        const int rc = own_store(o, r, tid, i / o->chunks, k + (size_t)b * n * TILE, v + (size_t)b * TILE, o->nb * 16u); if (rc < 0) return rc; }
    if (o->kinds) for (uint32_t j = tid; j < o->nb; j += SC3_PPT_HVX) { open_tiles(k + (size_t)j * n * TILE, n, 16u, o->kind[0], 1); open_tiles(v + (size_t)j * TILE, n, o->nb * 16u, o->kind[1], 0); }
    return 2;
}
static int step(struct sc3_ppt *o, dma_ring *r, uint32_t tid, uint32_t p) {
    const uint32_t k = kind(o, p); if (tid == SC3_PPT_HVX) return k == SC3_PPT_RUN ? run_matrix(o) : 2;
    if (k == SC3_PPT_LOAD) return o->units || o->few ? load_blocks(o, r, tid, p) : 2;
    if (k == SC3_PPT_RUN) { if (o->few && p + 1u < o->last && o->th[tid].ahead != p + 1u && load_start(o, r, tid, p + 1u)) return -41; return run_vector(o); }
    if (k == SC3_PPT_ONE) return one_step(o, r, tid);
    if (k == SC3_PPT_NORM) { /* one token's first chunk or pieces may come now; if its row is to be stored in memory first, only what that does not change */
        if (o->few && (o->own || o->chunks > 1u) && o->th[tid].ahead != 2u && load_start(o, r, tid, 2u)) return -41;
        if (o->one && one_fill(o, r, tid, !o->own)) return -41; }
    if (k == SC3_PPT_END && landed(o, r, tid, ALL_SENT(o, tid))) return -41; /* the token's row is in memory before anybody can ask for it */
    const uint32_t i = atomic_fetch_add_explicit(&o->next.v, 1u, memory_order_relaxed);
    if (k == SC3_PPT_NORM) return i < o->M * PARTS(o) ? norm_token(o, i, tid) : 2;
    if (k == SC3_PPT_STORE && o->reads) return 2;
    if (k == SC3_PPT_STORE && o->M == 1u) return i < o->G ? store_block(o, o->pos / 32u, i, i + 1u) : 2; /* one token: a head a thread */
    if (k == SC3_PPT_STORE) { const uint32_t b = o->pos / 32u + i; return b * 32u < o->pos + o->M ? store_block(o, b, 0u, o->G) : 2; }
    if (o->one) { if (i >= o->H) return 2; one_join(o, i); return 1; }
    if (i >= o->rows) return 2; finish_token(o, i); return 1;
}
int sc3_ppt_poll(struct sc3_ppt *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    uint32_t *p = &o->th[tid].phase, *there = &o->th[tid].there; const uint32_t now = get(&o->phase);
    if (*there) { if (now == *p) return 0; *p = now; *there = 0u; }
    if (kind(o, *p) == SC3_PPT_DONE) return 2;
    rc = step(o, r, tid, *p); if (rc < 0) { sc3_ppt_fail(o, rc); return rc; } if (rc != 2) return rc;
    *there = 1u; SYNC();
    if (atomic_fetch_add_explicit(&o->here.v, 1u, memory_order_acq_rel) == SC3_PPT_HVX) { /* the last one prepares the next phase */
        const uint32_t q = now + 1u + (now == SC3_PPT_NORM && o->own); /* no STORE */ atomic_store_explicit(&o->next.v, 0u, memory_order_relaxed); if (kind(o, q) == SC3_PPT_LOAD) { chunk_of(o, q); atomic_store_explicit(&o->prep.v, 0u, memory_order_relaxed); atomic_store_explicit(&o->soft.v, 0u, memory_order_relaxed); atomic_store_explicit(&o->add.v, 0u, memory_order_relaxed); for (uint32_t i = 0; i < SC3_PPT_RING; i++) atomic_store_explicit(&o->ring[i].v, 0u, memory_order_relaxed); o->score = o->sum = 0u; }
        atomic_store_explicit(&o->here.v, 0u, memory_order_relaxed); put(&o->phase, q);
    }
    return 1;
}
