/* See sc3_pp_moe.h. */
#include "sc3_pp_hvx.h"
#include "sc3_pp_moe.h"
#include "sc3_qwen4_moe_opt.h"
#include "elem_hvx.h"
#define TILE 2048u
#define V(p) (*(HVX_Vector *)(p))
#define CV(p) (*(const HVX_Vector *)(p))
#define NCH 12u              /* chunks per pass: gate, up, down, 4 each */
#define NB  18u              /* tasks per pass: activations, 6 chunks, 4 outputs of the pass before, 6 chunks, hidden */
#define K_OUT 7u
#define K_HID 17u
INL uint32_t get(struct sc3_ppm_ctr *c) { return atomic_load_explicit(&c->v, memory_order_acquire); }
/* Whoever reads the count with get sees everything this thread stored before, vectors included; gg_push2d does the same for the transfer engine. The compiler
 * makes a plain store of memory_order_release, hence the instruction. Only what the matrix unit stores needs syncht, see hmx_mul. */
#define RELEASE(p) asm volatile("release(%0):at" :: "r"(p) : "memory")
INL void put(struct sc3_ppm_ctr *c, uint32_t v) { RELEASE(&c->v); atomic_store_explicit(&c->v, v, memory_order_release); }
/* every HVX thread has finished task s */
INL int all_past(struct sc3_ppm *o, uint32_t s) { for (uint32_t t = 0; t < SC3_PPM_HVX; t++) if (get(&o->prog[t]) <= s) return 0; return 1; }
INL uint32_t npa(const struct sc3_ppm *o) { return (o->M + SC3_PPM_ROWS - 1u) / SC3_PPM_ROWS; }
INL uint32_t s_sort(const struct sc3_ppm *o) { return 1u + 2u * (npa(o) + 1u); }
INL uint32_t s_dec(const struct sc3_ppm *o, uint32_t c) { const uint32_t j = c % NCH; return s_sort(o) + 1u + c / NCH * NB + 1u + j + (j >= 6u ? 4u : 0u); }
INL void add(struct sc3_ppm_ctr *c) { RELEASE(&c->v); atomic_fetch_add_explicit(&c->v, 1u, memory_order_acq_rel); }
#include "sc3_pp_gate.h"

#ifdef SC3_PP_INT
#define INTS(o) ((o)->ints)
#define NDEC(o) ((o)->nf)
#else
#define INTS(o) 0
#define NDEC(o) SC3_PPM_NF
#endif

/* ---- matrix unit ---- */
#ifndef SC3_PPM_SOFT_HMX
static void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *wgt, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) {
    const uint32_t loops = kt / 32u, rem = kt % 32u, rng = rem ? TILE * rem - 1u : 0u;
    asm volatile("bias = mxmem2(%0)" :: "r"(scl) : "memory");
    asm volatile("mxclracc.hf" ::: "memory"); /* once: storing a result clears the accumulator, and a clear per result costs 36 cycles */
    for (uint32_t m = 0; m < mt; m++) for (uint32_t n = 0; n < nt; n++) {
        const uint8_t *a = act + m * kt * TILE, *w = wgt + n * kt * TILE;
        for (uint32_t l = 0; l < loops; l++, a += 65536u, w += 65536u) asm volatile("{ activation.hf = mxmem(%0, %1):deep\n weight.hf = mxmem(%2, %1) }" :: "r"(a), "r"(65535u), "r"(w) : "memory");
        if (rem) asm volatile("{ activation.hf = mxmem(%0, %1):deep\n weight.hf = mxmem(%2, %1) }" :: "r"(a), "r"(rng), "r"(w) : "memory");
        asm volatile("mxmem(%0, %1):after.hf = acc" :: "r"(out + (m * nt + n) * TILE), "r"(0u) : "memory");
    }
    asm volatile("syncht" ::: "memory");
}
#else
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *wgt, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt); /* the simulator's stand-in */
#endif

/* ---- shares ---- */
/* tokens [first, first + n) as activation tiles, 2 rows at a time. Returns 1 if all values are finite; the matrix unit does not hand on
 * infinities or NaN, so its results cannot tell. */
static int act_share(const struct sc3_ppm *o, uint32_t first, uint32_t n, uint8_t *dst, uint32_t tid) {
    const uint32_t pairs = (n + 31u) / 32u * 16u; const HVX_Vector z = Q6_V_vzero(), mag = Q6_Vh_vsplat_R(0x7FFF); HVX_Vector top = z;
#define ROW(i) (o->x + (size_t)(first + (i)) * SC3_PPM_K)
    for (uint32_t p = tid; p < pairs; p += SC3_PPM_HVX) {
        const uint32_t r = 2u * p, nx = r + 2u * SC3_PPM_HVX; HVX_Vector *t = (HVX_Vector *)(dst + p / 16u * 64u * TILE) + p % 16u;
        const HVX_Vector *a = r < n ? (const HVX_Vector *)ROW(r) : NULL, *b = r + 1u < n ? (const HVX_Vector *)ROW(r + 1u) : NULL;
        if (nx < n) l2f(ROW(nx), 128u, 128u, 32u * le(2u, n - nx));
        for (uint32_t c = 0; c < 32u; c++, t += 32) { const HVX_Vector x0 = a ? a[c] : z, x1 = b ? b[c] : z; const HVX_VectorPair w = Q6_W_vshuff_VVR(x1, x0, -2); t[0] = Q6_V_lo_W(w); t[16] = Q6_V_hi_W(w);
            top = Q6_Vh_vmax_VhVh(top, Q6_Vh_vmax_VhVh(Q6_V_vand_VV(x0, mag), Q6_V_vand_VV(x1, mag))); }
    }
#undef ROW
    int16_t m[64] __attribute__((aligned(128))); V(m) = top; for (int i = 0; i < 64; i++) if (m[i] >= 0x7C00) return 0;
    return 1;
}
/* The inputs of a pass, first as plain rows: 32 tokens fill 64 tiles, row 16 h + i holding token 2 i + h. Rows without a token are zero.
 * Transfers cost time by number, hardly by size, so here and below what lies evenly spaced goes in one. */
static int load_rows(struct sc3_ppm *o, dma_ring *r, uint32_t p, uint32_t tid) {
    const uint32_t n = o->pass[p].n, *tok = o->list + o->pass[p].first; uint8_t *d = o->vtcm + (p & 1u) * SC3_PPM_ACT_B;
    for (uint32_t i = 2u * tid; i < (n + 31u) / 32u * 32u; i += 2u * SC3_PPM_HVX) { /* tokens i and i + 1: 16 rows apart, and in rising order */
        uint8_t *q = d + (size_t)(i / 32u * 32u + (i % 32u >> 1)) * 4096u; const uint32_t k = i < n ? le(2u, n - i) : 0u;
        for (uint32_t j = k; j < 2u; j++) for (int c = 0; c < 32; c++) ((HVX_Vector *)(q + j * 65536u))[c] = Q6_V_vzero();
        if (!k) continue;
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)q, (dma_addr_t)(uintptr_t)(o->x + (size_t)tok[i] * SC3_PPM_K), 4096u, k == 2u ? (tok[i + 1u] - tok[i]) * 4096u : 4096u, 65536u, k)) return -41;
        o->th[tid].pushed++;
    }
    o->th[tid].in[p & 1u] = o->th[tid].pushed; return 0;
}
/* Rows to tiles in place. As 32 x 32 vectors s[row][c], tile vector t[c][16 h + i] is half h of s[i][c] shuffled with s[i + 16][c]: the eight
 * vectors at (a, b), (b, a) and 16 further in either direction only depend on each other. 136 such groups for 32 tokens. */
struct group { HVX_Vector *q, *t; };
INL struct group next_group(HVX_Vector *s, uint32_t g, uint32_t *a, uint32_t *b) {
    s += (size_t)(g / 136u) * 1024u; const struct group r = { s + *a * 32u + *b, s + *b * 32u + *a };
    if (++*b == 16u) { if (++*a == 16u) *a = 0; *b = *a; }
    return r;
}
INL void turn_in(HVX_VectorPair w[4], struct group g, const int u) { /* u: -2, halves; -64: half vectors, for the bytes of sc3_pp_moe_int.inc */
    w[0] = Q6_W_vshuff_VVR(g.q[512], g.q[0], u); w[1] = Q6_W_vshuff_VVR(g.q[528], g.q[16], u); w[2] = Q6_W_vshuff_VVR(g.t[512], g.t[0], u); w[3] = Q6_W_vshuff_VVR(g.t[528], g.t[16], u);
}
INL void turn_out(struct group g, const HVX_VectorPair w[4]) {
    g.t[0] = Q6_V_lo_W(w[0]); g.t[16] = Q6_V_hi_W(w[0]); g.t[512] = Q6_V_lo_W(w[1]); g.t[528] = Q6_V_hi_W(w[1]);
    g.q[0] = Q6_V_lo_W(w[2]); g.q[16] = Q6_V_hi_W(w[2]); g.q[512] = Q6_V_lo_W(w[3]); g.q[528] = Q6_V_hi_W(w[3]);
}
static void turn_share(struct sc3_ppm *o, uint32_t p, uint32_t tid) {
    const uint32_t all = (o->pass[p].n + 31u) / 32u * 136u, g1 = all * (tid + 1u) / SC3_PPM_HVX; uint32_t g = all * tid / SC3_PPM_HVX, a = 0, b = g % 136u; HVX_Vector *s = (HVX_Vector *)(o->vtcm + (p & 1u) * SC3_PPM_ACT_B);
    const int u = INTS(o) ? -64 : -2; while (b >= 16u - a) { b -= 16u - a; a++; } b += a;
    for (; g + 2u <= g1; g += 2u) { const struct group x = next_group(s, g, &a, &b), y = next_group(s, g + 1u, &a, &b); HVX_VectorPair v[4], w[4]; turn_in(v, x, u); turn_in(w, y, u); turn_out(x, v); turn_out(y, w); }
    if (g < g1) { const struct group x = next_group(s, g, &a, &b); HVX_VectorPair v[4]; turn_in(v, x, u); turn_out(x, v); }
}
/* row r of a result of nt tiles a row */
INL HVX_Vector untile(const uint8_t *src, uint32_t nt, uint32_t r, uint32_t c) {
    const HVX_Vector *t = (const HVX_Vector *)(src + (r / 32u * nt + 2u * c) * TILE) + (r % 32u >> 1); const HVX_VectorPair w = Q6_W_vdeal_VVR(t[16], t[0], -2);
    return (r & 1u) ? Q6_V_hi_W(w) : Q6_V_lo_W(w);
}
static const int16_t ramp[64] __attribute__((aligned(128))) = { 255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240, 239, 238, 237, 236, 235, 234, 233, 232, 231, 230, 229, 228, 227, 226, 225, 224, 223, 222, 221, 220, 219, 218, 217, 216, 215, 214, 213, 212, 211, 210, 209, 208, 207, 206, 205, 204, 203, 202, 201, 200, 199, 198, 197, 196, 195, 194, 193, 192 };
#define ORDER(a, b) do { const HVX_Vector a_ = a; a = Q6_Vw_vmax_VwVw(a_, b); b = Q6_Vw_vmin_VwVw(a_, b); } while (0)
/* The eight largest of 256 scores, descending, the lower index first among equals, as the first eight words: the score as an ordered integer, then 255 - index. */
INL HVX_Vector top8(const HVX_Vector *l) {
    const HVX_Vector sg = Q6_Vh_vsplat_R(0x7FFF); HVX_Vector k[8], at = CV(ramp);
    #pragma unroll
    for (int i = 0; i < 4; i++) { const HVX_VectorPair p = Q6_W_vshuff_VVR(Q6_V_vxor_VV(l[i], Q6_V_vand_VV(Q6_Vh_vasr_VhR(l[i], 15), sg)), at, -2);
        k[2 * i] = Q6_V_lo_W(p); k[2 * i + 1] = Q6_V_hi_W(p); at = Q6_Vh_vsub_VhVh(at, Q6_Vh_vsplat_R(64)); }
    /* each lane's eight in order */
    ORDER(k[0], k[2]); ORDER(k[1], k[3]); ORDER(k[4], k[6]); ORDER(k[5], k[7]); ORDER(k[0], k[4]); ORDER(k[1], k[5]); ORDER(k[2], k[6]); ORDER(k[3], k[7]);
    ORDER(k[0], k[1]); ORDER(k[2], k[3]); ORDER(k[4], k[5]); ORDER(k[6], k[7]); ORDER(k[2], k[4]); ORDER(k[3], k[5]); ORDER(k[1], k[4]); ORDER(k[3], k[6]); ORDER(k[1], k[2]); ORDER(k[3], k[4]); ORDER(k[5], k[6]);
    #pragma unroll
    for (int r = 64; r >= 4; r >>= 1) { /* of two such lists the larger eight are max(a[i], b[7 - i]); twelve exchanges put them in order */
        HVX_Vector m[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) m[i] = Q6_Vw_vmax_VwVw(k[i], Q6_V_vror_VR(k[7 - i], r));
        #pragma unroll
        for (int i = 0; i < 4; i++) ORDER(m[i], m[i + 4]);
        ORDER(m[0], m[2]); ORDER(m[1], m[3]); ORDER(m[4], m[6]); ORDER(m[5], m[7]); ORDER(m[0], m[1]); ORDER(m[2], m[3]); ORDER(m[4], m[5]); ORDER(m[6], m[7]);
        #pragma unroll
        for (int i = 0; i < 8; i++) k[i] = m[i];
    }
#define FIRST(a, b, n) Q6_V_lo_W(Q6_W_vshuff_VVR(b, a, -(n))) /* the first n bytes of a, then of b */
    return FIRST(FIRST(FIRST(k[0], k[1], 4), FIRST(k[2], k[3], 4), 8), FIRST(FIRST(k[4], k[5], 4), FIRST(k[6], k[7], 4), 8), 16);
}
#define SWAP(v, n) Q6_V_vdelta_VV(v, Q6_Vb_vsplat_R(n)) /* neighbours of n bytes change places */
INL HVX_Vector sum8(HVX_Vector a) { a = ADD(a, SWAP(a, 4)); a = ADD(a, SWAP(a, 8)); return ADD(a, SWAP(a, 16)); } /* the sum of every eight words, in all of them */
INL void store_n(void *d, HVX_Vector v, uint32_t bytes) { if (bytes == 128u) *(HVX_UVector *)d = v; else { uint8_t b[128] __attribute__((aligned(128))); V(b) = v; memcpy(d, b, bytes); } }
INL HVX_Vector dot2k(const HVX_Vector *x, const HVX_Vector *g) { /* 32 floats whose sum is the product of 2,048 halves each */
    HVX_VectorPair p = HMUL(x[0], g[0]), q = HMUL(x[1], g[1]); HVX_Vector a = Q6_V_lo_W(p), b = Q6_V_hi_W(p), c = Q6_V_lo_W(q), d = Q6_V_hi_W(q);
    for (int i = 2; i < 32; i += 2) { p = HMUL(x[i], g[i]); q = HMUL(x[i + 1], g[i + 1]); a = QADD(a, Q6_V_lo_W(p)); b = QADD(b, Q6_V_hi_W(p)); c = QADD(c, Q6_V_lo_W(q)); d = QADD(d, Q6_V_hi_W(q)); }
    return SF(QADD(QADD(a, b), QADD(c, d)));
}
INL HVX_Vector halve(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair w = Q6_W_vdeal_VVR(b, a, -4); return ADD(Q6_V_lo_W(w), Q6_V_hi_W(w)); } /* sums of neighbours, a's first */
#ifdef SC3_PP_INT
static int rows_int(struct sc3_ppm *o, dma_ring *r, uint32_t t, uint32_t m, uint32_t tid); static int rows_out(struct sc3_ppm *o, dma_ring *r, uint32_t tid);
#endif
static int route_share(struct sc3_ppm *o, dma_ring *r, uint32_t p, uint32_t tid) { /* choice of every token of a routing pass, their softmax over the eight, and the shared gate */
    const uint32_t f = p * SC3_PPM_ROWS, n = le(SC3_PPM_ROWS, o->M - f), e = f + n * (tid + 1u) / SC3_PPM_HVX; const uint8_t *src = o->vtcm + SC3_PPM_LOG + (p & 1u) * SC3_PPM_LOG_B;
    HVX_Vector *g = (HVX_Vector *)(o->vtcm + SC3_PPM_GV + tid * 4096u), bad = Q6_V_vzero(); const HVX_Vector lim = Q6_V_vsplat_R(0x7C00);
    if (p == 0u) for (uint32_t c = 0; c < 32u; c++) g[c] = pack(((const HVX_Vector *)o->gate_vec)[2u * c], ((const HVX_Vector *)o->gate_vec)[2u * c + 1u]); /* the thread's own copy, as halves */
    for (uint32_t t = f + n * tid / SC3_PPM_HVX; t < e; t += 4u) { /* eight words a token */
        const uint32_t m = le(4u, e - t); HVX_Vector v[4], d[4];
        for (uint32_t i = 0; i < 4u; i++) {
            if (i >= m) { v[i] = v[0]; d[i] = d[0]; continue; }
            const HVX_Vector *x = (const HVX_Vector *)(o->x + (size_t)(t + i) * SC3_PPM_K); HVX_Vector l[4];
            if (t + i + 1u < e) l2f(x + 32, 128u, 128u, 32u);
            for (uint32_t c = 0; c < 4u; c++) l[c] = untile(src, 8u, t + i - f, c);
            v[i] = top8(l); d[i] = dot2k(x, g);
        }
        const HVX_Vector k = FIRST(FIRST(v[0], v[1], 32), FIRST(v[2], v[3], 32), 64), y = Q6_Vw_vasr_VwR(k, 16), h = Q6_V_vand_VV(Q6_V_vxor_VV(y, Q6_V_vand_VV(Q6_Vw_vasr_VwR(y, 31), Q6_V_vsplat_R(0x7FFF))), Q6_V_vsplat_R(0xFFFF));
        bad = Q6_Vw_vmax_VwVw(bad, Q6_V_vand_VV(h, lim));
        store_n(o->ids + (size_t)t * 8u, Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(255), Q6_V_vand_VV(k, Q6_V_vsplat_R(0xFFFF))), m * 32u);
        const HVX_Vector z = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(h)); HVX_Vector top = Q6_Vsf_vfmax_VsfVsf(z, SWAP(z, 4)); top = Q6_Vsf_vfmax_VsfVsf(top, SWAP(top, 8)); top = Q6_Vsf_vfmax_VsfVsf(top, SWAP(top, 16));
        const HVX_Vector ex = elem_exp2_hvx(MUL(SUB(z, top), fl(1.4426950409f))), s = sum8(ex), two = fl(2.0f); HVX_Vector q = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C3), s);
        for (int i = 0; i < 3; i++) q = MUL(q, SUB(two, MUL(s, q))); /* 1 / s */
        store_n(o->wgt + (size_t)t * 8u, MUL(ex, q), m * 32u);
        float sh[32] __attribute__((aligned(128))); V(sh) = elem_sigmoid_hvx(sum8(halve(halve(d[0], d[1]), halve(d[2], d[3])))); for (uint32_t i = 0; i < m; i++) o->shw[t + i] = sh[8u * i];
#ifdef SC3_PP_INT
        if (INTS(o)) { const int rc = rows_int(o, r, t, m, tid); if (rc) return rc; }
#endif
    }
    int32_t b[32] __attribute__((aligned(128))); V(b) = bad; for (int i = 0; i < 32; i++) if (b[i] >= 0x7C00) return -55;
#ifdef SC3_PP_INT
    if (INTS(o) && p + 1u == npa(o)) return rows_out(o, r, tid); /* the inputs are in memory before a pass asks for them */
#endif
    return 0;
}
/* Tokens by expert, tokens of one expert in order; then the passes. Every vector thread counts its own run of tokens (sort_count), one of them adds up where each thread's tokens of
 * each expert begin and lists the passes (sort_plan), then every thread puts its own tokens there (sort_place): all by one thread took 4% of the step, while the others waited */
static uint32_t sort_at[SC3_PP_VEC_MOST][SC3_PPM_MAX_E + 32u] __attribute__((aligned(128)));
INL uint32_t run_of(const struct sc3_ppm *o, uint32_t tid) { return o->M * tid / SC3_PPM_HVX; }
static int sort_count(const struct sc3_ppm *o, uint32_t tid) {
    uint32_t *at = sort_at[tid]; memset(at, 0, sizeof sort_at[0]); const uint32_t *id = o->ids + run_of(o, tid) * 8u, *e = o->ids + run_of(o, tid + 1u) * 8u; uint32_t top = 0;
    for (; id < e; id++) { const uint32_t x = *id; top |= x; at[x & (SC3_PPM_MAX_E - 1u)]++; }
    if (top < o->n_exp) return 0;
    if (top >= SC3_PPM_MAX_E) return -77;
    for (uint32_t x = o->n_exp; x < SC3_PPM_MAX_E; x++) if (at[x]) return -77;
    return 0;
}
static void sort_plan(struct sc3_ppm *o) {
    const uint32_t E = o->n_exp;
#ifdef SC3_PP_INT
    const uint32_t most = INTS(o) ? SC3_PPM_ROWSI : SC3_PPM_ROWS;
#else
    const uint32_t most = SC3_PPM_ROWS;
#endif
    uint32_t set = 0, q = 0; o->np = 0;
    for (uint32_t e = 0; e <= E; e++) { const uint32_t f0 = q;
        if (e < E) for (uint32_t t = 0; t < SC3_PPM_HVX; t++) { const uint32_t n = sort_at[t][e]; sort_at[t][e] = q; q += n; } else q += o->M; /* the shared expert: every token once */
        for (uint32_t f = f0; f < q; f += most) o->pass[o->np++] = (struct sc3_ppm_pass){ e, f, le(most, q - f), set };
        set += q > f0; }
}
static void sort_place(struct sc3_ppm *o, uint32_t tid) {
    uint32_t *at = sort_at[tid]; const uint32_t all = o->M * 8u;
    for (uint32_t t = run_of(o, tid), e = run_of(o, tid + 1u); t < e; t++) { const uint32_t *id = o->ids + t * 8u; uint32_t *w = o->where + t * SC3_PPM_ENT;
        for (uint32_t k = 0; k < 8u; k++) { const uint32_t q = at[id[k]]++; o->list[q] = t; w[k] = q; }
        o->list[all + t] = t; w[8] = all + t; }
}
static inline int sort_all(struct sc3_ppm *o) { int rc = 0; for (uint32_t t = 0; t < SC3_PPM_HVX; t++) if (sort_count(o, t)) rc = -77; if (rc) return rc; sort_plan(o); for (uint32_t t = 0; t < SC3_PPM_HVX; t++) sort_place(o, t); return 0; } /* for tests */
/* the thread's transfers up to number k are done */
#ifdef SC3_PP_PROF
INL uint64_t now(void) { uint64_t t; asm volatile("%0 = c31:30" : "=r"(t)); return t; }
#define WHY(x) (o->th[tid].why = (x))
static int pop_(struct sc3_ppm *o, dma_ring *r, uint32_t tid, uint32_t k);
static int pop_to(struct sc3_ppm *o, dma_ring *r, uint32_t tid, uint32_t k) { const uint64_t t = now(); const int rc = pop_(o, r, tid, k); o->th[tid].dma += now() - t; return rc; }
#define pop_to pop_
#else
#define WHY(x) ((void)0)
#endif
static int pop_to(struct sc3_ppm *o, dma_ring *r, uint32_t tid, uint32_t k) { while (o->th[tid].popped < k) { if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; o->th[tid].popped++; } return 0; }
#undef pop_to
INL uint32_t chunk_tiles(uint32_t role) { return role == SC3_PPM_DOWN ? 16u : 64u; } /* tiles a strip; a chunk is 256 tiles */
#ifndef SC3_PPM_LANDED /* tests have their own transfers */
#define SC3_PPM_NEXT(r) ((r)->push_idx)
#define SC3_PPM_LANDED(r, k) (((volatile dma_descriptor_2d *)&(r)->desc[k])->done)
#endif
INL uint8_t *raw_at(const struct sc3_ppm *o, uint32_t c) { return o->vtcm + SC3_PPM_RAW + c % SC3_PPM_NRAW * SC3_PPM_RAW_B; }
/* Chunk c is in its slot. Its owner says so when it gets there; the others need not wait for that. The slot, and with it load, is not used again before
 * every thread has decoded c, and the ring's entry not for another 255 transfers, so nobody sees a later transfer here. */
/* with integers: the pass before was of the same expert, whose weights are all still unpacked */
INL int again(const struct sc3_ppm *o, uint32_t c) { const uint32_t p = c / NCH; return INTS(o) && p && o->pass[p].set == o->pass[p - 1u].set; }
INL int there(struct sc3_ppm *o, uint32_t c) { const uint32_t z = c % SC3_PPM_NRAW; return get(&o->raw[z]) == c + 1u || (get(&o->ask[z]) == c + 1u && SC3_PPM_LANDED(o->load[z].r, o->load[z].k)); }
static int push_chunk(struct sc3_ppm *o, dma_ring *r, uint32_t c, uint32_t tid) {
    const struct sc3_ppm_pass *p = &o->pass[c / NCH]; const uint32_t role = c % NCH / 4u, j = c % 4u, sh = p->e == o->n_exp, n = 256u * sc3_qk_tile_bytes(o->mode[sh][role]);
    const uint64_t a = o->base[sh][role] + (sh ? 0u : (uint64_t)p->e * o->stride[role]) + (uint64_t)j * n;
    const uint32_t k = SC3_PPM_NEXT(r);
    if (!gg_push2d(r, (dma_addr_t)(uintptr_t)raw_at(o, c), (dma_addr_t)a, n / 32u, n / 32u, n / 32u, 32u)) return -41;
    o->load[c % SC3_PPM_NRAW].r = r; o->load[c % SC3_PPM_NRAW].k = k; put(&o->ask[c % SC3_PPM_NRAW], c + 1u);
    o->th[tid].wq = ++o->th[tid].pushed; return 0;
}
static void decode_share(struct sc3_ppm *o, uint32_t c, uint32_t tid) { /* 32 strips for 7 threads: the larger shares go round */
    const struct sc3_ppm_pass *p = &o->pass[c / NCH]; const uint32_t role = c % NCH / 4u, u = (tid + c) % SC3_PPM_HVX;
    sc3_qk_tiles_f16(o->mode[p->e == o->n_exp][role], raw_at(o, c), chunk_tiles(role) * 32u, NULL, 32u * u / SC3_PPM_HVX, 32u * (u + 1u) / SC3_PPM_HVX, o->vtcm + SC3_PPM_F16 + c % SC3_PPM_NF * SC3_PPM_F16_B);
}
#ifdef SC3_PP_INT
#include "sc3_pp_moe_int.inc"
#endif
static void hidden_share(struct sc3_ppm *o, uint32_t p, uint32_t tid) { /* silu(gate) * up, from the products' tile order to one row of 16 tiles after the other */
    const uint32_t mt = (o->pass[p].n + 31u) / 32u; const HVX_Vector *tab = (const HVX_Vector *)(o->vtcm + SC3_PPM_TAB), t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]), sg = Q6_Vh_vsplat_R(0x7FFF), end = Q6_Vh_vsplat_R(0x47FF), z = Q6_V_vzero();
    for (uint32_t i = (tid + p) % SC3_PPM_HVX; i < mt * 16u; i += SC3_PPM_HVX) {
        const uint32_t m = i / 16u, n = i % 16u, s = (n / 4u * 32u + m * 4u + n % 4u) * TILE; const HVX_Vector *restrict g = (const HVX_Vector *)(o->vtcm + SC3_PPM_G + s), *restrict u = (const HVX_Vector *)(o->vtcm + SC3_PPM_U + s); HVX_Vector *restrict h = (HVX_Vector *)(o->vtcm + SC3_PPM_HID + i * TILE);
        #pragma clang loop unroll_count(2)
        for (int k = 0; k < 16; k += 2) { const HVX_Vector a[2] = { g[k], g[k + 1] }; HVX_Vector y[2]; gate_two(y, a, tab, t2);
            #pragma unroll
            for (int j = 0; j < 2; j++) /* the table ends at 8: 1 beyond, 0 below -8 */
                h[k + j] = times(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vand_VV(a[j], sg), end), Q6_Vh_vmax_VhVh(a[j], z), times(a[j], y[j])), u[k + j]); }
    }
}
/* the result at a place. From 8 M on they are the shared expert's, one a token in order. Its passes are the last, so with lean they go to x: every pass has loaded its inputs before it stores, and the passes behind have other tokens */
INL __fp16 *row_at(const struct sc3_ppm *o, uint32_t place) { return o->lean && place >= 8u * o->M ? (__fp16 *)(uintptr_t)o->x + (size_t)(place - 8u * o->M) * SC3_PPM_K : o->rows + (size_t)place * SC3_PPM_K; }
#ifdef SC3_PP_INT
/* the gaps: 8 of G and U (the end of each 64 KB), then 4 each in HID and the parts of OUT (the last 32 KB of each 256) */
INL uint8_t *gap(const struct sc3_ppm *o, uint32_t i) { return o->vtcm + (i < 8u ? SC3_PPM_G + i * 0x10000u + 0xE000u : SC3_PPM_HID + (i - 8u) / 4u * 0x40000u + 0x38000u + (i - 8u) % 4u * 0x2000u); }
#endif
static int out_share(struct sc3_ppm *o, dma_ring *r, uint32_t p, uint32_t j, uint32_t tid) { /* columns [512 j, 512 j + 512) of a pass's results, on their way to memory */
#ifdef SC3_PP_INT
    SC3_LOOP_SHIFT SC3_LOOP_SHIFT /* 64 bytes: with 32 its long loop still ends on a line */
#endif
    const uint32_t n = o->pass[p].n, pr = (n + 1u) / 2u, u = (tid + 4u * p + j) % SC3_PPM_HVX, e = le(n, 2u * (pr * (u + 1u) / SC3_PPM_HVX)); const uint8_t *src = o->vtcm + SC3_PPM_OUT + j * SC3_PPM_OUT_B; int rc;
#ifdef SC3_PP_INT
    HVX_Vector sd[8]; if (INTS(o)) out_scales(o, p, j, sd);
    const uint32_t deep = o->deep && INTS(o), rows = deep ? SC3_PPM_DEEP_R : SC3_PPM_SLOT_R, slots = deep ? SC3_PPM_DEEP : SC3_PPM_SLOTS;
#else
    const uint32_t rows = SC3_PPM_SLOT_R, slots = SC3_PPM_SLOTS;
#endif
    for (uint32_t f = 2u * (pr * u / SC3_PPM_HVX); f < e; f += rows) {
        const uint32_t k = le(rows, e - f), sl = o->th[tid].slot; HVX_Vector *a = (HVX_Vector *)(o->vtcm + SC3_PPM_SLOT + (tid * SC3_PPM_SLOTS + sl) * SC3_PPM_SLOT_B);
#ifdef SC3_PP_INT
        if (deep) a = (HVX_Vector *)(sl < 3u ? o->vtcm + SC3_PPM_SLOT + tid * SC3_PPM_SLOTS * SC3_PPM_SLOT_B + sl * SC3_PPM_DEEP_R * 1024u : gap(o, tid * 4u + sl - 3u));
#endif
        if ((rc = pop_to(o, r, tid, o->th[tid].out[sl]))) return rc;
        for (uint32_t i = 0; i < k; i += 2u) { /* a last row without a partner takes a row of zeros with it into the slot only */
            const uint32_t q = f + i; const HVX_Vector *t = (const HVX_Vector *)(src + q / 32u * 16u * TILE) + (q % 32u >> 1);
#ifdef SC3_PP_INT
            if (INTS(o)) { out_int(sd, o->hs[p % SC3_PPM_KEEP] + q, t, a + 8u * i); continue; }
#endif
            for (uint32_t c = 0; c < 8u; c++, t += 32) { const HVX_VectorPair w = Q6_W_vdeal_VVR(t[16], t[0], -2); a[8u * i + c] = Q6_V_lo_W(w); a[8u * i + 8u + c] = Q6_V_hi_W(w); } }
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(row_at(o, o->pass[p].first + f) + j * 512u), (dma_addr_t)(uintptr_t)a, 1024u, 1024u, 4096u, k)) return -41;
        o->th[tid].out[sl] = ++o->th[tid].pushed; o->th[tid].slot = (sl + 1u) % slots;
    }
    return 0;
}
/* The m tokens from t0 on, a thread's: the places of their experts' results in rising order, group by group, as place << 6 | token of the group * 8 + rank.
 * A place rises with the expert, then with the token. Works in the thread's parts of list, for good, and of where, which holds the result. */
#define ORD 15u /* bits for a thread's token * 8 + rank; the others hold the place of an expert's result, below 8 M (the shared expert's are not sorted) */
_Static_assert((SC3_PPM_MAX_M / SC3_PP_VEC_LEAST + 1u) * 8u <= 1u << ORD && SC3_PPM_MAX_M * SC3_PPM_TOPK <= 1u << (32u - ORD), "batched MoE order");
static uint32_t *order_rows(struct sc3_ppm *o, uint32_t t0, uint32_t m) {
    const uint32_t *ids = o->ids + (size_t)t0 * 8u; uint32_t *tmp = o->list + (size_t)t0 * SC3_PPM_ENT, *w = o->where + (size_t)t0 * SC3_PPM_ENT, at[SC3_PPM_MAX_E + 1u]; uint8_t fill[SC3_PPM_MAX_M / SC3_PP_VEC_LEAST / SC3_PPM_SUMS + 2u];
    memset(at, 0, sizeof at); memset(fill, 0, sizeof fill);
    for (uint32_t i = 0; i < m * 8u; i++) at[ids[i] + 1u]++;
    for (uint32_t e = 0; e < SC3_PPM_MAX_E; e++) at[e + 1u] += at[e];
    for (uint32_t t = 0, i = 0; t < m; t++) for (uint32_t k = 0; k < 8u; k++, i++) tmp[at[ids[i]]++] = w[t * SC3_PPM_ENT + k] << ORD | i;
    for (uint32_t j = 0; j < m * 8u; j++) { const uint32_t i = tmp[j] & ((1u << ORD) - 1u), g = i / (SC3_PPM_SUMS * 8u); w[g * SC3_PPM_SUMS * 8u + fill[g]++] = tmp[j] >> ORD << 6 | i % (SC3_PPM_SUMS * 8u); }
    return w;
}
/* the results of a group of g tokens to buf: the experts' as ord says, pos telling where each went, then the shared expert's, which lie in one piece */
static int load_group(struct sc3_ppm *o, dma_ring *r, uint32_t tid, const uint32_t *ord, uint32_t g, uint32_t shared, uint8_t *buf, uint8_t *pos) {
    const uint32_t n = g * 8u;
    for (uint32_t i = 0; i < n;) {
        const uint32_t a = ord[i] >> 6; uint32_t c = 1u, d = i + 1u < n ? (ord[i + 1u] >> 6) - a : 0u;
        if (d - 1u < 4095u) for (c = 2u; i + c < n && (ord[i + c] >> 6) - (ord[i + c - 1u] >> 6) == d; c++) {} else d = 1u; /* a stride has 24 bits */
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(buf + i * 4096u), (dma_addr_t)(uintptr_t)(o->rows + (size_t)a * SC3_PPM_K), 4096u, d * 4096u, 4096u, c)) return -41;
        o->th[tid].pushed++; for (; c; c--, i++) pos[ord[i] & 63u] = (uint8_t)i;
    }
    if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(buf + n * 4096u), (dma_addr_t)(uintptr_t)row_at(o, shared), 4096u, 4096u, 4096u, g)) return -41;
    o->th[tid].pushed++; return 0;
}
static int sum_share(struct sc3_ppm *o, dma_ring *r, uint32_t tid) {
    const uint32_t t0 = o->M * tid / SC3_PPM_HVX, m = o->M * (tid + 1u) / SC3_PPM_HVX - t0; if (!m) return 0;
    const uint32_t shared = o->where[t0 * SC3_PPM_ENT + 8u], *ord; uint32_t end[2]; uint8_t pos[2][SC3_PPM_SUMS * 8u]; int rc;
    asm volatile("syncht" ::: "memory"); /* once: what this reads from memory was just written there by other threads' transfers */
    ord = order_rows(o, t0, m);
#define BUF(g) (o->vtcm + (2u * tid + ((g) & 1u)) * SC3_PPM_SUMS * SC3_PPM_SUM_B)
    for (uint32_t g = 0, in = 0; g * SC3_PPM_SUMS < m; g++) {
        for (; in * SC3_PPM_SUMS < m && in < g + 2u; in++) { const uint32_t f = in * SC3_PPM_SUMS;
            if ((rc = load_group(o, r, tid, ord + f * 8u, le(SC3_PPM_SUMS, m - f), shared + f, BUF(in), pos[in & 1u]))) return rc;
            end[in & 1u] = o->th[tid].pushed; }
        if ((rc = pop_to(o, r, tid, end[g & 1u]))) return rc;
        const uint32_t f = g * SC3_PPM_SUMS, n = le(SC3_PPM_SUMS, m - f);
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t t = t0 + f + i; const HVX_Vector *b = (const HVX_Vector *)BUF(g), *s[SC3_PPM_ENT]; HVX_Vector w[SC3_PPM_ENT], *restrict y = (HVX_Vector *)(o->y + (size_t)t * SC3_PPM_K);
            for (uint32_t k = 0; k < SC3_PPM_ENT; k++) { s[k] = b + (k < 8u ? pos[g & 1u][i * 8u + k] : n * 8u + i) * 32u; const HVX_Vector q = fl(k < 8u ? o->wgt[t * 8u + k] : o->shw[t]); w[k] = Q6_Vhf_vcvt_VsfVsf(q, q); }
            for (uint32_t c = 0; c < 32u; c += 2u) {
                HVX_VectorPair a = HMUL(s[0][c], w[0]), d = HMUL(s[0][c + 1u], w[0]); HVX_Vector l = Q6_V_lo_W(a), h = Q6_V_hi_W(a), l1 = Q6_V_lo_W(d), h1 = Q6_V_hi_W(d);
                #pragma unroll
                for (uint32_t k = 1; k < SC3_PPM_ENT; k++) { a = HMUL(s[k][c], w[k]); d = HMUL(s[k][c + 1u], w[k]);
                    l = QADD(l, Q6_V_lo_W(a)); h = QADD(h, Q6_V_hi_W(a)); l1 = QADD(l1, Q6_V_lo_W(d)); h1 = QADD(h1, Q6_V_hi_W(d)); }
                y[c] = HF(h, l); y[c + 1u] = HF(h1, l1); }
        }
    }
#undef BUF
    return 0;
}

/* ---- the lists ---- */
int sc3_ppm_ok(const struct sc3_ppm *o, uint32_t vtcm_size) {
    if (!o->M || o->M > SC3_PPM_MAX_M || o->n_exp < 8u || o->n_exp > SC3_PPM_MAX_E || vtcm_size < SC3_PPM_VTCM) return 0;
    for (int s = 0; s < 2; s++) for (int r = 0; r < 3; r++) { const uint32_t m = o->mode[s][r]; if (SC3_QK_ROW_SCALED(m) || !sc3_qk_tiles_ok(m, r == SC3_PPM_DOWN ? 512u : 2048u) || 256u * sc3_qk_tile_bytes(m) > SC3_PPM_RAW_B) return 0; }
    return !SC3_QK_ROW_SCALED(o->router_mode) && sc3_qk_tiles_ok(o->router_mode, 2048u) && 512u * sc3_qk_tile_bytes(o->router_mode) <= SC3_PPM_LOG - SC3_PPM_RWRAW;
}
void sc3_ppm_reset(struct sc3_ppm *o) {
    o->np = 0; atomic_store(&o->err, 0); atomic_store(&o->hmx.v, 0u); atomic_store(&o->rw.v, 0u); atomic_store(&o->land[0].v, 0u); atomic_store(&o->land[1].v, 0u); for (uint32_t i = 0; i < 3u; i++) atomic_store(&o->sort[i].v, 0u);
    for (uint32_t i = 0; i < SC3_PPM_HVX; i++) atomic_store(&o->prog[i].v, 0u);
    for (uint32_t i = 0; i < SC3_PPM_NRAW; i++) { atomic_store(&o->raw[i].v, 0u); atomic_store(&o->ask[i].v, 0u); }
    memset(o->th, 0, sizeof o->th);
#ifdef SC3_PP_INT
    ints_reset(o);
#endif
}
/* One HVX thread at its task s: 0 waiting, 1 done, or an error. o->hmx counts multiplications: the routing passes, then the chunks. */
static int task(struct sc3_ppm *o, dma_ring *r, uint32_t tid, uint32_t s) {
    const uint32_t A = npa(o), S = s_sort(o); uint32_t *sub = &o->th[tid].sub;
    if (s == 0u) { /* the router's weights */
        const uint32_t n = 512u * sc3_qk_tile_bytes(o->router_mode);
        if (tid == 0u && *sub == 0u) { V(o->vtcm + SC3_PPM_SCL) = Q6_V_vsplat_R(0x3C00); V(o->vtcm + SC3_PPM_SCL + 128u) = Q6_V_vzero(); gate_table(o->vtcm + SC3_PPM_TAB);
            if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vtcm + SC3_PPM_RWRAW), (dma_addr_t)o->router, n / 64u, n / 64u, n / 64u, 64u) || gg_pop_timeout(r, 2000000ull) < 0) return -41;
            put(&o->rw, 1u); *sub = 1u; }
        if (!get(&o->rw)) return 0;
        sc3_qk_tiles_f16(o->router_mode, o->vtcm + SC3_PPM_RWRAW, 2048u, NULL, 64u * tid / SC3_PPM_HVX, 64u * (tid + 1u) / SC3_PPM_HVX, o->vtcm + SC3_PPM_RW); return 1;
    }
    if (s < S) { const uint32_t p = (s - 1u) / 2u;
        if (s & 1u) { if (p == A) return 1; /* the scores of pass p - 2 are read, so its activations are free */
            return act_share(o, p * SC3_PPM_ROWS, le(SC3_PPM_ROWS, o->M - p * SC3_PPM_ROWS), o->vtcm + (p & 1u) * SC3_PPM_ACT_B, tid) ? 1 : -55; }
        if (p == 0u) return 1;
        if (get(&o->hmx) < p) return 0;
        const int rc = route_share(o, r, p - 1u, tid); return rc ? rc : 1; }
    if (s == S) { /* sort[0]: threads that have counted, sort[1]: the plan is there, sort[2]: threads that have placed theirs. Nobody goes on before all have, and HMX waits for thread 0 */
        if (*sub == 0u) { for (uint32_t t = 0; t < SC3_PPM_HVX; t++) if (t != tid && get(&o->prog[t]) < S) return 0; const int rc = sort_count(o, tid); if (rc) return rc; add(&o->sort[0]); *sub = 1u; }
        if (*sub == 1u) { if (!tid) { if (get(&o->sort[0]) != SC3_PPM_HVX) return 0; sort_plan(o); put(&o->sort[1], 1u); } else if (!get(&o->sort[1])) return 0;
            sort_place(o, tid); add(&o->sort[2]); *sub = 2u; }
        return get(&o->sort[2]) == SC3_PPM_HVX; }
    const uint32_t q = s - S - 1u, p = q / NB, k = q % NB, nc = o->np * NCH; 
    if (q == (o->np + 1u) * NB) { for (uint32_t t = 0; t < SC3_PPM_HVX; t++) if (get(&o->prog[t]) < s) return 0; const int rc = sum_share(o, r, tid); return rc ? rc : 1; }
    const uint32_t hm = get(&o->hmx) - A; /* finished chunks */
    if (k >= K_OUT && k < K_OUT + 4u) { if (p == 0u) return 1; if (hm < (p - 1u) * NCH + 9u + (k - K_OUT)) return 0; const int rc = out_share(o, r, p - 1u, k - K_OUT, tid); return rc ? rc : 1; }
    if (p == o->np) { const int rc = pop_to(o, r, tid, o->th[tid].pushed); return rc ? rc : 1; } /* all results are in memory before the sum */
    if (k == 0u) {
        const uint32_t b = p & 1u; int rc;
        if (*sub == 0u) { /* the first two passes' inputs are asked for here, later ones when their buffer is free */
            if (p == 0u) { if ((rc = load_rows(o, r, 0u, tid)) || (o->np > 1u && (rc = load_rows(o, r, 1u, tid)))) return rc; if (tid < 2u && (rc = push_chunk(o, r, tid, tid))) return rc; }
            if ((rc = pop_to(o, r, tid, o->th[tid].in[b]))) return rc;
            add(&o->land[b]); *sub = 1u; }
        if (get(&o->land[b]) < SC3_PPM_HVX * (p / 2u + 1u)) return 0;
        turn_share(o, p, tid); return 1; }
    if (k == K_HID) { if (hm < p * NCH + 8u) return 0;
#ifdef SC3_PP_INT
        if (INTS(o)) hidden_int(o, p, tid); else
#endif
        hidden_share(o, p, tid);
        /* the gate and up products of pass p are done, so its activation buffer is free */
        const int rc = p + 2u < o->np ? load_rows(o, r, p + 2u, tid) : 0; return rc ? rc : 1; }
    const uint32_t c = p * NCH + (k < K_OUT ? k - 1u : k - 5u);
    if (*sub == 0u) { /* queue the chunk after next once the slot it goes to has been decoded */
        if (c + 2u < nc && (c + 2u) % SC3_PPM_HVX == tid && !again(o, c + 2u)) { if (c >= 2u && !all_past(o, s_dec(o, c - 2u))) { WHY(SC3_PPM_WHY_SLOT); return 0; } const int rc = push_chunk(o, r, c + 2u, tid); if (rc) return rc; }
        *sub = 1u; }
    if (again(o, c)) return 1;
    if (*sub == 1u) { if (c % SC3_PPM_HVX == tid) { const int rc = pop_to(o, r, tid, o->th[tid].wq); if (rc) return rc; put(&o->raw[c % SC3_PPM_NRAW], c + 1u); } *sub = 2u; }
#ifdef SC3_PP_PROF
    WHY(!there(o, c) ? SC3_PPM_WHY_LOAD : SC3_PPM_WHY_HMX);
#endif
    if (!there(o, c) || hm + NDEC(o) <= c) return 0;
#ifdef SC3_PP_INT
    if (INTS(o)) decode_int(o, c, tid); else
#endif
    decode_share(o, c, tid);
    return 1;
}
static int hmx_task(struct sc3_ppm *o, uint32_t i) {
    const uint32_t A = npa(o), S = s_sort(o); uint8_t *v = o->vtcm; const uint8_t *scl = v + SC3_PPM_SCL;
    if (i < A) { if (!all_past(o, 2u * i + 1u)) return 0; const uint32_t n = le(SC3_PPM_ROWS, o->M - i * SC3_PPM_ROWS);
        hmx_mul(v + SC3_PPM_LOG + (i & 1u) * SC3_PPM_LOG_B, v + (i & 1u) * SC3_PPM_ACT_B, v + SC3_PPM_RW, scl, (n + 31u) / 32u, 8u, 64u); return 1; }
    if (get(&o->prog[0]) <= S) return 0;
    const uint32_t c = i - A, p = c / NCH, j = c % NCH; if (p == o->np) return 2;
    if (!all_past(o, j < 8u ? s_dec(o, c) : S + 1u + p * NB + K_HID)) return 0;
    const uint32_t mt = (o->pass[p].n + 31u) / 32u; const uint8_t *w = v + SC3_PPM_F16 + c % SC3_PPM_NF * SC3_PPM_F16_B;
#ifdef SC3_PP_INT
    if (INTS(o)) { const uint8_t *b = v + SC3_PPM_BK + c % SC3_PPM_NFI * 4096u; w = v + SC3_PPM_F16 + c % SC3_PPM_NFI * SC3_PPM_INT_B;
        if (j < 8u) hmx_int(v + (j < 4u ? SC3_PPM_G : SC3_PPM_U) + j % 4u * 0x10000u, v + (p & 1u) * SC3_PPM_ACT_B, w, b, mt, 4u, 64u);
        else hmx_int(v + SC3_PPM_OUT + (j - 8u) * SC3_PPM_OUT_B, v + SC3_PPM_HID, w, b, mt, 16u, 16u);
        return 1; }
#endif
    if (j < 8u) hmx_mul(v + (j < 4u ? SC3_PPM_G : SC3_PPM_U) + j % 4u * 0x10000u, v + (p & 1u) * SC3_PPM_ACT_B, w, scl, mt, 4u, 64u);
    else hmx_mul(v + SC3_PPM_OUT + (j - 8u) * SC3_PPM_OUT_B, v + SC3_PPM_HID, w, scl, mt, 16u, 16u);
    return 1;
}
void sc3_ppm_fail(struct sc3_ppm *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
uint32_t sc3_ppm_kind(const struct sc3_ppm *o, uint32_t tid) {
    const uint32_t s = o->th[tid].seq, S = s_sort(o), k = s > S ? (s - S - 1u) % NB : 0u;
    if (tid == SC3_PPM_HVX) return s < npa(o) ? SC3_PPM_T_HMX_ROUTE : (s - npa(o)) % NCH < 8u ? SC3_PPM_T_HMX_UP : SC3_PPM_T_HMX_DOWN;
    if (s <= S) return s == 0u ? SC3_PPM_T_ROUTER : s == S ? SC3_PPM_T_SORT : (s & 1u) ? SC3_PPM_T_ACT : SC3_PPM_T_ROUTE;
    if (s - S - 1u == (o->np + 1u) * NB) return SC3_PPM_T_SUM;
    return k == 0u ? SC3_PPM_T_ACT : k == K_HID ? SC3_PPM_T_HID : k >= K_OUT && k < K_OUT + 4u ? SC3_PPM_T_OUT : SC3_PPM_T_DEC;
}
int sc3_ppm_poll(struct sc3_ppm *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    uint32_t *s = &o->th[tid].seq;
    if (tid == SC3_PPM_HVX) { rc = hmx_task(o, *s); if (rc == 1) { ++*s; put(&o->hmx, *s); } return rc; }
    if (*s > s_sort(o) && *s == s_sort(o) + 2u + (o->np + 1u) * NB) return 2;
    rc = task(o, r, tid, *s);
    if (rc == 1) { o->th[tid].sub = 0u; ++*s; put(&o->prog[tid], *s); }
    else if (rc < 0) sc3_ppm_fail(o, rc);
    return rc;
}
#if defined SC3_PP_SMALL && defined SC3_PP_INT
#include "sc3_moe_unit.inc"
#endif
