/* The vector work of a GDN layer in batches around its matrices: see sc3_pp_gdn_layer.h. */
#include <qurt.h>
#include "sc3_pp_gdn_layer.h"
#include "sc3_pp_hmx.h"
#include "sc3_pp_hvx.h"
#include "sc3_pp_gate.h"
#include "elem_hvx.h"
#ifdef SC3_PP_INT
#include "sc3_pp_int.h"
#endif
#ifdef SC3_PP_SMALL
/* A few tokens times beta/alpha, directly in single precision, instead of turning that matrix into tiles, which took two threads 100 us. A unit is one token and 32 rows, for beta or
 * for alpha; the seven vector threads share them. Rows of 2048 BF16, the upper halves of floats; x and the matrix come through the cache. */
void sc3_ppl_ba_few(const struct sc3_ppl *o, uint32_t tid) {
    const HVX_Vector up = Q6_V_vsplat_R((int32_t)0xFFFF0000); HVX_Vector *restrict f = (HVX_Vector *)(o->near + tid * SC3_PPG_NEAR_B), *s = f + 64; /* 8 KB: the token as floats, even and odd places apart; then the rows' sums */
    _Static_assert(96u * 128u <= SC3_PPG_NEAR_B, "beta and alpha of a few tokens");
    for (uint32_t u = tid; u < 2u * o->M; u += SC3_PPL_HVX) { const uint32_t t = u / 2u, rb = u & 1u; const HVX_Vector *w = (const HVX_Vector *)(o->ba + rb * 32u * 2048u), *h = (const HVX_Vector *)(o->x + (size_t)t * 2048u); __fp16 y[64] __attribute__((aligned(128)));
        l2f(h, 4096u, 4096u, 1u); l2f(w, 4096u, 4096u, 32u);
        for (uint32_t i = 0; i < 32u; i++) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(h[i]); f[2u * i] = Q6_V_lo_W(p); f[2u * i + 1u] = Q6_V_hi_W(p); }
        for (uint32_t r = 0; r < 32u; r++) { const HVX_Vector *x = f; HVX_Vector a[8]; for (uint32_t k = 0; k < 8u; k++) a[k] = Q6_V_vzero();
            for (uint32_t i = 0; i < 8u; i++, w += 4, x += 8) {
                #pragma unroll
                for (uint32_t k = 0; k < 4u; k++) { a[2u * k] = QADD(a[2u * k], Q6_Vqf32_vmpy_VsfVsf(x[2u * k], Q6_Vw_vasl_VwR(w[k], 16))); a[2u * k + 1u] = QADD(a[2u * k + 1u], Q6_Vqf32_vmpy_VsfVsf(x[2u * k + 1u], Q6_V_vand_VV(w[k], up))); } }
            s[r] = SF(QADD(QADD(QADD(a[0], a[1]), QADD(a[2], a[3])), QADD(QADD(a[4], a[5]), QADD(a[6], a[7])))); }
        const HVX_Vector z = sums(s, 32u); *(HVX_Vector *)y = pack(z, z); memcpy(o->bav + (size_t)t * 64u + rb * 32u, y, 64u); }
}
#ifdef SC3_PXF
/* cached room for thread tid; the last one has none and takes VTCM */
static HVX_Vector *few_near(const struct sc3_pxf *f, uint32_t tid) { const struct sc3_ppl *o = (const struct sc3_ppl *)f->arg; _Static_assert(SC3_PPG_NEAR_B <= SC3_PXF_NEAR, "room of the last thread"); return (HVX_Vector *)(tid < SC3_PPL_HVX ? o->near + tid * SC3_PPG_NEAR_B : o->vtcm + f->o_near); }
/* A unit of sc3_ppl_ba_few with the matrix in VTCM: the same sums in the same order, but four rows at once, which share the token's loads and do not wait for their last additions */
void sc3_ppl_ba_side(const struct sc3_pxf *p, uint32_t k, uint32_t tid) {
    const struct sc3_ppl *o = (const struct sc3_ppl *)p->arg; const HVX_Vector up = Q6_V_vsplat_R((int32_t)0xFFFF0000), *w = (const HVX_Vector *)(p->side_v + (k & 1u) * 131072u), *h = (const HVX_Vector *)(o->x + (size_t)(k / 2u) * 2048u); HVX_Vector *restrict f = few_near(p, tid), *restrict s = f + 64; __fp16 y[64] __attribute__((aligned(128)));
#define ROWS _Pragma("unroll") for (uint32_t r = 0; r < 4u; r++)
    for (uint32_t i = 0; i < 32u; i++) { const HVX_VectorPair q = Q6_Wsf_vcvt_Vhf(h[i]); f[2u * i] = Q6_V_lo_W(q); f[2u * i + 1u] = Q6_V_hi_W(q); }
    for (uint32_t r0 = 0; r0 < 32u; r0 += 4u, w += 128) { HVX_Vector t[4][2];
        #pragma unroll
        for (uint32_t c = 0; c < 4u; c++) { const HVX_Vector *x = f + 2u * c, *v = w + c; HVX_Vector a[4], b[4]; ROWS a[r] = b[r] = Q6_V_vzero();
            for (uint32_t i = 0; i < 8u; i++, x += 8, v += 4) ROWS { const HVX_Vector z = v[32u * r]; a[r] = QADD(a[r], Q6_Vqf32_vmpy_VsfVsf(x[0], Q6_Vw_vasl_VwR(z, 16))); b[r] = QADD(b[r], Q6_Vqf32_vmpy_VsfVsf(x[1], Q6_V_vand_VV(z, up))); }
            ROWS a[r] = QADD(a[r], b[r]);
            if (c & 1u) ROWS t[r][c / 2u] = QADD(t[r][c / 2u], a[r]); else ROWS t[r][c / 2u] = a[r]; }
        ROWS s[r0 + r] = SF(QADD(t[r][0], t[r][1])); }
#undef ROWS
    const HVX_Vector z = sums(s, 32u); *(HVX_Vector *)y = pack(z, z); memcpy(o->bav + (size_t)(k / 2u) * 64u + (k & 1u) * 32u, y, 64u);
}
#endif
#endif
/* BF16 rows -> tiles of fp16: vector v of tile k of strip s holds columns 32 k + 2 v and + 1 of its 32 rows */
int sc3_ppl_tiles(const struct sc3_ppl *o, uint32_t tid) {
#ifdef SC3_ALIGN128
    __asm__ __volatile__(".rept 16\n{ nop }\n.endr"); /* 64 bytes: without them a long loop ends in a bad place (sim-test/loop-starts.py); 32 vanish in the compiler's own alignment further on */
#endif
    if (tid == 0u) { for (uint32_t h = 0; h < 32u; h++) if (!(o->a[h] < 0.0f)) return -56;
        gate_table(o->vtcm + SC3_PPL_CV_GATE); } /* for the convolution in IN */
#ifdef SC3_PP_SMALL
#ifdef SC3_PXF
    if (o->few_in) return 0; /* beta and alpha come with the input matrix */
#endif
    if (o->M <= SC3_PPG_FEW && FEW_ON(SC3_FEW_BA)) { sc3_ppl_ba_few(o, tid); return 0; }
#endif
#ifdef SC3_PP_INT
    if (sc3_ppx_ints(o->in_mode, 2048u, 12288u)) { /* as bytes, two strips in turns, the inputs in the order that matrix takes; a thread a strip */
        if (tid > 1u) return 0;
        const HVX_Vector *row = (const HVX_Vector *)(o->ba + tid * 32u * 2048u), mag = Q6_Vh_vsplat_R(0x7FFF); float sc[32] __attribute__((aligned(128))), inv[32] __attribute__((aligned(128))); int32_t su[32] __attribute__((aligned(128))); HVX_Vector sum = Q6_V_vzero(); const uint32_t turned = !sc3_qk_bytes_ok(o->in_mode, 2048u, 0u); uint8_t *out = o->vtcm + SC3_PPL_BW + tid * 1024u;
        for (uint32_t r = 0; r < 32u; r++) { HVX_Vector top = Q6_V_vzero(); for (uint32_t c = 0; c < 32u; c++) top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(row[32u * r + c], mag)); for (int z = 64; z >= 2; z >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, z));
            const uint32_t b = ((uint32_t)Q6_R_vextract_VR(top, 0) & 0xFFFFu) << 16; float f; memcpy(&f, &b, 4); if (!(f > 1e-30f)) f = 1e-30f; sc[r] = f * (1.01f / 127.0f); inv[r] = 65536.0f * 127.0f / (1.01f * f); } /* BF16: the upper half of a float */
        /* two digits: beta and alpha steer how the state decays, and with one they would be 3.4 % off on average, twice as much as the input matrix; the second digit is what rounding left, 256 times finer */
        for (uint32_t fine = 0; fine < 2u; fine++) { sum = Q6_V_vzero(); if (fine) out = o->vtcm + SC3_PPX_FREE(1u) + tid * 1024u;
            for (uint32_t c = 0; c < 32u; c++) { HVX_Vector a[32];
                for (uint32_t r = 0; r < 32u; r++) { const HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(row[32u * r + c]); const HVX_Vector k = Q6_V_vsplat_R(*(const int32_t *)&inv[r]), h = Q6_V_vsplat_R(32768), u = Q6_Vw_vadd_VwVw(Q6_Vw_equals_Vsf(MUL(Q6_Vw_vasl_VwR(Q6_V_lo_W(w), 16), k)), h), v = Q6_Vw_vadd_VwVw(Q6_Vw_equals_Vsf(MUL(Q6_Vw_vasl_VwR(Q6_V_hi_W(w), 16), k)), h);
                    const HVX_Vector p = !fine ? Q6_Vh_vpacko_VwVw(v, u) : Q6_Vh_vmax_VhVh(Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_V_vxor_VV(Q6_Vh_vpacke_VwVw(v, u), Q6_Vh_vsplat_R(0x8000)), Q6_Vh_vsplat_R(128)), 8), Q6_Vh_vsplat_R(-127)), b = Q6_Vb_vpacke_VhVh(p, p); a[r] = turned ? bytes_to(b, 4u) : b; } /* inputs 64 c to 64 c + 63 as bytes, twice */
                flip32(a); HVX_Vector *d = (HVX_Vector *)(out + 2u * c * 2048u), *e = d + 16; for (uint32_t v = 0; v < 8u; v++) { d[v] = a[v]; e[v] = a[8u + v]; sum = Q6_Vw_vadd_VwVw(sum, Q6_Vw_vadd_VwVw(Q6_Vw_vrmpy_VbVb(a[v], Q6_Vb_vsplat_R(1)), Q6_Vw_vrmpy_VbVb(a[8u + v], Q6_Vb_vsplat_R(1)))); } }
            if (fine) for (uint32_t r = 0; r < 32u; r++) sc[r] /= 256.0f;
            *(HVX_Vector *)su = sum; int_bank(o->vtcm + SC3_PPL_BB + (2u * fine + tid) * 256u, (HVX_Vector *)(o->vtcm + SC3_PPL_BB + 1024u) + 2u * fine + tid, su, sc, int_e(2048u), 1.0f); }
        return 0; }
#endif
    for (uint32_t u = 64u * tid / SC3_PPL_HVX; u < 64u * (tid + 1u) / SC3_PPL_HVX; u++) {
        const uint32_t s = u / 32u, c = u % 32u; HVX_Vector a[32], *d = (HVX_Vector *)(o->vtcm + SC3_PPL_BW + (s * 64u + 2u * c) * TILE);
        for (uint32_t r = 0; r < 32u; r++) { const HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(*(const HVX_Vector *)(o->ba + (s * 32u + r) * 2048u + c * 64u)); a[r] = pack(Q6_Vw_vasl_VwR(Q6_V_lo_W(w), 16), Q6_Vw_vasl_VwR(Q6_V_hi_W(w), 16)); }
        flip32(a); for (uint32_t r = 0; r < 32u; r++) d[r] = a[r];
    }
    return 0;
}
/* ---- convolution, SiLU and norms. The DSP's own format between the steps: every value turned to IEEE and back costs an instruction or two. ---- */
/* 64 channels of a token: a, b, c the inputs 3, 2 and 1 tokens ago, x its own */
INL HVX_Vector taps(HVX_Vector a, HVX_Vector b, HVX_Vector c, HVX_Vector x, HVX_Vector w0, HVX_Vector w1, HVX_Vector w2, HVX_Vector w3) {
    const HVX_VectorPair e = Q6_Wqf32_vmpy_VhfVhf(a, w0), f = Q6_Wqf32_vmpy_VhfVhf(b, w1), g = Q6_Wqf32_vmpy_VhfVhf(c, w2), q = Q6_Wqf32_vmpy_VhfVhf(x, w3);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(QADD(QADD(Q6_V_hi_W(e), Q6_V_hi_W(f)), QADD(Q6_V_hi_W(g), Q6_V_hi_W(q))), QADD(QADD(Q6_V_lo_W(e), Q6_V_lo_W(f)), QADD(Q6_V_lo_W(g), Q6_V_lo_W(q)))));
}
/* z / (1 + exp(-z)) of 2 x 64 halves */
INL void silu(HVX_Vector y[2], const HVX_Vector z[2], const HVX_Vector *t, HVX_Vector t2) { HVX_Vector g[2]; gate_two(g, z, t, t2); y[0] = times(z[0], g[0]); y[1] = times(z[1], g[1]); }
/* silu for two tokens, step by step for all four vectors: one after the other, every step would wait for the last. The same bits. */
INL void silu4(HVX_Vector y[4], const HVX_Vector z[4], const HVX_Vector *t, HVX_Vector t2) {
    const HVX_Vector m = Q6_Vh_vsplat_R(0x7FFF), top = Q6_Vh_vsplat_R(0x47FF), up = Q6_Vh_vsplat_R(0x3000), down = Q6_Vh_vsplat_R(0x3C00); HVX_Vector u[4], n[4], i[2], a[4], b[4], c[4], f[4], p[4];
#define ALL(k, n) _Pragma("unroll") for (uint32_t k = 0; k < (n); k++)
    ALL(k, 4u) u[k] = Q6_V_vand_VV(z[k], m);
    ALL(k, 4u) { u[k] = Q6_Vh_vcvt_Vhf(Q6_Vh_vadd_VhVh(Q6_Vh_vmin_VhVh(u[k], top), up)); n[k] = Q6_V_vand_VV(Q6_Vh_vasr_VhR(z[k], 15), m); }
    ALL(q, 2u) i[q] = Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(u[2u * q + 1u], u[2u * q]), 3);
    ALL(q, 2u) { const HVX_VectorPair k0 = Q6_Wh_vlut16_VbVhR(i[q], t[0], 0), k1 = Q6_Wh_vlut16_VbVhR(i[q], t[1], 0), k2 = Q6_Wh_vlut16_VbVhR(i[q], t2, 0); a[2u * q] = Q6_V_lo_W(k0); a[2u * q + 1u] = Q6_V_hi_W(k0); b[2u * q] = Q6_V_lo_W(k1); b[2u * q + 1u] = Q6_V_hi_W(k1); c[2u * q] = Q6_V_lo_W(k2); c[2u * q + 1u] = Q6_V_hi_W(k2); }
    ALL(k, 4u) f[k] = Q6_Vh_vasl_VhR(u[k], 5);
    ALL(k, 4u) p[k] = Q6_Vh_vsub_VhVh(b[k], Q6_Vuh_vmpy_VuhVuh_rs16(f[k], c[k]));
    ALL(k, 4u) p[k] = Q6_V_vxor_VV(Q6_Vh_vadd_VhVh(a[k], Q6_Vuh_vmpy_VuhVuh_rs16(f[k], p[k])), n[k]);
    ALL(k, 4u) p[k] = Q6_Vh_vsub_VhVh(Q6_Vhf_vcvt_Vh(p[k]), down);
    ALL(k, 4u) y[k] = times(z[k], p[k]);
#undef ALL
}
/* the squares of 128 halves in 32 sums, single precision */
INL HVX_Vector squares(const HVX_Vector y[2]) { const HVX_VectorPair a = Q6_Wqf32_vmpy_VhfVhf(y[0], y[0]), b = Q6_Wqf32_vmpy_VhfVhf(y[1], y[1]); return Q6_Vsf_equals_Vqf32(QADD(QADD(Q6_V_lo_W(a), Q6_V_hi_W(a)), QADD(Q6_V_lo_W(b), Q6_V_hi_W(b)))); }
/* 1 / sqrt(m + eps), each as two equal halves in a word */
INL HVX_Vector scales(HVX_Vector m, float eps) { const HVX_Vector r = rsqrt(ADD(m, fl(eps))); return Q6_Vhf_vcvt_VsfVsf(r, r); }
/* Channels by heads of 128: 16 of q, 16 of k, 32 of v. Every thread has its own heads, for all tokens, in place; h[i] are the inputs 3 - i tokens ago. */
void sc3_ppl_conv(const struct sc3_ppl *o, uint32_t tid) {
    const uint32_t h0 = 64u * tid / SC3_PPL_HVX, h1 = 64u * (tid + 1u) / SC3_PPL_HVX, n = (h1 - h0) * 2u; _Static_assert(SC3_PPL_CONV_N <= 40u, "results of a token"); HVX_Vector (*w)[SC3_PPL_CONV_N] = (HVX_Vector (*)[SC3_PPL_CONV_N])(o->vtcm + tid * SC3_PPL_CONV_B), (*p)[SC3_PPL_CONV_N] = w + 4; /* VTCM is free in this phase; the threads have 16 KB of stack */ const float *rg = o->ring + h0 * 128u, *cw = o->conv + h0 * 128u;
    for (uint32_t i = 0; i < n; i++) { for (uint32_t k = 0; k < 4u; k++) { const HVX_Vector *c = (const HVX_Vector *)(cw + k * 8192u) + 2u * i; w[k][i] = pack(c[0], c[1]); } for (uint32_t k = 0; k < 3u; k++) { const HVX_Vector *c = (const HVX_Vector *)(rg + k * 8192u) + 2u * i; p[k][i] = pack(c[0], c[1]); } }
    const HVX_Vector *gt = w[7]; HVX_Vector *st = w[7] + 3, *q2 = st + 40; gate_table((uint8_t *)w[7]); const HVX_Vector t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), gt[2]);
    const uint32_t nq = h0 >= 32u ? 0u : 2u * (le(h1, 32u) - h0); /* vectors of q and k */
    uint32_t a = 0, b = 1, c = 2; /* oldest to newest */
    for (uint32_t t = 0; t < o->M; t++) {
        HVX_Vector *y = (HVX_Vector *)(o->qkvz + (size_t)t * 12288u + h0 * 128u);
        if (t + 2u < o->M) l2f(y + 2u * 192u, n * 128u, n * 128u, 1u);
        for (uint32_t i = 0; i < 16u; i++) q2[i] = Q6_V_vzero();
        for (uint32_t i = 0; i < n; i += 2u) { const uint32_t v = i + 1u; const HVX_Vector x0 = y[i], x1 = y[v], z[2] = { taps(p[a][i], p[b][i], p[c][i], x0, w[0][i], w[1][i], w[2][i], w[3][i]), taps(p[a][v], p[b][v], p[c][v], x1, w[0][v], w[1][v], w[2][v], w[3][v]) }; HVX_Vector s[2];
            silu(s, z, gt, t2); p[a][i] = x0; p[a][v] = x1;
            if (i < nq) { st[i] = s[0]; st[v] = s[1]; q2[i / 2u] = squares(s); } else { y[i] = s[0]; y[v] = s[1]; } }
        if (nq) { q2[0] = scales(sums(q2, 16u), o->eps); const int32_t *inv = (const int32_t *)q2; for (uint32_t i = 0; i < nq; i++) y[i] = times(st[i], Q6_V_vsplat_R(inv[i / 2u])); } /* q and k: all heads of the token at once */
        const uint32_t q = a; a = b; b = c; c = q;
    }
    const uint32_t od[3] = { a, b, c }; for (uint32_t k = 0; k < 3u; k++) for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair q = wide(p[od[k]][i]); HVX_Vector *d = (HVX_Vector *)(o->ring + h0 * 128u + k * 8192u) + 2u * i; d[0] = Q6_V_lo_W(q); d[1] = Q6_V_hi_W(q); }
}
/* ---- the convolution on the results of the input matrix ---- */
/* tokens r and r + 1 of a chunk of four strips: channels 0 to 63 of both, then 64 to 127 */
INL const HVX_Vector *pair_at(const uint8_t *src, uint32_t r) { return (const HVX_Vector *)(src + (size_t)(r / 32u) * 4u * TILE) + (r % 32u >> 1); }
/* the sums of neighbours, of a in the lower half and of b in the upper */
INL HVX_Vector two_sums(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair w = Q6_W_vdeal_VVR(b, a, -4); return ADD(Q6_V_lo_W(w), Q6_V_hi_W(w)); }
/* the norms of n <= 32 tokens at once; y: the first one's row, st: their values (zeros after an odd last token), q2: a vector of sums for every two tokens. st and q2 are in cached memory: in VTCM, where HMX works at the same time, this took a quarter longer */
#ifdef SC3_PP_SMALL
#define KEEP_OF(o) ((o)->keep)
#else
#define KEEP_OF(o) ((__fp16 *)NULL)
#endif
#ifdef SC3_PP_INT
#define REAL(x, s, r) (kf ? real(x, both(s, Q6_Vh_vsplat_R(kf[r]))) : (x)) /* results of an integer product */
#else
#define REAL(x, s, r) (x)
#endif
/* Every step for several tokens: alone, each would wait for the one before it */
static void norms(HVX_Vector *restrict y, const HVX_Vector *restrict st, HVX_Vector *restrict q2, uint32_t n, float eps) { const uint32_t pairs = (n + 1u) / 2u;
#define ALL(k, n) _Pragma("unroll") for (uint32_t k = 0; k < (n); k++)
    for (uint32_t i = 0; i < pairs; i += 2u) { const HVX_Vector *v = st + 4u * i; const uint32_t m = i + 1u < pairs ? 2u : 1u; HVX_Vector a[4]; /* a pair past the end is read and not used */
        ALL(k, 4u) { const HVX_VectorPair e = Q6_Wqf32_vmpy_VhfVhf(v[2u * k], v[2u * k]), f = Q6_Wqf32_vmpy_VhfVhf(v[2u * k + 1u], v[2u * k + 1u]); a[k] = Q6_Vsf_equals_Vqf32(QADD(QADD(Q6_V_lo_W(e), Q6_V_hi_W(e)), QADD(Q6_V_lo_W(f), Q6_V_hi_W(f)))); }
        const HVX_Vector s0 = two_sums(a[0], a[1]), s1 = two_sums(a[2], a[3]); q2[i] = s0; if (m > 1u) q2[i + 1u] = s1; }
    for (uint32_t i = pairs; i < 16u; i++) q2[i] = Q6_V_vzero();
    for (uint32_t m = 8u; m; m /= 2u) for (uint32_t i = 0; i < m; i++) q2[i] = two_sums(q2[2u * i], q2[2u * i + 1u]);
    q2[0] = scales(q2[0], eps); const int32_t *inv = (const int32_t *)q2; uint32_t i = 0;
    for (; i + 4u <= n; i += 4u, y += 4u * 192u, st += 8) { HVX_Vector z[8]; ALL(k, 8u) z[k] = times(st[k], Q6_V_vsplat_R(inv[i + k / 2u])); ALL(k, 8u) y[k / 2u * 192u + k % 2u] = z[k]; }
    for (; i < n; i++, y += 192, st += 2) { const HVX_Vector sc = Q6_V_vsplat_R(inv[i]); y[0] = times(st[0], sc); y[1] = times(st[1], sc); }
#undef ALL
}
static void norms_few(HVX_Vector *restrict y, const HVX_Vector *restrict st, HVX_Vector *restrict q2, uint32_t n, float eps);
/* Head j of a pass. Every thread has a run of tokens and finds the three before it in the same chunk, or at the start of a pass in the history the
 * pass before left (chunk c - nc is finished long before). A pass writes the other history than it reads, so no thread waits for another. */
/* In groups of 32 tokens and three small loops, each with few constants: in one loop there were not registers enough, and most packets fetched things from the stack. b: the three tokens before the group, then
 * the group, 2 vectors a token; the convolution of token i needs tokens i to i + 3 there and takes the place of i, so the group's last three stay for the next */
INL void conv_run(const int few, const int norm, const struct sc3_ppl *o, const struct sc3_ppx *m, const uint32_t p, const uint32_t j, const uint32_t n, const uint32_t r0, const uint32_t r1, const uint8_t *src, const HVX_Vector *sw, __fp16 *hist, HVX_Vector *restrict b) { /* few: with little code; norm: heads of q and k, but for few a constant for the compiler; hist NULL: from the layer's history, and into it at the end */
    const HVX_Vector *gt = (const HVX_Vector *)(o->vtcm + SC3_PPL_CV_GATE), t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), gt[2]); HVX_Vector *restrict q2 = b + 72, h[6]; __fp16 *const keep = KEEP_OF(o);
#ifdef SC3_PP_INT
    const uint16_t *const kf = m->ints ? m->kf[SC3_PPX_KF(p)] : NULL; const HVX_Vector s0 = kf ? two_strips(sw) : Q6_V_vzero(), s1 = kf ? two_strips(sw + 2) : Q6_V_vzero();
#endif
    for (uint32_t i = 0; i < 3u; i++) {
        if (r0 + i < 3u) { const uint32_t k = r0 + i; /* k tokens after the oldest in the history */
            if (p) { const HVX_Vector *a = (const HVX_Vector *)(hist + ((p & 1u) * 3u + k) * 8192u); b[2u * i] = a[0]; b[2u * i + 1u] = a[1]; }
            else { const HVX_Vector *a = (const HVX_Vector *)(o->ring + k * 8192u + j * 128u); b[2u * i] = pack(a[0], a[1]); b[2u * i + 1u] = pack(a[2], a[3]); } }
        else { const uint32_t r = r0 + i - 3u; const HVX_Vector *t = pair_at(src, r); const HVX_VectorPair u = Q6_W_vdeal_VVR(t[16], t[0], -2), v = Q6_W_vdeal_VVR(t[48], t[32], -2); b[2u * i] = REAL(r & 1u ? Q6_V_hi_W(u) : Q6_V_lo_W(u), s0, r); b[2u * i + 1u] = REAL(r & 1u ? Q6_V_hi_W(v) : Q6_V_lo_W(v), s1, r); }
    }
#define KEEP(i, a) do { HVX_Vector *k_ = (HVX_Vector *)(keep + (size_t)(i) * 8192u + j * 128u); k_[0] = (a)[0]; k_[1] = (a)[1]; } while (0)
    if (keep && !r0) for (uint32_t i = 0; i < 3u; i++) KEEP(i, b + 2u * i);
    HVX_Vector *restrict y = (HVX_Vector *)(m->y + (size_t)(p * m->P + r0) * m->ys + j * 128u);
#define ALL(k, n) _Pragma("unroll") for (uint32_t k = 0; k < (n); k++)
    for (uint32_t r = r0, g; r < r1; r += g, y += g * 192u) { g = le(32u, r1 - r); HVX_Vector *restrict x = b + 6;
        for (uint32_t i = 0; i < g; i += 2u, x += 4) { const HVX_Vector *t = pair_at(src, r + i); const HVX_VectorPair u = Q6_W_vdeal_VVR(t[16], t[0], -2), v = Q6_W_vdeal_VVR(t[48], t[32], -2); /* of an odd last token the second is one that does not count */
            const HVX_Vector x0 = REAL(Q6_V_lo_W(u), s0, r + i), x1 = REAL(Q6_V_lo_W(v), s1, r + i), e0 = REAL(Q6_V_hi_W(u), s0, r + i + 1u), e1 = REAL(Q6_V_hi_W(v), s1, r + i + 1u); x[0] = x0; x[1] = x1; x[2] = e0; x[3] = e1; }
        if (keep) for (uint32_t i = 0; i < g; i++) KEEP(3u + r + i, b + 6u + 2u * i);
        ALL(k, 6u) h[k] = b[2u * g + k];
        for (uint32_t k = 0; k < 2u; k++) { HVX_Vector w[4], *z = b + k; for (uint32_t i = 0; i < 4u; i++) { const HVX_Vector *a = (const HVX_Vector *)(o->conv + i * 8192u + j * 128u) + 2u * k; w[i] = pack(a[0], a[1]); }
            const HVX_Vector w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3]; HVX_Vector a = z[0], c = z[2], d = z[4]; uint32_t i = 0; /* a, c, d: 3, 2 and 1 tokens ago */
            for (; i + 2u <= g; i += 2u, z += 4) { const HVX_Vector x0 = z[6], x1 = z[8], y0 = taps(a, c, d, x0, w0, w1, w2, w3), y1 = taps(c, d, x0, x1, w0, w1, w2, w3); z[0] = y0; z[2] = y1; a = d; c = x0; d = x1; }
            if (i < g) z[0] = taps(a, c, d, z[6], w0, w1, w2, w3); }
        uint32_t i = 0; const HVX_Vector *z = b; HVX_Vector *restrict d = y;
        for (; i + 2u <= g; i += 2u, z += 4) { HVX_Vector v[4], s[4]; ALL(k, 4u) v[k] = z[k]; silu4(s, v, gt, t2); if (norm) ALL(k, 4u) b[2u * i + k] = s[k]; else { d[0] = s[0]; d[1] = s[1]; d[192] = s[2]; d[193] = s[3]; d += 384; } }
        if (i < g) { HVX_Vector v[4], s[4]; v[0] = v[2] = z[0]; v[1] = v[3] = z[1]; silu4(s, v, gt, t2); if (norm) { b[2u * i] = s[0]; b[2u * i + 1u] = s[1]; b[2u * i + 2u] = b[2u * i + 3u] = Q6_V_vzero(); } else { d[0] = s[0]; d[1] = s[1]; } }
        if (norm && few) norms_few(y, b, q2, g, o->eps); else if (norm) norms(y, b, q2, g, o->eps);
        ALL(k, 6u) b[k] = h[k];
    }
#undef ALL
#undef KEEP
    if (!hist) { for (uint32_t i = 0; i < 3u; i++) for (uint32_t v = 0; v < 2u; v++) { const HVX_VectorPair q = wide(h[2u * i + v]); HVX_Vector *d = (HVX_Vector *)(o->ring + i * 8192u + j * 128u) + 2u * v; d[0] = Q6_V_lo_W(q); d[1] = Q6_V_hi_W(q); } return; }
    if (r1 == n) for (uint32_t i = 0; i < 3u; i++) { HVX_Vector *d = (HVX_Vector *)(hist + ((~p & 1u) * 3u + i) * 8192u); d[0] = h[2u * i]; d[1] = h[2u * i + 1u]; }
}
void sc3_ppl_conv_out(const struct sc3_ppx *m, uint32_t c, uint32_t tid) {
    const struct sc3_ppl *o = (const struct sc3_ppl *)m->arg; const uint32_t p = c / m->nc, j = c % m->nc, n = le(m->P, m->M - p * m->P), pairs = (n + 1u) / 2u, r0 = 2u * (pairs * tid / SC3_PPL_HVX), r1 = le(2u * (pairs * (tid + 1u) / SC3_PPL_HVX), n);
    if (r0 >= r1) return;
#ifdef SC3_PP_INT
    const HVX_Vector *sw = (const HVX_Vector *)(m->vtcm + SC3_PPX_SW(c));
#else
    const HVX_Vector *sw = NULL;
#endif
    const uint8_t *src = m->vtcm + SC3_PPX_OUT + c % SC3_PPX_NO * SC3_PPX_OUT_B; __fp16 *hist = (__fp16 *)(o->vtcm + SC3_PPL_CV) + j * 128u; HVX_Vector *st = (HVX_Vector *)(o->near + tid * SC3_PPG_NEAR_B);
    if (j < 32u) conv_run(0, 1, o, m, p, j, n, r0, r1, src, sw, hist, st); else conv_run(0, 0, o, m, p, j, n, r0, r1, src, sw, hist, st);
}
#ifdef SC3_PXF
void sc3_ppl_conv_few(const struct sc3_pxf *f, uint32_t j, uint32_t tid) {
    const struct sc3_ppl *o = (const struct sc3_ppl *)f->arg; const struct sc3_ppx *m = f->m; conv_run(1, j < 32u, o, m, 0u, j, m->M, 0u, m->M, m->vtcm + f->o_out + j * 4u * TILE, (const HVX_Vector *)(m->vtcm + f->o_scl) + 4u * j, NULL, few_near(f, tid));
}
/* norms() with little code, for a draft's check: its few tokens run it once a chunk, and every line of 128 bytes that has to come from memory first costs more than the arithmetic. Behind sc3_ppl_conv_few, so that one request brings both (sc3_pp_code.inc) */
static __attribute__((noinline)) void norms_few(HVX_Vector *restrict y, const HVX_Vector *restrict st, HVX_Vector *restrict q2, uint32_t n, float eps) { const uint32_t pairs = (n + 1u) / 2u;
    for (uint32_t i = 0; i < 16u; i++) q2[i] = i < pairs ? two_sums(squares(st + 4u * i), squares(st + 4u * i + 2u)) : Q6_V_vzero();
    for (uint32_t m = 8u; m; m /= 2u) for (uint32_t i = 0; i < m; i++) q2[i] = two_sums(q2[2u * i], q2[2u * i + 1u]);
    q2[0] = scales(q2[0], eps); const int32_t *inv = (const int32_t *)q2;
    for (uint32_t i = 0; i < n; i++, y += 192, st += 2) { const HVX_Vector sc = Q6_V_vsplat_R(inv[i]); y[0] = times(st[0], sc); y[1] = times(st[1], sc); }
}
void sc3_ppl_conv_ahead(const struct sc3_pxf *f, uint32_t k) { const struct sc3_ppl *o = (const struct sc3_ppl *)f->arg; if (!k) { l2f(o->x, 4096u, 4096u, o->M); return; } const uint32_t at = (k - 1u) / 2u * 1024u; if (!(k & 1u)) l2f(o->ring + at, 4096u, 32768u, 3u); else l2f(o->conv + at, 4096u, 32768u, 4u); }
#endif
#ifdef SC3_PP_SMALL
void sc3_ppl_keep_take(float *ring, const __fp16 *keep, uint32_t n) {
    const HVX_Vector *s = (const HVX_Vector *)(keep + (size_t)n * 8192u); HVX_Vector *d = (HVX_Vector *)ring; l2f(s, 4096u, 4096u, 12u);
    for (uint32_t i = 0; i < 384u; i++) { const HVX_VectorPair q = wide(s[i]); d[2u * i] = Q6_V_lo_W(q); d[2u * i + 1u] = Q6_V_hi_W(q); }
}
#endif
void sc3_ppl_conv_end(const struct sc3_ppl *o, uint32_t tid) {
    const HVX_Vector *s = (const HVX_Vector *)((const __fp16 *)(o->vtcm + SC3_PPL_CV) + o->last * 3u * 8192u); HVX_Vector *d = (HVX_Vector *)o->ring;
    for (uint32_t i = 384u * tid / SC3_PPL_HVX; i < 384u * (tid + 1u) / SC3_PPL_HVX; i++) { const HVX_VectorPair q = wide(s[i]); d[2u * i] = Q6_V_lo_W(q); d[2u * i + 1u] = Q6_V_hi_W(q); }
}
/* log(1 + e^x), good to a few 1e-7 of its value also where it is small */
INL HVX_Vector softplus(HVX_Vector x) {
    const HVX_Vector one = fl(1.0f), u = elem_exp2_hvx(MUL(x, fl(1.4426950409f))), w = ADD(one, u), ex = Q6_Vw_vasr_VwR(Q6_Vw_vsub_VwVw(w, Q6_V_vsplat_R(0x3F3504F3)), 23), m = Q6_Vw_vsub_VwVw(w, Q6_Vw_vasl_VwR(ex, 23));
    const HVX_Vector s = MUL(SUB(m, one), elem_recip_hvx(ADD(m, one))), q = MUL(s, s); HVX_Vector p = ADD(MUL(q, fl(1.0f / 7.0f)), fl(0.2f)); p = ADD(MUL(p, q), fl(1.0f / 3.0f)); p = ADD(MUL(MUL(p, q), s), s);
    const HVX_Vector ln = ADD(ADD(p, p), MUL(Q6_Vsf_equals_Vw(ex), fl(0.69314718056f))), d = SUB(w, one), y = MUL(MUL(ln, u), elem_recip_hvx(d)); /* what w lost of u */
    const HVX_Vector r = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(d, Q6_V_vzero()), y, u); return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, fl(20.0f)), x, r);
}
/* 32 x 32 numbers, rows to columns; a is lost */
INL void turn(HVX_Vector *restrict d, HVX_Vector *restrict a) {
    for (uint32_t k = 0; k < 5u; k++) { const HVX_Vector *restrict x = k & 1u ? d : a; HVX_Vector *restrict y = k & 1u ? a : d; for (uint32_t i = 0; i < 16u; i++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(x[i + 16u], x[i], -4); y[2u * i] = Q6_V_lo_W(w); y[2u * i + 1u] = Q6_V_hi_W(w); } }
}
/* beta and decay, a head's 32 tokens side by side as the state step takes them; missing tokens give 0 */
void sc3_ppl_coef(const struct sc3_ppl *o, uint32_t tid) {
    const HVX_Vector dt = *(const HVX_UVector *)o->dt, sa = MUL(*(const HVX_UVector *)o->a, fl(1.4426950409f)); const uint32_t nc = (o->M + 31u) / 32u; HVX_Vector a[32];
    for (uint32_t c = nc * tid / SC3_PPL_HVX; c < nc * (tid + 1u) / SC3_PPL_HVX; c++) { const HVX_Vector *x = (const HVX_Vector *)(o->bav + (size_t)c * 2048u); const uint32_t n = le(32u, o->M - 32u * c); HVX_Vector *b = (HVX_Vector *)o->beta + 32u * c, *d = (HVX_Vector *)o->d + 32u * c;
        for (uint32_t t = 0; t < 32u; t++) a[t] = t < n ? elem_sigmoid_hvx(Q6_V_lo_W(wide(x[t]))) : Q6_V_vzero();
        turn(b, a);
        for (uint32_t t = 0; t < 32u; t++) a[t] = t < n ? elem_exp2_hvx(MUL(softplus(ADD(Q6_V_hi_W(wide(x[t])), dt)), sa)) : Q6_V_vzero();
        turn(d, a); }
}
void sc3_pp_to_hf_pair(__fp16 *y, const float *x) { const HVX_Vector *s = (const HVX_Vector *)x; *(HVX_Vector *)y = pack(s[0], s[1]); }
void sc3_pp_to_hf(__fp16 *y, const float *x) { HVX_Vector *d = (HVX_Vector *)y; const HVX_Vector *s = (const HVX_Vector *)x; for (uint32_t i = 0; i < 32u; i++) d[i] = pack(s[2u * i], s[2u * i + 1u]); }
void sc3_pp_to_sf(float *y, const __fp16 *x) { HVX_Vector *d = (HVX_Vector *)y; const HVX_Vector *s = (const HVX_Vector *)x; for (uint32_t i = 0; i < 32u; i++) { const HVX_VectorPair w = wide(s[i]); d[2u * i] = Q6_V_lo_W(w); d[2u * i + 1u] = Q6_V_hi_W(w); } }
void sc3_ppl_flush(void) { qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE); }
#ifdef SC3_STEPS
/* ---- layers of other sizes: sc3_pp_gdn_any.h ---- */
#include "sc3_pp_gdn_any.h"
int sc3_ppd_reset(struct sc3_ppd *o) {
    const uint32_t C = (2u * SC3_PPD_Q + o->V) * 128u; if (!o->M || o->M > 8192u || !o->V || o->V > SC3_PPD_MAX_V || !o->vtcm || ((uintptr_t)o->vtcm & 127u)) return -77;
    if (o->what == SC3_PPD_CONV) { if (!o->x || !o->taps || !o->ring || o->xs < C || o->xs % 64u || !(o->eps > 0.0f) || (((uintptr_t)o->x | (uintptr_t)o->taps | (uintptr_t)o->ring | (uintptr_t)o->hist | (uintptr_t)o->keep) & 127u)) return -77; gate_table(o->vtcm); }
    else if (o->what == SC3_PPD_COEF) { if (!o->ba || !o->dt || !o->a || !o->beta || !o->d || o->bs % 64u || o->bs < 2u * o->V || (((uintptr_t)o->ba | (uintptr_t)o->dt | (uintptr_t)o->a | (uintptr_t)o->beta | (uintptr_t)o->d) & 127u)) return -77;
        for (uint32_t h = 0; h < o->V; h++) if (!(o->a[h] < 0.0f)) return -56; }
    else if (o->what == SC3_PPD_GATE) { if (!o->x || !o->z || o->xs < o->V * 128u || o->zs < o->V * 128u || (o->xs | o->zs) % 64u || (((uintptr_t)o->x | (uintptr_t)o->z) & 127u)) return -77; }
    else return -77;
    atomic_store(&o->next, 0u); return 0;
}
/* eight heads of a token */
static void any_gate(const struct sc3_ppd *o, uint32_t t, uint32_t e) {
    HVX_Vector *x = (HVX_Vector *)(o->x + (size_t)t * o->xs); const HVX_Vector *z = (const HVX_Vector *)(o->z + (size_t)t * o->zs); const uint32_t a = 16u * e, b = le(a + 16u, 2u * o->V);
    if (t + 1u < o->M) { l2f((const uint8_t *)(x + a) + o->xs * 2u, 128u, 128u, b - a); l2f((const uint8_t *)(z + a) + o->zs * 2u, 128u, 128u, b - a); }
    for (uint32_t i = a; i < b; i++) x[i] = times(x[i], z[i]);
}
/* one head, all tokens */
static void any_conv(const struct sc3_ppd *o, uint32_t h) {
    const uint32_t C = (2u * SC3_PPD_Q + o->V) * 128u, unit = h < 2u * SC3_PPD_Q; HVX_Vector w[4][2], p[3][2]; const HVX_Vector *gt = (const HVX_Vector *)o->vtcm; const HVX_Vector t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), gt[2]);
    for (uint32_t i = 0; i < 2u; i++) { for (uint32_t k = 0; k < 4u; k++) { const HVX_Vector *c = (const HVX_Vector *)(o->taps + (size_t)k * C + h * 128u) + 2u * i; w[k][i] = pack(c[0], c[1]); }
        for (uint32_t k = 0; k < 3u; k++) { const HVX_Vector *c = (const HVX_Vector *)(o->ring + (size_t)k * C + h * 128u) + 2u * i; p[k][i] = o->hist ? ((const HVX_Vector *)(o->hist + (size_t)k * C + h * 128u))[i] : pack(c[0], c[1]); } }
    if (o->keep) for (uint32_t k = 0; k < 3u; k++) for (uint32_t i = 0; i < 2u; i++) ((HVX_Vector *)(o->keep + (size_t)k * C + h * 128u))[i] = p[k][i];
    uint32_t a = 0, b = 1, c = 2; /* oldest to newest */
    for (uint32_t t = 0; t < o->M; t++) { HVX_Vector *y = (HVX_Vector *)(o->x + (size_t)t * o->xs + h * 128u);
        if (t % 16u == 0u && t + 16u < o->M) l2f(y + 16u * (o->xs / 64u), 256u, o->xs * 2u, le(16u, o->M - t - 16u));
        const HVX_Vector x0 = y[0], x1 = y[1], z[2] = { taps(p[a][0], p[b][0], p[c][0], x0, w[0][0], w[1][0], w[2][0], w[3][0]), taps(p[a][1], p[b][1], p[c][1], x1, w[0][1], w[1][1], w[2][1], w[3][1]) }; HVX_Vector s[2];
        silu(s, z, gt, t2); p[a][0] = x0; p[a][1] = x1; if (o->keep) { HVX_Vector *e = (HVX_Vector *)(o->keep + (size_t)(3u + t) * C + h * 128u); e[0] = x0; e[1] = x1; }
        if (unit) { HVX_Vector q = squares(s); for (uint32_t r = 64u; r >= 4u; r /= 2u) q = ADD(q, Q6_V_vror_VR(q, r)); q = scales(q, o->eps); s[0] = times(s[0], q); s[1] = times(s[1], q); }
        y[0] = s[0]; y[1] = s[1]; { const uint32_t q = a; a = b; b = c; c = q; } }
    if (o->keep) return;
    const uint32_t od[3] = { a, b, c }; for (uint32_t k = 0; k < 3u; k++) for (uint32_t i = 0; i < 2u; i++) { const HVX_VectorPair q = wide(p[od[k]][i]); HVX_Vector *d = (HVX_Vector *)(o->ring + (size_t)k * C + h * 128u) + 2u * i; d[0] = Q6_V_lo_W(q); d[1] = Q6_V_hi_W(q); }
}
/* 32 tokens of the 32 heads of a block */
static void any_coef(const struct sc3_ppd *o, uint32_t c, uint32_t block) {
    const uint32_t nc = (o->M + 31u) / 32u, n = le(32u, o->M - 32u * c), h = 32u * block; const HVX_Vector dt = ((const HVX_Vector *)o->dt)[block], sa = MUL(((const HVX_Vector *)o->a)[block], fl(1.4426950409f)); HVX_Vector a[32];
    HVX_Vector *b = (HVX_Vector *)o->beta + 32u * ((size_t)block * nc + c), *d = (HVX_Vector *)o->d + 32u * ((size_t)block * nc + c); const __fp16 *x = o->ba + (size_t)c * 32u * o->bs;
#define ROW(t, at) Q6_V_lo_W(wide(*(const HVX_UVector *)(x + (size_t)(t) * o->bs + (at))))
    for (uint32_t t = 0; t < 32u; t++) a[t] = t < n ? elem_sigmoid_hvx(ROW(t, h)) : Q6_V_vzero();
    turn(b, a);
    for (uint32_t t = 0; t < 32u; t++) a[t] = t < n ? elem_exp2_hvx(MUL(softplus(ADD(ROW(t, o->V + h), dt)), sa)) : Q6_V_vzero();
    turn(d, a);
#undef ROW
}
int sc3_ppd_poll(struct sc3_ppd *o, uint32_t tid) {
    if (tid >= SC3_PPL_HVX) return 2;
    const uint32_t k = atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed), nc = (o->M + 31u) / 32u;
    if (o->what == SC3_PPD_CONV) { if (k >= 2u * SC3_PPD_Q + o->V) return 2; any_conv(o, k); return 1; }
    if (o->what == SC3_PPD_GATE) { const uint32_t e = (o->V + 7u) / 8u; if (k >= o->M * e) return 2; any_gate(o, k / e, k % e); return 1; }
    if (k >= nc * SC3_PPD_ROUNDS(o->V)) return 2; any_coef(o, k % nc, k / nc); return 1;
}
#ifdef SC3_STEPS_MULTI
#include "sc3_pp_gdp.inc"
#endif
#endif
