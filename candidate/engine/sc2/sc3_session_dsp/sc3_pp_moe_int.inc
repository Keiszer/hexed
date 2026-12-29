/* Integer products for the batched MoE block (SC3_PP_INT), part of sc3_pp_moe.c: 16-bit inputs times 8-bit weights on HMX, about twice as fast as fp16, and weights that
 * unpack in half the time to half the room. The router stays fp16; a layer with a format that sc3_qk_bytes does not know runs as before.
 *
 * The numbers and layouts: sc3_pp_int.h. */
#ifndef SC3_LOOP_SHIFT /* with SC3_ALIGN128 every function begins on a 128-byte line; 32 bytes of nop then keep the ends of these functions' long loops off such lines (sim-test/loop-starts.py --128) */
#ifdef SC3_ALIGN128
#define SC3_LOOP_SHIFT __asm__ __volatile__(".rept 8\n{ nop }\n.endr");
#else
#define SC3_LOOP_SHIFT
#endif
#endif
#include "sc3_pp_int.h"
#define INT_E(down) int_e((down) ? 512u : 2048u)
/* tokens t to t + m - 1, whose rows the thread has just read: to 16 bits, in place in memory */
static int rows_int(struct sc3_ppm *o, dma_ring *r, uint32_t t, uint32_t m, uint32_t tid) {
    const uint32_t sl = o->th[tid].slot; int rc; HVX_Vector *d = (HVX_Vector *)(o->vtcm + SC3_PPM_XQ + (2u * tid + sl) * 16384u);
    if ((rc = pop_to(o, r, tid, o->th[tid].out[sl]))) return rc;
    for (uint32_t i = 0; i < m; i++) { const HVX_Vector *x = (const HVX_Vector *)(o->x + (size_t)(t + i) * SC3_PPM_K); HVX_Vector top, sq; int_norm(x, 1u, 32u, &top, &sq);
        const HVX_Vector k = power(top, sq), f = two_to(k); o->xs[t + i] = (uint16_t)Q6_R_vextract_VR(back(k), 0);
        for (uint32_t j = 0; j < 32u; j++) d[32u * i + j] = bytes_to(to16(x[j], f), o->ord[0]); }
    if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->x + (size_t)t * SC3_PPM_K), (dma_addr_t)(uintptr_t)d, 4096u, 4096u, 4096u, m)) return -41;
    o->th[tid].out[sl] = ++o->th[tid].pushed; o->th[tid].slot = sl ^ 1u; return 0;
}
static int rows_out(struct sc3_ppm *o, dma_ring *r, uint32_t tid) { return pop_to(o, r, tid, o->th[tid].pushed); }
#define UP_LESS 8 /* the up results come 2^8 smaller, so that no product with silu(gate) leaves fp16 */
/* A chunk's strips (32 outputs, all inputs) go round the threads, over all chunks of all passes; besides the weights each leaves its bias bank and its outputs' scales. */
#define STRIPS(role) ((role) == SC3_PPM_DOWN ? 16u : 4u) /* a chunk */
INL HVX_Vector *scales(const struct sc3_ppm *o, uint32_t p, uint32_t role) { return (HVX_Vector *)(o->vtcm + SC3_PPM_SW) + o->pass[p].set % SC3_PPM_KEEP * 96u + role * 16u; } /* a vector a strip: every output's scale twice, as halves */
static void decode_int(struct sc3_ppm *o, uint32_t c, uint32_t tid) {
    const uint32_t p = c / NCH, role = c % NCH / 4u, j = c % 4u, ns = STRIPS(role), down = role == SC3_PPM_DOWN, e = INT_E(down), z = c % SC3_PPM_NFI;
    const uint32_t first = (p % SC3_PPM_HVX) * (down ? 64u : 32u) + (down ? j * 16u : (role * 4u + j) * 4u); /* of all strips of its kind */
    for (uint32_t s = (tid + 700u - first) % SC3_PPM_HVX; s < ns; s += SC3_PPM_HVX) {
        float sc[32] __attribute__((aligned(128))); int32_t su[32] __attribute__((aligned(128)));
        SC3_QK_BYTES_ONE(o->mode[o->pass[p].e == o->n_exp][role], raw_at(o, c), chunk_tiles(role) * 32u, o->ord[down], s, o->vtcm + SC3_PPM_F16 + z * SC3_PPM_INT_B, (float *)((uintptr_t)sc - s * 128u), (int32_t *)((uintptr_t)su - s * 128u));
        int_bank(o->vtcm + SC3_PPM_BK + z * 4096u + s * 256u, &scales(o, p, role)[j * ns + s], su, sc, e, role == SC3_PPM_UP ? 1.0f / (1 << UP_LESS) : 1.0f);
    }
}
/* silu(gate) * up of two tokens at a time, all 512 of them, and back to 16 bits for the next matrix. The up results go without their tokens' factor, which joins the new one's. */
static void hidden_int(struct sc3_ppm *o, uint32_t p, uint32_t tid) { SC3_LOOP_SHIFT
    const uint32_t n = o->pass[p].n, *tok = o->list + o->pass[p].first; uint8_t *const vt = o->vtcm; const HVX_Vector *restrict tab = (const HVX_Vector *)(vt + SC3_PPM_TAB), *restrict sg = scales(o, p, SC3_PPM_GATE), *restrict su = scales(o, p, SC3_PPM_UP);
    const HVX_Vector t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]), mag = Q6_Vh_vsplat_R(0x7FFF), end = Q6_Vh_vsplat_R(0x47FF), zero = Q6_V_vzero(), sgn = SGN16, da = CV(turn_a[2u + o->ord[1]]), db = CV(turn_b[2u + o->ord[1]]);
    for (uint32_t q = (tid + p) % SC3_PPM_HVX; 2u * q < n; q += SC3_PPM_HVX) {
        const uint32_t m = q / 16u, k = q % 16u; const HVX_Vector st = Q6_V_vsplat_R(o->xs[tok[2u * q]] | (2u * q + 1u < n ? (uint32_t)o->xs[tok[2u * q + 1u]] << 16 : 0u)); HVX_Vector h[16], top = zero, a, b;
        const HVX_Vector *restrict g = (const HVX_Vector *)(vt + SC3_PPM_G + m * 4u * TILE) + k, *restrict u = (const HVX_Vector *)(vt + SC3_PPM_U + m * 4u * TILE) + k;
        #pragma clang loop unroll_count(2)
        for (uint32_t i = 0; i < 16u; i += 2u) { const uint32_t at = (i / 4u * 32u + i % 4u) * 16u;
            const HVX_Vector z[2] = { real(g[at], both(sg[i], st)), real(g[at + 16u], both(sg[i + 1u], st)) }, w[2] = { real(u[at], su[i]), real(u[at + 16u], su[i + 1u]) }; HVX_Vector y[2]; gate_two(y, z, tab, t2);
            #pragma unroll
            for (uint32_t j = 0; j < 2u; j++) { /* the table ends at 8: 1 beyond, 0 below -8 */
                const HVX_Vector v = FMULH(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vand_VV(z[j], mag), end), Q6_Vh_vmax_VhVh(z[j], zero), FMULH(z[j], y[j])), w[j]); const HVX_VectorPair r = HMUL(v, v);
                h[i + j] = v; top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(v, mag)); a = i + j ? QADD(a, Q6_V_lo_W(r)) : Q6_V_lo_W(r); b = i + j ? QADD(b, Q6_V_hi_W(r)) : Q6_V_hi_W(r); } }
        const HVX_VectorPair w = Q6_W_vshuff_VVR(SF(b), SF(a), -4); HVX_Vector s = ADD(Q6_V_lo_W(w), Q6_V_hi_W(w)); for (int z = 64; z >= 8; z >>= 1) s = ADD(s, Q6_V_vror_VR(s, z)); for (int z = 64; z >= 4; z >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, z));
        const HVX_Vector x = power(top, s), f = two_to(x); const uint32_t bk = (uint32_t)Q6_R_vextract_VR(Q6_Vh_vadd_VhVh(Q6_Vh_vadd_VhVh(back(x), st), Q6_Vh_vsplat_R(UP_LESS << 10)), 0); memcpy(o->hs[p % SC3_PPM_KEEP] + 2u * q, &bk, 4);
        HVX_Vector *restrict d = (HVX_Vector *)(vt + SC3_PPM_HID + m * 16u * TILE) + k; const HVX_Vector *restrict c = h;
        #pragma clang loop unroll_count(8)
        for (uint32_t i = 0; i < 16u; i++) d[16u * i] = Q6_V_vrdelta_VV(Q6_V_vdelta_VV(Q6_V_vxor_VV(Q6_Vh_vcvt_Vhf(FMULH(c[i], f)), sgn), da), db);
    }
}
/* a thread's part of results: the outputs' scales of columns 512 j to 512 j + 511 in their order; then rows q and q + 1 of the pass as halves again, to a and a + 8 */
INL void out_scales(const struct sc3_ppm *o, uint32_t p, uint32_t j, HVX_Vector *s) { const HVX_Vector *sd = scales(o, p, SC3_PPM_DOWN) + j * 16u; for (uint32_t c = 0; c < 8u; c++) s[c] = two_strips(sd + 2u * c); }
INL void out_int(const HVX_Vector *restrict s, const uint16_t *hs, const HVX_Vector *restrict t, HVX_Vector *restrict a) {
    const HVX_Vector s0 = Q6_Vh_vsplat_R(hs[0]), s1 = Q6_Vh_vsplat_R(hs[1]);
    #pragma clang loop unroll_count(4)
    for (uint32_t c = 0; c < 8u; c++) { const HVX_VectorPair w = Q6_W_vdeal_VVR(t[32u * c + 16u], t[32u * c], -2); a[c] = real(Q6_V_lo_W(w), both(s[c], s0)); a[8u + c] = real(Q6_V_hi_W(w), both(s[c], s1)); }
}
static void ints_reset(struct sc3_ppm *o) { /* a layer runs with integers if every format allows it */
#define IQ3(m) ((m) == 761u || (m) == 762u || ((m) >= 765u && (m) <= 769u))
    o->ord[0] = IQ3(o->mode[0][0]) || IQ3(o->mode[0][1]); o->ord[1] = IQ3(o->mode[0][2]); /* the inputs' order, by the formats that know only order 1 */
    o->ints = INT_ON(1u); for (int s = 0; s < 2; s++) for (int r = 0; r < 3; r++) if (!sc3_qk_bytes_ok(o->mode[s][r], r == SC3_PPM_DOWN ? 512u : 2048u, o->ord[r == SC3_PPM_DOWN])) o->ints = 0u;
    o->nf = o->ints ? SC3_PPM_NFI : SC3_PPM_NF; o->xs = (uint16_t *)o->probs;
}
