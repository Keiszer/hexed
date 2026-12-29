#ifndef SC3_LOOP_SHIFT /* with SC3_ALIGN128 every function begins on a 128-byte line; 32 bytes of nop then keep the ends of these functions' long loops off such lines (sim-test/loop-starts.py --128) */
#ifdef SC3_ALIGN128
#define SC3_LOOP_SHIFT __asm__ __volatile__(".rept 8\n{ nop }\n.endr");
#else
#define SC3_LOOP_SHIFT
#endif
#endif
/* Part of sc3_qwen4_hc_opt.c (SC3_QWEN4_HC_EARLY): the parts of the mix in one hand-off. Same numbers as the ordinary workers, bit for bit,
 * with fewer instructions per weight: the integer sums and the float scaling run in loops of their own, so that neither waits for the other. */
#define SDOT(acc, w, x) acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w, x) /* signed weights: no +128 to take off again */

#ifdef SC3_QK_PROF
#define AT(k) (j->pf_at[tid][k] = sc3_pf_cycles())
#else
#define AT(k) ((void)0)
#endif

/* quant16 for this path, same bits: the four vectors of a group are reduced together, and no number is taken out of a vector register, which stalls the thread.
 * scale and off (128 times the sum of q; only if asked for): vector i / 4 holds group i's in every fourth word, OF spreads it. The threads' stacks are small. */
struct q16v { int8_t hi[1024], lo[1024]; HVX_Vector scale[8], off[2]; } __attribute__((aligned(128)));
struct q16v8 { int8_t hi[256], lo[256]; HVX_Vector scale[2], off[2]; } __attribute__((aligned(128))); /* for 8 vectors: this one lies on the deepest path of the stack */
#define OF(a, i) Q6_V_vrdelta_VV((a)[(i) >> 2], ((const HVX_Vector *)word_of)[(i) & 3u])
static const uint8_t word_of[4][128] __attribute__((aligned(128))) = { /* vrdelta: word k everywhere: byte i comes from 4 k + i % 4 */
#define W4(w, k) (uint8_t)(4 * (w) ^ 4 * (k)), (uint8_t)(4 * (w) ^ 4 * (k)), (uint8_t)(4 * (w) ^ 4 * (k)), (uint8_t)(4 * (w) ^ 4 * (k))
#define W32(w, k) W4(w, k), W4(w + 1, k), W4(w + 2, k), W4(w + 3, k), W4(w + 4, k), W4(w + 5, k), W4(w + 6, k), W4(w + 7, k)
    { W32(0, 0), W32(8, 0), W32(16, 0), W32(24, 0) }, { W32(0, 1), W32(8, 1), W32(16, 1), W32(24, 1) }, { W32(0, 2), W32(8, 2), W32(16, 2), W32(24, 2) }, { W32(0, 3), W32(8, 3), W32(16, 3), W32(24, 3) } };
#undef W32
#undef W4
INL void quant16v(const HVX_Vector *x, uint32_t n, int8_t *hi, int8_t *lo, HVX_Vector *scale, HVX_Vector *off, const int offs) {
    const HVX_Vector sign = Q6_V_vsplat_R((int32_t)0x80000000), half = elem_splatf(0.5f), tiny = elem_splatf(1e-30f), r = Q6_V_vsplat_R(128), top = elem_splatf(32512.0f), unit = elem_splatf(1.0f / 32512.0f);
    const HVX_Vector *const word = (const HVX_Vector *)word_of;
#define FOUR(m, a, OP) do { const HVX_VectorPair p_ = Q6_W_vshuff_VVR(a[1], a[0], -4), q_ = Q6_W_vshuff_VVR(a[3], a[2], -4); const HVX_Vector s_ = OP(Q6_V_lo_W(p_), Q6_V_hi_W(p_)), t_ = OP(Q6_V_lo_W(q_), Q6_V_hi_W(q_)); \
        const HVX_VectorPair u_ = Q6_W_vshuff_VVR(t_, s_, -8); m = OP(Q6_V_lo_W(u_), Q6_V_hi_W(u_)); m = OP(m, Q6_V_vror_VR(m, 64)); m = OP(m, Q6_V_vror_VR(m, 32)); m = OP(m, Q6_V_vror_VR(m, 16)); } while (0) /* word k: of a[k] */
    for (uint32_t i = 0; i < n; i += 4u) {
        HVX_Vector a[4], q[4], h[4], m;
        #pragma unroll
        for (int k = 0; k < 4; k++) a[k] = Q6_Vsf_vabs_Vsf(x[i + k]);
        FOUR(m, a, Q6_Vsf_vfmax_VsfVsf);
        const HVX_Vector inv = Q6_V_vand_QV(Q6_Q_vcmp_gt_VsfVsf(m, tiny), MUL(elem_recip_hvx(m), top));
        scale[i >> 2] = MUL(m, unit);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const HVX_Vector v = MUL(x[i + k], Q6_V_vrdelta_VV(inv, word[k]));
            q[k] = Q6_Vw_equals_Vsf(ADD(v, Q6_V_vor_VV(half, Q6_V_vand_VV(v, sign)))); /* nearest */
            h[k] = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(q[k], r), 8);
        }
        if (offs) { FOUR(m, q, Q6_Vw_vadd_VwVw); off[i >> 2] = Q6_Vw_vasl_VwR(m, 7); }
        *(HVX_Vector *)(lo + 32u * i) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q[3], q[2]), Q6_Vh_vpacke_VwVw(q[1], q[0]));
        *(HVX_Vector *)(hi + 32u * i) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(h[3], h[2]), Q6_Vh_vpacke_VwVw(h[1], h[0]));
    }
#undef FOUR
}

int sc3_hc_early_down(struct sc3_hc_job *j, dma_ring *r, uint8_t *down, uint8_t *up, uint32_t tid) {
    const uint32_t G = j->groups, n[2] = { CHUNK * G * SC3_HC_TILE, CHUNK * (j->up8 ? UP8_STRIP : UP_STRIP) };
    const uint8_t *src[2] = { j->down + (uint64_t)tid * (COLS / CHUNK) * n[0], j->up + (uint64_t)tid * (UP_STRIPS / CHUNK) * n[1] };
    uint8_t *dst[2] = { down, up };
    /* the residual and the block output may have left the cache: ask for all lines at once, before the transfers fill the memory's queue */
    const uint64_t box = ((uint64_t)4096u << 32) | (4096u << 16) | 1u;
    Q6_l2fetch_AP((void *)(uintptr_t)(j->res + tid * 1024u), box);
    if (j->y) Q6_l2fetch_AP((void *)(uintptr_t)(j->y + (tid & 1u) * 1024u), box);
    /* gamma first, behind this thread's up strips: read through the cache it stalls, because these transfers keep the memory busy */
#ifdef SC3_QWEN4_AHEAD
    _Static_assert(CHUNK == SC3_HC_CHUNK, "early chunks");
    const uint8_t *const pre = j->pre ? j->pre + tid * SC3_HC_PRE_T : NULL, *const rest = pre && j->rest ? j->rest + tid * SC3_HC_REST_T : NULL, *const more = pre && j->more ? j->more + tid * SC3_HC_MORE_T : NULL;
    const uint32_t nr = SC3_HC_PRE + (rest ? SC3_HC_REST : 0u), np = !pre ? 0u : more ? nr + SC3_HC_MORE : nr, there = rest ? SC3_HC_PRE + j->there[tid] : 0u; uint32_t over = j->then ? j->over : 0u; /* chunks: in pre and rest; queued before; seen before */
    const uint8_t *gv = pre ? pre : up + UP_STRIPS * UP8_STRIP;
    if (!pre)
#else
    const uint32_t np = 0u, there = 0u;
    uint8_t *gv = up + UP_STRIPS * UP8_STRIP;
#endif
    if (!gg_push(r, (dma_addr_t)(uintptr_t)gv, (dma_addr_t)(uintptr_t)(j->gamma + tid * 1024u), 4096u)) return -41;
    for (uint32_t m = 0; m < 2u; m++)
        for (uint32_t i = m ? 0u : np; i < 32u / CHUNK; i++)
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(dst[m] + i * n[m]), (dma_addr_t)(uintptr_t)(src[m] + i * n[m]), n[m])) return -41;

#ifdef SC3_QWEN4_AHEAD
    if (j->then && !over) { const int rc = j->then(j->then_arg, r, tid); if (rc) return rc; }
#endif
    AT(0);
    HVX_Vector *res = (HVX_Vector *)(j->res + tid * 1024u), *u = (HVX_Vector *)(j->u + tid * 1024u), sq = Q6_V_vzero();
    const HVX_Vector *gam = (const HVX_Vector *)gv;
    if (!rest && gg_pop_timeout(r, 2000000ull) < 0) return -41; /* with rest gamma has been seen, too */
    if (j->y) { /* sc3_hc_combine for this half stream, with its instructions */
        const HVX_Vector *b = (const HVX_Vector *)(j->y + (tid & 1u) * 1024u), k = elem_splatf(j->inj[tid / 2u]);
        for (uint32_t i = 0; i < COLS; i++) {
            const HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(res[i], Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b[i], k))));
            res[i] = v; u[i] = MUL(v, gam[i]); sq = ADD(sq, MUL(v, v));
        }
    } else for (uint32_t i = 0; i < COLS; i++) { const HVX_Vector v = res[i]; u[i] = MUL(v, gam[i]); sq = ADD(sq, MUL(v, v)); }
    for (int s = 64; s >= 4; s >>= 1) sq = ADD(sq, Q6_V_vror_VR(sq, s));
    const int32_t b = Q6_R_vextract_VR(sq, 0); memcpy(&j->ss[tid], &b, 4);
    AT(1);
    struct q16v q; quant16v(u, COLS, q.hi, q.lo, q.scale, q.off, 0);
    AT(2);
    HVX_Vector acc[SC3_HC_MAXG], sum[SC3_HC_MAXG];
    for (uint32_t g = 0; g < G; g++) acc[g] = Q6_V_vzero();
    const HVX_Vector *w = (const HVX_Vector *)down;
    for (uint32_t kt = 0; kt < COLS; kt++, w += 9u * G) {
        if (kt % CHUNK == 0u) { const uint32_t k = kt / CHUNK;
#ifdef SC3_QWEN4_AHEAD
            if (over && k >= over) {
                if (k == over) (void)atomic_fetch_add_explicit(&j->read, 1u, memory_order_acq_rel);
                if (atomic_load_explicit(&j->read, memory_order_acquire) == SC3_HC_NT) { const int rc = j->then(j->then_arg, r, tid); if (rc) return rc; over = 0u; }
            }
            if (pre) w = (const HVX_Vector *)(k < SC3_HC_PRE ? pre + 4096u + k * n[0] : k < nr ? rest + (k - SC3_HC_PRE) * n[0] : k < np ? more + (k - nr) * n[0] : down + k * n[0]); /* from np on this mix's own transfers */
#endif
            if (k >= there && gg_pop_timeout(r, 2000000ull) < 0) return -41;
        }
        const int64_t *h8 = (const int64_t *)(q.hi + 32u * kt), *l8 = (const int64_t *)(q.lo + 32u * kt);
        HVX_Vector he[4], ho[4], le[4], lo[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            he[k] = Q6_V_vsplat_R(Q6_R_vtrunehb_P(h8[k])); ho[k] = Q6_V_vsplat_R(Q6_R_vtrunohb_P(h8[k]));
            le[k] = Q6_V_vsplat_R(Q6_R_vtrunehb_P(l8[k])); lo[k] = Q6_V_vsplat_R(Q6_R_vtrunohb_P(l8[k]));
        }
        for (uint32_t g = 0; g < G; g++) {
            const HVX_Vector *t = w + 9u * g;
            HVX_Vector H = Q6_V_vzero(), L = Q6_V_vzero();
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(t[2 * k + 1], t[2 * k], -1);
                p = Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -1);
                SDOT(H, Q6_V_lo_W(p), he[k]); SDOT(H, Q6_V_hi_W(p), ho[k]); SDOT(L, Q6_V_lo_W(p), le[k]); SDOT(L, Q6_V_hi_W(p), lo[k]);
            }
            sum[g] = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(H, 8), L);
        }
        const HVX_Vector sc = OF(q.scale, kt);
        for (uint32_t g = 0; g < G; g++) acc[g] = ADD(acc[g], MUL(MUL(Q6_Vsf_equals_Vw(sum[g]), w[9u * g + 8u]), sc));
    }
    HVX_Vector *part = (HVX_Vector *)(j->part + tid * SC3_HC_MAXG * 32u);
    for (uint32_t g = 0; g < G; g++) part[g] = acc[g];
    return 0;
}

/* The Q8_0 up matrix, 8 strips at a time: the 16 input words of a tile column stay in registers for all 8. */
#define UPB 8u
INL int up8_fast(const struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid) {
    struct q16v8 q; quant16v((const HVX_Vector *)j->lo, 8u, q.hi, q.lo, q.scale, q.off, 1);
    const HVX_Vector sc = elem_splatf(j->scale[tid / 2u] * 0.25f), lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), flip = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector *u = (const HVX_Vector *)(j->u + tid * 1024u);
    HVX_Vector *out = (HVX_Vector *)(j->gated + tid * 1024u), *raw = j->gate ? (HVX_Vector *)(j->gate + tid * 1024u) : 0;
    for (uint32_t s = 0; s < UP_STRIPS; s += UPB) {
        for (uint32_t i = 0; i < UPB / CHUNK; i++) if (gg_pop_timeout(r, 2000000ull) < 0) return -41;
        const uint8_t *base = vtcm + s * UP8_STRIP;
        HVX_Vector a[UPB], sum[UPB];
        for (uint32_t i = 0; i < UPB; i++) a[i] = Q6_V_vzero();
        for (uint32_t kt = 0; kt < 8u; kt++) {
            const int32_t *h = (const int32_t *)q.hi + 8u * kt, *l = (const int32_t *)q.lo + 8u * kt;
            const int32_t h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3], h4 = h[4], h5 = h[5], h6 = h[6], h7 = h[7];
            const int32_t l0 = l[0], l1 = l[1], l2 = l[2], l3 = l[3], l4 = l[4], l5 = l[5], l6 = l[6], l7 = l[7];
            const HVX_Vector off = OF(q.off, kt);
            for (uint32_t i = 0; i < UPB; i++) { /* vector k holds the columns of input word 4 * (k & 1) + (k >> 1) */
                const HVX_Vector *t = (const HVX_Vector *)(base + i * UP8_STRIP) + 8u * kt;
                HVX_Vector H = Q6_V_vzero(), L = Q6_V_vzero(), w;
                w = Q6_V_vxor_VV(t[0], flip); DOT(H, w, h0); DOT(L, w, l0);
                w = Q6_V_vxor_VV(t[1], flip); DOT(H, w, h4); DOT(L, w, l4);
                w = Q6_V_vxor_VV(t[2], flip); DOT(H, w, h1); DOT(L, w, l1);
                w = Q6_V_vxor_VV(t[3], flip); DOT(H, w, h5); DOT(L, w, l5);
                w = Q6_V_vxor_VV(t[4], flip); DOT(H, w, h2); DOT(L, w, l2);
                w = Q6_V_vxor_VV(t[5], flip); DOT(H, w, h6); DOT(L, w, l6);
                w = Q6_V_vxor_VV(t[6], flip); DOT(H, w, h3); DOT(L, w, l3);
                w = Q6_V_vxor_VV(t[7], flip); DOT(H, w, h7); DOT(L, w, l7);
                sum[i] = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(H, 8), L), off);
            }
            const HVX_Vector qs = OF(q.scale, kt);
            const int half = (kt & 1u) ? 64 : 0;
            for (uint32_t i = 0; i < UPB; i++) {
                const HVX_Vector f = Q6_V_vror_VR(((const HVX_Vector *)(base + i * UP8_STRIP))[64u + (kt >> 1)], half);
                const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(f);
                const HVX_Vector dv = Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_lo_W(p), lo16), Q6_V_vror_VR(Q6_V_vand_VV(Q6_V_hi_W(p), lo16), 64));
                a[i] = ADD(a[i], MUL(MUL(Q6_Vsf_equals_Vw(sum[i]), dv), qs));
            }
        }
        for (uint32_t i = 0; i < UPB; i += 4u) { HVX_Vector g[4]; elem_sigmoid4_hvx(a + i, g);
            #pragma unroll
            for (uint32_t k = 0; k < 4u; k++) { if (raw) raw[s + i + k] = a[i + k]; out[s + i + k] = MUL(MUL(u[s + i + k], g[k]), sc); } }
    }
    return 0;
}
int sc3_hc_early_up(struct sc3_hc_job *j, dma_ring *r, uint8_t *up, uint32_t tid) { SC3_LOOP_SHIFT
#ifdef SC3_QWEN4_AHEAD
    if (j->then && j->over) { const int e = j->then(j->then_arg, r, tid); if (e) return e; } /* nothing if it has been called */
#endif
    float lo[256] __attribute__((aligned(128))), inj[4];
    struct sc3_hc_job own = *j; /* own scales, and own lo except on the last thread, which leaves the shared results */
    const int last = tid == SC3_HC_NT - 1u;
    if (!last) own.lo = lo;
    const int rc = sc3_hc_opt_down_finish(&own, last ? j->inj : inj);
    if (rc) return rc;
    return j->up8 ? up8_fast(&own, r, up, tid) : up_body(&own, r, up, tid, 1);
}
void sc3_hc_early_sum(const struct sc3_hc_job *j, uint32_t tid) { /* sc3_hc_up_finish, 8 of its 64 vectors */
#define ADDS(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
    const HVX_Vector *g = (const HVX_Vector *)j->gated;
    HVX_Vector *x = (HVX_Vector *)j->x;
    for (uint32_t i = 8u * tid; i < 8u * tid + 8u; i++) x[i] = ADDS(ADDS(g[i], g[64u + i]), ADDS(g[128u + i], g[192u + i]));
#undef ADDS
}
