/* One token's attention by the vector threads alone; included by sc3_pp_att.c. The cache is the one of the batches.
 * A piece: ONE_BLK(hd) blocks of 32 positions of one key/value head, keys and values, 128 KB. Every thread takes pieces from one counter, keeps up to SC3_PPT_ONE_D on their way and works on the oldest.
 * A piece's result for each query head has a place of its own in the work area: f32[hd] weighted sum on the scale of its largest score, then that score and the sum of the weights. join() adds the pieces
 * up in the order of the positions, whoever made them. */
#define ONE_BLK(hd) (1024u / (hd))
INL uint32_t one_chunks(const struct sc3_ppt *o) { return ((o->pos + 32u) / 32u - o->first / 32u + ONE_BLK(o->hd) - 1u) / ONE_BLK(o->hd); }
INL float *one_place(const struct sc3_ppt *o, uint32_t c, uint32_t h) { return (float *)o->work + ((size_t)c * o->H + h) * (o->hd + 32u); }
/* two values of a query a step against 32 positions; n: tiles a block */
static __attribute__((noinline)) void one_scores(HVX_Vector *restrict s, const HVX_Vector *restrict k, const uint32_t *restrict q, uint32_t nb, uint32_t n) { SC3_LOOP_SHIFT
    uint32_t b = 0; for (; b + 2u <= nb; b += 2u) { HVX_Vector x = Q6_V_vzero(), y = x, z = x, w = x; const HVX_Vector *t = k + (size_t)b * n * 16u, *u = t + n * 16u; /* two blocks at a time: a sum waits for its last addition */
        for (uint32_t j = 0; j < 16u * n; j += 2u) { const HVX_Vector q0 = Q6_V_vsplat_R(q[j]), q1 = Q6_V_vsplat_R(q[j + 1u]); x = Q6_Vsf_vdmpyacc_VsfVhfVhf(x, t[j], q0); z = Q6_Vsf_vdmpyacc_VsfVhfVhf(z, u[j], q0); y = Q6_Vsf_vdmpyacc_VsfVhfVhf(y, t[j + 1u], q1); w = Q6_Vsf_vdmpyacc_VsfVhfVhf(w, u[j + 1u], q1); }
        s[b] = ADD(x, y); s[b + 1u] = ADD(z, w); }
    for (; b < nb; b++) { HVX_Vector x = Q6_V_vzero(), y = x; const HVX_Vector *t = k + (size_t)b * n * 16u;
        for (uint32_t j = 0; j < 16u * n; j += 2u) { x = Q6_Vsf_vdmpyacc_VsfVhfVhf(x, t[j], Q6_V_vsplat_R(q[j])); y = Q6_Vsf_vdmpyacc_VsfVhfVhf(y, t[j + 1u], Q6_V_vsplat_R(q[j + 1u])); }
        s[b] = ADD(x, y); }
}
/* scores of the positions lo to hi - 1 -> weights, as pairs of halves; the largest score and their sum */
static __attribute__((noinline)) void one_soft(HVX_Vector *s, uint32_t nb, int32_t lo, int32_t hi, float *top, float *sum) { SC3_LOOP_SHIFT
    static const int32_t iota[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    const HVX_Vector l = Q6_V_vsplat_R(lo - 1), h = Q6_V_vsplat_R(hi), none = fl(-1e30f), step = Q6_V_vsplat_R(32); HVX_Vector at = *(const HVX_Vector *)iota, m = none;
    for (uint32_t b = 0; b < nb; b++, at = Q6_Vw_vadd_VwVw(at, step)) m = Q6_Vsf_vfmax_VsfVsf(m, Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(at, l), Q6_Q_vcmp_gt_VwVw(h, at)), s[b], none));
    *top = vtop(m); const HVX_Vector t = fl(*top), k = fl(1.4426950409f); HVX_Vector a = Q6_V_vzero(); at = *(const HVX_Vector *)iota;
    for (uint32_t b = 0; b < nb; b++, at = Q6_Vw_vadd_VwVw(at, step)) {
        const HVX_Vector e = Q6_V_vand_QV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(at, l), Q6_Q_vcmp_gt_VwVw(h, at)), two_to_the(MUL(SUB(s[b], t), k))); a = ADD(a, e);
        const HVX_VectorPair p = Q6_W_vdeal_VVR(Q6_V_vzero(), e, -4); s[b] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p)); }
    *sum = vsum(a);
}
/* 32 values of the result: two positions a step */
static __attribute__((noinline)) void one_sums(HVX_Vector *restrict y, const HVX_Vector *restrict v, const uint32_t *restrict w, uint32_t nb, uint32_t n) { SC3_LOOP_SHIFT
    for (uint32_t i = 0; i < n; i += 2u) { HVX_Vector a = Q6_V_vzero(), c = a, d = a, e = a; /* n is even: heads of 64 values and more */
        for (uint32_t b = 0; b < nb; b++) { const HVX_Vector *t = v + ((size_t)b * n + i) * 16u, *u = t + 16; const uint32_t *p = w + b * 32u;
            for (uint32_t j = 0; j < 16u; j += 2u) { const HVX_Vector p0 = Q6_V_vsplat_R(p[j]), p1 = Q6_V_vsplat_R(p[j + 1u]); a = Q6_Vsf_vdmpyacc_VsfVhfVhf(a, t[j], p0); d = Q6_Vsf_vdmpyacc_VsfVhfVhf(d, u[j], p0); c = Q6_Vsf_vdmpyacc_VsfVhfVhf(c, t[j + 1u], p1); e = Q6_Vsf_vdmpyacc_VsfVhfVhf(e, u[j + 1u], p1); } }
        y[i] = ADD(a, c); y[i + 1u] = ADD(d, e); }
}
#define ONE_SLOT(o, tid, i) ((o)->vtcm + SC3_PPT_ONE_AT + ((size_t)(tid) * SC3_PPT_ONE_D + (i) % SC3_PPT_ONE_D) * SC3_PPT_ONE_B)
static int one_piece(struct sc3_ppt *o, uint32_t tid, uint32_t i, uint32_t slot) {
    const uint32_t cs = one_chunks(o), g = i / cs, c = i % cs, n = o->hd / 32u, B = ONE_BLK(o->hd), b0 = o->first / 32u + c * B, nb = le(B, (o->pos + 32u) / 32u - b0), each = o->H / o->G;
    const int32_t p = (int32_t)o->pos - (int32_t)(b0 * 32u), len = (int32_t)(nb * 32u), hi = p + 1 < len ? p + 1 : len; int32_t lo = o->window && p - (int32_t)o->window + 1 > 0 ? p - (int32_t)o->window + 1 : 0; if (lo > hi) lo = hi;
    const HVX_Vector *k = (const HVX_Vector *)ONE_SLOT(o, tid, slot), *v = (const HVX_Vector *)(ONE_SLOT(o, tid, slot) + SC3_PPT_ONE_B / 2u); HVX_Vector s[ONE_BLK(64u)]; /* on the stack, not in VTCM: one_sums reads the weights as scalars, and a scalar read from VTCM waits for every single number (1.8 ms a layer on the NPU) */
    for (uint32_t h = g * each; h < (g + 1u) * each; h++) { float *y = one_place(o, c, h), *m = y + o->hd; m[1] = 0.0f; if (lo == hi) continue; /* all before the window */
        one_scores(s, k, (const uint32_t *)(o->q + (size_t)h * o->hd), nb, n); one_soft(s, nb, lo, hi, m, m + 1); if (bad(m[1]) || !(m[1] > 0.0f)) return bad(m[1]) ? NOT_FINITE(5) : NOT_FINITE(6);
        one_sums((HVX_Vector *)y, v, (const uint32_t *)s, nb, n); }
    return 1;
}
/* blocks of piece i, and how many of them lie before the end of a ring; the rest are at its beginning */
INL uint32_t one_parts(const struct sc3_ppt *o, uint32_t i, uint32_t *b0, uint32_t *nb) { const uint32_t B = ONE_BLK(o->hd); *b0 = o->first / 32u + i % one_chunks(o) * B; *nb = le(B, (o->pos + 32u) / 32u - *b0); return o->wrap ? le(*nb, o->wrap / 32u - slot_of(o, *b0)) : *nb; }
/* a thread's pieces on their way. They are given out in this order: those that end before the token's own block, for all key/value heads, then the last one of each. early: only the first kind, the row is still to be stored */
static int one_fill(struct sc3_ppt *o, dma_ring *r, uint32_t tid, int early) {
    const uint32_t n = o->hd / 32u, cs = one_chunks(o), old = (cs - 1u) * o->G, all = cs * o->G; uint32_t b0, nb; uint32_t *in = &o->th[tid].in; const uint32_t *out = &o->th[tid].out;
    const uint32_t deep = le(SC3_PPT_ONE_D, (all + SC3_PPT_HVX - 1u) / SC3_PPT_HVX); /* few pieces: some for every thread */
    while (*in - *out < deep) {
        uint32_t q = atomic_load_explicit(&o->take.v, memory_order_relaxed); if (q >= (early ? old : all)) break; if (!atomic_compare_exchange_weak_explicit(&o->take.v, &q, q + 1u, memory_order_relaxed, memory_order_relaxed)) continue;
        if (landed(o, r, tid, o->th[tid].back[*in % SC3_PPT_ONE_D])) return -41; /* what went back to memory from this place */
        const uint32_t i = q < old ? q / (cs - 1u) * cs + q % (cs - 1u) : (q - old) * cs + cs - 1u;
        const uint32_t n1 = one_parts(o, i, &b0, &nb); uint8_t *d = ONE_SLOT(o, tid, *in);
        o->th[tid].piece[*in % SC3_PPT_ONE_D] = i; for (uint32_t k = 0; k < 2u; k++) { const uint32_t b = o->tile[k]; uint8_t *to = d + k * (SC3_PPT_ONE_B / 2u) + TILE - b; const uint8_t *from = k ? o->vc : o->kc; const uint64_t head = i / cs * plane_of(o, k), at = block_at(o, k, i / cs, b0); /* packed tiles to the ends of theirs */
            if (!gg_push2d(r, (dma_addr_t)(uintptr_t)to, (dma_addr_t)(uintptr_t)(from + at), b, b, TILE, n1 * n)) return -41; o->th[tid].sent++;
            if (n1 < nb) { if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(to + (size_t)n1 * n * TILE), (dma_addr_t)(uintptr_t)(from + head), b, b, TILE, (nb - n1) * n)) return -41; o->th[tid].sent++; } }
        o->th[tid].upto[*in % SC3_PPT_ONE_D] = ALL_SENT(o, tid); (*in)++;
    }
    return 0;
}
static int one_step(struct sc3_ppt *o, dma_ring *r, uint32_t tid) {
    const uint32_t *in = &o->th[tid].in; uint32_t *out = &o->th[tid].out; if (one_fill(o, r, tid, 0)) return -41;
    if (*in == *out) return 2;
    const uint32_t s = *out % SC3_PPT_ONE_D, i = o->th[tid].piece[s], cs = one_chunks(o), t0 = ticks(); if (landed(o, r, tid, o->th[tid].upto[s])) return -41; o->th[tid].wait += ticks() - t0;
    int rc = 1; uint32_t b0, nb; one_parts(o, i, &b0, &nb); uint8_t *d = ONE_SLOT(o, tid, s); if (o->own && !o->reads && i % cs == cs - 1u) { uint8_t *k = d + (size_t)(nb - 1u) * (o->hd / 32u) * TILE; /* the last block is the token's own */
        rc = own_store(o, r, tid, i / cs, k, k + SC3_PPT_ONE_B / 2u, 16u); if (!o->kind[0] || !o->kind[1]) o->th[tid].back[s] = ALL_SENT(o, tid); } /* packed tiles go back from elsewhere */
    if (rc > 0 && o->kinds) { open_tiles(d, nb * (o->hd / 32u), 16u, o->kind[0], 1); open_tiles(d + SC3_PPT_ONE_B / 2u, nb * (o->hd / 32u), 16u, o->kind[1], 0); }
    if (rc > 0) rc = one_piece(o, tid, i, *out); (*out)++; return rc;
}
/* head h: its pieces in the order of the positions, divided by the sum of all weights, times the gate */
static void one_join(struct sc3_ppt *o, uint32_t h) {
    const uint32_t cs = one_chunks(o), n = o->hd / 32u; HVX_Vector a[SC3_PPT_MAX_HD / 32u]; float best = 0.0f, all = 0.0f;
    for (uint32_t c = 0; c < cs; c++) { const float *y = one_place(o, c, h), *m = y + o->hd; const HVX_Vector *t = (const HVX_Vector *)y; if (!(m[1] > 0.0f)) continue; if (c + 1u < cs) l2f(one_place(o, c + 1u, h), 128u, 128u, n + 1u);
        if (!(all > 0.0f)) { best = m[0]; all = m[1]; for (uint32_t i = 0; i < n; i++) a[i] = t[i]; continue; }
        const int up = m[0] > best; const float e = small_exp(up ? best - m[0] : m[0] - best), f = up ? e : 1.0f, g = up ? 1.0f : e; all = all * f + m[1] * g; if (up) best = m[0];
        const HVX_Vector vf = fl(f), vg = fl(g); for (uint32_t i = 0; i < n; i++) a[i] = ADD(MUL(a[i], vf), MUL(t[i], vg)); }
    HVX_Vector *d = (HVX_Vector *)(o->q + (size_t)h * o->hd); const HVX_Vector f = fl((o->gate == SC3_PPT_GATE_HEAD ? o->gates[h] : 1.0f) / all); gated(o, d, a, f, 0u, h);
}
