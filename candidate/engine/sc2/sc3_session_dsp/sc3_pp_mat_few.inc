/* See sc3_pp_mat_few.h. Included at the end of sc3_pp_mat.c, whose shares it uses. */
/* the place of pair p, and how many pairs must be multiplied before it is free */
static inline uint32_t few_place(const struct sc3_pxf *o, uint32_t p) { return ((p < o->ns ? p : (p - o->ns) % o->nf) + o->rot) % o->ns; }
static inline uint32_t few_free(const struct sc3_pxf *o, uint32_t p) { return p < o->ns ? 0u : p < o->ns + o->nf ? p - o->ns + 1u : p - o->nf + 1u; }
#ifndef SC3_PPX_CTL /* sim-test/ppfew has these without data */
INL uint32_t few_up(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }
/* the transfer that is next to land is there. A look must be followed by dmpoll while it is not: transfers can pause until then */
#ifndef SC3_PXF_LANDED
#define SC3_PXF_LANDED(r) (((volatile dma_descriptor_2d *)&(r)->desc[(r)->pop_idx])->done)
#endif
INL int few_there(dma_ring *r) { if (SC3_PXF_LANDED(r)) return 1; gg_dmpoll(); return 0; }
#ifndef SC3_PXF_POP /* reading the timer in every round slows all transfers by a tenth */
static int few_pop(dma_ring *r) { uint64_t t0 = 0; uint32_t n = 0;
    if (r->push_idx == r->pop_idx) return -41;
    while (!SC3_PXF_LANDED(r)) { gg_dmpoll(); SC3_YIELD(); if ((++n & 1023u) == 0u) { const uint64_t t = qurt_timer_get_ticks(); if (!t0) t0 = t; else if (QURT_TIMER_TIMETICK_TO_US(t - t0) > 2000000ull) return -41; } }
    r->pop_idx = (r->pop_idx + 1u) & r->idx_mask; return 0; }
#else
static int few_pop(dma_ring *r) { return SC3_PXF_POP(r); }
#endif
static int few_push_strip(const struct sc3_pxf *o, dma_ring *r, uint32_t tid, uint32_t k, uint32_t s) { /* as load_chunk: rows of four tiles */
    if (o->top && o->top_have) Q6_dcfetch_A(o->top + s * 128u);
    const uint32_t row = 4u * o->m->tb; return gg_push2d(r, (dma_addr_t)(uintptr_t)(o->m->vtcm + o->o_raw + (tid * SC3_PXF_NRAW + k) * o->rb), (dma_addr_t)(o->m->w + (uint64_t)s * o->sb), row, row, row, o->sb / row) ? 0 : -41; }
static int few_push_side(const struct sc3_pxf *o, dma_ring *r, uint32_t tid) { const uint32_t n = o->side_b / SC3_PXF_T; return gg_push2d(r, (dma_addr_t)(uintptr_t)(o->side_v + tid * n), (dma_addr_t)(o->side_w + tid * n), 2048u, 2048u, 2048u, n / 2048u) ? 0 : -41; }
/* strip s from buffer k of the thread to its half of its pair's place */
static void few_unpack(const struct sc3_pxf *o, uint32_t tid, uint32_t k, uint32_t s) {
    const struct sc3_ppx *m = o->m; const uint32_t h = s & 1u; float sc[32] __attribute__((aligned(128))); int32_t su[32] __attribute__((aligned(128)));
    if (o->q == 1u) { sc3_qk_tiles_f16(m->mode, m->vtcm + o->o_raw + (tid * SC3_PXF_NRAW + k) * o->rb, m->K, NULL, 0u, m->K / 256u, m->vtcm + o->o_pair + few_place(o, s) * o->pb); return; }
    if (o->top) sc3_qk_bytes_kept(m->mode, m->vtcm + o->o_raw + (tid * SC3_PXF_NRAW + k) * o->rb - h * o->sb, m->K, m->ord, h, m->vtcm + o->o_pair + few_place(o, s / 2u) * o->pb, (float *)((uintptr_t)sc - h * 128u), (int32_t *)((uintptr_t)su - h * 128u), o->top + s * 128u, o->top_have);
    else sc3_qk_bytes_few(m->mode, m->vtcm + o->o_raw + (tid * SC3_PXF_NRAW + k) * o->rb - h * o->sb, m->K, m->ord, h, m->vtcm + o->o_pair + few_place(o, s / 2u) * o->pb, (float *)((uintptr_t)sc - h * 128u), (int32_t *)((uintptr_t)su - h * 128u));
    int_bank(m->vtcm + o->o_bank + s * 256u, (HVX_Vector *)(m->vtcm + o->o_scl) + s, su, sc, int_e(m->K), 1.0f);
}
/* m->dma = 0: asks for the inputs of tokens 2 q and 2 q + 1, which the cache or the memory has */
static void few_near_in(const struct sc3_ppx *m, uint32_t q) { for (uint32_t i = 2u * q; i < le(m->M, 2u * q + 2u); i++) l2f(m->x + (size_t)i * m->xs, 128u, 128u, m->K / 64u); }
/* half precision: what hmx_mul reads behind the weights, as decode_share leaves it */
static void few_ones(const struct sc3_pxf *o) { HVX_Vector *v = (HVX_Vector *)(o->m->vtcm + o->o_bank); v[0] = Q6_V_vsplat_R(0x3C00); v[1] = Q6_V_vzero(); }
/* n pairs from p on, whose places follow each other */
static void few_mul(const struct sc3_pxf *o, uint32_t p, uint32_t n) { const struct sc3_ppx *m = o->m;
    if (o->q == 1u) { hmx_mul(m->vtcm + o->o_out + p * TILE, m->vtcm, m->vtcm + o->o_pair + few_place(o, p) * o->pb, m->vtcm + o->o_bank, 1u, n, m->K / 32u); return; }
    hmx_int(m->vtcm + o->o_out + 2u * p * TILE, m->vtcm, m->vtcm + o->o_pair + few_place(o, p) * o->pb, m->vtcm + o->o_bank + 2u * p * 256u, 1u, 2u * n, m->K / 32u); }
/* the results of a unit to m->y, as out_share */
static void few_store(const struct sc3_pxf *o, uint32_t u) {
    const struct sc3_ppx *m = o->m; const uint32_t n = m->M, s1 = o->q * le(o->np, (u + 1u) * o->ps);
    if (o->q == 1u) { for (uint32_t s = u * o->ps; s < s1; s += 2u) { const HVX_Vector *t = (const HVX_Vector *)(m->vtcm + o->o_out + s * TILE); HVX_Vector *y = (HVX_Vector *)(m->y + s * 32u);
            for (uint32_t r = 0; r < n; r += 2u, t++, y += m->ys / 32u) { const HVX_VectorPair w = Q6_W_vdeal_VVR(t[16], t[0], -2); y[0] = Q6_V_lo_W(w); if (r + 1u < n) y[m->ys / 64u] = Q6_V_hi_W(w); } }
        return; }
    for (uint32_t s = 2u * u * o->ps; s < s1; s += 2u) { const HVX_Vector sd = two_strips((const HVX_Vector *)(m->vtcm + o->o_scl) + s), *t = (const HVX_Vector *)(m->vtcm + o->o_out + s * TILE); HVX_Vector *y = (HVX_Vector *)(m->y + s * 32u);
        for (uint32_t r = 0; r < n; r += 2u, t++, y += m->ys / 32u) { const HVX_VectorPair w = Q6_W_vdeal_VVR(t[16], t[0], -2); y[0] = real(Q6_V_lo_W(w), both(sd, Q6_Vh_vsplat_R(m->kf[0][r]))); if (r + 1u < n) y[m->ys / 64u] = real(Q6_V_hi_W(w), both(sd, Q6_Vh_vsplat_R(m->kf[0][r + 1u]))); } }
}
/* what this thread wrote, vectors included, is there for whoever reads the counter */
INL void few_add(atomic_uint *c) { asm volatile("syncht" ::: "memory"); atomic_fetch_add_explicit(c, 1u, memory_order_release); }
INL void few_put(atomic_uint *c, uint32_t v) { asm volatile("syncht" ::: "memory"); atomic_store_explicit(c, v, memory_order_release); }
#endif
int sc3_pxf_reset(struct sc3_pxf *o, struct sc3_ppx *m, uint32_t room) {
    return !m->ints || m->K < 2048u || m->R % 256u || m->K / 32u * m->tb % 128u ? -77 : sc3_pxf_reset_any(o, m, room);
}
int sc3_pxf_reset_any(struct sc3_pxf *o, struct sc3_ppx *m, uint32_t room) {
    const uint32_t q = m->ints ? 2u : 1u, np = m->R / (32u * q); if (SC3_PPX_HVX != SC3_PXF_T - 1u /* five shares (sc3_pp_vec.h): no thread has the number that multiplies here */ || m->M > SC3_PXF_M || m->K < 1024u || m->R % 64u || np > SC3_PXF_PAIRS) return -77;
    memset(o, 0, offsetof(struct sc3_pxf, ready) + np * sizeof o->ready[0]); o->m = m; o->q = q; o->na = m->ints ? (m->M + 1u) / 2u : SC3_PPX_HVX; /* act_rows clears the rest of the tile, too */
    o->np = np; o->sb = m->K / 32u * m->tb; o->rb = (o->sb + 127u) & ~127u; o->pb = m->K * 64u;
    o->o_out = m->K * 64u; o->o_bank = o->o_out + m->R * 64u; o->o_scl = o->o_bank + m->R * 8u; o->o_near = o->o_scl + m->R * 4u; o->o_pair = few_up(o->o_near + SC3_PXF_NEAR, 65536u);
    const uint32_t raw = SC3_PXF_T * SC3_PXF_NRAW * o->rb; if (room < o->o_pair + raw) return -77;
    o->ns = le(le(o->np, SC3_PXF_SLOTS), (room - raw - o->o_pair) / o->pb); if (o->ns < le(o->np, SC3_PXF_LEAST)) return -77;
    o->o_raw = o->o_pair + o->ns * o->pb; o->nf = o->ns; o->ps = 8u / q; o->nu = (o->np + o->ps - 1u) / o->ps; return 0;
}
int sc3_pxf_gap(struct sc3_pxf *o, uint32_t from, uint32_t to) {
    const uint32_t ns = le(o->ns, o->np * 5u / 8u); /* with a place for every pair these would be the last ones to be free */
    if (from < o->o_pair || to > o->o_raw || from >= to) return 0;
    const uint32_t lo = le(ns, (from - o->o_pair) / o->pb), hi = le(ns, (to - o->o_pair + o->pb - 1u) / o->pb); if (ns < hi - lo + SC3_PXF_LEAST) return 0;
    o->ns = ns; o->nf = ns - (hi - lo); o->rot = hi % ns; return 1;
}
#ifdef SC3_PP_PROF
INL uint64_t few_now(void) { uint64_t t; asm volatile("%0 = c31:30" : "=r"(t)); return t; }
#endif
#ifndef GETF
#define GETF(c) atomic_load_explicit(c, memory_order_acquire)
#endif
/* one of n, or n: none is left */
INL uint32_t few_next(atomic_uint *c, uint32_t n) { return atomic_load_explicit(c, memory_order_relaxed) >= n ? n : le(n, atomic_fetch_add_explicit(c, 1u, memory_order_relaxed)); }
/* a thread's transfers finish in the order it asked for them */
static int few_to(struct sc3_pxf *o, dma_ring *r, uint32_t tid, uint32_t k) {
#ifdef SC3_PP_PROF
    const uint64_t t0 = few_now();
#endif
    while (o->th[tid].popped < k) { if (few_pop(r)) return -41; if (++o->th[tid].popped == o->th[tid].side) few_add(&o->loaded); }
#ifdef SC3_PP_PROF
    if (o->pf && tid < SC3_PXF_T - 1u) { /* all of thread 7 counts as the matrix unit's */ const uint64_t d = few_now() - t0; o->pf[tid][o->pw] += d; o->pf[tid][o->pd] -= d; }
#endif
    return 0;
}
static int few_ask(struct sc3_pxf *o, dma_ring *r, uint32_t tid) { /* the next strip */
    const uint32_t s = few_next(&o->strip, o->q * o->np), k = o->th[tid].nload % SC3_PXF_NRAW; if (s == o->q * o->np) return 0;
    if (few_push_strip(o, r, tid, k, s)) return -41;
    o->th[tid].strip[k] = s; o->th[tid].wq[k] = ++o->th[tid].pushed; o->th[tid].nload++; return 0;
}
/* the next unit of results that is multiplied: 1 done, 0 there is none now */
__attribute__((aligned(128))) /* its long loops then end in good places anywhere: sim-test/loop-starts.py */
static int few_unit(struct sc3_pxf *o, uint32_t tid) {
    uint32_t u = atomic_load_explicit(&o->unit, memory_order_relaxed);
    do if (u >= o->nu || GETF(&o->mul) < le(o->np, (u + 1u) * o->ps)) return 0; while (!atomic_compare_exchange_weak_explicit(&o->unit, &u, u + 1u, memory_order_relaxed, memory_order_relaxed));
    if (u < o->ntake) o->take(o, u, tid); else few_store(o, u);
    return 1;
}
static int few_hmx(struct sc3_pxf *o) {
    const uint32_t p = atomic_load_explicit(&o->mul, memory_order_relaxed); uint32_t n = 0; if (p == o->np || GETF(&o->acts) < o->na) return 0;
    while (n < 4u && p + n < o->np && (!n || few_place(o, p + n) == few_place(o, p) + n) && GETF(&o->ready[p + n]) == o->q) n++;
    if (!n) return 0;
    few_mul(o, p, n); few_put(&o->mul, p + n); return 1;
}
/* A step of a thread. what: 0 inputs, 1 unpacking and the other work, 2 results; for timing */
static int few_step(struct sc3_pxf *o, dma_ring *r, uint32_t tid, uint32_t *what) {
    const uint32_t unit = tid == SC3_PXF_T - 1u, pairs = (o->m->M + 1u) / 2u; uint32_t k; int rc;
    if (o->th[tid].begun == 1u) { *what = 0u; o->th[tid].begun = 2u; /* before the product of thread 7: these are few and all products wait for them */
        if (tid >= o->na) return 1;
        if ((rc = few_to(o, r, tid, o->th[tid].in)) || (rc = act_share(o->m, 0u, tid)) < 0) return rc;
        if (!tid && o->q == 1u) few_ones(o);
        few_add(&o->acts); return 1; }
    if (!o->th[tid].begun) { *what = 0u; o->th[tid].begun = 1u;
        if (tid < pairs && !o->m->dma) few_near_in(o->m, tid);
        else if (tid < pairs) { if ((rc = load_pair(o->m, r, 0u, tid)) < 0) return rc; o->th[tid].in = o->th[tid].pushed += (uint32_t)rc; }
        if (!o->th[tid].nload && (rc = few_ask(o, r, tid))) return rc; /* it has some already: sc3_ppl.early */
        if (o->nside) { if (few_push_side(o, r, tid)) return -41; o->th[tid].side = ++o->th[tid].pushed; }
        if ((k = few_next(&o->part, o->nahead)) < o->nahead) o->ahead(o, k);
        while (o->th[tid].nload < SC3_PXF_NRAW && atomic_load_explicit(&o->strip, memory_order_relaxed) < o->q * o->np) if ((rc = few_ask(o, r, tid))) return rc;
        return 1; }
    if (unit && few_hmx(o)) return 1;
    *what = 1u;
    if (o->after && !o->th[tid].sent && atomic_load_explicit(&o->strip, memory_order_relaxed) >= o->q * o->np && GETF(&o->mul) >= o->ns) { o->th[tid].sent = 1u; if ((rc = o->after(o, r, tid)) < 0) return rc; }
    const uint32_t left = o->th[tid].nload - o->th[tid].ndec;
    if (o->nside && (o->th[tid].nside < o->th[tid].ndec || !left)) { if (!left && (rc = few_to(o, r, tid, o->th[tid].pushed))) return rc;
        if (GETF(&o->loaded) == SC3_PXF_T && (k = few_next(&o->side_n, o->nside)) < o->nside) { o->side(o, k, tid); o->th[tid].nside++; return 1; } }
    if (left) { const uint32_t b = o->th[tid].ndec % SC3_PXF_NRAW, s = o->th[tid].strip[b];
        const int place = GETF(&o->mul) >= few_free(o, s / o->q); /* the pair before in this place is multiplied */
        while (place && o->th[tid].popped < o->th[tid].wq[b] && few_there(r)) if ((rc = few_to(o, r, tid, o->th[tid].popped + 1u))) return rc;
        if (!place || o->th[tid].popped < o->th[tid].wq[b]) { *what = 2u; if (few_unit(o, tid)) return 1; *what = 1u; if (!place || unit) return 0; } /* thread 7 must not wait: the others need its products */
        if ((rc = few_to(o, r, tid, o->th[tid].wq[b]))) return rc;
        few_unpack(o, tid, b, s); few_add(&o->ready[s / o->q]); o->th[tid].ndec++;
        if ((k = few_next(&o->part, o->nahead)) < o->nahead) o->ahead(o, k);
        return (rc = few_ask(o, r, tid)) ? rc : 1; }
    *what = 2u; if (few_unit(o, tid)) return 1;
    if (o->after && !o->th[tid].sent) return 0;
    return atomic_load_explicit(&o->unit, memory_order_relaxed) < o->nu || (o->nside && atomic_load_explicit(&o->side_n, memory_order_relaxed) < o->nside) ? 0 : 2;
}
int sc3_pxf_poll(struct sc3_pxf *o, dma_ring *r, uint32_t tid) {
    uint32_t w = 0; const int rc = few_step(o, r, tid, &w); o->m->th[tid].seq = rc == 1 ? w + 1u : w; return rc; /* seq: as sc3_ppx_poll leaves it, for the times */
}
