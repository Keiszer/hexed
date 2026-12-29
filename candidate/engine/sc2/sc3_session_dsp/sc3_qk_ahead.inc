/* Part of sc3_quasar_kern.c (SC3_QWEN4_GDN_EARLY): one transfer queue across neighbouring steps. The queue is first in, first out,
 * so every step takes its own transfers out in the order they went in. */
int sc3_qk_next_push(const struct sc3_qk_next *x, dma_ring *r) {
    const uint32_t b = x->row_bytes * x->rows;
    for (uint32_t i = 0; i < x->n; i++)
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(x->dst + i * b), (dma_addr_t)(x->src + (uint64_t)i * b), x->row_bytes, x->row_bytes, x->row_bytes, x->rows))
            return drain(r, (r->push_idx - r->pop_idx) & r->idx_mask);
    return 0;
}
/* n strips; `pushed` are queued already, `mid` foreign transfers follow those. nx goes in behind the last strip. */
static int rows_ahead(const struct sc3_qk_job *j, dma_ring *r, uint8_t *slots, uint32_t slot, uint32_t depth, uint32_t bytes, uint32_t pushed, uint32_t mid,
                      uint64_t src, uint32_t n, const uint8_t *act, HVX_Vector *out, const struct sc3_qk_next *nx) {
    const uint32_t first = pushed;
    for (uint32_t i = 0; i < n; i++) {
        for (; pushed < n && pushed < i + depth; pushed++)
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(slots + (pushed % depth) * slot), (dma_addr_t)(src + (uint64_t)pushed * bytes), bytes))
                return drain(r, (r->push_idx - r->pop_idx) & r->idx_mask);
        if (nx && pushed == n) { const int rc = sc3_qk_next_push(nx, r); if (rc) return rc; nx = NULL; }
        if (i == first) for (; mid; mid--) if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        sc3_qk_strips(j->mode, slots + (i % depth) * slot, act, j->K, 1u, out + i);
    }
    for (; mid; mid--) if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
    return 0;
}
int sc3_qk_finish_next(const struct sc3_qk_job *j, dma_ring *r, uint32_t tid, const struct sc3_qk_next *nx) {
    const struct plan p = plan_of(j, tid);
    return rows_ahead(j, r, j->vtcm + tid * p.slot_t, p.slot, p.depth, p.bytes, queued(j, tid), 0u, p.src, p.n, j->vtcm + p.act_off, (HVX_Vector *)(j->out + p.first * 32u), nx);
}
uint32_t sc3_qk_ahead_depth(const struct sc3_qk_job *j, const struct sc3_qk_ahead *a) {
    const uint32_t tb = shipped(j->mode) ? 0u : sc3_qk_tile_bytes(j->mode), slot = (j->K / 32u * tb + 0x3FFFu) & ~0x3FFFu, d = slot ? a->slot_t / slot : 0u;
    return d > 8u ? 8u : d;
}
int sc3_qk_ahead_push(const struct sc3_qk_job *j, const struct sc3_qk_ahead *a, dma_ring *r, uint32_t tid) {
    const struct plan p = plan_of(j, tid); const uint32_t d = sc3_qk_ahead_depth(j, a);
    for (uint32_t i = 0; i < p.n && i < d; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(j->vtcm + tid * a->slot_t + i * p.slot), (dma_addr_t)(p.src + (uint64_t)i * p.bytes), p.bytes))
            return drain(r, (r->push_idx - r->pop_idx) & r->idx_mask);
    return 0;
}
int sc3_qk_ahead_stage(const struct sc3_qk_job *j, const struct sc3_qk_ahead *a, uint32_t tid) {
    const uint32_t nb = j->K / 256u;
    return sc3_qk_act(j->mode, j->x, j->vtcm + a->act_off, nb * tid / SC3_QK_NT, nb * (tid + 1u) / SC3_QK_NT);
}
int sc3_qk_ahead_finish(const struct sc3_qk_job *j, const struct sc3_qk_ahead *a, dma_ring *r, uint32_t tid, uint32_t mid) {
    const struct plan p = plan_of(j, tid); const uint32_t d = sc3_qk_ahead_depth(j, a);
    return rows_ahead(j, r, j->vtcm + tid * a->slot_t, p.slot, d, p.bytes, p.n < d ? p.n : d, mid, p.src, p.n, j->vtcm + a->act_off, (HVX_Vector *)(j->out + p.first * 32u), NULL);
}
#ifdef SC3_QK_RUN
int sc3_qk_fifo_to(struct sc3_qk_fifo *f, uint32_t seq) {
    for (; (int32_t)(f->out - seq) < 0; f->out++) if (gg_pop_timeout(f->r, DMA_US) <= 0) return -41;
    return 0;
}
#ifdef SC3_QWEN4_MOE_LEAN /* also for the keys and values of the attention */
#include "sc3_bf16_strip.h"
static __attribute__((noinline)) HVX_Vector bf16_strip(const uint8_t *strip, const uint8_t *act, uint32_t K) { return sc3_bf16_strip_fast(strip, act, K); }
#else
/* A 32-row BF16 strip, in the order of tiled_701_run. */
static __attribute__((noinline)) HVX_Vector bf16_strip(const uint8_t *strip, const uint8_t *act, uint32_t K) {
    HVX_Vector v = Q6_V_vzero(); const HVX_Vector *w = (const HVX_Vector *)strip, *a = (const HVX_Vector *)act;
    for (uint32_t t = 0; t < K / 32u; t++, w += 16, a += 32) {
        #pragma unroll
        for (int p = 0; p < 16; p++) {
            const HVX_VectorPair b = Q6_Ww_vunpack_Vh(w[p]);
            v = Q6_Vsf_vadd_VsfVsf(v, Q6_Vsf_vmpy_VsfVsf(Q6_Vw_vasl_VwR(Q6_V_lo_W(b), 16), a[2 * p]));
            v = Q6_Vsf_vadd_VsfVsf(v, Q6_Vsf_vmpy_VsfVsf(Q6_Vw_vasl_VwR(Q6_V_hi_W(b), 16), a[2 * p + 1]));
        }
    }
    return v;
}
#endif
static inline uint32_t run_step(uint32_t bytes) { return (bytes + 2047u) & ~2047u; }
uint32_t sc3_qk_run_slots(uint32_t mode, uint32_t K, uint32_t bytes) {
    const uint32_t step = run_step(K / 32u * sc3_qk_tile_bytes(mode));
    if (step == 0u || mode == 702u || (mode == 701u && K > 2048u)) return 0u;
    return bytes / step > 8u ? 8u : bytes / step;
}
#ifdef SC3_TWINS
static uint8_t cut_[SC3_QK_NT + 1u] = { 0, 1, 2, 3, 4, 5, 6, 7, 8 }; /* where each share begins, in parts of cut_[8] */
void sc3_qk_by_work(const uint8_t *thread) {
    for (uint32_t s = 0; s < SC3_QK_NT; s++) { uint32_t w = 1u; if (thread) { w = 2u; for (uint32_t o = 0; o < SC3_QK_NT; o++) if (o != s && thread[o] == thread[s]) w = 1u; } cut_[s + 1u] = (uint8_t)(cut_[s] + w); } }
#endif
void sc3_qk_run_init(struct sc3_qk_run *q, const struct sc3_qk_job *j, uint32_t tid, uint8_t *a, uint32_t a_bytes, uint8_t *b, uint32_t b_bytes, const uint8_t *act) {
    struct plan p = plan_of(j, tid); const uint32_t na = sc3_qk_run_slots(j->mode, j->K, a_bytes), nb = b ? sc3_qk_run_slots(j->mode, j->K, b_bytes) : 0u;
#ifdef SC3_TWINS
    if (j->cut) { const uint32_t S = (j->R + 31u) / 32u; p.first = S * cut_[tid] / cut_[SC3_QK_NT]; p.n = S * cut_[tid + 1u] / cut_[SC3_QK_NT] - p.first; p.src = j->w + (uint64_t)p.first * p.bytes; }
#endif
    *q = (struct sc3_qk_run){ .src = p.src, .a = a, .b = b, .act = act, .out = j->out + p.first * 32u, .mode = j->mode, .K = j->K, .bytes = p.bytes, .step = run_step(p.bytes),
                              .na = na, .nb = na + nb > 8u ? 8u - na : nb, .n = p.n, .cap = p.n };
}
#ifdef SC3_TWINS
void sc3_qk_run_part(struct sc3_qk_run *q, const struct sc3_qk_job *j, uint32_t first, uint32_t n) { q->src = j->w + (uint64_t)first * q->bytes; q->out = j->out + first * 32u; q->n = q->cap = n; }
#endif
int sc3_qk_run_push(struct sc3_qk_run *q, struct sc3_qk_fifo *f) {
    const uint32_t d = q->na + q->nb;
    for (; q->pushed < q->n && q->pushed < q->cap && q->pushed < q->done + d; q->pushed++) {
        const uint32_t s = q->pushed % d; uint8_t *dst = s < q->na ? q->a + s * q->step : q->b + (s - q->na) * q->step;
        if (!gg_push(f->r, (dma_addr_t)(uintptr_t)dst, (dma_addr_t)(q->src + (uint64_t)q->pushed * q->bytes), q->bytes)) return -41;
        q->at[s] = ++f->in;
    }
    return 0;
}
int sc3_qk_run_take(struct sc3_qk_run *q, struct sc3_qk_fifo *f) {
    if (q->done == q->pushed) return -41;
    const uint32_t s = q->done % (q->na + q->nb); const uint8_t *w = s < q->na ? q->a + s * q->step : q->b + (s - q->na) * q->step;
    const int rc = sc3_qk_fifo_to(f, q->at[s]); if (rc) return rc;
    HVX_Vector *o = (HVX_Vector *)q->out + q->done;
    if (q->mode == 701u) *o = bf16_strip(w, q->act, q->K); else sc3_qk_strips(q->mode, w, q->act, q->K, 1u, o);
    q->done++; return 0;
}
#endif
