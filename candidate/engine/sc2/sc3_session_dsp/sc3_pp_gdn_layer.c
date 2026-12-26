/* See sc3_pp_gdn_layer.h. */
#include <string.h>
#ifdef SC3_PPL_CTL
#include "ctl_parts.h" /* sim-test/ppgdn: the order of the phases, without the data */
#endif
#include "sc3_pp_gdn_layer.h"
static int matrix(struct sc3_ppl *o, const __fp16 *x, uint32_t K, __fp16 *y, uint32_t R, uint64_t w, uint32_t mode, uint32_t check) {
    struct sc3_ppx *m = &o->u.mat; m->vtcm = o->vtcm; m->M = o->M; m->K = m->xs = K; m->R = m->ys = R; m->mode = mode; m->check = check; m->w = w; m->x = x; m->y = y; return sc3_ppx_reset(m, o->vtcm_size);
}
/* one thread, while the others wait: what phase p needs */
static int prepare(struct sc3_ppl *o, uint32_t p) {
    switch (p) {
    case SC3_PPL_IN: { const int rc = matrix(o, o->x, 2048u, o->qkvz, 12288u, o->in_w, o->in_mode, 1u); struct sc3_ppx *m = &o->u.mat;
        if (rc || m->nc < 3u) return -77;
        m->dma = 1u; m->w2 = o->vtcm + SC3_PPL_BW; m->out2 = o->vtcm + SC3_PPL_BO; m->y2 = o->bav; m->ys2 = 64u; sc3_ppx_long(m);
#ifdef SC3_PP_INT
        m->bank2 = o->vtcm + SC3_PPL_BB; m->scale2 = m->bank2 + 1024u; m->w3 = o->vtcm + SC3_PPX_FREE(1u); m->out3 = o->vtcm + SC3_PPX_FREE(2u);
#endif
        o->inl = m->nt == 4u; o->last = m->np & 1u; if (o->inl) { m->out = sc3_ppl_conv_out; m->nout = 64u; m->arg = o; } return 0; }
    case SC3_PPL_OUT: { const int rc = matrix(o, o->gated, 4096u, o->y, 2048u, o->out_w, o->out_mode, 0u); if (rc) return rc; o->u.mat.dma = 1u; sc3_ppx_long(&o->u.mat); return 0; } /* the state step stored them by DMA */
    case SC3_PPL_STATE: { struct sc3_ppg *s = &o->u.st; s->vtcm = o->vtcm; s->M = o->M; s->heads = 32u; s->state = o->state; s->q = o->qkvz; s->k = o->qkvz + 2048u; s->v = o->qkvz + 4096u; s->z = o->qkvz + 8192u; s->qs = 12288u; s->near = o->near;
        s->beta = o->beta; s->d = o->d; s->norm = o->norm; s->eps = o->eps; s->out = o->gated; s->os = 4096u;
#ifdef SC3_PP_PROF
        s->pf = o->pf;
#endif
        return sc3_ppg_reset(s, o->vtcm_size); }
    default: return 0; }
}
int sc3_ppl_reset(struct sc3_ppl *o) {
    if (!o->M || o->M > 8192u || o->vtcm_size < SC3_PPL_END || ((uintptr_t)o->x | (uintptr_t)o->y | (uintptr_t)o->work | (uintptr_t)o->ring | (uintptr_t)o->state | (uintptr_t)o->conv | (uintptr_t)o->norm | (uintptr_t)o->ba) & 127u) return -77;
    uint8_t *w = o->work; const size_t M = o->M, C = (M + 31u) & ~(size_t)31u;
    o->qkvz = (__fp16 *)w; w += M * 24576u; o->bav = (__fp16 *)w; w += M * 128u; o->beta = (float *)w; w += C * 128u; o->d = (float *)w; w += C * 128u; o->near = w; w += 7u * SC3_PPG_NEAR_B; o->gated = (__fp16 *)w;
    /* what a later phase would refuse is refused now, before history and state change */
    if (prepare(o, SC3_PPL_IN) || prepare(o, SC3_PPL_STATE) || prepare(o, SC3_PPL_OUT)) return -77;
    atomic_store(&o->err, 0); atomic_store(&o->phase, 0u); atomic_store(&o->here, 0u); memset(o->th, 0, sizeof o->th); return 0;
}
void sc3_ppl_fail(struct sc3_ppl *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
int sc3_ppl_poll(struct sc3_ppl *o, dma_ring *r, uint32_t tid) {
    int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    uint32_t *p = &o->th[tid].phase, *there = &o->th[tid].there; const uint32_t now = atomic_load_explicit(&o->phase, memory_order_acquire);
    if (*there) { if (now == *p) return 0; *p = now; *there = 0u; } /* waiting for the others */
    if (*p == SC3_PPL_N) return 2;
    switch (*p) {
    case SC3_PPL_TILES: rc = tid < SC3_PPL_HVX ? sc3_ppl_tiles(o, tid) : 0; if (!rc) rc = 2; break;
    case SC3_PPL_CONV: if (tid < SC3_PPL_HVX) { SC3_PPG_PART(o->pf, tid, SC3_PPG_D_CONV, if (o->inl) sc3_ppl_conv_end(o, tid); else sc3_ppl_conv(o, tid)); SC3_PPG_PART(o->pf, tid, SC3_PPG_D_COEF, sc3_ppl_coef(o, tid)); } rc = 2; break;
    case SC3_PPL_STATE: rc = sc3_ppg_poll(&o->u.st, r, tid); break;
    default: rc = sc3_ppx_poll(&o->u.mat, r, tid); }
    if (rc < 0) { sc3_ppl_fail(o, rc); return rc; }
    if (rc != 2) return rc;
    *there = 1u;
    if (atomic_fetch_add_explicit(&o->here, 1u, memory_order_acq_rel) == SC3_PPL_HVX) {
        if (now + 1u == SC3_PPL_STATE) sc3_ppl_flush(); /* its rows move by DMA; the others only wait here */
        if ((rc = prepare(o, now + 1u))) { sc3_ppl_fail(o, rc); return rc; }
        atomic_store_explicit(&o->here, 0u, memory_order_relaxed); atomic_store_explicit(&o->phase, now + 1u, memory_order_release);
    }
    return 1;
}
