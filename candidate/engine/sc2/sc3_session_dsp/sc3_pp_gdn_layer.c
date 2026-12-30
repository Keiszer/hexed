/* See sc3_pp_gdn_layer.h. */
#include <string.h>
#ifdef SC3_PPL_CTL
#include "ctl_parts.h" /* sim-test/ppgdn: the order of the phases, without the data */
#endif
#include "sc3_pp_gdn_layer.h"
static int matrix(struct sc3_ppl *o, const __fp16 *x, uint32_t K, __fp16 *y, uint32_t R, uint64_t w, uint32_t mode, uint32_t check) {
    struct sc3_ppx *m = &o->u.mat; m->vtcm = o->vtcm; m->M = o->M; m->K = m->xs = K; m->R = m->ys = R; m->mode = mode; m->check = check; m->w = w; m->x = x; m->y = y; return sc3_ppx_reset(m, o->vtcm_size);
}
#ifdef SC3_PXF
/* sc3_pxf.after: the thread's units of the next mix */
static int next_load(const struct sc3_pxf *f, void *ring, uint32_t tid) {
    const struct sc3_ppl *o = f->arg; dma_ring *r = ring; const uint32_t row = SC3_PPL_NEXT_B / 4u;
    for (uint32_t u = tid; tid < SC3_PPL_HVX && u < SC3_PPL_NEXT_U; u += SC3_PPL_HVX) if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vtcm + SC3_PPL_NEXT_AT + u * SC3_PPL_NEXT_B), (dma_addr_t)(o->carry + (uint64_t)u * SC3_PPL_NEXT_B), row, row, row, 4u)) return -41;
    return 0;
}
/* after matrix(): a few tokens go through sc3_pp_mat_few.h, if the matrix's format allows it. The input matrix does so together with beta and alpha, as sc3_ppl_ba_few has them */
static uint32_t few(struct sc3_ppl *o, uint32_t p) {
    const uint32_t in = p == SC3_PPL_IN; struct sc3_pxf *f = &o->few;
    if (o->M > SC3_PPG_FEW || !FEW_ON(SC3_FEW_MATRIX) || (in && !FEW_ON(SC3_FEW_BA)) || sc3_pxf_reset(f, &o->u.mat, in ? SC3_PPL_CV : SC3_PPG_SCL)) return 0u;
    f->arg = o;
    if (in) { f->nu = 96u; f->ps = 2u; f->ntake = 64u; f->take = sc3_ppl_conv_few; f->nahead = SC3_PPL_AHEAD; f->ahead = sc3_ppl_conv_ahead;
        f->nside = 2u * o->M; f->side = sc3_ppl_ba_side; f->side_w = (uint64_t)(uintptr_t)o->ba; f->side_v = o->vtcm + SC3_PPL_BW; f->side_b = 262144u; f->top = o->in_top; f->top_have = o->in_top_have; }
    else if ((o->carry_on = o->carry && sc3_pxf_gap(f, SC3_PPL_NEXT_AT, SC3_PPL_NEXT_AT + SC3_PPL_NEXT_U * SC3_PPL_NEXT_B))) f->after = next_load;
#ifdef SC3_PP_PROF
    f->pf = o->pf; f->pw = in ? SC3_PPL_D_WIN : SC3_PPL_D_WOUT; f->pd = (in ? SC3_PPL_D_INW : SC3_PPL_D_OUTW) + 1u; /* waiting for transfers: as "before activations", which does not wait here */
#endif
    return 1u;
}
/* sc3_ppg.load: one more strip of the output matrix into the thread's next buffer */
static int early_load(void *arg, dma_ring *r, uint32_t tid) {
    struct sc3_ppl *o = arg; const uint32_t k = o->early.th[tid].n, sb = o->early.sb, row = o->early.row; if (k == SC3_PXF_NRAW) return 0;
    const uint32_t s = atomic_fetch_add_explicit(&o->early.strip, 1u, memory_order_relaxed); /* at most 24 of 64 */
    if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vtcm + o->early.raw + (tid * SC3_PXF_NRAW + k) * sb), (dma_addr_t)(o->out_w + (uint64_t)s * sb), row, row, row, sb / row)) return -41;
    o->early.th[tid].strip[k] = s; o->early.th[tid].n = k + 1u; return 1;
}
/* after the reset for OUT: will its first strips come early? */
static void early_set(struct sc3_ppl *o) {
    const struct sc3_pxf *f = &o->few; memset(&o->early, 0, sizeof o->early);
    o->early.on = o->few_out && o->next && SC3_PPG_SMALL(o->M) && FEW_ON(SC3_FEW_OUT_EARLY) && f->o_raw >= SC3_PPG_TIGHT_B && 2u * f->np >= SC3_PXF_T * SC3_PXF_NRAW;
    o->early.raw = f->o_raw; o->early.sb = f->sb; o->early.row = 4u * o->u.mat.tb;
}
/* OUT begins with what the state step asked for: thread 7's strips may still be on their way, the others have waited for theirs */
static void early_take(struct sc3_ppl *o) {
    struct sc3_pxf *f = &o->few;
    for (uint32_t t = 0; t < SC3_PXF_T; t++) { const uint32_t n = o->early.th[t].n; f->th[t].nload = f->th[t].pushed = n; f->th[t].popped = t == SC3_PPL_HVX ? 0u : n; for (uint32_t k = 0; k < n; k++) { f->th[t].strip[k] = o->early.th[t].strip[k]; f->th[t].wq[k] = k + 1u; } }
    atomic_store_explicit(&f->strip, atomic_load_explicit(&o->early.strip, memory_order_relaxed), memory_order_relaxed);
}
#endif
/* one thread, while the others wait: what phase p needs */
static int prepare(struct sc3_ppl *o, uint32_t p) {
    switch (p) {
    case SC3_PPL_IN: { const int rc = matrix(o, o->x, 2048u, o->qkvz, 12288u, o->in_w, o->in_mode, 1u); struct sc3_ppx *m = &o->u.mat;
        if (rc || m->nc < 3u) return -77;
        m->dma = 1u; m->w2 = o->vtcm + SC3_PPL_BW; m->out2 = o->vtcm + SC3_PPL_BO; m->y2 = o->bav; m->ys2 = 64u; sc3_ppx_long(m);
#ifdef SC3_PP_INT
        m->bank2 = o->vtcm + SC3_PPL_BB; m->scale2 = m->bank2 + 1024u; m->w3 = o->vtcm + SC3_PPX_FREE(1u); m->out3 = o->vtcm + SC3_PPX_FREE(2u);
#endif
#ifdef SC3_PP_SMALL
        if (o->M <= SC3_PPG_FEW && FEW_ON(SC3_FEW_BA)) { m->w2 = NULL; m->w3 = NULL; } /* done in TILES */
#endif
        
#ifdef SC3_PXF
        if ((o->few_in = few(o, SC3_PPL_IN))) { o->inl = 0u; return 0; }
#endif
        o->inl = m->nt == 4u; o->last = m->np & 1u; if (o->inl) { m->out = sc3_ppl_conv_out; m->nout = 64u; m->arg = o; } return 0; }
    case SC3_PPL_OUT: { const int rc = matrix(o, o->gated, 4096u, o->y, 2048u, o->out_w, o->out_mode, 0u); if (rc) return rc; o->u.mat.xs = o->gs; o->u.mat.dma = 1u; sc3_ppx_long(&o->u.mat);
#ifdef SC3_PXF
        o->few_out = few(o, SC3_PPL_OUT); if (o->early.on) early_take(o);
#endif
        return 0; } /* the state step stored them by DMA */
    case SC3_PPL_STATE: { struct sc3_ppg *s = &o->u.st; s->vtcm = o->vtcm; s->M = o->M; s->heads = 32u; s->state = o->state; s->q = o->qkvz; s->k = o->qkvz + 2048u; s->v = o->qkvz + 4096u; s->z = o->qkvz + 8192u; s->qs = 12288u; s->near = o->near;
        s->beta = o->beta; s->d = o->d; s->norm = o->norm; s->eps = o->eps; s->out = o->gated; s->os = o->gs;
#ifdef SC3_STEPS_MULTI
        s->own = 0u; s->every = 0u; s->n_past = 0u; s->hold = 0u; /* the matrix before it has left something there: every field without a value here needs one */
#endif
#ifdef SC3_PP_PROF
        s->pf = o->pf;
#endif
#ifdef SC3_PP_SMALL
        s->past = o->past; s->next = o->next; s->load = NULL; s->arg = o;
#endif
#ifdef SC3_PXF
        if (o->early.on) s->load = early_load;
#endif
        return o->dry ? sc3_ppg_check(s, o->vtcm_size) : sc3_ppg_reset(s, o->vtcm_size); }
    default: return 0; }
}
#ifdef SC3_PXF
#define HAS_HISTORY(o) ((o)->few_in)
#else
#define HAS_HISTORY(o) 0
#endif
int sc3_ppl_reset(struct sc3_ppl *o) {
    if (!o->M || o->M > 16384u || o->vtcm_size < SC3_PPL_END || ((uintptr_t)o->x | (uintptr_t)o->y | (uintptr_t)o->work | (uintptr_t)o->ring | (uintptr_t)o->state | (uintptr_t)o->conv | (uintptr_t)o->norm | (uintptr_t)o->ba) & 127u) return -77;
    uint8_t *w = o->work; const size_t M = o->M, C = (M + 31u) & ~(size_t)31u;
    o->qkvz = (__fp16 *)w; w += M * 24576u; o->bav = (__fp16 *)w; w += M * 128u; o->beta = (float *)w; w += C * 128u; o->d = (float *)w; w += C * 128u; o->near = w; w += 7u * SC3_PPG_NEAR_B; o->gated = (__fp16 *)w; o->gs = 4096u; if (o->lean && !SC3_PPG_SMALL(o->M)) { o->gated = o->qkvz + 8192u; o->gs = 12288u; }
    /* what a later phase would refuse is refused now, before history and state change */
#ifdef SC3_PXF
    o->early.on = 0u;
#endif
#ifdef SC3_PP_SMALL
    o->dry = FEW_ASKED(SC3_FEW_QUICK) != 0u; /* the state step's 25 KB are cleared when its turn comes */
#endif
    if (prepare(o, SC3_PPL_IN) || prepare(o, SC3_PPL_STATE) || prepare(o, SC3_PPL_OUT)) return -77;
    o->dry = 0u;
#ifdef SC3_PXF
    early_set(o);
#endif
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
    case SC3_PPL_CONV:
#ifdef SC3_PP_SMALL
        if (o->keep && !HAS_HISTORY(o) && !o->inl) return -77; /* nobody kept the inputs */
#endif
        if (tid < SC3_PPL_HVX) { SC3_PPG_PART(o->pf, tid, SC3_PPG_D_CONV, if (HAS_HISTORY(o)) ; else if (o->inl) sc3_ppl_conv_end(o, tid); else sc3_ppl_conv(o, tid)); SC3_PPG_PART(o->pf, tid, SC3_PPG_D_COEF, sc3_ppl_coef(o, tid)); } rc = 2; break;
    case SC3_PPL_STATE: rc = sc3_ppg_poll(&o->u.st, r, tid); break;
    default:
#ifdef SC3_PXF
        if (*p == SC3_PPL_IN ? o->few_in : o->few_out) { rc = sc3_pxf_poll(&o->few, r, tid); break; }
#endif
        rc = sc3_ppx_poll(&o->u.mat, r, tid); }
    if (rc < 0) { sc3_ppl_fail(o, rc); return rc; }
    if (rc != 2) return rc;
    *there = 1u;
    if (atomic_fetch_add_explicit(&o->here, 1u, memory_order_acq_rel) == SC3_PPL_HVX) {
#ifdef SC3_PP_SMALL
        if (now + 1u == SC3_PPL_STATE && !SC3_PPG_SMALL(o->M)) sc3_ppl_flush(); /* a few tokens read theirs through the cache */
#else
        if (now + 1u == SC3_PPL_STATE) sc3_ppl_flush(); /* its rows move by DMA; the others only wait here */
#endif
        if ((rc = prepare(o, now + 1u))) { sc3_ppl_fail(o, rc); return rc; }
        atomic_store_explicit(&o->here, 0u, memory_order_relaxed); atomic_store_explicit(&o->phase, now + 1u, memory_order_release);
    }
    return 1;
}
