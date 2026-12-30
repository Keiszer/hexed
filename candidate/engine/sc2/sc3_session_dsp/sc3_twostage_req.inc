/* Included by sc3session_impl.c (SC3_TWO_STAGE): the output layer in two stages, SC3_OP_QWEN4_TWO_STAGE and job kind 57. See sc3_twostage.h. */
#ifdef SC3_TWO_STAGE
static int sc3_ts_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) { const int rc = sc3_ts_run(c->ts, r, tid); return rc && sc3_moeo_drain(r) ? -41 : rc; }
/* M rows of inputs -> out[M]. 0: done; 1: not switched on, or a row is not certain, so the whole matrix has to do it; negative: an error. The pool is awake */
static int sc3_ts_go(struct sc3_ctx *c, const float *const *x, uint32_t M, struct sc3_ts_out *out) {
    struct sc3_ts *o = c->ts; const struct sc3_header *h = c->hdr; int rc; if (!o || !c->ts_k || M > SC3_TS_ROWS) return 1; if (!sc3_ts_may(o, M)) { c->ts_whole++; return 1; }
    const struct sc3_desc wd = { .blob_off = 0u, .R = 32u, .K = 32u, .mode = 753u, .arena_id = c->ts_id }, *d = &h->desc[h->head_desc];
    if ((rc = sc3_moe_slice_va(c, &wd, 0, &o->w)) != 0 || (rc = sc3_moe_slice_va(c, d, 0, &o->head)) != 0) return rc;
    o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->nt = SC3_P3_NWORKERS + 1u; o->M = M; o->K = c->ts_k; o->top = c->ts_top; o->far = c->ts_far; o->f = &c->ts_head; o->head_mode = d->mode; o->out = out; o->at = (uint16_t *)(o + 1);
    for (uint32_t m = 0; m < M; m++) o->x[m] = x[m];
    if (sc3_ts_reset(o)) return -77;
    c->last_act_mode = 0u; /* the staged input in VTCM is gone */
    if ((rc = sc3_tok_phase(c, 57u)) != 0) return rc;
    memcpy(out[0].us, o->us[0], sizeof out[0].us); for (uint32_t m = 0; m < M; m++) if (!out[m].certain) { c->ts_whole++; sc3_ts_learn(o, M, 0); return 1; }
    sc3_ts_learn(o, M, 1);
    return 0;
}
/* token = K, 0: off (and 0x8000: never rest), and above it (<< 16) the guard's place (top), 0: 20, or 0x8000 and its span in 1/1024 of a score, which an engine from before 2026-12-29 refuses. flags = the weight area with the file; its header lies where a token's scores go. pos = the guard, a float's bits */
static void sc3_ts_request(struct sc3_ctx *c, const struct sc3_req *req, struct sc3_rsp *rsp) {
    const struct sc3_header *h = c->hdr; const uint32_t K = req->token & 0x7fffu, want = req->token >> 16, top = want & 0x8000u ? 0u : want, id = req->flags; float far; memcpy(&far, &req->pos, 4); c->ts_k = 0u;
    if (!(h->ma_flags & SC3_MA_FLAG_HEAD)) rsp->status = SC3_ST_BAD_OP;
    else if (K) { const struct sc3_desc *d = &h->desc[h->head_desc]; const struct sc3_ts_file *f = (const struct sc3_ts_file *)SC3_S_PTR(c, SC3_HEAD_LOGITS_OFF(h)); sc3_lean_in((void *)f, 128u); c->ts_head = *f; f = &c->ts_head;
        if (K < 32u || K > SC3_TS_K || K % 32u || !(far >= 0.f && far < 1e6f) || top >= K || top > SC3_TS_TOP || req->mode || id >= c->n_w_arenas || c->pool_created != SC3_P3_NWORKERS || d->R != h->vocab || d->K != f->K || (uint64_t)h->vocab * 4u < sizeof(struct sc3_ts_out) /* a row's reply lies where its scores would; several rows: sc3_pp_head_run */ || !sc3_ts_file_ok(f, f->bytes) || f->bytes > c->arena_size[id] || f->vocab != h->vocab) rsp->status = SC3_ST_BAD_ARG;
        else if (!c->ts && !(c->ts = memalign(128, sizeof *c->ts + h->vocab / 32u * 2u))) rsp->status = SC3_ST_NOT_READY;
        else { c->ts_k = K; c->ts_id = id; c->ts_far = far; c->ts_top = top; c->ts->span = want & 0x8000u ? (float)(want & 0x7fffu) / 1024.f : 0.f; sc3_ts_fresh(c->ts, req->token & 0x8000u);
            struct sc3_ts *o = c->ts; o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->nt = SC3_P3_NWORKERS + 1u; o->M = 1u; o->K = K; o->top = top; o->f = f; o->head_mode = d->mode; o->at = (uint16_t *)(o + 1); if (sc3_ts_reset(o)) { c->ts_k = 0u; rsp->status = SC3_ST_BAD_ARG; } /* no room for buffers of this size: now, not with the first token */ } }
    if (rsp->status != SC3_ST_OK) { atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
}
#endif
