/* Included by sc3session_impl.c (SC3_DFLASH2): the drafting request, SC3_OP_QWEN4_DRAFT; job kind 55. See sc3_dflash2.h and SC3_DF2_IO_OFF. */
#ifdef SC3_DFLASH2
#ifndef SC3_QWEN4_LEAN_CACHE
#error "SC3_DFLASH2 needs SC3_QWEN4_LEAN_CACHE"
#endif
static int sc3_df2_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_df2 *o = c->df2; int rc; const int hmx = tid == SC3_DF2_HVX;
    if (hmx && (rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0) { sc3_df2_fail(o, -42); return -42; }
    uint64_t last = HAP_perf_get_qtimer_count(); uint32_t still = 0;
    for (;;) {
        rc = sc3_df2_poll(o, r, tid);
        if (rc == 1) { still = 0; continue; }
        if (rc != 0) break;
        if (++still == 1u) last = HAP_perf_get_qtimer_count(); else if (still % 1024u == 0u && HAP_perf_get_qtimer_count() - last > SC3_PP_STALL) sc3_df2_fail(o, -38); /* the timer slows transfers down: seldom */
        SC3_YIELD(); asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
static void sc3_df2_request(struct sc3_ctx *c, const struct sc3_req *req, struct sc3_rsp *rsp) {
    const struct sc3_header *hdr = c->hdr; const uint32_t M = req->token & 0xFFu, n = req->token >> 8, id = req->flags; int rc = 0;
    if (!(hdr->ma_flags & SC3_MA_FLAG_DF2) || (M && !(hdr->ma_flags & SC3_MA_FLAG_HEAD))) rsp->status = SC3_ST_BAD_OP;
    else if (req->mode || req->R > req->pos || id >= c->n_w_arenas || c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_DF2_HVX + 1u || SC3_P3_NWORKERS != SC3_DF2_HVX) rsp->status = SC3_ST_BAD_ARG;
    if (rsp->status == SC3_ST_OK && !c->df2) { c->df2 = memalign(128, sizeof *c->df2 + hdr->vocab / 32u * 2u); if (!c->df2) rsp->status = SC3_ST_NOT_READY; }
    if (rsp->status != SC3_ST_OK) { atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); return; }
    uint8_t *io = (uint8_t *)SC3_DF2_PTR(c, SC3_DF2_IO_OFF(hdr)); struct sc3_df2 *o = c->df2; sc3_lean_in(io, SC3_DF2_IO_IDS); memset(o, 0, sizeof *o);
    const struct sc3_desc wd = { .blob_off = 0u, .R = 32u, .K = 32u, .mode = 753u, .arena_id = id }; o->f = (const struct sc3_df2_file *)io;
    if (!sc3_df2_file_ok(o->f, o->f->bytes) || o->f->bytes > c->arena_size[id] || o->f->vocab != hdr->vocab || (rc = sc3_moe_slice_va(c, &wd, 0, &o->w)) != 0) rc = -77;
    if (rc == 0 && M) { const struct sc3_desc *d = &hdr->desc[hdr->head_desc]; if (d->R != hdr->vocab || d->K != 2048u) rc = -77; else rc = sc3_moe_slice_va(c, d, 0, &o->head); o->head_mode = d->mode; }
    if (rc == 0) {
        o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->n = n; o->M = M; o->pos = req->pos - req->R; o->base = req->R; /* the drafter's text begins at R: its keys and values lie from there on */ o->taps = (const __fp16 *)SC3_DF2_PTR(c, SC3_DF2_TAP_OFF(hdr)); o->kv = (uint64_t)(uintptr_t)SC3_DF2_PTR(c, SC3_DF2_KV_OFF(hdr));
        o->emb = (const float *)(io + SC3_DF2_IO_EMB); o->cs = (const float *)(io + SC3_DF2_IO_CS); o->ids = (uint32_t *)(io + SC3_DF2_IO_IDS); o->score = (float *)(io + SC3_DF2_IO_SCORE); o->gate = (float *)(io + SC3_DF2_IO_GATE); o->at = (uint16_t *)(o + 1);
        rc = sc3_df2_reset(o); }
    if (rc) { rsp->status = SC3_ST_BAD_ARG; rsp->aux = (uint32_t)(-rc); atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); return; }
    sc3_moe_pool_wake(c); rc = sc3_tok_phase(c, 55u); atomic_store_explicit(&c->pool_active, 0u, memory_order_release); c->last_act_mode = 0u; /* the staged input in VTCM is gone */
    if (rc == 0) { sc3_lean_out(io + SC3_DF2_IO_IDS, SC3_DF2_IO_BYTES - SC3_DF2_IO_IDS); rsp->aux = 0u; rsp->logits_off = (uint32_t)(SC3_DF2_IO_OFF(hdr) + SC3_DF2_IO_IDS); }
    else { rsp->status = SC3_ST_GEMV_BAD; rsp->aux = (uint32_t)(-rc); atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); }
}
#endif
