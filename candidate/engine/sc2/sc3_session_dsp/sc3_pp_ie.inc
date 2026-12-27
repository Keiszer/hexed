/* Included by sc3session_impl.c (SC3_PP_BATCH) after sc3_pp_session.inc: the engram step and the indexer for a batch. Job kinds 52: one matrix times
 * a batch (sc3_pp_mat.h), 53: a phase of sc3_pp_ie.h. The pool is awake. Not inlined: the caller's frame lies under everything on the session thread. */
#ifdef SC3_PXF
#define SC3_PXF_ON(c) ((c)->pxf_on)
#else
#define SC3_PXF_ON(c) 0
#endif
static int sc3_pp_mat_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_ppx *o = &c->ppx; uint64_t *tk = c->pp_ticks[tid], last; int rc; const int hmx = tid == SC3_PPX_HVX;
    if (hmx && (rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0) { sc3_ppx_fail(o, -42); return -42; }
    uint64_t t = last = HAP_perf_get_qtimer_count();
    for (;;) {
        const uint32_t kind = sc3_ppx_kind(o, tid);
#ifdef SC3_PXF
        rc = c->pxf_on ? sc3_pxf_poll(&c->pxf, r, tid) : sc3_ppx_poll(o, r, tid);
#else
        rc = sc3_ppx_poll(o, r, tid);
#endif
        const uint64_t n = HAP_perf_get_qtimer_count();
        tk[rc == 1 ? kind : SC3_PPX_T_WAIT] += n - t; t = n;
        if (rc == 1) { last = n; continue; }
        if (rc != 0) break;
        if (n - last > SC3_PP_STALL) sc3_ppx_fail(o, -38);
        SC3_YIELD(); asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && (!hmx || SC3_PXF_ON(c)) && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
#if SC3_PPE_PICK_HMX
static int sc3_pp_score_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) { /* IDX_HSCORE and IDX_HMAT: thread 7 has HMX, the others wait for it and it for them */
    struct sc3_ppe *o = &c->ppe; uint64_t last = HAP_perf_get_qtimer_count(); int rc; const int hmx = tid == SC3_PPE_NT - 1u; int z = 0;
    if (hmx && HAP_compute_res_hmx_lock(c->vtcm_rctx) != 0) { atomic_compare_exchange_strong(&o->err, &z, -42); return -42; }
    while ((rc = o->phase == SC3_PPE_IDX_HMAT ? sc3_ppe_mat_poll(o, tid) : sc3_ppe_score_poll(o, r, tid)) == 0 || rc == 1) { const uint64_t n = HAP_perf_get_qtimer_count(); if (rc) { last = n; continue; } if (n - last > SC3_PP_STALL) { z = 0; atomic_compare_exchange_strong(&o->err, &z, -38); } SC3_YIELD(); asm volatile("pause(#64)"); }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 && rc != -65 ? rc : 0;
}
#endif
static int sc3_pp_ie_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) { const uint64_t t = HAP_perf_get_qtimer_count(); const int rc
#if SC3_PPE_PICK_HMX
        = c->ppe.phase == SC3_PPE_IDX_HSCORE || c->ppe.phase == SC3_PPE_IDX_HMAT ? sc3_pp_score_share(c, r, tid) : sc3_ppe_share(&c->ppe, tid);
#else
        = sc3_ppe_share(&c->ppe, tid);
#endif
    c->pp_ticks[tid][SC3_PPX_T_ACT] += HAP_perf_get_qtimer_count() - t; return rc; }
static int sc3_pp_ie_phase(struct sc3_ctx *c, uint32_t phase) {
    struct sc3_ppe *o = &c->ppe; o->phase = phase; atomic_store(&o->next, 0u); atomic_store(&o->err, 0);
    const int rc = sc3_tok_phase(c, 53u); return rc ? rc : atomic_load(&o->err);
}
__attribute__((noinline)) static int sc3_pp_mat_run(struct sc3_ctx *c, uint32_t desc, const __fp16 *x, __fp16 *y, uint32_t R, uint32_t M) {
    struct sc3_ppx *o = &c->ppx; const struct sc3_desc *d = &c->hdr->desc[desc]; int rc;
    if (d->K != 2048u || d->R != R) return -77;
    memset(o, 0, sizeof *o); if ((rc = sc3_moe_slice_va(c, d, 0, &o->w)) != 0) return rc;
    o->vtcm = c->vtcm_base; o->M = M; o->K = 2048u; o->R = R; o->mode = d->mode; o->check = 1u; o->x = x; o->xs = 2048u; o->y = y; o->ys = R;
    c->last_act_mode = 0u;
    return (rc = sc3_ppx_reset(o, c->vtcm_size)) != 0 ? rc : sc3_tok_phase(c, 52u);
}
static int sc3_pp_ie_ready(struct sc3_ctx *c) { return c->pool_created == SC3_P3_NWORKERS && c->nth == SC3_PPE_NT && SC3_P3_NWORKERS == SC3_PPE_NT - 1u && (uint64_t)c->vtcm_size >= SC3_PPE_VTCM; }
#ifdef SC3_QWEN4_PLE
/* sc3_ple_run for M tokens: table rows eng [M][2048], residuals res [M][8192]. After -55 neither the residuals nor the history changed */
__attribute__((noinline)) static int sc3_pp_engram_run(struct sc3_ctx *c, const float *eng, float *res, uint32_t M, uint32_t cap) {
    const struct sc3_header *hdr = c->hdr; const struct sc3_ple *p = (const struct sc3_ple *)(c->w_base + hdr->ple_off); struct sc3_ppe *o = &c->ppe; const uint8_t *w = c->arena_base[p->arena]; int rc;
    uint32_t *seen = (uint32_t *)(c->arena_base[p->state_arena] + p->state_off); uint8_t *b = (uint8_t *)SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap));
    if (!sc3_pp_ie_ready(c)) return -38;
    if (SC3_PP_WORK_OFF(hdr, cap) + SC3_PPE_WORK(cap) > SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(cap)) return -77;
    memset(o, 0, sizeof *o); memset(c->pp_ticks, 0, sizeof c->pp_ticks);
    o->vtcm = c->vtcm_base; o->M = M; o->emb = eng; o->res = res; memcpy(&o->eps, &p->eps_bits, 4);
    o->row = (__fp16 *)b; o->val = (__fp16 *)(b + (size_t)cap * 4096u); o->key = (__fp16 *)(b + (size_t)cap * 8192u); o->fac = (float *)(b + (size_t)cap * 24576u);
    o->nk = (const float *)(w + p->norm_key_off); o->nq = (const float *)(w + p->norm_query_off); o->nc = (const float *)(w + p->norm_conv_off); o->conv = (const float *)(w + p->conv_off);
    o->hist = (float *)((uint8_t *)seen + 128u); o->seen = *seen % 9u;
#ifdef SC3_PP_SMALL
    if (c->draft_on) { /* the rows that these tokens replace */
        if (!c->draft_eng && !(c->draft_eng = memalign(128, 8u * 32768u))) return -38;
        for (uint32_t t = 0; t < M; t++) memcpy(c->draft_eng + (size_t)t * 8192u, o->hist + (size_t)((*seen + t) % 9u) * 8192u, 32768u);
    }
#endif
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    if ((rc = sc3_pp_ie_phase(c, SC3_PPE_ENG_IN)) != 0 || (rc = sc3_pp_mat_run(c, p->key_desc, o->row, o->key, 8192u, M)) != 0 || (rc = sc3_pp_mat_run(c, p->value_desc, o->row, o->val, 2048u, M)) != 0) return rc;
    if ((rc = sc3_pp_ie_phase(c, SC3_PPE_ENG_GATE)) != 0 || (rc = sc3_pp_ie_phase(c, SC3_PPE_ENG_APPLY)) != 0) return rc;
    *seen += M; *(uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, cap)) = HAP_perf_get_qtimer_count() - t0;
    return 0;
}
#endif
#ifdef SC3_QWEN4_QSA_OPT
/* sc3_qsa_run_token for the M inputs at X, from pos on: the same state, byte for byte, but for scores and queries. While every row is visible
 * there are none, since they cannot matter. Past that (only with SC3_QWEN4_QSA_BLOCKS, up to SC3_PPE_MOST_POOLS pools) every token from 2,051 on
 * leaves its 512 pools at SC3_PPE_LIST_AT. Until all is known only unused rows of the state are written */
__attribute__((noinline)) static int sc3_pp_idx_run(struct sc3_ctx *c, uint32_t layer, uint32_t pos, uint32_t M, uint32_t cap, uint32_t only_keys) { /* only_keys: nobody asks for the lists of these tokens */
    const struct sc3_header *hdr = c->hdr; const struct sc3_qsa_layer *ql = (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off) + layer; uint8_t *cb = c->arena_base[ql->cache_arena]; struct sc3_ppe *o = &c->ppe; int rc;
    struct sc3_qsa_state *st = (struct sc3_qsa_state *)(cb + ql->state_off); uint32_t *meta = (uint32_t *)(cb + ql->meta_off), *sel = (uint32_t *)(cb + ql->sel_off); const struct sc3_desc *dk = &hdr->desc[ql->ik_desc];
    if (!sc3_pp_ie_ready(c)) return -38;
    if (dk->K != 2048u || dk->R != 128u) return -77;
#ifdef SC3_QWEN4_QSA_BLOCKS
    const struct sc3_desc *dq = &hdr->desc[ql->iq_desc]; const uint32_t np = (pos + M) / 4u, pick = np > 512u && !only_keys; uint8_t *wa = (uint8_t *)SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap));
    if (pick && (np > SC3_PPE_MOST_POOLS || (uint64_t)c->vtcm_size < SC3_PPE_PICK_VTCM || dq->K != 2048u || dq->R != 512u || SC3_PP_WORK_OFF(hdr, cap) + SC3_PPE_LIST_AT(cap) + (uint64_t)cap * 2048u > SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(cap))) return -77;
#else
    const uint32_t pick = 0u, np = (pos + M) / 4u; (void)only_keys;
    if (pos + M > 2048u) return -77;
#endif
    if (st->magic == 0u) { memset(st, 0, sizeof *st); st->magic = SC3_QSA_STATE_MAGIC; st->version = 1u; }
#ifdef SC3_QWEN4_QSA_ATTN
    if (layer < SC3_QSA_ATTN_LAYERS) c->qsa_sel_at[layer] = 0u;
#ifdef SC3_FA_PAIR
    c->fa_sel0_at = 0u;
#endif
#endif
    if (st->magic != SC3_QSA_STATE_MAGIC || st->version != 1u) return -60;
    if (pos + M > ql->capacity || (ql->capacity & 3u)) return -61;
    if (pos != st->valid) return -62;
    if (st->pools != st->valid / 4u) return -63;
    memset(o, 0, sizeof *o); memset(c->pp_ticks, 0, sizeof c->pp_ticks);
    o->vtcm = c->vtcm_base; o->M = M; o->pos = pos; o->wk = (const uint16_t *)(c->arena_base[dk->arena_id] + dk->blob_off); o->x = (const __fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr));
    o->raw = (uint16_t *)(cb + ql->raw_off); o->pools = (uint16_t *)(cb + ql->pool_off); o->meta = meta; o->k_norm = (const float *)(c->w_base + ql->k_norm_off); o->rope = (const float *)(c->arena_base[ql->rope_arena] + ql->rope_tab_off); memcpy(&o->eps, &ql->eps_bits, 4);
#ifdef SC3_QWEN4_QSA_Q8
    o->k8 = SC3_QSA8_OF(o->pools, ql->capacity);
#endif
    c->last_act_mode = 0u;
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    uint32_t both = 0; /* 1: keys and queries come from HMX together */
#ifdef SC3_QWEN4_QSA_BLOCKS
    if (pick) { o->wq = (const uint16_t *)(c->arena_base[dq->arena_id] + dq->blob_off); o->q_norm = (const float *)(c->w_base + ql->q_norm_off); o->q = (float *)wa; o->list = (uint32_t *)(wa + SC3_PPE_LIST_AT(cap)); o->t0 = pos < 2051u ? 2051u - pos : 0u; }
#if SC3_PPE_PICK_HMX
    if ((uint64_t)c->vtcm_size >= SC3_PPE_HP_VTCM) { both = 1u; if ((rc = sc3_pp_ie_phase(c, SC3_PPE_IDX_HW)) != 0) return rc; sc3_ppe_score_reset(o); if ((rc = sc3_pp_ie_phase(c, SC3_PPE_IDX_HMAT)) != 0) return rc; }
#endif
#endif
    if (!both && ((rc = sc3_pp_ie_phase(c, SC3_PPE_IDX_W)) != 0 || (rc = sc3_pp_ie_phase(c, SC3_PPE_IDX_KEY)) != 0)) return rc;
    for (uint32_t i = pos; i < pos + M; i++) meta[2u * i] = meta[2u * i + 1u] = i;
    if ((rc = sc3_pp_ie_phase(c, SC3_PPE_IDX_POOL)) != 0) return rc;
#if SC3_PPE_PICK_HMX
    if (pick) qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)o->pools + (size_t)(pos / 4u) * 256u), (qurt_size_t)((np - pos / 4u) * 256u), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE); /* the new rows, for the transfers; the older ones are in memory since the batch before (sc3_pp_hc_run) */
#endif
#ifdef SC3_QWEN4_QSA_BLOCKS
#ifdef SC3_QWEN4_QSA_Q8
    sc3_qsa_blk_clean((const uint16_t *)o->k8, pos / 4u, (pos + M) / 4u);
#else
    sc3_qsa_blk_clean(o->pools, pos / 4u, (pos + M) / 4u);
#endif
#endif
#ifdef SC3_QWEN4_QSA_BLOCKS
    if (pick) {
        if (!both) for (uint32_t p = SC3_PPE_IDX_QW; p <= SC3_PPE_IDX_QRY; p++) if ((rc = sc3_pp_ie_phase(c, p)) != 0) return rc;
        rc = -65;
#if SC3_PPE_PICK_HMX
        if ((uint64_t)c->vtcm_size >= SC3_PPE_HP_VTCM) { o->cand = (uint8_t (*)[SC3_PPE_HP_CAND_B])(wa + SC3_PPE_HP_AT(cap)); rc = 0;
            o->ways = (np + SC3_PPE_HP_POOLS - 1u) / SC3_PPE_HP_POOLS; atomic_store(&o->again, 0u);
            for (o->round = 0; !rc && (!o->round || (o->round == 1u && atomic_load(&o->again))); o->round++)
                for (o->base = 0; !rc && o->base < np; o->base += SC3_PPE_HP_POOLS) if (!(rc = sc3_pp_ie_phase(c, SC3_PPE_IDX_HK))) { sc3_ppe_score_reset(o); rc = sc3_pp_ie_phase(c, SC3_PPE_IDX_HSCORE); }
            if (rc && rc != -65) return rc; }
#endif
        if (rc) for (o->base = 0; o->base < np; o->base += SC3_PPE_PICK_POOLS) for (uint32_t p = SC3_PPE_IDX_PW; p <= SC3_PPE_IDX_PICK; p++) if ((rc = sc3_pp_ie_phase(c, p)) != 0) return rc;
        uint32_t *l = o->list + (size_t)(M - 1u) * 512u, n = 0;
        for (uint32_t gap = 256u; gap; gap /= 2u) for (uint32_t i = gap; i < 512u; i++) { const uint32_t v = l[i]; uint32_t k = i; for (; k >= gap && l[k - gap] > v; k -= gap) l[k] = l[k - gap]; l[k] = v; } /* the next single tokens want it in order */
        for (uint32_t k = 0; k < 512u; k++) for (uint32_t i = 0; i < 4u; i++) sel[n++] = l[k] * 4u + i;
        for (uint32_t i = np * 4u; i < pos + M; i++) sel[n++] = i;
        st->sel_count = n;
    }
#endif
    if (np <= 512u) { /* every row, in order; more do not fit */
        for (uint32_t i = st->sel_count == pos && (pos == 0u || sel[pos - 1u] < pos) ? pos : 0u; i < pos + M; i++) sel[i] = i;
        st->sel_count = pos + M; }
    else if (!pick) st->sel_count = 0u; /* only_keys: no list. The next token chooses among all pools and never looks at this one */
    st->valid = pos + M; st->pools = st->valid / 4u;
#ifdef SC3_QWEN4_QSA_ATTN
    if (layer < SC3_QSA_ATTN_LAYERS) c->qsa_sel_at[layer] = pos + M;
#endif
    *(uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, cap)) = HAP_perf_get_qtimer_count() - t0;
    return 0;
}
#endif
