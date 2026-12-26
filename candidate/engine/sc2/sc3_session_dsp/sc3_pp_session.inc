/* Included by sc3session_impl.c (SC3_PP_BATCH): the session side of sc3_pp_moe.h (job kind 48) and sc3_pp_gdn_layer.h (49), sc3_pp_hc.h (50), sc3_pp_fa.h (51). */
#define SC3_PP_STALL 192000000ull /* 10 s without progress, in 19.2 MHz ticks */
static int sc3_pp_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_ppm *o = &c->ppm; uint64_t *tk = c->pp_ticks[tid], last; int rc;
    const int hmx = tid == SC3_PPM_HVX;
    if (hmx && (rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0) { sc3_ppm_fail(o, -42); return -42; }
    uint64_t t = last = HAP_perf_get_qtimer_count();
    for (;;) {
        const uint32_t kind = sc3_ppm_kind(o, tid);
#ifdef SC3_PP_PROF
        const uint64_t dma = o->th[tid].dma;
#endif
        rc = sc3_ppm_poll(o, r, tid);
        const uint64_t n = HAP_perf_get_qtimer_count();
#ifdef SC3_PP_PROF
        { uint64_t *d = c->pp_pf[tid]; if (kind < 11u) { d[SC3_PPM_D_DMA + kind] += o->th[tid].dma - dma; if (rc == 0) { d[SC3_PPM_D_WAIT + kind] += n - t; if (kind == SC3_PPM_T_DEC) d[SC3_PPM_D_WHY + o->th[tid].why] += n - t; } } }
#endif
        tk[rc == 1 ? kind : SC3_PPM_T_WAIT] += n - t; t = n;
        if (rc == 1) { last = n; continue; }
        if (rc != 0) break;
        if (n - last > SC3_PP_STALL) sc3_ppm_fail(o, -38);
        asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
static int sc3_pp_moe_run(struct sc3_ctx *c, uint32_t layer, uint32_t M, uint32_t cap) {
    const struct sc3_header *hdr = c->hdr; const struct sc3_moe_layer *ml = (const struct sc3_moe_layer *)(c->w_base + hdr->moe_tab_off) + layer;
    struct sc3_ppm *o = &c->ppm; const uint32_t ex[3] = { ml->gate_desc, ml->up_desc, ml->down_desc }, sh[3] = { ml->shexp_gate_desc, ml->shexp_up_desc, ml->shexp_down_desc };
    const uint64_t st[3] = { ml->stride_gate, ml->stride_up, ml->stride_down }; int rc; uint64_t far;
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_PPM_HVX + 1u || SC3_P3_NWORKERS != SC3_PPM_HVX) return -38;
    if (ml->layout_tag != 1u || ml->topk != SC3_PPM_TOPK || ml->n_experts != 256u) return -77;
    memset(o, 0, sizeof *o); memset(c->pp_ticks, 0, sizeof c->pp_ticks);
    o->vtcm = c->vtcm_base; o->M = M; o->n_exp = ml->n_experts;
    for (uint32_t s = 0; s < 2u; s++) for (uint32_t k = 0; k < 3u; k++) {
        const struct sc3_desc *d = &hdr->desc[s ? sh[k] : ex[k]];
        if (d->R != (k == 2u ? 2048u : 512u) || d->K != (k == 2u ? 512u : 2048u)) return -77;
        o->mode[s][k] = d->mode;
        if ((rc = sc3_moe_slice_va(c, d, 0, &o->base[s][k])) != 0) return rc;
        if (!s) { o->stride[k] = st[k]; if ((rc = sc3_moe_slice_va(c, d, (uint64_t)(o->n_exp - 1u) * st[k], &far)) != 0) return rc; if (far != o->base[0][k] + (uint64_t)(o->n_exp - 1u) * st[k]) return -77; }
    }
    { const struct sc3_desc *d = &hdr->desc[ml->router_desc]; if (d->R != 256u || d->K != 2048u) return -77; o->router_mode = d->mode; if ((rc = sc3_moe_slice_va(c, d, 0, &o->router)) != 0) return rc; }
    o->gate_vec = (const float *)(c->arena_base[ml->shexp_gate_arena] + ml->shexp_gate_vec_off);
    o->x = (const __fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr)); o->y = (__fp16 *)SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, cap)); o->ids = (uint32_t *)SC3_S_PTR(c, SC3_PP_IDS_OFF(hdr, cap)); o->wgt = (float *)SC3_S_PTR(c, SC3_PP_WGT_OFF(hdr, cap));
    uint8_t *w = (uint8_t *)SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap));
    o->probs = (float *)w; w += SC3_PP_AL(SC3_PPM_PROBS_B(cap)); o->shw = (float *)w; w += SC3_PP_AL(cap * 4u); o->list = (uint32_t *)w; w += SC3_PP_AL(cap * 36u); o->where = (uint32_t *)w; w += SC3_PP_AL(cap * 36u);
    o->pass = (struct sc3_ppm_pass *)w; w += SC3_PP_AL(SC3_PPM_MAX_PASS(cap) * sizeof(struct sc3_ppm_pass)); o->rows = (__fp16 *)w; w += (uint64_t)cap * 36864u;
    if ((uint64_t)(w - (uint8_t *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr))) > SC3_PP_BYTES(cap)) return -77;
    if (((uintptr_t)o->gate_vec & 127u) || !sc3_ppm_ok(o, c->vtcm_size)) return -77;
    sc3_ppm_reset(o);
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE); /* inputs and results move by DMA */
#ifdef SC3_PP_PROF
    const uint64_t flushed = HAP_perf_get_qtimer_count() - t0; memset(c->pp_pf, 0, sizeof c->pp_pf);
#endif
    if (!c->pp_awake)
    sc3_moe_pool_wake(c); /* the workers sleep between requests */
    rc = sc3_tok_phase(c, 48u);
    if (!c->pp_awake)
    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
    c->last_act_mode = 0u; /* the staged input in VTCM is gone */
    uint64_t *out = (uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, cap));
    out[0] = HAP_perf_get_qtimer_count() - t0; out[1] = o->np; memcpy(out + 2, c->pp_ticks, sizeof c->pp_ticks);
#ifdef SC3_PP_PROF
    { uint64_t *d = c->pp_exp; memset(d, 0, sizeof c->pp_exp);
      for (uint32_t t = 0; t < 8u; t++) { uint64_t s = 0; for (uint32_t k = 0; k < 11u; k++) { d[SC3_PPM_D_WORK + k] += c->pp_ticks[t][k]; s += c->pp_ticks[t][k]; } if (t < SC3_PPM_HVX && s > d[SC3_PPM_D_TOP]) d[SC3_PPM_D_TOP] = s;
          for (uint32_t k = SC3_PPM_D_WAIT; k < SC3_PPM_D_ALL; k++) d[k] += c->pp_pf[t][k]; }
      d[SC3_PPM_D_ALL] = out[0]; d[SC3_PPM_D_FLUSH] = flushed; d[SC3_PPM_D_PASSES] = o->np; d[SC3_PPM_D_MODES] = (uint64_t)o->mode[0][0] | (uint64_t)o->mode[0][1] << 10 | (uint64_t)o->mode[0][2] << 20;
      for (uint32_t p = 0; p < o->np; p++) { d[SC3_PPM_D_ROWS] += o->pass[p].n; d[SC3_PPM_D_TILED] += (o->pass[p].n + 31u) / 32u * 32u; } }
#endif
    return rc;
}
#ifdef SC3_PP_PROF
/* one step of the loop below to its column of SC3_PPL_D_*. The matrix may be read only while this thread has not arrived at the end of the phase. */
static void sc3_pp_gdn_part(const struct sc3_ppl *o, uint64_t *d, uint32_t tid, uint32_t p, int rc, uint64_t dt) {
    const uint32_t q = p + (p >= SC3_PPL_CONV); /* the place of the former BA stays empty */
    if (tid == SC3_PPL_HVX) { d[(rc == 1 ? SC3_PPL_D_HMX : SC3_PPL_D_HWAIT) + q] += dt; return; }
    if (p == SC3_PPL_TILES && rc == 1) { d[SC3_PPL_D_TILES] += dt; return; }
    if (p == SC3_PPL_CONV && rc == 1) return; /* measured where it runs */
    if (o->th[tid].there) { d[SC3_PPL_D_END + q] += dt; return; }
    if (p == SC3_PPL_STATE) { d[rc == 0 ? SC3_PPL_D_WST : SC3_PPL_D_STATE] += dt; return; }
    const uint32_t s = o->u.mat.th[tid].seq, k = (rc == 1 ? s - 1u : s) % 3u; /* activations, unpacking, results */
    d[(p == SC3_PPL_IN ? (rc == 1 ? SC3_PPL_D_INW : SC3_PPL_D_WIN) : (rc == 1 ? SC3_PPL_D_OUTW : SC3_PPL_D_WOUT)) + k] += dt;
}
_Static_assert(SC3_PPL_D_N <= SC3_PPM_D_N && SC3_PPM_D_N == 48u, "times of a GDN layer's parts");
#endif
static int sc3_pp_gdn_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_ppl *o = &c->ppl; uint64_t *tk = c->pp_ticks[tid], last; int rc; const int hmx = tid == SC3_PPL_HVX;
    if (hmx && (rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0) { sc3_ppl_fail(o, -42); return -42; }
    uint64_t t = last = HAP_perf_get_qtimer_count();
    for (;;) {
        rc = sc3_ppl_poll(o, r, tid);
        const uint32_t p = o->th[tid].phase; /* after the call, which may have entered it */
        const uint64_t n = HAP_perf_get_qtimer_count();
        if (p < SC3_PPL_N) tk[rc == 1 ? p : SC3_PPL_N + p] += n - t;
#ifdef SC3_PP_PROF
        if (p < SC3_PPL_N && rc >= 0) sc3_pp_gdn_part(o, c->pp_pf[tid], tid, p, rc, n - t);
#endif
        t = n;
        if (rc == 1) { last = n; continue; }
        if (rc != 0) break;
        if (n - last > SC3_PP_STALL) sc3_ppl_fail(o, -38);
        asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
_Static_assert(2u * SC3_PPL_N <= SC3_PPM_T_N, "times of a GDN layer");
/* history and state of slot 0, as a prompt read one token at a time leaves them */
static int sc3_pp_gdn_run(struct sc3_ctx *c, uint32_t layer, uint32_t M, uint32_t cap) {
    const struct sc3_header *hdr = c->hdr; const struct sc3_gdn_layer *gl = (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off) + layer; struct sc3_ppl *o = &c->ppl; int rc;
    const struct sc3_desc *di = &hdr->desc[gl->qkvz_desc], *db = &hdr->desc[gl->ba_desc], *dy = &hdr->desc[gl->ssm_out_desc];
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_PPL_HVX + 1u || SC3_P3_NWORKERS != SC3_PPL_HVX) return -38;
    if (di->K != 2048u || di->R != 12288u || db->K != 2048u || db->R != 64u || db->mode != SC3_MODE_BF16_PROBE || dy->K != 4096u || dy->R != 2048u) return -77;
    memset(o, 0, sizeof *o); memset(c->pp_ticks, 0, sizeof c->pp_ticks);
    if ((rc = sc3_moe_slice_va(c, di, 0, &o->in_w)) != 0 || (rc = sc3_moe_slice_va(c, dy, 0, &o->out_w)) != 0) return rc;
    o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->x = (const __fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr)); o->y = (__fp16 *)SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, cap)); o->in_mode = di->mode; o->out_mode = dy->mode;
    o->ba = (const uint16_t *)sc3_w_ptr(c, db); o->conv = (const float *)(c->arena_base[gl->conv1d_arena] + gl->conv1d_off);
    o->dt = (const float *)(c->w_base + gl->dt_bias_off); o->a = (const float *)(c->w_base + gl->ssm_a_off); o->norm = (const float *)(c->w_base + gl->ssm_norm_off); memcpy(&o->eps, &gl->eps_bits, 4);
    uint8_t *b = c->arena_base[gl->state_arena]; o->ring = (float *)(b + gl->ring_off); o->state = (float *)(b + gl->state_off); o->work = (uint8_t *)SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap));
    if (SC3_PP_WORK_OFF(hdr, cap) + SC3_PPL_WORK(cap) > SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(cap)) return -77;
#ifdef SC3_PP_PROF
    memset(c->pp_pf, 0, sizeof c->pp_pf); o->pf = c->pp_pf; const uint64_t before = HAP_perf_get_qtimer_count();
#endif
    if ((rc = sc3_ppl_reset(o)) != 0) return rc;
    sc3_ppl_flush(); /* x moves by DMA; and the state, which one token at a time moves by DMA only, must not be in the cache either */
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    if (!c->pp_awake)
    sc3_moe_pool_wake(c);
    rc = sc3_tok_phase(c, 49u);
    if (!c->pp_awake)
    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
    c->last_act_mode = 0u;
    sc3_ppl_flush(); /* the state is back in memory, as one token at a time expects it */
    uint64_t *out = (uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, cap)); out[0] = HAP_perf_get_qtimer_count() - t0; out[1] = 0u; memcpy(out + 2, c->pp_ticks, sizeof c->pp_ticks);
#ifdef SC3_PP_PROF
    { uint64_t *d = c->pp_gdn; memset(d, 0, sizeof c->pp_gdn); for (uint32_t t = 0; t < 8u; t++) for (uint32_t k = 1; k < SC3_PPL_D_PRE; k++) d[k] += c->pp_pf[t][k]; d[SC3_PPL_D_ALL] = out[0]; d[SC3_PPL_D_PRE] = t0 - before; for (uint32_t t = 0; t < SC3_PPL_HVX; t++) d[SC3_PPL_D_STATE] += c->pp_pf[t][SC3_PPL_D_STATE]; }
#endif
    return rc;
}
#ifdef SC3_QWEN4_HC
static int sc3_pp_hc_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_pph *o = &c->pph; uint64_t *tk = c->pp_ticks[tid], last; int rc; const int hmx = tid == SC3_PPH_HVX && o->x;
    if (hmx && (rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0) { sc3_pph_fail(o, -42); return -42; }
    uint64_t t = last = HAP_perf_get_qtimer_count();
    for (;;) {
        rc = sc3_pph_poll(o, r, tid);
        const uint32_t p = sc3_pph_kind(o, tid); const uint64_t n = HAP_perf_get_qtimer_count();
        if (p < SC3_PPH_N) tk[rc == 1 ? p : SC3_PPH_N + p] += n - t;
        t = n;
        if (rc == 1) { last = n; continue; }
        if (rc != 0) break;
        if (n - last > SC3_PP_STALL) sc3_pph_fail(o, -38);
        asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
_Static_assert(2u * SC3_PPH_N <= SC3_PPM_T_N, "times of a mix");
/* inputs of M tokens at the batch area's X from res and, when y is given, the block before; hs NULL: only add y. The pool is awake */
static int sc3_pp_hc_run(struct sc3_ctx *c, const struct sc3_hc_site *hs, float *res, float *inj, const __fp16 *y, uint32_t M, uint32_t cap) {
    struct sc3_pph *o = &c->pph; int rc;
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_PPH_HVX + 1u || SC3_P3_NWORKERS != SC3_PPH_HVX) return -38;
    memset(o, 0, sizeof *o); memset(c->pp_ticks, 0, sizeof c->pp_ticks);
    o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->res = res; o->inj = inj; o->y = y;
    if (hs) { const uint8_t *w = c->arena_base[hs->arena]; o->down = w + hs->down_off; o->up = w + hs->up_off; o->gamma = (const float *)(w + hs->gamma_off); o->groups = hs->groups; o->up_mode = hs->reserved[0] ? hs->reserved[0] : 670u; memcpy(&o->eps, &hs->eps_bits, 4); o->x = (__fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(c->hdr)); }
    if ((rc = sc3_pph_reset(o)) != 0) return rc;
#ifdef SC3_PP_PROF
    memset(c->pp_pf, 0, sizeof c->pp_pf); o->pf = c->pp_pf; const uint64_t before = HAP_perf_get_qtimer_count();
#endif
    if (hs) qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE); /* the residuals move by DMA; others read and write them through the cache */
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    rc = sc3_tok_phase(c, 50u);
    if (hs) c->last_act_mode = 0u;
    uint64_t *out = (uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(c->hdr, cap)); out[0] = HAP_perf_get_qtimer_count() - t0; out[1] = 0u; memcpy(out + 2, c->pp_ticks, sizeof c->pp_ticks);
#ifdef SC3_PP_PROF
    if (hs) { uint64_t *d = c->pp_hcs; d[SC3_PPH_D_ALL] += out[0]; d[SC3_PPH_D_COUNT]++; d[SC3_PPH_D_FLUSH] += t0 - before; d[SC3_PPH_D_M] = M;
        for (uint32_t t = 0; t < 8u; t++) { for (uint32_t p = 0; p < 4u; p++) { uint64_t *e = d + (t == SC3_PPH_HVX ? SC3_PPH_D_HMX : SC3_PPH_D_WORK) + p; e[0] += c->pp_ticks[t][p]; e[4] += c->pp_ticks[t][SC3_PPH_N + p]; }
            for (uint32_t k = SC3_PPH_D_LOAD; k < SC3_PPH_D_M; k++) d[k] += c->pp_pf[t][k];
            d[SC3_PPH_D_PLACED] += c->pp_pf[t][SC3_PPH_D_PLACED]; } }
#endif
    return rc;
}
#endif
#ifdef SC3_QWEN4_FA_OPT
static int sc3_pp_fa_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_ppa *o = &c->ppa; uint64_t *tk = c->pp_ticks[tid], last; int rc; const int hmx = tid == SC3_PPA_HVX;
    if (hmx && (rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0) { sc3_ppa_fail(o, -42); return -42; }
    uint64_t t = last = HAP_perf_get_qtimer_count();
    for (;;) {
#ifdef SC3_PP_PROF
        const uint64_t dma = o->th[tid].dma;
#endif
        rc = sc3_ppa_poll(o, r, tid);
        const uint32_t p = o->th[tid].phase; const uint64_t n = HAP_perf_get_qtimer_count();
#ifdef SC3_PP_PROF
        { uint64_t *d = c->pp_pf[tid]; const uint32_t s = o->th[tid].step;
          if (hmx) { if (rc == 1) d[SC3_PPA_D_HMX + s] += n - t; }
          else if (rc == 0 || rc == 1) { d[(rc ? SC3_PPA_D_WORK : o->th[tid].there ? SC3_PPA_D_END : SC3_PPA_D_WAIT) + s] += n - t; if (s == SC3_PPA_P_KEYS || s == SC3_PPA_P_VALUES) d[SC3_PPA_D_ROWS + (s == SC3_PPA_P_VALUES)] += o->th[tid].dma - dma; } }
#endif
        tk[rc == 1 && p < SC3_PPA_N ? p : SC3_PPA_N] += n - t; t = n; /* the last: waiting */
        if (rc == 1) { last = n; continue; }
        if (rc != 0) break;
        if (n - last > SC3_PP_STALL) sc3_ppa_fail(o, -38);
        asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
_Static_assert(SC3_PPA_N < SC3_PPM_T_N, "times of an attention layer");
/* M tokens from pos on, X to Y; the pool is awake. The caller checked the positions; all rows are visible until SC3_PPA_POS */
static int sc3_pp_fa_run(struct sc3_ctx *c, uint32_t layer, uint32_t pos, uint32_t M, uint32_t cap) {
    const struct sc3_header *hdr = c->hdr; const struct sc3_fa_layer *fl = (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + layer; struct sc3_ppa *o = &c->ppa; int rc;
    const uint32_t id[4] = { fl->wq_desc, fl->wk_desc, fl->wv_desc, fl->wo_desc }; static const uint32_t K[4] = { 2048u, 2048u, 2048u, 4096u }, R[4] = { 8192u, 512u, 512u, 2048u };
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_PPA_HVX + 1u || SC3_P3_NWORKERS != SC3_PPA_HVX) return -38;
    if (fl->n_head != 16u || fl->n_kv_head != 2u || fl->head_dim != 256u || fl->n_rot != 64u || SC3_PP_WORK_OFF(hdr, cap) + SC3_PPA_WORK(cap) > SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(cap)) return -77;
    memset(o, 0, sizeof *o); memset(c->pp_ticks, 0, sizeof c->pp_ticks);
    for (uint32_t i = 0; i < 4u; i++) { const struct sc3_desc *d = &hdr->desc[id[i]]; if (d->K != K[i] || d->R != R[i]) return -77; o->mode[i] = d->mode; if ((rc = sc3_moe_slice_va(c, d, 0, &o->w[i])) != 0) return rc; }
    o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->pos = pos; o->seq_max = fl->kv_seq_max; o->x = (const __fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr)); o->y = (__fp16 *)SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, cap)); o->work = (uint8_t *)SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap));
    o->near = o->work + SC3_PPE_LIST_END(cap); if (SC3_PP_WORK_OFF(hdr, cap) + SC3_PPE_LIST_END(cap) + 7ull * SC3_PPA_NEAR_B > SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(cap)) return -77; /* behind the lists */
    o->q_norm = (const float *)(c->w_base + fl->q_norm_off); o->k_norm = (const float *)(c->w_base + fl->k_norm_off); o->rope = (const float *)(c->arena_base[fl->rope_arena] + fl->rope_tab_off) + (size_t)pos * 64u;
    o->k_cache = c->arena_base[fl->kv_arena] + fl->k_cache_off; o->v_cache = c->arena_base[fl->kv_arena] + fl->v_cache_off; memcpy(&o->eps, &fl->eps_bits, 4); memcpy(&o->scale, &fl->scale_bits, 4);
#ifdef SC3_QWEN4_QSA_BLOCKS
    if (pos + M > SC3_PPA_POS) o->list = (const uint32_t *)(o->work + SC3_PPE_LIST_AT(cap)); /* the indexer's lists */
#endif
    if ((rc = sc3_ppa_reset(o)) != 0) return rc;
#ifdef SC3_PP_PROF
    memset(c->pp_pf, 0, sizeof c->pp_pf);
#endif
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    rc = sc3_tok_phase(c, 51u);
    c->last_act_mode = 0u;
    uint64_t *out = (uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, cap)); out[0] = HAP_perf_get_qtimer_count() - t0; out[1] = 0u; memcpy(out + 2, c->pp_ticks, sizeof c->pp_ticks);
#ifdef SC3_PP_PROF
    { uint64_t *d = c->pp_gdn; memset(d, 0, sizeof c->pp_gdn); /* the space of a GDN layer's times: this layer has none */
      for (uint32_t t = 0; t < 8u; t++) for (uint32_t k = 1u; k < SC3_PPA_D_M; k++) d[k] += c->pp_pf[t][k];
      d[SC3_PPA_D_ALL] = out[0]; d[SC3_PPA_D_M] = M; d[SC3_PPA_D_IS] = 1u;
#ifdef SC3_QWEN4_QSA_BLOCKS
      d[SC3_PPA_D_BLOCKS] = o->nblocks; d[SC3_PPA_D_SLOTS] = o->nnews; d[SC3_PPA_D_WORDS] = o->nwords;
#endif
    }
#endif
    return rc;
}
#ifdef SC3_PP_PROF
_Static_assert(SC3_PPM_D_N >= 48u && SC3_PPA_D_IS == 47, "times of an attention layer's steps");
#endif
#endif
