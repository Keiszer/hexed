/* Included by sc3session_impl.c (SC3_PP_BATCH): the session side of sc3_pp_moe.h (job kind 48) and sc3_pp_gdn_layer.h (49), sc3_pp_hc.h (50), sc3_pp_fa.h (51). */
#ifdef SC3_PP_SMALL
#define SC3_QUICK (FEW_ASKED(SC3_FEW_QUICK) != 0u) /* a draft that wants no times by step: sc3_pp_use does not read them, and they need not be cleared or handed out */
#define SC3_COUNT_QUICK(c) do { if (SC3_QUICK) (c)->quick_steps++; } while (0)
#else
#define SC3_QUICK 0
#define SC3_COUNT_QUICK(c) ((void)0)
#endif
#ifdef SC3_PP_PROF
#define SC3_NO_TICKS 0 /* the times by part need them */
#else
#define SC3_NO_TICKS SC3_QUICK
#endif
#define SC3_PP_STALL 192000000ull /* 10 s without progress, in 19.2 MHz ticks */
#include "sc3_pp_calm.h"
static int sc3_pp_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_ppm *o = &c->ppm; uint64_t *tk = c->pp_ticks[tid], last; int rc;
    const int hmx = tid == SC3_PPM_HVX;
    if (hmx && (rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0) { sc3_ppm_fail(o, -42); return -42; }
    uint64_t t = last = HAP_perf_get_qtimer_count(); SC3_CALM_ON;
    for (;;) {
        const uint32_t kind = sc3_ppm_kind(o, tid);
#ifdef SC3_PP_PROF
        const uint64_t dma = o->th[tid].dma;
#endif
        rc = sc3_ppm_poll(o, r, tid);
        SC3_CALM(rc, last, sc3_ppm_fail(o, -38));
        const uint64_t n = HAP_perf_get_qtimer_count();
#ifdef SC3_PP_PROF
        { uint64_t *d = c->pp_pf[tid]; if (kind < 11u) { d[SC3_PPM_D_DMA + kind] += o->th[tid].dma - dma; if (rc == 0) { d[SC3_PPM_D_WAIT + kind] += n - t; if (kind == SC3_PPM_T_DEC) d[SC3_PPM_D_WHY + o->th[tid].why] += n - t; } } }
#endif
        tk[rc == 1 ? kind : SC3_PPM_T_WAIT] += n - t; t = n;
        if (rc == 1) { last = n; continue; }
        if (rc != 0) break;
        if (n - last > SC3_PP_STALL) sc3_ppm_fail(o, -38);
        SC3_YIELD(); asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
static int sc3_pp_moe_run(struct sc3_ctx *c, uint32_t layer, uint32_t M, uint32_t cap) {
    const struct sc3_header *hdr = c->hdr; const struct sc3_moe_layer *ml = (const struct sc3_moe_layer *)(c->w_base + hdr->moe_tab_off) + layer;
    struct sc3_ppm *o = &c->ppm; const uint32_t ex[3] = { ml->gate_desc, ml->up_desc, ml->down_desc }, sh[3] = { ml->shexp_gate_desc, ml->shexp_up_desc, ml->shexp_down_desc };
    const uint64_t st[3] = { ml->stride_gate, ml->stride_up, ml->stride_down }; int rc; uint64_t far;
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_P3_NWORKERS + 1u || SC3_P3_NWORKERS != 7u) return -38;
    if (ml->layout_tag != 1u || ml->topk != SC3_PPM_TOPK || ml->n_experts != 256u) return -77;
    SC3_E_MARK(c, 1);
#ifdef SC3_PP_SMALL
    const int part = SC3_QUICK && M <= SC3_MOEF_M && FEW_ON(SC3_FEW_EXPERTS); /* o only hands things on to moef, which reads no more of it than is written here */
    if (part) c->quick_steps++; else
#endif
    { memset(o, 0, sizeof *o); memset(c->pp_ticks, 0, sizeof c->pp_ticks); }
    SC3_E_MARK(c, 2);
    o->vtcm = c->vtcm_base; o->M = M; o->n_exp = ml->n_experts; o->deep = (c->pp_opt & SC3_PP_DEEP) != 0u;
    for (uint32_t s = 0; s < 2u; s++) for (uint32_t k = 0; k < 3u; k++) {
        const struct sc3_desc *d = &hdr->desc[s ? sh[k] : ex[k]];
        if (d->R != (k == 2u ? 2048u : 512u) || d->K != (k == 2u ? 512u : 2048u)) return -77;
        o->mode[s][k] = d->mode;
        if ((rc = sc3_moe_slice_va(c, d, 0, &o->base[s][k])) != 0) return rc;
        if (!s) { o->stride[k] = st[k]; if ((rc = sc3_moe_slice_va(c, d, (uint64_t)(o->n_exp - 1u) * st[k], &far)) != 0) return rc; if (far != o->base[0][k] + (uint64_t)(o->n_exp - 1u) * st[k]) return -77; }
    }
    { const struct sc3_desc *d = &hdr->desc[ml->router_desc]; if (d->R != 256u || d->K != 2048u) return -77; o->router_mode = d->mode; if ((rc = sc3_moe_slice_va(c, d, 0, &o->router)) != 0) return rc; }
    o->gate_vec = (const float *)(c->arena_base[ml->shexp_gate_arena] + ml->shexp_gate_vec_off);
    o->x = (const __fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr)); o->y = (__fp16 *)SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, cap, M)); o->ids = (uint32_t *)SC3_S_PTR(c, SC3_PP_IDS_OFF(hdr, cap)); o->wgt = (float *)SC3_S_PTR(c, SC3_PP_WGT_OFF(hdr, cap));
    uint8_t *w = (uint8_t *)SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap));
    o->probs = (float *)w; w += SC3_PP_AL(SC3_PPM_PROBS_B(cap)); o->shw = (float *)w; w += SC3_PP_AL(cap * 4u); o->list = (uint32_t *)w; w += SC3_PP_AL(cap * 36u); o->where = (uint32_t *)w; w += SC3_PP_AL(cap * 36u);
    o->pass = (struct sc3_ppm_pass *)w; w += SC3_PP_AL(SC3_PPM_MAX_PASS(cap) * sizeof(struct sc3_ppm_pass)); o->rows = (__fp16 *)w; w += (uint64_t)cap * (SC3_PP_IS_LEAN(hdr) ? 32768u : 36864u); o->lean = SC3_PP_IS_LEAN(hdr);
    if ((uint64_t)(w - (uint8_t *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr))) > SC3_PP_BYTES(cap, hdr->ma_flags)) return -77;
#ifdef SC3_PP_SMALL
    if (M <= SC3_MOEF_M && FEW_ON(SC3_FEW_EXPERTS)) { /* a draft to check: multiplied directly, if the layer's formats leave room (sc3_moe_few.h) */
        struct sc3_moef *f = &c->moef; f->vtcm = c->vtcm_base; f->vtcm_size = c->vtcm_size; f->M = M; f->n_exp = o->n_exp; f->gate_vec = o->gate_vec; f->x = o->x; f->y = o->y; f->router = o->router; f->carry = (uint64_t)(uintptr_t)c->carry_want;
        f->mode[SC3_MOEQ_ROUTER] = o->router_mode; for (uint32_t k = 0; k < 3u; k++) { f->mode[SC3_MOEQ_GATE + k] = o->mode[0][k]; f->mode[SC3_MOEQ_SH_GATE + k] = o->mode[1][k]; f->base[k] = o->base[0][k]; f->sh[k] = o->base[1][k]; f->stride[k] = o->stride[k]; }
        if (sc3_moef_ok(f)) {
            c->tight_steps += f->tight;
            if (FEW_ASKED(SC3_FEW_CODE)) sc3_moef_code(f, 0u);
            SC3_E_MARK(c, 3); sc3_moef_reset(f); SC3_E_MARK(c, 4); const uint64_t t1 = HAP_perf_get_qtimer_count(); if (!c->pp_awake) sc3_moe_pool_wake(c);
            _Static_assert(SC3_MOEF_CARRY_AT == SC3_PPH_CARRY_AT && SC3_MOEF_CARRY_U == SC3_PPH_CARRY_U && SC3_MOEF_CARRY_U * SC3_MOEF_UNIT_B == SC3_PPH_CARRY_B, "what the experts load for the next mix");
            rc = sc3_tok_phase(c, 47u); c->carry_have = rc == 0 && f->carry ? c->carry_want : NULL; c->carry_units = f->carry_u; if (!c->pp_awake) atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
            c->last_act_mode = 0u; memcpy(o->ids, f->ids, (size_t)M * 32u); memcpy(o->wgt, f->wgt, (size_t)M * 32u);
            const uint64_t all = HAP_perf_get_qtimer_count() - t1; if (!SC3_QUICK) { uint64_t *out = (uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, cap)); memset(out, 0, 16u + sizeof c->pp_ticks); out[0] = all; out[1] = f->ne; }
#ifdef SC3_PP_INT
#ifdef SC3_PP_PROF
            { uint64_t *d = c->pp_exp; memset(d, 0, sizeof c->pp_exp); d[0] = all; d[1] = 1000u; /* then by step: work summed, the longest, waiting for others, for transfers */
                for (uint32_t s = 0; s < SC3_MOEO_NSTEP; s++) for (uint32_t t = 0; t < 8u; t++) { const uint64_t *p = f->pf[t][s]; d[2u + 4u * s] += p[0]; if (p[0] > d[3u + 4u * s]) d[3u + 4u * s] = p[0]; d[4u + 4u * s] += p[1]; d[5u + 4u * s] += p[2]; }
              _Static_assert(2u + 4u * SC3_MOEO_NSTEP == 26u && SC3_PPM_D_N == 48u, "the columns from 26 on"); /* formats, experts; 28 on: pk; 44: pq */
              d[26] = (uint64_t)f->mode[SC3_MOEQ_GATE] | (uint64_t)f->mode[SC3_MOEQ_UP] << 10 | (uint64_t)f->mode[SC3_MOEQ_DOWN] << 20; d[27] = f->ne;
              for (uint32_t t = 0; t < 8u; t++) { const uint64_t *k = &f->pk[t][0][0][0][0]; for (uint32_t i = 0; i < 16u; i++) d[28u + i] += k[i]; for (uint32_t i = 0; i < 3u; i++) d[44u + i] += f->pq[t][i]; } }
#endif
            c->few_users[0]++; for (uint32_t e = 0; e < f->ne; e++) c->few_users[f->users[e]]++;
#endif
            SC3_E_MARK(c, 0); return rc; }
    }
#ifdef SC3_PP_SMALL_SWITCH
    if (part) { sc3_few_off &= ~SC3_FEW_QUICK; rc = sc3_pp_moe_run(c, layer, M, cap); sc3_few_off |= SC3_FEW_QUICK; return rc; } /* the way for whole batches needs the rest cleared */
#endif
#endif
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
    uint64_t t = last = HAP_perf_get_qtimer_count(); SC3_CALM_ON;
    for (;;) {
        rc = sc3_ppl_poll(o, r, tid);
        SC3_CALM(rc, last, sc3_ppl_fail(o, -38));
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
        SC3_YIELD(); asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
#ifdef SC3_PP_SMALL
    const int loads = 1; /* sc3_pp_mat_few.h: the thread of the matrix unit has transfers, too */
#else
    const int loads = !hmx;
#endif
    if (rc < 0 && loads && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
_Static_assert(2u * SC3_PPL_N <= SC3_PPM_T_N, "times of a GDN layer");
/* history and state of slot 0, as a prompt read one token at a time leaves them */
static int sc3_pp_gdn_run(struct sc3_ctx *c, uint32_t layer, uint32_t M, uint32_t cap) {
    const struct sc3_header *hdr = c->hdr; const struct sc3_gdn_layer *gl = (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off) + layer; struct sc3_ppl *o = &c->ppl; int rc;
    const struct sc3_desc *di = &hdr->desc[gl->qkvz_desc], *db = &hdr->desc[gl->ba_desc], *dy = &hdr->desc[gl->ssm_out_desc];
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_P3_NWORKERS + 1u || SC3_P3_NWORKERS != 7u) return -38;
    if (di->K != 2048u || di->R != 12288u || db->K != 2048u || db->R != 64u || db->mode != SC3_MODE_BF16_PROBE || dy->K != 4096u || dy->R != 2048u) return -77;
    SC3_E_MARK(c, 1); SC3_COUNT_QUICK(c); memset(o, 0, SC3_QUICK ? offsetof(struct sc3_ppl, u) : sizeof *o); /* quick: the phases' own resets do the rest; from the second phase on they find what the one before has left in any case */ if (!SC3_NO_TICKS) memset(c->pp_ticks, 0, sizeof c->pp_ticks);
    SC3_E_MARK(c, 2);
    if ((rc = sc3_moe_slice_va(c, di, 0, &o->in_w)) != 0 || (rc = sc3_moe_slice_va(c, dy, 0, &o->out_w)) != 0) return rc;
    o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->x = (const __fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr)); o->y = (__fp16 *)SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, cap, M)); o->in_mode = di->mode; o->out_mode = dy->mode;
    o->ba = (const uint16_t *)sc3_w_ptr(c, db); o->conv = (const float *)(c->arena_base[gl->conv1d_arena] + gl->conv1d_off);
    o->dt = (const float *)(c->w_base + gl->dt_bias_off); o->a = (const float *)(c->w_base + gl->ssm_a_off); o->norm = (const float *)(c->w_base + gl->ssm_norm_off); memcpy(&o->eps, &gl->eps_bits, 4);
    uint8_t *b = c->arena_base[gl->state_arena]; o->ring = (float *)(b + gl->ring_off); o->state = (float *)(b + gl->state_off); o->work = (uint8_t *)SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap));
    if (SC3_PP_WORK_OFF(hdr, cap) + (SC3_PP_IS_LEAN(hdr) && !SC3_PPG_SMALL(M) ? SC3_PPL_WORK(cap) - (uint64_t)cap * 8192u : SC3_PPL_WORK(M)) > SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(cap, hdr->ma_flags)) return -77;
#ifdef SC3_PP_PROF
    memset(c->pp_pf, 0, sizeof c->pp_pf); o->pf = c->pp_pf; const uint64_t before = HAP_perf_get_qtimer_count();
#endif
#if defined SC3_PP_SMALL && defined SC3_QWEN4_GDN_LAZY
    struct sc3_gdn_lazy *const lz = c->draft_on ? sc3_gdn_lazy_of(c, gl) : NULL;
    if (lz) { o->keep = c->draft_conv + (size_t)layer * 11u * 8192u; o->past = lz; o->next = c->gdn_side[layer] ? lz - hdr->gdn_n_layers : lz + hdr->gdn_n_layers; }
#endif
#ifdef SC3_PP_SMALL
    o->carry = (uint64_t)(uintptr_t)c->ahead_want;
    if (c->draft_on && FEW_ASKED(SC3_FEW_TOPS)) o->in_top = sc3_tops_of(c, layer, di->mode, o->in_w, &o->in_top_have);
#endif
    o->lean = SC3_PP_IS_LEAN(hdr); SC3_E_MARK(c, 3); if ((rc = sc3_ppl_reset(o)) != 0) return rc;
    SC3_E_MARK(c, 4);
#ifdef SC3_PP_SMALL
    if (c->draft_on) { qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)o->x, (qurt_size_t)M * 4096u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        /* the state step stores its results there by DMA and the small output matrix reads them through the cache: no line of an earlier layer, or of an earlier check with another number of tokens (then it can be
         * a written one), may be left. Forgotten until 2026-12-26: with prompt batches of 4,096 every long answer went another way */
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)o->gated, (qurt_size_t)M * 8192u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); } /* the mix before has emptied the cache at its start and wrote only x and the gates since */
    else
#endif
    sc3_ppl_flush(); /* x moves by DMA; and the state, which one token at a time moves by DMA only, must not be in the cache either */
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    if (!c->pp_awake)
    sc3_moe_pool_wake(c);
#ifdef SC3_PP_SMALL
    _Static_assert(SC3_PPL_NEXT_AT == SC3_PPH_CARRY_AT && SC3_PPL_NEXT_B * SC3_PPH_CARRY_U == SC3_PPH_CARRY_B && SC3_PPL_NEXT_U <= SC3_PPH_CARRY_U && SC3_PPL_HVX == SC3_PPH_HVX, "what a GDN layer loads for the next mix");
    c->ahead_due = o->carry && o->carry_on; rc = sc3_tok_phase(c, 49u); if (o->in_top) sc3_tops_done(c, layer, o->in_w, o->in_top_have, rc == 0 && o->few_in); c->ahead_have = rc == 0 && c->ahead_due ? c->ahead_want : NULL;
#else
    rc = sc3_tok_phase(c, 49u);
#endif
    if (!c->pp_awake)
    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
    c->last_act_mode = 0u;
#if defined SC3_PP_SMALL && defined SC3_QWEN4_GDN_LAZY
    if (lz && rc == 0) { lz->n = 0u; c->gdn_side[layer] ^= 1u; } /* the state has them now */
#endif
#ifdef SC3_PP_SMALL
    if (!c->draft_on) /* the mix that follows empties the cache first */
#endif
    sc3_ppl_flush(); /* the state is back in memory, as one token at a time expects it */
    const uint64_t all = HAP_perf_get_qtimer_count() - t0; if (!SC3_QUICK) { uint64_t *out = (uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, cap)); out[0] = all; out[1] = 0u; memcpy(out + 2, c->pp_ticks, sizeof c->pp_ticks); }
#ifdef SC3_PP_PROF
    { uint64_t *d = c->pp_gdn; memset(d, 0, sizeof c->pp_gdn); for (uint32_t t = 0; t < 8u; t++) for (uint32_t k = 1; k < SC3_PPL_D_PRE; k++) d[k] += c->pp_pf[t][k]; d[SC3_PPL_D_ALL] = all; d[SC3_PPL_D_PRE] = t0 - before; for (uint32_t t = 0; t < SC3_PPL_HVX; t++) d[SC3_PPL_D_STATE] += c->pp_pf[t][SC3_PPL_D_STATE]; }
#endif
    SC3_E_MARK(c, 0); return rc;
}
#ifdef SC3_QWEN4_HC
static inline __attribute__((always_inline)) int sc3_pp_hc_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_pph *o = &c->pph; uint64_t *tk = c->pp_ticks[tid], last; int rc; const int hmx = tid == SC3_PPH_HVX && o->x;
#ifdef SC3_PP_SMALL_SWITCH
    if (c->code_next && (c->code_next != SC3_CODE_GDN || FEW_ASKED(SC3_FEW_GDN_CODE))) sc3_code_ahead(c->code_next, tid);
#endif
    if (hmx && (rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0) { sc3_pph_fail(o, -42); return -42; }
    uint64_t t = last = HAP_perf_get_qtimer_count(); SC3_CALM_ON;
    for (;;) {
        rc = sc3_pph_poll(o, r, tid);
        SC3_CALM(rc, last, sc3_pph_fail(o, -38));
        const uint32_t p = sc3_pph_kind(o, tid); const uint64_t n = HAP_perf_get_qtimer_count();
        if (p < SC3_PPH_N) tk[rc == 1 ? p : SC3_PPH_N + p] += n - t;
        t = n;
        if (rc == 1) { last = n; continue; }
        if (rc != 0) break;
        if (n - last > SC3_PP_STALL) sc3_pph_fail(o, -38);
        SC3_YIELD(); asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
_Static_assert(2u * SC3_PPH_N <= SC3_PPM_T_N, "times of a mix");
#ifdef SC3_PP_SMALL
/* what sc3_pp_hc_few.inc keeps for this site; made by its first mix for a few tokens (about half a millisecond, 170 KB). NULL: that way is off, or not for this site, or there is no memory */
static const uint8_t *sc3_pp_hc_keep(struct sc3_ctx *c, const struct sc3_hc_site *hs) {
    const uint32_t i = (uint32_t)(hs - (const struct sc3_hc_site *)(c->w_base + c->hdr->hc_tab_off)); struct sc3_pph *o = &c->pph;
    if (o->M > SC3_PP_SMALL_M || !FEW_ON(SC3_FEW_MIX2) || i >= SC3_PP_KEEP_N) return NULL;
    if (c->hc_keep[i] || c->hc_keep_none) return c->hc_keep[i];
    uint8_t *k = memalign(128, SC3_PPH_KEEP_B); int rc = -38;
    if (k && sc3_main_hvx_enter(c) == 0) { rc = sc3_pph_keep(o, k); sc3_main_hvx_exit(c); }
    if (rc) { free(k); if (rc != -77) c->hc_keep_none = 1u; /* -77: not for this site */ FARF(ERROR, "sc3: no kept factors for mix %u: %d", i, rc); return NULL; }
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)k, SC3_PPH_KEEP_B, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); /* transfers read it */
    return c->hc_keep[i] = k;
}
#endif
#ifdef SC3_PP_SMALL
/* the units that a GDN layer asked for (SC3_FEW_AHEAD) and no mix waited for */
static int sc3_ahead_drain(struct sc3_ctx *c) { c->ahead_due = 0u; c->ahead_have = NULL; return sc3_tok_phase(c, 56u); }
#endif
/* inputs of M tokens at the batch area's X from res and, when y is given, the block before; hs NULL: only add y. The pool is awake */
static int sc3_pp_hc_run(struct sc3_ctx *c, const struct sc3_hc_site *hs, float *res, float *inj, const __fp16 *y, uint32_t M, uint32_t cap) {
    struct sc3_pph *o = &c->pph; int rc;
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_P3_NWORKERS + 1u || SC3_P3_NWORKERS != 7u) return -38;
    SC3_E_MARK(c, 1); SC3_COUNT_QUICK(c); memset(o, 0, SC3_QUICK ? offsetof(struct sc3_pph, err) : sizeof *o); /* quick: sc3_pph_reset clears the rest */ if (!SC3_NO_TICKS) memset(c->pp_ticks, 0, sizeof c->pp_ticks);
    SC3_E_MARK(c, 2);
    o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->res = res; o->inj = inj; o->y = y;
    if (hs) { const uint8_t *w = c->arena_base[hs->arena]; o->down = w + hs->down_off; o->up = w + hs->up_off; o->gamma = (const float *)(w + hs->gamma_off); o->groups = hs->groups; o->up_mode = hs->reserved[0] ? hs->reserved[0] : 670u; memcpy(&o->eps, &hs->eps_bits, 4); o->x = (__fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(c->hdr)); }
    o->far = !hs && y && M > 8u && (c->pp_opt & SC3_PP_ADD_DMA) != 0u; /* not for drafts, whose rings may hold transfers of the next step */
#ifdef SC3_PP_SMALL
    { const uint8_t *have = c->carry_have; c->carry_have = NULL; if (hs) { o->keep = sc3_pp_hc_keep(c, hs); o->carried = have && have == o->down ? c->carry_units : 0u; }
      if (hs && c->ahead_have && c->ahead_have == o->down) { o->carried = SC3_PPL_NEXT_U; o->late = 1u; } }
#endif
    SC3_E_MARK(c, 3); if ((rc = sc3_pph_reset(o)) != 0) return rc;
#ifdef SC3_PP_SMALL
    if (c->ahead_due && !o->late && (rc = sc3_ahead_drain(c)) != 0) return rc; /* this mix goes another way: the rings must be empty */
    c->ahead_steps += o->late; c->ahead_have = NULL;
#endif
    SC3_E_MARK(c, 4);
#ifdef SC3_PP_PROF
    memset(c->pp_pf, 0, sizeof c->pp_pf); o->pf = c->pp_pf; const uint64_t before = HAP_perf_get_qtimer_count();
#endif
#ifdef SC3_PP_SMALL
    /* A draft: emptying the cache throws out code and tables, too, 80 times a check. It is needed only around steps that reach the shared work space both by DMA and through the cache
     * (draft_on 1: at the start, after the engram step and, without SC3_FEW_ATT_CLEAN, before and after attention); otherwise what this mix moves by DMA is enough. */
    if (hs && c->draft_on == 2u && FEW_ON(SC3_FEW_MIX)) {
#ifdef SC3_PP_INT
        if (!o->few || !FEW_ON(SC3_FEW_EXPERTS)) /* sc3_pp_hc_few.inc reaches the residuals by DMA only; the steps in between do not touch them, and inj never leaves the cache's side. (The experts' bit off: cleaned, to compare) */
#endif
        { qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)res, (qurt_size_t)M * 32768u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)inj, (qurt_size_t)M * 128u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); }
        if (y) qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)y, (qurt_size_t)M * 4096u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    } else
#endif
    if (hs || o->far) qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE); /* the residuals move by DMA; others read and write them through the cache */
#ifdef SC3_PP_SMALL_SWITCH
    c->code_steps += c->code_next == SC3_CODE_GDN && FEW_ASKED(SC3_FEW_GDN_CODE);
    if (c->code_next && FEW_ASKED(SC3_FEW_STEPS)) sc3_code_ahead(SC3_CODE_MIX, 0u); /* now that nothing is thrown out any more */
#endif
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    rc = sc3_tok_phase(c, 50u);
#ifdef SC3_PP_SMALL
    if (rc == 0) c->ahead_due = 0u;
#endif
    if (hs) c->last_act_mode = 0u;
    const uint64_t all = HAP_perf_get_qtimer_count() - t0; if (!SC3_QUICK) { uint64_t *out = (uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(c->hdr, cap)); out[0] = all; out[1] = 0u; memcpy(out + 2, c->pp_ticks, sizeof c->pp_ticks); }
#ifdef SC3_PP_PROF
    if (hs) { uint64_t *d = c->pp_hcs; d[SC3_PPH_D_ALL] += all; d[SC3_PPH_D_COUNT]++; d[SC3_PPH_D_FLUSH] += t0 - before; d[SC3_PPH_D_M] = M;
        for (uint32_t t = 0; t < 8u; t++) { for (uint32_t p = 0; p < 4u; p++) { uint64_t *e = d + (t == SC3_PPH_HVX ? SC3_PPH_D_HMX : SC3_PPH_D_WORK) + p; e[0] += c->pp_ticks[t][p]; e[4] += c->pp_ticks[t][SC3_PPH_N + p]; }
            for (uint32_t k = SC3_PPH_D_LOAD; k < SC3_PPH_D_M; k++) d[k] += c->pp_pf[t][k];
            d[SC3_PPH_D_PLACED] += c->pp_pf[t][SC3_PPH_D_PLACED]; } }
#endif
    SC3_E_MARK(c, 0); return rc;
}
#endif
#ifdef SC3_QWEN4_FA_OPT
static int sc3_pp_fa_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_ppa *o = &c->ppa; uint64_t *tk = c->pp_ticks[tid], last; int rc; const int hmx = tid == SC3_PPA_HVX;
    if (hmx && (rc = HAP_compute_res_hmx_lock(c->vtcm_rctx)) != 0) { sc3_ppa_fail(o, -42); return -42; }
    uint64_t t = last = HAP_perf_get_qtimer_count(); SC3_CALM_ON;
    for (;;) {
#ifdef SC3_PP_PROF
        const uint64_t dma = o->th[tid].dma;
#endif
        rc = sc3_ppa_poll(o, r, tid);
        SC3_CALM(rc, last, sc3_ppa_fail(o, -38));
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
        SC3_YIELD(); asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
#ifdef SC3_PXF
    const int loads = 1; /* sc3_pp_mat_few.h: the thread of the matrix unit has transfers, too */
#else
    const int loads = !hmx;
#endif
    if (rc < 0 && loads && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
_Static_assert(SC3_PPA_N < SC3_PPM_T_N, "times of an attention layer");
/* M tokens from pos on, X to Y; the pool is awake. The caller checked the positions; all rows are visible until SC3_PPA_POS */
static int sc3_pp_fa_run(struct sc3_ctx *c, uint32_t layer, uint32_t pos, uint32_t M, uint32_t cap, uint32_t only_kv) {
    const struct sc3_header *hdr = c->hdr; const struct sc3_fa_layer *fl = (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + layer; struct sc3_ppa *o = &c->ppa; int rc;
    const uint32_t id[4] = { fl->wq_desc, fl->wk_desc, fl->wv_desc, fl->wo_desc }; static const uint32_t K[4] = { 2048u, 2048u, 2048u, 4096u }, R[4] = { 8192u, 512u, 512u, 2048u };
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_P3_NWORKERS + 1u || SC3_P3_NWORKERS != 7u) return -38;
    if (fl->n_head != 16u || fl->n_kv_head != 2u || fl->head_dim != 256u || fl->n_rot != 64u || SC3_PP_WORK_OFF(hdr, cap) + SC3_PPA_WORK(cap, SC3_PP_IS_LEAN(hdr)) > SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(cap, hdr->ma_flags)) return -77;
    SC3_COUNT_QUICK(c); memset(o, 0, SC3_QUICK ? offsetof(struct sc3_ppa, err) : sizeof *o); /* quick: sc3_ppa_reset and the matrices' own resets do the rest, but for the list */
#ifdef SC3_QWEN4_QSA_BLOCKS
    o->list = NULL;
#endif
    if (!SC3_NO_TICKS) memset(c->pp_ticks, 0, sizeof c->pp_ticks);
    for (uint32_t i = 0; i < 4u; i++) { const struct sc3_desc *d = &hdr->desc[id[i]]; if (d->K != K[i] || d->R != R[i]) return -77; o->mode[i] = d->mode; if ((rc = sc3_moe_slice_va(c, d, 0, &o->w[i])) != 0) return rc; }
    o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->pos = pos; o->seq_max = fl->kv_seq_max; o->x = (const __fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr)); o->y = (__fp16 *)SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, cap, M)); o->work = (uint8_t *)SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap));
    o->lean = SC3_PP_IS_LEAN(hdr); o->near = o->work + SC3_PPE_LIST_END(cap, o->lean); if (SC3_PP_WORK_OFF(hdr, cap) + SC3_PPE_LIST_END(cap, o->lean) + 7ull * SC3_PPA_NEAR_B > SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(cap, hdr->ma_flags)) return -77; /* behind the lists */
    o->only_kv = only_kv; o->direct = (c->pp_opt & SC3_PP_DIRECT) != 0u; o->table = o->direct && (c->pp_opt & SC3_PP_KV_TABLE) != 0u; o->two = (c->pp_opt & SC3_PP_SOFT_TWO) != 0u; o->help = (c->pp_opt & SC3_PP_HELP) != 0u && SC3_PP_WORK_OFF(hdr, cap) + SC3_PPE_LIST_END(cap, o->lean) + 8ull * SC3_PPA_NEAR_B <= SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(cap, hdr->ma_flags); /* room for one more thread */
    o->q_norm = (const float *)(c->w_base + fl->q_norm_off); o->k_norm = (const float *)(c->w_base + fl->k_norm_off); o->rope = (const float *)(c->arena_base[fl->rope_arena] + fl->rope_tab_off) + (size_t)pos * 64u;
    o->k_cache = c->arena_base[fl->kv_arena] + fl->k_cache_off; o->v_cache = c->arena_base[fl->kv_arena] + fl->v_cache_off; o->kinds = fl->kv_type; memcpy(&o->eps, &fl->eps_bits, 4); memcpy(&o->scale, &fl->scale_bits, 4);
#ifdef SC3_QWEN4_QSA_BLOCKS
    if (pos + M > SC3_PPA_POS && !only_kv) o->list = (const uint32_t *)(o->work + SC3_PPE_LIST_AT(cap, o->lean)); /* the indexer's lists */
#endif
    if ((rc = sc3_ppa_reset(o)) != 0) return rc;
#ifdef SC3_PP_PROF
    memset(c->pp_pf, 0, sizeof c->pp_pf);
#endif
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    rc = sc3_tok_phase(c, 51u);
    c->last_act_mode = 0u;
    uint64_t *out = (uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, cap)); if (!SC3_NO_TICKS) { out[0] = HAP_perf_get_qtimer_count() - t0; out[1] = 0u; memcpy(out + 2, c->pp_ticks, sizeof c->pp_ticks); }
#ifdef SC3_PP_PROF
    { uint64_t *d = c->pp_gdn; memset(d, 0, sizeof c->pp_gdn); /* the space of a GDN layer's times: this layer has none */
      for (uint32_t t = 0; t < 8u; t++) for (uint32_t k = 1u; k < SC3_PPA_D_M; k++) d[k] += c->pp_pf[t][k];
      d[SC3_PPA_D_ALL] = out[0]; d[SC3_PPA_D_M] = M; d[SC3_PPA_D_IS] = 1u;
#ifdef SC3_QWEN4_QSA_BLOCKS
      d[SC3_PPA_D_BLOCKS] = o->nblocks; d[SC3_PPA_D_SLOTS] = o->nnews; d[SC3_PPA_D_WORDS] = o->nwords;
      if (o->list && layer < SC3_PP_PICKS_N) { uint16_t *q = (uint16_t *)SC3_S_PTR(c, SC3_PP_PICKS_OFF(hdr, cap)) + (size_t)layer * cap * 512u; const HVX_Vector *v = (const HVX_Vector *)o->list; HVX_Vector *w = (HVX_Vector *)q;
        for (uint32_t i = 0; i < M * 8u; i++) w[i] = Q6_Vh_vpacke_VwVw(v[2u * i + 1u], v[2u * i]);
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)q, (qurt_size_t)M * 1024u, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE); }
#endif
    }
#endif
    return rc;
}
#ifdef SC3_PP_PROF
_Static_assert(SC3_PPM_D_N >= 48u && SC3_PPA_D_IS == 47, "times of an attention layer's steps");
#endif
#endif
#ifdef SC3_PP_SMALL
/* the experts of a few tokens: thread 7 holds the matrix unit when the shared expert goes through it */
static int sc3_pp_moef_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
#ifdef SC3_MOEU
    struct sc3_moef *o = &c->moef; int none = 0; const int hmx = tid == 7u && o->unit, no = hmx ? HAP_compute_res_hmx_lock(c->vtcm_rctx) : 0;
    if (no) (void)atomic_compare_exchange_strong(&o->sync.err, &none, -42); /* seen by all at the first meeting point */
    const int rc = sc3_moef_run(o, r, tid); if (hmx && !no) HAP_compute_res_hmx_unlock(c->vtcm_rctx); return rc;
#else
    return sc3_moef_run(&c->moef, r, tid);
#endif
}
#endif
