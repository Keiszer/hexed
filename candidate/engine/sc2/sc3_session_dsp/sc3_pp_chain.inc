/* Whole layers for a batch of prompt tokens (SC3_PP_BATCH). Included by sc3session_impl.c after sc3_pp_session.inc.
 * Every step takes the batch as a whole; past position 2,048 the indexer and attention go two tokens at a time, with the buffers of sc3_chain_run_pair. A block's results stay at Y until the next mix adds them to the residuals. Residuals stay in memory in single precision. Same order of effects as reading the tokens one by one. */
#define SC3_PP_LAP(k) do { const uint64_t q_ = HAP_perf_get_qtimer_count(); tk[k] += (uint32_t)(q_ - t0); t0 = q_; } while (0)
/* adds the last step's times to those of its stage (SC3_CHAIN_TICKS_OFF's order): the step, HMX at work, the seven vector threads at work, times counted.
 * nw kinds from w on are waiting. Without work of thread 7 on HMX its time is not counted as such. */
__attribute__((noinline)) static void sc3_pp_use(struct sc3_ctx *c, uint32_t stage, uint32_t cap, uint32_t w, uint32_t nw) {
#ifdef SC3_PP_SMALL
    if (FEW_ASKED(SC3_FEW_QUICK)) return;
#endif
    uint64_t *u = c->pp_use[stage]; u[0] += *(const uint64_t *)SC3_S_PTR(c, SC3_PP_TICKS_OFF(c->hdr, cap)); u[3]++;
    for (uint32_t t = 0; t < 8u; t++) for (uint32_t k = 0; k < SC3_PPM_T_N; k++) if (k - w >= nw && !(stage == 1u && t == SC3_PP_VEC && k != SC3_PPX_T_HMX)) u[t == SC3_PP_VEC ? 1 : 2] += c->pp_ticks[t][k];
}
#ifdef SC3_PP_SMALL_SWITCH 
#define SC3_CODE_NEXT(c, step) (void)((c)->code_next = (c)->draft_on && (FEW_ASKED(SC3_FEW_STEPS) || ((step) == SC3_CODE_GDN && FEW_ASKED(SC3_FEW_GDN_CODE))) ? (uint32_t)(step) : 0u)
#else
#define SC3_CODE_NEXT(c, step) (void)0
#endif
struct sc3_pp_chain { float *res, *eng, *inj; __fp16 *x, *y; float *px[2], *py[2]; };
static int sc3_pp_chain_run(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t M, uint32_t cap, uint32_t *at) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_chain_layer *cl = (const struct sc3_chain_layer *)(c->w_base + hdr->chain_tab_off) + first;
    const struct sc3_hc_site *ht = (const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off);
    uint8_t *t1 = (uint8_t *)(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr)));
    uint8_t *aw[2] = { (uint8_t *)(SC3_S_PTR(c, SC3_GDN_TOK_WS_OFF(hdr, 0))), (uint8_t *)(SC3_S_PTR(c, SC3_GDN_TOK_WS_OFF(hdr, 1))) };
    float *qn[2] = { (float *)(SC3_S_PTR(c, hdr->raw_act_off)), (float *)(SC3_S_PTR(c, SC3_FA_TOK_QN_OFF(hdr))) };
    const struct sc3_pp_chain b = {
        .res = (float *)SC3_S_PTR(c, SC3_PP_RES_OFF(hdr, cap)), .eng = (float *)SC3_S_PTR(c, SC3_PP_ENG_OFF(hdr, cap)), .inj = (float *)SC3_S_PTR(c, SC3_PP_INJ_OFF(hdr, cap)),
        .x = (__fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr)), .y = (__fp16 *)SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, cap, M)),
        .px = { (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off)), (float *)(t1 + SC3_HC_TOK_X) }, .py = { (float *)(SC3_S_PTR(c, hdr->raw_out_off)), (float *)(SC3_S_PTR(c, SC3_CHAIN_TOK_Y_OFF(hdr))) } };
    const float *const cx[2] = { b.px[0], b.px[1] };
    const __fp16 *y = NULL; /* results not yet added */
    uint32_t *tk = (uint32_t *)(SC3_S_PTR(c, SC3_CHAIN_TICKS_OFF(hdr)));
    for (uint32_t i = 0; i < n; i++, cl++, tk += SC3_CHAIN_STAGES) {
        uint64_t t0 = HAP_perf_get_qtimer_count(); int rc;
        *at = first + i; memset(tk, 0, SC3_CHAIN_STAGES * 4u);
#ifdef SC3_QWEN4_PLE
        if (cl->kind == SC3_CHAIN_GDN && (cl->flags & SC3_CHAIN_F_PLE)) {
            if (y) { if ((rc = sc3_pp_hc_run(c, NULL, b.res, b.inj, y, M, cap)) != 0) return rc; sc3_pp_use(c, 0u, cap, SC3_PPH_N, SC3_PPH_N); }
            y = NULL; SC3_PP_LAP(0);
#ifdef SC3_ROWS_WAIT
            if ((rc = sc3_rows_wait(c, b.eng, (size_t)M * SC3_PP_ENG_B(hdr->ma_flags))) != 0) return rc;
#endif
            if ((rc = sc3_pp_engram_run(c, b.eng, b.res, M, cap)) != 0) return rc;
            sc3_pp_use(c, 1u, cap, SC3_PPX_T_WAIT, 1u);
            SC3_PP_LAP(1);
#ifdef SC3_PP_SMALL
            if (c->draft_on) c->draft_on = 1u;
#endif
        }
#endif
#ifdef SC3_PP_SMALL
        if (c->draft_on && cl->kind != SC3_CHAIN_GDN && !FEW_ASKED(SC3_FEW_ATT_CLEAN)) c->draft_on = 1u; /* else as it is: 1 before the first mix and behind the engram step */
#endif
        SC3_CODE_NEXT(c, cl->kind == SC3_CHAIN_GDN ? SC3_CODE_GDN : SC3_CODE_ATT);
        if ((rc = sc3_pp_hc_run(c, &ht[cl->hc_attn], b.res, b.inj, y, M, cap)) != 0) return rc;
#ifdef SC3_PP_SMALL
        if (c->draft_on) c->draft_on = 2u;
#endif
#ifdef SC3_DFLASH2
        if (SC3_CHAIN_TAP(cl->flags) && !sc3_df2_no_tap && (rc = sc3_df2_tap_batch(c, SC3_CHAIN_TAP(cl->flags) - 1u, pos, M, b.x)) != 0) return rc;
#endif
        sc3_pp_use(c, 0u, cap, SC3_PPH_N, SC3_PPH_N); SC3_PP_LAP(0);
        const uint32_t bare = i + 1u == n && (c->pp_opt & SC3_PP_NO_RESULT) != 0u; /* what comes out of this layer nobody asks for */
        if (cl->kind == SC3_CHAIN_GDN) {
#ifdef SC3_PP_SMALL /* the mix behind this layer, as below for the one behind the experts */
            c->ahead_want = M <= SC3_PP_SMALL_M && c->draft_on && FEW_ASKED(SC3_FEW_AHEAD) && FEW_ON(SC3_FEW_MIX2) && cl->hc_ffn < SC3_PP_KEEP_N && c->hc_keep[cl->hc_ffn] ? c->arena_base[ht[cl->hc_ffn].arena] + ht[cl->hc_ffn].down_off : NULL;
#endif
            if ((rc = sc3_pp_gdn_run(c, cl->attn, M, cap)) != 0) return rc;
            sc3_pp_use(c, 2u, cap, SC3_PPL_N, SC3_PPL_N);
#ifdef SC3_PP_PROF
            if (i < 40u) memcpy(c->pp_gdns[i], c->pp_gdn, sizeof c->pp_gdn);
#endif
            SC3_PP_LAP(2);
        } else {
#ifdef SC3_QWEN4_QSA_BLOCKS /* past 2,048 with the indexer's lists for every token */
            const int whole = pos + M <= SC3_PPA_POS || ((cl->flags & SC3_CHAIN_F_INDEXER) && pos + M <= SC3_PPA_POOLS * 4u && (uint64_t)c->vtcm_size >= SC3_PPA_VTCM);
#else
            const int whole = pos + M <= SC3_PPA_POS; /* later the indexer selects rows, token by token: attention in pairs then */
#endif
            if (whole && (cl->flags & SC3_CHAIN_F_INDEXER)) { if ((rc = sc3_pp_idx_run(c, cl->attn, pos, M, cap, bare)) != 0) return rc; sc3_pp_use(c, 1u, cap, SC3_PPX_T_WAIT, 1u); SC3_PP_LAP(1); }
            for (uint32_t t = 0; !whole && t < M; t += 2u) {
                if (sc3_main_hvx_enter(c) != 0) return -38;
                for (uint32_t k = 0; k < 2u; k++) sc3_pp_to_sf(b.px[k], b.x + (size_t)(t + k) * 2048u);
                sc3_main_hvx_exit(c);
                if (cl->flags & SC3_CHAIN_F_INDEXER) {
#ifdef SC3_QWEN4_QSA_OPT
                    c->qsa_no_scores = 1u;
#endif
                    rc = sc3_qsa_run_pair(c, (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off) + cl->attn, pos + t, cx, qn);
#ifdef SC3_QWEN4_QSA_OPT
                    c->qsa_no_scores = 0u;
#endif
                    if (rc) return rc;
                    SC3_PP_LAP(1);
                } else if ((rc = sc3_tok_finite(c, cx)) != 0) return rc;
                rc = sc3_fa_run_pair(c, (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + cl->attn, pos + t, cx, b.py, aw);
                for (uint32_t k = 0; k < 2u; k++) sc3_lean_out(aw[k], SC3_FA_WS_GATED_OFF + 16384u);
                if (rc) return rc;
                if (sc3_main_hvx_enter(c) != 0) return -38;
                for (uint32_t k = 0; k < 2u; k++) sc3_pp_to_hf(b.y + (size_t)(t + k) * 2048u, b.py[k]);
                sc3_main_hvx_exit(c);
                SC3_PP_LAP(2);
            }
            if (whole) { if ((rc = sc3_pp_fa_run(c, cl->attn, pos, M, cap, bare)) != 0) return rc; sc3_pp_use(c, 3u, cap, SC3_PPA_N, 1u);
#ifdef SC3_PP_PROF
                if (i < 40u) memcpy(c->pp_gdns[i], c->pp_gdn, sizeof c->pp_gdn);
#endif
            }
            SC3_PP_LAP(2);
        }
        if (bare) { sc3_ppl_flush(); return 0; } /* the second mix, the experts and the last sum are left out. The new keys and values go to memory, as the next mix would have seen to: others load them by DMA */
#ifdef SC3_PP_SMALL
        if (c->draft_on && cl->kind != SC3_CHAIN_GDN && !FEW_ASKED(SC3_FEW_ATT_CLEAN)) c->draft_on = 1u; /* else as it is: 1 before the first mix and behind the engram step */
#endif
        SC3_CODE_NEXT(c, SC3_CODE_EXP);
        if ((rc = sc3_pp_hc_run(c, &ht[cl->hc_ffn], b.res, b.inj, b.y, M, cap)) != 0) return rc;
        SC3_CODE_NEXT(c, SC3_CODE_NONE);
#ifdef SC3_PP_SMALL
        if (c->draft_on) c->draft_on = 2u;
#endif
        sc3_pp_use(c, 4u, cap, SC3_PPH_N, SC3_PPH_N); SC3_PP_LAP(4);
#ifdef SC3_PP_SMALL
        /* the next step is a mix, right behind this one, that takes its weights by DMA and has its kept factors: making them needs all of VTCM */
        c->carry_want = NULL;
        if (M <= SC3_PP_SMALL_M && i + 1u < n && !(cl[1].kind == SC3_CHAIN_GDN && (cl[1].flags & SC3_CHAIN_F_PLE)) && FEW_ON(SC3_FEW_CARRY) && FEW_ON(SC3_FEW_MIX2) && cl[1].hc_attn < SC3_PP_KEEP_N && c->hc_keep[cl[1].hc_attn])
            c->carry_want = c->arena_base[ht[cl[1].hc_attn].arena] + ht[cl[1].hc_attn].down_off;
        rc = sc3_pp_moe_run(c, cl->moe, M, cap); c->carry_want = NULL; if (rc != 0) return rc;
#else
        if ((rc = sc3_pp_moe_run(c, cl->moe, M, cap)) != 0) return rc;
#endif
        sc3_pp_use(c, 5u, cap, SC3_PPM_T_WAIT, 1u); SC3_PP_LAP(5);
#ifdef SC3_PP_PROF
        if (i < 40u) memcpy(c->pp_exps[i], c->pp_exp, sizeof c->pp_exp);
#endif
        y = b.y;
        if (i + 1u == n) { if ((rc = sc3_pp_hc_run(c, NULL, b.res, b.inj, y, M, cap)) != 0) return rc; sc3_pp_use(c, 6u, cap, SC3_PPH_N, SC3_PPH_N); SC3_PP_LAP(6); }
    }
    return 0;
}
#ifdef SC3_PP_SMALL
/* lists for the updates, and attention for the batch as a whole: in pairs there is none for an odd number */
static int sc3_draft_bad(struct sc3_ctx *c, uint32_t end) {
    if (!FEW_ON(SC3_FEW_STATE)) return 1; /* only that state step can leave the state alone */
    if (c->hdr->gdn_n_layers > sizeof c->gdn_side || !sc3_gdn_lazy_of(c, (const struct sc3_gdn_layer *)(c->w_base + c->hdr->gdn_tab_off))) return 1;
    if (!c->draft_conv && !(c->draft_conv = memalign(128, (size_t)c->hdr->gdn_n_layers * 11u * 16384u))) return 1;
#ifdef SC3_QWEN4_QSA_BLOCKS
    return end > SC3_PPA_POS && (uint64_t)c->vtcm_size < SC3_PPA_VTCM;
#else
    return end > SC3_PPA_POS;
#endif
}
#else
#define sc3_draft_bad(c, end) 1
#endif
#ifdef SC3_PP_SMALL_SWITCH
#define FEW_ASK_END() (void)(sc3_few_off &= 0xFFFFu) /* what a check asks for is not for other requests */
#else
#define FEW_ASK_END() ((void)0)
#endif
/* past a point attention goes two tokens at a time, and then there is none for an odd number: 1 */
static int sc3_pp_pairs(const struct sc3_ctx *c, uint32_t end) {
#ifdef SC3_QWEN4_QSA_BLOCKS
    return end > SC3_PPA_POS && (uint64_t)c->vtcm_size < SC3_PPA_VTCM;
#else
    (void)c; return end > SC3_PPA_POS;
#endif
}
/* the request: refused before anything changes, or run to the end; after an error in between, earlier layers have advanced */
static void sc3_pp_chain_request(struct sc3_ctx *c, const struct sc3_req *req, struct sc3_rsp *rsp) {
    const struct sc3_header *hdr = c->hdr; const uint32_t M = req->mode & 0xFFFFu;
#ifdef SC3_PP_SMALL
    const uint32_t draft = SC3_PP_IS_DRAFT(req), scores = SC3_PP_HAS_SCORES(req);
#else
    const uint32_t draft = 0u;
#endif
#if defined SC3_PP_INT && defined SC3_PP_PROF
    extern uint32_t sc3_pp_int_off; const uint32_t cap = req->R & 0xFFFFu; sc3_pp_int_off = req->R >> 16 & 0xFFu;
#elif defined SC3_PP_SMALL_SWITCH
    const uint32_t cap = req->R & 0xFFFFu;
#else
    const uint32_t cap = req->R;
#endif
#ifdef SC3_PP_SMALL_SWITCH
    sc3_few_off = req->R >> 24 | (req->mode >> 18 & 0xFFu) << 8 | (draft ? req->K & SC3_PP_K_FEW : 0u) | req->mode >> 26 << 24;
#endif
#ifdef SC3_DFLASH2
    sc3_df2_no_tap = req->K & SC3_PP_NO_TAP;
#endif
    c->pp_opt = req->K & (SC3_PP_HELP | SC3_PP_DIRECT | SC3_PP_KV_TABLE | SC3_PP_SOFT_TWO | SC3_PP_QUICK | SC3_PP_LEVELS | SC3_PP_PICK_INT | SC3_PP_ADD_DMA | (draft ? 0u : SC3_PP_ENG_FAST) | SC3_PP_DEEP | (draft ? 0u : SC3_PP_NO_RESULT)); /* a draft has scores, or something has to be taken back */
    uint32_t at = req->token; struct sc3_req two = *req; two.R = 0u; two.mode = 2u;
    if (!(hdr->ma_flags & SC3_MA_FLAG_CHAIN)) rsp->status = SC3_ST_BAD_OP;
    else if (cap > SC3_PP_MAX_M || M < 2u || M > cap || 
#ifdef SC3_PP_SMALL
#ifdef SC3_PP_SMALL_SWITCH
             (req->mode >> 26 << 24 & ~SC3_FEW_ASKS) || (req->K & ~(SC3_PP_K_FEW | 0xFFFFu | (draft ? SC3_EARLY_WAITS | SC3_EARLY_PASS | SC3_EARLY_SMALL : 0u))) ||
#else
             req->mode >> 18 ||
#endif
             (scores && (!draft || !sc3_pp_head_ok(c, M, cap, req->token + req->flags))) ||
#else
             req->mode >> 16 ||
#endif
             (draft && (M > 8u || sc3_draft_bad(c, req->pos + M))) || ((M & 1u) && !draft && sc3_pp_pairs(c, req->pos + M)) || SC3_PP_RES_OFF(hdr, cap) + SC3_PP_CHAIN_BYTES(cap, hdr->ma_flags) > SC3_S_END(c)) rsp->status = SC3_ST_BAD_ARG;
    else { rsp->status = sc3_chain_check(c, req->token, req->flags, req->pos); two.pos = req->pos + M - 2u; /* the last two */ if (rsp->status == SC3_ST_OK) rsp->status = sc3_chain_check_pair(c, &two, req->flags, 0u); }
    if (rsp->status != SC3_ST_OK) { atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); FEW_ASK_END(); return; }
    float *res = (float *)SC3_S_PTR(c, SC3_PP_RES_OFF(hdr, cap));
    sc3_lean_in(res, (size_t)M * 32768u); sc3_lean_in(SC3_S_PTR(c, SC3_PP_ENG_OFF(hdr, cap)), (size_t)M * SC3_PP_ENG_B(hdr->ma_flags));
    memset(c->pp_use, 0, sizeof c->pp_use);
#ifdef SC3_TWO_STAGE
    c->ts_rows = 0u;
#endif
#if defined SC3_PP_SMALL && defined SC3_PP_INT
    memset(c->few_users, 0, sizeof c->few_users);
#endif
#ifdef SC3_PP_PROF
    memset(c->pp_edge, 0, sizeof c->pp_edge); memset(c->pp_alone, 0, sizeof c->pp_alone); memset(c->pp_e_m, 0, sizeof c->pp_e_m); c->pp_e_end = 0u; c->pp_e_last = HAP_perf_get_qtimer_count();
    memset(c->pp_hcs, 0, sizeof c->pp_hcs); memset(c->pp_gdns, 0, sizeof c->pp_gdns); /* layers of attention in pairs stay zero */
#endif
    sc3_moe_pool_wake(c); c->pp_awake = 1u;
#ifdef SC3_PP_SMALL
    c->draft_on = draft; c->carry_have = c->ahead_have = NULL; c->ahead_due = c->ahead_steps = c->code_steps = c->tops_used = c->tight_steps = 0u; c->unit_takes = c->quick_steps = 0u; c->unit_held = 0u; c->unit_keep = FEW_ASKED(SC3_FEW_UNIT_ONCE) != 0u;
#endif
#ifdef SC3_ROWS_WAIT
    sc3_rows_tag = draft ? req->resid_scale_bits : 0u; rsp->reserved[5] = SC3_ROWS_DID;
#endif
    SC3_PP_VEC_SET(M <= 8u); /* the ways for a few tokens have seven shares */
    int rc = sc3_pp_chain_run(c, req->token, req->flags, req->pos, M, cap, &at);
#ifdef SC3_ROWS_WAIT
    sc3_rows_tag = 0u;
#endif
#ifdef SC3_PP_SMALL
    c->draft_on = 0u; if (draft && rc == 0) { c->draft.pos = req->pos; c->draft.n = M; }
    if (scores && rc == 0) { const uint64_t h0 = HAP_perf_get_qtimer_count(); rc = sc3_pp_head_run(c, res, M, cap); at = 0xFFu; c->pp_use[1][3] = HAP_perf_get_qtimer_count() - h0; } /* the steps' count of the unused place: this session has no engram step */
    if (c->ahead_due && sc3_ahead_drain(c) && rc == 0) rc = -41; /* only after an error: nobody waited for them */
    sc3_unit_end(c); /* also after an error: chain_run and head_run have no other way out */
#endif
    c->pp_awake = 0u; atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
    sc3_lean_out(SC3_S_PTR(c, hdr->kv_k_off), SC3_CHAIN_TICKS_OFF(hdr) - hdr->kv_k_off + (uint64_t)req->flags * SC3_CHAIN_STAGES * 4u);
    sc3_moe_lean_out(c); sc3_lean_out(SC3_S_PTR(c, hdr->raw_act_off), 2048u); sc3_chain_pair_out(c, 0u);
#ifdef SC3_QWEN4_PLE
    if (hdr->ma_flags & SC3_MA_FLAG_PLE) sc3_lean_out(SC3_S_PTR(c, SC3_PLE_IN_OFF(hdr)), 16384u); /* written here, by the host in other requests */
#endif
    memcpy(SC3_S_PTR(c, SC3_PP_USE_OFF(hdr, cap)), c->pp_use, sizeof c->pp_use);
#ifdef SC3_PP_SMALL
    { uint32_t *did = (uint32_t *)SC3_S_PTR(c, SC3_PP_DID_OFF(hdr, cap)); did[0] = FEW_ASKED(SC3_PP_K_FEW) | SC3_FEW_ASKS; did[1] = c->unit_takes | c->tight_steps << 16; did[2] = c->quick_steps | c->tops_used << 8 | c->ahead_steps << 16 | c->code_steps << 24; did[3] = SC3_PP_DID; }
#endif
#if defined SC3_PP_SMALL && defined SC3_PP_INT
    memcpy(SC3_S_PTR(c, SC3_PP_USE_OFF(hdr, cap) + 1024u), c->few_users, sizeof c->few_users);
#endif
#ifdef SC3_PP_PROF
    memcpy(SC3_S_PTR(c, SC3_PP_EDGE_OFF(hdr, cap)), c->pp_edge, sizeof c->pp_edge); memcpy(SC3_S_PTR(c, SC3_PP_ALONE_OFF(hdr, cap)), c->pp_alone, sizeof c->pp_alone);
    { qurt_thread_attr_t ta; memset(&ta, 0, sizeof ta); uint32_t *k = (uint32_t *)SC3_S_PTR(c, SC3_PP_STACK_OFF(hdr, cap)); const int bad = qurt_thread_attr_get(qurt_thread_get_id(), &ta); k[0] = bad ? 0u : ta.stack_size; k[1] = bad || !ta.stack_addr ? 0u : (uint32_t)((uintptr_t)__builtin_frame_address(0) - (uintptr_t)ta.stack_addr); k[2] = 1u; }
    _Static_assert(1152u + sizeof c->pp_edge + sizeof c->pp_alone + 12u <= 2048u, "one page for all times");
#endif
    sc3_lean_out(SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, cap)), 4096u);
#ifdef SC3_PP_PROF
#ifdef SC3_PP_SMALL
    if (!scores) /* they lie there */
#endif
    { memcpy(SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap)), c->pp_exps, sizeof c->pp_exps); memcpy(SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap) + sizeof c->pp_exps), c->pp_gdns, sizeof c->pp_gdns); memcpy(SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap) + sizeof c->pp_exps + sizeof c->pp_gdns), c->pp_hcs, sizeof c->pp_hcs); sc3_lean_out(SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap)), sizeof c->pp_exps + sizeof c->pp_gdns + sizeof c->pp_hcs); } /* the work space is free now */
#endif
    sc3_lean_out(res, (size_t)M * 32768u);
    if (rc == 0) { atomic_fetch_add(&c->gemv_calls, 1); rsp->aux = 0; rsp->argmax = 0xFFFFFFFFu; rsp->logits_off = 0;
#ifdef SC3_PP_SMALL
        if (scores) { rsp->logits_off = (uint32_t)sc3_pp_head_off(hdr, cap); rsp->aux = (uint32_t)c->pp_use[1][3]; 
#ifdef SC3_TWO_STAGE
            if (c->ts_rows) { rsp->reserved0 = c->ts_rows; sc3_lean_out(SC3_S_PTR(c, sc3_pp_head_off(hdr, cap)), c->ts_rows * sizeof(struct sc3_ts_out)); } else
#endif
            sc3_lean_out(SC3_S_PTR(c, sc3_pp_head_off(hdr, cap)), (size_t)M * hdr->vocab * 2u); }
#endif
    }
    else { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); rsp->status = SC3_ST_GEMV_BAD; rsp->aux = (uint32_t)(-rc); rsp->argmax = at; }
    FEW_ASK_END();
}
#undef SC3_PP_LAP
