/* Attention and indexer for two consecutive tokens, at pos and pos + 1 (SC3_TWO_TOK). Included by sc3session_impl.c. */
/* 0, or -55 when a value of either input is not finite */
static int sc3_tok_finite(struct sc3_ctx *c, const float *const x[2]) {
    if (sc3_main_hvx_enter(c) != 0) return -38;
    const HVX_Vector ex = Q6_V_vsplat_R(0x7F800000); HVX_Vector bad = Q6_V_vzero();
    for (int i = 0; i < 2; i++) for (uint32_t k = 0; k < 2048u; k += 32u)
        bad = Q6_V_vor_VV(bad, Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(elem_vload(x[i] + k), ex), ex), -1));
    uint32_t b[32] __attribute__((aligned(128))), any = 0; *(HVX_Vector *)b = bad;
    sc3_main_hvx_exit(c);
    for (int k = 0; k < 32; k++) any |= b[k];
    return any ? -55 : 0;
}
/* The indexer runs one token after the other: a pool of 4 can fill up between them, and the first must not see it. Its row list is
 * saved before the second token's replaces it. Nothing is stored when an input is not finite. */
static int sc3_qsa_run_pair(struct sc3_ctx *c, const struct sc3_qsa_layer *ql, uint32_t pos, const float *const x[2], float *const qnorm[2]) {
    int rc = sc3_tok_finite(c, x);
    if (rc == 0) rc = sc3_qsa_run_token(c, ql, pos, 0, x[0], qnorm[0]);
    if (rc) return rc;
#ifdef SC3_QWEN4_QSA_ATTN
    const uint32_t li = (uint32_t)(ql - (const struct sc3_qsa_layer *)(c->w_base + c->hdr->qsa_tab_off));
    const uint8_t *cb = c->arena_base[ql->cache_arena]; const uint32_t *rows; uint32_t n;
    const int have = sc3_qsa_attn_rows((const struct sc3_qsa_state *)(cb + ql->state_off), (const uint32_t *)(cb + ql->sel_off),
                                       li < SC3_QSA_ATTN_LAYERS ? c->qsa_sel_at[li] : 0u, pos, &rows, &n) == 0;
    if (have && rows) memcpy(c->fa_sel0, rows, (size_t)n * 4u);
#endif
    rc = sc3_qsa_run_token(c, ql, pos + 1u, 0, x[1], qnorm[1]);
#ifdef SC3_QWEN4_QSA_ATTN
    if (rc == 0 && have) { c->fa_sel0_n = rows ? n : 0u; c->fa_sel0_li = li; c->fa_sel0_at = pos + 1u; }
#endif
    return rc;
}
/* The caller checked that both inputs are finite and that pos + 1 fits. After an error other than -65 both cache rows are to be written again. */
static int sc3_fa_run_pair(struct sc3_ctx *c, const struct sc3_fa_layer *fl, uint32_t pos, const float *const x[2], float *const y[2], uint8_t *const ws[2]) {
    const struct sc3_header *hdr = c->hdr;
    struct sc3_fa2 *f = &c->fa2; float *qg[2], *k[2], *v[2]; int rc;
    *f = (struct sc3_fa2){ .q_norm = (const float *)(c->w_base + fl->q_norm_off), .k_norm = (const float *)(c->w_base + fl->k_norm_off),
        .k_cache = c->arena_base[fl->kv_arena] + fl->k_cache_off, .v_cache = c->arena_base[fl->kv_arena] + fl->v_cache_off,
        .n = { pos + 1u, pos + 2u }, .pos = pos, .seq_max = fl->kv_seq_max, .kinds = fl->kv_type };
    memcpy(&f->eps, &fl->eps_bits, 4); memcpy(&f->scale, &fl->scale_bits, 4);
    for (uint32_t i = 0; i < 2u; i++) { /* the places sc3_fa_run_token uses, one workspace per token */
        f->qgate[i] = qg[i] = (float *)ws[i]; f->k[i] = k[i] = (float *)(ws[i] + 32768u); f->v[i] = v[i] = (float *)(ws[i] + 34816u);
        f->qn[i] = (float *)(ws[i] + 36864u); f->kn[i] = (float *)(ws[i] + 53248u);
        f->pregate[i] = (float *)(ws[i] + SC3_FA_WS_PREGATE_OFF); f->gated[i] = (float *)(ws[i] + SC3_FA_WS_GATED_OFF);
        f->rope[i] = (const float *)(c->arena_base[fl->rope_arena] + fl->rope_tab_off) + (size_t)(pos + i) * 64u;
    }
#ifdef SC3_QWEN4_QSA_ATTN
    if (hdr->ma_flags & SC3_MA_FLAG_QSA) {
        const uint32_t li = (uint32_t)(fl - (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off));
        const struct sc3_qsa_layer *ql = (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off) + li;
        const uint8_t *cb = c->arena_base[ql->cache_arena]; const struct sc3_qsa_state *st = (const struct sc3_qsa_state *)(cb + ql->state_off);
        if (c->fa_sel0_at == pos + 1u && c->fa_sel0_li == li && st->valid == pos + 2u) {
            if (c->fa_sel0_n) { f->sel[0] = c->fa_sel0; f->n[0] = c->fa_sel0_n; }
        } else if (pos + 1u > SC3_QSA_MAX_SEL) return -65;
        rc = sc3_qsa_attn_rows(st, (const uint32_t *)(cb + ql->sel_off), li < SC3_QSA_ATTN_LAYERS ? c->qsa_sel_at[li] : 0u, pos + 1u, &f->sel[1], &f->n[1]);
        if (rc) return rc; /* before anything is appended */
    }
#endif
    if ((rc = sess_gemv_tokens(c, fl->wq_desc, 2u, x, qg)) != 0) return rc;
    if ((rc = sess_gemv_tokens(c, fl->wk_desc, 2u, x, k)) != 0 || (rc = sess_gemv_tokens(c, fl->wv_desc, 2u, x, v)) != 0) return rc;
    if ((rc = sc3_tok_phase(c, 35u)) != 0) return rc;
    f->phase = 1u;
    if ((rc = sc3_tok_phase(c, 35u)) != 0) return rc;
    const float *g[2] = { f->gated[0], f->gated[1] };
    return sess_gemv_tokens(c, fl->wo_desc, 2u, g, y);
}
/* SC3_OP_QWEN4_FA_DECODE and SC3_OP_QWEN4_QSA_DECODE with mode = 2; the caller checked op, layer, mode and flags. */
static void sc3_fa_pair_request(struct sc3_ctx *c, const struct sc3_req *req, struct sc3_rsp *rsp, int indexer) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_fa_layer *fl = (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + req->token;
    const struct sc3_qsa_layer *ql = indexer ? (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off) + req->token : NULL;
    const uint32_t cap = ql ? ql->capacity : fl->kv_seq_max;
    rsp->argmax = 0xFFFFFFFFu; rsp->logits_off = 0;
    if (cap < 2u || fl->rope_max_pos < 2u || req->pos > cap - 2u || req->pos > fl->rope_max_pos - 2u) {
        rsp->status = SC3_ST_POS_RANGE; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); return;
    }
    const float *x[2] = { (const float *)(SC3_S_PTR(c, hdr->raw_act_f32_off)), (const float *)(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr) + SC3_HC_TOK_X)) };
    float *y[2] = { (float *)(SC3_S_PTR(c, hdr->raw_out_off)), (float *)(SC3_S_PTR(c, SC3_FA_TOK_Y_OFF(hdr))) };
    float *qn[2] = { (float *)(SC3_S_PTR(c, hdr->raw_act_off)), (float *)(SC3_S_PTR(c, SC3_FA_TOK_QN_OFF(hdr))) };
    uint8_t *ws[2] = { (uint8_t *)(SC3_S_PTR(c, hdr->kv_k_off)), (uint8_t *)(SC3_S_PTR(c, SC3_FA_TOK_WS_OFF(hdr))) };
    for (int i = 0; i < 2; i++) sc3_lean_in(x[i], 8192u);
    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
    int rc = ql ? sc3_qsa_run_pair(c, ql, req->pos, x, qn) : sc3_tok_finite(c, x);
    if (rc == 0 && !ql) rc = sc3_fa_run_pair(c, fl, req->pos, x, y, ws);
    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
    for (int i = 0; i < 2; i++) {
        if (ql) { sc3_lean_out(qn[i], 2048u); continue; }
        sc3_lean_out(ws[i], SC3_FA_WS_GATED_OFF + 16384u); sc3_lean_out(y[i], 8192u);
    }
    rsp->aux = (uint32_t)(-rc);
    rsp->status = rc == 0 ? SC3_ST_OK : ql && (rc == -61 || rc == -62) ? SC3_ST_POS_RANGE : SC3_ST_GEMV_BAD;
    if (rc) { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); }
    else atomic_fetch_add(&c->gemv_calls, ql ? 4 : 8);
}
