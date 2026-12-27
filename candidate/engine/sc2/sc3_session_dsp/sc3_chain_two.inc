/* Whole layers for two consecutive tokens, at pos and pos + 1 (SC3_TWO_TOK). Included by sc3session_impl.c after sc3_chain_run.
 * The first token uses the one-token buffers. The second has its residual, block input, injection weights and mix workspace at
 * SC3_HC_TOK_OFF, its attention workspace at SC3_GDN_TOK_WS_OFF(h, 1), its block output at SC3_CHAIN_TOK_Y_OFF. Every cache is updated in place, so
 * neither token can be undone afterwards. Same steps and same bits as two calls of sc3_chain_run; a change there needs the same change here. */
static int sc3_moe_pair_ok(struct sc3_ctx *c, const struct sc3_moe_layer *ml);
static int sc3_moe_run_pair(struct sc3_ctx *c, const struct sc3_moe_layer *ml, const float *const x[2], float *const logits[2], float *const probs[2], float *const out[2]);
static int sc3_chain_combine2(struct sc3_ctx *c, float *const *res, float *const *y, float *const *inj, uint32_t from, uint32_t to) {
    if (sc3_main_hvx_enter(c) != 0) return -38;
    for (uint32_t i = from; i < to; i++) sc3_hc_combine(res[i], y[i], inj[i]);
    sc3_main_hvx_exit(c);
    return 0;
}
/* On an error earlier layers have advanced by two tokens. The pool is awake; the caller checked indices, positions and room. */
static int sc3_chain_run_pair(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t *at) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_chain_layer *cl = (const struct sc3_chain_layer *)(c->w_base + hdr->chain_tab_off) + first;
    const struct sc3_hc_site *ht = (const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off);
    uint8_t *t1 = (uint8_t *)(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr)));
    uint8_t *aw[2] = { (uint8_t *)(SC3_S_PTR(c, SC3_GDN_TOK_WS_OFF(hdr, 0))), (uint8_t *)(SC3_S_PTR(c, SC3_GDN_TOK_WS_OFF(hdr, 1))) };
    uint8_t *mw[2] = { (uint8_t *)(SC3_S_PTR(c, SC3_HC_WS_OFF(hdr))), t1 + SC3_HC_TOK_WS };
    float *res[2] = { (float *)(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr))), (float *)t1 };
    float *x[2] = { (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off)), (float *)(t1 + SC3_HC_TOK_X) };
    float *y[2] = { (float *)(SC3_S_PTR(c, hdr->raw_out_off)), (float *)(SC3_S_PTR(c, SC3_CHAIN_TOK_Y_OFF(hdr))) };
    float *inj[2] = { (float *)(SC3_S_PTR(c, SC3_HC_INJ_OFF(hdr))), (float *)(t1 + SC3_HC_TOK_INJ) };
    float *qn[2] = { (float *)(SC3_S_PTR(c, hdr->raw_act_off)), (float *)(SC3_S_PTR(c, SC3_FA_TOK_QN_OFF(hdr))) };
    float *pr = (float *)(SC3_S_PTR(c, hdr->raw_resid_off)); /* the router's scratch, 256 floats per token */
    float *lg[2] = { (float *)(SC3_S_PTR(c, hdr->logits_off)), (float *)(SC3_S_PTR(c, SC3_CHAIN_TOK_ROUTER_OFF(hdr))) };
    const float *const rx[2] = { res[0], res[1] }, *const cx[2] = { x[0], x[1] };
    uint32_t *tk = (uint32_t *)(SC3_S_PTR(c, SC3_CHAIN_TICKS_OFF(hdr)));
    SC3_PF_MARK(SC3_PF_SLOTS);
    for (uint32_t i = 0; i < n; i++, cl++, tk += SC3_CHAIN_STAGES) {
        uint64_t t0 = HAP_perf_get_qtimer_count(), t1q;
        int rc;
        *at = first + i;
#define SC3_CHAIN_LAP2(k) do { t1q = HAP_perf_get_qtimer_count(); tk[k] = (uint32_t)(t1q - t0); t0 = t1q; } while (0)
        tk[1] = 0;
#ifdef SC3_QWEN4_PLE
        if (cl->kind == SC3_CHAIN_GDN && (cl->flags & SC3_CHAIN_F_PLE)) {
            if ((rc = sc3_ple_run_pair(c)) != 0) return rc;
            SC3_CHAIN_LAP2(1);
            SC3_PF_MARK(SC3_PF_ENGRAM);
        }
#endif
        if ((rc = sc3_hc_mix_pair(c, &ht[cl->hc_attn], rx, x, inj, mw)) != 0) return rc;
#ifdef SC3_DFLASH2
        if (SC3_CHAIN_TAP(cl->flags)) for (uint32_t k = 0; k < 2u; k++) if ((rc = sc3_df2_tap(c, SC3_CHAIN_TAP(cl->flags) - 1u, pos + k, x[k])) != 0) return rc;
#endif
        SC3_CHAIN_LAP2(0);
        SC3_PF_MARK(SC3_PF_MIX);
        if (cl->kind == SC3_CHAIN_GDN) {
            const struct sc3_gdn_layer *gl = (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off) + cl->attn;
            uint8_t *b = c->arena_base[gl->state_arena];
            struct sc3_gdn_tokens t = { .n = 2u }; /* the second token's state and history stay NULL: updated in place */
            for (uint32_t k = 0; k < 2u; k++) { t.x[k] = x[k]; t.ws[k] = aw[k]; }
            t.ring[0] = (float *)(b + gl->ring_off); t.state[0] = (float *)(b + gl->state_off);
            rc = sc3_gdn_run_tokens(c, gl, &t, y);
            c->gdn_tokens = NULL;
        } else {
            if (cl->flags & SC3_CHAIN_F_INDEXER) { /* refuses inputs that are not finite before it stores anything */
#ifdef SC3_QWEN4_QSA_OPT
                c->qsa_no_scores = 1u;
#endif
                rc = sc3_qsa_run_pair(c, (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off) + cl->attn, pos, cx, qn);
#ifdef SC3_QWEN4_QSA_OPT
                c->qsa_no_scores = 0u;
#endif
                if (rc) return rc;
                SC3_CHAIN_LAP2(1);
                SC3_PF_MARK(SC3_PF_INDEXER);
            } else if ((rc = sc3_tok_finite(c, cx)) != 0) return rc;
            rc = sc3_fa_run_pair(c, (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + cl->attn, pos, cx, y, aw);
            for (uint32_t k = 0; k < 2u; k++) sc3_lean_out(aw[k], SC3_FA_WS_GATED_OFF + 16384u); /* as in sc3_chain_run */
        }
        if (rc) return rc;
        SC3_CHAIN_LAP2(2);
        SC3_PF_MARK(cl->kind == SC3_CHAIN_GDN ? SC3_PF_GDN : SC3_PF_FA);
        if ((rc = sc3_chain_combine2(c, res, y, inj, 0u, 2u)) != 0) return rc;
        SC3_CHAIN_LAP2(3);
        SC3_PF_MARK(SC3_PF_COMBINE);
        if ((rc = sc3_hc_mix_pair(c, &ht[cl->hc_ffn], rx, x, inj, mw)) != 0) return rc;
        SC3_CHAIN_LAP2(4);
        SC3_PF_MARK(SC3_PF_MIX);
        const struct sc3_moe_layer *ml = (const struct sc3_moe_layer *)(c->arena_base[0] + hdr->moe_tab_off) + cl->moe;
        uint32_t left = 0u; /* first token still to be combined */
        if (sc3_moe_pair_ok(c, ml)) {
            if ((rc = sc3_moe_run_pair(c, ml, cx, lg, (float *const[2]){ pr, pr + 256 }, y)) != 0) return rc;
        } else { /* one token after the other, both through the one-token buffers */
            uint32_t ng = 0;
            if ((rc = sc3_moe_block(c, cl->moe, &ng)) != 0 || (rc = sc3_chain_combine2(c, res, y, inj, 0u, 1u)) != 0) return rc;
            memcpy(x[0], x[1], 8192u);
            if ((rc = sc3_moe_block(c, cl->moe, &ng)) != 0) return rc;
            memcpy(y[1], y[0], 8192u);
            left = 1u;
        }
        SC3_CHAIN_LAP2(5);
        SC3_PF_MARK(SC3_PF_MOE_REST);
        if ((rc = sc3_chain_combine2(c, res, y, inj, left, 2u)) != 0) return rc;
        SC3_CHAIN_LAP2(6);
        SC3_PF_MARK(SC3_PF_COMBINE);
        tk[7] = 0;
#undef SC3_CHAIN_LAP2
    }
    return 0;
}
/* Room for the second token: 0, or the status for a request that must not start. */
static int32_t sc3_chain_check_pair(const struct sc3_ctx *c, const struct sc3_req *req, uint32_t count, uint32_t with_head) {
    const struct sc3_header *hdr = c->hdr;
#ifdef SC3_QK_SWITCH
    const uint32_t more = req->R & ~SC3_QK_P_ALL;
#else
    const uint32_t more = req->R;
#endif
    if (more != 0u || SC3_HC_TOK_OFF(hdr) + SC3_HC_TOK_BYTES > hdr->x_off) return SC3_ST_BAD_ARG;
#ifdef SC3_QWEN4_PLE
    if ((hdr->ma_flags & SC3_MA_FLAG_PLE) && SC3_PLE_IN2_OFF(hdr) + 8192u > hdr->stage_off) return SC3_ST_BAD_ARG;
#endif
    if (with_head && SC3_HEAD_TOK_OFF(hdr) + (((uint64_t)hdr->vocab + 31u) & ~31ull) * 4u > hdr->x_off) return SC3_ST_BAD_ARG;
    return sc3_chain_check(c, req->token, count, req->pos + 1u); /* the caller checked pos itself */
}
/* Everything a two-token call leaves in S besides what the one-token call does. */
static void sc3_chain_pair_out(struct sc3_ctx *c, uint32_t with_head) {
    const struct sc3_header *hdr = c->hdr;
    sc3_lean_out(SC3_S_PTR(c, SC3_GDN_TOK_WS_OFF(hdr, 1)), SC3_GDN_TOK_WS);
    sc3_lean_out(SC3_S_PTR(c, SC3_CHAIN_TOK_Y_OFF(hdr)), SC3_CHAIN_TOK_BYTES);
    sc3_lean_out(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr)), SC3_HC_TOK_BYTES);
    if (with_head) sc3_lean_out(SC3_S_PTR(c, SC3_HEAD_TOK_OFF(hdr)), (size_t)hdr->vocab * 4u);
}
