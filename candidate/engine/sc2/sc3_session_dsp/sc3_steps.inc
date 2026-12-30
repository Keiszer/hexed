/* A model as a list of steps (SC3_STEPS; sc3_steps.h). Included by sc3session_impl.c after sc3_pp_chain.inc. One loop for a token and one for a batch; the steps themselves are those of the
 * four-stream models. Attention, GDN and experts still have sizes of their own (width 2,048), which they check: -77 for others. */
#ifdef SC3_STEPS
_Static_assert(SC3_PPN_VTCM <= SC3_PPA_VTCM, "rows of the threads between two steps");
static inline const struct sc3_step *sc3_steps_of(const struct sc3_ctx *c) { return (const struct sc3_step *)(c->w_base + c->hdr->chain_tab_off) + 1; }
static inline uint32_t sc3_steps_width(const struct sc3_ctx *c) { return ((const struct sc3_steps_head *)(c->w_base + c->hdr->chain_tab_off))->width; }
static inline const struct sc3_att_layer *sc3_steps_att_of(const struct sc3_ctx *c, uint32_t i) { return (const struct sc3_att_layer *)SC3_STEPS_TAB(c->w_base, ((const struct sc3_steps_head *)(c->w_base + c->hdr->chain_tab_off))->att) + i; }
#ifdef SC3_STEPS_MULTI
static inline const struct sc3_steps_head *sc3_steps_head_of(const struct sc3_ctx *c) { return (const struct sc3_steps_head *)(c->w_base + c->hdr->chain_tab_off); }
#define SC3_STEPS_NS(c) (sc3_steps_head_of(c)->more & SC3_STEPS_STREAMS)
static inline const struct sc3_exp_more *sc3_steps_more_of(const struct sc3_ctx *c, const struct sc3_step *p) { return p->kind == SC3_STEP_EXP ? sc3_steps_exp_more_at(c->w_base, sc3_steps_head_of(c), p->index) : NULL; }
#endif
/* 0, or the status for a request that must not start: steps first to first + n - 1, tokens up to pos. It begins and ends where nothing waits to be added */
static int32_t sc3_steps_range(const struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos) {
    const struct sc3_header *hdr = c->hdr; const uint32_t all = hdr->chain_n - 1u; const struct sc3_step *s = sc3_steps_of(c);
    if (n == 0u || first >= all || n > all - first || !(s[first + n - 1u].flags & SC3_STEP_ADD) || (first && !(s[first - 1u].flags & SC3_STEP_ADD))) return SC3_ST_BAD_ARG;
    for (uint32_t i = first; i < first + n; i++) if (s[i].kind == SC3_STEP_FA) { const struct sc3_fa_layer *fl = (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + s[i].index; if (pos >= fl->rope_max_pos || pos >= fl->kv_seq_max) return SC3_ST_POS_RANGE; }
        else if (s[i].kind == SC3_STEP_ATT && pos >= sc3_steps_att_of(c, s[i].index)->seq_max) return SC3_ST_POS_RANGE;
#ifdef SC3_STEPS_MULTI
    { uint32_t chosen = SC3_STEP_NO_NORM; for (uint32_t i = first; i < first + n; i++) if (s[i].kind == SC3_STEP_ROUTE) chosen = s[i].index; else if (sc3_steps_more_of(c, s + i) && chosen != s[i].index) return SC3_ST_BAD_ARG; } /* a choice is made in the same request */
#endif
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_QK_NT) return SC3_ST_VTCM_NEED;
    return SC3_ST_OK;
}
static const float *sc3_steps_norm_at(const struct sc3_ctx *c, const struct sc3_step *p, uint32_t off) { return off == SC3_STEP_NO_NORM ? NULL : (const float *)(c->arena_base[p->arena] + off); }
/* what closing step p does (SC3_PPN_*); *waits: something is held for it, and afterwards for the next one */
static uint32_t sc3_steps_close(const struct sc3_step *p, uint32_t *waits) {
    const uint32_t had = *waits, add = p->flags & SC3_STEP_ADD; *waits = !add;
    if (add) return SC3_PPN_ADD | (had && p->kind != SC3_STEP_SUM ? SC3_PPN_HELD : 0u);
    return had ? SC3_PPN_MORE : SC3_PPN_KEEP;
}
/* one token: residual at SC3_HC_RES_OFF, what waits in the place of a second token's, x and y where the steps have them */
static int sc3_steps_run(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t *at) {
    const struct sc3_header *hdr = c->hdr; const uint32_t W = sc3_steps_width(c); const struct sc3_step *p = sc3_steps_of(c) + first; uint32_t waits = 0u;
    float *res = (float *)SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)), *held = (float *)SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr)), *x = (float *)SC3_S_PTR(c, hdr->raw_act_f32_off), *y = (float *)SC3_S_PTR(c, hdr->raw_out_off);
    uint32_t *tk = (uint32_t *)SC3_S_PTR(c, SC3_CHAIN_TICKS_OFF(hdr)); if (W > 6144u) return -77; /* the room at x */
    for (uint32_t i = 0; i < n; i++) if (p[i].kind == SC3_STEP_DENSE || p[i].kind == SC3_STEP_CONV || p[i].kind == SC3_STEP_ATT || p[i].kind == SC3_STEP_EXP || p[i].kind == SC3_STEP_GDNX || p[i].kind == SC3_STEP_IN || p[i].kind == SC3_STEP_JOIN) { *at = first + i; return -77; } /* only in batches, also of one token */
    for (uint32_t i = 0; i < n; i++, p++) {
        const uint64_t t0 = HAP_perf_get_qtimer_count(); int rc = 0; float eps, inv, scale; const float eps_out = sc3_step_eps_out(p); memcpy(&eps, &p->eps_bits, 4); memcpy(&scale, &p->scale_bits, 4); *at = first + i;
        if (p->kind != SC3_STEP_SUM) {
            const float *g = sc3_steps_norm_at(c, p, p->norm_in); if (sc3_main_hvx_enter(c) != 0) return -38;
            inv = elem_rmsnorm_inv(res, W, eps); if (g) elem_rmsnorm_apply(res, g, x, W, inv); else memcpy(x, res, W * 4u);
            sc3_main_hvx_exit(c); if (!(inv > 0.0f && inv < __builtin_inff())) return -55; /* before a cache or a state sees it */
        }
        if (p->kind == SC3_STEP_GDN) rc = sc3_gdn_run_one_token(c, (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off) + p->index, x, y);
        else if (p->kind == SC3_STEP_FA) { rc = sc3_fa_run_token(c, (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + p->index, pos, x, y); sc3_lean_out(SC3_S_PTR(c, hdr->kv_k_off), SC3_FA_WS_GATED_OFF + 16384u); }
        else if (p->kind == SC3_STEP_MOE) { uint32_t ng = 0; rc = sc3_moe_block(c, p->index, &ng); }
        if (rc) return rc;
        float *v = p->kind == SC3_STEP_SUM ? held : y; const float *g = sc3_steps_norm_at(c, p, p->norm_out); const uint32_t what = sc3_steps_close(p, &waits);
        if (sc3_main_hvx_enter(c) != 0) return -38;
        inv = elem_rmsnorm_inv(v, W, eps_out); if (g) elem_rmsnorm_apply(v, g, v, W, inv);
        if (what & SC3_PPN_KEEP) memcpy(held, v, W * 4u); else if (what & SC3_PPN_MORE) elem_residual_add_inplace(held, v, W);
        if (what & SC3_PPN_HELD) elem_residual_add_inplace(v, held, W);
        if (what & SC3_PPN_ADD) { elem_residual_add_inplace(res, v, W); if (p->scale_bits) sc3_ppn_scale(res, scale, W); }
        sc3_main_hvx_exit(c); if (!(inv > 0.0f && inv < __builtin_inff())) return -55;
        tk[i] = (uint32_t)(HAP_perf_get_qtimer_count() - t0);
    }
    return 0;
}
/* the output matrix's input for the residual at SC3_HC_RES_OFF */
static int sc3_steps_head_in(struct sc3_ctx *c, float *x) {
    const uint32_t W = sc3_steps_width(c); const struct sc3_step *p = sc3_steps_of(c) + c->hdr->chain_n - 2u; const float *res = (const float *)SC3_S_PTR(c, SC3_HC_RES_OFF(c->hdr)), *g = sc3_steps_norm_at(c, p, p->norm_in); float eps, inv;
    if (p->kind != SC3_STEP_OUT || W > 8192u) return -77; /* past 6,144 x reaches into the staging area: only for matrices staged in VTCM, which the loader sees to */ memcpy(&eps, &p->eps_bits, 4);
    if (sc3_main_hvx_enter(c) != 0) return -38;
    inv = elem_rmsnorm_inv(res, W, eps); if (g) elem_rmsnorm_apply(res, g, x, W, inv); else memcpy(x, res, W * 4u);
    sc3_main_hvx_exit(c); return inv > 0.0f && inv < __builtin_inff() ? 0 : -55;
}
/* ---- batches ---- */
static int sc3_steps_share(struct sc3_ctx *c, uint32_t kind, uint32_t tid) { int rc; while ((rc = kind == 64u ? sc3_ppc_poll(&c->ppc, tid) : sc3_ppn_poll(&c->ppn, tid)) == 1) { SC3_YIELD(); } return rc < 0 ? rc : 0; }
struct sc3_steps_places { float *res, *held; __fp16 *x, *y, *in; /* what tokens bring along for every layer, SC3_STEP_IN */ uint8_t *work;
#ifdef SC3_STEPS_MULTI
    size_t far; /* floats from a stream to the next */
#endif
};
static const struct sc3_exp_layer *sc3_steps_exp_of(const struct sc3_ctx *c, uint32_t index) { return (const struct sc3_exp_layer *)SC3_STEPS_TAB(c->w_base, ((const struct sc3_steps_head *)(c->w_base + c->hdr->chain_tab_off))->exp) + index; }
/* closes step p (NULL: none) and makes the input of step q (NULL, or a sum: none) */
static int sc3_steps_between(struct sc3_ctx *c, const struct sc3_step *p, const struct sc3_step *q, const struct sc3_steps_places *b, uint32_t M, uint32_t *waits) {
    struct sc3_ppn *o = &c->ppn; int rc; const uint64_t t0 = HAP_perf_get_qtimer_count(); memset(o, 0, sizeof *o); if (q && q->kind == SC3_STEP_SUM) q = NULL;
#ifdef SC3_STEPS_MULTI
    const uint32_t ns = SC3_STEPS_NS(c); if (ns > 1u) { o->streams = ns; o->far = b->far; o->spread = !p && q == sc3_steps_of(c) && (sc3_steps_head_of(c)->more & SC3_STEPS_EMB); } /* the embeddings are in the first stream alone */
    if (p && p->kind == SC3_STEP_ROUTE) p = NULL; if (q && sc3_steps_more_of(c, q)) q = NULL; /* one leaves nothing behind, the other reads what the first has kept */
#endif
    if (!p && !q) return 0;
    o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->W = sc3_steps_width(c); o->res = b->res; o->held = b->held; o->eps_out = sc3_step_eps_out(p ? p : q); memcpy(&o->eps_in, &(q ? q : p)->eps_bits, 4);
    if (p) { o->what = sc3_steps_close(p, waits); o->y = p->kind == SC3_STEP_SUM ? NULL : b->y; o->g_out = sc3_steps_norm_at(c, p, p->norm_out); memcpy(&o->scale, &p->scale_bits, 4); }
#ifdef SC3_STEPS_MULTI
    if (ns > 1u) { o->scale = 0.0f; if (o->what & SC3_PPN_ADD) o->mixed = sc3_steps_norm_at(c, p, p->scale_bits); if (q) o->reads = sc3_steps_norm_at(c, q, q->scale_bits); }
    if (q && q->kind == SC3_STEP_OUT) q = NULL; /* what it reads becomes the plain residual */
#endif
    if (q) { o->x = b->x; o->g_in = sc3_steps_norm_at(c, q, q->norm_in); const struct sc3_exp_layer *g = q->kind == SC3_STEP_EXP ? sc3_steps_exp_of(c, q->index) : NULL;
        if (g && g->router_norm) { o->x2 = (__fp16 *)b->work; o->g_in2 = (const float *)(c->arena_base[g->w_arena] + g->router_norm); if ((uint8_t *)(o->x2 + (size_t)M * o->W) > (uint8_t *)b->res) return -77; } } /* the router's own input, where the experts' step looks for it */
    if ((rc = sc3_ppn_reset(o)) != 0) return rc;
    rc = sc3_tok_phase(c, 59u); c->last_act_mode = 0u; if (M == 1u) c->steps_t[18] += (uint32_t)(HAP_perf_get_qtimer_count() - t0); return rc;
}
/* one stored matrix times M rows, through the cache on both sides; its sizes are the descriptor's. An input that is not finite: -55. again: x is the one of the call before
 * One row: the packed weights go past the vector threads, as in the output layer; unpacking them for the matrix unit pays only for many rows. Its floats lie at the end of the work area, SC3_STEPS_ONE(K, R) bytes */
#define SC3_STEPS_ONE(K, R) (((size_t)(K) + (R)) * 4u)
/* y has rows of R rounded up to 64: a router may have 32 outputs, and vectors and the batch step take 64 values */
#define SC3_STEPS_ROW(R) (((R) + 63u) & ~63u)
/* xs, ys: values from a row of x or y to the next, at least K and SC3_STEPS_ROW(R), multiples of 64 */
static int sc3_steps_mat_rows(struct sc3_ctx *c, const struct sc3_steps_places *b, const struct sc3_desc *d, const __fp16 *x, uint32_t xs, __fp16 *y, uint32_t ys, uint32_t M, int again) {
    struct sc3_ppx *o = &c->ppx; int rc;
    if (M == 1u) { float *fx = b->res - d->K, *fy = fx - SC3_STEPS_ROW(d->R);
        if (!again) { if (sc3_main_hvx_enter(c) != 0) return -38; sc3_ppc_wide(fx, x, d->K); sc3_main_hvx_exit(c); }
        if ((rc = sess_gemv_qk(c, d, fx, fy, again, NULL)) != 0) return rc;
        if (sc3_main_hvx_enter(c) != 0) return -38; sc3_ppc_half(y, fy, SC3_STEPS_ROW(d->R)); sc3_main_hvx_exit(c); return 0; }
    memset(o, 0, sizeof *o); if ((rc = sc3_moe_slice_va(c, d, 0, &o->w)) != 0) return rc;
    o->vtcm = c->vtcm_base; o->M = M; o->K = d->K; o->R = d->R; o->mode = d->mode; o->check = 1u; o->x = x; o->xs = xs; o->y = y; o->ys = ys; c->last_act_mode = 0u;
#ifdef SC3_PP_INT
    o->half = (c->steps_half ^ SC3_STEPS_HALF) >> c->steps_kind & 1u; /* a test bit turns a kind of step round */
    o->odd = c->steps_half >> 19 & 1u;
#endif
    if ((rc = sc3_ppx_reset(o, c->vtcm_size)) == -77 && sc3_qk_tile_bytes(d->mode)) { /* a format the batch step does not unpack, such as Q4_1: row by row, as single tokens go */
        for (uint32_t t = 0; t < M; t++) if ((rc = sc3_steps_mat_rows(c, b, d, x + (size_t)t * xs, xs, y + (size_t)t * ys, ys, 1u, 0)) != 0) return rc;
        return 0; }
    if (rc) return rc;
#ifdef SC3_PXF /* a few tokens, as when guesses are checked: every thread takes strips of its own, the same results (sc3_pp_mat_few.h). That bit, for tests: as many tokens go */
    if (M <= SC3_PXF_M && !(c->steps_half >> 15 & 1u) && sc3_pxf_reset_any(&c->pxf, o, c->vtcm_size) == 0) { c->pxf_on = 1u; rc = sc3_tok_phase(c, 52u); c->pxf_on = 0u; return rc; }
#endif
    if (M > o->P && !(c->steps_half >> 23 & 1u)) sc3_ppx_long(o); /* more than one pass: twice as many tokens in each, so the weights are loaded and unpacked half as often; that bit, for tests: as before */
    return sc3_tok_phase(c, 52u);
}
static int sc3_steps_mat_at(struct sc3_ctx *c, const struct sc3_steps_places *b, const struct sc3_desc *d, const __fp16 *x, __fp16 *y, uint32_t M, int again) { return sc3_steps_mat_rows(c, b, d, x, d->K, y, SC3_STEPS_ROW(d->R), M, again); }
#ifdef SC3_STEPS_AHEAD
static int sc3_steps_mats(struct sc3_ctx *c, const struct sc3_steps_places *b, const uint32_t *desc, __fp16 *const *y, const uint32_t *ys, uint32_t n, const __fp16 *x, uint32_t M, const uint8_t *lo);
#endif
static int sc3_steps_mat(struct sc3_ctx *c, const struct sc3_steps_places *b, uint32_t desc, const __fp16 *x, __fp16 *y, uint32_t M, int again) {
#ifdef SC3_STEPS_AHEAD
    if (M == 1u && c->nx.on && c->nx.n == 1u && c->nx.desc[0] == desc) { const uint32_t ys = SC3_STEPS_ROW(c->hdr->desc[desc].R); return sc3_steps_mats(c, b, &desc, &y, &ys, 1u, x, 1u, NULL); }
#endif
    return sc3_steps_mat_at(c, b, &c->hdr->desc[desc], x, y, M, again); }
#ifdef SC3_STEPS_AHEAD
/* the job of these matrices, above the rows of the norms, may ask for its weights from now on. Bit 27, for tests: never */
static void sc3_steps_early(struct sc3_ctx *c, const struct sc3_steps_places *b, const uint32_t *desc, uint32_t n) {
    struct sc3_steps_early *a = &c->nx; struct sc3_mats *o = &a->m; const struct sc3_desc *D = c->hdr->desc; if (a->on || !n || n > SC3_MATS || c->vtcm_size <= SC3_STEPS_EARLY_AT || c->steps_half >> 27 & 1u) return;
    const uint32_t K = D[desc[0]].K; float *f = b->res - K; o->vtcm = c->vtcm_base + SC3_STEPS_EARLY_AT; o->x = f; o->K = K; o->n = n;
    for (uint32_t i = 0; i < n; i++) { const struct sc3_desc *d = &D[desc[i]]; f -= SC3_STEPS_ROW(d->R); if (d->K != K || sc3_moe_slice_va(c, d, 0, &o->m[i].w) != 0) return; o->m[i].out = f; o->m[i].mode = d->mode; o->m[i].R = d->R; a->desc[i] = desc[i]; }
    if (sc3_mats_plan(o, c->vtcm_size - SC3_STEPS_EARLY_AT) != 0) return;
    a->low = f; a->n = n; a->on = 1u;
}
static int sc3_steps_early_drop(struct sc3_ctx *c) { if (!c->nx.on) return 0; c->nx.on = 0u; return sc3_tok_phase(c, 56u); }
/* the matrices step q begins with, in the order in which it asks for them; 0: none that can be loaded ahead */
static uint32_t sc3_steps_first(const struct sc3_ctx *c, const struct sc3_step *q, uint32_t d[SC3_MATS]) {
    const struct sc3_steps_head *h = (const struct sc3_steps_head *)(c->w_base + c->hdr->chain_tab_off); uint32_t n = 0;
    if (q->kind == SC3_STEP_GDNX) { const struct sc3_gdnx_layer *g = (const struct sc3_gdnx_layer *)SC3_STEPS_TAB(c->w_base, h->gdn) + q->index; d[n++] = g->qkv_desc;
#ifdef SC3_STEPS_MULTI
        const struct sc3_gdnx_more *m = sc3_steps_gdn_more_at(c->w_base, h, q->index); if (m) { d[n++] = m->k_desc; d[n++] = m->v_desc; }
#endif
        d[n++] = g->gate_desc; d[n++] = g->ba_desc; }
    else if (q->kind == SC3_STEP_ATT) { const struct sc3_att_layer *g = sc3_steps_att_of(c, q->index);
#ifdef SC3_STEPS_MULTI
        const struct sc3_att_more *m = sc3_steps_att_more_at(c->w_base, h, q->index); if (m) { d[0] = m->k_desc; return 1u; }
#endif
        d[n++] = g->q_desc; if (!g->reads) { d[n++] = g->k_desc; if (g->v_desc != g->k_desc) d[n++] = g->v_desc; } if (g->z_own) d[n++] = g->z_desc; }
#ifdef SC3_STEPS_MULTI
    else if (q->kind == SC3_STEP_ROUTE) { d[n++] = sc3_steps_exp_of(c, q->index)->router_desc; d[n++] = sc3_steps_exp_more_at(c->w_base, h, q->index)->in_desc; }
#endif
    return n;
}
/* not inlined, as sc3_steps_route */ __attribute__((noinline)) static void sc3_steps_early_next(struct sc3_ctx *c, const struct sc3_steps_places *b, const struct sc3_step *q) { uint32_t d[SC3_MATS]; sc3_steps_early(c, b, d, sc3_steps_first(c, q, d)); }
#endif
/* n matrices times the same x of M rows, a result a row of ys[i] values in y[i]. One row: in one go, where the formats and the room between `lo` and the residual allow it */
static int sc3_steps_mats(struct sc3_ctx *c, const struct sc3_steps_places *b, const uint32_t *desc, __fp16 *const *y, const uint32_t *ys, uint32_t n, const __fp16 *x, uint32_t M, const uint8_t *lo) {
    const struct sc3_desc *D = c->hdr->desc; const uint32_t W = sc3_steps_width(c); struct sc3_mats *o = &c->mats; int rc;
#ifdef SC3_STEPS_AHEAD
    if (M == 1u && c->nx.on) { struct sc3_steps_early *a = &c->nx;
        if (a->n == n && !memcmp(a->desc, desc, n * sizeof *desc) && (const uint8_t *)a->low >= lo) { /* its first weights are here or on their way */
            memcpy(o, &a->m, sizeof *o); a->on = 0u;
            c->last_act_mode = 0u; if (sc3_main_hvx_enter(c) != 0) return -38; sc3_ppc_wide((float *)(uintptr_t)o->x, x, o->K); sc3_main_hvx_exit(c);
            if ((rc = sc3_tok_phase(c, 63u)) != 0) return rc;
            if (sc3_main_hvx_enter(c) != 0) return -38; for (uint32_t i = 0; i < n; i++) sc3_ppc_half(y[i], o->m[i].out, SC3_STEPS_ROW(o->m[i].R)); sc3_main_hvx_exit(c); return 0; }
        if ((rc = sc3_steps_early_drop(c)) != 0) return rc; }
#endif
    if (M == 1u && n <= SC3_MATS && !(c->steps_half >> 30 & 1u)) { /* that bit, for tests: matrix by matrix */
        float *f = b->res - W; o->vtcm = c->vtcm_base; o->x = f; o->K = W; o->n = n;
        for (uint32_t i = 0; i < n; i++) { const struct sc3_desc *d = &D[desc[i]]; f -= SC3_STEPS_ROW(d->R); if (d->K != W) return -77; o->m[i].out = f; o->m[i].mode = d->mode; o->m[i].R = d->R; if ((rc = sc3_moe_slice_va(c, d, 0, &o->m[i].w)) != 0) return rc; }
        if ((const uint8_t *)f >= lo && sc3_mats_plan(o, c->vtcm_size) == 0) { c->last_act_mode = 0u;
            if (sc3_main_hvx_enter(c) != 0) return -38; sc3_ppc_wide((float *)(uintptr_t)o->x, x, W); sc3_main_hvx_exit(c);
            if ((rc = sc3_tok_phase(c, 63u)) != 0) return rc;
            if (sc3_main_hvx_enter(c) != 0) return -38; for (uint32_t i = 0; i < n; i++) sc3_ppc_half(y[i], o->m[i].out, SC3_STEPS_ROW(o->m[i].R)); sc3_main_hvx_exit(c); return 0; } }
    for (uint32_t i = 0; i < n; i++) if ((rc = sc3_steps_mat_rows(c, b, &D[desc[i]], x, W, y[i], ys[i], M, i != 0u)) != 0) return rc;
    return 0;
}
#define SC3_STEPS_GATED(act) (SC3_PPC_GATED | (act) << 8) /* a dense layer's product, with its activation */
_Static_assert(SC3_PPC_GELU == SC3_ACT_GELU, "the same numbers");
static int sc3_steps_elem(struct sc3_ctx *c, uint32_t what, uint32_t W, const __fp16 *a, __fp16 *b, uint32_t M, const struct sc3_conv_layer *g) {
    struct sc3_ppc *o = &c->ppc; int rc; memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->W = W; o->what = what & 255u; o->act = what >> 8; o->a = a; o->b = b; c->last_act_mode = 0u;
    if (g) { o->len = g->len; o->taps = (const float *)(c->arena_base[g->taps_arena] + g->taps_off); o->state = (const float *)(c->arena_base[g->state_arena] + g->state_off); }
    return (rc = sc3_ppc_reset(o)) != 0 ? rc : sc3_tok_phase(c, 64u);
}
/* rows of gate and up to load, sc3_steps_own_ok */
static uint32_t sc3_steps_own(const struct sc3_ctx *c, uint32_t own, uint32_t F) { return own && !(c->steps_half >> 20 & 1u) ? own : F; }
/* up = act(gate x) up x for M rows of x; rows of F values, of which `own` are more than padding */
static int sc3_steps_gated(struct sc3_ctx *c, const struct sc3_steps_places *b, const struct sc3_desc *gate, const struct sc3_desc *more, const __fp16 *x, __fp16 *ga, __fp16 *up, uint32_t M, uint32_t act, uint32_t own) {
    struct sc3_desc g = *gate, u = *more; const uint32_t F = g.R; struct sc3_ppc *o = &c->ppc; int rc; g.R = u.R = sc3_steps_own(c, own, F);
#ifdef SC3_STEPS_MULTI
    if (act == SC3_ACT_RELU2) { if ((rc = sc3_steps_mat_rows(c, b, &u, x, u.K, ga, F, M, 0)) != 0) return rc; } else /* no gate: up = act(up x) */
#endif
    if ((rc = sc3_steps_mat_rows(c, b, &g, x, g.K, ga, F, M, 0)) != 0 || (rc = sc3_steps_mat_rows(c, b, &u, x, u.K, up, F, M, 1)) != 0) return rc;
    memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->what = SC3_PPC_GATED; o->act = act; o->M = M; o->W = F; o->from = g.R < F ? g.R : 0u; o->a = ga; o->b = up; c->last_act_mode = 0u;
    return (rc = sc3_ppc_reset(o)) != 0 ? rc : sc3_tok_phase(c, 64u);
}
#ifdef SC3_SWAP
/* the gate, up and down of an expert in place p of the reserve, instead of a slot of the layer's own matrices. gate 0: d[0] is not looked at. Not inlined, for its stack */
__attribute__((noinline)) static void sc3_exp_spare(const struct sc3_ctx *c, uint32_t p, const uint32_t stride[3], int gate, struct sc3_desc *const d[3]) {
    uint32_t off[3]; const int one = gate && d[0]->arena_id == d[1]->arena_id && d[1]->blob_off - d[0]->blob_off == stride[0] / 2u; /* halves of one tensor */ sc3_sw_parts(stride, gate, one, off);
    for (uint32_t m = !gate; m < 3u; m++) { d[m]->arena_id = c->sw.place.area; d[m]->blob_off = c->sw.place.at + p * c->sw.place.size + off[m]; }
}
#define SC3_EXP_SPARE 0x80000000u /* in the place of a token's expert: one of the reserve */
/* where a token's experts lie, for sc3_steps_slices. Not inlined, for the stack below the stream */
__attribute__((noinline)) static int sc3_exp_places(struct sc3_ctx *c, uint32_t index, const uint32_t *ids, uint32_t k, uint32_t *at) {
    const int rc = sc3_sw_places(&c->sw, index, ids, k, at); if (rc || !sc3_sw_on(&c->sw, index)) return rc;
    const uint32_t own = c->sw.h->layer[index].slots; for (uint32_t j = 0; j < k; j++) if (at[j] >= own) at[j] = SC3_EXP_SPARE | (at[j] - own); return 0;
}
/* the same for a token's stream: to[] of gate, up and down */
__attribute__((noinline)) static int sc3_exp_spare_va(struct sc3_ctx *c, const uint32_t d[3], const uint32_t stride[3], uint32_t p, uint64_t *const to[3]) {
    struct sc3_desc t[3] = { c->hdr->desc[d[0]], c->hdr->desc[d[1]], c->hdr->desc[d[2]] }; struct sc3_desc *const u[3] = { t, t + 1, t + 2 }; const int gate = d[0] != d[1]; int rc; sc3_exp_spare(c, p, stride, gate, u);
    for (uint32_t k = !gate; k < 3u; k++) if ((rc = sc3_moe_slice_va(c, u[k], 0u, to[k])) != 0) return rc; if (!gate) *to[0] = *to[1]; return 0;
}
#endif
/* the job's layers: where their weights lie, and how much each counts */
static int sc3_steps_slices(struct sc3_ctx *c, const uint32_t d[3], const uint32_t stride[3], const uint32_t *ids, const float *wgt, uint32_t n) {
    struct sc3_moea *j = &c->ffn; int rc;
    for (uint32_t s = 0; s < n; s++) { uint64_t *const to[3] = { &j->gate[s], &j->up[s], &j->down[s] }; j->wgt[s] = wgt ? wgt[s] : 1.0f;
#ifdef SC3_SWAP
        if (ids && ids[s] & SC3_EXP_SPARE) { if ((rc = sc3_exp_spare_va(c, d, stride, ids[s] & ~SC3_EXP_SPARE, to)) != 0) return rc; continue; }
#endif
        for (uint32_t k = 0; k < 3u; k++) if ((rc = sc3_moe_slice_va(c, &c->hdr->desc[d[k]], (uint64_t)(ids ? ids[s] : s) * stride[k], to[k])) != 0) return rc; }
    return 0;
}
/* One token through n dense layers of one size, their results weighted and added: experts, the parts of a wide layer, or one layer. The weights of all of them stream in one go (sc3_moe_any.c), inputs in between stay floats.
 * d: gate, up, down of layer 0; id e lies e * stride further. h, or NULL: ids and wgt are not known yet, the threads choose first; without a place for the router's input it is x. 1: these sizes or formats do not fit, nothing is done */
#ifdef SC3_STEPS_MULTI
#define SC3_STEPS_IN_WIDTH D[d[0]].K /* experts may work with fewer numbers than the model */
#else
#define SC3_STEPS_IN_WIDTH sc3_steps_width(c)
#endif
static int sc3_steps_stream(struct sc3_ctx *c, const struct sc3_steps_places *b, const uint32_t d[3], const uint32_t stride[3], const uint32_t *ids, const float *wgt, uint32_t n, uint32_t act, uint32_t own, const struct sc3_moea_choice *h) {
    const struct sc3_desc *D = c->hdr->desc; const uint32_t W = SC3_STEPS_IN_WIDTH; struct sc3_moea *j = &c->ffn; int rc; if (n > SC3_MOEA_TOPK || c->steps_half >> 31) return 1; /* the top bit, for tests: matrix by matrix */ uint64_t t0 = HAP_perf_get_qtimer_count(), t1;
#define SC3_STEPS_T(k) (t1 = HAP_perf_get_qtimer_count(), c->steps_t[k] += (uint32_t)(t1 - t0), t0 = t1)
    j->z = (struct sc3_moea_size){ .n_experts = n, .topk = n, .D = W, .FF = D[d[0]].R, .SH = 0u, .mode = { D[d[0]].mode, D[d[0]].mode, D[d[1]].mode, D[d[2]].mode } }; /* no router runs: the first is only looked at */
    if (sc3_moea_plan(&j->z, c->vtcm_size, &j->m) != SC3_MOEA_OK) return 1;
    float *x = b->res - W, *y = x - W; j->own = sc3_steps_own(c, own, j->z.FF); j->xh = b->x; memset(&j->ch, 0, sizeof j->ch); if (h) { j->ch = *h; if (!h->xh) j->ch.x = x; if (sc3_moea_choice_plan(j) != 0) return 1; }
    j->vtcm = c->vtcm_base; j->x = x; j->out = y; j->logits = NULL; j->gate_vec = NULL; j->g = 1.0f; j->act = act; j->single = c->steps_half >> 14 & 1u; c->last_act_mode = 0u;
#ifdef SC3_STEPS_MULTI
    j->bare = act == SC3_ACT_RELU2;
#endif
    if (!h && (rc = sc3_steps_slices(c, d, stride, ids, wgt, n)) != 0) return rc;
    SC3_STEPS_T(1);
    sc3_moea_all(j); if ((rc = sc3_tok_phase(c, 60u)) != 0) return rc;
    if (h) { c->steps_t[16] += (uint32_t)(j->t[4] - t0); c->steps_t[0] += (uint32_t)(j->t[5] - t0); t0 = j->t[5]; }
    for (uint32_t i = 0; i < 4u; i++) { c->steps_t[2u + i] += (uint32_t)(j->t[i] - t0); t0 = j->t[i]; }
    if (sc3_main_hvx_enter(c) != 0) return -38;
    sc3_ppc_half(b->y, y, W); sc3_main_hvx_exit(c); SC3_STEPS_T(6); c->steps_t[7]++; return 0;
#undef SC3_STEPS_T
}
static int sc3_steps_dense(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, uint8_t *work, uint32_t M, uint32_t cap) {
    const struct sc3_dense_layer *g = (const struct sc3_dense_layer *)SC3_STEPS_TAB(c->w_base, ((const struct sc3_steps_head *)(c->w_base + c->hdr->chain_tab_off))->dense) + index; const uint32_t F = c->hdr->desc[SC3_STEPS_FIRST(g)].R; int rc;
    if (g->up_desc == SC3_STEP_NO_NORM) { __fp16 *ga = (__fp16 *)work, *up = ga + (size_t)cap * F; struct sc3_ppc *o = &c->ppc; uint64_t t0 = HAP_perf_get_qtimer_count(), t1;
#define SC3_STEPS_T(k) (t1 = HAP_perf_get_qtimer_count(), c->steps_t[k] += M == 1u ? (uint32_t)(t1 - t0) : 0u, t0 = t1)
        if ((rc = sc3_steps_mat(c, b, g->gate_desc, b->x, ga, M, 0)) != 0) return rc;
        SC3_STEPS_T(19);
        memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->what = SC3_PPC_PART; o->M = M; o->W = F; o->a = b->in + g->in_at; o->from = g->in_row; o->b = up; if ((rc = sc3_ppc_reset(o)) != 0 || (rc = sc3_tok_phase(c, 64u)) != 0) return rc;
        if ((rc = sc3_steps_elem(c, SC3_STEPS_GATED(g->act), F, ga, up, M, NULL)) != 0) return rc;
        SC3_STEPS_T(20); if ((rc = sc3_steps_mat(c, b, g->down_desc, up, b->y, M, 0)) != 0) return rc;
        SC3_STEPS_T(21); c->steps_t[22] += M == 1u; return 0; }
#undef SC3_STEPS_T
    if (M == 1u) { const uint32_t d[3] = { SC3_STEPS_FIRST(g), g->up_desc, g->down_desc }, none[3] = { 0, 0, 0 }; if ((rc = sc3_steps_stream(c, b, d, none, NULL, NULL, 1u, g->act, g->own, NULL)) != 1) return rc; }
    __fp16 *ga = (__fp16 *)work, *up = ga + (size_t)cap * F;
    if ((rc = sc3_steps_gated(c, b, &c->hdr->desc[SC3_STEPS_FIRST(g)], &c->hdr->desc[g->up_desc], b->x, ga, up, M, g->act, g->own)) != 0) return rc;
    return sc3_steps_mat(c, b, g->down_desc, up, b->y, M, 0);
}
__attribute__((used)) static const char sc3_steps_join_mark[] = SC3_STEPS_JOIN_MARK;
/* SC3_STEP_IN: b->res still holds the embeddings; the host's part of the numbers stands at b->in */
static int sc3_steps_in(struct sc3_ctx *c, const struct sc3_step *p, const struct sc3_steps_places *b, uint8_t *work, uint32_t M, uint32_t cap) {
    const struct sc3_desc *d = &c->hdr->desc[p->index]; const uint32_t W = sc3_steps_width(c); struct sc3_ppc *o = &c->ppc; __fp16 *y = (__fp16 *)work; int rc;
    if ((uint64_t)M * d->R * 2u > SC3_STEPS_IN_BYTES(cap) || work + (uint64_t)M * d->R * 2u + SC3_STEPS_ONE(d->K, SC3_STEPS_ROW(d->R)) > (uint8_t *)b->res) return -77;
    sc3_lean_in(b->in, (size_t)M * d->R * 2u);
    memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->what = SC3_PPC_HALF; o->M = M; o->W = W; o->sum = b->res; o->b = b->x; if ((rc = sc3_ppc_reset(o)) != 0 || (rc = sc3_tok_phase(c, 64u)) != 0) return rc;
    if ((rc = sc3_steps_mat(c, b, p->index, b->x, y, M, 0)) != 0) return rc;
    memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->what = SC3_PPC_INPUTS; o->M = M; o->W = d->R; o->len = p->norm_out; o->a = y; o->b = b->in; o->taps = (const float *)(c->arena_base[p->arena] + p->norm_in); memcpy(&o->eps, &p->eps_bits, 4); if ((rc = sc3_ppc_reset(o)) != 0) return rc;
    return sc3_tok_phase(c, 64u);
}
#ifdef SC3_STEPS_UNDOES
__attribute__((used)) static const char sc3_steps_undo_mark[] = SC3_STEPS_UNDO_MARK;
/* SC3_STEPS_CHECK: where a layer's tokens wait, and how many of them the text has kept. *u NULL: there is no place. 0; -57: this request does not begin within them, or a check has no place, or too many tokens */
static int sc3_steps_kept(struct sc3_ctx *c, uint32_t arena, uint32_t off, uint32_t pos, uint32_t M, struct sc3_steps_undo **u, uint32_t *keep) {
    struct sc3_steps_undo *const z = off ? (struct sc3_steps_undo *)(c->arena_base[arena] + off) : NULL; *u = z; *keep = z && z->n ? pos - z->pos : 0u;
    return (c->check && !z) || (z && (z->n > SC3_STEPS_CHECK_M || z->side > 1u || *keep > z->n)) || ((c->check || *keep) && M > SC3_STEPS_CHECK_M) ? -57 : 0; }
/* the layer has run: its tokens wait, or are in the state */
static void sc3_steps_checked(const struct sc3_ctx *c, struct sc3_steps_undo *u, uint32_t pos, uint32_t M, uint32_t side) { if (!u) return; u->pos = pos; u->side = side; u->n = c->check ? M : 0u; }
#endif
static int sc3_steps_conv(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, uint8_t *work, uint32_t pos, uint32_t M, uint32_t cap) {
    const struct sc3_conv_layer *g = (const struct sc3_conv_layer *)SC3_STEPS_TAB(c->w_base, ((const struct sc3_steps_head *)(c->w_base + c->hdr->chain_tab_off))->conv) + index; const uint32_t W = sc3_steps_width(c); int rc;
    __fp16 *in = (__fp16 *)work, *y = in + (size_t)cap * 3u * W;
#ifdef SC3_STEPS_UNDOES
    struct sc3_steps_undo *u; uint32_t keep; struct sc3_conv_layer w = *g; if ((rc = sc3_steps_kept(c, g->state_arena, g->undo_off, pos, M, &u, &keep)) != 0) return rc;
    if (u && u->n) w.state_off = g->undo_off + 128u + keep * W * 4u; /* the history of the tokens that stay */
    if (c->check) { if ((rc = sc3_steps_mat(c, b, g->in_desc, b->x, in, M, 0)) != 0 || (rc = sc3_steps_elem(c, SC3_PPC_CONV, W, in, y, M, &w)) != 0 || (rc = sc3_steps_mat(c, b, g->out_desc, y, b->y, M, 0)) != 0) return rc;
        if (sc3_main_hvx_enter(c) != 0) return -38; sc3_ppc_rows(&c->ppc, (float *)(u + 1), 1 - (int32_t)g->len, g->len - 1u + M); sc3_main_hvx_exit(c); sc3_steps_checked(c, u, pos, M, 0u); return 0; }
    if (w.state_off != g->state_off) { memcpy(c->arena_base[g->state_arena] + g->state_off, c->arena_base[g->state_arena] + w.state_off, (size_t)(g->len - 1u) * W * 4u); u->n = 0u; }
#endif
    if ((rc = sc3_steps_mat(c, b, g->in_desc, b->x, in, M, 0)) != 0 || (rc = sc3_steps_elem(c, SC3_PPC_CONV, W, in, y, M, g)) != 0 || (rc = sc3_steps_mat(c, b, g->out_desc, y, b->y, M, 0)) != 0) return rc;
    if (M == 1u) return sc3_steps_elem(c, SC3_PPC_MOVE, W, in, y, 1u, g);
    if (sc3_main_hvx_enter(c) != 0) return -38;
    sc3_ppc_state(&c->ppc, (float *)(c->arena_base[g->state_arena] + g->state_off)); sc3_main_hvx_exit(c); return 0; /* last, so that an error leaves the state as it was */
}
#ifndef SC3_PPT_CTL
_Static_assert(SC3_ATT_PLANE(4096u, 256u, SC3_KV_TILE5) == SC3_PPT_PLANE(4096u, 256u, SC3_KV_TILE5) && SC3_ATT_GATE_HEAD == SC3_PPT_GATE_HEAD && SC3_ATT_GATE_NONE == SC3_PPT_GATE_NONE && SC3_ATT_GATE_VALUE == SC3_PPT_GATE_VALUE, "both sides of the attention's table");
static int sc3_steps_att_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) { /* thread 7 has HMX, the others wait for it and it for them */
    struct sc3_ppt *o = &c->ppt; const int hmx = tid == SC3_PPT_HVX; int rc;
#ifdef SC3_STEPS_MULTI
    if (c->pr) { struct sc3_ppr *p = &c->ppr; const int own = hmx && p->what == SC3_PPR_FSCORE; if (own && HAP_compute_res_hmx_lock(c->vtcm_rctx) != 0) { sc3_ppr_fail(p, -42); return -42; }
        uint64_t last = HAP_perf_get_qtimer_count(); while ((rc = sc3_ppr_poll(p, r, tid)) == 0 || rc == 1) { SC3_YIELD(); const uint64_t n = HAP_perf_get_qtimer_count(); if (rc) { last = n; continue; } if (n - last > SC3_PP_STALL) sc3_ppr_fail(p, -38); asm volatile("pause(#64)"); }
        if (own) HAP_compute_res_hmx_unlock(c->vtcm_rctx); return rc < 0 ? !hmx && sc3_moeo_drain(r) ? -41 : rc : 0; }
#endif
    const int lock = hmx && (!o->one || (c->steps_half >> 29 & 1u)); /* one token goes past the vector threads alone; that bit, for tests: lock HMX as well */
    if (lock && HAP_compute_res_hmx_lock(c->vtcm_rctx) != 0) { sc3_ppt_fail(o, -42); return -42; }
    uint64_t last = HAP_perf_get_qtimer_count(), t0 = last; uint32_t was = 0u;
    while ((rc = sc3_ppt_poll(o, r, tid)) == 0 || rc == 1) { const uint64_t n = HAP_perf_get_qtimer_count(); if (hmx && o->M == 1u) { const uint32_t p = atomic_load_explicit(&o->phase.v, memory_order_acquire); if (p != was) { if (was < 3u || was < o->last) c->steps_t[10u + (was < 2u ? was : 2u)] += (uint32_t)(n - t0); t0 = n; was = p; } } /* times of the phases */
        if (rc) { last = n; continue; } if (n - last > SC3_PP_STALL) sc3_ppt_fail(o, -38); SC3_YIELD(); asm volatile("pause(#64)"); }
    if (lock) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
#endif
#ifdef SC3_STEPS_MULTI
_Static_assert(SC3_PPR_WORDS(5000) * 4u * 7u == SC3_STEPS_ROWS_BITS(7, 5000) && SC3_PPR_WORDS(4097) * 4u == SC3_STEPS_ROWS_BITS(1, 4097) && SC3_PPR_ROWS(4097) <= 4097u + 32u && SC3_PPR_MAX_H == SC3_ATT_MORE_H, "the loader's sum is the step's");
#endif
_Static_assert(SC3_STEPS_ATT_WORK(1024, 900, 8192, 1024, 16, 512, 2816) == 1024ull * 2u * (8192u + 2u * 1024u) + SC3_PPT_WORK(900, 16, 512) + SC3_STEPS_ONE(8192, 2816), "the loader's sum is the step's");
#ifdef SC3_STEPS_MULTI
/* which rows the tokens read (struct sc3_att_more, sc3_pp_rows.h): their bits at the beginning of the work area, SC3_STEPS_ROWS_BITS(M, pos + M); *keep NULL: all of them. The tokens' keys are stored in any case */
static int sc3_steps_visible_phase(struct sc3_ctx *c, uint32_t what) { struct sc3_ppr *o = &c->ppr; int rc; o->what = what; if ((rc = sc3_ppr_reset(o)) != 0) return rc; c->last_act_mode = 0u; c->pr = 1u; rc = sc3_tok_phase(c, 58u); c->pr = 0u; return rc; }
/* not inlined, as sc3_steps_route */ __attribute__((noinline)) static int sc3_steps_visible(struct sc3_ctx *c, const struct sc3_att_layer *g, const struct sc3_att_more *m, const struct sc3_steps_places *b, uint8_t *work, uint32_t pos, uint32_t M, const uint32_t **keep) {
    const uint32_t W = sc3_steps_width(c), end = pos + M, Q = m->heads * m->d, some = end > m->top; const uint8_t *w = c->arena_base[g->w_arena]; struct sc3_ppr *o = &c->ppr; int rc;
    __fp16 *k = (__fp16 *)(work + (some ? SC3_STEPS_ROWS_BITS(M, end) : 0u)), *q = k + (size_t)M * m->d; float *wt = (float *)(q + (size_t)M * Q); __fp16 *y = (__fp16 *)(wt + (size_t)M * 32u); const uint64_t room = (uint8_t *)y < (uint8_t *)b->res ? (uint64_t)((uint8_t *)b->res - (uint8_t *)y) : 0u, one = SC3_PPR_ROWS(end) * 4ull;
    if (room < (uint64_t)M * W * 2u + SC3_STEPS_ONE(W, Q) || (some && room < one)) return -77;
    memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->pos = pos; o->W = W; o->H = m->heads; o->d = m->d; o->top = m->top; memcpy(&o->eps, &m->eps_bits, 4); o->kc = c->arena_base[g->kv_arena] + m->k_off; o->wt = wt; o->q = q; o->k = k; o->x = b->x; o->y = y; o->proj = (const float *)(w + m->proj_off);
    if ((rc = sc3_steps_mat(c, b, m->k_desc, b->x, k, M, 0)) != 0) return rc; o->norm = (const float *)(w + m->k_norm_off); o->bias = (const float *)(w + m->k_bias_off); if ((rc = sc3_steps_visible_phase(c, SC3_PPR_KEYS)) != 0) return rc;
    if (!some) return 0;
    o->keep = (uint32_t *)work; o->norm = (const float *)(w + m->q_norm_off); o->bias = (const float *)(w + m->q_bias_off); if ((rc = sc3_steps_visible_phase(c, SC3_PPR_INPUT)) != 0 || (rc = sc3_steps_mat(c, b, m->q_desc, y, q, M, 0)) != 0) return rc;
    o->scores = (float *)y; uint64_t fit = room / SC3_PPR_FAST_B(end) & ~31ull; /* tokens whose scores have room at once */
    if (!(c->steps_half >> 22 & 1u) /* for tests, and only a batch comes here: the way without HMX in any case */ && M > 1u && fit && sc3_ppr_fits(o)) { o->k_norm = (const float *)(w + m->k_norm_off); o->k_bias = (const float *)(w + m->k_bias_off); sc3_ppl_flush(); /* the scores' lines, too */
        for (o->t0 = pos < m->top ? (m->top - pos) & ~31u : 0u; o->t0 < M; o->t0 += o->T) { o->T = M - o->t0 < fit ? M - o->t0 : (uint32_t)fit; if ((rc = sc3_steps_visible_phase(c, SC3_PPR_FSCORE)) != 0 || (rc = sc3_steps_visible_phase(c, SC3_PPR_FPICK)) != 0) return rc; }
        *keep = o->keep; return 0; }
    fit = room / one;
    for (o->t0 = pos < m->top ? m->top - pos : 0u; o->t0 < M; o->t0 += o->T) { o->T = M - o->t0 < fit ? M - o->t0 : (uint32_t)fit; if ((rc = sc3_steps_visible_phase(c, SC3_PPR_SCORE)) != 0 || (rc = sc3_steps_visible_phase(c, SC3_PPR_PICK)) != 0) return rc; }
    *keep = o->keep; return 0;
}
#endif
#ifdef SC3_STEPS_MULTI
/* for tests: how many different rows 32 neighbouring tokens read together. So many would have to be fetched if attention left the others out */
__attribute__((noinline)) static void sc3_steps_union(struct sc3_ctx *c, const uint32_t *keep, uint32_t kw, uint32_t M) {
    for (uint32_t t = 0; t < M; t += 32u, c->steps_t[56]++) for (uint32_t i = 0; i < kw; i += 2u) { uint64_t z = 0;
#pragma clang loop vectorize(disable)
        for (uint32_t k = t; k < M && k < t + 32u; k++) z |= *(const uint64_t *)(keep + (size_t)k * kw + i); c->steps_t[55] += (uint32_t)__builtin_popcountll(z); }
}
#endif
/* rows of the cache from pos on are written; after an error they are to be written again, as with every other cache */
static int sc3_steps_att(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, uint8_t *work, uint32_t pos, uint32_t M, uint32_t cap) {
    const struct sc3_att_layer *g = sc3_steps_att_of(c, index); struct sc3_ppt *o = &c->ppt; const uint8_t *w = c->arena_base[g->w_arena]; const uint32_t Q = g->heads * g->hd, K = g->kv_heads * g->hd, qs = g->gate == SC3_ATT_GATE_VALUE ? 2u * Q : c->hdr->desc[g->o_desc].K; int rc; uint64_t t0 = HAP_perf_get_qtimer_count(), t1;
#define SC3_STEPS_T(k, more) (t1 = HAP_perf_get_qtimer_count(), c->steps_t[M == 1u ? (k) : (more)] += (uint32_t)(t1 - t0), t0 = t1)
#ifdef SC3_STEPS_MULTI
    const struct sc3_att_more *m = sc3_steps_att_more_at(c->w_base, sc3_steps_head_of(c), index); const uint32_t *keep = NULL;
    if (m) { if ((rc = sc3_steps_visible(c, g, m, b, work, pos, M, &keep)) != 0) return rc; if (keep) work += SC3_STEPS_ROWS_BITS(M, pos + M); SC3_STEPS_T(33, 50);
        if (keep && M > 1u && c->steps_half >> 26 & 1u) { sc3_steps_union(c, keep, SC3_PPR_WORDS(pos + M), M); t0 = HAP_perf_get_qtimer_count(); } }
#endif
    /* a gate a value: a row of queries, then as many gates */
    __fp16 *q = (__fp16 *)work, *k = q + (size_t)cap * qs, *v = k + (size_t)cap * K; uint8_t *rest = (uint8_t *)(v + (size_t)cap * K);
    if (rest + SC3_PPT_WORK(M, g->heads, g->hd) + SC3_STEPS_ONE(qs, sc3_steps_width(c)) > (uint8_t *)b->res) return -77;
    if (g->reads) { const uint32_t d[2] = { g->q_desc, g->z_desc }, ys[2] = { qs, qs }; __fp16 *const y[2] = { q, q + Q }; if ((rc = sc3_steps_mats(c, b, d, y, ys, g->z_own ? 2u : 1u, b->x, M, rest)) != 0) return rc; }
    else { const uint32_t one = g->v_desc == g->k_desc, d[4] = { g->q_desc, g->k_desc, one ? g->z_desc : g->v_desc, g->z_desc }, ys[4] = { qs, SC3_STEPS_ROW(K), one ? qs : SC3_STEPS_ROW(K), qs }; __fp16 *const y[4] = { q, k, one ? q + Q : v, q + Q }; if ((rc = sc3_steps_mats(c, b, d, y, ys, (g->z_own ? 4u : 3u) - one, b->x, M, rest)) != 0) return rc;
      if (one) memcpy(v, k, (size_t)M * K * sizeof *v); } /* one matrix makes both: its rows once more, before the keys are normalized in their place */
    SC3_STEPS_T(8, 51);
    if (g->gate != SC3_ATT_GATE_VALUE && qs > Q) for (uint32_t t = 0; t < M; t++) memset(q + (size_t)t * qs + Q, 0, (qs - Q) * sizeof *q); /* no head writes there; the matrix behind reads it */
    { const uint32_t bo[3] = { g->q_bias_off, g->k_bias_off, g->v_bias_off }, br[3] = { qs, K, K }; __fp16 *const y[3] = { q, k, v };
      for (int i = 0; i < 3; i++) if (bo[i]) { struct sc3_ppc *a = &c->ppc; memset(a, 0, sizeof *a); a->vtcm = c->vtcm_base; a->vtcm_size = c->vtcm_size; a->what = SC3_PPC_ADD; a->M = M; a->W = br[i]; a->b = y[i]; a->taps = (const float *)(w + bo[i]); if ((rc = sc3_ppc_reset(a)) != 0 || (rc = sc3_tok_phase(c, 64u)) != 0) return rc; } }
    memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->pos = pos; o->H = g->heads; o->G = g->kv_heads; o->hd = g->hd; o->rot = g->rot; o->window = g->window; o->gate = g->gate; o->v_norm = g->v_norm; o->reads = g->reads; o->kinds = g->kv_type; o->plain = g->plain_keys; o->apart = c->steps_half >> 25 & 1u; o->few_from = c->steps_half >> 24 & 1u ? 2u : 0u; /* both for tests */ o->late = c->steps_half >> 21 & 1u; /* and this: the token's row stored by a phase of its own */ o->seq_max = g->seq_max; o->wrap = g->ring;
#ifdef SC3_STEPS_MULTI
    if (keep) { o->keep = keep; o->kw = SC3_PPR_WORDS(pos + M); }
#endif
    o->q = q; o->k = k; o->v = v; o->q_norm = g->q_norm_off == SC3_STEP_NO_NORM ? NULL : (const float *)(w + g->q_norm_off); o->k_norm = g->k_norm_off == SC3_STEP_NO_NORM ? NULL : (const float *)(w + g->k_norm_off); o->rope = (const float *)(c->arena_base[g->rope_arena] + g->rope_off) + (size_t)pos * g->rot;
    o->qs = qs; if (g->gate == SC3_ATT_GATE_VALUE) o->z = q + Q;
    if (g->gate == SC3_ATT_GATE_HEAD) { o->x = b->x; o->gate_w = (const float *)(w + g->gate_off); o->W = sc3_steps_width(c); }
    memcpy(&o->eps, &g->eps_bits, 4); memcpy(&o->scale, &g->scale_bits, 4); o->kc = c->arena_base[g->kv_arena] + g->k_off; o->vc = c->arena_base[g->kv_arena] + g->v_off; o->work = rest; o->work_size = (uint64_t)((uint8_t *)b->res - rest) - SC3_STEPS_ONE(qs, sc3_steps_width(c)); c->last_act_mode = 0u;
    if ((rc = sc3_ppt_reset(o)) != 0) return rc;
    SC3_STEPS_T(9, 52); const uint32_t had = c->steps_t[10] + c->steps_t[11] + c->steps_t[12];
    if ((rc = sc3_tok_phase(c, 58u)) != 0) return rc;
    SC3_STEPS_T(13, 52); if (M == 1u) c->steps_t[13] -= c->steps_t[10] + c->steps_t[11] + c->steps_t[12] - had; { uint32_t z = 0; for (uint32_t i = 0; i < SC3_PPT_HVX; i++) z += o->th[i].wait; c->steps_t[M == 1u ? 17 : 54] += z / SC3_PPT_HVX; } /* a thread's mean */
    if ((rc = sc3_steps_mat_rows(c, b, &c->hdr->desc[g->o_desc], q, qs, b->y, SC3_STEPS_ROW(sc3_steps_width(c)), M, 0)) != 0) return rc;
    SC3_STEPS_T(14, 53); c->steps_t[M == 1u ? 15 : 57]++; return 0;
#undef SC3_STEPS_T
}
#include "sc3_steps_exp.inc"
#include "sc3_steps_gdn.inc"
#ifdef SC3_SWAP /* the search has a stack of its own, gone before the steps start; and sc3_steps_batch_run stays a part of its caller, whose room it shares: the queue's thread has 16 KB */
static __attribute__((noinline)) int sc3_steps_slots(struct sc3_ctx *c, int first) { const int rc = sc3_sw_find(&c->sw, c->w_base, c->arena_size[0], c->hdr->ma_flags); if (!rc && first) sc3_sw_tick(&c->sw); return rc; }
#define SC3_STEPS_RUN static inline __attribute__((always_inline))
#else
#define SC3_STEPS_RUN static
#endif
#ifdef SC3_STEPS_MULTI
#define SC3_STEPS_HELD_AT (SC3_STEPS_NS(c) > 1u ? 24576u : 8192u) /* the place after the streams, bytes for each of cap */
#define SC3_STEPS_LAST(i) (SC3_STEPS_NS(c) > 1u && first + (i) + 1u < hdr->chain_n - 1u && p[1].kind == SC3_STEP_OUT) /* streams end as the output layer wants them */
#else
#define SC3_STEPS_HELD_AT 8192u
#define SC3_STEPS_LAST(i) 0
#endif
SC3_STEPS_RUN int sc3_steps_batch_run(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t M, const uint32_t cap, uint32_t *at) {
    const struct sc3_header *hdr = c->hdr; const struct sc3_step *p = sc3_steps_of(c) + first; uint32_t waits = 0u; int rc; const uint32_t tc = sc3_steps_tokens(cap, sc3_steps_width(c)); /* places by cap, rows in them by tc */
    uint8_t *const work = (uint8_t *)SC3_S_PTR(c, SC3_PP_WORK_OFF(hdr, cap));
    const struct sc3_steps_places b = { (float *)SC3_S_PTR(c, SC3_PP_RES_OFF(hdr, cap)), (float *)SC3_S_PTR(c, SC3_PP_RES_OFF(hdr, cap) + (uint64_t)cap * SC3_STEPS_HELD_AT), (__fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr)), (__fp16 *)SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, cap, M)), (__fp16 *)SC3_S_PTR(c, SC3_STEPS_IN_OFF(hdr, cap)), work
#ifdef SC3_STEPS_MULTI
        , (size_t)cap * 2048u
#endif
    };
    uint32_t *tk = (uint32_t *)SC3_S_PTR(c, SC3_CHAIN_TICKS_OFF(hdr)); *at = first;
    if (p->kind == SC3_STEP_IN) { const uint64_t t0 = HAP_perf_get_qtimer_count(); c->steps_kind = p->kind; if ((rc = sc3_steps_in(c, p, &b, work, M, cap)) != 0) return rc; tk[0] = (uint32_t)(HAP_perf_get_qtimer_count() - t0); tk++; p++; first++; if (!--n) return 0; }
    SC3_STEPS_EARLY(if (M == 1u) sc3_steps_early_next(c, &b, p);)
    if ((rc = sc3_steps_between(c, NULL, p, &b, M, &waits)) != 0) return rc;
    for (uint32_t i = 0; i < n; i++, p++) {
        const uint64_t t0 = HAP_perf_get_qtimer_count(); *at = first + i;
        if (p->kind == SC3_STEP_GDN || p->kind == SC3_STEP_FA || p->kind == SC3_STEP_MOE) qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE); /* x goes on by DMA, and y comes back that way */
        /* one token: the norm weights for the end of this step. The cache was emptied after the last token, and one thread would wait for line after line */
        if (M == 1u && !(c->steps_half >> 22 & 1u)) { const struct sc3_step *q = i + 1u < n && p[1].kind != SC3_STEP_SUM ? p + 1 : NULL; sc3_ppn_near(sc3_steps_norm_at(c, p, p->norm_out), sc3_steps_width(c)); if (q) sc3_ppn_near(sc3_steps_norm_at(c, q, q->norm_in), sc3_steps_width(c)); }
        c->steps_kind = p->kind;
        if (p->kind == SC3_STEP_GDN) rc = sc3_pp_gdn_run(c, p->index, M, cap); else if (p->kind == SC3_STEP_FA) rc = sc3_pp_fa_run(c, p->index, pos, M, cap, 0u); else if (p->kind == SC3_STEP_MOE) rc = sc3_pp_moe_run(c, p->index, M, cap);
        else if (p->kind == SC3_STEP_DENSE) rc = sc3_steps_dense(c, p->index, &b, work, M, tc); else if (p->kind == SC3_STEP_CONV) rc = sc3_steps_conv(c, p->index, &b, work, pos, M, tc); else if (p->kind == SC3_STEP_ATT) rc = sc3_steps_att(c, p->index, &b, work, pos, M, tc); else if (p->kind == SC3_STEP_EXP) rc = sc3_steps_exp(c, p->index, &b, work, M, tc SC3_EXP_CAP); else if (p->kind == SC3_STEP_GDNX) rc = sc3_steps_gdn(c, p->index, &b, work, pos, M, tc);
        else if (p->kind == SC3_STEP_JOIN) { const struct sc3_desc *d = &hdr->desc[p->index]; sc3_lean_in(b.in, (size_t)M * d->K * 4u); rc = sc3_steps_mat_rows(c, &b, d, b.in + p->arena * d->K, 2u * d->K, b.y, SC3_STEPS_ROW(d->R), M, 0); }
#ifdef SC3_STEPS_MULTI
        else if (p->kind == SC3_STEP_ROUTE) { c->steps_kind = SC3_STEP_EXP; rc = sc3_steps_route(c, p->index, &b, M, tc, cap); }
#endif
        SC3_STEPS_EARLY(if (!rc && M == 1u && i + 1u < n) sc3_steps_early_next(c, &b, p + 1);)
        if (rc || (rc = sc3_steps_between(c, p, i + 1u < n || SC3_STEPS_LAST(i) ? p + 1 : NULL, &b, M, &waits)) != 0) return rc;
        tk[i] = (uint32_t)(HAP_perf_get_qtimer_count() - t0);
    }
    return 0;
}
#ifdef SC3_STEPS_MULTI
__attribute__((weak)) uint32_t sc3_relu2_formula; /* sc3_pp_relu2.h */
#endif
/* SC3_OP_QWEN4_CHAIN_BATCH for steps: token = first step, flags = how many, M = mode of 1 to R tokens; residuals f32[M][width] at SC3_PP_RES_OFF, back in place */
static void sc3_steps_batch(struct sc3_ctx *c, const struct sc3_req *req, struct sc3_rsp *rsp) {
#ifdef SC3_STEPS_UNDOES
    const uint32_t M = req->mode & ~SC3_STEPS_CHECK; c->check = req->mode >> 31;
#else
    const uint32_t M = req->mode;
#endif
    const struct sc3_header *hdr = c->hdr; const uint32_t cap = req->R; uint32_t at = req->token;
    if (cap > SC3_PP_MAX_M || M < 1u || M > sc3_steps_tokens(cap, sc3_steps_width(c)) || req->pos > UINT32_MAX - M || SC3_PP_RES_OFF(hdr, cap) + SC3_PP_CHAIN_BYTES(cap, hdr->ma_flags) > SC3_S_END(c)) rsp->status = SC3_ST_BAD_ARG;
    else rsp->status = sc3_steps_range(c, req->token, req->flags, req->pos + M - 1u);
    for (uint32_t i = 0; rsp->status == SC3_ST_OK && i < req->flags; i++) if (sc3_steps_of(c)[req->token + i].kind == SC3_STEP_FA && req->pos + M > SC3_PPA_POS) rsp->status = SC3_ST_POS_RANGE; /* later rows need blocks of keys: phase 1 */
    if (rsp->status != SC3_ST_OK) { atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); return; }
    float *res = (float *)SC3_S_PTR(c, SC3_PP_RES_OFF(hdr, cap)); const size_t rb = (size_t)M * sc3_steps_width(c) * 4u; sc3_lean_in(res, rb);
#ifdef SC3_STEPS_MULTI
    if (req->token || !(sc3_steps_head_of(c)->more & SC3_STEPS_EMB)) for (uint32_t j = 1; j < SC3_STEPS_NS(c); j++) sc3_lean_in(res + (size_t)j * cap * 2048u, rb); /* the other streams come from another connection */
#endif
    { const struct sc3_step *f = sc3_steps_of(c); if (req->token && f->kind == SC3_STEP_IN) sc3_lean_in(SC3_S_PTR(c, SC3_STEPS_IN_OFF(hdr, cap)), (size_t)M * hdr->desc[f->index].R * 2u); } /* the program may have moved a token's numbers to the first row */
    sc3_moe_pool_wake(c); c->pp_awake = 1u; c->pp_opt = 0u;
    c->steps_half = req->K;
#ifdef SC3_STEPS_MULTI
    sc3_relu2_formula = c->steps_half >> SC3_STEP_SUM & 1u; /* with the experts' turns, sc3_steps_exp.inc */
#endif
    memset(c->steps_t, 0, sizeof c->steps_t); memcpy(c->steps_t + 23, c->head_t, sizeof c->head_t); /* the output layer of the token before */
    SC3_PP_VEC_SET(0); SC3_STEPS_EARLY(c->nx.on = 0u;)
#ifdef SC3_SWAP
    int rc = sc3_steps_slots(c, !req->token);
    if (!rc) rc = sc3_steps_batch_run(c, req->token, req->flags, req->pos, M, cap, &at);
#else
    const int rc = sc3_steps_batch_run(c, req->token, req->flags, req->pos, M, cap, &at);
#endif
    SC3_STEPS_EARLY((void)sc3_steps_early_drop(c); /* after an error */)
    if (!rc && M == 1u && req->K & SC3_STEPS_HEAD_NEXT) memcpy(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)), res, rb); /* an SC3_OP_QWEN4_HEAD is already waiting */
    c->pp_awake = 0u; atomic_store_explicit(&c->pool_active, 0u, memory_order_release); memcpy(SC3_S_PTR(c, SC3_PP_USE_OFF(hdr, cap)), c->steps_t, sizeof c->steps_t);
    qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE); /* residual, times, caches of keys and values */
    if (rc == 0) { atomic_fetch_add(&c->gemv_calls, 1); rsp->aux = 0; rsp->argmax = 0xFFFFFFFFu; rsp->logits_off = 0; }
    else { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); rsp->status = SC3_ST_GEMV_BAD; rsp->aux = (uint32_t)(-rc); rsp->argmax = at; }
}
#endif
