/* GDN of any size (SC3_STEP_GDNX, struct sc3_gdnx_layer). Included by sc3_steps.inc. Between the matrices: sc3_pp_gdn_any.h, and Quasar's state step (sc3_pp_gdn.h) for 32 heads at a time.
 * Work area for cap tokens: rows of q, k, v and the gate [(32 + 2 V) 128], beta and alpha, the state step's result [V 128], all in halves; then beta and decay in floats, and the threads' near memory. */
#define SC3_GDNX_WORK(cap, V, bs) ((uint64_t)(cap) * 2u * ((32u + 3u * (V)) * 128u + (bs)) + 2ull * SC3_PPD_ROUNDS(V) * SC3_PPD_COEF_B(cap) + 7ull * SC3_PPG_NEAR_B)
#ifdef SC3_STEPS_UNDOES
_Static_assert(sizeof(struct sc3_steps_undo) == 128u && sizeof(struct sc3_gdn_lazy) == SC3_STEPS_LIST_B && SC3_GDN_LAZY_T == SC3_STEPS_CHECK_M && SC3_PPG_FEW == SC3_STEPS_CHECK_M, "the loader's sizes are the engine's");
#endif
#ifndef SC3_PPT_CTL
static int sc3_steps_gdn_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) { /* thread 7 has HMX in the state step */
    int rc;
#ifdef SC3_STEPS_MULTI
    if (kind == 61u && c->dp) { while ((rc = sc3_ppdp_poll(&c->ppdp, tid)) == 1) { SC3_YIELD(); } return rc < 0 ? rc : 0; }
#ifdef SC3_PP_SMALL
    if (kind == 62u && c->dp) { while ((rc = sc3_dpb_poll(&c->dpb, r, tid)) == 1) { SC3_YIELD(); } return rc < 0 ? rc : 0; }
#endif
#endif
    if (kind == 61u) { while ((rc = sc3_ppd_poll(&c->ppd, tid)) == 1) { SC3_YIELD(); } return rc < 0 ? rc : 0; }
    struct sc3_ppg *o = &c->ppl.u.st; const int hmx = tid == SC3_PPG_HVX; int z = 0;
    if (hmx && HAP_compute_res_hmx_lock(c->vtcm_rctx) != 0) { atomic_compare_exchange_strong(&o->err, &z, -42); return -42; }
    uint64_t last = HAP_perf_get_qtimer_count();
    while ((rc = sc3_ppg_poll(o, r, tid)) == 0 || rc == 1) { const uint64_t n = HAP_perf_get_qtimer_count(); if (rc) { last = n; continue; } if (n - last > SC3_PP_STALL) { z = 0; atomic_compare_exchange_strong(&o->err, &z, -38); } SC3_YIELD(); asm volatile("pause(#64)"); }
    if (rc < 0) { z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
#endif
#ifdef SC3_STEPS_MULTI
__attribute__((used)) static const char sc3_steps_mark[] = SC3_STEPS_MARK;
/* DeltaProduct, several updates of the state a token (struct sc3_gdnx_more, sc3_pp_gdp.h): the same steps. Work area for cap tokens: q, k and v as they come [H (128 + 192 r)], the gate [H 64], beta and alpha,
 * then the rows by updates [r][H 320], the state step's result [H 64] and what the output matrix reads [H 64], all in halves; beta and decay in floats, and the threads' near memory */
_Static_assert(SC3_STEPS_GDP_COEF(33) == SC3_PPD_COEF_B(33) && SC3_PPG_NEAR_B == 12288u && SC3_PPDP_C(24, 3) == 24u * (128u + 3u * 192u) && SC3_PPDP_ROW(24) == 24u * 320u, "the loader's sum is the step's");
#define SC3_STEPS_GDP_WAS(c) ((c)->steps_half >> 17 & 1u) /* that bit, for tests: the state step of a token as before sc3_pp_gdn_rows.h, by the way of a few tokens */
static int sc3_steps_gdp_phase(struct sc3_ctx *c, uint32_t what) { struct sc3_ppdp *o = &c->ppdp; int rc; o->what = what; if (sc3_main_hvx_enter(c) != 0) return -38; rc = sc3_ppdp_reset(o); if (!rc && what == SC3_PPDP_FINISH && o->M == 1u) { while (sc3_ppdp_poll(o, 0u) == 1) ; sc3_main_hvx_exit(c); return 0; } /* one token is one unit: no thread needs waking for it */
    sc3_main_hvx_exit(c); if (rc) return rc; c->dp = 1u; rc = sc3_tok_phase(c, 61u); c->dp = 0u; return rc; }
/* not inlined, as sc3_steps_route */ __attribute__((noinline)) static int sc3_steps_gdp(struct sc3_ctx *c, const struct sc3_gdnx_layer *g, const struct sc3_gdnx_more *m, const struct sc3_steps_places *b, uint8_t *work, uint32_t pos, uint32_t M, uint32_t cap) {
    const struct sc3_desc *D = c->hdr->desc; const uint32_t H = g->heads, r = m->updates, C = SC3_PPDP_C(H, r), Z = H * 64u, G = H * 128u, Y = SC3_PPDP_ROW(H), bs = SC3_STEPS_ROW(D[g->ba_desc].R), W = sc3_steps_width(c); const uint8_t *w = c->arena_base[g->w_arena]; uint8_t *st = c->arena_base[g->state_arena]; int rc;
    __fp16 *x = (__fp16 *)work, *z = x + (size_t)cap * C, *ba = z + (size_t)cap * Z, *y = ba + (size_t)cap * bs, *s = y + (size_t)cap * r * Y, *out = s + (size_t)cap * Z; float *beta = (float *)(out + (size_t)cap * Z), *d = beta + SC3_PPD_COEF_B(cap * r) / 4u; uint8_t *near = (uint8_t *)(d + SC3_PPD_COEF_B(cap * r) / 4u);
    if (work + SC3_STEPS_GDP_WORK(cap, H, r, bs, W) > (uint8_t *)b->res) return -77;
#ifdef SC3_STEPS_UNDOES
    /* tokens that may be taken back, or have been: by the short way, as many at a time as one list has room for. In a check every part finds the lists of the parts before it, and the state stays */
    struct sc3_steps_undo *u; uint32_t keep; if ((rc = sc3_steps_kept(c, g->state_arena, g->undo_off, pos, M, &u, &keep)) != 0) return rc;
    const uint32_t per = SC3_STEPS_UNDO_PER(r), nl = SC3_STEPS_UNDO_LISTS(r), side = u && u->n ? u->side ^ 1u : 0u, parts = c->check || keep; __fp16 *const rows = (__fp16 *)(u + 1); struct sc3_gdn_lazy *const lists = (struct sc3_gdn_lazy *)(rows + (3u + SC3_STEPS_CHECK_M) * (size_t)C), *const next = lists + side * nl, *const past = lists + (side ^ 1u) * nl;
    const int few = parts || SC3_PPG_SMALL(M * r); /* only states move by DMA then; the cache, empty when a request begins, never holds one */
#elif defined(SC3_PP_SMALL)
    const uint32_t parts = 0u; const int few = SC3_PPG_SMALL(M * r); /* only states move by DMA then; the cache, empty when a request begins, never holds one */
#else
    const int few = 0;
#endif
    uint64_t t0 = HAP_perf_get_qtimer_count(), t1;
#define DP_T(k) (t1 = HAP_perf_get_qtimer_count(), c->steps_t[34u + (k)] += M == 1u ? (uint32_t)(t1 - t0) : 0u, t0 = t1)
    struct sc3_ppdp *o = &c->ppdp; memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->M = M; o->H = H; o->r = r; o->x = x; o->xs = C; o->y = y; o->ys = Y; o->taps = (const float *)(w + g->taps_off); o->ring = (__fp16 *)(st + g->ring_off) /* in halves; the place has room for floats */; memcpy(&o->eps, &g->eps_bits, 4);
#ifdef SC3_STEPS_UNDOES
    if (u && u->n) o->hist = rows + (size_t)keep * C; if (c->check) o->keep = rows;
#endif
    o->b = ba; o->al = ba + r * H; o->bs = bs; o->dt = (const float *)(w + g->dt_off); o->a = (const float *)(w + g->a_off); memcpy(&o->decay_min, &m->decay_min_bits, 4); o->beta = beta; o->d = d; o->s = s; o->ss = Z; o->z = z; o->zs = Z; o->norm = (const float *)(w + g->norm_off); memcpy(&o->eps_out, &m->eps_out_bits, 4); o->out = out; o->os = Z;
    { const uint32_t dm[5] = { g->qkv_desc, m->k_desc, m->v_desc, g->gate_desc, g->ba_desc }, ys[5] = { C, C, C, Z, bs }; __fp16 *const to[5] = { x, x + G, x + G * (1u + r), z, ba }; c->dp = (uint32_t)few; /* the threads ask for taps and history on the way */ rc = sc3_steps_mats(c, b, dm, to, ys, 5u, b->x, M, (const uint8_t *)y); c->dp = 0u; if (rc) return rc; }
    c->last_act_mode = 0u; DP_T(0);
    if (few && M * r <= 32u) { if ((rc = sc3_steps_gdp_phase(c, SC3_PPDP_ALONG)) != 0) return rc; }
    else if ((rc = sc3_steps_gdp_phase(c, SC3_PPDP_COEF)) != 0 || (rc = sc3_steps_gdp_phase(c, SC3_PPDP_CONV)) != 0) return rc; /* decay first: what it refuses leaves the history alone */
    DP_T(1); if (!few) sc3_ppl_flush(); /* the state step moves rows and states by DMA */
#ifdef SC3_PP_SMALL
    if (few && !parts && M == 1u && r <= SC3_DPB_MOST && !SC3_STEPS_GDP_WAS(c)) { struct sc3_dpb *t = &c->dpb; t->vtcm = c->vtcm_base; t->n = r; t->heads = H; t->vt = 2u; t->state = (float *)(st + g->state_off); t->k = y + G; t->q = y + (size_t)(r - 1u) * Y; t->v = y + 2u * G; t->qs = Y; t->beta = beta; t->d = d; t->out = s;
      if ((rc = sc3_dpb_reset(t, c->vtcm_size)) != 0) return rc; c->dp = 1u; rc = sc3_tok_phase(c, 62u); c->dp = 0u; if (rc) return rc; }
    else
#endif
#ifdef SC3_STEPS_UNDOES
    if (parts) for (uint32_t i = 0, at = 0; at < M; i++, at += per) { struct sc3_ppg *t = &c->ppl.u.st; const uint32_t n = (M - at < per ? M - at : per) * r; memset(t, 0, sizeof *t);
        float *be = (float *)near, *de = be + 1024; for (uint32_t h = 0; h < H; h++) for (uint32_t k = 0; k < n; k++) { const uint32_t v = at * r + k, e = v / 32u * 1024u + h * 32u + v % 32u; be[h * 32u + k] = beta[e]; de[h * 32u + k] = d[e]; }
        if (i == 0u && keep) { t->past = past; for (uint32_t j = 0; j * per < keep; j++, t->n_past++) sc3_gdn_lazy_take(past + j, (keep - j * per < per ? keep - j * per : per) * r); }
        else if (i && c->check) { t->past = next; t->n_past = i; t->hold = 1u; for (uint32_t j = 0; j < i; j++) sc3_gdn_lazy_take(next + j, per * r); }
        t->next = c->check ? next + i : NULL; t->vtcm = c->vtcm_base; t->M = n; t->heads = H; t->own = 1u; t->every = r; t->state = (float *)(st + g->state_off); t->q = y + (size_t)at * r * Y; t->k = t->q + G; t->v = t->q + 2u * G; t->qs = Y; t->near = near; t->beta = be; t->d = de; t->eps = o->eps; t->out = s + (size_t)at * Z; t->os = Z;
        if ((rc = sc3_ppg_reset(t, c->vtcm_size)) != 0 || (rc = sc3_tok_phase(c, 62u)) != 0) return rc; }
    else
#endif
    { struct sc3_ppg *t = &c->ppl.u.st; memset(t, 0, sizeof *t); t->vtcm = c->vtcm_base; t->M = M * r; t->heads = H; t->own = 1u; t->every = r; t->state = (float *)(st + g->state_off); t->q = y; t->k = y + G; t->v = y + 2u * G; t->qs = Y; t->near = near; t->beta = beta; t->d = d; t->eps = o->eps; t->out = s; t->os = Z;
      if ((rc = sc3_ppg_reset(t, c->vtcm_size)) != 0 || (rc = sc3_tok_phase(c, 62u)) != 0) return rc; }
#ifdef SC3_STEPS_UNDOES
    sc3_steps_checked(c, u, pos, M, side);
#endif
    DP_T(2); if ((rc = sc3_steps_gdp_phase(c, SC3_PPDP_FINISH)) != 0) return rc;
    DP_T(3); rc = sc3_steps_mat(c, b, g->out_desc, out, b->y, M, 0); DP_T(4); c->steps_t[39] += M == 1u; return rc;
#undef DP_T
}
#endif
static int sc3_steps_gdn(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, uint8_t *work, uint32_t pos, uint32_t M, uint32_t cap) {
    const struct sc3_gdnx_layer *g = (const struct sc3_gdnx_layer *)SC3_STEPS_TAB(c->w_base, ((const struct sc3_steps_head *)(c->w_base + c->hdr->chain_tab_off))->gdn) + index; const struct sc3_desc *D = c->hdr->desc; int rc;
#ifdef SC3_STEPS_MULTI
    { const struct sc3_gdnx_more *m = sc3_steps_gdn_more_at(c->w_base, sc3_steps_head_of(c), index); if (m) return sc3_steps_gdp(c, g, m, b, work, pos, M, M); /* a token takes about 100 KB, more than the area has for each it is made for: the loader asks for fewer (SC3_STEPS_GDP_WORK) */ }
#endif
    const uint32_t V = g->heads, C = (32u + V) * 128u, G = V * 128u, S = C + G, bs = SC3_STEPS_ROW(D[g->ba_desc].R), nr = SC3_PPD_ROUNDS(V), W = sc3_steps_width(c); const uint8_t *w = c->arena_base[g->w_arena]; uint8_t *st = c->arena_base[g->state_arena];
    __fp16 *x = (__fp16 *)work, *ba = x + (size_t)cap * S, *out = ba + (size_t)cap * bs; float *beta = (float *)(out + (size_t)cap * G), *d = beta + nr * SC3_PPD_COEF_B(cap) / 4u; uint8_t *near = (uint8_t *)(d + nr * SC3_PPD_COEF_B(cap) / 4u);
#ifdef SC3_STEPS_UNDOES
    struct sc3_steps_undo *u; uint32_t keep; if ((rc = sc3_steps_kept(c, g->state_arena, g->undo_off, pos, M, &u, &keep)) != 0) return rc;
    const uint32_t side = u && u->n ? u->side ^ 1u : 0u; __fp16 *const rows = (__fp16 *)(u + 1); struct sc3_gdn_lazy *const lists = (struct sc3_gdn_lazy *)(rows + (3u + SC3_STEPS_CHECK_M) * (size_t)C), *const next = lists + side * nr, *const past = lists + (side ^ 1u) * nr;
    if ((c->check || keep) && !SC3_PPG_SMALL(M)) return -77;
#endif
    if (work + SC3_GDNX_WORK(cap, V, bs) + SC3_STEPS_ONE(W > G ? W : G, C) > (uint8_t *)b->res) return -77;
    { const uint32_t dm[3] = { g->qkv_desc, g->gate_desc, g->ba_desc }, ys[3] = { S, S, bs }; __fp16 *const y[3] = { x, x + C, ba }; if ((rc = sc3_steps_mats(c, b, dm, y, ys, 3u, b->x, M, (const uint8_t *)out)) != 0) return rc; }
    struct sc3_ppd *o = &c->ppd; memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->M = M; o->V = V; o->x = x; o->xs = S; o->taps = (const float *)(w + g->taps_off); o->ring = (float *)(st + g->ring_off); memcpy(&o->eps, &g->eps_bits, 4);
#ifdef SC3_STEPS_UNDOES
    if (u && u->n) o->hist = rows + (size_t)keep * C; if (c->check) o->keep = rows;
#endif
    o->ba = ba; o->bs = bs; o->dt = (const float *)(w + g->dt_off); o->a = (const float *)(w + g->a_off); o->beta = beta; o->d = d; c->last_act_mode = 0u;
    for (uint32_t k = SC3_PPD_COEF; k; k--) { o->what = k; /* decay first: what it refuses leaves the history alone */ if (sc3_main_hvx_enter(c) != 0) return -38; rc = sc3_ppd_reset(o); sc3_main_hvx_exit(c); if (rc || (rc = sc3_tok_phase(c, 61u)) != 0) return rc; }
    sc3_ppl_flush(); /* the state step moves rows and states by DMA */
    for (uint32_t k = 0; k < nr; k++) { struct sc3_ppg *s = &c->ppl.u.st; memset(s, 0, sizeof *s); s->vtcm = c->vtcm_base; s->M = M; s->heads = V - 32u * k < 32u ? V - 32u * k : 32u; s->state = (float *)(st + g->state_off) + (size_t)k * 32u * 16384u;
        s->q = x; s->k = x + 2048u; s->v = x + 4096u + k * 4096u; s->z = x + C + k * 4096u; s->qs = S; s->near = near; s->beta = beta + k * SC3_PPD_COEF_B(M) / 4u; s->d = d + k * SC3_PPD_COEF_B(M) / 4u; s->norm = (const float *)(w + g->norm_off); s->eps = o->eps; s->out = out + k * 4096u; s->os = G;
#ifdef SC3_STEPS_UNDOES
        if (keep) { sc3_gdn_lazy_take(past + k, keep); s->past = past + k; } if (c->check) s->next = next + k;
#endif
        if ((rc = sc3_ppg_reset(s, c->vtcm_size)) != 0 || (rc = sc3_tok_phase(c, 62u)) != 0) return rc; }
#ifdef SC3_STEPS_UNDOES
    sc3_steps_checked(c, u, pos, M, side);
#endif
    if (g->gate == SC3_GDN_GATE_SILU) { o->what = SC3_PPD_GATE; o->x = out; o->xs = G; o->z = x + C; o->zs = S; if ((rc = sc3_ppd_reset(o)) != 0 || (rc = sc3_tok_phase(c, 61u)) != 0) return rc; }
    return sc3_steps_mat(c, b, g->out_desc, out, b->y, M, 0);
}
