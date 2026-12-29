/* GDN of any size (SC3_STEP_GDNX, struct sc3_gdnx_layer). Included by sc3_steps.inc. Between the matrices: sc3_pp_gdn_any.h, and Quasar's state step (sc3_pp_gdn.h) for 32 heads at a time.
 * Work area for cap tokens: rows of q, k, v and the gate [(32 + 2 V) 128], beta and alpha, the state step's result [V 128], all in halves; then beta and decay in floats, and the threads' near memory. */
#define SC3_GDNX_WORK(cap, V, bs) ((uint64_t)(cap) * 2u * ((32u + 3u * (V)) * 128u + (bs)) + 2ull * SC3_PPD_ROUNDS(V) * SC3_PPD_COEF_B(cap) + 7ull * SC3_PPG_NEAR_B)
#ifndef SC3_PPT_CTL
static int sc3_steps_gdn_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) { /* thread 7 has HMX in the state step */
    int rc; if (kind == 61u) { while ((rc = sc3_ppd_poll(&c->ppd, tid)) == 1) { SC3_YIELD(); } return rc < 0 ? rc : 0; }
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
static int sc3_steps_gdn(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, uint8_t *work, uint32_t M, uint32_t cap) {
    const struct sc3_gdnx_layer *g = (const struct sc3_gdnx_layer *)SC3_STEPS_TAB(c->w_base, ((const struct sc3_steps_head *)(c->w_base + c->hdr->chain_tab_off))->gdn) + index; const struct sc3_desc *D = c->hdr->desc; int rc;
    const uint32_t V = g->heads, C = (32u + V) * 128u, G = V * 128u, S = C + G, bs = SC3_STEPS_ROW(D[g->ba_desc].R), nr = SC3_PPD_ROUNDS(V), W = sc3_steps_width(c); const uint8_t *w = c->arena_base[g->w_arena]; uint8_t *st = c->arena_base[g->state_arena];
    __fp16 *x = (__fp16 *)work, *ba = x + (size_t)cap * S, *out = ba + (size_t)cap * bs; float *beta = (float *)(out + (size_t)cap * G), *d = beta + nr * SC3_PPD_COEF_B(cap) / 4u; uint8_t *near = (uint8_t *)(d + nr * SC3_PPD_COEF_B(cap) / 4u);
    if (work + SC3_GDNX_WORK(cap, V, bs) + SC3_STEPS_ONE(W > G ? W : G, C) > (uint8_t *)b->res) return -77;
    { const uint32_t dm[3] = { g->qkv_desc, g->gate_desc, g->ba_desc }, ys[3] = { S, S, bs }; __fp16 *const y[3] = { x, x + C, ba }; if ((rc = sc3_steps_mats(c, b, dm, y, ys, 3u, b->x, M, (const uint8_t *)out)) != 0) return rc; }
    struct sc3_ppd *o = &c->ppd; memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->M = M; o->V = V; o->x = x; o->xs = S; o->taps = (const float *)(w + g->taps_off); o->ring = (float *)(st + g->ring_off); memcpy(&o->eps, &g->eps_bits, 4);
    o->ba = ba; o->bs = bs; o->dt = (const float *)(w + g->dt_off); o->a = (const float *)(w + g->a_off); o->beta = beta; o->d = d; c->last_act_mode = 0u;
    for (uint32_t k = SC3_PPD_COEF; k; k--) { o->what = k; /* decay first: what it refuses leaves the history alone */ if (sc3_main_hvx_enter(c) != 0) return -38; rc = sc3_ppd_reset(o); sc3_main_hvx_exit(c); if (rc || (rc = sc3_tok_phase(c, 61u)) != 0) return rc; }
    sc3_ppl_flush(); /* the state step moves rows and states by DMA */
    for (uint32_t k = 0; k < nr; k++) { struct sc3_ppg *s = &c->ppl.u.st; memset(s, 0, sizeof *s); s->vtcm = c->vtcm_base; s->M = M; s->heads = V - 32u * k < 32u ? V - 32u * k : 32u; s->state = (float *)(st + g->state_off) + (size_t)k * 32u * 16384u;
        s->q = x; s->k = x + 2048u; s->v = x + 4096u + k * 4096u; s->z = x + C + k * 4096u; s->qs = S; s->near = near; s->beta = beta + k * SC3_PPD_COEF_B(M) / 4u; s->d = d + k * SC3_PPD_COEF_B(M) / 4u; s->norm = (const float *)(w + g->norm_off); s->eps = o->eps; s->out = out + k * 4096u; s->os = G;
        if ((rc = sc3_ppg_reset(s, c->vtcm_size)) != 0 || (rc = sc3_tok_phase(c, 62u)) != 0) return rc; }
    if (g->gate == SC3_GDN_GATE_SILU) { o->what = SC3_PPD_GATE; o->x = out; o->xs = G; o->z = x + C; o->zs = S; if ((rc = sc3_ppd_reset(o)) != 0 || (rc = sc3_tok_phase(c, 61u)) != 0) return rc; }
    return sc3_steps_mat(c, b, g->out_desc, out, b->y, M, 0);
}
