/* Included by sc3session_impl.c: the control side of sc3_gdn_tokens.h. */
/* One matrix for inputs x[0..n), results out[0..n). Pairs share one pass over the weights where the format has a two-token
 * kernel. Every pointer lies in S; the checks are those of sess_gemv. */
static int sess_gemv_qk2(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, const float *x2, float *out, float *out2, struct sc3_qk_top *top, struct sc3_qk_top *top2) {
    const uint64_t R32 = ((uint64_t)d->R + 31u) & ~31ull, ext = R32 / 32u * (d->K / 32u) * sc3_qk_tile_bytes(d->mode);
    const struct sc3_qk_map map = (d->K == 0u || d->K % 256u) ? (struct sc3_qk_map){ 0, 0, 0 } : sc3_qk_map2_of(d->mode, d->K);
    if (map.need == 0u || d->R == 0u) return -51;
    if (c->nth != SC3_QK_NT || c->pool_created != SC3_P3_NWORKERS || SC3_P3_NWORKERS + 1u != SC3_QK_NT) return -38;
    if (c->vtcm_size < map.need) return -42;
#ifdef SC3_MULTI_ARENA
    if (d->arena_id >= SC3_N_W(c) || (uint64_t)d->blob_off > c->arena_size[d->arena_id] || ext > c->arena_size[d->arena_id] - (uint64_t)d->blob_off) return -77;
#else
    if ((uint64_t)d->blob_off > c->w_size || ext > c->w_size - (uint64_t)d->blob_off) return -77;
#endif
    const uint8_t *Sva = c->s_base; const void *p[4] = { x, x2, out, out2 };
    for (int i = 0; i < 4; i++) {
        if (!SC3_S_OK(c, Sva, p[i])) return -77;
        const uint64_t o = SC3_S_OFF(c, Sva, p[i]), n = i < 2 ? (uint64_t)d->K * 4ull : R32 * 4ull;
        if ((o & 127ull) || o > c->s_size || n > c->s_size - o) return -77;
    }
    c->last_act_mode = 0u;
    c->qk_job2 = (struct sc3_qk_job2){ .j = { .vtcm = c->vtcm_base, .w = SC3_W_PTR64(c, d), .x = x, .out = out, .mode = d->mode, .R = d->R, .K = d->K, .top = top }, .x2 = x2, .out2 = out2, .top2 = top2 };
    atomic_store_explicit(&c->qk_ready, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->qk_err, 0, memory_order_relaxed);
    return sc3_tok_phase(c, 32u);
}
static int sess_gemv_tokens(struct sc3_ctx *c, uint32_t desc, uint32_t n, const float *const *x, float *const *out) {
    const struct sc3_desc *d = &c->hdr->desc[desc]; uint32_t asc = 0, i = 0;
    for (; i + 1u < n && sc3_qk_two_ok(d->mode); i += 2u) { const int rc = sess_gemv_qk2(c, d, x[i], x[i + 1u], out[i], out[i + 1u], NULL, NULL); if (rc) return rc; }
    for (; i < n; i++) { const int rc = sess_gemv(c, desc, x[i], NULL, out[i], &asc, 0, 0); if (rc) return rc; }
    return 0;
}
/* n tokens through one GDN layer. The caller fills t->n, x, ws, state and ring. On an error in the inputs (-55, -56) history and
 * state are unchanged; after any other error they are not usable. */
static int sc3_gdn_run_tokens(struct sc3_ctx *c, const struct sc3_gdn_layer *gl, struct sc3_gdn_tokens *t, float *const *y) {
    const struct sc3_desc *dba = &c->hdr->desc[gl->ba_desc]; const uint32_t n = t->n; int rc;
    if (n == 0u || n > SC3_TOK_MAX || !t->state[0] || !t->ring[0]) return -51;
    for (uint32_t i = 1; i < n; i++) if (!t->state[i] != !t->ring[i]) return -51;
    if ((uint64_t)c->vtcm_size < (uint64_t)SC3_P3_NTHREADS * SC3_GDN_OPT_VTCM_T) return -42;
    if (c->nth != SC3_P3_NTHREADS || dba->R != 64u || dba->K != 2048u) return -77;
#ifdef SC3_QWEN4_GDN_LAZY
    if ((rc = sc3_gdn_lazy_settle(c, gl)) != 0) return rc;
#endif
    float *q[SC3_TOK_MAX]; const float *g[SC3_TOK_MAX];
    for (uint32_t i = 0; i < n; i++) { q[i] = SC3_GT_QKVZ(t->ws[i]); g[i] = SC3_GT_GATED(t->ws[i]); }
    if ((rc = sess_gemv_tokens(c, gl->qkvz_desc, n, t->x, q)) != 0) return rc;
    t->ba_w = sc3_w_ptr(c, dba); t->bf16 = dba->mode == SC3_MODE_BF16_PROBE;
    t->conv_w = (const float *)(c->arena_base[gl->conv1d_arena] + gl->conv1d_off);
    t->dt = (const float *)(c->w_base + gl->dt_bias_off); t->a = (const float *)(c->w_base + gl->ssm_a_off); t->norm = (const float *)(c->w_base + gl->ssm_norm_off);
    memcpy(&t->eps, &gl->eps_bits, 4);
    c->last_act_mode = 0; /* the state loads overwrite staged inputs */
    c->gdn_tokens = t; t->phase = 0u;
    if ((rc = sc3_tok_phase(c, 31u)) != 0) return rc;
    for (uint32_t i = 0; i < n; i++) for (uint32_t h = 0; h < 32u; h++) if (SC3_GT_ERR(t->ws[i])[h] != 0) {
        t->phase = 3u;
        return (rc = sc3_tok_phase(c, 31u)) != 0 ? rc : SC3_GT_ERR(t->ws[i])[h];
    }
    t->phase = 1u; if ((rc = sc3_tok_phase(c, 31u)) != 0) return rc;
    t->phase = 2u; if ((rc = sc3_tok_phase(c, 31u)) != 0) return rc;
    return sess_gemv_tokens(c, gl->ssm_out_desc, n, g, y);
}
/* M tokens of one layer, `per` in each pass (the last pass takes what is left). keep = 1 leaves a copy after every token, as a pass
 * with drafts needs it; 0 updates slot 0 in place, as reading a prompt does. */
static int __attribute__((unused)) sc3_gdn_run_loop(struct sc3_ctx *c, const struct sc3_gdn_layer *gl, const float *x, float *y, uint32_t M, uint32_t per, uint32_t keep) {
    const uint32_t slots = 1u + SC3_GDN_SPARE(gl); uint32_t cur = 0u; int rc = 0;
    if (per > SC3_TOK_MAX || keep > 1u || (keep && per > slots) || SC3_GDN_TOK_WS_OFF(c->hdr, SC3_TOK_MAX) > c->hdr->x_off) return -51;
    for (uint32_t m = 0; m < M && rc == 0;) {
        struct sc3_gdn_tokens t = { .n = M - m < per ? M - m : per }; float *o[SC3_TOK_MAX];
        for (uint32_t i = 0; i < t.n; i++) {
            uint8_t *b = c->arena_base[gl->state_arena] + (uint64_t)((cur + i) % slots) * gl->reserved;
            t.x[i] = x + (size_t)(m + i) * 2048u; o[i] = y + (size_t)(m + i) * 2048u; t.ws[i] = (uint8_t *)SC3_S_PTR(c, SC3_GDN_TOK_WS_OFF(c->hdr, i));
            t.ring[i] = i && !keep ? NULL : (float *)(b + gl->ring_off); t.state[i] = i && !keep ? NULL : (float *)(b + gl->state_off);
        }
        rc = sc3_gdn_run_tokens(c, gl, &t, o); m += t.n;
        if (keep) cur = (cur + t.n - 1u) % slots;
    }
    c->gdn_tokens = NULL;
#ifdef SC3_QWEN4_LEAN_CACHE
    for (uint32_t i = 1; i < per; i++) sc3_lean_out((uint8_t *)SC3_S_PTR(c, SC3_GDN_TOK_WS_OFF(c->hdr, i)), SC3_GDN_TOK_WS);
#endif
    return rc;
}
