/* Experts of any number and size (SC3_STEP_EXP, struct sc3_exp_layer). Included by sc3_steps.inc. An expert is a dense layer for the tokens that chose it, so everything but the choice is a step that exists.
 * Work area, for cap tokens: rows taken [W], gate x [F], up x [F], down [W] in halves, the sum f32[W], scores [N, rounded up to 64] in halves, then ids and weights a token [k], tokens and weights sorted by expert [k], the first of every expert, a token's scores.
 * One token: threads choose and go on with the weights in the same hand-off (sc3_moea_choice). The row at `work`, the router's own input, is made where the step before is closed (sc3_steps_between).
 * Experts come in ascending order, so a token's sum has the same order in every batch; an expert with one token takes the packed weights (sc3_steps_mat), as every single row does. */
#include "sc3_exp_route.h"
#define SC3_EXP_WORK(cap, W, F, N, k) ((uint64_t)(cap) * (8ull * (W) + 4ull * (F) + 2ull * SC3_STEPS_ROW(N) + 16ull * (k)) + (uint64_t)(N) * 8u + 2048u)
/* behind the lists: up to 127 bytes to the next vector, the first of every expert, up to 124 bytes, the scores */
_Static_assert(127u + 4u * (SC3_EXP_MAX_N + 32u) + 4u * SC3_EXP_MAX_N <= 8u * SC3_EXP_MAX_N + 2048u, "room for a token's scores");
_Static_assert(SC3_STEPS_EXP_WORK(1024, 2816, 768, 128, 8) == SC3_EXP_WORK(1024, 2816, 768, 128, 8) + SC3_STEPS_ONE(2816, 2816), "the loader's sum is the step's");
static int sc3_steps_rows(struct sc3_ctx *c, uint32_t what, uint32_t W, uint32_t M, const __fp16 *a, __fp16 *b, const uint32_t *list, const float *wgt, float *sum) {
    struct sc3_ppc *o = &c->ppc; int rc; memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->W = W; o->what = what; o->a = a; o->b = b; o->list = list; o->wgt = wgt; o->sum = sum; c->last_act_mode = 0u;
    return (rc = sc3_ppc_reset(o)) != 0 ? rc : sc3_tok_phase(c, 64u);
}
/* A dense layer in parts: x is read in place, and the parts' results add up as experts' do. Work area: gate x [F], up x [F], down [W] in halves, the sum f32[W], then the list 0 to M - 1 and its weights, all 1 */
static int sc3_steps_parts(struct sc3_ctx *c, const struct sc3_exp_layer *g, const struct sc3_steps_places *b, uint8_t *work, uint32_t M, uint32_t cap) {
    const struct sc3_desc *D = c->hdr->desc; const uint32_t W = sc3_steps_width(c), F = D[SC3_STEPS_FIRST(g)].R; int rc;
    __fp16 *ga = (__fp16 *)work, *up = ga + (size_t)cap * F, *dn = up + (size_t)cap * F; float *sum = (float *)(dn + (size_t)cap * W); uint32_t *list = (uint32_t *)(sum + (size_t)cap * W); float *one = (float *)(list + cap);
    if ((uint8_t *)(one + cap) + SC3_STEPS_ONE(F > W ? F : W, F > W ? F : W) > (uint8_t *)b->res) return -77;
    if (M == 1u) { const uint32_t d[3] = { SC3_STEPS_FIRST(g), g->up_desc, g->down_desc }; if ((rc = sc3_steps_stream(c, b, d, &g->stride_gate, NULL, NULL, g->n, g->act, 0u, NULL)) != 1) return rc; }
    for (uint32_t t = 0; t < M; t++) { list[t] = t; one[t] = 1.0f; }
    if ((rc = sc3_steps_rows(c, SC3_PPC_CLEAR, W, M, NULL, NULL, NULL, NULL, sum)) != 0) return rc;
    for (uint32_t e = 0; e < g->n; e++) { struct sc3_desc dg = D[SC3_STEPS_FIRST(g)], du = D[g->up_desc], dd = D[g->down_desc]; dg.blob_off += e * g->stride_gate; du.blob_off += e * g->stride_up; dd.blob_off += e * g->stride_down;
        if ((rc = sc3_steps_gated(c, b, &dg, &du, b->x, ga, up, M, g->act, 0u)) != 0 || (rc = sc3_steps_mat_at(c, b, &dd, up, dn, M, 0)) != 0 ||
            (rc = sc3_steps_rows(c, SC3_PPC_GIVE, W, M, dn, NULL, list, one, sum)) != 0) return rc; }
    return sc3_steps_rows(c, SC3_PPC_HALF, W, M, NULL, b->y, NULL, NULL, sum);
}
/* a token's scores s, which are overwritten, to its experts and what each counts */
#ifdef SC3_SWAP
#define SC3_EXP_LAYER uint32_t layer; /* in the table of experts */
#define SC3_EXP_INDEX index,
#else
#define SC3_EXP_LAYER
#define SC3_EXP_INDEX
#endif
struct sc3_steps_choice { struct sc3_ctx *c; const struct sc3_exp_layer *g; SC3_EXP_LAYER const float *bias, *times; float *s; uint32_t *ids; float *wg; };
static int sc3_steps_choose(const struct sc3_steps_choice *u) {
    const struct sc3_exp_layer *g = u->g; const int rc = sc3_exp_route(u->s, u->bias, g->n, g->used, g->gating, u->ids, u->wg); if (rc) return rc == -45 ? -55 : rc;
    if (u->times) for (uint32_t j = 0; j < g->used; j++) u->wg[j] *= u->times[u->ids[j]];
    return 0;
}
/* the same on one of the threads (sc3_moea_choice), which then go on with these experts */
static int sc3_steps_pick(void *v) {
    const struct sc3_steps_choice *u = (const struct sc3_steps_choice *)v; const uint32_t d[3] = { SC3_STEPS_FIRST(u->g), u->g->up_desc, u->g->down_desc }; int rc = sc3_steps_choose(u); const uint32_t *lies = u->ids; if (rc) return rc;
#ifdef SC3_SWAP
    uint32_t at[32]; if ((rc = sc3_sw_places(&u->c->sw, u->layer, u->ids, u->g->used, at)) != 0) return rc;
    lies = at; /* the others wait meanwhile: what is missing comes from the file */
#endif
    return sc3_steps_slices(u->c, d, &u->g->stride_gate, lies, u->wg, u->g->used);
}
#ifdef SC3_STEPS_MULTI
/* What an SC3_STEP_ROUTE leaves for the experts' step of the same row: what they read [L] in halves, ids and weights a token [k] */
struct sc3_steps_kept { __fp16 *x; uint32_t *ids; float *wg; };
static struct sc3_steps_kept sc3_steps_kept_at(struct sc3_ctx *c, uint32_t area, uint32_t cap, uint32_t L, uint32_t k) { struct sc3_steps_kept t; t.x = (__fp16 *)SC3_S_PTR(c, SC3_STEPS_KEPT_OFF(c->hdr, area)); t.ids = (uint32_t *)(t.x + (size_t)cap * L); t.wg = (float *)((uint8_t *)t.ids + (((size_t)cap * k * 4u + 127u) & ~(size_t)127u)); return t; }
/* The choice from M rows of ys scores, over s[n]. Neither this nor sc3_steps_route is inlined: their stack would add to that of the matrices, or of every other step */
__attribute__((noinline)) static int sc3_steps_chosen(struct sc3_ctx *c, uint32_t index, const float *bias, const float *times, const __fp16 *sc, uint32_t ys, float *s, const struct sc3_steps_kept *to, uint32_t M) {
    const struct sc3_exp_layer *g = sc3_steps_exp_of(c, index); const uint32_t N = g->n, k = g->used; int rc;
    for (uint32_t t = 0; t < M; t++) { const __fp16 *z = sc + (size_t)t * ys; for (uint32_t i = 0; i < N; i++) s[i] = z[i];
        const struct sc3_steps_choice u = { c, g, SC3_EXP_INDEX bias, times, s, to->ids + (size_t)t * k, to->wg + (size_t)t * k }; if ((rc = sc3_steps_choose(&u)) != 0) return rc; }
    return 0;
}
__attribute__((noinline)) static int sc3_steps_route(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, uint32_t M, uint32_t cap, uint32_t area) {
    const struct sc3_exp_layer *g = sc3_steps_exp_of(c, index); const struct sc3_exp_more *m = sc3_steps_exp_more_at(c->w_base, sc3_steps_head_of(c), index); const struct sc3_desc *D = c->hdr->desc; int rc; const uint64_t t0 = HAP_perf_get_qtimer_count(); uint64_t t1 = t0;
    const uint32_t N = g->n, k = g->used, L = D[m->in_desc].R, d[2] = { g->router_desc, m->in_desc }, ys[2] = { SC3_STEPS_ROW(N), L }; const float *bias = g->bias_off == SC3_STEP_NO_NORM ? NULL : (const float *)(c->arena_base[g->w_arena] + g->bias_off), *times = g->scale_off ? (const float *)(c->arena_base[g->w_arena] + g->scale_off) : NULL;
    const struct sc3_steps_kept to = sc3_steps_kept_at(c, area, cap, L, k); __fp16 *sc = (__fp16 *)b->work, *const y[2] = { sc, to.x }; float *s = (float *)(sc + (size_t)cap * ys[0]);
    if (SC3_STEPS_KEPT(cap, L, k) > (uint64_t)area * SC3_PP_ENG_B(c->hdr->ma_flags) || (uint8_t *)(s + N) + SC3_STEPS_ONE(sc3_steps_width(c), ys[0] > L ? ys[0] : L) > (uint8_t *)b->res) return -77;
    if ((rc = sc3_steps_mats(c, b, d, y, ys, 2u, b->x, M, (const uint8_t *)(s + N))) != 0) return rc;
    t1 = HAP_perf_get_qtimer_count();
    if ((rc = sc3_steps_chosen(c, index, bias, times, sc, ys[0], s, &to, M)) != 0) return rc;
    if (M == 1u) { c->steps_t[16] += (uint32_t)(t1 - t0); c->steps_t[0] += (uint32_t)(HAP_perf_get_qtimer_count() - t0); }
    return 0;
}
/* such experts' sum, M rows of L floats, normalized and made as wide as the model. tmp: room for the rows in halves */
static int sc3_steps_widen(struct sc3_ctx *c, const struct sc3_exp_layer *g, const struct sc3_exp_more *m, const struct sc3_steps_places *b, float *sum, __fp16 *tmp, uint32_t M) {
    const struct sc3_desc *d = &c->hdr->desc[m->out_desc]; const uint32_t L = d->K; const float *w = (const float *)(c->arena_base[g->w_arena] + m->norm_off); float eps, inv; int rc; memcpy(&eps, &m->eps_bits, 4);
    if (M == 1u) { /* floats all the way: the matrix finds its input where it would have put it */
        if (sc3_main_hvx_enter(c) != 0) return -38; inv = elem_rmsnorm_inv(sum, L, eps); elem_rmsnorm_apply(sum, w, b->res - L, L, inv); sc3_main_hvx_exit(c); if (!(inv > 0.0f && inv < __builtin_inff())) return -55;
        c->last_act_mode = 0u; return sc3_steps_mat_rows(c, b, d, tmp, L, b->y, SC3_STEPS_ROW(d->R), 1u, 1); }
    struct sc3_ppn *o = &c->ppn; memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->vtcm_size = c->vtcm_size; o->M = M; o->W = L; o->res = sum; o->x = tmp; o->g_in = w; o->eps_in = o->eps_out = eps; c->last_act_mode = 0u;
    if ((rc = sc3_ppn_reset(o)) != 0 || (rc = sc3_tok_phase(c, 59u)) != 0) return rc;
    return sc3_steps_mat_rows(c, b, d, tmp, L, b->y, SC3_STEPS_ROW(d->R), M, 0);
}
#define SC3_EXP_CAP , cap
#define SC3_EXP_AREA , uint32_t area
#define SC3_EXP_M m
#else
#define SC3_EXP_CAP
#define SC3_EXP_AREA
#define SC3_EXP_M 0
#endif
static int sc3_steps_exp(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, uint8_t *work, uint32_t M, uint32_t cap SC3_EXP_AREA) {
    const struct sc3_exp_layer *g = sc3_steps_exp_of(c, index); const struct sc3_desc *D = c->hdr->desc; int rc;
    if (g->router_desc == SC3_STEP_NO_NORM) return sc3_steps_parts(c, g, b, work, M, cap);
#ifdef SC3_STEPS_MULTI /* here W is what the experts read */
    const struct sc3_exp_more *m = sc3_steps_exp_more_at(c->w_base, sc3_steps_head_of(c), index); const uint32_t wide = sc3_steps_width(c); struct sc3_steps_places own; struct sc3_steps_kept kept;
#define SC3_EXP_W (m ? D[m->in_desc].R : wide)
#define SC3_EXP_ONE(n) ((n) > wide ? (n) : wide)
#else
#define SC3_EXP_W sc3_steps_width(c)
#define SC3_EXP_ONE(n) (n)
#endif
    const uint32_t W = SC3_EXP_W, F = D[SC3_STEPS_FIRST(g)].R, N = g->n, k = g->used; const float *bias = g->bias_off == SC3_STEP_NO_NORM ? NULL : (const float *)(c->arena_base[g->w_arena] + g->bias_off), *times = g->scale_off ? (const float *)(c->arena_base[g->w_arena] + g->scale_off) : NULL;
    __fp16 *x = (__fp16 *)work, *ga = x + (size_t)cap * W, *up = ga + (size_t)cap * F, *dn = up + (size_t)cap * F; float *sum = (float *)(dn + (size_t)cap * W); __fp16 *sc = (__fp16 *)(sum + (size_t)cap * W);
    uint32_t *ids = (uint32_t *)(sc + (size_t)cap * SC3_STEPS_ROW(N)); float *wg = (float *)(ids + (size_t)cap * k); uint32_t *list = (uint32_t *)(wg + (size_t)cap * k); float *lw = (float *)(list + (size_t)cap * k); uint32_t *at = (uint32_t *)(((uintptr_t)(lw + (size_t)cap * k) + 127u) & ~(uintptr_t)127u);
    if (work + SC3_EXP_WORK(cap, W, F, N, k) + SC3_STEPS_ONE(SC3_EXP_ONE(F > W ? F : W), SC3_EXP_ONE(F > W ? F : W)) > (uint8_t *)b->res) return -77;
#ifdef SC3_STEPS_MULTI
    if (m) { kept = sc3_steps_kept_at(c, area, cap, W, k); own = *b; own.x = kept.x; b = &own; ids = kept.ids; wg = kept.wg; }
#endif
    const uint32_t d3[3] = { SC3_STEPS_FIRST(g), g->up_desc, g->down_desc };
    if (!SC3_EXP_M && M == 1u && !(c->steps_half >> 20 & 1u) && (size_t)(cap - 1u) * W >= SC3_MOEA_SCORES(N)) { /* floats where a batch has its sums: the router's own input, then the scores */
        struct sc3_steps_choice u = { c, g, SC3_EXP_INDEX bias, times, sum + W, ids, wg }; struct sc3_moea_choice h = { .pick = sc3_steps_pick, .u = &u, .mode = D[g->router_desc].mode, .n = N, .xh = g->router_norm ? x : NULL, .x = sum, .scores = u.s };
        if ((rc = sc3_moe_slice_va(c, &D[g->router_desc], 0, &h.w)) != 0 || (rc = sc3_steps_stream(c, b, d3, &g->stride_gate, NULL, NULL, k, g->act, g->own, &h)) != 1) return rc; }
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    if (!SC3_EXP_M) { const uint32_t ys = SC3_STEPS_ROW(N); if ((rc = sc3_steps_mats(c, b, &g->router_desc, &sc, &ys, 1u, g->router_norm ? x : b->x, M, work + SC3_EXP_WORK(cap, W, F, N, k))) != 0) return rc; } /* a token: the shorter way for small matrices */
    if (M == 1u) c->steps_t[16] += (uint32_t)(HAP_perf_get_qtimer_count() - t0);
    memset(at, 0, (N + 1u) * 4u); float *s = (float *)(at + ((N + 32u) & ~31u)); /* a token's scores; not on the stack, of which a thread has 16 KB */
    for (uint32_t t = 0; t < M; t++) { const __fp16 *z = sc + (size_t)t * SC3_STEPS_ROW(N); for (uint32_t i = 0; i < N; i++) s[i] = z[i];
        const struct sc3_steps_choice u = { c, g, SC3_EXP_INDEX bias, times, s, ids + (size_t)t * k, wg + (size_t)t * k }; if (!SC3_EXP_M && (rc = sc3_steps_choose(&u)) != 0) return rc;
        for (uint32_t j = 0; j < k; j++) at[ids[(size_t)t * k + j] + 1u]++; }
    if (M == 1u) { c->steps_t[0] += (uint32_t)(HAP_perf_get_qtimer_count() - t0); const uint32_t *lies = ids;
#ifdef SC3_SWAP
        uint32_t places[32]; if ((rc = sc3_sw_places(&c->sw, index, ids, k, places)) != 0) return rc;
        lies = places;
#endif
        if ((rc = sc3_steps_stream(c, b, d3, &g->stride_gate, lies, wg, k, g->act, g->own, NULL)) != 1) {
#ifdef SC3_STEPS_MULTI
            if (m && !rc) return sc3_steps_widen(c, g, m, b, b->res - 2u * W, x, 1u); /* where the stream left the sum */
#endif
            return rc; } }
    for (uint32_t e = 0; e < N; e++) at[e + 1u] += at[e]; /* at[e]: the first place of expert e; while sorting, its next one */
#ifdef SC3_SWAP
    const int sw = sc3_sw_on(&c->sw, index); if (sw) sc3_sw_begin(&c->sw, index, at);
#define SC3_EXP_LEAVE(rc) do { if (sw) sc3_sw_end(&c->sw, index); return rc; } while (0)
#else
#define SC3_EXP_LEAVE(rc) return rc
#endif
    for (uint32_t t = 0; t < M; t++) for (uint32_t j = 0; j < k; j++) { const uint32_t p = at[ids[(size_t)t * k + j]]++; list[p] = t; lw[p] = wg[(size_t)t * k + j]; }
    if ((rc = sc3_steps_rows(c, SC3_PPC_CLEAR, W, M, NULL, NULL, NULL, NULL, sum)) != 0) SC3_EXP_LEAVE(rc);
    for (uint32_t e = 0, p = 0; e < N; p = at[e++]) { const uint32_t n = at[e] - p; if (!n) continue; /* at[e] is now the end of e */
        uint32_t lies = e;
#ifdef SC3_SWAP
        if (sw && (rc = sc3_sw_next(&c->sw, index, e, &lies)) != 0) SC3_EXP_LEAVE(rc);
#endif
        const __fp16 *in = M == 1u ? b->x : x; struct sc3_desc dg = D[SC3_STEPS_FIRST(g)], du = D[g->up_desc], dd = D[g->down_desc]; dg.blob_off += lies * g->stride_gate; du.blob_off += lies * g->stride_up; dd.blob_off += lies * g->stride_down;
        if (M > 1u && (rc = sc3_steps_rows(c, SC3_PPC_TAKE, W, n, b->x, x, list + p, NULL, NULL)) != 0) SC3_EXP_LEAVE(rc);
        if ((rc = sc3_steps_gated(c, b, &dg, &du, in, ga, up, n, g->act, g->own)) != 0 || (rc = sc3_steps_mat_at(c, b, &dd, up, dn, n, 0)) != 0 ||
            (rc = sc3_steps_rows(c, SC3_PPC_GIVE, W, n, dn, NULL, list + p, lw + p, sum)) != 0) SC3_EXP_LEAVE(rc);
#ifdef SC3_SWAP
        if (sw) sc3_sw_past(&c->sw, index, e);
#endif
    }
#ifdef SC3_SWAP
    if (sw) sc3_sw_end(&c->sw, index);
#endif
#undef SC3_EXP_LEAVE
#ifdef SC3_STEPS_MULTI
    if (m) return sc3_steps_widen(c, g, m, b, sum, x, M);
#endif
    return sc3_steps_rows(c, SC3_PPC_HALF, W, M, NULL, b->y, NULL, NULL, sum);
}
