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
    const struct sc3_desc *D = c->hdr->desc; const uint32_t W = sc3_steps_width(c), F = D[g->gate_desc].R; int rc;
    __fp16 *ga = (__fp16 *)work, *up = ga + (size_t)cap * F, *dn = up + (size_t)cap * F; float *sum = (float *)(dn + (size_t)cap * W); uint32_t *list = (uint32_t *)(sum + (size_t)cap * W); float *one = (float *)(list + cap);
    if ((uint8_t *)(one + cap) + SC3_STEPS_ONE(F > W ? F : W, F > W ? F : W) > (uint8_t *)b->res) return -77;
    if (M == 1u) { const uint32_t d[3] = { g->gate_desc, g->up_desc, g->down_desc }; if ((rc = sc3_steps_stream(c, b, d, &g->stride_gate, NULL, NULL, g->n, g->act, 0u, NULL)) != 1) return rc; }
    for (uint32_t t = 0; t < M; t++) { list[t] = t; one[t] = 1.0f; }
    if ((rc = sc3_steps_rows(c, SC3_PPC_CLEAR, W, M, NULL, NULL, NULL, NULL, sum)) != 0) return rc;
    for (uint32_t e = 0; e < g->n; e++) { struct sc3_desc dg = D[g->gate_desc], du = D[g->up_desc], dd = D[g->down_desc]; dg.blob_off += e * g->stride_gate; du.blob_off += e * g->stride_up; dd.blob_off += e * g->stride_down;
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
    const struct sc3_steps_choice *u = (const struct sc3_steps_choice *)v; const uint32_t d[3] = { u->g->gate_desc, u->g->up_desc, u->g->down_desc }; int rc = sc3_steps_choose(u); const uint32_t *lies = u->ids; if (rc) return rc;
#ifdef SC3_SWAP
    uint32_t at[32]; if ((rc = sc3_sw_places(&u->c->sw, u->layer, u->ids, u->g->used, at)) != 0) return rc;
    lies = at; /* the others wait meanwhile: what is missing comes from the file */
#endif
    return sc3_steps_slices(u->c, d, &u->g->stride_gate, lies, u->wg, u->g->used);
}
static int sc3_steps_exp(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, uint8_t *work, uint32_t M, uint32_t cap) {
    const struct sc3_exp_layer *g = sc3_steps_exp_of(c, index); const struct sc3_desc *D = c->hdr->desc; int rc;
    if (g->router_desc == SC3_STEP_NO_NORM) return sc3_steps_parts(c, g, b, work, M, cap);
    const uint32_t W = sc3_steps_width(c), F = D[g->gate_desc].R, N = g->n, k = g->used; const float *bias = g->bias_off == SC3_STEP_NO_NORM ? NULL : (const float *)(c->arena_base[g->w_arena] + g->bias_off), *times = g->scale_off ? (const float *)(c->arena_base[g->w_arena] + g->scale_off) : NULL;
    __fp16 *x = (__fp16 *)work, *ga = x + (size_t)cap * W, *up = ga + (size_t)cap * F, *dn = up + (size_t)cap * F; float *sum = (float *)(dn + (size_t)cap * W); __fp16 *sc = (__fp16 *)(sum + (size_t)cap * W);
    uint32_t *ids = (uint32_t *)(sc + (size_t)cap * SC3_STEPS_ROW(N)); float *wg = (float *)(ids + (size_t)cap * k); uint32_t *list = (uint32_t *)(wg + (size_t)cap * k); float *lw = (float *)(list + (size_t)cap * k); uint32_t *at = (uint32_t *)(((uintptr_t)(lw + (size_t)cap * k) + 127u) & ~(uintptr_t)127u);
    if (work + SC3_EXP_WORK(cap, W, F, N, k) + SC3_STEPS_ONE(F > W ? F : W, F > W ? F : W) > (uint8_t *)b->res) return -77;
    const uint32_t d3[3] = { g->gate_desc, g->up_desc, g->down_desc };
    if (M == 1u && !(c->steps_half >> 20 & 1u) && (size_t)(cap - 1u) * W >= SC3_MOEA_SCORES(N)) { /* floats where a batch has its sums: the router's own input, then the scores */
        struct sc3_steps_choice u = { c, g, SC3_EXP_INDEX bias, times, sum + W, ids, wg }; struct sc3_moea_choice h = { .pick = sc3_steps_pick, .u = &u, .mode = D[g->router_desc].mode, .n = N, .xh = g->router_norm ? x : NULL, .x = sum, .scores = u.s };
        if ((rc = sc3_moe_slice_va(c, &D[g->router_desc], 0, &h.w)) != 0 || (rc = sc3_steps_stream(c, b, d3, &g->stride_gate, NULL, NULL, k, g->act, g->own, &h)) != 1) return rc; }
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    { const uint32_t ys = SC3_STEPS_ROW(N); if ((rc = sc3_steps_mats(c, b, &g->router_desc, &sc, &ys, 1u, g->router_norm ? x : b->x, M, work + SC3_EXP_WORK(cap, W, F, N, k))) != 0) return rc; } /* a token: the shorter way for small matrices */
    if (M == 1u) c->steps_t[16] += (uint32_t)(HAP_perf_get_qtimer_count() - t0);
    memset(at, 0, (N + 1u) * 4u); float *s = (float *)(at + ((N + 32u) & ~31u)); /* a token's scores; not on the stack, of which a thread has 16 KB */
    for (uint32_t t = 0; t < M; t++) { const __fp16 *z = sc + (size_t)t * SC3_STEPS_ROW(N); for (uint32_t i = 0; i < N; i++) s[i] = z[i];
        const struct sc3_steps_choice u = { c, g, SC3_EXP_INDEX bias, times, s, ids + (size_t)t * k, wg + (size_t)t * k }; if ((rc = sc3_steps_choose(&u)) != 0) return rc;
        for (uint32_t j = 0; j < k; j++) at[ids[(size_t)t * k + j] + 1u]++; }
    if (M == 1u) { c->steps_t[0] += (uint32_t)(HAP_perf_get_qtimer_count() - t0); const uint32_t *lies = ids;
#ifdef SC3_SWAP
        uint32_t places[32]; if ((rc = sc3_sw_places(&c->sw, index, ids, k, places)) != 0) return rc;
        lies = places;
#endif
        if ((rc = sc3_steps_stream(c, b, d3, &g->stride_gate, lies, wg, k, g->act, g->own, NULL)) != 1) return rc; }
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
        const __fp16 *in = M == 1u ? b->x : x; struct sc3_desc dg = D[g->gate_desc], du = D[g->up_desc], dd = D[g->down_desc]; dg.blob_off += lies * g->stride_gate; du.blob_off += lies * g->stride_up; dd.blob_off += lies * g->stride_down;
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
    return sc3_steps_rows(c, SC3_PPC_HALF, W, M, NULL, b->y, NULL, NULL, sum);
}
