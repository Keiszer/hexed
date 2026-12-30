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
#define SC3_EXP_LAYER_IS(i) (i),
#else
#define SC3_EXP_LAYER
#define SC3_EXP_INDEX
#define SC3_EXP_LAYER_IS(i)
#endif
struct sc3_steps_choice { struct sc3_ctx *c; const struct sc3_exp_layer *g; SC3_EXP_LAYER const float *bias, *times; float *s; uint32_t *ids; float *wg; uint32_t every; };
#define SC3_EXP_EVERY_OF(c, M) (((c)->steps_half >> ((M) == 1u ? 16u : 14u) & 1u ? SC3_EXP_EVERY : 0u) | ((c)->steps_half >> 18 & 1u ? SC3_EXP_ONES : 0u)) /* these bits, for tests: the probability of every expert; bit 18: one score after the other */
_Static_assert(SC3_EXP_ROOM(SC3_EXP_MAX_N) <= SC3_MOEA_SCORES(SC3_EXP_MAX_N), "the scores of a stream have room for the keys");
#define SC3_EXP_T(k) do { const uint64_t t1_ = HAP_perf_get_qtimer_count(); if (M > 1u) c->steps_t[k] += (uint32_t)(t1_ - tb); tb = t1_; } while (0) /* the parts of a batch */
static int sc3_steps_choose(const struct sc3_steps_choice *u) {
    const struct sc3_exp_layer *g = u->g; const int rc = sc3_exp_route(u->s, u->bias, g->n, g->used, g->gating | u->every, u->ids, u->wg); if (rc) return rc == -45 ? -55 : rc;
    if (u->times) for (uint32_t j = 0; j < g->used; j++) u->wg[j] *= u->times[u->ids[j]];
    return 0;
}
/* job 65, a thread's part: rows are independent, and each goes through the same function as a single one, so who takes which changes nothing */
static int sc3_steps_picks_share(struct sc3_ctx *c, uint32_t tid) {
    struct sc3_steps_picks *j = &c->picks; const uint32_t k = j->g->used; int rc; if (tid >= j->places) return 0;
    float *s = j->room + (size_t)tid * j->wide;
    for (uint32_t t; (t = atomic_fetch_add_explicit(&j->next, j->step, memory_order_relaxed)) < j->M; )
        for (const uint32_t end = j->M - t < j->step ? j->M : t + j->step; t < end; t++) { const __fp16 *z = j->sc + (size_t)t * j->ys; const uint64_t t0 = j->M == 1u ? HAP_perf_get_qtimer_count() : 0u; sc3_exp_wide(s, z, j->g->n); if (j->M == 1u) c->steps_t[42] += (uint32_t)(HAP_perf_get_qtimer_count() - t0);
            const struct sc3_steps_choice u = { c, j->g, SC3_EXP_LAYER_IS(j->index) j->bias, j->times, s, j->ids + (size_t)t * k, j->wg + (size_t)t * k, SC3_EXP_EVERY_OF(c, j->M) }; if ((rc = sc3_steps_choose(&u)) != 0) return rc; }
    return 0;
}
/* ids and weights [M][k] from M rows of ys scores. The scores of a row a thread go between lo and hi, which nobody else uses meanwhile; with less room fewer threads take part. Not inlined: its stack would add to that of the matrices, or of every other step */
__attribute__((noinline)) static int sc3_steps_chosen(struct sc3_ctx *c, uint32_t index, const float *bias, const float *times, const __fp16 *sc, uint32_t ys, uint8_t *lo, const uint8_t *hi, uint32_t *ids, float *wg, uint32_t M) {
    struct sc3_steps_picks *j = &c->picks; const struct sc3_exp_layer *g = sc3_steps_exp_of(c, index); lo = (uint8_t *)(((uintptr_t)lo + 127u) & ~(uintptr_t)127u);
    j->g = g; j->bias = bias; j->times = times; j->sc = sc; j->room = (float *)lo; j->ids = ids; j->wg = wg; j->index = index; j->ys = ys; j->wide = SC3_EXP_ROOM(g->n); j->M = M;
    const size_t fit = hi > lo ? (size_t)(hi - lo) / (j->wide * 4u) : 0u; if (!fit) return -77;
    j->places = fit < 8u ? (uint32_t)fit : 8u; j->step = M < 64u ? 1u : M < 1024u ? M / 64u : 16u; atomic_store_explicit(&j->next, 0u, memory_order_relaxed);
    if (M == 1u || j->places == 1u || c->steps_half >> 16 & 1u) { if (sc3_main_hvx_enter(c) != 0) return -38; const int rc = sc3_steps_picks_share(c, 0u); sc3_main_hvx_exit(c); return rc; } /* that bit, for tests: one thread for all rows */
    return sc3_tok_phase(c, 65u);
}
/* the same on one of the threads (sc3_moea_choice), which then go on with these experts */
static int sc3_steps_pick(void *v) {
    const struct sc3_steps_choice *u = (const struct sc3_steps_choice *)v; const uint32_t d[3] = { SC3_STEPS_FIRST(u->g), u->g->up_desc, u->g->down_desc }; int rc = sc3_steps_choose(u); const uint32_t *lies = u->ids; if (rc) return rc;
#ifdef SC3_SWAP
    uint32_t at[32]; if ((rc = sc3_exp_places(u->c, u->layer, u->ids, u->g->used, at)) != 0) return rc;
    lies = at; /* the others wait meanwhile: what is missing comes from the file */
#endif
    return sc3_steps_slices(u->c, d, &u->g->stride_gate, lies, u->wg, u->g->used);
}
#define SC3_EXP_EACH 8u /* so many tokens go one after the other (sc3_steps_each) */
#ifdef SC3_SWAP
/* bits 27 and 28: 0 as it should be, 1 nothing ahead, 2 without the reserve, 3 few. For one token bit 28 means something else */
static uint32_t sc3_exp_way(const struct sc3_ctx *c, uint32_t M) { return c->steps_half >> 27 & (M > 1u ? 3u : 1u); }
static void sc3_exp_begins(struct sc3_ctx *c, uint32_t M) { const uint32_t v = sc3_exp_way(c, M); c->sw.no_spare = v == 2u; c->sw.few = v == 3u; }
#endif
#ifdef SC3_STEPS_MULTI
/* What an SC3_STEP_ROUTE leaves for the experts' step of the same row: what they read [L] in halves, ids and weights a token [k] */
struct sc3_steps_kept { __fp16 *x; uint32_t *ids; float *wg; };
static struct sc3_steps_kept sc3_steps_kept_at(struct sc3_ctx *c, uint32_t area, uint32_t cap, uint32_t L, uint32_t k) { struct sc3_steps_kept t; t.x = (__fp16 *)SC3_S_PTR(c, SC3_STEPS_KEPT_OFF(c->hdr, area)); t.ids = (uint32_t *)(t.x + (size_t)cap * L); t.wg = (float *)((uint8_t *)t.ids + (((size_t)cap * k * 4u + 127u) & ~(size_t)127u)); return t; }
#ifdef SC3_SWAP /* what is missing of the chosen experts comes from the file while the steps before theirs run: all of a token's, of a batch's as many as find a place. at: room for n + 1 numbers. Bit 27: nothing ahead, bit 28 of a batch: without the reserve, both: as with 64 orders and places, for comparisons. Every choice forgets what a request that broke off had asked for. Not inlined, for its stack */
__attribute__((noinline)) static int sc3_steps_ask(struct sc3_ctx *c, uint32_t index, const uint32_t *ids, uint32_t k, uint32_t M, uint32_t n, uint32_t *at) {
    c->sw.asked = 0u; sc3_sw_drop(&c->sw); if (sc3_exp_way(c, M) == 1u || !sc3_sw_on(&c->sw, index)) return 0;
    if (M == 1u) return sc3_sw_early(&c->sw, index, ids, k);
    if (M <= SC3_EXP_EACH && !(c->steps_half >> 15 & 1u)) return 0; /* they go one after the other */
    sc3_exp_begins(c, M); memset(at, 0, (n + 1u) * 4u); for (size_t i = 0; i < (size_t)M * k; i++) at[ids[i] + 1u]++;
    for (uint32_t e = 0; e < n; e++) at[e + 1u] += at[e];
    return sc3_sw_begin_early(&c->sw, index, at);
}
#endif
#ifndef SC3_EXP_NEAR /* the simulator without a DSP brings its own */
#define SC3_EXP_NEAR(p, b) Q6_l2fetch_AP((void *)((uintptr_t)(p) & ~(uintptr_t)127u), 128ull << 32 | 128u << 16 | ((((uintptr_t)(p) & 127u) + (b) + 127u) >> 7))
#endif
/* Not inlined, for its stack. What the choice of one token reads has lain untouched since the token before: the bias comes while the matrices run, the layer's tables of experts right after (a thread has one l2fetch at a time). Bit 18 with one token, for tests: neither, and the choice without vectors */
__attribute__((noinline)) static int sc3_steps_route(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, uint32_t M, uint32_t cap, uint32_t area) {
    const struct sc3_exp_layer *g = sc3_steps_exp_of(c, index); const struct sc3_exp_more *m = sc3_steps_exp_more_at(c->w_base, sc3_steps_head_of(c), index); const struct sc3_desc *D = c->hdr->desc; int rc; const uint64_t t0 = HAP_perf_get_qtimer_count(); uint64_t t1 = t0;
    const uint32_t N = g->n, k = g->used, L = D[m->in_desc].R, d[2] = { g->router_desc, m->in_desc }, ys[2] = { SC3_STEPS_ROW(N), L }; const float *bias = g->bias_off == SC3_STEP_NO_NORM ? NULL : (const float *)(c->arena_base[g->w_arena] + g->bias_off), *times = g->scale_off ? (const float *)(c->arena_base[g->w_arena] + g->scale_off) : NULL;
    const struct sc3_steps_kept to = sc3_steps_kept_at(c, area, cap, L, k); __fp16 *sc = (__fp16 *)b->work, *const y[2] = { sc, to.x }; uint8_t *lo = (uint8_t *)(sc + (size_t)cap * ys[0]);
    if (SC3_STEPS_KEPT(cap, L, k) > (uint64_t)area * SC3_PP_ENG_B(c->hdr->ma_flags) || lo + N * 4u + 256u + SC3_STEPS_ONE(sc3_steps_width(c), ys[0] > L ? ys[0] : L) > (uint8_t *)b->res) return -77;
    const int near = M == 1u && !(c->steps_half >> 18 & 1u); if (near && bias) SC3_EXP_NEAR(bias, N * 4u);
    if ((rc = sc3_steps_mats(c, b, d, y, ys, 2u, b->x, M, lo + N * 4u + 256u)) != 0) return rc;
    t1 = HAP_perf_get_qtimer_count();
#ifdef SC3_SWAP
    if (near && sc3_sw_on(&c->sw, index)) { const struct sc3_sw_layer *q = c->sw.h->layer + index; SC3_EXP_NEAR((const uint8_t *)c->sw.h + q->map_at, q->use_at + q->n - q->map_at); }
#endif
    if ((rc = sc3_steps_chosen(c, index, bias, times, sc, ys[0], lo, (const uint8_t *)b->res, to.ids, to.wg, M)) != 0) return rc;
    const uint64_t t3 = HAP_perf_get_qtimer_count();
#ifdef SC3_SWAP
    if ((rc = sc3_steps_ask(c, index, to.ids, k, M, N, (uint32_t *)(((uintptr_t)lo + 127u) & ~(uintptr_t)127u))) != 0) return rc;
#endif
    { const uint32_t at = M == 1u ? 16u : 40u; const uint64_t t2 = HAP_perf_get_qtimer_count(); c->steps_t[at] += (uint32_t)(t1 - t0); c->steps_t[M == 1u ? 0u : 41u] += (uint32_t)(t2 - (M == 1u ? t0 : t1)); if (M == 1u) { c->steps_t[43] += (uint32_t)(t3 - t1); c->steps_t[44] += (uint32_t)(t2 - t3); } }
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
/* 2 to SC3_EXP_EACH tokens whose experts are chosen, one after the other, each as a single token goes: with so few nearly every expert has one token, and expert by expert each of its matrices is a hand-off of its own.
 * sum: NULL, or M rows of W floats: there go the sums, and b->y is left alone. 1: these sizes or formats do not stream, nothing is done. Not inlined, as sc3_steps_route */
__attribute__((noinline)) static int sc3_steps_each(struct sc3_ctx *c, uint32_t index, const struct sc3_steps_places *b, const uint32_t d3[3], const uint32_t *ids, const float *wg, float *sum, uint32_t W, uint32_t M) {
    const struct sc3_exp_layer *g = sc3_steps_exp_of(c, index); const uint32_t k = g->used; struct sc3_steps_places one = *b; int rc;
    for (uint32_t t = 0; t < M; t++) { const uint32_t *lies = ids + (size_t)t * k;
#ifdef SC3_SWAP
        uint32_t places[32]; if ((rc = sc3_exp_places(c, index, lies, k, places)) != 0) return rc;
        lies = places;
#endif
        one.x = b->x + (size_t)t * W; if (!sum) one.y = b->y + (size_t)t * W;
        if ((rc = sc3_steps_stream(c, &one, d3, &g->stride_gate, lies, wg + (size_t)t * k, k, g->act, g->own, NULL)) != 0) return rc;
        if (sum) memcpy(sum + (size_t)t * W, b->res - 2u * W, W * 4u); /* where the stream left it */
    }
    return 0;
}
/* The next expert's first matrices between the two halves of one. Not with five shares (v79): unpacking is what everything waits for there, and it got a fifth slower: 2,060 instead of 2,169 tokens/s with LFM2.5-8B (2026-12-30) */
#ifdef SC3_PP_FIVE
#define SC3_EXPS_TURNS 0u
#else
#define SC3_EXPS_TURNS 1u
#endif
#ifdef SC3_SWAP
struct sc3_exps_file { struct sc3_ctx *c; const struct sc3_desc *d[3]; const uint32_t *stride; uint32_t index, first, held; uint64_t since; };
/* turns need three experts at once: the first chunks of p are fetched before the last ones of p - 1, and p - 2 is given back only when every thread is past it */
static uint32_t sc3_exps_turns(const struct sc3_sw *w, uint32_t l) { return w->h->layer[l].slots >= 3u; }
#endif
#ifdef SC3_PP_INT
/* job 66: all experts of a batch in one stream (sc3_pp_exps.h) */
/* nobody could go on: what everybody waits for goes to the host in place of the times, for steps_gen. First 0x53544C4C, passes, those that are there and spent, chunks a pass, the matrix unit's chunk, who is busy, the next expert's slot, its order and the last one that ended there; then a thread's chunk, its state and its inputs, hidden values and results */
static void sc3_steps_exps_stuck(struct sc3_ctx *c) {
    struct sc3_pps *o = &c->pps; int z = 0; if (!atomic_compare_exchange_strong(&o->err, &z, -38)) return;
    uint32_t *t = c->steps_t, h = atomic_load(&o->here.v); *t++ = 0x53544C4Cu; *t++ = o->np; *t++ = h; *t++ = o->gone; *t++ = o->nc; *t++ = atomic_load(&o->hmx.v); *t++ = atomic_load(&o->busy);
#ifdef SC3_SWAP
    if (o->fetch && h < o->np && c->sw.h) { const struct sc3_sw_layer *y = c->sw.h->layer + ((const struct sc3_exps_file *)o->who)->index; const uint32_t s = SC3_SW_AT(&c->sw, y, map_at, uint16_t)[o->pass[h].e], no = s == SC3_SW_NONE ? 0u : SC3_SW_AT(&c->sw, y, fill_at, uint32_t)[s]; t[0] = s; t[1] = no; t[2] = c->sw.h->done[no % SC3_SW_RING]; }
#endif
    t += 3; for (uint32_t i = 0; i < SC3_PP_VEC; i++) { *t++ = o->th[i].c; *t++ = o->th[i].sub; *t++ = o->th[i].act << 20 | (o->th[i].hid & 1023u) << 10 | (o->th[i].out & 1023u); }
}
static int sc3_steps_exps_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_pps *o = &c->pps; uint64_t last, was; uint32_t took[SC3_PPS_KINDS] = { 0 }; int rc; const int hmx = tid == SC3_PP_VEC;
    if (hmx && HAP_compute_res_hmx_lock(c->vtcm_rctx) != 0) { sc3_pps_fail(o, -42); return -42; }
    last = was = HAP_perf_get_qtimer_count(); SC3_CALM_ON;
    for (;;) {
        const uint32_t kind = sc3_pps_kind(o, tid); rc = sc3_pps_poll(o, r, tid);
        SC3_CALM(rc, last, sc3_steps_exps_stuck(c));
        const uint64_t n = HAP_perf_get_qtimer_count(); if (rc == 1) { took[kind] += (uint32_t)(n - was); last = was = n; continue; }
        was = n; /* a look that finds nothing to do is no work */
        if (rc != 0) break;
        if (n - last > SC3_PP_STALL) sc3_steps_exps_stuck(c);
        SC3_YIELD(); asm volatile("pause(#64)");
    }
    if (hmx) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
    if (rc == 2) for (uint32_t i = 0; i < SC3_PPS_WAIT; i++) if (took[i]) __atomic_fetch_add(&c->steps_t[58u + i], took[i], __ATOMIC_RELAXED); /* inputs, unpacking, hidden values, results of all vector threads; the matrix unit */
    if (rc < 0 && !hmx && sc3_moeo_drain(r)) return -41;
    return rc < 0 ? rc : 0;
}
#define SC3_EXPS 1
#else
static int sc3_steps_exps_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) { return -77; }
#endif
#ifdef SC3_EXPS /* a test defines it with a stream of its own */
#ifndef SC3_EXPS_LEAST
#define SC3_EXPS_LEAST 32u /* tokens of a batch: with fewer most experts have one, whose packed weights are faster past the vector threads */
#endif
#ifdef SC3_SWAP
/* the stream's way to experts that come from the file: struct sc3_pps, fetch and spent */
static int sc3_exps_fetch(void *who, uint32_t p, uint64_t w[3]) {
    struct sc3_exps_file *f = who; struct sc3_ctx *c = f->c; const uint32_t e = c->pps.pass[p].e; uint32_t slot = 0u; int rc = sc3_sw_try(&c->sw, f->index, e, &slot); if (rc == SC3_SW_E_FULL && f->held) rc = 1;
    if (rc == 1) { const uint64_t n = SC3_SW_NOW(); if (!f->since) f->since = n; return n - f->since > SC3_SW_WAIT ? SC3_SW_E_LATE : 1; } if (rc) return rc;
    if (f->since) { const uint64_t t = SC3_SW_NOW() - f->since; c->sw.h->waits++; c->sw.h->waited += t; c->steps_t[47] += (uint32_t)t; f->since = 0u; }
    const uint32_t own = c->sw.h->layer[f->index].slots; if (slot >= own) { struct sc3_desc t[3] = { *f->d[0], *f->d[1], *f->d[2] }; struct sc3_desc *const u[3] = { t, t + 1, t + 2 }; sc3_exp_spare(c, slot - own, f->stride, !f->first, u); for (uint32_t m = f->first; m < 3u; m++) if ((rc = sc3_moe_slice_va(c, u[m], 0u, &w[m])) != 0) return rc; }
    else for (uint32_t m = f->first; m < 3u; m++) if ((rc = sc3_moe_slice_va(c, f->d[m], (uint64_t)slot * f->stride[m], &w[m])) != 0) return rc;
    f->held++; return 0;
}
static void sc3_exps_spent(void *who, uint32_t p) { struct sc3_exps_file *f = who; const struct sc3_pps *o = &f->c->pps; f->held--; if (p + 1u == o->np || o->pass[p + 1u].e != o->pass[p].e) sc3_sw_past(&f->c->sw, f->index, o->pass[p].e); }
#endif
/* at[e]: the end of expert e's tokens in list. tab to end: room for the passes. 1: these sizes or formats go expert by expert. Not inlined, for its stack */
__attribute__((noinline)) static int sc3_steps_exps(struct sc3_ctx *c, const struct sc3_exp_layer *g, uint32_t index, int file, uint32_t W, const __fp16 *x, const uint32_t *list, const float *wgt, const uint32_t *at, float *sum, uint8_t *tab, const uint8_t *end) {
    const struct sc3_desc *D = c->hdr->desc, *d[3] = { &D[SC3_STEPS_FIRST(g)], &D[g->up_desc], &D[g->down_desc] }; const uint32_t stride[3] = { g->stride_gate, g->stride_up, g->stride_down }; struct sc3_pps *o = &c->pps; int rc;
    if ((c->steps_half ^ SC3_STEPS_HALF) >> c->steps_kind & 1u) return 1; /* in half precision for a test */
    memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->W = W; o->F = d[0]->R; o->own = sc3_steps_own(c, g->own, o->F); o->act = g->act; o->turns = SC3_EXPS_TURNS ^ (c->steps_half >> SC3_STEP_SUM & 1u); /* that bit has no other meaning, for comparisons */ for (uint32_t m = 0; m < 3u; m++) o->mode[m] = d[m]->mode;
#ifdef SC3_SWAP
    if (file) o->turns &= sc3_exps_turns(&c->sw, index);
#endif
    if (d[0]->K != W || d[1]->K != W || d[2]->R != W || d[2]->K != o->F || sc3_pps_plan(o, c->vtcm_size) != 0) return 1;
    o->x = x; o->sum = sum; o->list = list; o->wgt = wgt; o->pass = (struct sc3_pps_pass *)(((uintptr_t)tab + 127u) & ~(uintptr_t)127u);
    for (uint32_t e = 0, p = 0; e < g->n; p = at[e++]) { uint64_t w[3] = { 0, 0, 0 }; if (at[e] == p) continue;
        for (uint32_t m = g->act == SC3_ACT_RELU2; m < 3u && !file; m++) if ((rc = sc3_moe_slice_va(c, d[m], (uint64_t)e * stride[m], &w[m])) != 0) return rc;
        for (uint32_t f = p; f < at[e]; f += o->P) { struct sc3_pps_pass *q = o->pass + o->np++; if ((const uint8_t *)(q + 1) > end) return -77; *q = (struct sc3_pps_pass){ { w[0], w[1], w[2] }, f, at[e] - f < o->P ? at[e] - f : o->P, e, 0u }; } }
#ifdef SC3_SWAP
    struct sc3_exps_file from = { c, { d[0], d[1], d[2] }, stride, index, g->act == SC3_ACT_RELU2, 0u, 0u }; if (file) { o->fetch = sc3_exps_fetch; o->spent = sc3_exps_spent; o->who = &from; }
#endif
    if ((rc = sc3_pps_reset(o)) != 0) return rc;
    c->last_act_mode = 0u; return sc3_tok_phase(c, 66u);
}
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
        struct sc3_steps_choice u = { c, g, SC3_EXP_INDEX bias, times, sum + W, ids, wg, SC3_EXP_EVERY_OF(c, 1u) }; struct sc3_moea_choice h = { .pick = sc3_steps_pick, .u = &u, .mode = D[g->router_desc].mode, .n = N, .xh = g->router_norm ? x : NULL, .x = sum, .scores = u.s };
        if ((rc = sc3_moe_slice_va(c, &D[g->router_desc], 0, &h.w)) != 0 || (rc = sc3_steps_stream(c, b, d3, &g->stride_gate, NULL, NULL, k, g->act, g->own, &h)) != 1) return rc; }
    const uint64_t t0 = HAP_perf_get_qtimer_count(); uint64_t tb = t0;
    if (!SC3_EXP_M) { const uint32_t ys = SC3_STEPS_ROW(N); if ((rc = sc3_steps_mats(c, b, &g->router_desc, &sc, &ys, 1u, g->router_norm ? x : b->x, M, work + SC3_EXP_WORK(cap, W, F, N, k))) != 0) return rc; } /* a token: the shorter way for small matrices */
    if (M == 1u) c->steps_t[16] += (uint32_t)(HAP_perf_get_qtimer_count() - t0);
    SC3_EXP_T(40); memset(at, 0, (N + 1u) * 4u);
    if (!SC3_EXP_M && (rc = sc3_steps_chosen(c, index, bias, times, sc, SC3_STEPS_ROW(N), (uint8_t *)(at + ((N + 32u) & ~31u)), (const uint8_t *)b->res, ids, wg, M)) != 0) return rc; /* scores not on the stack, of which a thread has 16 KB */
    SC3_EXP_T(41); if (M > 1u) c->steps_t[49]++;
    for (size_t i = 0; i < (size_t)M * k; i++) at[ids[i] + 1u]++;
    if (M == 1u) { c->steps_t[0] += (uint32_t)(HAP_perf_get_qtimer_count() - t0); const uint32_t *lies = ids;
#ifdef SC3_SWAP
        uint32_t places[32]; if ((rc = sc3_exp_places(c, index, ids, k, places)) != 0) return rc;
        lies = places;
#endif
        if ((rc = sc3_steps_stream(c, b, d3, &g->stride_gate, lies, wg, k, g->act, g->own, NULL)) != 1) {
#ifdef SC3_STEPS_MULTI
            if (m && !rc) return sc3_steps_widen(c, g, m, b, b->res - 2u * W, x, 1u); /* where the stream left the sum */
#endif
            return rc; } }
    else if (M <= SC3_EXP_EACH && !(c->steps_half >> 15 & 1u) && (rc = sc3_steps_each(c, index, b, d3, ids, wg, SC3_EXP_M ? sum : NULL, W, M)) != 1) { /* that bit, for tests: as many tokens go */
#ifdef SC3_STEPS_MULTI
        if (m && !rc) return sc3_steps_widen(c, g, m, b, sum, x, M);
#endif
        return rc; }
    for (uint32_t e = 0; e < N; e++) at[e + 1u] += at[e]; /* at[e]: the first place of expert e; while sorting, its next one */
#ifdef SC3_SWAP
    const int sw = sc3_sw_on(&c->sw, index); if (sw && !sc3_sw_begun(&c->sw, index)) { sc3_exp_begins(c, M); sc3_sw_begin(&c->sw, index, at); }
    const uint32_t own_slots = sw ? c->sw.h->layer[index].slots : N;
#define SC3_EXPS_FILE sw
#define SC3_EXP_LEAVE(rc) do { if (sw) sc3_sw_end(&c->sw, index); return rc; } while (0)
#else
#define SC3_EXPS_FILE 0
#define SC3_EXP_LEAVE(rc) return rc
#endif
    for (uint32_t t = 0; t < M; t++) for (uint32_t j = 0; j < k; j++) { const uint32_t p = at[ids[(size_t)t * k + j]]++; list[p] = t; lw[p] = wg[(size_t)t * k + j]; }
    if ((rc = sc3_steps_rows(c, SC3_PPC_CLEAR, W, M, NULL, NULL, NULL, NULL, sum)) != 0) SC3_EXP_LEAVE(rc);
    /* at[e] is now the end of e */
#ifdef SC3_EXPS
    if (M >= SC3_EXPS_LEAST && !(c->steps_half >> 18 & 1u)) { SC3_EXP_T(46); if ((rc = sc3_steps_exps(c, g, index, SC3_EXPS_FILE, W, b->x, list, lw, at, sum, (uint8_t *)ga, (const uint8_t *)dn)) < 0) SC3_EXP_LEAVE(rc); /* that bit, for tests: expert by expert */
        SC3_EXP_T(43); if (!rc) { for (uint32_t e = 0, p = 0; e < N; p = at[e++]) c->steps_t[48] += at[e] != p; goto summed; } }
#endif
    for (uint32_t e = 0, p = 0; e < N; p = at[e++]) { const uint32_t n = at[e] - p; if (!n) continue;
        SC3_EXP_T(46); if (M > 1u) c->steps_t[48]++;
        uint32_t lies = e;
#ifdef SC3_SWAP
        if (sw && (rc = sc3_sw_next(&c->sw, index, e, &lies)) != 0) SC3_EXP_LEAVE(rc);
        SC3_EXP_T(47);
#endif
        const __fp16 *in = M == 1u ? b->x : x; struct sc3_desc dg = D[SC3_STEPS_FIRST(g)], du = D[g->up_desc], dd = D[g->down_desc];
#ifdef SC3_SWAP
        if (lies >= own_slots) { const uint32_t z[3] = { g->stride_gate, g->stride_up, g->stride_down }; struct sc3_desc *const u[3] = { &dg, &du, &dd }; const int gate = g->gate_desc != SC3_STEP_NO_NORM; sc3_exp_spare(c, lies - own_slots, z, gate, u); if (!gate) dg = du; } else
#endif
        { dg.blob_off += lies * g->stride_gate; du.blob_off += lies * g->stride_up; dd.blob_off += lies * g->stride_down; }
        if (M > 1u && (rc = sc3_steps_rows(c, SC3_PPC_TAKE, W, n, b->x, x, list + p, NULL, NULL)) != 0) SC3_EXP_LEAVE(rc);
        SC3_EXP_T(42); if ((rc = sc3_steps_gated(c, b, &dg, &du, in, ga, up, n, g->act, g->own)) != 0) SC3_EXP_LEAVE(rc);
        SC3_EXP_T(43); if ((rc = sc3_steps_mat_at(c, b, &dd, up, dn, n, 0)) != 0) SC3_EXP_LEAVE(rc);
        SC3_EXP_T(44); if ((rc = sc3_steps_rows(c, SC3_PPC_GIVE, W, n, dn, NULL, list + p, lw + p, sum)) != 0) SC3_EXP_LEAVE(rc);
        SC3_EXP_T(45);
#ifdef SC3_SWAP
        if (sw) sc3_sw_past(&c->sw, index, e);
#endif
    }
#ifdef SC3_EXPS
summed:
#endif
#ifdef SC3_SWAP
    if (sw) sc3_sw_end(&c->sw, index);
#endif
#undef SC3_EXP_LEAVE
#ifdef SC3_STEPS_MULTI
    if (m) rc = sc3_steps_widen(c, g, m, b, sum, x, M); else
#endif
    rc = sc3_steps_rows(c, SC3_PPC_HALF, W, M, NULL, b->y, NULL, NULL, sum);
    SC3_EXP_T(46); return rc;
}
