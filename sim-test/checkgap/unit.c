/* The matrix unit once a check (SC3_FEW_UNIT_ONCE), with eight real threads and the engine's own request, hand-over, session and set-up code (unit.py): who has the unit, who uses it, and that it is free after every
 * request, whatever happened in it. Then the experts' set-up without clearing (SC3_FEW_QUICK) from a structure full of junk: moef must get the same. No NPU, no simulator. */
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>
#include <stddef.h>
#include <time.h>
#include "sc3_session_layout.h"
#include "sc3_pp_small.h"
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_S_END
#define SC3_S_END(c) ((c)->s_size)
#undef SC3_P3_NWORKERS
#define SC3_P3_NWORKERS 7u
#define DIE(...) do { printf("FAIL " __VA_ARGS__); printf("\n"); fflush(stdout); _Exit(1); } while (0)
typedef uint16_t __fp16;
typedef struct { int x; } dma_ring; uint32_t sc3_few_off;
#define SC3_PPM_T_N 12
#define SC3_PPM_HVX 7u
#define SC3_PPA_POS 2048u /* as sc3_pp_fa.h */
#define SC3_PPA_VTCM 0x680A80u
#define SC3_PPM_TOPK 8u
#define SC3_PPM_MAX_PASS(c) 4u
#define SC3_PPM_PROBS_B(c) 4096u
#define SC3_PPL_HVX 7u
#define SC3_PPL_N 5u
#define SC3_MOEF_M 8u
#define SC3_MOEF_CARRY_AT 0x280000u
#define SC3_PPH_CARRY_AT 0x280000u
#define SC3_MOEF_CARRY_U 48u
#define SC3_PPH_CARRY_U 48u
#define SC3_MOEF_UNIT_B 41472u
#define SC3_PPH_CARRY_B (48u * 41472u)
enum { SC3_MOEQ_ROUTER = 0, SC3_MOEQ_GATE, SC3_MOEQ_UP, SC3_MOEQ_DOWN, SC3_MOEQ_SH_GATE, SC3_MOEQ_SH_UP, SC3_MOEQ_SH_DOWN };
struct sc3_ppm_pass { int x; }; struct sc3_ppm { uint8_t *vtcm; uint32_t M, n_exp, np, mode[2][3], router_mode; uint64_t base[2][3], stride[3], router; const float *gate_vec; const __fp16 *x; __fp16 *y; uint32_t *ids; float *wgt, *probs, *shw; uint32_t *list, *where; struct sc3_ppm_pass *pass; __fp16 *rows; uint8_t rest[8192]; };
struct sc3_moef { uint8_t *vtcm; uint32_t vtcm_size, M, n_exp, mode[7]; uint64_t carry, router, sh[3], base[3], stride[3]; const float *gate_vec; const __fp16 *x; __fp16 *y; uint32_t carry_u, tight, ne, ids[8][8], users[64]; float wgt[8][8]; };
struct sc3_ppl { struct { uint32_t phase; } th[8]; atomic_int err; };
struct sc3_p3_job { uint32_t job_kind; };
#include <malloc.h>
struct sc3_ctx { uint32_t pp_opt; struct sc3_ppm ppm; struct sc3_moef moef; struct sc3_ppl ppl; const struct sc3_header *hdr; uint8_t *s_base, *w_base, *vtcm_base, *arena_base[4]; uint64_t s_size; uint32_t vtcm_size, vtcm_rctx, nth, pool_created, last_act_mode, pp_awake, draft_on, unit_keep, unit_held, unit_takes, quick_steps, carry_units, ahead_due, ahead_steps, code_steps, tops_used, tops_none, arena_gen, tight_steps; struct { uint8_t *at; uint64_t w; uint32_t gen, ok; } tops[32]; const uint8_t *carry_want, *carry_have, *ahead_have; dma_ring *ring; struct sc3_p3_job p3_job;
    struct { uint32_t pos, n; } draft; uint64_t pp_use[7][4], pp_ticks[8][SC3_PPM_T_N]; uint32_t few_users[9]; atomic_uint pool_done, pool_gen, pool_active, guard_refusals, bad_packets, gemv_calls, gemv_bad; atomic_int pool_bad; };
static struct sc3_ctx ctx; static uint64_t HAP_perf_get_qtimer_count(void) { sched_yield(); /* its waiting loops look at the clock in every round: eight threads on four cores */ struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return ((uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec) * 24 / 1250; }
static __thread uint32_t me = 7u; static _Atomic uint32_t owner; static uint32_t takes, uses, refuse, seed; static uint32_t rnd(void) { seed = seed * 1103515245u + 12345u; return seed >> 16; }
static int HAP_compute_res_hmx_lock(uint32_t r) { if (r != 77u) DIE("the wrong context"); if (refuse && !--refuse) return 5; uint32_t z = 0; if (!atomic_compare_exchange_strong(&owner, &z, me + 1u)) DIE("the matrix unit is taken twice"); takes++; return 0; }
static int HAP_compute_res_hmx_unlock(uint32_t r) { uint32_t z = me + 1u; if (!atomic_compare_exchange_strong(&owner, &z, 0u)) DIE("thread %u gives back what it does not have", me); return 0; }
static int hvx; static int sc3_main_hvx_enter(struct sc3_ctx *c) { hvx++; return 0; } static void sc3_main_hvx_exit(struct sc3_ctx *c) { hvx--; }
static int sc3_moeo_drain(dma_ring *r) { return 0; } static void sc3_ppl_fail(struct sc3_ppl *o, int rc) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); }
/* a step: the threads arrive one after another; thread 7 multiplies, some steps end with an error of any thread */
static uint32_t bad_thread, bad_code; static __thread uint32_t left;
static int sc3_ppl_poll(struct sc3_ppl *o, dma_ring *r, uint32_t tid) { const int e = atomic_load(&o->err); if (e) return e; o->th[tid].phase = 0; if (!left) left = 1u + tid % 3u; if (tid == 7u) { if (atomic_load(&owner) != 8u) DIE("a product without the matrix unit"); uses++; } if (tid == bad_thread) { sc3_ppl_fail(o, -(int)bad_code); left = 0; return -(int)bad_code; } if (--left) { sched_yield(); return 1; } return 2; }
static int moef_calls; static int sc3_pp_gdn_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) { if (kind == 47u) { if (tid == 7u) moef_calls++; return 0; } if (kind == 48u) return 0; if (kind != 49u) DIE("job %u", kind); left = 0; return sc3_pp_gdn_share(c, r, tid); }
static void sc3_moe_pool_wake(struct sc3_ctx *c) { atomic_store(&c->pool_active, 1u); }
static int draft_bad, ma_ok = SC3_ST_OK; static int sc3_draft_bad(struct sc3_ctx *c, uint32_t e) { return draft_bad; } static uint32_t sc3_chain_check(struct sc3_ctx *c, uint32_t a, uint32_t b, uint32_t p) { return ma_ok; } static uint32_t sc3_chain_check_pair(struct sc3_ctx *c, const struct sc3_req *r, uint32_t f, uint32_t z) { return SC3_ST_OK; }
static void sc3_lean_in(const void *p, size_t n) {} static void sc3_lean_out(const void *p, size_t n) {} static void sc3_moe_lean_out(struct sc3_ctx *c) {} static void sc3_chain_pair_out(struct sc3_ctx *c, uint32_t x) {}
static int sc3_pp_head_ok(struct sc3_ctx *c, uint32_t M, uint32_t cap, uint32_t e) { return 1; } static uint64_t sc3_pp_head_off(const struct sc3_header *h, uint32_t cap) { return 0; }
struct sc3_pp_chain_run_args { int x; }; static int sc3_pp_chain_run(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t M, uint32_t cap, uint32_t *at); static int sc3_pp_head_run(struct sc3_ctx *c, const float *res, uint32_t M, uint32_t cap);
static int sc3_moe_slice_va(struct sc3_ctx *c, const struct sc3_desc *d, uint64_t extra, uint64_t *va) { *va = 0x10000u * (d->arena_id + 1u) + extra; return 0; }
static int few_fits; static uint32_t few_tight; static int sc3_moef_ok(struct sc3_moef *f) { f->carry_u = 48u; f->tight = few_tight; return few_fits; } static void sc3_moef_reset(struct sc3_moef *f) { f->ne = 0; } static int coded; static void sc3_moef_code(const struct sc3_moef *f, uint32_t part) { coded = part == 0u && f->mode[SC3_MOEQ_GATE] == 700u && f->mode[SC3_MOEQ_DOWN] == 702u ? coded + 1 : -99; } static int cleared; static int sc3_ppm_ok(const struct sc3_ppm *o, uint32_t v) { cleared = 1; for (size_t i = 0; i < sizeof o->rest; i++) cleared &= !o->rest[i]; return 1; } static void sc3_ppm_reset(struct sc3_ppm *o) {}
typedef uintptr_t qurt_addr_t; enum { QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL = 1, QURT_MEM_DCACHE }; static int qurt_mem_cache_clean(qurt_addr_t a, uint32_t n, int op, int t) { return 0; }
#define FARF(...) ((void)0)
static int sc3_ahead_drain(struct sc3_ctx *c) { c->ahead_due = 0u; return 0; }
#include "unit_code.inc"
static uint32_t steps, err_step, head_err; /* the layers: some steps need the unit, others do not; one may fail */
static int step(struct sc3_ctx *c, uint32_t fail) { atomic_store(&c->ppl.err, 0); bad_thread = fail ? rnd() % 8u : 99u; if (fail) c->ahead_due = 1u; /* as a GDN layer that asked for the next mix */ bad_code = 55u; return sc3_tok_phase(c, 49u); }
static int sc3_pp_chain_run(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t M, uint32_t cap, uint32_t *at) { for (uint32_t i = 0; i < steps; i++) { *at = i; const int rc = step(c, i + 1u == err_step); if (rc) return rc; if (rnd() % 3u == 0u) { const int r2 = sc3_tok_phase(c, 48u); if (r2) return r2; } } return 0; }
static int sc3_pp_head_run(struct sc3_ctx *c, const float *res, uint32_t M, uint32_t cap) { return step(c, head_err); }
static atomic_int stop; static void *worker(void *a) { struct sc3_ctx *c = &ctx; me = (uint32_t)(uintptr_t)a; uint32_t mine = 0; while (!atomic_load(&stop)) { const uint32_t g = atomic_load_explicit(&c->pool_gen, memory_order_acquire); if (g == mine) { sched_yield(); continue; } mine = g; const int rc = sc3_tok_share(c, c->p3_job.job_kind, NULL, me); if (rc) atomic_store(&c->pool_bad, rc); atomic_fetch_add(&c->pool_done, 1u); } return 0; }
static struct sc3_rsp ask(uint32_t M, uint32_t mode, uint32_t K) { struct sc3_req q; memset(&q, 0, sizeof q); q.op = SC3_OP_QWEN4_CHAIN_BATCH; q.flags = 20u; q.mode = M | mode; q.R = 512u; q.K = K; struct sc3_rsp r; memset(&r, 0, sizeof r); r.status = 99; takes = uses = 0; sc3_pp_chain_request(&ctx, &q, &r); return r; }
static void did(uint32_t K, uint32_t takes_) { const uint32_t *d = (const uint32_t *)(ctx.s_base + SC3_PP_DID_OFF(ctx.hdr, 512)); if (d[3] != SC3_PP_DID || d[0] != K || d[1] != takes_) DIE("the engine reports bits %x and %u takes, not %x and %u", d[0], d[1], K, takes_); }
static void after(const char *w, uint32_t want) { if (atomic_load(&owner)) DIE("%s: the matrix unit is not given back", w); if (ctx.unit_held || ctx.unit_keep) DIE("%s: still marked as held", w); if (sc3_few_off >> 16) DIE("%s: what this request asked for stays on", w); if (hvx) DIE("%s: the vector unit", w); if (ctx.ahead_due) DIE("%s: transfers stay in the rings", w); if (want != ~0u && takes != want) DIE("%s: taken %u times, not %u", w, takes, want); if (atomic_load(&ctx.pool_active)) DIE("%s: the workers stay awake", w); }
int main(int n_, char **v) { struct sc3_ctx *c = &ctx; seed = (uint32_t)atoi(v[1]) * 7919u + 1u; static struct sc3_header h; static uint8_t w[1u << 20] __attribute__((aligned(4096))); h.ma_flags = SC3_MA_FLAG_CHAIN; h.raw_resid_off = 1u << 20; c->hdr = &h; c->w_base = w; for (int i = 0; i < 4; i++) c->arena_base[i] = w; c->vtcm_rctx = 77u; c->nth = 8; c->pool_created = 7; c->s_size = SC3_PP_RES_OFF(&h, 512) + SC3_PP_CHAIN_BYTES(512ull) + 4096; c->s_base = aligned_alloc(4096, (c->s_size + 4095) & ~4095ull);
    pthread_t t[7]; for (uintptr_t i = 0; i < 7; i++) pthread_create(t + i, 0, worker, (void *)i);
    for (int i = 0; i < 40; i++) { steps = 1u + rnd() % 12u; err_step = 0; head_err = 0; struct sc3_rsp r; const uint32_t M = 2u + rnd() % 7u, D = SC3_PP_DRAFT, S = SC3_PP_SCORES, O = SC3_FEW_UNIT_ONCE | (i & 1 ? SC3_FEW_QUICK : 0u);
        r = ask(M, D, O); if (r.status != SC3_ST_OK || !uses) DIE("a check: status %u", (unsigned)r.status); after("a check", 1u); did(O, 1u);
        r = ask(M, D | S, O); if (r.status != SC3_ST_OK) DIE("with scores"); after("with scores", 1u);
        r = ask(M, D, 0u); if (r.status != SC3_ST_OK) DIE("not asked for"); after("not asked for", steps); did(0u, steps);
        r = ask(M & ~1u, 0u, O); if (r.status != SC3_ST_OK) DIE("a prompt batch"); after("a prompt batch", steps);
        err_step = 1u + rnd() % steps; r = ask(M, D, O); if (r.status != SC3_ST_GEMV_BAD || r.aux != 55u) DIE("a failing step: status %u code %u", (unsigned)r.status, (unsigned)r.aux); after("after a failing step", 1u);
        r = ask(M, D, 0u); if (r.status != SC3_ST_GEMV_BAD) DIE("a failing step, not asked for"); after("a failing step, not asked for", err_step); err_step = 0;
        head_err = 1; r = ask(M, D | S, O); if (r.status != SC3_ST_GEMV_BAD) DIE("a failing output layer"); after("after a failing output layer", 1u); head_err = 0;
        refuse = 1; r = ask(M, D, O); if (r.status != SC3_ST_GEMV_BAD || r.aux != 42u) DIE("the unit is refused: status %u code %u", (unsigned)r.status, (unsigned)r.aux); after("the unit is refused", 0u); refuse = 0;
        r = ask(M, D, O | 1u << (24 + rnd() % 8u)); if (r.status != SC3_ST_BAD_ARG) DIE("unknown bits are taken"); after("unknown bits", 0u);
        r = ask(M, D, O | SC3_FEW_CODE); if (r.status != SC3_ST_OK) DIE("the code ahead is refused"); after("the code ahead", 1u); did(O | SC3_FEW_CODE, 1u);
        r = ask(M, D, O | SC3_FEW_STEPS); if (r.status != SC3_ST_OK) DIE("the steps' code ahead is refused"); after("the steps' code ahead", 1u); did(O | SC3_FEW_STEPS, 1u);
        draft_bad = 1; r = ask(M, D, O); if (r.status != SC3_ST_BAD_ARG) DIE("a refused draft"); after("a refused draft", 0u); draft_bad = 0; ma_ok = SC3_ST_BAD_ARG; r = ask(M, D, O); if (r.status == SC3_ST_OK) DIE("a refused position"); after("a refused position", 0u); ma_ok = SC3_ST_OK; }
    /* the experts' set-up */
    h.moe_tab_off = 4096; struct sc3_moe_layer *ml = (struct sc3_moe_layer *)(w + 4096); ml->layout_tag = 1; ml->topk = 8; ml->n_experts = 256; ml->gate_desc = 0; ml->up_desc = 1; ml->down_desc = 2; ml->shexp_gate_desc = 3; ml->shexp_up_desc = 4; ml->shexp_down_desc = 5; ml->router_desc = 6; ml->stride_gate = 100; ml->stride_up = 200; ml->stride_down = 300; ml->shexp_gate_vec_off = 8192;
    for (uint32_t i = 0; i < 7u; i++) { struct sc3_desc *d = (struct sc3_desc *)&h.desc[i]; d->arena_id = i; d->mode = 700u + i; d->R = i == 6u ? 256u : i % 3u == 2u ? 2048u : 512u; d->K = i != 6u && i % 3u == 2u ? 512u : 2048u; }
    static struct sc3_moef a; for (int k = 0; k < 3; k++) { coded = 0; memset(&c->ppm, 0xA5, sizeof c->ppm); memset(&c->moef, 0, sizeof c->moef); few_fits = 1; sc3_few_off = (k ? SC3_FEW_QUICK : 0u) | (k == 2 ? SC3_FEW_CODE : 0u); c->pp_awake = 1; const int rc = sc3_pp_moe_run(c, 0, 5, 512); if (rc) DIE("the experts' set-up: %d", rc); if (coded != (k == 2)) DIE("code asked for %d times", coded); if (!k) a = c->moef; else if (memcmp(&a, &c->moef, sizeof a)) DIE("the experts get something else without clearing"); }
    for (few_tight = 0; few_tight < 2u; few_tight++) { const uint32_t n = c->tight_steps; sc3_few_off = SC3_FEW_QUICK; if (sc3_pp_moe_run(c, 0, 8, 512) || c->tight_steps != n + few_tight) DIE("the closer maps are counted wrongly"); } few_tight = 1;
    memset(&c->ppm, 0xA5, sizeof c->ppm); few_fits = 0; cleared = 0; sc3_few_off = SC3_FEW_QUICK; if (sc3_pp_moe_run(c, 0, 5, 512)) DIE("the way for whole batches"); if (!cleared) DIE("the way for whole batches finds junk"); if (sc3_few_off != SC3_FEW_QUICK) DIE("the bit is lost"); if (c->tight_steps != 1u) DIE("a refused layer counts as a closer map");
    atomic_store(&stop, 1); for (int i = 0; i < 7; i++) pthread_join(t[i], 0); printf("PASS\n"); return 0; }
