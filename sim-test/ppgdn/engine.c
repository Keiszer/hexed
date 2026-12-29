/* The engine's own request, wake-up and thread code around a GDN batch, eight real threads, workers asleep at first as on the DSP; the parts of the layer without data (ctl_parts.h). Made by engine.sh. */
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <semaphore.h>
#include <time.h>
#include <stdatomic.h>
typedef struct { int in, out; } dma_ring;
#ifndef SC3_PPG_SMALL
#define SC3_PPG_SMALL(M) 0
#endif
#include SRC
#include "ctl_conv.h"
#include "sc3_session_layout.h"
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_P3_NWORKERS
#define SC3_P3_NWORKERS 7u
#define SC3_PPM_T_N 12
#ifndef SC3_MODE_BF16_PROBE
#define SC3_MODE_BF16_PROBE 701u
#endif
#define QURT_HVX_MODE_128B 0
#define DIE(...) do { printf("FAIL " __VA_ARGS__); printf("\n"); fflush(stdout); _Exit(1); } while (0)
struct sc3_p3_job { uint32_t job_kind; }; struct sc3_ctx; struct sc3_p3_worker { struct sc3_ctx *c; uint32_t idx; dma_ring *ring; };
#include <malloc.h>
#ifndef SC3_PP_KIND0
#define SC3_PP_KIND0 48u
#endif
struct sc3_gdn_lazy { uint32_t n; }; static void sc3_gdn_lazy_init(struct sc3_gdn_lazy *z, uint32_t layer) { z->n = 0u; } /* nothing is ever postponed here */
struct sc3_ctx { struct sc3_ppl ppl; uint64_t pp_ticks[8][SC3_PPM_T_N]; struct sc3_header *hdr; uint32_t pp_awake; uint8_t *s_base, *w_base, *arena_base[4], *vtcm_base; uint64_t s_size; uint32_t vtcm_size, vtcm_rctx, nth, pool_created, last_act_mode; dma_ring *ring; struct sc3_p3_job p3_job;
    atomic_uint pool_done, pool_gen, pool_active, pool_abort, pool_exited, pool_hvx_locked, guard_refusals, bad_packets, gemv_calls, gemv_bad; atomic_int pool_bad; sem_t pool_go[7]; struct sc3_p3_worker pool_workers[7]; struct sc3_gdn_lazy *gdn_lazy, *gdn_lz; uint32_t gdn_lazy_none; };
static struct sc3_ctx ctx;
static uint64_t HAP_perf_get_qtimer_count(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return ((uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec) * 96 / 1000; } /* five times too fast */
#ifdef SC3_TWINS_TEST /* twins/twins.h: a thread with two shares sleeps on their semaphores in turn, at most 10 ms, as sc3_share_sleep says */
#define SEM_WAIT(s) do { struct timespec w_; clock_gettime(CLOCK_REALTIME, &w_); w_.tv_nsec += 10000000; if (w_.tv_nsec >= 1000000000) { w_.tv_sec++; w_.tv_nsec -= 1000000000; } sem_timedwait(s, &w_); } while (0)
#define ASLEEP 1
#define TW_WORKERS(c) for (int p_ = 0; p_ < 3; p_++) for (int h_ = 0; h_ < 2; h_++) tw_pair[p_].w[h_] = &(c)->pool_workers[tw_with[p_][h_]]
#else
#define SEM_WAIT(s) sem_wait(s)
#define ASLEEP 7
#define TW_WORKERS(c) ((void)0)
#endif
static int lock_rc; static int no_unit(void) { return lock_rc; } static atomic_int locks, asleep; static dma_ring R[8]; static uint64_t in_, out_;
static int HAP_compute_res_hmx_lock(uint32_t r) { if (lock_rc) return lock_rc; if (atomic_fetch_add(&locks, 1)) DIE("the matrix unit is locked twice"); return 0; } static void HAP_compute_res_hmx_unlock(uint32_t r) { atomic_fetch_sub(&locks, 1); }
static int qurt_hvx_lock(int m) { return 0; } static int qurt_hvx_unlock(void) { return 0; } static int sc3_main_hvx_enter(struct sc3_ctx *c) { return 0; } static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
static int qurt_sem_up(sem_t *s) { return sem_post(s); } static int qurt_sem_down_timed(sem_t *s, int us) { atomic_fetch_add(&asleep, 1); SEM_WAIT(s); atomic_fetch_sub(&asleep, 1); return 0; }
static int sc3_moeo_drain(dma_ring *r) { r->out = r->in; return 0; }
static void sc3_lean_in(const void *p, size_t n) {} static void sc3_lean_out(const void *p, size_t n) {} /* x and y of the request */

static int sc3_moe_slice_va(struct sc3_ctx *c, const struct sc3_desc *d, uint64_t extra, uint64_t *va) { *va = d->blob_off + extra; return 0; } static uint8_t *sc3_w_ptr(const struct sc3_ctx *c, const struct sc3_desc *d) { return c->w_base + d->blob_off; }
static int sc3_pp_gdn_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) { if (kind != 49u) DIE("job kind %u", kind); if (!rs) rs = tid * 7919u + 1u; return sc3_pp_gdn_share(c, r, tid); }
#include "engine_code.inc"
static struct sc3_rsp r_; static void ask(uint32_t token, uint32_t m, uint32_t flags, uint32_t cap) { for (int i = 0; i < 8; i++) turn[i] = 0; bad = 0; run_now = 0; flushed = 0; const struct sc3_req q = { .op = SC3_OP_QWEN4_GDN_BATCH, .token = token, .pos = m, .flags = flags, .R = cap }; memset(&r_, 0, sizeof r_); request(&ctx, q, &r_); }
static void good(uint32_t m, const char *when) { before_ = after_ = 0; ask(1, m, 0, 2048); in_ = before_; out_ = after_; if (r_.status != SC3_ST_OK || bad) DIE("%u tokens %s: status %d code %u", m, when, (int)r_.status, r_.aux); static const int want[6] = { 7, 8, 0, 7, 8, 8 }; for (int i = 0; i < 6; i++) if (turn[i] != want[i]) DIE("part %d done by %d threads", i, turn[i]);
    if (in_ != 1 || out_ != 1) DIE("the cache is not emptied before and after the layer"); if (atomic_load(&ctx.pool_active)) DIE("the workers were not sent to sleep"); if (atomic_load(&locks)) DIE("the matrix unit stays locked"); }
static void fails_(const char *what, uint32_t code) { ask(1, 300, 0, 2048); if (r_.status != SC3_ST_GEMV_BAD || r_.aux != code) DIE("%s: status %d code %u", what, (int)r_.status, r_.aux); for (int t = 0; t < 8; t++) if (R[t].in != R[t].out) DIE("transfers left after: %s", what); if (atomic_load(&locks)) DIE("the matrix unit stays locked after: %s", what); }
int main(void) { struct sc3_ctx *c = &ctx; static struct sc3_header h; static uint8_t w[65536] __attribute__((aligned(4096))); static uint8_t st[4 << 20] __attribute__((aligned(4096))); rs = 1; dry = 0;
    h.raw_resid_off = 40960; h.gdn_tab_off = 1024; h.gdn_n_layers = 2; h.ma_flags = SC3_MA_FLAG_GDN; c->hdr = &h; c->w_base = c->arena_base[0] = w; c->arena_base[2] = st; c->s_size = SC3_PP_X_OFF(&h) + SC3_PP_BYTES(2048ull, h.ma_flags); c->s_base = aligned_alloc(4096, (c->s_size + 4095) & ~4095ull); c->vtcm_base = w; c->vtcm_size = 8u << 20; c->nth = 8; c->pool_created = 7; c->ring = &R[7];
    struct sc3_gdn_layer *g = (struct sc3_gdn_layer *)(w + 1024) + 1; g->qkvz_desc = 0; g->ba_desc = 1; g->ssm_out_desc = 2; g->state_arena = 2; g->ring_off = 0; g->state_off = 98304; g->conv1d_off = 4096; g->ssm_norm_off = 8192; g->dt_bias_off = 12288; g->ssm_a_off = 12416;
    h.desc[0].R = 12288; h.desc[1].R = 64; h.desc[2].R = 2048; h.desc[0].K = h.desc[1].K = 2048; h.desc[2].K = 4096; h.desc[1].mode = 701;
    TW_WORKERS(c); pthread_t p[7]; for (uint32_t i = 0; i < 7; i++) { sem_init(&c->pool_go[i], 0, 0); c->pool_workers[i] = (struct sc3_p3_worker){ c, i, &R[i] }; pthread_create(&p[i], NULL, (void *(*)(void *))sc3_p3_worker_fn, &c->pool_workers[i]); }
    while (atomic_load(&asleep) < ASLEEP) sched_yield(); good(300, "first"); good(1, "after sleep"); for (int i = 0; i < 20; i++) good(33 + i, "again"); good(2048, "again");
    const uint32_t b[6][4] = { { 1, 0, 0, 2048 }, { 1, 2049, 0, 2048 }, { 1, 1, 0, 4096 }, { 1, 1, 1, 2048 }, { 2, 1, 0, 2048 }, { 1, 1, 0, 0 } }; for (int k = 0; k < 6; k++) { ask(b[k][0], b[k][1], b[k][2], b[k][3]); if (r_.status != SC3_ST_BAD_ARG) DIE("malformed request %d accepted", k); } good(300, "after malformed ones");
    FAILS = 0; fails_("decay parameter", 56); FAILS = -1; good(300, "after a refused layer"); FAILS = 1; fails_("late transfer in the first matrix", 41); FAILS = 5; fails_("late transfer in the last matrix", 41); FAILS = -1; good(511, "after late transfers");
    lock_rc = 1; fails_("no matrix unit", 42); lock_rc = 0; good(700, "after a refused matrix unit"); REFUSES = 4; fails_("a phase that cannot run", 77); REFUSES = -1; good(5, "at last"); printf("PASS engine requests\n"); fflush(stdout); _Exit(0); }
