static uint64_t HAP_perf_get_qtimer_count(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return ((uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec) * 96 / 1000; } /* five times too fast, so the engine's time limits are 2 and 4 s */
#ifdef SC3_TWINS_TEST /* twins/twins.h: a thread with two shares sleeps on their semaphores in turn, at most 10 ms, as sc3_share_sleep says */
#define SEM_WAIT(s) do { struct timespec w_; clock_gettime(CLOCK_REALTIME, &w_); w_.tv_nsec += 10000000; if (w_.tv_nsec >= 1000000000) { w_.tv_sec++; w_.tv_nsec -= 1000000000; } sem_timedwait(s, &w_); } while (0)
#define ASLEEP 1
#define TW_WORKERS(c) for (int p_ = 0; p_ < 3; p_++) for (int h_ = 0; h_ < 2; h_++) tw_pair[p_].w[h_] = &(c)->pool_workers[tw_with[p_][h_]]
#else
#define SEM_WAIT(s) sem_wait(s)
#define ASLEEP 7
#define TW_WORKERS(c) ((void)0)
#endif
static int lock_rc; static atomic_int locks, asleep; static uint32_t awake_hvx; static dma_ring R[8];
static int HAP_compute_res_hmx_lock(uint32_t r) { if (lock_rc) return lock_rc; if (atomic_fetch_add(&locks, 1)) DIE("the matrix unit is locked twice"); return 0; } static void HAP_compute_res_hmx_unlock(uint32_t r) { atomic_fetch_sub(&locks, 1); }
static int qurt_hvx_lock(int m) { return 0; } static int qurt_hvx_unlock(void) { return 0; } static int sc3_main_hvx_enter(struct sc3_ctx *c) { return 0; } static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
static int qurt_sem_up(sem_t *s) { return sem_post(s); } static int qurt_sem_down_timed(sem_t *s, int us) { atomic_fetch_add(&asleep, 1); SEM_WAIT(s); atomic_fetch_sub(&asleep, 1); return 0; } /* no time limit: a missing wake-up must show */
static int sc3_moeo_drain(dma_ring *r) { r->out = r->in; r->load = 0; return 0; } static void sc3_lean_in(const void *p, size_t n) {} static void sc3_lean_out(const void *p, size_t n) {}
static int sc3_moe_slice_va(struct sc3_ctx *c, const struct sc3_desc *d, uint64_t extra, uint64_t *va) { *va = d->blob_off + extra; return 0; }
static int sc3_pp_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) { if (kind != 48u) DIE("job kind %u", kind); me = tid; return sc3_pp_share(c, r, tid); }
#include "engine_code.inc"
static void ask(uint32_t token, uint32_t m, uint32_t flags, uint32_t cap, struct sc3_rsp *rsp) { M = m; const size_t n = m ? m : 1; memset(rowt, 0, n * 144); memset(c_row, 0, n * 36 * sizeof *c_row); memset(c_ids, 0, n * sizeof *c_ids); memset(done_sum, 0, sizeof done_sum); memset(clk, 0, sizeof clk); memset(with, 0, sizeof with); for (int t = 0; t < 8; t++) clk[t][t] = 1;
    memset(&c_rwraw, 0, sizeof c_rwraw); memset(c_rw, 0, sizeof c_rw); memset(c_act, 0, sizeof c_act); memset(c_ld, 0, sizeof c_ld); memset(c_turn, 0, sizeof c_turn); memset(c_lg, 0, sizeof c_lg); memset(c_raw, 0, sizeof c_raw); memset(c_f16, 0, sizeof c_f16); memset(c_gu, 0, sizeof c_gu); memset(c_hid, 0, sizeof c_hid); memset(c_out, 0, sizeof c_out); memset(&c_sort, 0, sizeof c_sort); memset(c_cnt, 0, sizeof c_cnt); memset(c_put, 0, sizeof c_put); memset(c_sw, 0, sizeof c_sw); memset(c_hs, 0, sizeof c_hs); /* every cell: the clocks begin anew with each request */ memset(&c_phase, 0, sizeof c_phase);
    const struct sc3_req req = { .op = SC3_OP_QWEN4_MOE_BATCH, .token = token, .pos = m, .flags = flags, .R = cap }; memset(rsp, 0, sizeof *rsp); request(&ctx, req, rsp); }
static void good(uint32_t m, const char *when) { struct sc3_rsp r; ask(1, m, 0, 2048, &r); if (r.status != SC3_ST_OK) DIE("%u tokens %s: status %d code %u", m, when, (int)r.status, r.aux); for (uint32_t t = 0; t < m; t++) if (done_sum[t] != 1u) DIE("token %u added up %u times", t, done_sum[t]); for (int t = 0; t < 8; t++) if (R[t].in != R[t].out) DIE("transfers left");
    if (atomic_load(&ctx.pool_active)) DIE("the workers were not sent to sleep"); if (atomic_load(&locks)) DIE("the matrix unit stays locked"); }
int main(void) { srand(3); struct sc3_ctx *c = &ctx; static struct sc3_header h; static uint8_t w[65536] __attribute__((aligned(128))); const uint32_t X = 2048; truth = malloc(X * 32u); rowt = calloc(X * 36u, 4); c_row = calloc(X * 36u, sizeof *c_row); c_ids = calloc(X, sizeof *c_ids);
    for (uint32_t t = 0; t < X; t++) for (int k = 0; k < 8; k++) { again:; const uint32_t e = (uint32_t)rand() % 256u; for (int q = 0; q < k; q++) if (truth[t * 8 + q] == e) goto again; truth[t * 8 + k] = e; }
    h.raw_resid_off = 40960; h.moe_tab_off = 1024; h.moe_n_layers = 2; h.ma_flags = SC3_MA_FLAG_MOE; c->hdr = &h; c->w_base = c->arena_base[0] = w; c->s_size = SC3_PP_X_OFF(&h) + SC3_PP_BYTES(2048ull, h.ma_flags); c->s_base = aligned_alloc(4096, c->s_size); c->vtcm_base = vt; c->vtcm_size = 8u << 20; c->nth = 8; c->pool_created = 7; c->ring = &R[7];
    struct sc3_moe_layer *m = (struct sc3_moe_layer *)(w + 1024) + 1; m->layout_tag = 1; m->topk = 8; m->n_experts = 256; m->router_desc = 0; m->gate_desc = 1; m->up_desc = 2; m->down_desc = 3; m->shexp_gate_desc = 4; m->shexp_up_desc = 5; m->shexp_down_desc = 6; m->stride_gate = m->stride_up = m->stride_down = 12 * 256 * TBX; m->shexp_gate_vec_off = 8192;
    for (int k = 0; k < 7; k++) { h.desc[k].mode = k == 0 ? 16 : k < 4 ? TBX : 1088; h.desc[k].R = k == 0 ? 256 : k % 3 ? 512 : 2048; h.desc[k].K = k && k % 3 == 0 ? 512 : 2048; h.desc[k].blob_off = k == 0 ? 0 : k < 4 ? name(0, (uint32_t)k - 1, 0) : name(E, (uint32_t)k - 4, 0); }
    TW_WORKERS(c); pthread_t p[7]; for (uint32_t i = 0; i < 7; i++) { sem_init(&c->pool_go[i], 0, 0); c->pool_workers[i] = (struct sc3_p3_worker){ c, i, &R[i] }; pthread_create(&p[i], NULL, (void *(*)(void *))sc3_p3_worker_fn, &c->pool_workers[i]); }
    while (atomic_load(&asleep) < ASLEEP) sched_yield(); /* as on the DSP before the first request */
    struct sc3_rsp r; good(300, "first"); good(1, "after sleep"); good(33, "again"); good(2048, "again");
    const uint32_t bad[6][4] = { { 1, 0, 0, 2048 }, { 1, 2049, 0, 2048 }, { 1, 1, 0, 4096 }, { 1, 1, 1, 2048 }, { 2, 1, 0, 2048 }, { 1, 1, 0, 0 } }; for (int k = 0; k < 6; k++) { ask(bad[k][0], bad[k][1] > 2048 ? 1 : bad[k][1], bad[k][2], bad[k][3] , &r); if (k == 1) { const struct sc3_req q = { .op = SC3_OP_QWEN4_MOE_BATCH, .token = 1, .pos = 2049, .R = 2048 }; memset(&r, 0, sizeof r); request(c, q, &r); } if (r.status != SC3_ST_BAD_ARG) DIE("malformed request %d: status %d", k, (int)r.status); }
    poison = 280; ask(1, 300, 0, 2048, &r); poison = 0; if (r.status != SC3_ST_GEMV_BAD || r.aux != 55u) DIE("infinity: status %d code %u", (int)r.status, r.aux); good(300, "after an infinity");
    lock_rc = 1; ask(1, 300, 0, 2048, &r); lock_rc = 0; if (r.status != SC3_ST_GEMV_BAD || r.aux != 42u) DIE("no matrix unit: status %d code %u", (int)r.status, r.aux); good(511, "after a refused matrix unit");
    atomic_store(&dma_fail, 300); ask(1, 300, 0, 2048, &r); atomic_store(&dma_fail, 0); if (r.status != SC3_ST_GEMV_BAD || r.aux != 41u) DIE("late transfer: status %d code %u", (int)r.status, r.aux); for (int t = 0; t < 8; t++) if (R[t].in != R[t].out) DIE("transfers left after a failure"); good(700, "after a late transfer");
    printf("PASS engine requests: 7 batches, 6 malformed, 3 failures\n"); fflush(stdout); _Exit(0); }
