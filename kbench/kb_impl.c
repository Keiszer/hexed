/* Times one weight matrix through the engine's own sc3_qk_start / sc3_qk_finish (sc3_quasar_kern.c, unchanged) on 8 threads (KB_THREADS=4, for v73: its eight shares in pairs on four).
 * Buffer: [weights][K floats x][R floats out], each part aligned to 4096. DSP setup is copied from m2_impl.c. */
#include <AEEStdErr.h>
#include <HAP_farf.h>
#include <HAP_compute_res.h>
#include <HAP_mem.h>
#include <HAP_perf.h>
#include <HAP_power.h>
#include <HAP_dcvs.h>
#include <qurt.h>
#include <qurt_thread.h>
#include <qurt_timer.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include "kb_iface.h"
#include "sc3_quasar_kern.h"
struct kb { int dummy; };
AEEResult kb_iface_open(const char *uri, remote_handle64 *h) { (void)uri; struct kb *p = calloc(1, sizeof *p); if (!p) return AEE_ENOMEMORY; *h = (remote_handle64)p; return AEE_SUCCESS; }
AEEResult kb_iface_close(remote_handle64 h) { free((void *)h); return AEE_SUCCESS; }
static int m2_vtcm_release_cb(unsigned int rctx, void *state) { (void)rctx; (void)state; return 0; }
#ifndef KB_THREADS
#define KB_THREADS 8
#endif
static uint8_t stk[8][32768] __attribute__((aligned(128)));
static struct sc3_qk_job J; static uint32_t passes, staged, windows; enum { MAXWIN = 128 }; static uint64_t W0[MAXWIN][8], W1[MAXWIN][8], PC[MAXWIN], PT[MAXWIN]; static _Atomic uint32_t arrived; static _Atomic int bad; static uint64_t S0[8], S1[8];
#ifdef SC3_TWO_TOK /* mode bit 16: two tokens per pass; bit 17: one token, the second input. The second input and result follow the page of times. */
static struct { const float *x; float *out; int two; } J2;
static int kb_start(const struct sc3_qk_job *j, dma_ring *r, uint32_t t) { if (!J2.two) return sc3_qk_start(j, r, t); const struct sc3_qk_job2 q = { *j, J2.x, J2.out }; return sc3_qk_start2(&q, r, t); }
static int kb_finish(const struct sc3_qk_job *j, dma_ring *r, uint32_t t) { if (!J2.two) return sc3_qk_finish(j, r, t); const struct sc3_qk_job2 q = { *j, J2.x, J2.out }; return sc3_qk_finish2(&q, r, t); }
#else
#define kb_start sc3_qk_start
#define kb_finish sc3_qk_finish
#endif
static void meet(uint32_t n) { atomic_fetch_add(&arrived, 1); const uint64_t t = qurt_timer_get_ticks(); while (atomic_load(&arrived) < (uint32_t)KB_THREADS * n && !atomic_load(&bad)) if (QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - t) > 5000000ull) atomic_store(&bad, 77); }
static void work(void *arg) {
    const uint32_t t = (uint32_t)(uintptr_t)arg; uint32_t m = 0; void *mem = memalign(128, gg_ring_sizeof(256)); if (!mem) { atomic_store(&bad, 12); return; }
    qurt_hvx_lock(QURT_HVX_MODE_128B); dma_ring *r = gg_ring_init(mem, 256); struct sc3_qk_job j = J; j.reuse = 0;
    meet(++m); S0[t] = qurt_timer_get_ticks();
    for (uint32_t p = 0; p < staged && !atomic_load(&bad); p++) { /* staging the input every pass; the first one warms up */
#if KB_THREADS < 8 /* the shares of a pair wait for their transfers one after the other: the input first, then the rows as in the windows */
        for (uint32_t s = t; s < 8u; s += (uint32_t)KB_THREADS) { const int e = kb_start(&j, r, s); if (e) atomic_store(&bad, e); sc3_qk_cancel(&j, r); }
        meet(++m); if (atomic_load(&bad)) break;
        struct sc3_qk_job k = j; k.reuse = 1; for (uint32_t s = t; s < 8u; s += (uint32_t)KB_THREADS) { int e = kb_start(&k, r, s); if (!e) e = kb_finish(&k, r, s); if (e) atomic_store(&bad, e); }
        meet(++m);
#else
        int e = kb_start(&j, r, t); if (e) atomic_store(&bad, e); meet(++m); if (atomic_load(&bad)) break;
        e = kb_finish(&j, r, t); if (e) atomic_store(&bad, e); meet(++m);
#endif
        if (p == 0) S0[t] = qurt_timer_get_ticks(); }
    S1[t] = qurt_timer_get_ticks(); j.reuse = 1;
    for (uint32_t w = 0; w < windows && !atomic_load(&bad); w++) { /* short windows, each with its own time and thread 0's cycle count: the clock can drop for a few ms at a time */
        meet(++m); const uint64_t c = t ? 0 : HAP_perf_get_pcycles(); W0[w][t] = qurt_timer_get_ticks();
        for (uint32_t p = 0; p < passes && !atomic_load(&bad); p++) { for (uint32_t s = t; s < 8u; s += (uint32_t)KB_THREADS) { int e = kb_start(&j, r, s); if (!e) e = kb_finish(&j, r, s); if (e) atomic_store(&bad, e); } }
        W1[w][t] = qurt_timer_get_ticks(); if (!t) { PC[w] = HAP_perf_get_pcycles() - c; PT[w] = W1[w][0] - W0[w][0]; } }
    qurt_hvx_unlock(); free(mem);
}
static uint64_t window(const uint64_t *a, const uint64_t *b) { uint64_t lo = ~0ull, hi = 0; for (int i = 0; i < KB_THREADS; i++) { if (a[i] < lo) lo = a[i]; if (b[i] > hi) hi = b[i]; } return QURT_TIMER_TIMETICK_TO_US(hi - lo); }
/* arg0 = R, arg1 = K, arg2 = passes per window | staged passes << 16 | windows << 32. After the results, aligned to 4096: per window { us, cycles of thread 0, us of thread 0 }. out0 = us of all windows, out1 = us of staged-1 passes with staging, out2 = error */
AEEResult kb_iface_test(remote_handle64 handle, uint32 mode, uint32 fd, uint64 size, uint64 arg0, uint64 arg1, uint64 arg2, uint64 *out0, uint64 *out1, uint64 *out2, int32 *stage) {
    struct kb *h = (struct kb *)handle; if (!h || !out0 || !out1 || !out2 || !stage) return AEE_EBADPARM; *out0 = *out1 = *out2 = 0; *stage = 0;
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_apptype; rq.apptype=HAP_POWER_COMPUTE_CLIENT_CLASS; HAP_power_set((void*)h,&rq); }
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_DCVS_v3; rq.dcvs_v3.set_dcvs_enable=TRUE; rq.dcvs_v3.dcvs_enable=FALSE; rq.dcvs_v3.set_bus_params=TRUE; rq.dcvs_v3.bus_params.min_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.bus_params.max_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.bus_params.target_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.set_core_params=TRUE; rq.dcvs_v3.core_params.min_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.core_params.max_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.core_params.target_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.set_sleep_disable=TRUE; rq.dcvs_v3.sleep_disable=TRUE; HAP_power_set((void*)h,&rq); }
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_HVX; rq.hvx.power_up=TRUE; HAP_power_set((void*)h,&rq); }
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_HMX_v2; rq.hmx_v2.set_power=TRUE; rq.hmx_v2.power_up=TRUE; rq.hmx_v2.set_clock=TRUE; rq.hmx_v2.target_corner=HAP_DCVS_EXP_VCORNER_MAX; rq.hmx_v2.min_corner=HAP_DCVS_EXP_VCORNER_MAX; rq.hmx_v2.max_corner=HAP_DCVS_EXP_VCORNER_MAX; rq.hmx_v2.perf_mode=HAP_CLK_PERF_HIGH; HAP_power_set((void*)h,&rq); }
    const uint32_t flags = mode >> 16; mode &= 0xFFFFu;
#ifndef SC3_TWO_TOK
    if (flags) { *stage = 8; return AEE_SUCCESS; }
#endif
    const uint32_t R = (uint32_t)arg0, K = (uint32_t)arg1; const uint64_t W = (uint64_t)((R + 31u) / 32u) * (K / 32u) * sc3_qk_tile_bytes(mode), xo = (W + 4095u) & ~4095ull, oo = (xo + K * 4ull + 4095u) & ~4095ull;
    passes = (uint32_t)(arg2 & 0xFFFF); staged = (uint32_t)(arg2 >> 16 & 0xFFFF); windows = (uint32_t)(arg2 >> 32); const uint64_t wo = (oo + ((R + 31u) & ~31u) * 4ull + 4095u) & ~4095ull;
    if (!R || !K || K % 256u || !W || !passes || staged < 2u || !windows || windows > MAXWIN || size < wo + 4096u) { *stage = 8; return AEE_SUCCESS; }
    const uint64_t x2o = wo + 4096u, o2o = (x2o + K * 4ull + 4095u) & ~4095ull, end = o2o + ((R + 31u) & ~31u) * 4ull; if (flags && size < end) { *stage = 8; return AEE_SUCCESS; }

#ifdef SC3_TWO_TOK
    if ((flags & 1u) && !sc3_qk_two_ok(mode)) { *stage = 8; return AEE_SUCCESS; }
    const struct sc3_qk_map map = (flags & 1u) ? sc3_qk_map2_of(mode, K) : sc3_qk_map_of(mode, K);
#else
    const struct sc3_qk_map map = sc3_qk_map_of(mode, K);
#endif
    if (!map.need) { *stage = 8; return AEE_SUCCESS; }
    unsigned qt = 0, qa = 0; compute_res_vtcm_page_t l1, l2; HAP_compute_res_query_VTCM(0, &qt, &l1, &qa, &l2); const uint32_t V = qt ? qt : 8388608u;
    compute_res_attr_t at; HAP_compute_res_attr_init(&at); HAP_compute_res_attr_set_serialize(&at, 0); HAP_compute_res_attr_set_cache_mode(&at, 1); HAP_compute_res_attr_set_vtcm_param_v2(&at, V, V, V);
    HAP_compute_res_attr_set_hmx_param(&at, 1); HAP_compute_res_attr_set_release_callback(&at, m2_vtcm_release_cb, NULL);
    const uint32_t rc = HAP_compute_res_acquire(&at, 1000000); if (!rc) { *stage = 1; return AEE_SUCCESS; }
    void *vt = NULL; unsigned vs = 0; if (HAP_compute_res_attr_get_vtcm_ptr_v2(&at, &vt, &vs) != 0 || !vt || vs < map.need) { HAP_compute_res_release(rc); *stage = 2; return AEE_SUCCESS; }
    if (HAP_compute_res_acquire_cached(rc, 10000000) != 0) { *stage = 9; HAP_compute_res_release(rc); return AEE_SUCCESS; }
    uint8_t *d = HAP_mmap2(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, (int)fd, 0); if (d == (void *)-1 || !d) { *stage = 3; goto out; }
    memset(&J, 0, sizeof J); J.vtcm = vt; J.w = (uintptr_t)d; J.x = (const float *)(d + xo); J.out = (float *)(d + oo); J.mode = mode; J.R = R; J.K = K;
#ifdef SC3_TWO_TOK
    J2.two = (int)(flags & 1u); J2.x = (const float *)(d + x2o); J2.out = (float *)(d + o2o); if (flags & 2u) { J.x = J2.x; J.out = J2.out; }
    if (flags) qurt_mem_cache_clean((qurt_addr_t)(d + x2o), (qurt_size_t)(o2o - x2o), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#endif
    qurt_mem_cache_clean((qurt_addr_t)(d + xo), (qurt_size_t)(oo - xo), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    atomic_store(&arrived, 0); atomic_store(&bad, 0); int prio = qurt_thread_get_priority(qurt_thread_get_id()), made = 0; if (prio < 1) prio = 1; if (prio > 254) prio = 254; qurt_thread_t id[8];
    for (int i = 0; i < KB_THREADS; i++) { qurt_thread_attr_t a; qurt_thread_attr_init(&a); qurt_thread_attr_set_stack_addr(&a, stk[i]); qurt_thread_attr_set_stack_size(&a, sizeof stk[i]); qurt_thread_attr_set_priority(&a, prio); qurt_thread_attr_set_name(&a, "kbench");
        if (qurt_thread_create(&id[i], &a, work, (void *)(uintptr_t)i)) { atomic_store(&bad, 6); break; } made++; }
    for (int i = 0; i < made; i++) { int s; qurt_thread_join(id[i], &s); }
    qurt_mem_cache_clean((qurt_addr_t)(d + oo), (qurt_size_t)(((R + 31u) & ~31u) * 4u), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    if (flags) qurt_mem_cache_clean((qurt_addr_t)(d + o2o), (qurt_size_t)(end - o2o), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    uint64_t *q = (uint64_t *)(d + wo); for (uint32_t w = 0; w < windows; w++) { q[3 * w] = window(W0[w], W1[w]); q[3 * w + 1] = PC[w]; q[3 * w + 2] = QURT_TIMER_TIMETICK_TO_US(PT[w]); *out0 += q[3 * w]; }
    qurt_mem_cache_clean((qurt_addr_t)q, 4096, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    *out1 = window(S0, S1); *out2 = (uint32_t)atomic_load(&bad); *stage = *out2 ? 9 : 6; HAP_munmap2(d, (size_t)size);
out: HAP_compute_res_release_cached(rc); HAP_compute_res_release(rc); return AEE_SUCCESS;
}
