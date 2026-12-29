/* Part of sc3session_impl.c (SC3_QWEN4_HC_EARLY, on for Quasar builds): one hyper-connection mix, one token, in a single hand-off.
 * The parts, with a meeting point between them:
 *   0  both matrices queued, the up matrix behind the down one; the combine left over from the block before, if any; down
 *   1  every thread finishes the down step for itself (a few hundred vector operations); up and gate
 *   2  every thread adds its eighth of the four gated streams
 * Memory: 8 x SC3_HC_VTCM_T for the down matrix as before, then 8 x SC3_HC_EARLY_UP_T for the up matrix, then the values handed from part to part.
 * Results equal the ordinary path bit for bit. After an error a thread empties its own queue before it returns. */
#define SC3_HC_EARLY_WS_OFF (SC3_HC_NT * (SC3_HC_VTCM_T + SC3_HC_EARLY_UP_T))
#define SC3_HC_EARLY_VTCM (SC3_HC_EARLY_WS_OFF + SC3_HC_EARLY_WS)
/* Counting builds: cycles of all threads in each part, in fields 1 to 5 of the combine's row, which this path hardly uses:
 * queueing, inputs (gamma, combine), rounding, down, finish and up. The meeting points and the sum are the rest. */
#ifdef SC3_QK_PROF
#define SC3_HC_LAP(k) do { const uint64_t n = sc3_pf_cycles(); c->hc_pf[tid][k] = (uint32_t)(n - at); at = n; } while (0)
#else
#define SC3_HC_LAP(k) ((void)0)
#endif
static int sc3_hc_early_meet(struct sc3_ctx *c, uint32_t part, int rc) {
    if (rc) atomic_store_explicit(&c->qk_err, rc, memory_order_relaxed);
    (void)atomic_fetch_add_explicit(&c->qk_ready, 1u, memory_order_acq_rel);
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (atomic_load_explicit(&c->qk_ready, memory_order_acquire) < SC3_HC_NT * part)
        /* leave at once on an error: a thread that saw it one meeting point earlier does not come to this one */
        if (atomic_load_explicit(&c->qk_err, memory_order_relaxed)) break;
        else if (SC3_YIELD(), HAP_perf_get_qtimer_count() - t0 > 384000000ull) return -38;
    return atomic_load_explicit(&c->qk_err, memory_order_relaxed);
}
static int sc3_hc_early_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_hc_job *j = &c->hc_job;
    uint8_t *down = c->vtcm_base + tid * SC3_HC_VTCM_T, *up = c->vtcm_base + SC3_HC_NT * SC3_HC_VTCM_T + tid * SC3_HC_EARLY_UP_T;
#ifdef SC3_QK_PROF
    uint64_t at = sc3_pf_cycles();
#endif
    int rc = sc3_hc_early_down(j, r, down, up, tid);
#ifdef SC3_QK_PROF
    if (rc == 0) for (uint32_t k = 0; k < 3u; k++) { c->hc_pf[tid][k] = (uint32_t)(j->pf_at[tid][k] - at); at = j->pf_at[tid][k]; }
#endif
    SC3_HC_LAP(3);
#ifdef SC3_ONE
    sc3_one_ask(tid);
#endif
    rc = sc3_hc_early_meet(c, 1u, rc);
#ifdef SC3_QK_PROF
    at = sc3_pf_cycles();
#endif
    if (rc == 0) {
        rc = sc3_hc_early_up(j, r, up, tid); SC3_HC_LAP(4);
        rc = sc3_hc_early_meet(c, 2u, rc);
    }
    if (rc == 0) sc3_hc_early_sum(j, tid);
    else while (r->push_idx != r->pop_idx) if (gg_pop_timeout(r, 2000000ull) <= 0) return -41;
    return rc;
}
static int sc3_hc_early_run(struct sc3_ctx *c) {
    c->p3_job.job_kind = 46u;
    atomic_store_explicit(&c->qk_ready, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->qk_err, 0, memory_order_relaxed);
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    const int hvx = sc3_main_hvx_enter(c) == 0;
    int rc = hvx ? sc3_hc_early_share(c, c->ring, SC3_P3_NWORKERS) : sc3_hc_early_meet(c, 1u, -38);
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (atomic_load_explicit(&c->pool_done, memory_order_acquire) < SC3_P3_NWORKERS)
        if (HAP_perf_get_qtimer_count() - t0 > 384000000ull) { if (hvx) sc3_main_hvx_exit(c); return -38; }
    if (hvx) sc3_main_hvx_exit(c);
#ifdef SC3_QK_PROF
    for (uint32_t t = 0; t < SC3_HC_NT; t++) for (uint32_t k = 0; k < 5u; k++) c->pf[SC3_PF_COMBINE][1u + k] += c->hc_pf[t][k];
#endif
    const int bad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    return bad ? bad : rc;
}
