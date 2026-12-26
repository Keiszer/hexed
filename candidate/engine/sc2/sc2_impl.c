/* S-C2 engine PD (Phase-3 WP-B1/B2): N-layer Slice-C in-DSP graph over a
   persistent dspqueue session (S-C1 transport/session contract carried
   forward, hardened: session_init failure paths free every partially
   acquired resource -- review 2026-12-15-engine-sc1-r22 H1; stats
   counters are atomic_ullong read via atomic_load in session_stats --
   H2; resid_mode is validated (<=2) before every GEMV call and the
   caller contract is explicit zero-init -- H2; the FOLDDUMP diag path
   is committed-logged by the S-C2 host (SC2_DIAG=1) -- N1).
   Compute per OP_SUBMIT_TOKEN (n_layer from the arena header, gate 2):
     emb gather on-DSP -> per layer: RMSNorm-fold act-prep -> Q/K/V ->
     RoPE (host-table default; self-trig refused pos>8191) -> KV append
     into the bf16 KV arena (direct HVX stores of packed rows + targeted
     clean of the append range; block-table bitmap set) -> grouped
     single-pass online-softmax attention (GQA: K/V block DMA'd to VTCM
     once per kv-head group, HVX bf16-widen dot/PV) -> O/out + FFN with
     W6 residual folds -> final head into the pos&1 logits slot, argmax
     tracked in the GEMV epilogue (sampler v1 = argmax; temp/top-p later).
   KV layout: STAGED BARRIER (kv_layout_tag=SC2_KV_LAYOUT_STAGED). The
   production A/B/A' choice awaits the Stage-0 DMA sweep; this PD reads
   KV only through block-table plane offsets, so no layout is frozen.
   q8 KV: type code reserved, NO code path built (not enabled);
   q4 KV: not built. No tok/s or KV-rate claim is made by this PD.
   Fault: OP_FAULT_INJECT latches session-terminal; host teardown+reopen,
   never in-session retry. Bad packets answered, worker survives. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <HAP_farf.h>
#include <HAP_compute_res.h>
#include <HAP_mem.h>
#include <HAP_power.h>
#include <HAP_dcvs.h>
#include <HAP_perf.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_sem.h>
#include <qurt_error.h>
#include <qurt_thread.h>
#include <qurt_timer.h>
#include <remote.h>
#include <dspqueue.h>
#include "engine_iface.h"
#include "sc2_layout.h"
#include "gemv_kernels.h"
#include "elem_hvx.h"

/* The grouped-attention kernel (bf16 row load = 4 HVX vecs, P-order
 * permute quarters, 1/sqrt(128) scale literal in sc2_attention_grouped)
 * is scoped to HD=128 / GQA group=2. Both shipped shapes (synth2
 * defaults and the D2048 cal shape) satisfy this; any other shape
 * fails closed at build time instead of silently miscomputing. */
_Static_assert(SC2_HEAD_DIM == 128u, "sc2 attention kernel scoped to HEAD_DIM=128");
_Static_assert(SC2_GQA_GROUP == 2u, "sc2 attention kernel scoped to GQA_GROUP=2");

/* ---- A0 persistent GEMV pool (RAW_GEMV only, opt-in) ----
 * Reusable parked workers, created lazily on the first pooled packet
 * (packet callback thread, HVX lock still held by the dispatcher;
 * workers park on counting sems and touch no HVX/VTCM until dispatch)
 * and persistent thereafter. Dispatch is pull-model over the FIXED 8
 * segments: a worker claims segment s via fetch_add(pool_next) and
 * uses segment s scratch exactly as the sequential loop does, so the
 * blob/VTCM layout (nth=8) is unchanged. Lock form A only: the
 * dispatcher unlocks HVX before publishing a generation and relocks
 * after join; each worker locks HVX individually per segment (m2
 * form). Every wait is bounded; every exit path (stop / init_fail /
 * close) joins all created workers BEFORE any ringmem/sem/VTCM/ctx
 * memory is freed, and on join timeout frees nothing. */
#define SC2_POOL_MAX_THREADS 8u
#define SC2_POOL_PARK_SLICE_US 100000ull
#define SC2_POOL_GEN_DEADLINE_US 1000000ull
#define SC2_POOL_DONE_SLICE_US 50000ull
#define SC2_POOL_JOIN_DEADLINE_US 2000000ull
#define SC2_POOL_WORKER_DELAY_US 1500000u /* probe hang injection (worker0) */
#define SC2_POOL_WORKER_LONG_DELAY_US 4000000u /* terminal st31 >1s+2s probe */
#define SC2_POOL_LOCKFORM_A 0u
#define SC2_POOL_GEN_SHIFT 8u
#define SC2_POOL_GEN_MASK 0xFFFFFFu
#define SC2_POOL_ACTIVE_MASK(active_) \
    ((active_) >= SC2_POOL_MAX_THREADS ? 0xFFu : ((1u << (active_)) - 1u))
struct sc2_ctx;
struct sc2_pool_worker {
    struct sc2_ctx *c;
    uint32_t idx;
    dma_ring *ring;             /* this worker's ONLY ring (never shared) */
    struct gemv_params w;       /* this worker's ONLY gemv_params */
    uint64_t t0_tick, t1_tick, elapsed; /* qtimer; final BEFORE wdone release */
    uint64_t inner_ticks;
    uint32_t inner_waits, strips, pops;
    int bad;                    /* first nonzero segment code this gen */
};
struct sc2_pool_common {
    const uint8_t *blob;
    uint8_t *out;
    const float *resid;
    uint8_t *act_lo;            /* staged once by packet thread, read-only */
    uint32_t mode, R, K, rows_per, nth, resid_mode, active, probe_code;
    uint32_t a0_on, argmax_needed;
    float resid_scale;
    uint64_t scr_base, scr_bytes;
    /* VT-UP1D direct-VTCM UP (bit14): published before the gen
     * release-store, read after the worker gen acquire (same edge
     * as act_lo). direct_vtcm=0 = stock segmented oV + per-strip
     * DMA pop; 1 = contiguous VTCM slices at vtcm_base+direct_off. */
    uint32_t direct_vtcm;
    uint64_t direct_off;
    uint64_t gen;
};

struct sc2_ctx {
    dspqueue_t queue;
    int      use_callbacks;
    atomic_int killed;
    atomic_int exited;
    atomic_uint needs_release;
    uint32_t mode;
    uint32_t nth;
    uint8_t *arena;          /* HAP_mmap2 VA of the host arena */
    uint64_t arena_size;
    const struct sc2_arena_header *hdr;
    uint8_t *vtcm_base;
    uint32_t vtcm_size;
    uint32_t vtcm_rctx;
    uint32_t worker_tid32;
    void *ringmem;
    atomic_ullong packets_seen;
    atomic_ullong last_seq;
    uint32_t last_err;
    atomic_ullong bad_packets;       /* error answers (excl. fault-term/guard-probe) */
    atomic_ullong guard_refusals;    /* mode/shape/pos-limit guard answers */
    atomic_ullong fault_packets;     /* fault-terminal answers incl. the inject */
    atomic_ullong tokens_computed;
    atomic_ullong transport_tokens;
    atomic_ullong gemv_calls;
    atomic_ullong gemv_bad;
    uint32_t expected_seq;
    uint32_t fault_terminal;
    uint64_t peek_calls, peek_hits;
    /* A0 timing (packet thread only; reset per packet when armed). */
    uint32_t a0_on;
    uint64_t a0_ticks[SC2_A0_NTICKS];
    uint32_t a0_counts[SC2_A0_NCOUNTS];
    /* A0 pool (packet thread owns the cur/last fields; workers own their
     * sc2_pool_worker slots; atomics are the cross-thread contract:
     * dispatcher release-stores pool_gen after filling pool_common,
     * workers release-increment segdone/wdone after their plain
     * writes, dispatcher acquire-loads before reading them). */
    uint32_t pool_active_cur;
    uint32_t pool_probe_cur;
    uint32_t pool_summary_last;
    uint64_t pool_wall_last, pool_sum_last, pool_window_last, pool_sync_last;
    uint32_t pool_worker_max_last, pool_arrived_last;
    atomic_uint pool_gen, pool_next, pool_segdone, pool_wdone, pool_arrived;
    atomic_uint pool_abort, pool_failed, pool_exited_cnt;
    atomic_uint pool_lock_errors, pool_fault;
    uint32_t pool_gen_cur;
    uint32_t pool_created;
    uint32_t pool_join_cursor;  /* tids [0,cursor) already joined */
    uint32_t pool_joined;       /* abort+exit+join completed (idempotent) */
    uint32_t pool_destroyed;    /* sems destroyed + ringmem freed (once) */
    uint32_t pool_sems_init;
    uint32_t pool_last_timed_out;
    /* Pooled-graph per-token aggregates (packet thread only; reset per
     * packet; accumulated by the dispatcher on pooled SUBMIT tokens
     * only -- pool_graph_cur=1. RAW packets use pool_*_last as before). */
    uint32_t pool_graph_cur;
    uint64_t pool_agg_wall, pool_agg_sum, pool_agg_window, pool_agg_sync;
    uint32_t pool_agg_worker_max, pool_agg_arrived, pool_agg_pairs;
    uint32_t pool_agg_count, pool_agg_badseg, pool_agg_active;
    /* A0-residual test-build brackets (packet thread only; cumulative
     * for the session, timing-gated; see sc2_pool_stats resid_b) and
     * the gated success-FARF toggle (default ON at session init). */
    uint64_t pool_resid_b[5];
    /* A0-attribution aggregates (packet thread only; session-
     * cumulative like pool_resid_b, NO per-packet reset; arm deltas
     * via boundary snapshots). First 7 accrue only in the pooled-
     * graph join agg (timing-on, success path); fold_sub1_* accrue
     * on every timing-on graph fold. Timing-off delta must be 0.
     * fold_amax_* (stats v4) accrue beside fold_sub1_* on every
     * timing-on graph fold: scalar-amax-only ticks, cnt==sub1 cnt. */
    uint64_t pool_segin_min_sum, pool_segin_max_sum, pool_segin_sum;
    uint64_t pool_segin_straggler_cnt, pool_segwin_sum;
    uint64_t pool_sync_head_sum, pool_sync_tail_sum;
    uint64_t pool_fold_sub1_ticks, pool_fold_sub1_cnt;
    uint64_t pool_fold_amax_ticks, pool_fold_amax_cnt;
    /* A0-vtresid pricing aggregates (stats v5; packet thread only;
     * session-cumulative like pool_resid_b, timing-gated via A0_T0:
     * timing-off reads no qtimer and accrues nothing; arm deltas via
     * boundary snapshots). vt_drain_fence/init bracket the capture
     * drain fence/ring-init with shared endpoints; vt_cons_fence
     * brackets the consumer fence interval on BOTH arms (stock =
     * empty dummy baseline); vt_swiglu brackets elem_swiglu on both
     * arms; vt_off brackets vt_interm_off internally over every call
     * (defense + consumer + SUBMIT geometry). Pricing fields only --
     * never a0_ticks buckets (derived RESIDUAL identity unchanged). */
    uint64_t pool_vt_drain_fence_ticks, pool_vt_drain_fence_cnt;
    uint64_t pool_vt_drain_init_ticks, pool_vt_drain_init_cnt;
    uint64_t pool_vt_cons_fence_ticks, pool_vt_cons_fence_cnt;
    uint64_t pool_vt_swiglu_ticks, pool_vt_swiglu_cnt;
    uint64_t pool_vt_off_ticks, pool_vt_off_cnt;
#if defined(SC2_A0_PRIV_BENCH)
    /* A0-PRIV-R1 bench latch (packet-thread plain words, like a0_on;
     * set only at session-init/reset/boundary-setter) plus the
     * persistent drain-unconfirmed pair. fail_rc is the relaxed
     * payload published BEFORE the release store to unconfirmed;
     * readers acquire-load unconfirmed first, then read fail_rc.
     * Neither is ever cleared in a session lifetime. */
    uint32_t priv_on, priv_off, priv_bytes;
    atomic_int priv_drain_fail_rc;
    atomic_uint priv_drain_unconfirmed;
    uint64_t priv_drain_ticks, priv_drain_pops;
    uint64_t priv_drain_fence_ticks, priv_drain_fence_cnt;
    uint64_t priv_drain_init_ticks, priv_drain_init_cnt;
#endif
    uint32_t pool_farf_success_on;
    uint32_t pool_prio;
    uint32_t pool_injected_mask;
    uint32_t pool_worker_tid[SC2_POOL_MAX_THREADS];
    int32_t pool_create_rc[SC2_POOL_MAX_THREADS];
    int32_t pool_join_rc[SC2_POOL_MAX_THREADS];
    int32_t pool_join_st[SC2_POOL_MAX_THREADS];
    qurt_sem_t pool_go[SC2_POOL_MAX_THREADS];
    qurt_sem_t pool_done_sem;
    qurt_sem_t pool_exit_sem;
    qurt_thread_t pool_tids[SC2_POOL_MAX_THREADS];
    void *pool_ringmem;         /* 8 per-worker rings, carved once */
    atomic_int pool_seg_bad[SC2_POOL_MAX_THREADS];
    float pool_seg_amax_val[SC2_POOL_MAX_THREADS];
    uint32_t pool_seg_amax_idx[SC2_POOL_MAX_THREADS];
    uint32_t pool_seg_have[SC2_POOL_MAX_THREADS];
    /* Per-segment kernel-only intervals (worker-written before segdone
     * release; reset by dispatcher before publish; read only on success
     * or after join -- never on timeout/abort). */
    atomic_uint pool_seg_ran_mask;
    uint32_t pool_seg_worker[SC2_POOL_MAX_THREADS];
    uint64_t pool_seg_k0[SC2_POOL_MAX_THREADS];
    uint64_t pool_seg_k1[SC2_POOL_MAX_THREADS];
    uint64_t pool_seg_inner_ticks[SC2_POOL_MAX_THREADS];
    uint32_t pool_seg_inner_waits[SC2_POOL_MAX_THREADS];
    struct sc2_pool_common pool_common;
    struct sc2_pool_worker pool_workers[SC2_POOL_MAX_THREADS];
    uint8_t pool_stk[SC2_POOL_MAX_THREADS][32768] __attribute__((aligned(8)));
};

static int sc2_vtcm_release_cb(unsigned int rctx, void *state) {
    (void)rctx;
    struct sc2_ctx *c = (struct sc2_ctx *)state;
    if (c) atomic_store(&c->needs_release, 1);
    return 0;
}

/* A0 timing helpers: when a0_on==0 (default) each bracket is a single
 * predictable branch with NO qtimer read -- the off arm. When armed,
 * brackets bracket with HAP qtimer reads on the packet thread. */
static inline uint64_t a0_now(void) { return HAP_perf_get_qtimer_count(); }
#define A0_T0(c_) (((c_) && (c_)->a0_on) ? a0_now() : 0)
#define A0_ADD(c_, idx_, t0_) do { if ((c_) && (c_)->a0_on) (c_)->a0_ticks[(idx_)] += a0_now() - (t0_); } while (0)
#define A0_CNT(c_, idx_) do { if ((c_) && (c_)->a0_on) (c_)->a0_counts[(idx_)]++; } while (0)

static void cache_flush_invalidate_all_ctx(struct sc2_ctx *c) {
    if (c && c->a0_on) {
        uint64_t t0 = a0_now();
        qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
        c->a0_ticks[SC2_A0_FLUSH_FULL] += a0_now() - t0;
        c->a0_counts[SC2_A0_CNT_FLUSH_FULL]++;
    } else {
        qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    }
}
static void cache_flush_invalidate_all(void) {
    cache_flush_invalidate_all_ctx(NULL);
}

/* Expected synthetic shape per descriptor kind (validation mirror of
 * sc2_layout.h dims; the host builds descriptors to match). The head
 * descriptor index is n_layer*7 (variable), handled by sc2_expect_shape. */
static const struct { uint32_t R, K; } sc2_expect_kind[SC2_DK_NKIND] = {
    { SC2_DQ, SC2_D_MODEL }, { SC2_DKV, SC2_D_MODEL }, { SC2_DKV, SC2_D_MODEL },
    { SC2_D_MODEL, SC2_DQ },
    { SC2_FFN_DIM, SC2_D_MODEL }, { SC2_FFN_DIM, SC2_D_MODEL },
    { SC2_D_MODEL, SC2_FFN_DIM },
};
static void sc2_expect_shape(uint32_t desc_idx, uint32_t n_layer,
                             uint32_t *R, uint32_t *K)
{
    if (desc_idx == n_layer * SC2_DK_NKIND) { *R = SC2_VOCAB; *K = SC2_D_MODEL; }
    else { uint32_t k = desc_idx % SC2_DK_NKIND; *R = sc2_expect_kind[k].R; *K = sc2_expect_kind[k].K; }
}
/* Total VTCM need for the graph (init guard): worst GEMV need over the
 * session's ACTUAL descriptor shapes (from the arena header, validated
 * against sc2_expect_shape at stage 46 before this runs) + attention/
 * DMA scratch. Mirrors the eng_gemv_run need formula; the guard
 * refuses oversize configs loudly. The per-GEMV guard in eng_gemv_run
 * remains the authoritative backstop. */
static uint64_t sc2_vtcm_need(uint32_t mode,
                              const struct sc2_arena_header *hdr)
{
    uint64_t worst = 0;
    if (!hdr || hdr->n_desc == 0 || hdr->n_desc > SC2_N_DESC_MAX)
        return UINT64_MAX; /* fail closed: need exceeds any VTCM */
    for (uint32_t i = 0; i < hdr->n_desc; i++) {
        uint32_t R = hdr->desc[i].R, K = hdr->desc[i].K;
        uint32_t rows_per = R / SC2_NTH;
        uint64_t nb = K / 256;
        uint64_t ppb = gemv_kernels_ppb_for(mode);
        uint64_t wb = gemv_kernels_wbuf_bytes_for(mode, nb, rows_per, ppb, 0, 0);
        uint64_t sb = gemv_kernels_sbuf_bytes_for(mode, nb, rows_per, ppb, 0, 0);
        uint64_t act_off = (SC2_NTH * (wb + sb) + 127ull) & ~127ull;
        uint64_t act_bytes = gemv_kernels_tiled_act_bytes(mode, K);
        uint64_t scr_base = (act_off + act_bytes + 127ull) & ~127ull;
        uint64_t scr_bytes = (1024ull + 4ull*rows_per + 127ull) & ~127ull;
        uint64_t need = scr_base + (uint64_t)SC2_NTH*scr_bytes + 4096ull;
        if (need > worst) worst = need;
    }
    /* attention VTCM scratch (block DMA bufs + acc/qP) + E6 bounce slots
     * are temporally disjoint from GEMV buffers but reserve the max. */
    uint64_t attn = 96ull*1024;
    uint64_t dma = 2ull*128*1024; /* depth-2 minimum E6 slots kept live */
    uint64_t base = worst > attn ? worst : attn;
    if (base < dma) base = dma;
    return base;
}

/* ---------------- factored GEMV caller (WP-A2) ---------------- */
struct eng_gemv_cfg {
    uint32_t mode, R, K;
    const uint8_t *blob;      /* DDR tiled blob (nth segments) */
    uint8_t *out;             /* DDR destination [R] */
    const float *resid;       /* DDR residual base (this strip's rows added) */
    uint32_t resid_mode;      /* 0 none, 1 add, 2 resid+scale*vacc */
    float resid_scale;
    uint32_t *argmax_out;     /* optional: track argmax over out in VTCM */
    float *out_vtcm;          /* VT-UP1D: NULL = stock DDR oV path;
                               * non-NULL = contiguous VTCM slices
                               * out_vtcm + strip*rows_per (UP only) */
    uint32_t defer_out;       /* DEFER-UP1: 1 = defer per-strip output
                               * pushes to a same-ring batch at GEMV
                               * end (seq UP only; mutually exclusive
                               * with out_vtcm, refused under pooled) */
};

static uint64_t eng_act_off(struct sc2_ctx *c, uint32_t mode, uint32_t K,
                            uint32_t rows_per)
{
    const uint64_t nb = K / 256;
    const uint64_t ppb = gemv_kernels_ppb_for(mode);
    const uint64_t wb = gemv_kernels_wbuf_bytes_for(mode, nb, rows_per, ppb, 0, 0);
    const uint64_t sb = gemv_kernels_sbuf_bytes_for(mode, nb, rows_per, ppb, 0, 0);
    return (c->nth * (wb + sb) + 127ull) & ~127ull;
}

/* VT-UP1D placement (defined after sc2_gemv_need_for below; the
 * formula helpers it reads are literally unchanged). */
static uint64_t vt_interm_off(struct sc2_ctx *c);

/* ---------------- A0 pool: join helpers, worker, dispatcher ----------------
 * Bounded-wait discipline (no indefinite wait anywhere in the pool):
 * worker park = qurt_sem_down_timed(100ms slice) loop; dispatcher gen
 * wait = 50ms done-sem slices to a 1s deadline (< host 2s RD timeout);
 * join/exit waits = 2s deadline. The pre-existing unbounded in-kernel
 * dmpoll waits are NOT fixed here (kernel bodies out of scope); a hang
 * there strands that worker and the deadline+fault latch contain it
 * (stop then takes the no-free path). */
void sc2_pool_worker_fn(void *arg);
static int pool_wait_exited(struct sc2_ctx *c, uint32_t want, uint64_t deadline_us)
{
    uint64_t t0 = qurt_timer_get_ticks();
    while (atomic_load_explicit(&c->pool_exited_cnt, memory_order_acquire) < want) {
        uint64_t used_us = QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - t0);
        if (used_us > deadline_us) return -1;
        uint64_t rem = deadline_us - used_us;
        uint64_t slice = rem < 50000ull ? rem : 50000ull;
        if (slice < 100ull) slice = 100ull; /* QURT_TIMER_MIN_DURATION */
        (void)qurt_sem_down_timed(&c->pool_exit_sem, slice);
    }
    return 0;
}
static int pool_join_rc_accepted(int rc)
{
    return rc == QURT_EOK || rc == QURT_ENOTHREAD;
}
/* Join tids [cursor, created) exactly once each (two joiners on one tid
 * is an SDK exception). Caller has already waited exited==created, so
 * join returns immediately (QURT_EOK, or QURT_ENOTHREAD if the thread
 * already exited -- both accepted; exit status unused). Records rc/st
 * per worker for host-visible probe stats. */
static int pool_join_created(struct sc2_ctx *c)
{
    int rc_all = 0;
    for (uint32_t i = c->pool_join_cursor; i < c->pool_created; i++) {
        int st = 0;
        int rc = qurt_thread_join(c->pool_tids[i], &st);
        c->pool_join_rc[i] = rc;
        c->pool_join_st[i] = st;
        FARF(ALWAYS, "sc2-pool: join i=%u tid=%u rc=%d st=%d", i,
             (unsigned)c->pool_tids[i], rc, st);
        if (!pool_join_rc_accepted(rc)) rc_all = -1;
        c->pool_join_cursor = i + 1;
    }
    for (uint32_t i = 0; i < c->pool_created; i++)
        if (!pool_join_rc_accepted(c->pool_join_rc[i])) rc_all = -1;
    return rc_all;
}
/* Split teardown (review R3):
 *   pool_abort_mark: safe anytime (atomic flag only, no ctx array reads).
 *   pool_abort_join: only when the packet thread is confirmed exited (or
 *     was never started): abort+wake created workers, bounded exited
 *     wait, join exactly once; returns 0 only when no worker can touch
 *     ctx memory afterwards. Never frees anything.
 *   pool_destroy: only after pool_joined==1 AND caller has confirmed the
 *     packet thread exited; idempotently destroys sems + frees ringmem.
 * On any timeout/join failure NO sems/ringmem/ctx/queue/VTCM/arena are
 * freed; the process-exit + fresh-process recovery path is the remedy. */
static void pool_abort_mark(struct sc2_ctx *c)
{
    if (c) atomic_store_explicit(&c->pool_abort, 1, memory_order_release);
}
static int pool_abort_join(struct sc2_ctx *c)
{
    if (!c) return 0;
    if (c->pool_joined) return 0;
    if (!c->pool_sems_init) { c->pool_joined = 1; return 0; }
    atomic_store_explicit(&c->pool_abort, 1, memory_order_release);
    for (uint32_t i = 0; i < c->pool_created; i++)
        (void)qurt_sem_up(&c->pool_go[i]);
    if (pool_wait_exited(c, c->pool_created, SC2_POOL_JOIN_DEADLINE_US) != 0) {
        FARF(ERROR, "sc2-pool: abort_join TIMEOUT created=%u exited=%u (NOT freeing anything)",
             c->pool_created,
             (unsigned)atomic_load_explicit(&c->pool_exited_cnt, memory_order_acquire));
        return -1;
    }
    if (pool_join_created(c) != 0) {
        FARF(ERROR, "sc2-pool: abort_join join rc failure (NOT freeing)");
        return -1;
    }
    c->pool_joined = 1;
    FARF(ALWAYS, "sc2-pool: abort_join ok created=%u joined_cursor=%u",
         c->pool_created, c->pool_join_cursor);
    return 0;
}
static int pool_destroy(struct sc2_ctx *c)
{
    if (!c) return 0;
    if (c->pool_destroyed) return 0;
    if (!c->pool_joined) {
        FARF(ERROR, "sc2-pool: destroy REFUSED (workers not joined)");
        return -1;
    }
    if (c->pool_sems_init) {
        for (uint32_t i = 0; i < SC2_POOL_MAX_THREADS; i++)
            qurt_sem_destroy(&c->pool_go[i]);
        qurt_sem_destroy(&c->pool_done_sem);
        qurt_sem_destroy(&c->pool_exit_sem);
        c->pool_sems_init = 0;
    }
    if (c->pool_ringmem) { free(c->pool_ringmem); c->pool_ringmem = NULL; }
    c->pool_destroyed = 1;
    return 0;
}
static void pool_fill_stats(struct sc2_ctx *c, struct sc2_pool_stats *st)
{
    memset(st, 0, sizeof(*st));
    st->magic = SC2_POOL_STATS_MAGIC;
    st->version = SC2_POOL_STATS_VERSION;
    st->size = (uint32_t)sizeof(*st);
    st->use_callbacks = (uint32_t)c->use_callbacks;
    st->created = c->pool_created;
    st->prio = c->pool_prio;
    st->join_cursor = c->pool_join_cursor;
    st->exited_cnt = atomic_load_explicit(&c->pool_exited_cnt, memory_order_acquire);
    st->lock_errors = atomic_load_explicit(&c->pool_lock_errors, memory_order_acquire);
    st->fault = atomic_load_explicit(&c->pool_fault, memory_order_acquire);
    st->last_timed_out = c->pool_last_timed_out;
    st->join_ok = (c->pool_joined && c->pool_join_cursor == c->pool_created &&
                   st->exited_cnt >= c->pool_created) ? 1u : 0u;
    for (uint32_t i = 0; i < SC2_POOL_STATS_MAX_THREADS; i++) {
        st->create_rc[i] = c->pool_create_rc[i];
        st->join_rc[i] = c->pool_join_rc[i];
        st->join_st[i] = c->pool_join_st[i];
        st->worker_tid[i] = c->pool_worker_tid[i];
    }
    for (uint32_t i = 0; i < c->pool_created; i++) {
        int rc = c->pool_join_rc[i];
        if (!pool_join_rc_accepted(rc) || c->pool_join_cursor < c->pool_created)
            st->join_ok = 0;
    }
    for (uint32_t i = 0; i < 5; i++) st->resid_b[i] = c->pool_resid_b[i];
    st->seginner_min_sum = c->pool_segin_min_sum;
    st->seginner_max_sum = c->pool_segin_max_sum;
    st->seginner_sum = c->pool_segin_sum;
    st->seginner_straggler_cnt = c->pool_segin_straggler_cnt;
    st->segkernel_window_sum = c->pool_segwin_sum;
    st->sync_head_sum = c->pool_sync_head_sum;
    st->sync_tail_sum = c->pool_sync_tail_sum;
    st->fold_sub1_ticks = c->pool_fold_sub1_ticks;
    st->fold_sub1_cnt = c->pool_fold_sub1_cnt;
    st->fold_amax_ticks = c->pool_fold_amax_ticks;
    st->fold_amax_cnt = c->pool_fold_amax_cnt;
    st->vt_drain_fence_ticks = c->pool_vt_drain_fence_ticks;
    st->vt_drain_fence_cnt = c->pool_vt_drain_fence_cnt;
    st->vt_drain_init_ticks = c->pool_vt_drain_init_ticks;
    st->vt_drain_init_cnt = c->pool_vt_drain_init_cnt;
    st->vt_cons_fence_ticks = c->pool_vt_cons_fence_ticks;
    st->vt_cons_fence_cnt = c->pool_vt_cons_fence_cnt;
    st->vt_swiglu_ticks = c->pool_vt_swiglu_ticks;
    st->vt_swiglu_cnt = c->pool_vt_swiglu_cnt;
    st->vt_off_ticks = c->pool_vt_off_ticks;
    st->vt_off_cnt = c->pool_vt_off_cnt;
#if defined(SC2_A0_PRIV_BENCH)
    st->priv_on = c->priv_on;
    st->priv_drain_unconfirmed =
        (uint32_t)atomic_load_explicit(&c->priv_drain_unconfirmed,
                                       memory_order_acquire);
    st->priv_drain_fail_rc = atomic_load_explicit(&c->priv_drain_fail_rc,
                                                  memory_order_acquire);
    st->priv_off = (uint64_t)c->priv_off;
    st->priv_bytes = (uint64_t)c->priv_bytes;
    st->priv_drain_ticks = c->priv_drain_ticks;
    st->priv_drain_pops = c->priv_drain_pops;
    st->priv_drain_fence_ticks = c->priv_drain_fence_ticks;
    st->priv_drain_fence_cnt = c->priv_drain_fence_cnt;
    st->priv_drain_init_ticks = c->priv_drain_init_ticks;
    st->priv_drain_init_cnt = c->priv_drain_init_cnt;
#endif
    st->farf_success_on = c->pool_farf_success_on;
    st->gen = c->pool_gen_cur;
    st->wall = c->pool_wall_last;
    st->worker_sum = c->pool_sum_last;
    st->worker_window = c->pool_window_last;
    st->worker_sync = c->pool_sync_last;
    st->worker_max = c->pool_worker_max_last;
    st->arrived = c->pool_arrived_last;
    if (!c->pool_last_timed_out && !c->pool_destroyed) {
        st->seg_ran_mask = atomic_load_explicit(&c->pool_seg_ran_mask, memory_order_acquire);
        uint64_t sum = 0, inner = 0, kmin = ~(uint64_t)0, kmax = 0;
        for (uint32_t s = 0; s < SC2_POOL_STATS_MAX_SEGS; s++) {
            st->seg_worker[s] = c->pool_seg_worker[s];
            st->seg_k0[s] = c->pool_seg_k0[s];
            st->seg_k1[s] = c->pool_seg_k1[s];
            st->seg_inner_ticks[s] = c->pool_seg_inner_ticks[s];
            st->seg_inner_waits[s] = c->pool_seg_inner_waits[s];
            if ((st->seg_ran_mask >> s) & 1u) {
                uint64_t d = st->seg_k1[s] >= st->seg_k0[s] ?
                             st->seg_k1[s] - st->seg_k0[s] : 0;
                sum += d; inner += st->seg_inner_ticks[s];
                if (st->seg_k0[s] < kmin) kmin = st->seg_k0[s];
                if (st->seg_k1[s] > kmax) kmax = st->seg_k1[s];
            }
        }
        for (uint32_t a = 0; a < SC2_POOL_STATS_MAX_SEGS; a++) {
            if (!((st->seg_ran_mask >> a) & 1u)) continue;
            for (uint32_t b = a + 1; b < SC2_POOL_STATS_MAX_SEGS; b++) {
                if (!((st->seg_ran_mask >> b) & 1u)) continue;
                if (st->seg_worker[a] == st->seg_worker[b]) continue;
                uint64_t lo = st->seg_k0[a] > st->seg_k0[b] ? st->seg_k0[a] : st->seg_k0[b];
                uint64_t hi = st->seg_k1[a] < st->seg_k1[b] ? st->seg_k1[a] : st->seg_k1[b];
                if (lo < hi) st->overlap_pairs++;
            }
        }
        st->kernel_sum = sum;
        st->kernel_window = (kmax > kmin) ? kmax - kmin : 0;
        st->kernel_inner_sum = inner;
    }
}
static int pool_write_stats_to_arena(struct sc2_ctx *c)
{
    if (!c || !c->hdr || !c->arena) return -1;
    if ((uint64_t)c->hdr->raw_out_off + sizeof(struct sc2_pool_stats) > c->arena_size)
        return -1;
    struct sc2_pool_stats st;
    pool_fill_stats(c, &st);
    memcpy(c->arena + c->hdr->raw_out_off, &st, sizeof(st));
    return 0;
}
/* Lazy persistent creation (packet thread). Spawns ALL 8 workers
 * (parked) on first use so `active` is a per-packet participant count.
 * Probe-only partial-create injection: pool_probe_cur in 1..8 fails
 * creation at worker index code-1. On any create failure: abort+wake+
 * bounded-wait+JOIN the already-created workers (never m2's
 * break-and-release), latch pool_failed, return -22. Sequential
 * packets are unaffected (pool_failed only refuses pooled dispatch).
 * Explicit pool_abort/killed guards at entry and each creation step.
 * NOTE: workers are created while the dispatcher still holds the HVX
 * lock (RAW caller); they park on sems touching no HVX/VTCM until the
 * form-A unlock+publish below, so this cannot deadlock. */
static int pool_ensure_created(struct sc2_ctx *c)
{
    if (c->pool_created >= SC2_POOL_MAX_THREADS) return 0;
    if (atomic_load_explicit(&c->pool_failed, memory_order_acquire) ||
        atomic_load_explicit(&c->pool_abort, memory_order_acquire) ||
        atomic_load_explicit(&c->killed, memory_order_acquire)) return -22;
    if (!c->pool_ringmem) {
        size_t rsz = gg_ring_sizeof(256);
        c->pool_ringmem = memalign(128, (size_t)SC2_POOL_MAX_THREADS * rsz);
        if (!c->pool_ringmem) {
            atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
            FARF(ERROR, "sc2-pool: ringmem alloc failed");
            return -22;
        }
        for (uint32_t i = 0; i < SC2_POOL_MAX_THREADS; i++)
            (void)gg_ring_init((uint8_t *)c->pool_ringmem + (size_t)i * rsz, 256);
    }
    if (!c->pool_sems_init) {
        for (uint32_t i = 0; i < SC2_POOL_MAX_THREADS; i++)
            qurt_sem_init_val(&c->pool_go[i], 0);
        qurt_sem_init_val(&c->pool_done_sem, 0);
        qurt_sem_init_val(&c->pool_exit_sem, 0);
        c->pool_sems_init = 1;
    }
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1; if (prio > 254) prio = 254;
    c->pool_prio = (uint32_t)prio;
    for (uint32_t i = c->pool_created; i < SC2_POOL_MAX_THREADS; i++) {
        if (atomic_load_explicit(&c->pool_abort, memory_order_acquire) ||
            atomic_load_explicit(&c->killed, memory_order_acquire)) {
            atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
            c->pool_create_rc[i] = -2; /* aborted before create */
            FARF(ERROR, "sc2-pool: create aborted before i=%u", i);
            return -22;
        }
        int injected = (c->pool_probe_cur >= 1 &&
                        c->pool_probe_cur <= SC2_POOL_MAX_THREADS &&
                        (c->pool_probe_cur - 1) == i);
        int rc = -1;
        if (!injected) {
            struct sc2_pool_worker *pw = &c->pool_workers[i];
            pw->c = c; pw->idx = i;
            pw->ring = gg_ring_init((uint8_t *)c->pool_ringmem +
                (size_t)i * gg_ring_sizeof(256), 256);
            qurt_thread_attr_t ta;
            char nm[16];
            qurt_thread_attr_init(&ta);
            qurt_thread_attr_set_stack_addr(&ta, c->pool_stk[i]);
            qurt_thread_attr_set_stack_size(&ta, sizeof(c->pool_stk[i]));
            qurt_thread_attr_set_priority(&ta, (unsigned short)prio);
            snprintf(nm, sizeof(nm), "sc2-pool%u", (unsigned)i);
            qurt_thread_attr_set_name(&ta, nm);
            qurt_thread_attr_set_detachstate(&ta, QURT_THREAD_ATTR_CREATE_JOINABLE);
            c->pool_tids[i] = 0;
            rc = qurt_thread_create(&c->pool_tids[i], &ta, sc2_pool_worker_fn, pw);
            c->pool_worker_tid[i] = (uint32_t)c->pool_tids[i];
        } else {
            c->pool_injected_mask |= (1u << i);
        }
        c->pool_create_rc[i] = rc;
        FARF(ALWAYS, "sc2-pool: create i=%u rc=%d injected=%d prio=%d tid=%u",
             i, rc, injected, prio,
             rc == 0 ? (unsigned)c->pool_tids[i] : 0u);
        if (injected || rc != 0) {
            atomic_store_explicit(&c->pool_abort, 1, memory_order_release);
            for (uint32_t j = 0; j < c->pool_created; j++)
                (void)qurt_sem_up(&c->pool_go[j]);
            if (pool_wait_exited(c, c->pool_created, SC2_POOL_JOIN_DEADLINE_US) != 0) {
                FARF(ERROR, "sc2-pool: create-failure cleanup TIMEOUT created=%u exited=%u (workers may live; stop_join will retry, nothing freed)",
                     c->pool_created,
                     (unsigned)atomic_load_explicit(&c->pool_exited_cnt, memory_order_acquire));
            } else if (pool_join_created(c) == 0) {
                c->pool_joined = 1;
            }
            atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
            FARF(ERROR, "sc2-pool: PARTIAL CREATE handled created=%u joined_cursor=%u failed=1 (pooled refused, sequential unaffected)",
                 c->pool_created, c->pool_join_cursor);
            return -22;
        }
        c->pool_created++;
    }
    return 0;
}
static uint32_t pool_pack_summary(struct sc2_ctx *c, uint32_t active, uint32_t badseg_mask)
{
    return (active & 0xFu) | ((c->pool_created & 0xFu) << 8) |
           ((badseg_mask & 0xFFu) << 16) | (SC2_POOL_LOCKFORM_A << 24);
}

/* Worker. Parks on its own counting sem (bounded timed slices, never an
 * unbounded down, never a spin). Generation publication is a single
 * atomic word: high bits = 24-bit generation, low 8 bits = participant
 * active mask. Only workers whose bit is set in the acquired word ever
 * read pool_common; nonparticipants (including stale timed-out wakes of
 * workers idle in the previous generation) just advance their observed
 * word, so there is no plain race with the dispatcher rewriting common
 * for the next generation. Lock/unlock rc are checked: a lock failure
 * skips the kernel (never runs unlocked) and records seg_bad=-22; an
 * unlock failure latches pool_fault/pool_failed and abandons further
 * kernels. Per-segment kernel-only intervals (excluding HVX lock waits
 * and output DMA waits) are stored alongside each segment's remaining
 * inner dmpoll-wait ticks for host-visible overlap evidence. */
void sc2_pool_worker_fn(void *arg)
{
    struct sc2_pool_worker *pw = (struct sc2_pool_worker *)arg;
    struct sc2_ctx *c = pw->c;
    uint32_t my_word = 0;
    FARF(ALWAYS, "sc2-pool: worker %u up tid=%u prio=%u ring=%p", pw->idx,
         (unsigned)qurt_thread_get_id(),
         qurt_thread_get_priority(qurt_thread_get_id()), (void *)pw->ring);
    for (;;) {
        if (atomic_load_explicit(&c->pool_abort, memory_order_acquire) ||
            atomic_load_explicit(&c->killed, memory_order_acquire))
            break;
        (void)qurt_sem_down_timed(&c->pool_go[pw->idx], SC2_POOL_PARK_SLICE_US);
        if (atomic_load_explicit(&c->pool_abort, memory_order_acquire) ||
            atomic_load_explicit(&c->killed, memory_order_acquire))
            break;
        uint32_t word = atomic_load_explicit(&c->pool_gen, memory_order_acquire);
        if (word == my_word) continue; /* slice timeout / spurious wake */
        my_word = word;
        uint32_t gen = word >> SC2_POOL_GEN_SHIFT;
        uint32_t mask = word & 0xFFu;
        if (!(mask & (1u << pw->idx))) continue; /* nonparticipant: no common read */
        struct sc2_pool_common cm = c->pool_common; /* immutable until this gen wdone */
        (void)gen;
        pw->t0_tick = 0; pw->t1_tick = 0; pw->elapsed = 0;
        pw->inner_ticks = 0; pw->inner_waits = 0; pw->strips = 0; pw->pops = 0;
        pw->bad = 0;
        pw->w.t0_tick = 0; /* per-worker argmax partials live in segment slots */
        int started = 0;
        int abandon = (atomic_load_explicit(&c->pool_failed, memory_order_acquire) ||
                       atomic_load_explicit(&c->needs_release, memory_order_acquire)) ? 1 : 0;
        for (;;) {
            if (atomic_load_explicit(&c->pool_abort, memory_order_acquire))
                break;
            uint32_t s = atomic_fetch_add_explicit(&c->pool_next, 1, memory_order_acq_rel);
            if (s >= cm.nth) break;
            if (abandon || atomic_load_explicit(&c->pool_failed, memory_order_acquire) ||
                atomic_load_explicit(&c->needs_release, memory_order_acquire)) {
                atomic_store_explicit(&c->pool_seg_bad[s], -24, memory_order_release);
                atomic_fetch_add_explicit(&c->pool_segdone, 1, memory_order_acq_rel);
                (void)qurt_sem_up(&c->pool_done_sem);
                continue;
            }
            int delay_probe = 0;
            if (pw->idx == 0 && !started) {
                if (cm.probe_code == SC2_A0_POOL_PROBE_WORKER_DELAY) delay_probe = 1;
                if (cm.probe_code == SC2_A0_POOL_PROBE_WORKER_DELAY_LONG) delay_probe = 2;
            }
            if (delay_probe) {
                qurt_sleep(delay_probe == 2 ? SC2_POOL_WORKER_LONG_DELAY_US
                                            : SC2_POOL_WORKER_DELAY_US);
                if (atomic_load_explicit(&c->pool_failed, memory_order_acquire) ||
                    atomic_load_explicit(&c->pool_abort, memory_order_acquire) ||
                    atomic_load_explicit(&c->killed, memory_order_acquire)) {
                    atomic_store_explicit(&c->pool_seg_bad[s], -24, memory_order_release);
                    atomic_fetch_add_explicit(&c->pool_segdone, 1, memory_order_acq_rel);
                    (void)qurt_sem_up(&c->pool_done_sem);
                    abandon = 1;
                    continue;
                }
            }
            struct gemv_params *w = &pw->w;
            if (!started) {
                memset(w, 0, sizeof(*w));
                w->vtcm = c->vtcm_base; w->ddr = (uint8_t *)cm.blob;
                w->R = cm.R; w->K = cm.K; w->mode = cm.mode; w->nth = cm.nth;
                w->reps = 1; w->cfg = 0; w->a0_timing_on = cm.a0_on;
            }
            w->rows0 = s * cm.rows_per; w->rows1 = (s + 1) * cm.rows_per;
            w->tidx = s; w->bad = 0;
            w->a0_inner_dma_wait_ticks = 0; w->a0_inner_dma_waits = 0;
            w->resid = cm.resid ? (cm.resid + s * cm.rows_per) : NULL;
            w->resid_mode = cm.resid_mode;
            w->resid_scale = cm.resid_scale;
            uint8_t *myW = c->vtcm_base + (uint64_t)s *
                gemv_kernels_wbuf_bytes_for(cm.mode, cm.K / 256, cm.rows_per,
                                            gemv_kernels_ppb_for(cm.mode), 0, 0);
            uint8_t *scr = c->vtcm_base + cm.scr_base + (uint64_t)s * cm.scr_bytes;
            uint8_t *vtmp = scr + 256;
            float *oV;
            if (cm.direct_vtcm) {
                uint32_t slice = s;
#if defined(SC2_A0_VTOUT_NEGCTRL) && SC2_A0_VTOUT_NEGCTRL == 3
                slice = (s + 1u) % cm.nth; /* disposable NC-VT3 rotate */
#endif
                oV = (float *)(c->vtcm_base + cm.direct_off) +
                     (uint32_t)slice * cm.rows_per;
            } else {
                oV = (float *)(scr + 1024);
            }
            int lock_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
            if (lock_rc != 0) {
                atomic_fetch_add_explicit(&c->pool_lock_errors, 1, memory_order_acq_rel);
                atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
                atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
                FARF(ERROR, "sc2-pool: worker %u HVX lock rc=%d seg=%u (kernel skipped, bad=-22)",
                     pw->idx, lock_rc, s);
                atomic_store_explicit(&c->pool_seg_bad[s], -22, memory_order_release);
                if (pw->bad == 0) pw->bad = -22;
                abandon = 1;
                atomic_fetch_add_explicit(&c->pool_segdone, 1, memory_order_acq_rel);
                (void)qurt_sem_up(&c->pool_done_sem);
                continue; /* no kernel, no unlock on failed lock */
            }
            if (!started) {
                pw->t0_tick = a0_now(); w->t0_tick = pw->t0_tick;
                atomic_fetch_add_explicit(&c->pool_arrived, 1, memory_order_acq_rel);
                started = 1;
            }
            uint64_t k0 = cm.a0_on ? a0_now() : 0;
            int tb = gemv_kernels_run_tiled(w, pw->ring, myW, cm.act_lo, oV, vtmp, cm.rows_per);
            uint64_t k1 = cm.a0_on ? a0_now() : 0;
            if (cm.a0_on) {
                c->pool_seg_k0[s] = k0;
                c->pool_seg_k1[s] = k1;
                c->pool_seg_worker[s] = pw->idx;
                c->pool_seg_inner_ticks[s] = w->a0_inner_dma_wait_ticks;
                c->pool_seg_inner_waits[s] = w->a0_inner_dma_waits;
                atomic_fetch_or_explicit(&c->pool_seg_ran_mask, 1u << s,
                                         memory_order_acq_rel);
            }
            pw->strips++;
            pw->inner_ticks += w->a0_inner_dma_wait_ticks;
            pw->inner_waits += w->a0_inner_dma_waits;
            int code = 0;
            if (tb != 0 || w->bad) {
                code = -22;
            } else {
                if (cm.argmax_needed) {
                    float bv = 0.0f; uint32_t bi = 0; int have = 0;
                    for (uint32_t i = 0; i < cm.rows_per; i++) {
                        float v = oV[i];
                        if (!have || v > bv) { bv = v; bi = s * cm.rows_per + i; have = 1; }
                    }
                    c->pool_seg_amax_val[s] = bv;
                    c->pool_seg_amax_idx[s] = bi;
                    c->pool_seg_have[s] = have ? 1u : 0u;
                }
                /* VT-UP1D direct: no per-strip output descriptor;
                 * the packet thread drains once after join+relock. */
                if (!cm.direct_vtcm) {
                    if (!gg_push(pw->ring, (dma_addr_t)(uintptr_t)(cm.out + (uint64_t)s * cm.rows_per * 4),
                                 (dma_addr_t)(uintptr_t)oV, (size_t)cm.rows_per * 4))
                        code = -23;
                    else if (gg_pop_timeout(pw->ring, 20000000ull) < 0)
                        code = -24;
                    else
                        pw->pops++;
                }
            }
            int unlock_rc = qurt_hvx_unlock();
            if (unlock_rc != 0) {
                atomic_fetch_add_explicit(&c->pool_lock_errors, 1, memory_order_acq_rel);
                atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
                atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
                FARF(ERROR, "sc2-pool: worker %u HVX unlock rc=%d seg=%u (fault latched)",
                     pw->idx, unlock_rc, s);
                if (code == 0) code = -22;
                abandon = 1;
            }
            if (cm.direct_vtcm)
                atomic_thread_fence(memory_order_acq_rel);
            atomic_store_explicit(&c->pool_seg_bad[s], code, memory_order_release);
            if (code != 0 && pw->bad == 0) pw->bad = code;
            if (code != 0) abandon = 1; /* drain rest; dispatcher errors */
            atomic_fetch_add_explicit(&c->pool_segdone, 1, memory_order_acq_rel);
            (void)qurt_sem_up(&c->pool_done_sem);
        }
        if (started) {
            pw->t1_tick = a0_now(); pw->w.t1_tick = pw->t1_tick;
            pw->elapsed = pw->t1_tick - pw->t0_tick; pw->w.elapsed_us = pw->elapsed;
        }
        /* wdone AFTER accumulators are final: dispatcher reads worker
         * slots only after acquire-loading wdone==active, and the next
         * generation's common block is published only after that. */
        atomic_fetch_add_explicit(&c->pool_wdone, 1, memory_order_acq_rel);
        (void)qurt_sem_up(&c->pool_done_sem);
    }
    FARF(ALWAYS, "sc2-pool: worker %u exiting", pw->idx);
    atomic_fetch_add_explicit(&c->pool_exited_cnt, 1, memory_order_acq_rel);
    (void)qurt_sem_up(&c->pool_exit_sem);
}

/* Dispatcher (packet thread, HVX lock held by caller on entry --
 * RAW_GEMV caller contract; lock_held is updated so the caller only
 * unlocks when this function returns with the lock actually held).
 * Form A unlocks before publish; a failed unlock publishes nothing and
 * returns with lock_held=1 (caller still owns), a failed relock faults
 * and returns lock_held=0 (caller must not double-unlock), and a
 * dispatcher timeout does NOT block in relock and returns lock_held=0.
 * Returns sequential-shaped codes: 0 / -22 kernel-or-create-or-lock /
 * -23 push / -24 pop-or-timeout. */
static int eng_gemv_run_pooled(struct sc2_ctx *c, const struct eng_gemv_cfg *g,
                               uint8_t *act_lo, uint64_t scr_base,
                               uint64_t scr_bytes, uint32_t rows_per,
                               int *lock_held)
{
    const uint32_t nth = c->nth;
    const uint32_t active = c->pool_active_cur;
    if (!lock_held) return -22;
    /* A0-residual brackets B1..B5 (timing-gated; one branch when off,
     * no qtimer read). Accumulators are session-cumulative; arm
     * boundaries snapshot them. Refusal returns below add nothing. */
    const uint64_t rb_entry = c->a0_on ? a0_now() : 0;
    uint64_t rb_b3 = 0, rb_b4 = 0;
    A0_CNT(c, SC2_A0_CNT_GEMV_CALLS);
    if (atomic_load_explicit(&c->pool_failed, memory_order_acquire) ||
        atomic_load_explicit(&c->pool_abort, memory_order_acquire) ||
        atomic_load_explicit(&c->killed, memory_order_acquire) ||
        c->fault_terminal || c->pool_joined || c->pool_destroyed) {
        c->pool_summary_last = pool_pack_summary(c, active, 0);
        c->pool_wall_last = 0; c->pool_sum_last = 0; c->pool_window_last = 0;
        c->pool_sync_last = 0; c->pool_worker_max_last = 0; c->pool_arrived_last = 0;
        atomic_fetch_add(&c->gemv_bad, 1);
        FARF(ERROR, "sc2-pool: pooled dispatch REFUSED failed=%u abort=%u killed=%u fault=%u joined=%u",
             (unsigned)atomic_load_explicit(&c->pool_failed, memory_order_acquire),
             (unsigned)atomic_load_explicit(&c->pool_abort, memory_order_acquire),
             (unsigned)atomic_load_explicit(&c->killed, memory_order_acquire),
             c->fault_terminal, c->pool_joined);
        return -22;
    }
    if (pool_ensure_created(c) != 0) {
        c->pool_summary_last = pool_pack_summary(c, active, 0);
        c->pool_wall_last = 0; c->pool_sum_last = 0; c->pool_window_last = 0;
        c->pool_sync_last = 0; c->pool_worker_max_last = 0; c->pool_arrived_last = 0;
        atomic_fetch_add(&c->gemv_bad, 1);
        return -22;
    }
    for (uint32_t i = 0; i < active; i++) {
        dma_ring *r = (dma_ring *)((uint8_t *)c->pool_ringmem +
                                   (size_t)i * gg_ring_sizeof(256));
        if (r->push_idx != r->pop_idx) {
            atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
            c->pool_summary_last = pool_pack_summary(c, active, 0);
            c->pool_wall_last = 0; c->pool_sum_last = 0; c->pool_window_last = 0;
            c->pool_sync_last = 0; c->pool_worker_max_last = 0; c->pool_arrived_last = 0;
            atomic_fetch_add(&c->gemv_bad, 1);
            FARF(ERROR, "sc2-pool: participant ring %u non-drained push=%u pop=%u (REFUSED)",
                 i, r->push_idx, r->pop_idx);
            return -22;
        }
    }
    atomic_store_explicit(&c->pool_next, 0, memory_order_release);
    atomic_store_explicit(&c->pool_segdone, 0, memory_order_release);
    atomic_store_explicit(&c->pool_wdone, 0, memory_order_release);
    atomic_store_explicit(&c->pool_arrived, 0, memory_order_release);
    atomic_store_explicit(&c->pool_seg_ran_mask, 0, memory_order_release);
    for (uint32_t s = 0; s < SC2_POOL_MAX_THREADS; s++) {
        atomic_store_explicit(&c->pool_seg_bad[s], 0, memory_order_release);
        c->pool_seg_have[s] = 0; c->pool_seg_amax_val[s] = 0.0f; c->pool_seg_amax_idx[s] = 0;
        c->pool_seg_worker[s] = 0xFFFFFFFFu;
        c->pool_seg_k0[s] = 0; c->pool_seg_k1[s] = 0;
        c->pool_seg_inner_ticks[s] = 0; c->pool_seg_inner_waits[s] = 0;
    }
    struct sc2_pool_common *cm = &c->pool_common;
    memset(cm, 0, sizeof(*cm));
    cm->blob = g->blob; cm->out = g->out; cm->resid = g->resid; cm->act_lo = act_lo;
    cm->mode = g->mode; cm->R = g->R; cm->K = g->K; cm->rows_per = rows_per;
    cm->nth = nth; cm->resid_mode = g->resid_mode; cm->resid_scale = g->resid_scale;
    cm->active = active; cm->probe_code = c->pool_probe_cur;
    cm->a0_on = c->a0_on; cm->argmax_needed = g->argmax_out ? 1u : 0u;
    cm->scr_base = scr_base; cm->scr_bytes = scr_bytes;
    cm->direct_vtcm = g->out_vtcm ? 1u : 0u;
    cm->direct_off = g->out_vtcm ?
        (uint64_t)((uint8_t *)g->out_vtcm - c->vtcm_base) : 0u;
    uint32_t gen = (c->pool_gen_cur + 1u) & SC2_POOL_GEN_MASK;
    if (gen == 0) gen = 1; /* 0 would match a worker's initial my_word */
    cm->gen = gen;
    const uint64_t rb_preunlock = c->a0_on ? a0_now() : 0; /* B1 end */
    if (c->a0_on) c->pool_resid_b[0] += rb_preunlock - rb_entry;
    int urc = qurt_hvx_unlock(); /* form A: workers lock individually */
    const uint64_t rb_postunlock = c->a0_on ? a0_now() : 0; /* B2 end */
    if (c->a0_on) c->pool_resid_b[1] += rb_postunlock - rb_preunlock;
    if (urc != 0) {
        atomic_fetch_add_explicit(&c->pool_lock_errors, 1, memory_order_acq_rel);
        atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
        atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
        c->fault_terminal = 1;
        c->pool_last_timed_out = 0;
        c->pool_summary_last = pool_pack_summary(c, active, 0);
        c->pool_wall_last = 0; c->pool_sum_last = 0; c->pool_window_last = 0;
        c->pool_sync_last = 0; c->pool_worker_max_last = 0; c->pool_arrived_last = 0;
        *lock_held = 1; /* unlock failed: caller still owns (attempts unlock) */
        atomic_fetch_add(&c->gemv_bad, 1);
        FARF(ERROR, "sc2-pool: dispatcher HVX unlock rc=%d (NOT publishing gen=%u)",
             urc, gen);
        return -22;
    }
    *lock_held = 0;
    c->pool_gen_cur = gen;
    c->pool_last_timed_out = 0;
    uint64_t t_pub = a0_now();
    uint32_t word = ((gen & SC2_POOL_GEN_MASK) << SC2_POOL_GEN_SHIFT) |
                    (SC2_POOL_ACTIVE_MASK(active) & 0xFFu);
    atomic_store_explicit(&c->pool_gen, word, memory_order_release);
    for (uint32_t i = 0; i < active; i++) {
        int rc = qurt_sem_up(&c->pool_go[i]);
        if (rc != 0)
            FARF(ERROR, "sc2-pool: sem_up go[%u] rc=%d gen=%u", i, rc, gen);
    }
    uint64_t wait0 = qurt_timer_get_ticks();
    int timed_out = 0;
    for (;;) {
        if (atomic_load_explicit(&c->pool_segdone, memory_order_acquire) >= nth &&
            atomic_load_explicit(&c->pool_wdone, memory_order_acquire) >= active)
            break;
        uint64_t used_us = QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - wait0);
        if (used_us > SC2_POOL_GEN_DEADLINE_US) { timed_out = 1; break; }
        uint64_t rem = SC2_POOL_GEN_DEADLINE_US - used_us;
        uint64_t slice = rem < SC2_POOL_DONE_SLICE_US ? rem : SC2_POOL_DONE_SLICE_US;
        if (slice < 100ull) slice = 100ull;
        (void)qurt_sem_down_timed(&c->pool_done_sem, slice);
    }
    uint64_t t_join = a0_now();
    uint64_t wall = t_join - t_pub;
    c->pool_arrived_last = atomic_load_explicit(&c->pool_arrived, memory_order_acquire);
    if (timed_out) {
        /* R2: NO reads of live worker slots or segment data here. Zero
         * all worker-derived sums/windows/SUB/counts; GEMV_KERNEL is the
         * dispatcher wall; identity remains valid. Do NOT block in relock
         * (a live worker may still hold HVX); caller will not unlock. */
        c->pool_last_timed_out = 1;
        c->pool_wall_last = wall;
        /* Graph token aggregates: keep completed GEMVs plus this
         * timeout wall; the timeout GEMV adds no count/pairs/sum. */
        if (c->pool_graph_cur) {
            c->pool_agg_wall += wall;
            c->pool_agg_active = active;
        }
        c->pool_sum_last = 0; c->pool_window_last = 0; c->pool_sync_last = 0;
        c->pool_worker_max_last = 0;
        c->pool_summary_last = pool_pack_summary(c, active, 0);
        atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
        atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
        c->fault_terminal = 1;
        for (uint32_t i = 0; i < c->pool_created; i++)
            (void)qurt_sem_up(&c->pool_go[i]);
        if (c->a0_on) {
            c->a0_ticks[SC2_A0_GEMV_KERNEL] += wall;
            c->a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA] += 0;
            memset(c->a0_counts, 0, sizeof(c->a0_counts));
        }
        *lock_held = 0; /* no blocking relock after timeout */
        atomic_fetch_add(&c->gemv_bad, 1);
        FARF(ERROR, "sc2-pool: gen=%u TIMEOUT wall=%llu active=%u (live slots unread; sums/sub/counts=0; fault latched; no relock)",
             gen, (unsigned long long)wall, active);
        return -24;
    }
    const uint64_t rb_prerelock = c->a0_on ? a0_now() : 0; /* B3 start */
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B); /* form A relock */
    const uint64_t rb_postrelock = c->a0_on ? a0_now() : 0; /* B3 end */
    if (c->a0_on) {
        rb_b3 = rb_postrelock - rb_prerelock;
        c->pool_resid_b[2] += rb_b3;
    }
    if (lrc != 0) {
        atomic_fetch_add_explicit(&c->pool_lock_errors, 1, memory_order_acq_rel);
        atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
        atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
        c->fault_terminal = 1;
        c->pool_summary_last = pool_pack_summary(c, active, 0);
        c->pool_wall_last = wall; c->pool_sum_last = 0; c->pool_window_last = 0;
        c->pool_sync_last = 0; c->pool_worker_max_last = 0;
        if (c->pool_graph_cur) { /* relock-fail: wall only, no count */
            c->pool_agg_wall += wall;
            c->pool_agg_active = active;
        }
        *lock_held = 0; /* not reacquired: caller must NOT double unlock */
        atomic_fetch_add(&c->gemv_bad, 1);
        FARF(ERROR, "sc2-pool: dispatcher HVX relock rc=%d gen=%u (fault latched, caller must not unlock)",
             lrc, gen);
        return -22;
    }
    *lock_held = 1;
    c->pool_wall_last = wall;
    uint32_t badseg_mask = 0; int first_code = 0;
    for (uint32_t s = 0; s < nth; s++) {
        int code = atomic_load_explicit(&c->pool_seg_bad[s], memory_order_acquire);
        if (code != 0) {
            badseg_mask |= (1u << s);
            if (first_code == 0) first_code = code; /* lowest segment wins */
        }
    }
    if (atomic_load_explicit(&c->pool_fault, memory_order_acquire)) {
        c->fault_terminal = 1;
        if (first_code == 0) first_code = -22;
    }
    c->pool_summary_last = pool_pack_summary(c, active, badseg_mask);
    /* Reduction: plain worker slots are final (wdone acquire above). */
    uint64_t sum = 0, wmax = 0, tmin = ~(uint64_t)0, tmax = 0, inner_max = 0;
    uint32_t waits = 0, strips_s = 0, pops_s = 0;
    int any_window = 0;
    for (uint32_t i = 0; i < active; i++) {
        struct sc2_pool_worker *pw = &c->pool_workers[i];
        if (pw->t0_tick != 0) {
            any_window = 1;
            sum += pw->elapsed;
            if (pw->elapsed > wmax) wmax = pw->elapsed;
            if (pw->t0_tick < tmin) tmin = pw->t0_tick;
            if (pw->t1_tick > tmax) tmax = pw->t1_tick;
        }
        if (pw->inner_ticks > inner_max) inner_max = pw->inner_ticks;
        waits += pw->inner_waits; strips_s += pw->strips; pops_s += pw->pops;
    }
    uint64_t window = (any_window && tmax > tmin) ? (tmax - tmin) : 0;
    c->pool_sum_last = sum;
    c->pool_window_last = window;
    c->pool_sync_last = (wall > window) ? (wall - window) : 0;
    c->pool_worker_max_last = (uint32_t)wmax;
    if (c->a0_on) {
        c->a0_ticks[SC2_A0_GEMV_KERNEL] += wall; /* wall only; OUTSYNC stays 0 */
        c->a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA] += inner_max; /* max, not sum */
        c->a0_counts[SC2_A0_CNT_INNER_DMA_WAITS] += waits;
        c->a0_counts[SC2_A0_CNT_STRIPS] += strips_s;
        c->a0_counts[SC2_A0_CNT_OUTPUT_POPS] += pops_s;
    }
    const uint64_t rb_prefarf = c->a0_on ? a0_now() : 0; /* B4 start */
    if (c->pool_farf_success_on) /* test-build toggle, default ON; args
                                   * are plain locals, no side effects */
        FARF(ALWAYS, "sc2-pool: gen=%u active=%u wall=%llu window=%llu sum=%llu max=%llu "
             "sync=%llu arrived=%u inner_max=%llu strips=%u pops=%u badseg=0x%x first_code=%d",
             gen, active, (unsigned long long)wall, (unsigned long long)window,
             (unsigned long long)sum, (unsigned long long)wmax,
             (unsigned long long)c->pool_sync_last, c->pool_arrived_last,
             (unsigned long long)inner_max, strips_s, pops_s, badseg_mask, first_code);
    const uint64_t rb_postfarf = c->a0_on ? a0_now() : 0; /* B4 end */
    if (c->a0_on) {
        rb_b4 = rb_postfarf - rb_prefarf;
        c->pool_resid_b[3] += rb_b4;
    }
    if (c->pool_graph_cur) {
        c->pool_agg_badseg |= badseg_mask;
        c->pool_agg_active = active;
    }
    if (first_code != 0) {
        /* Terminal latch (fail closed): a generation was published and
         * completed with a worker/segment error (kernel bad -22,
         * push -23, pop -24, or pool_fault promoted above). This is a
         * mid-token error, NOT a preflight create refusal (those
         * return before publish and stay non-terminal so sequential
         * work survives, per the partial-create lifecycle). No
         * reset/retry in this session: the fault gate answers
         * FAULT_TERMINAL to every non-QUIT op from here on. */
        atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
        atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
        c->fault_terminal = 1;
        atomic_fetch_add(&c->gemv_bad, 1);
        FARF(ERROR, "sc2-pool: gen=%u segment error first_code=%d badseg=0x%x (fault latched terminal; no retry)",
             gen, first_code, badseg_mask);
        return first_code;
    }
    if (g->argmax_out) {
        float bv = 0.0f; uint32_t bi = 0; int have = 0;
        for (uint32_t s = 0; s < nth; s++) {
            if (!c->pool_seg_have[s]) continue;
            if (!have || c->pool_seg_amax_val[s] > bv) {
                bv = c->pool_seg_amax_val[s]; bi = c->pool_seg_amax_idx[s]; have = 1;
            }
        }
        *g->argmax_out = bi; /* segment-ascending strict-> == sequential */
    }
    if (c->pool_graph_cur) {
        /* Token aggregates over this token's pooled GEMVs. Kernel-only
         * overlap pairs are computed here, at join, from the settled
         * segment intervals (distinct workers, strict overlap) --
         * never from coarse worker spans. Segment intervals are
         * recorded only when timing is on, so pairs stay 0 (and the
         * verdict INCONCLUSIVE) on timing-off tokens. */
        uint32_t pairs_g = 0;
        if (c->a0_on) {
            uint32_t ran = atomic_load_explicit(&c->pool_seg_ran_mask,
                                                 memory_order_acquire);
            /* A0-attribution join aggregate (measurement only; after
             * t_join, outside the wall, lands in B5/residual): over
             * ran segs, min/max/sum of worker-written seg inner ticks
             * (read after segdone/wdone acquire, same safety as the
             * pairs/badseg reads above), straggler iff max>2*min
             * (min>0; count itself may stay 0), seg-kernel window
             * max(k1)-min(k0), and sync head/tail from the coarse
             * reduction locals (skipped when !any_window). */
            uint64_t si_min = 0, si_max = 0, si_sum = 0;
            uint64_t sk_min = ~(uint64_t)0, sk_max = 0;
            int si_any = 0;
            for (uint32_t s = 0; s < nth; s++) {
                if (!((ran >> s) & 1u)) continue;
                uint64_t iv = c->pool_seg_inner_ticks[s];
                if (!si_any || iv < si_min) si_min = iv;
                if (iv > si_max) si_max = iv;
                si_sum += iv;
                si_any = 1;
                if (c->pool_seg_k0[s] < sk_min) sk_min = c->pool_seg_k0[s];
                if (c->pool_seg_k1[s] > sk_max) sk_max = c->pool_seg_k1[s];
            }
            if (si_any) {
                c->pool_segin_min_sum += si_min;
                c->pool_segin_max_sum += si_max;
                c->pool_segin_sum += si_sum;
                if (si_min > 0 && si_max > 2 * si_min)
                    c->pool_segin_straggler_cnt++;
                if (sk_max > sk_min) c->pool_segwin_sum += sk_max - sk_min;
            }
            if (any_window) {
                if (tmin >= t_pub) c->pool_sync_head_sum += tmin - t_pub;
                if (t_join >= tmax) c->pool_sync_tail_sum += t_join - tmax;
            }
            for (uint32_t a = 0; a < nth; a++) {
                if (!((ran >> a) & 1u)) continue;
                for (uint32_t b = a + 1; b < nth; b++) {
                    if (!((ran >> b) & 1u)) continue;
                    if (c->pool_seg_worker[a] == c->pool_seg_worker[b]) continue;
                    uint64_t lo = c->pool_seg_k0[a] > c->pool_seg_k0[b] ?
                                  c->pool_seg_k0[a] : c->pool_seg_k0[b];
                    uint64_t hi = c->pool_seg_k1[a] < c->pool_seg_k1[b] ?
                                  c->pool_seg_k1[a] : c->pool_seg_k1[b];
                    if (lo < hi) pairs_g++;
                }
            }
        }
        c->pool_agg_wall += wall;
        c->pool_agg_sum += sum;
        c->pool_agg_window += window;
        c->pool_agg_sync += c->pool_sync_last;
        if (wmax > c->pool_agg_worker_max)
            c->pool_agg_worker_max = (uint32_t)wmax;
        c->pool_agg_arrived += c->pool_arrived_last;
        c->pool_agg_pairs += pairs_g;
        c->pool_agg_count++;
    }
    if (c->a0_on) { /* B5: [t_join, ret] minus B3/B4 of this dispatch */
        const uint64_t rb_ret = a0_now();
        const uint64_t rb_span = rb_ret - t_join;
        const uint64_t rb_known = rb_b3 + rb_b4;
        c->pool_resid_b[4] += (rb_span >= rb_known) ? (rb_span - rb_known) : 0;
    }
    atomic_fetch_add(&c->gemv_calls, 1);
    return 0;
}

/* Act already staged in VTCM act_lo. Strips run sequentially; each
 * strip's accumulator is DMA-copied VTCM->DDR (m2 worker form). */
static int eng_gemv_run(struct sc2_ctx *c, const struct eng_gemv_cfg *g,
                        int *lock_held)
{
    const uint32_t nth = c->nth;
    const uint32_t rows_per = g->R / nth;
    /* H2 hardening (S-C1 review): resid_mode contract is explicit --
     * caller memsets struct gemv_params (zero-init => resid_mode 0 =
     * shipped plain store) and the caller here always sets it; any
     * out-of-range value is refused, never silently dereferenced. */
    if (g->resid_mode > 2) { atomic_fetch_add(&c->gemv_bad, 1); return -25; }
    const uint64_t act_off = eng_act_off(c, g->mode, g->K, rows_per);
    const uint64_t act_bytes = gemv_kernels_tiled_act_bytes(g->mode, g->K);
    const uint64_t scr_base = (act_off + act_bytes + 127ull) & ~127ull;
    const uint64_t scr_bytes = (1024ull + 4ull*rows_per + 127ull) & ~127ull;
    const uint64_t need = scr_base + (uint64_t)nth*scr_bytes + 4096ull;
    if (need > c->vtcm_size) { atomic_fetch_add(&c->gemv_bad, 1); return -21; }
#if defined(SC2_A0_PRIV_BENCH)
    if (c->priv_on && c->pool_active_cur) {
        /* PRIV is seq-only: refuse before any pooled dispatch or
         * ring-init (defense sits above both). */
        atomic_fetch_add(&c->gemv_bad, 1); return -21;
    }
    if (c->priv_on && g->defer_out) {
        /* DEFER batch requires !priv_on (hardened DMA branches). */
        atomic_fetch_add(&c->gemv_bad, 1); return -21;
    }
    if (c->priv_on && !g->out_vtcm && !g->defer_out && g->out == NULL) {
        /* Stock push requires a DDR g.out; a priv VTCM store must
         * never fall through to it (construction sets out=NULL
         * only together with out_vtcm=priv slot). */
        atomic_fetch_add(&c->gemv_bad, 1); return -21;
    }
#endif
    if (g->out_vtcm) {
#if defined(SC2_A0_PRIV_BENCH)
        if (c->priv_on) {
            /* PRIV range defense (replaces VT exact-equality on the
             * priv path only; non-priv VT keeps the exact form
             * below -- the two never coexist in one token). DDR
             * g.out must be NULL and defer_out 0 for a priv VTCM
             * store, so no DDR gg_push through g.out is reachable:
             * the token-end drain is the only VTCM->DDR priv path. */
            const uintptr_t base = (uintptr_t)c->vtcm_base;
            const uintptr_t op = (uintptr_t)g->out_vtcm;
            const uint64_t off = (op >= base) ? (uint64_t)(op - base)
                                             : UINT64_MAX;
            if (g->out != NULL || g->defer_out ||
                off < (uint64_t)c->priv_off ||
                off + (uint64_t)g->R * 4ull >
                    (uint64_t)c->priv_off + (uint64_t)c->priv_bytes ||
                need > off || (off % 128ull) != 0) {
                atomic_fetch_add(&c->gemv_bad, 1); return -21;
            }
        } else
#endif
        /* VT-UP1D defense-in-depth: only the preregistered disjoint
         * tail placement is accepted (SUBMIT geometry already
         * fail-closed; this guards any other caller). */
        if (g->out_vtcm != (float *)(c->vtcm_base + vt_interm_off(c)) ||
            vt_interm_off(c) + (uint64_t)g->R * 4ull + 128ull >
                (uint64_t)c->vtcm_size) {
            atomic_fetch_add(&c->gemv_bad, 1); return -21;
        }
#if defined(SC2_A0_VTOUT_NEGCTRL) && SC2_A0_VTOUT_NEGCTRL == 1
        /* Disposable NC-VT1 build ONLY: producer kernel strips are
         * skipped and the intermediate is poisoned; swiglu + bulk
         * drain still run at the consumer site. The harness MUST
         * detect mism_stage>0 on up/swiglu or the VT evidence is
         * void. Never shipped. */
        memset(g->out_vtcm, 0xAB, (size_t)g->R * 4u);
        atomic_fetch_add(&c->gemv_calls, 1);
        return 0;
#endif
    }
    if (g->defer_out) {
        /* DEFER-UP1 defense-in-depth (SUBMIT already refuses pooled
         * and VT combinations pre-token): defer is sequential-only
         * and mutually exclusive with the VT direct path. Disjoint
         * live slots are proven here, fail-closed: slot t occupies
         * scr_base + t*scr_bytes + 1024 .. +4*rows_per, scr_bytes =
         * align128(1024 + 4*rows_per) >= 1024 + 4*rows_per, so slots
         * are pairwise disjoint with >=1024B gaps, the need check
         * above bounds the last slot inside VTCM, and no batch
         * descriptor count (nth) can approach ring capacity 256.
         * The drained-ring precondition is asserted at the batch
         * (push_idx==pop_idx), not assumed. */
        if (g->out_vtcm || c->pool_active_cur ||
            scr_bytes < 1024ull + 4ull * rows_per || nth > 255u) {
            atomic_fetch_add(&c->gemv_bad, 1); return -21;
        }
    }
    uint8_t *act_lo = c->vtcm_base + act_off;
    if (c->pool_active_cur) /* RAW_GEMV pooled arm only (packet thread set;
                               caller holds HVX lock; form A inside) */
        return eng_gemv_run_pooled(c, g, act_lo, scr_base, scr_bytes, rows_per,
                                   lock_held);
    dma_ring *r = gg_ring_init(c->ringmem, 256);
    struct gemv_params w;
    memset(&w, 0, sizeof(w));
    w.vtcm = c->vtcm_base; w.ddr = (uint8_t *)g->blob;
    w.R = g->R; w.K = g->K; w.mode = g->mode; w.nth = nth; w.reps = 1; w.cfg = 0;
    w.a0_timing_on = c->a0_on;
    A0_CNT(c, SC2_A0_CNT_GEMV_CALLS);
    uint32_t amax_idx = 0; float amax_val = 0.0f; int have_amax = 0;
    for (uint32_t t = 0; t < nth; t++) {
        uint8_t *myW = c->vtcm_base + (uint64_t)t *
            gemv_kernels_wbuf_bytes_for(g->mode, g->K/256, rows_per,
                                        gemv_kernels_ppb_for(g->mode), 0, 0);
        uint8_t *scr = c->vtcm_base + scr_base + (uint64_t)t * scr_bytes;
        uint8_t *vtmp = scr + 256;
        float *oV;
        if (g->out_vtcm) {
            uint32_t slice = t;
#if defined(SC2_A0_VTOUT_NEGCTRL) && SC2_A0_VTOUT_NEGCTRL == 3
            slice = (t + 1u) % nth; /* disposable NC-VT3 rotate */
#endif
#if defined(SC2_A0_PRIV_BENCH) && defined(SC2_A0_PRIV_NEGCTRL) && SC2_A0_PRIV_NEGCTRL == 3
            if (c->priv_on) slice = (t + 1u) % nth; /* disposable NC-P3 rotate (priv only, inert OFF) */
#endif
            oV = g->out_vtcm + slice * rows_per;
        } else {
            oV = (float *)(scr + 1024);
        }
        w.rows0 = t * rows_per; w.rows1 = (t+1) * rows_per; w.tidx = t;
        w.bad = 0;
        w.a0_inner_dma_wait_ticks = 0; w.a0_inner_dma_waits = 0;
        w.resid = g->resid ? (g->resid + t*rows_per) : NULL;
        w.resid_mode = g->resid_mode;
        w.resid_scale = g->resid_scale;
        uint64_t kt0 = A0_T0(c);
        int tb;
#if defined(SC2_A0_DEFER_NEGCTRL) && SC2_A0_DEFER_NEGCTRL == 1
        /* Disposable NC-D1 build ONLY: producer kernels skipped, oV
         * slots poisoned 0xCD; the deferred batch below still runs.
         * The poison byte is deliberately DISTINCT from the host's
         * 0xAB stage poison: batch-transferred slots land in DDR up
         * as 0xCDCDCDCD (up mismatches, poison_left=0), whereas a
         * skipped batch would leave the host 0xAB poison in up
         * (poison_left>0) -- with 0xAB in oV the two outcomes are
         * indistinguishable and the control would be vacuous. The
         * harness MUST see up+swiglu mismatches with
         * poison_left=0 or the DEFER evidence is void. Never shipped. */
        if (g->defer_out && !g->out_vtcm) { memset(oV, 0xCD, (size_t)rows_per * 4u); tb = 0; }
        else
#endif
#if defined(SC2_A0_PRIV_BENCH) && defined(SC2_A0_PRIV_NEGCTRL) && SC2_A0_PRIV_NEGCTRL == 1
        /* Disposable NC-P1 build ONLY: priv QKV producer kernels
         * skipped, slice poisoned 0xCD (distinct from host 0xAB
         * poison, DEFER discipline); consumers + drain still run,
         * strips/calls counted as clean. Harness MUST see Tier-3
         * mismatches on q/k/v + downstream with poison_left==0,
         * or the PRIV evidence is void. Inert while priv OFF. */
        if (c->priv_on && g->out_vtcm) { memset(oV, 0xCD, (size_t)rows_per * 4u); tb = 0; }
        else
#endif
        tb = gemv_kernels_run_tiled(&w, r, myW, act_lo, oV, vtmp, rows_per);
        A0_ADD(c, SC2_A0_GEMV_KERNEL, kt0);
        if (c->a0_on) {
            c->a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA] += w.a0_inner_dma_wait_ticks;
            c->a0_counts[SC2_A0_CNT_INNER_DMA_WAITS] += w.a0_inner_dma_waits;
            c->a0_counts[SC2_A0_CNT_STRIPS]++;
        }
        if (tb != 0 || w.bad) { atomic_fetch_add(&c->gemv_bad, 1); return -22; }
        if (g->argmax_out) {
            for (uint32_t i = 0; i < rows_per; i++) {
                float v = oV[i];
                uint32_t idx = t*rows_per + i;
                if (!have_amax || v > amax_val) { amax_val = v; amax_idx = idx; have_amax = 1; }
            }
        }
        if (!g->out_vtcm && !g->defer_out) {
            uint64_t ot0 = A0_T0(c);
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(g->out + (uint64_t)t*rows_per*4),
                         (dma_addr_t)(uintptr_t)oV, (size_t)rows_per*4)) { A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0); atomic_fetch_add(&c->gemv_bad, 1); return -23; }
            if (gg_pop_timeout(r, 20000000ull) < 0) { A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0); atomic_fetch_add(&c->gemv_bad, 1); return -24; }
            A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0);
            A0_CNT(c, SC2_A0_CNT_OUTPUT_POPS);
        }
    }
#if defined(SC2_A0_DEFER_NEGCTRL) && SC2_A0_DEFER_NEGCTRL == 2
    if (g->defer_out && !g->out_vtcm) {
        /* Disposable NC-D2 build ONLY: kernels+argmax ran, the
         * deferred batch is omitted entirely. The harness MUST see
         * DDR `up` stay host-poisoned (poison_left>0) with
         * up+swiglu mismatches or the DEFER evidence is void
         * (unlike VT NC2, swiglu mismatches here: its consumer
         * reads DDR). Never shipped. */
    } else
#endif
    if (g->defer_out && !g->out_vtcm) {
        /* DEFER-UP1 batch: kernels only ever saw a drained ring
         * (success invariant pushed==popped in every body; asserted
         * loudly here -- a residue is -22, never silently batched
         * over). Push nth outputs back-to-back on the SAME ring,
         * recomputing each source identically
         * (vtcm_base+scr_base+t*scr_bytes+1024) and destination
         * (out+t*rows_per*4), then pop nth in FIFO order. One
         * OUTSYNC bracket per GEMV (first batch push -> last batch
         * pop, booked once, matching stock's push+pop-inclusive
         * per-strip brackets aggregated); CNT_OUTPUT_POPS += nth
         * (pushes-arm delivery semantics unchanged: every strip's
         * bytes still cross VTCM->DDR exactly once). Any failure
         * latches fault_terminal: an outstanding chain is never
         * reused (the fault gate answers every later non-QUIT
         * packet FAULT_TERMINAL; no gg_ring_init memset can destroy
         * a live chain) and the session is discarded by the probe.
         * Return 0 only with the ring drained. Timing-off runs the
         * identical data path (brackets/counters are zero-cost
         * when a0_on is clear). */
        uint64_t ot0 = A0_T0(c);
        uint32_t pushed = 0;
        if (r->push_idx != r->pop_idx) {
            A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0);
            atomic_fetch_add(&c->gemv_bad, 1); c->fault_terminal = 1;
            return -22;
        }
        for (uint32_t t = 0; t < nth; t++) {
            uint32_t src_t = t;
#if defined(SC2_A0_DEFER_NEGCTRL) && SC2_A0_DEFER_NEGCTRL == 3
            src_t = (t + 1u) % nth; /* disposable NC-D3 slot-rotate */
#endif
            const float *srcv = (const float *)(c->vtcm_base + scr_base +
                                  (uint64_t)src_t * scr_bytes + 1024);
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(g->out + (uint64_t)t*rows_per*4),
                         (dma_addr_t)(uintptr_t)srcv, (size_t)rows_per*4)) {
                for (uint32_t k = 0; k < pushed; k++)
                    (void)gg_pop_timeout(r, 20000000ull);
                A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0);
                atomic_fetch_add(&c->gemv_bad, 1); c->fault_terminal = 1;
                return -23;
            }
            pushed++;
        }
        for (uint32_t t = 0; t < pushed; t++) {
            if (gg_pop_timeout(r, 20000000ull) < 0) {
                A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0);
                atomic_fetch_add(&c->gemv_bad, 1); c->fault_terminal = 1;
                return -24;
            }
            A0_CNT(c, SC2_A0_CNT_OUTPUT_POPS);
        }
        A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0);
        if (r->push_idx != r->pop_idx) {
            atomic_fetch_add(&c->gemv_bad, 1); c->fault_terminal = 1;
            return -22;
        }
    }
    if (g->argmax_out) *g->argmax_out = amax_idx;
    atomic_fetch_add(&c->gemv_calls, 1);
    return 0;
}

/* DMA host-staged act (DDR) into VTCM act_lo (m2 tiled-act form). */
static int eng_act_dma(struct sc2_ctx *c, uint32_t mode, const uint8_t *ddr_act,
                       uint32_t K, uint32_t rows_per)
{
    uint8_t *act_lo = c->vtcm_base + eng_act_off(c, mode, K, rows_per);
    const uint64_t act_bytes = gemv_kernels_tiled_act_bytes(mode, K);
    dma_ring *r = gg_ring_init(c->ringmem, 256);
    uint64_t at0 = A0_T0(c);
    if (!gg_push(r, (dma_addr_t)(uintptr_t)act_lo, (dma_addr_t)(uintptr_t)ddr_act,
                 (size_t)act_bytes)) { A0_ADD(c, SC2_A0_ACT_DMA, at0); return -31; }
    if (gg_pop_timeout(r, 20000000ull) < 0) { A0_ADD(c, SC2_A0_ACT_DMA, at0); return -32; }
    A0_ADD(c, SC2_A0_ACT_DMA, at0);
    return 0;
}

/* VT-UP1D capture drain: one bulk DMA interm (VTCM) -> DDR `up`
 * per layer, booked once to GEMV_OUTSYNC + CNT_OUTPUT_POPS (both
 * seq and pooled arms; pooled thereby defines OUTSYNC as
 * drain-only ticks for VT arms). Synchronous pop before return --
 * no descriptor is outstanding across the DOWN dispatch. Shape is
 * the eng_act_dma precedent with direction reversed. */
static int vt_capture_drain(struct sc2_ctx *c, float *interm, float *ddr_up)
{
#if defined(SC2_A0_VTOUT_NEGCTRL) && SC2_A0_VTOUT_NEGCTRL == 2
    /* Disposable NC-VT2 build ONLY: drain skipped. The harness MUST
     * see poison_left>0 (DDR up stays 0xAB-poisoned) while swiglu
     * stays bitwise vs capture. Never shipped. */
    (void)c; (void)interm; (void)ddr_up;
    return 0;
#else
    /* A0-vtresid pricing (stats v5): shared-endpoint bracket --
     * r0..r1 prices the drain fence, r1..r2 prices gg_ring_init.
     * Timing-gated via A0_T0: timing-off reads nothing and accrues
     * nothing; the fence/init statements are textually unchanged.
     * The existing ot0 read follows (r2..ot0 gap sits in the
     * preregistered closure gap). */
    uint64_t r0 = A0_T0(c);
    atomic_thread_fence(memory_order_acq_rel);
    uint64_t r1 = A0_T0(c);
    if (c->a0_on) { c->pool_vt_drain_fence_ticks += r1 - r0; c->pool_vt_drain_fence_cnt++; }
    dma_ring *r = gg_ring_init(c->ringmem, 256);
    uint64_t r2 = A0_T0(c);
    if (c->a0_on) { c->pool_vt_drain_init_ticks += r2 - r1; c->pool_vt_drain_init_cnt++; }
    uint64_t ot0 = A0_T0(c);
    if (!gg_push(r, (dma_addr_t)(uintptr_t)ddr_up,
                 (dma_addr_t)(uintptr_t)interm,
                 (size_t)4u * SC2_FFN_DIM)) {
        A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0);
        return -23;
    }
    if (gg_pop_timeout(r, 20000000ull) < 0) {
        A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0);
        return -24;
    }
    A0_ADD(c, SC2_A0_GEMV_OUTSYNC, ot0);
    A0_CNT(c, SC2_A0_CNT_OUTPUT_POPS);
    return 0;
#endif
}

/* Graph GEMV: prepare act into VTCM then run. act_kind 0 = RMSNorm fold
 * (in=x, gamma; out_y gets the folded y stream copy), 1 = plain W2
 * stage (in=act source; out_y ignored), 2 = cached-act (Phase-2A
 * gateup opt-in and O1 QKV-reuse opt-in only: the caller guarantees
 * the immediately preceding producer GEMV in this token staged the
 * IDENTICAL activation into the same act_lo -- for gate/up the same
 * mode/R/K shape (identical rows_per, checked by eng_graph_gemv's
 * expected-shape table on both descriptors); for Q/K/V the same
 * cur/attn_norm inputs and mode with DIFFERENT rows_per but provably
 * identical act_lo offset, because for the session modes 702/628
 * wb/sb (hence eng_act_off) depend on K only, never rows_per -- and
 * nothing in between touches act_lo; the SUBMIT-time bit13 equality
 * check on eng_act_off(Q) vs eng_act_off(K/V) is the fail-closed
 * precondition for the trio. Kind 2 skips fold/stage entirely, keeps
 * the flush below, adds no PREP_FOLD/PREP_STAGE ticks and no
 * fold/stage count, and reads the prep bits carried by the producer
 * fold via bits_io). Any future act_lo writer between a producer
 * fold and its kind-2 consumer silently voids reuse -- grep the
 * fold/stage call sites before adding one.
 * bits_io (NULL-able): kind 0 writes the fold bits on success;
 * kind 2 reads them for the 628 resid_scale assignment; kind 1
 * requires NULL. 628 epilogue scale = prep asc, woven into
 * resid_scale BEFORE the run (in-body scaled store); 702 scale is 1
 * by construction (resid_mode 1 add when resid given). */
static int eng_gemv_prepped(struct sc2_ctx *c, struct eng_gemv_cfg *g,
                            int act_kind, const float *in, const float *gamma,
                            float *out_y, int *lock_held, uint32_t *bits_io)
{
    const uint32_t rows_per = g->R / c->nth;
    uint8_t *act_lo = c->vtcm_base + eng_act_off(c, g->mode, g->K, rows_per);
    const uint32_t cls = (g->mode == SC2_MODE_Q40) ? 1u : 5u;
    uint32_t bits = 0;
    if ((act_kind == 2 && !bits_io) || (act_kind == 1 && bits_io) ||
        act_kind < 0 || act_kind > 2)
        return SC2_ST_MODE_GUARD;
    cache_flush_invalidate_all_ctx(c); /* prior stage may have DMA-written `in` (self-buckets FLUSH_FULL); kind 2 keeps this flush */
    if (act_kind == 2) {
        /* Cached act: act_lo still holds the producer fold's staged
         * act (workers/kernels read act_lo, never write it; gate/up
         * share rows_per, and Q/K/V share the K-only act_off for
         * 702/628 -- checked at SUBMIT for bit13 -- so the offset is
         * identical either way). No PREP_* bucket or count is booked
         * for the skipped fold. */
        bits = *bits_io;
        if (g->mode == SC2_MODE_Q40 && g->resid_mode == 2)
            memcpy(&g->resid_scale, &bits, 4);
        return eng_gemv_run(c, g, lock_held);
    }
    uint64_t pt0 = A0_T0(c);
    /* A0-attribution fold sub-split: timed sink only when timing on
     * (NULL when off -> no qtimer reads in the fold). Accumulates
     * regardless of pooled/seq; cnt_folds below is unchanged. */
    uint64_t fold_sub1 = 0;
    uint64_t fold_amax = 0;
    int32_t rc = (act_kind == 0)
        ? w2_prep_rmsnorm_fold_timed(in, gamma, act_lo, g->K, cls, SC2_EPS,
                                     out_y, &bits,
                                     c->a0_on ? &fold_sub1 : NULL,
                                     c->a0_on ? &fold_amax : NULL)
        : w2_prep_stage(in, act_lo, g->K, cls, &bits);
    if (act_kind == 0 && c->a0_on) {
        c->pool_fold_sub1_ticks += fold_sub1;
        c->pool_fold_sub1_cnt++;
        c->pool_fold_amax_ticks += fold_amax;
        c->pool_fold_amax_cnt++;
    }
    A0_ADD(c, (act_kind == 0) ? SC2_A0_PREP_FOLD : SC2_A0_PREP_STAGE, pt0);
    if (act_kind == 0) A0_CNT(c, SC2_A0_CNT_FOLDS); else A0_CNT(c, SC2_A0_CNT_PREP_STAGE);
    if (rc != 0) { atomic_fetch_add(&c->gemv_bad, 1); return -41; }
    if (bits_io) *bits_io = bits;
    if (g->mode == SC2_MODE_Q40 && g->resid_mode == 2)
        memcpy(&g->resid_scale, &bits, 4);
    return eng_gemv_run(c, g, lock_held);
}

/* One graph GEMV by descriptor index. use_resid: fold the residual
 * tensor (pre-resid hidden state) into the oV store. */
static int eng_graph_gemv(struct sc2_ctx *c, uint32_t desc_idx, int act_kind,
                          const float *in, const float *gamma, float *out_y,
                          float *out_f32, const float *resid_tensor,
                          uint32_t *argmax_out, int *lock_held,
                          uint32_t *bits_io, float *out_vtcm,
                          uint32_t defer_out)
{
    const struct sc2_arena_header *h = c->hdr;
    if (desc_idx >= h->n_desc) return SC2_ST_MODE_GUARD;
    const struct sc2_desc *d = &h->desc[desc_idx];
    uint32_t eR = 0, eK = 0;
    sc2_expect_shape(desc_idx, h->n_layer, &eR, &eK);
    if (d->mode != c->mode || d->R != eR || d->K != eK)
        return SC2_ST_MODE_GUARD;
    struct eng_gemv_cfg g;
    memset(&g, 0, sizeof(g));
    g.mode = d->mode; g.R = d->R; g.K = d->K;
    g.blob = c->arena + d->blob_off;
    g.out = (uint8_t *)out_f32;
    if (c->mode == SC2_MODE_Q40) {
        g.resid_mode = 2;
        g.resid = resid_tensor ? resid_tensor
                               : (const float *)(c->arena + h->zero_off);
    } else if (resid_tensor) {
        g.resid_mode = 1;
        g.resid = resid_tensor;
    }
    g.argmax_out = argmax_out;
    g.out_vtcm = out_vtcm; /* VT-UP1D: NULL except the UP site */
    g.defer_out = defer_out; /* DEFER-UP1: 0 except the UP site */
    return eng_gemv_prepped(c, &g, act_kind, in, gamma, out_y, lock_held,
                            bits_io);
}

/* ---------------- 1-layer synthetic forward ---------------- */

/* D9 fused-QKV act-prep (prep once, shared by Q/K/V): RMSNorm fold runs
 * ONCE into a VTCM tmp buffer placed BEYOND the max GEMV need of the
 * Q/K/V shapes (so no GEMV myW/act/scr region of any of the three runs
 * can clobber it -- the VTCM->VTCM memcpy staging variant), then each
 * GEMV memcpy-stages tmp into its own act_lo (rows_per-dependent
 * offset). A DDR-staged variant (uncommitted development measurement,
 * RESULTS WP-B4/R4 note) was also slower and was rejected. Act bytes
 * are identical to the separate path by construction (same fold, exact
 * memcpy staging); the bench does not compare fused/separate outputs,
 * so no bitwise-output claim is made from bench logs. */
static uint64_t sc2_gemv_need_for(struct sc2_ctx *c, uint32_t mode, uint32_t R, uint32_t K)
{
    uint32_t rows_per = R / c->nth;
    uint64_t nb = K / 256;
    uint64_t ppb = gemv_kernels_ppb_for(mode);
    uint64_t wb = gemv_kernels_wbuf_bytes_for(mode, nb, rows_per, ppb, 0, 0);
    uint64_t sb = gemv_kernels_sbuf_bytes_for(mode, nb, rows_per, ppb, 0, 0);
    uint64_t act_off = (c->nth * (wb + sb) + 127ull) & ~127ull;
    uint64_t act_bytes = gemv_kernels_tiled_act_bytes(mode, K);
    uint64_t scr_base = (act_off + act_bytes + 127ull) & ~127ull;
    uint64_t scr_bytes = (1024ull + 4ull*rows_per + 127ull) & ~127ull;
    (void)c;
    return scr_base + (uint64_t)c->nth * scr_bytes + 4096ull;
}
/* VT-UP1D intermediate placement (preregistered): disjoint
 * contiguous tail beyond every GEMV need AND beyond the fused-QKV
 * tmp end (read-only mirror of sc2_prep_once_vtcm placement --
 * neither formula is modified, and the fused tmp is neither reused
 * nor moved). 128B-aligned; SUBMIT geometry fail-closes unless
 * off + 4*FFN + 128 <= vtcm_size. */
static uint64_t vt_interm_off(struct sc2_ctx *c)
{
    /* A0-vtresid pricing (stats v5): internal span o0..o1 over the
     * whole recomputation (sc2_vtcm_need loop + 3x sc2_gemv_need_for).
     * Timing-gated via A0_T0 (a0_on is set before SUBMIT validation,
     * so the geometry call is priced too; callees never recurse).
     * Per-call mean = ticks/cnt prices all call sites at once. */
    uint64_t o0 = A0_T0(c);
    uint64_t worst = sc2_vtcm_need(c->mode, c->hdr);
    uint64_t need_max = 0;
    uint32_t Rs[3] = { SC2_DQ, SC2_DKV, SC2_DKV };
    for (int j = 0; j < 3; j++) {
        uint64_t nd = sc2_gemv_need_for(c, c->mode, Rs[j], SC2_D_MODEL);
        if (nd > need_max) need_max = nd;
    }
    uint64_t fused_end = ((need_max + 127ull) & ~127ull) +
        gemv_kernels_tiled_act_bytes(c->mode, SC2_D_MODEL);
    uint64_t m = worst > fused_end ? worst : fused_end;
    uint64_t off_ret = (m + 127ull) & ~127ull;
    uint64_t o1 = A0_T0(c);
    if (c->a0_on) { c->pool_vt_off_ticks += o1 - o0; c->pool_vt_off_cnt++; }
    return off_ret;
}
#if defined(SC2_A0_PRIV_BENCH)
/* A0-PRIV-R1 bench helpers. priv_unconfirmed is the acquire-load
 * reader half of the fail_rc-before-latch publish order (packet
 * thread: relaxed fail_rc store, then release latch store). */
static inline int priv_unconfirmed(struct sc2_ctx *c)
{
    return (int)atomic_load_explicit(&c->priv_drain_unconfirmed,
                                     memory_order_acquire);
}
static int priv_validate_geometry(struct sc2_ctx *c, uint64_t *off_out,
                                  uint64_t *bytes_out)
{
    if (!c || !c->hdr || !c->nth) return -1;
    if (((SC2_DQ / c->nth) % 32u) != 0 || ((SC2_DKV / c->nth) % 32u) != 0)
        return -1;
    const struct sc2_arena_header *h = c->hdr;
    const uint64_t off = vt_interm_off(c);
    const uint64_t bytes = (uint64_t)h->n_layer * 8ull *
        ((uint64_t)SC2_DQ + (uint64_t)SC2_DKV);
    if (off + bytes + 128ull > (uint64_t)c->vtcm_size) return -1;
    const uint32_t sizes[4] = { 4u * SC2_DQ, 4u * SC2_DKV,
                                4u * SC2_DKV, 4u * SC2_DQ };
    const uint32_t *offs[4] = { h->q_off, h->k_off, h->v_off, h->attn_off };
    for (int t = 0; t < 4; t++) {
        if ((sizes[t] % 128u) != 0) return -1;
        for (uint32_t L = 1; L < h->n_layer; L++) {
            if (offs[t][L] != offs[t][L - 1] + sizes[t]) return -1;
        }
    }
    if (off_out) *off_out = off;
    if (bytes_out) *bytes_out = bytes;
    return 0;
}
/* A0-PRIV-R1 token-end drain (DEFER-batch template, distinct
 * unconfirmed latch; single close exit). Type-major: 4 pushes
 * (q,k,v,attn segments) -> DDR q_off[0]/k_off[0]/v_off[0]/
 * attn_off[0], bypass both ways (gg_push). Success-finding pops
 * (rc==1 only) book CNT_OUTPUT_POPS + priv_drain_pops. F4 fence
 * always runs first; the sim-fail override sits AFTER the fence
 * and BEFORE ring-init (zero pushed, ring never init'd -- no live
 * chain can be stranded). Prefix pops on push failure stop at the
 * FIRST rc!=1 (no retry, no manual pop_idx advance); rc stays -23
 * even if every prefix pop succeeds. Any failure latches:
 * fail_rc (first only, relaxed) published before the release
 * unconfirmed store, then fault_terminal=1, gemv_bad++ once.
 * OUTSYNC/drain ticks are booked directly from [t0,t3] (never
 * A0_ADD, whose fresh now() would move the close endpoint). */
static int priv_drain_token(struct sc2_ctx *c)
{
#if defined(SC2_A0_PRIV_NEGCTRL) && SC2_A0_PRIV_NEGCTRL == 2
    /* Disposable NC-P2 build ONLY: drain skipped entirely (no
     * fence/init/push/pop, no stats accrual). The harness MUST see
     * poison_left>0 on all 4*NL stages with Tier-3 mismatches on
     * exactly q/k/v/attn vs capture, or the PRIV evidence is void.
     * Never a timing arm (physical pops here = hot only). */
    (void)c;
    return 0;
#else
    const struct sc2_arena_header *h = c->hdr;
    const uint32_t NL = h->n_layer;
    const uint64_t q_bytes = (uint64_t)NL * 4ull * SC2_DQ;
    const uint64_t k_bytes = (uint64_t)NL * 4ull * SC2_DKV;
    const uint64_t v_bytes = k_bytes;
    const uint64_t a_bytes = q_bytes;
    const uint64_t seg_off[4] = { 0, q_bytes, q_bytes + k_bytes,
                                  q_bytes + k_bytes + v_bytes };
    const uint64_t seg_bytes[4] = { q_bytes, k_bytes, v_bytes, a_bytes };
    const uint32_t dst_off[4] = { h->q_off[0], h->k_off[0],
                                  h->v_off[0], h->attn_off[0] };
    uint64_t t0 = A0_T0(c);
    atomic_thread_fence(memory_order_acq_rel); /* F4, always first */
    uint64_t t1 = A0_T0(c);
    int rc = 0;
    int init_executed = 0;
    uint64_t t2 = 0;
    uint32_t pushed = 0;
    dma_ring *r = (dma_ring *)c->ringmem;
#if defined(SC2_A0_PRIV_SIM_FAIL) && SC2_A0_PRIV_SIM_FAIL
    /* Safe pre-push simulation ONLY (bench sim build): synthetic
     * pre-init assert failure after F4, before init/push. No live
     * DMA chain exists to strand; the rc=-22 close path below is
     * the identical funnel every real drain failure takes. */
    rc = -22;
    goto priv_close;
#endif
    if (priv_unconfirmed(c)) { rc = -22; goto priv_close; }
    if (r->push_idx != r->pop_idx) { rc = -22; goto priv_close; }
    r = gg_ring_init(c->ringmem, 256);
    init_executed = 1;
    t2 = A0_T0(c);
    for (uint32_t k = 0; k < 4; k++) {
        float *src = (float *)(c->vtcm_base + (uint64_t)c->priv_off +
                               seg_off[k]);
        float *dst = (float *)(c->arena + dst_off[k]);
        if (!gg_push(r, (dma_addr_t)(uintptr_t)dst,
                     (dma_addr_t)(uintptr_t)src, (size_t)seg_bytes[k])) {
            for (uint32_t j = 0; j < pushed; j++) {
                int prc = gg_pop_timeout(r, 20000000ull);
                if (prc != 1) break; /* FIRST failure: stop, never retry */
                A0_CNT(c, SC2_A0_CNT_OUTPUT_POPS);
                if (c->a0_on) c->priv_drain_pops++;
            }
            rc = -23; /* push failure keeps precedence, even if prefix drained */
            goto priv_close;
        }
        pushed++;
    }
    for (uint32_t k = 0; k < 4; k++) {
        int prc = gg_pop_timeout(r, 20000000ull);
        if (prc != 1) { rc = -24; goto priv_close; }
        A0_CNT(c, SC2_A0_CNT_OUTPUT_POPS);
        if (c->a0_on) c->priv_drain_pops++;
    }
    if (r->push_idx != r->pop_idx) { rc = -22; goto priv_close; }
    rc = 0;
priv_close:
    {
        uint64_t t3 = A0_T0(c);
        if (c->a0_on) {
            c->priv_drain_fence_ticks += t1 - t0;
            c->priv_drain_fence_cnt++; /* fence ran on every call */
            if (init_executed) {
                c->priv_drain_init_ticks += t2 - t1;
                c->priv_drain_init_cnt++;
            }
            c->priv_drain_ticks += t3 - t0;
            c->a0_ticks[SC2_A0_GEMV_OUTSYNC] += t3 - t0;
        }
        if (rc < 0) {
            if (atomic_load_explicit(&c->priv_drain_fail_rc,
                                     memory_order_relaxed) == 0)
                atomic_store_explicit(&c->priv_drain_fail_rc, rc,
                                      memory_order_relaxed);
            atomic_store_explicit(&c->priv_drain_unconfirmed, 1,
                                  memory_order_release);
            c->fault_terminal = 1;
            atomic_fetch_add(&c->gemv_bad, 1);
        }
        return rc;
    }
#endif
}
#endif /* SC2_A0_PRIV_BENCH */
static int sc2_prep_once_vtcm(struct sc2_ctx *c, const float *in,
                              const float *gamma, float *out_y,
                              uint32_t K, uint32_t *bits_out, uint8_t **tmp_out)
{
    uint64_t need_max = 0;
    uint32_t Rs[3] = { SC2_DQ, SC2_DKV, SC2_DKV };
    for (int j = 0; j < 3; j++) {
        uint64_t nd = sc2_gemv_need_for(c, c->mode, Rs[j], K);
        if (nd > need_max) need_max = nd;
    }
    uint64_t act_bytes = gemv_kernels_tiled_act_bytes(c->mode, K);
    uint64_t tmp_off = (need_max + 127ull) & ~127ull;
    if (tmp_off + act_bytes > c->vtcm_size) return -81;
    uint8_t *tmp = c->vtcm_base + tmp_off;
    const uint32_t cls = (c->mode == SC2_MODE_Q40) ? 1u : 5u;
    uint32_t bits = 0;
    cache_flush_invalidate_all_ctx(c);
    uint64_t pt0 = A0_T0(c);
    int32_t rc = w2_prep_rmsnorm_fold(in, gamma, tmp, K, cls, SC2_EPS, out_y, &bits);
    A0_ADD(c, SC2_A0_PREP_FOLD, pt0);
    A0_CNT(c, SC2_A0_CNT_FOLDS);
    if (rc != 0) { atomic_fetch_add(&c->gemv_bad, 1); return -82; }
    *bits_out = bits;
    *tmp_out = tmp;
    return 0;
}
static int sc2_gemv_from_tmp(struct sc2_ctx *c, uint32_t desc_idx,
                             const uint8_t *tmp_act,
                             float *out_f32, const float *resid_tensor,
                             uint32_t bits, uint32_t *argmax_out)
{
    const struct sc2_arena_header *h = c->hdr;
    if (desc_idx >= h->n_desc) return SC2_ST_MODE_GUARD;
    const struct sc2_desc *d = &h->desc[desc_idx];
    uint32_t eR = 0, eK = 0;
    sc2_expect_shape(desc_idx, h->n_layer, &eR, &eK);
    if (d->mode != c->mode || d->R != eR || d->K != eK) return SC2_ST_MODE_GUARD;
    struct eng_gemv_cfg g;
    memset(&g, 0, sizeof(g));
    g.mode = d->mode; g.R = d->R; g.K = d->K;
    g.blob = c->arena + d->blob_off; g.out = (uint8_t *)out_f32;
    if (c->mode == SC2_MODE_Q40) {
        g.resid_mode = 2;
        g.resid = resid_tensor ? resid_tensor : (const float *)(c->arena + h->zero_off);
        memcpy(&g.resid_scale, &bits, 4);
    } else if (resid_tensor) {
        g.resid_mode = 1; g.resid = resid_tensor;
    }
    g.argmax_out = argmax_out;
    uint32_t rows_per = d->R / c->nth;
    uint8_t *act_lo = c->vtcm_base + eng_act_off(c, g.mode, g.K, rows_per);
    memcpy(act_lo, tmp_act, (size_t)gemv_kernels_tiled_act_bytes(g.mode, g.K));
    return eng_gemv_run(c, &g, NULL);
}
static int sc2_qkv_fused(struct sc2_ctx *c, uint32_t L, const float *in,
                         const float *gamma, float *out_y,
                         float *q, float *k, float *v)
{
    uint32_t bits = 0; uint8_t *tmp = NULL;
    int rc = sc2_prep_once_vtcm(c, in, gamma, out_y, SC2_D_MODEL, &bits, &tmp);
    if (rc) return rc;
    rc = sc2_gemv_from_tmp(c, SC2_DESC_L(L, SC2_DK_Q), tmp, q, NULL, bits, NULL);
    if (rc) return rc;
    rc = sc2_gemv_from_tmp(c, SC2_DESC_L(L, SC2_DK_K), tmp, k, NULL, bits, NULL);
    if (rc) return rc;
    return sc2_gemv_from_tmp(c, SC2_DESC_L(L, SC2_DK_V), tmp, v, NULL, bits, NULL);
}

/* ---------------- KV arena (WP-B1, bf16 default arm) ---------------- */
/* bf16 round-to-nearest-even pack (scalar pack -> HVX store, the W7/E5
 * append idiom; production epilogue fusion into GEMV accumulators is a
 * later optimization and is NOT claimed here). */
static inline uint16_t sc2_f32_to_bf16_rne(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float sc2_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}
typedef HVX_Vector sc2_vvec1 __attribute__((aligned(1), may_alias));
static inline HVX_Vector sc2_vload(const void *p) { return *(const sc2_vvec1 *)p; }
static inline void sc2_vstore(void *p, HVX_Vector v) { *(sc2_vvec1 *)p = v; }
/* bf16 row (256B) -> 4 f32 vecs in P order [ev0,ev1,od0,od1] (W7 idiom):
 * out0=evens dims0..62, out1=evens 64..126, out2=odds 0..63, out3=odds 64..127. */
static void sc2_load_bf16_row_p(const uint8_t *p, HVX_Vector out[4]) {
    HVX_Vector hi16 = Q6_V_vsplat_R(0x0000FFFF);
    HVX_Vector w0 = sc2_vload(p), w1 = sc2_vload(p + 128);
    out[0] = Q6_Vw_vasl_VwR(Q6_V_vand_VV(w0, hi16), 16);
    out[2] = Q6_V_vand_VV(w0, Q6_V_vsplat_R((int32_t)0xFFFF0000));
    out[1] = Q6_Vw_vasl_VwR(Q6_V_vand_VV(w1, hi16), 16);
    out[3] = Q6_V_vand_VV(w1, Q6_V_vsplat_R((int32_t)0xFFFF0000));
}
static inline HVX_Vector sc2_vtree_sum(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 4));
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 64));
    return v;
}
static float sc2_vhsum_tree(HVX_Vector v) {
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = sc2_vtree_sum(v);
    return tmp[0];
}
/* Append one token's K/V for (layer,kv) into the bf16 planes: direct
 * HVX stores of packed rows + targeted clean of exactly the two
 * appended rows (256B each). Sets the block-table bitmap bit. The
 * block table is the ONLY path used to locate rows (staged barrier:
 * a future A/B/A' freeze changes table offsets, not this logic). */
static int sc2_kv_append(struct sc2_ctx *c, uint32_t layer, uint32_t kv,
                         uint32_t pos, const float *kvec, const float *vvec)
{
    const struct sc2_arena_header *h = c->hdr;
    struct sc2_kv_block *tab = (struct sc2_kv_block *)(c->arena + h->kv_table_off);
    const uint32_t blk = pos / SC2_KV_BLOCK_TOKENS;
    const uint32_t idx = (layer * SC2_N_KV_HEAD + kv) * SC2_KV_BLOCKS_PER_HEAD + blk;
    if (idx >= h->n_kv_blocks) return SC2_ST_KV_TYPE;
    struct sc2_kv_block *b = &tab[idx];
    if (b->layer != layer || b->kv_head != kv || b->pos_lo != blk * SC2_KV_BLOCK_TOKENS)
        return SC2_ST_KV_TYPE;
    if (b->type_k != SC2_KV_BF16 || b->type_v != SC2_KV_BF16)
        return SC2_ST_KV_TYPE; /* q8 flag-gated / q4 not built: refuse */
    uint16_t tmp[SC2_HEAD_DIM] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < SC2_HEAD_DIM; i++) tmp[i] = sc2_f32_to_bf16_rne(kvec[i]);
    uint8_t *kdst = c->arena + b->k_plane_off + (pos - b->pos_lo) * (SC2_HEAD_DIM * 2);
    sc2_vstore(kdst, sc2_vload(tmp));
    sc2_vstore(kdst + 128, sc2_vload(tmp + 64));
    { uint64_t ct0 = A0_T0(c); qurt_mem_cache_clean((qurt_addr_t)kdst, 256, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); A0_ADD(c, SC2_A0_SUB_FLUSH_TARGETED, ct0); A0_CNT(c, SC2_A0_CNT_FLUSH_TARGETED); }
    for (uint32_t i = 0; i < SC2_HEAD_DIM; i++) tmp[i] = sc2_f32_to_bf16_rne(vvec[i]);
    uint8_t *vdst = c->arena + b->v_plane_off + (pos - b->pos_lo) * (SC2_HEAD_DIM * 2);
    sc2_vstore(vdst, sc2_vload(tmp));
    sc2_vstore(vdst + 128, sc2_vload(tmp + 64));
    { uint64_t ct0 = A0_T0(c); qurt_mem_cache_clean((qurt_addr_t)vdst, 256, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); A0_ADD(c, SC2_A0_SUB_FLUSH_TARGETED, ct0); A0_CNT(c, SC2_A0_CNT_FLUSH_TARGETED); }
    b->bitmap |= (1u << (pos - b->pos_lo));
    { uint64_t ct0 = A0_T0(c); qurt_mem_cache_clean((qurt_addr_t)b, sizeof(*b), QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); A0_ADD(c, SC2_A0_SUB_FLUSH_TARGETED, ct0); A0_CNT(c, SC2_A0_CNT_FLUSH_TARGETED); }
    return 0;
}
/* Grouped single-pass online-softmax decode attention for one layer.
 * Per kv-head group: Q heads (group=2) pre-permuted to P order once;
 * KV blocks (16 pos) DMA'd DDR->VTCM once per group; per token in
 * block, both Q heads share the widened K/V rows; online rescaling
 * (m/l/acc) per head. HVX bf16-widen dot (tree reduce) and PV FMAs. */
static int sc2_attention_grouped(struct sc2_ctx *c, uint32_t layer,
                                 uint32_t pos, const float *q, float *attn_out)
{
    const struct sc2_arena_header *h = c->hdr;
    const float scale = 0.08838834764831845f; /* 1/sqrt(128) */
    const float log2e = 1.4426950408889634f;
    /* VTCM scratch (temporally disjoint from GEMV buffers, which are
     * dead between GEMV calls): K/V block bufs + qP/accP per head. */
    uint8_t *scr = c->vtcm_base;
    /* Macro-ized sizes (value-identical at HD=128/GROUP=2, the asserted
     * scope above): KV row = HD bf16 = HD*2 bytes; qP/accP = GROUP*HD
     * floats each. */
    uint8_t *kbuf = scr;                                   /* BLOCK*HD*2 B */
    uint8_t *vbuf = scr + SC2_KV_BLOCK_TOKENS * SC2_HEAD_DIM * 2;
    float *qP = (float *)(scr + 2 * SC2_KV_BLOCK_TOKENS * SC2_HEAD_DIM * 2);
    float *accP = (float *)(scr + 2 * SC2_KV_BLOCK_TOKENS * SC2_HEAD_DIM * 2 +
                            SC2_GQA_GROUP * SC2_HEAD_DIM * 4);
    if ((uint64_t)(2 * SC2_KV_BLOCK_TOKENS * SC2_HEAD_DIM * 2 +
                   2 * SC2_GQA_GROUP * SC2_HEAD_DIM * 4) > c->vtcm_size)
        return -61;
    struct sc2_kv_block *tab = (struct sc2_kv_block *)(c->arena + h->kv_table_off);
    for (uint32_t kv = 0; kv < SC2_N_KV_HEAD; kv++) {
        uint32_t hh0 = kv * SC2_GQA_GROUP;
        /* permute both Q heads to P order: [ev0,ev1,od0,od1] chunks */
        for (uint32_t g = 0; g < SC2_GQA_GROUP; g++) {
            const float *qh = q + (hh0 + g) * SC2_HEAD_DIM;
            float *qp = qP + g * SC2_HEAD_DIM;
            for (uint32_t i = 0; i < 32; i++) qp[i] = qh[2 * i];
            for (uint32_t i = 0; i < 32; i++) qp[32 + i] = qh[64 + 2 * i];
            for (uint32_t i = 0; i < 32; i++) qp[64 + i] = qh[2 * i + 1];
            for (uint32_t i = 0; i < 32; i++) qp[96 + i] = qh[64 + 2 * i + 1];
            for (uint32_t i = 0; i < SC2_HEAD_DIM; i++) accP[g * SC2_HEAD_DIM + i] = 0.0f;
        }
        float m[SC2_GQA_GROUP]; float l[SC2_GQA_GROUP];
        for (uint32_t g = 0; g < SC2_GQA_GROUP; g++) { m[g] = -1.0e30f; l[g] = 0.0f; }
        uint32_t nblk = (pos + 1 + SC2_KV_BLOCK_TOKENS - 1) / SC2_KV_BLOCK_TOKENS;
        for (uint32_t blk = 0; blk < nblk; blk++) {
            uint32_t idx = (layer * SC2_N_KV_HEAD + kv) * SC2_KV_BLOCKS_PER_HEAD + blk;
            struct sc2_kv_block *b = &tab[idx];
            if (b->type_k != SC2_KV_BF16 || b->type_v != SC2_KV_BF16) return SC2_ST_KV_TYPE;
            uint32_t lo = blk * SC2_KV_BLOCK_TOKENS;
            uint32_t cnt = pos + 1 - lo; if (cnt > SC2_KV_BLOCK_TOKENS) cnt = SC2_KV_BLOCK_TOKENS;
            /* validity comes from the bitmap, not cursor arithmetic */
            for (uint32_t t = 0; t < cnt; t++)
                if (!(b->bitmap & (1u << t))) return SC2_ST_KV_TYPE;
            uint64_t dt0 = A0_T0(c);
            dma_ring *r = gg_ring_init(c->ringmem, 256);
            if (!gg_push(r, (dma_addr_t)(uintptr_t)kbuf,
                         (dma_addr_t)(uintptr_t)(c->arena + b->k_plane_off),
                         (size_t)cnt * SC2_HEAD_DIM * 2)) { A0_ADD(c, SC2_A0_SUB_ATTN_DMA, dt0); return -62; }
            if (!gg_push(r, (dma_addr_t)(uintptr_t)vbuf,
                         (dma_addr_t)(uintptr_t)(c->arena + b->v_plane_off),
                         (size_t)cnt * SC2_HEAD_DIM * 2)) { A0_ADD(c, SC2_A0_SUB_ATTN_DMA, dt0); return -63; }
            if (gg_pop_timeout(r, 20000000ull) < 0) { A0_ADD(c, SC2_A0_SUB_ATTN_DMA, dt0); return -64; }
            if (gg_pop_timeout(r, 20000000ull) < 0) { A0_ADD(c, SC2_A0_SUB_ATTN_DMA, dt0); return -65; }
            A0_ADD(c, SC2_A0_SUB_ATTN_DMA, dt0);
            A0_CNT(c, SC2_A0_CNT_ATTN_DMA_POPS); A0_CNT(c, SC2_A0_CNT_ATTN_DMA_POPS);
            for (uint32_t t = 0; t < cnt; t++) {
                HVX_Vector kvv[SC2_HEAD_DIM / 32], vvv[SC2_HEAD_DIM / 32];
                sc2_load_bf16_row_p(kbuf + (size_t)t * SC2_HEAD_DIM * 2, kvv);
                sc2_load_bf16_row_p(vbuf + (size_t)t * SC2_HEAD_DIM * 2, vvv);
                for (uint32_t g = 0; g < SC2_GQA_GROUP; g++) {
                    const float *qp = qP + g * SC2_HEAD_DIM;
                    float acc = 0.0f;
                    for (uint32_t chunk = 0; chunk < SC2_HEAD_DIM / 32; chunk++) {
                        HVX_Vector qv = sc2_vload(qp + chunk * 32);
                        HVX_Vector pr = Q6_Vsf_vmpy_VsfVsf(qv, kvv[chunk]);
                        acc += sc2_vhsum_tree(pr);
                    }
                    float s = acc * scale;
                    float p;
                    if (s > m[g]) {
                        float alpha = (l[g] == 0.0f) ? 0.0f
                            : elem_exp2_f32((m[g] - s) * log2e);
                        HVX_Vector av = elem_splatf(alpha);
                        float *ap = accP + g * SC2_HEAD_DIM;
                        for (uint32_t chunk = 0; chunk < SC2_HEAD_DIM / 32; chunk++) {
                            HVX_Vector a0 = sc2_vload(ap + chunk * 32);
                            sc2_vstore(ap + chunk * 32, Q6_Vsf_vmpy_VsfVsf(a0, av));
                        }
                        l[g] *= alpha; m[g] = s; p = 1.0f;
                    } else {
                        p = elem_exp2_f32((s - m[g]) * log2e);
                    }
                    l[g] += p;
                    HVX_Vector pv = elem_splatf(p);
                    float *ap = accP + g * SC2_HEAD_DIM;
                    for (uint32_t chunk = 0; chunk < SC2_HEAD_DIM / 32; chunk++) {
                        HVX_Vector a0 = sc2_vload(ap + chunk * 32);
                        sc2_vstore(ap + chunk * 32,
                            Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(pv, vvv[chunk])));
                    }
                }
            }
        }
        for (uint32_t g = 0; g < SC2_GQA_GROUP; g++) {
            float inv_l = (l[g] > 0.0f) ? elem_recip_f32(l[g]) : 0.0f;
            const float *ap = accP + g * SC2_HEAD_DIM;
            float *oh = attn_out + (hh0 + g) * SC2_HEAD_DIM;
            for (uint32_t i = 0; i < 32; i++) oh[2 * i] = ap[i] * inv_l;
            for (uint32_t i = 0; i < 32; i++) oh[64 + 2 * i] = ap[32 + i] * inv_l;
            for (uint32_t i = 0; i < 32; i++) oh[2 * i + 1] = ap[64 + i] * inv_l;
            for (uint32_t i = 0; i < 32; i++) oh[64 + 2 * i + 1] = ap[96 + i] * inv_l;
        }
    }
    return 0;
}

/* ---------------- N-layer synthetic forward (WP-B1/B2) ---------------- */
/* After every pooled GEMV: abort the token immediately on error or if
 * the HVX lock is no longer held (timeout/relock-fail arms return
 * lock_held=0 -- never run more HVX work, never unlock). Sequential
 * tokens pass lock_held=NULL and skip the second check. */
static inline int graph_gemv_check(int rc, int *lock_held)
{
    if (rc) return rc;
    if (lock_held && !*lock_held) return -22;
    return 0;
}
static int sc2_compute_token(struct sc2_ctx *c, uint32_t token, uint32_t pos,
                             uint32_t flags, struct sc2_rsp *rsp,
                             int *lock_held)
{
    const struct sc2_arena_header *h = c->hdr;
    const uint8_t *A = c->arena;
    float *x = (float *)(A + h->x_off);
    const float *emb = (const float *)(A + h->emb_off);
    const float *out_norm = (const float *)(A + h->out_norm_off);
    const float *trig = (const float *)(A + h->trig_off); /* [pos][cos|sin][64] */
    int rc;
#if defined(SC2_A0_PRIV_BENCH)
    /* A0-PRIV-R1 bench (seq only, arm-latched): per-token equality
     * recompute refuses a stale latch loudly BEFORE the entry
     * flush touches any buffer (hdr/vtcm_size are ctx-immutable,
     * set once at session init -- the hdr_gen substitute proof). */
    const int priv = c->priv_on ? 1 : 0;
    if (priv && vt_interm_off(c) != (uint64_t)c->priv_off)
        return SC2_ST_MODE_GUARD;
#else
    const int priv = 0;
#endif
    cache_flush_invalidate_all_ctx(c);
    /* embedding gather on-DSP (host gather is debug/oracle only) */
    memcpy((void *)(A + h->stage_emb_off), emb + (size_t)token * SC2_D_MODEL,
           SC2_D_MODEL * sizeof(float));
    memcpy(x, emb + (size_t)token * SC2_D_MODEL, SC2_D_MODEL * sizeof(float));
    const float *cur = x;
    /* O1 QKV reuse (opt-in SC2_FLAG_A0_QKVREUSE bit13, default off):
     * Q's fold stages act_lo once and returns its prep bits here;
     * K/V kind 2 reuse both. Token-scope so the disposable NEGCTRL
     * build can carry stale bits across layers (normal builds rewrite
     * it at every Q fold before any kind-2 read). */
    const int qkvreuse = (flags & SC2_FLAG_A0_QKVREUSE) != 0;
    /* VT-UP1D (opt-in SC2_FLAG_A0_VTOUT bit14, default off): UP
     * stores direct-VTCM, swiglu reads VTCM, one bulk drain/layer
     * materializes DDR up. Token-scope flag (SUBMIT refuses VT in
     * combination with gateup/qkvreuse/skip-postattn, so act_kind
     * at UP stays 0 under VT). */
    const int vtout = (flags & SC2_FLAG_A0_VTOUT) != 0;
    /* DEFER-UP1 (opt-in SC2_FLAG_A0_DEFER bit15, default off):
     * UP GEMV only, sequential only (SUBMIT refuses pooled/gateup/
     * qkvreuse/vtout/skip-postattn/probe with it). Kernel strips and
     * argmax stay inline; per-strip output pushes move to one
     * same-ring batch at eng_gemv_run end (see there). */
    const int defer = (flags & SC2_FLAG_A0_DEFER) != 0;
    uint32_t attn_bits = 0;
    for (uint32_t L = 0; L < h->n_layer; L++) {
        float *xn   = (float *)(A + h->xn_off[L]);
        float *xn2  = (float *)(A + h->xn2_off[L]);
        float *x1   = (float *)(A + h->x1_off[L]);
        float *x2   = (float *)(A + h->x2_off[L]);
        float *q    = (float *)(A + h->q_off[L]);
        float *k    = (float *)(A + h->k_off[L]);
        float *v    = (float *)(A + h->v_off[L]);
        float *attn = (float *)(A + h->attn_off[L]);
#if defined(SC2_A0_PRIV_BENCH)
        if (priv) {
            /* Type-major mirrors retained to token end:
             * [q:NL*4*DQ][k:NL*4*DKV][v:NL*4*DKV][attn:NL*4*DQ]
             * at vtcm_base+priv_off (128-aligned segments in the
             * acceptance shapes; setter validated contiguity). */
            uint8_t *pb = c->vtcm_base + (uint64_t)c->priv_off;
            const uint64_t qs = (uint64_t)h->n_layer * 4ull * SC2_DQ;
            const uint64_t ks = (uint64_t)h->n_layer * 4ull * SC2_DKV;
            q    = (float *)(pb + (uint64_t)L * 4ull * SC2_DQ);
            k    = (float *)(pb + qs + (uint64_t)L * 4ull * SC2_DKV);
            v    = (float *)(pb + qs + ks + (uint64_t)L * 4ull * SC2_DKV);
            attn = (float *)(pb + qs + 2ull * ks +
                             (uint64_t)L * 4ull * SC2_DQ);
        }
#endif
        float *gate = (float *)(A + h->gate_off[L]);
        float *up   = (float *)(A + h->up_off[L]);
        float *swi  = (float *)(A + h->swi_off[L]);
        const float *attn_norm = (const float *)(A + h->attn_norm_off[L]);
        const float *ffn_norm  = (const float *)(A + h->ffn_norm_off[L]);
        uint32_t dQ = SC2_DESC_L(L, SC2_DK_Q), dK = SC2_DESC_L(L, SC2_DK_K);
        uint32_t dV = SC2_DESC_L(L, SC2_DK_V), dO = SC2_DESC_L(L, SC2_DK_O);
        uint32_t dG = SC2_DESC_L(L, SC2_DK_GATE), dU = SC2_DESC_L(L, SC2_DK_UP);
        uint32_t dD = SC2_DESC_L(L, SC2_DK_DOWN);
        /* D9 decision (WP-B4, canonical eng-sc2-host logs): fused QKV
         * with safe VTCM-tmp staging measured SLOWER than separate
         * (fused/separate wall 5.46x @702 / 3.05x @628 gate arms), so
         * the shipped graph is SEPARATE per the D9 rule. The fused
         * helper (sc2_qkv_fused) remains bench-only. Earlier variants
         * (act_q-staged faster-but-unverified; DDR-staged slower) are
         * uncommitted development observations -- see the measurements WP-B4. */
        /* O1 QKV once-only reuse (above): Q/K/V fold the IDENTICAL
         * input (cur) with the IDENTICAL gamma (attn_norm) at
         * identical mode/K, so Q's fold stages act_lo once, writes
         * xn and the prep bits; K/V reuse that staged act + carried
         * bits (628 scale) via act_kind 2. The SUBMIT bit13 check
         * proves the Q and K/V act_lo offsets identical (K-only wb
         * for 702/628) and bounded before the token runs. The
         * prepped flush still runs for K/V (kind 2 keeps it); only
         * the read-only graph_gemv_check sits between the calls. */
        int q_kind = 0;
#if defined(SC2_A0_QKVREUSE_NEGCTRL) && SC2_A0_QKVREUSE_NEGCTRL == 1
        /* Disposable NEGCTRL build ONLY (never shipped): at L>0 skip
         * the Q fold and reuse the stale act_lo/bits via kind 2 for
         * the whole trio. The harness MUST detect this (Tier-3
         * mism_stage>0) or the reuse-site evidence is void. */
        if (qkvreuse && L > 0) q_kind = 2;
#endif
        /* PRIV construction (single site): priv => out_f32=NULL,
         * out_vtcm=priv slot, defer_out=0; stock => DDR slot. */
        rc = eng_graph_gemv(c, dQ, q_kind, cur, attn_norm, xn,
                            priv ? NULL : q, NULL, NULL, lock_held,
                            qkvreuse ? &attn_bits : NULL, priv ? q : NULL, 0u);
        rc = graph_gemv_check(rc, lock_held);
        if (rc) return rc;
        rc = eng_graph_gemv(c, dK, qkvreuse ? 2 : 0, cur, attn_norm, NULL,
                            priv ? NULL : k, NULL, NULL, lock_held,
                            qkvreuse ? &attn_bits : NULL, priv ? k : NULL, 0u);
        rc = graph_gemv_check(rc, lock_held);
        if (rc) return rc;
        rc = eng_graph_gemv(c, dV, qkvreuse ? 2 : 0, cur, attn_norm, NULL,
                            priv ? NULL : v, NULL, NULL, lock_held,
                            qkvreuse ? &attn_bits : NULL, priv ? v : NULL, 0u);
        rc = graph_gemv_check(rc, lock_held);
        if (rc) return rc;
        /* A0-cache NEGCTRL-2 (disposable builds only): B-flag tokens
         * skip this load-bearing post-QKV flush, so RoPE may read stale
         * q/k. The harness must detect it (mism_stage>0) or E1 evidence
         * is void. A-flag tokens keep the flush (clean capture). */
#if defined(SC2_A0_CACHE_NEGCTRL) && SC2_A0_CACHE_NEGCTRL == 2
        if (!(flags & SC2_FLAG_A0_SKIP_POSTATN))
            cache_flush_invalidate_all_ctx(c);
#else
        if (priv)
            atomic_thread_fence(memory_order_acq_rel); /* F1 post-QKV (post-dates V GEMV: covers q/k/v->RoPE and v->append) */
        else
            cache_flush_invalidate_all_ctx(c);
#endif
#if defined(SC2_A0_CACHE_NEGCTRL) && SC2_A0_CACHE_NEGCTRL == 3
        /* A0-cache E1-R NC3a (disposable builds only): B-flag tokens
         * poison q/k/v AFTER the retained post-QKV flush, immediately
         * before RoPE. Wrong-data seed ONLY -- explicitly NOT a
         * stale-read control (post-QKV retained; Gate S is the sole
         * stale witness). Harness must detect mism_stage>0 at
         * q_postrope/k_postrope(/v) + logits vs the clean A capture. */
        if (flags & SC2_FLAG_A0_SKIP_POSTATN) {
            memset(q, 0xAB, (size_t)SC2_DQ * sizeof(float));
            memset(k, 0xAB, (size_t)SC2_DKV * sizeof(float));
            memset(v, 0xAB, (size_t)SC2_DKV * sizeof(float));
        }
#endif
        if (flags & SC2_FLAG_TRIG_SELFTRIG) {
            const float *freq = (const float *)(A + h->guard_freq_off);
            int32_t erc = elem_rope_apply_selftrig_f32(q, SC2_N_HEAD, SC2_HEAD_DIM, freq, pos);
            if (erc) return SC2_ST_POS_LIMIT;
            erc = elem_rope_apply_selftrig_f32(k, SC2_N_KV_HEAD, SC2_HEAD_DIM, freq, pos);
            if (erc) return SC2_ST_POS_LIMIT;
        } else {
            /* trig layout [pos][cos(HD/2)|sin(HD/2)]: stride HD floats
             * (= 2*(HD/2)), sin half at +HD/2 (value-identical at 128) */
            const float *ct = trig + (size_t)pos * SC2_HEAD_DIM;
            const float *st = ct + SC2_HEAD_DIM / 2;
            elem_rope_apply_table(q, SC2_N_HEAD, SC2_HEAD_DIM, ct, st);
            elem_rope_apply_table(k, SC2_N_KV_HEAD, SC2_HEAD_DIM, ct, st);
        }
        if (priv)
            atomic_thread_fence(memory_order_acq_rel); /* F2 post-RoPE/pre-append */
        else
            cache_flush_invalidate_all_ctx(c);
        for (uint32_t kv = 0; kv < SC2_N_KV_HEAD; kv++) {
            uint64_t vt0 = A0_T0(c);
            rc = sc2_kv_append(c, L, kv, pos, k + kv * SC2_HEAD_DIM, v + kv * SC2_HEAD_DIM);
            A0_ADD(c, SC2_A0_KV_APPEND, vt0);
            A0_CNT(c, SC2_A0_CNT_KV_APPEND_CALLS);
            if (rc) return rc;
        }
        if (priv) {
            /* post-append flush retired under PRIV: bitmap is
             * same-thread coherent and targeted cleans publish the
             * planes (no replacement fence at this site). */
        } else
            cache_flush_invalidate_all_ctx(c);
        {
            uint64_t at0 = A0_T0(c);
            rc = sc2_attention_grouped(c, L, pos, q, attn);
            A0_ADD(c, SC2_A0_ATTN, at0);
            A0_CNT(c, SC2_A0_CNT_ATTN_CALLS);
        }
        if (rc) return rc;
#if defined(SC2_A0_PRIV_BENCH) && defined(SC2_A0_PRIV_NEGCTRL) && SC2_A0_PRIV_NEGCTRL == 4
        /* Disposable NC-P4 build ONLY: wrong-data seed on the priv
         * attn slot at the O boundary (post-attention rc-check,
         * before F3/O). Drained 0xAB attn words themselves count
         * in poison_left (= NL*DQ exactly). Never shipped. */
        if (priv) memset(attn, 0xAB, (size_t)SC2_DQ * sizeof(float));
#endif
#if defined(SC2_A0_CACHE_NEGCTRL) && SC2_A0_CACHE_NEGCTRL == 1
        /* A0-cache NEGCTRL-1 (disposable builds only): B-flag tokens
         * corrupt attn after attention, before the O call. The harness
         * must detect it (mism_stage>0 vs the clean A capture). */
        if (flags & SC2_FLAG_A0_SKIP_POSTATN)
            memset(attn, 0xAB, (size_t)SC2_DQ * sizeof(float));
        else
            cache_flush_invalidate_all_ctx(c);
#else
        /* E1: skip only this duplicate post-attention flush. The
         * identical flush in eng_gemv_prepped (:1182) still runs
         * unconditionally immediately before the O prep reads attn.
         * PRIV: F3 fence replaces it (priv x bit11 refused at
         * SUBMIT, so the two conditionals never interact). */
        if (priv)
            atomic_thread_fence(memory_order_acq_rel); /* F3 post-attention/pre-O */
        else if (!(flags & SC2_FLAG_A0_SKIP_POSTATN))
            cache_flush_invalidate_all_ctx(c);
#endif
        rc = eng_graph_gemv(c, dO, 1, attn, NULL, NULL, x1, cur, NULL, lock_held, NULL, NULL, 0u);
        rc = graph_gemv_check(rc, lock_held);
        if (rc) return rc;
        /* Phase-2A gate/up (opt-in SC2_FLAG_A0_GATEUP, default off):
         * gate and up fold the IDENTICAL input (x1) with the IDENTICAL
         * gamma (ffn_norm) at identical mode/K/rows_per, so gate's
         * fold stages act_lo once and writes xn2 + prep bits; up then
         * reuses that staged act and the carried bits (628 scale)
         * via act_kind 2. (QKV sharing is the separate O1 bit13 path
         * above; the two are sequential and combinable.) The prepped
         * flush still runs for up (kind 2 keeps it). */
        const int gateup = (flags & SC2_FLAG_A0_GATEUP) != 0;
        uint32_t ffn_bits = 0;
        rc = eng_graph_gemv(c, dG, 0, x1, ffn_norm, xn2, gate, NULL, NULL,
                            lock_held, gateup ? &ffn_bits : NULL, NULL, 0u);
        rc = graph_gemv_check(rc, lock_held);
        if (rc) return rc;
        /* VT-UP1D pilot consumer site: the ONLY non-NULL out_vtcm
         * call. No GEMV intervenes between UP return and swiglu
         * (flush only, kept). Fence -> swiglu(VTCM) -> bulk drain
         * to the poisoned DDR up slot -> DOWN (unchanged). */
        float *up_vtcm = vtout ?
            (float *)(c->vtcm_base + vt_interm_off(c)) : NULL;
        rc = eng_graph_gemv(c, dU, vtout ? 0 : (gateup ? 2 : 0), x1, ffn_norm, NULL, up,
                            NULL, NULL, lock_held,
                            vtout ? NULL : (gateup ? &ffn_bits : NULL),
                            up_vtcm, defer ? 1u : 0u);
        rc = graph_gemv_check(rc, lock_held);
        if (rc) return rc;
        cache_flush_invalidate_all_ctx(c);
        /* A0-vtresid pricing (stats v5): s0..s1 prices the consumer
         * fence interval on BOTH arms (stock = empty dummy baseline
         * R: one read + branch); s1..s2 prices elem_swiglu on both
         * arms (signed VT-stock delta = VTCM-vs-DDR load delta).
         * Timing-gated via A0_T0; fence/swiglu statements unchanged. */
        uint64_t s0 = A0_T0(c);
        if (vtout)
            atomic_thread_fence(memory_order_acq_rel);
        uint64_t s1 = A0_T0(c);
        if (c->a0_on) { c->pool_vt_cons_fence_ticks += s1 - s0; c->pool_vt_cons_fence_cnt++; }
        elem_swiglu(gate, vtout ? up_vtcm : up, swi, SC2_FFN_DIM);
        uint64_t s2 = A0_T0(c);
        if (c->a0_on) { c->pool_vt_swiglu_ticks += s2 - s1; c->pool_vt_swiglu_cnt++; }
        if (vtout) {
            rc = vt_capture_drain(c, up_vtcm, up);
            if (rc) return rc;
        }
        rc = eng_graph_gemv(c, dD, 1, swi, NULL, NULL, x2, x1, NULL, lock_held, NULL, NULL, 0u);
        rc = graph_gemv_check(rc, lock_held);
        if (rc) return rc;
        cur = x2;
    }
    uint32_t head_idx = h->n_layer * SC2_DK_NKIND;
    float *xfin = (float *)(A + h->xfin_off);
    uint32_t slot = pos & 1u;
    float *logits = (float *)(A + h->logits_off[slot]);
    rc = eng_graph_gemv(c, head_idx, 0, cur, out_norm, xfin, logits, NULL, &rsp->argmax, lock_held, NULL, NULL, 0u);
    rc = graph_gemv_check(rc, lock_held);
    if (rc) return rc;
#if defined(SC2_A0_PRIV_BENCH)
    if (priv) {
        /* Token-end witness drain on HEAD success only: completes
         * (pops done) before return, hence before the legacy
         * timestamp and the wrapper final flush. */
        rc = priv_drain_token(c);
        if (rc) return rc;
    }
#endif
    rsp->logits_off = h->logits_off[slot];
    return 0;
}

/* ---------------- E6/D9 in-graph benches (WP-B4) ---------------- */
/* E6: DMA DDR->VTCM bounce at queued depth (2/8/32), chunk >=128KiB.
 * re-init ring per packet; push until `depth` outstanding, then
 * pop/push. Returns ticks via rsp->dsp_ticks (packet timing). */
static int sc2_dma_bench(struct sc2_ctx *c, uint32_t depth, uint32_t chunk,
                         uint32_t reps, uint64_t *out_ticks)
{
    const struct sc2_arena_header *h = c->hdr;
    if (depth != 2 && depth != 8 && depth != 32) return SC2_ST_SHAPE_GUARD;
    if (chunk < 128u * 1024) return SC2_ST_SHAPE_GUARD;
    if (reps == 0 || reps > 100000) return SC2_ST_SHAPE_GUARD;
    if ((uint64_t)depth * chunk > c->vtcm_size) return SC2_ST_VTCM_NEED;
    if ((uint64_t)h->dma_src_off + chunk > h->arena_size) return SC2_ST_SHAPE_GUARD;
    if ((uint64_t)h->dma_dst_off + (uint64_t)depth * chunk > h->arena_size) return SC2_ST_SHAPE_GUARD;
    dma_ring *r = gg_ring_init(c->ringmem, 256);
    uint64_t t0 = HAP_perf_get_qtimer_count();
    uint32_t pushed = 0, popped = 0, outstanding = 0;
    while (popped < reps) {
        while (outstanding < depth && pushed < reps) {
            uint32_t s = pushed % depth;
            uint8_t *ddst = c->vtcm_base + (size_t)s * chunk;
            if (!gg_push(r, (dma_addr_t)(uintptr_t)ddst,
                         (dma_addr_t)(uintptr_t)(c->arena + h->dma_src_off),
                         (size_t)chunk)) return -71;
            pushed++; outstanding++;
        }
        if (gg_pop_timeout(r, 20000000ull) < 0) return -72;
        popped++; outstanding--;
    }
    *out_ticks = HAP_perf_get_qtimer_count() - t0 + 1;
    return 0;
}
/* D9: fused-QKV (sc2_qkv_fused, bench-only after WP-B4 measurement)
 * vs separate (prep per GEMV, eng_graph_gemv form -- the shipped
 * graph path). Layer-0 Q/K/V on the current x. */
static int sc2_qkv_bench(struct sc2_ctx *c, uint32_t fused, uint32_t reps)
{
    const struct sc2_arena_header *h = c->hdr;
    const uint8_t *A = c->arena;
    if (reps == 0 || reps > 1000) return SC2_ST_SHAPE_GUARD;
    float *x = (float *)(A + h->x_off);
    const float *gamma = (const float *)(A + h->attn_norm_off[0]);
    float *q = (float *)(A + h->q_off[0]);
    float *k = (float *)(A + h->k_off[0]);
    float *v = (float *)(A + h->v_off[0]);
    uint32_t dQ = SC2_DESC_L(0, SC2_DK_Q), dK = SC2_DESC_L(0, SC2_DK_K), dV = SC2_DESC_L(0, SC2_DK_V);
    int bench_lock_held = 1; /* bench op holds the lock for its whole run;
                                pool_active_cur is 0 here (sequential) */
    for (uint32_t rep = 0; rep < reps; rep++) {
        if (!fused) {
            int rc;
            rc = eng_graph_gemv(c, dQ, 0, x, gamma, NULL, q, NULL, NULL, &bench_lock_held, NULL, NULL, 0u); if (rc) return rc;
            rc = eng_graph_gemv(c, dK, 0, x, gamma, NULL, k, NULL, NULL, &bench_lock_held, NULL, NULL, 0u); if (rc) return rc;
            rc = eng_graph_gemv(c, dV, 0, x, gamma, NULL, v, NULL, NULL, &bench_lock_held, NULL, NULL, 0u); if (rc) return rc;
        } else {
            /* fused = bench-only variant (prep once to VTCM tmp beyond
             * QKV need-max, per-GEMV memcpy stage); shipped graph is
             * separate. Timing includes act-prep sharing. */
            int rc = sc2_qkv_fused(c, 0, x, gamma, NULL, q, k, v);
            if (rc) return rc;
        }
    }
    return 0;
}


/* ---------------- packet worker (E1 callback shape) ---------------- */
static void sc2_process(struct sc2_ctx *c) {
    dspqueue_t q = c->queue;
    uint32_t poll_count = 5;
    while (!atomic_load(&c->killed) && !atomic_load(&c->needs_release)) {
        struct sc2_req req;
        uint32_t r_size = sizeof(req);
        struct dspqueue_buffer dbuf;
        uint32_t n_dbufs = 1, flags = 0;
        memset(&dbuf, 0, sizeof(dbuf));
        memset(&req, 0, sizeof(req));
        int err = dspqueue_read_noblock(q, &flags, n_dbufs, &n_dbufs, &dbuf,
                                        r_size, &r_size, (uint8_t *)&req);
        if (err == AEE_EWOULDBLOCK) {
            if (c->use_callbacks) break;
            if (--poll_count) { qurt_sleep(100); continue; }
            break;
        }
        if (err != 0) { c->last_err = (uint32_t)err; break; }
        poll_count = 5;

        uint64_t t0 = HAP_perf_get_qtimer_count();
        struct sc2_rsp rsp;
        memset(&rsp, 0, sizeof(rsp));
        rsp.seq = req.seq; rsp.op = req.op;
        rsp.argmax = 0xFFFFFFFFu;
        int quit = 0;
        int touched_arena = 0;
        /* A0 arm (opt-in per packet; default off = no brackets). */
        c->a0_on = 0;
        c->pool_active_cur = 0; c->pool_probe_cur = 0;
        c->pool_summary_last = 0; c->pool_wall_last = 0; c->pool_sum_last = 0;
        c->pool_window_last = 0; c->pool_sync_last = 0;
        c->pool_worker_max_last = 0; c->pool_arrived_last = 0;
        c->pool_graph_cur = 0;
        c->pool_agg_wall = 0; c->pool_agg_sum = 0; c->pool_agg_window = 0;
        c->pool_agg_sync = 0; c->pool_agg_worker_max = 0;
        c->pool_agg_arrived = 0; c->pool_agg_pairs = 0; c->pool_agg_count = 0;
        c->pool_agg_badseg = 0; c->pool_agg_active = 0;
        if (req.magic == SC2_MAGIC_PKT && (req.flags & SC2_FLAG_A0_TIMING) &&
            (req.op == SC2_OP_SUBMIT_TOKEN || req.op == SC2_OP_RAW_GEMV)) {
            c->a0_on = 1;
            memset(c->a0_ticks, 0, sizeof(c->a0_ticks));
            memset(c->a0_counts, 0, sizeof(c->a0_counts));
        }

        atomic_fetch_add(&c->packets_seen, 1);
        if (r_size < sizeof(req) || req.magic != SC2_MAGIC_PKT) {
            rsp.status = SC2_ST_BAD_MAGIC; atomic_fetch_add(&c->bad_packets, 1);
        } else {
            int seq_ok = (req.seq == c->expected_seq);
            c->expected_seq++;
            atomic_store(&c->last_seq, req.seq);
#if defined(SC2_A0_PRIV_BENCH)
            if ((c->fault_terminal || priv_unconfirmed(c)) &&
                req.op != SC2_OP_QUIT) {
                rsp.status = SC2_ST_FAULT_TERMINAL; atomic_fetch_add(&c->fault_packets, 1);
            } else if (!seq_ok) {
                rsp.status = SC2_ST_SEQ; atomic_fetch_add(&c->bad_packets, 1);
            } else if (req.op == SC2_OP_QUIT) {
                rsp.status = SC2_ST_OK; quit = 1;
            } else if (c->priv_on && req.op >= 1u && req.op <= 11u &&
                       req.op != SC2_OP_SUBMIT_TOKEN &&
                       req.op != SC2_OP_POOL_STATS &&
                       req.op != SC2_OP_GRAPH_RESET) {
                /* PRIV ON allowlist (bench): only SUBMIT (own
                 * composite), POOL_STATS (own conditional), GRAPH_RESET
                 * and QUIT (handled above) run while latched. Every
                 * other known op (RAW/GUARD_SELFTRIG/FAULT_INJECT/
                 * FOLD_DUMP/DMA_BENCH/QKV_BENCH/VTCM_GUARD) refuses
                 * MODE_GUARD here, before FAULT_INJECT and every
                 * handler, touching no buffer (touched_arena stays 0).
                 * Unknown ops fall through to BAD_OP below. */
                rsp.status = SC2_ST_MODE_GUARD;
                atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#else
            if (c->fault_terminal && req.op != SC2_OP_QUIT) {
                rsp.status = SC2_ST_FAULT_TERMINAL; atomic_fetch_add(&c->fault_packets, 1);
            } else if (!seq_ok) {
                rsp.status = SC2_ST_SEQ; atomic_fetch_add(&c->bad_packets, 1);
            } else if (req.op == SC2_OP_QUIT) {
                rsp.status = SC2_ST_OK; quit = 1;
#endif
            } else if (req.op == SC2_OP_FAULT_INJECT) {
                c->fault_terminal = 1; atomic_fetch_add(&c->fault_packets, 1);
                rsp.status = SC2_ST_FAULT_TERMINAL;
            } else if (req.op == SC2_OP_GRAPH_RESET) {
                /* Bitmap-only KV reset between same-session 16-token
                 * replays: planes untouched (stale rows unread --
                 * attention requires bitmap bits and append ORs the
                 * bit before attention reads the row). Does not reset
                 * tokens_computed / expected_seq / pool_gen_cur.
                 * Unreachable on a faulted session (the fault gate
                 * above answers FAULT_TERMINAL for every non-QUIT op). */
                if (req.flags != 0) {
                    rsp.status = SC2_ST_MODE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    struct sc2_kv_block *tab =
                        (struct sc2_kv_block *)(c->arena + c->hdr->kv_table_off);
                    for (uint32_t i = 0; i < c->hdr->n_kv_blocks; i++)
                        tab[i].bitmap = 0;
                    qurt_mem_cache_clean((qurt_addr_t)tab,
                                         (size_t)c->hdr->n_kv_blocks * sizeof(*tab),
                                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#if defined(SC2_A0_PRIV_BENCH)
                    /* Bench reset clears the priv latch (defence,
                     * not a setter; unconfirmed is never cleared). */
                    c->priv_on = 0; c->priv_off = 0; c->priv_bytes = 0;
#endif
                    rsp.status = SC2_ST_OK;
                    touched_arena = 1;
                }
            } else if (req.op == SC2_OP_SUBMIT_TOKEN) {
                /* Pooled-graph selector (log2 code, see sc2_layout.h):
                 * bit3 pooled, bits4-6 code 0..3 -> active 1/2/4/8,
                 * bits7-10 probe must be 0 on SUBMIT, bit11 = E1
                 * skip-postattn (SC2_FLAG_A0_SKIP_POSTATN), bit12 =
                 * Phase-2A gateup (SC2_FLAG_A0_GATEUP; valid only on
                 * SUBMIT compute, refused with transport/selftrig/
                 * skip-postattn), bit13 = O1 QKV reuse
                 * (SC2_FLAG_A0_QKVREUSE; valid only on SUBMIT compute,
                 * refused with transport/selftrig/skip-postattn and
                 * whenever the Q/K/V act offsets are not identical
                 * and bounded -- checked here pre-token against the
                 * session mode/nth, fail-closed), bit14 = VT-UP1D
                 * direct-VTCM UP (SC2_FLAG_A0_VTOUT; valid only on
                 * SUBMIT compute, refused with transport/selftrig/
                 * skip-postattn/gateup/qkvreuse/probe-bits and on
                 * unproven pilot geometry -- checked pre-token),
                 * bit15 = DEFER-UP1 same-ring deferred push
                 * (SC2_FLAG_A0_DEFER; valid only on SUBMIT compute,
                 * SEQUENTIAL only, refused with transport/selftrig/
                 * skip-postattn/gateup/qkvreuse/vtout/probe-bits/
                 * pooled), bits>=16 refused, pooled+transport/selftrig
                 * refused. RAW literal
                 * encoding is a different op and untouched (its
                 * bits>=12 refusal keeps gateup/qkvreuse off RAW). */
                const uint32_t sub_pooled =
                    (req.flags & SC2_FLAG_A0_POOLED) ? 1u : 0u;
                const uint32_t sub_code =
                    (req.flags >> SC2_A0_POOL_ACTIVE_SHIFT) & 7u;
                const uint32_t sub_probe =
                    (req.flags >> SC2_A0_POOL_PROBE_SHIFT) & 0xFu;
                const uint32_t sub_active = sub_pooled ?
                    sc2_graph_pool_decode_active(sub_code) : 0u;
                const int sub_gateup_ok =
                    !(req.flags & SC2_FLAG_A0_GATEUP) ||
                    !(req.flags & (SC2_FLAG_TRANSPORT_ONLY |
                                   SC2_FLAG_TRIG_SELFTRIG |
                                   SC2_FLAG_A0_SKIP_POSTATN));
                const int sub_qkvreuse_ok =
                    !(req.flags & SC2_FLAG_A0_QKVREUSE) ||
                    !(req.flags & (SC2_FLAG_TRANSPORT_ONLY |
                                   SC2_FLAG_TRIG_SELFTRIG |
                                   SC2_FLAG_A0_SKIP_POSTATN));
                /* O1 precondition (fail-closed, pre-token): Q and K/V
                 * must stage into the IDENTICAL act_lo. Same mode/K
                 * (D_MODEL) by construction; rows_per differs
                 * (DQ vs DKV) so equality holds only where wb/sb are
                 * rows-independent (702/628). Also require the shared
                 * act span bounded inside VTCM. Any failure refuses
                 * bit13 with MODE_GUARD below, touching no buffer. */
                const int sub_qkvreuse_geom_ok =
                    !(req.flags & SC2_FLAG_A0_QKVREUSE) ||
                    (eng_act_off(c, c->mode, SC2_D_MODEL,
                                 SC2_DQ / c->nth) ==
                     eng_act_off(c, c->mode, SC2_D_MODEL,
                                 SC2_DKV / c->nth) &&
                     eng_act_off(c, c->mode, SC2_D_MODEL,
                                 SC2_DQ / c->nth) +
                     gemv_kernels_tiled_act_bytes(c->mode, SC2_D_MODEL) +
                     4096ull <= (uint64_t)c->vtcm_size);
                /* VT-UP1D (bit14): isolated v1 -- refused with
                 * transport/selftrig/skip-postattn (no E1 smuggle),
                 * gateup/qkvreuse (no reuse combination), or any
                 * nonzero probe bits. */
                const int sub_vtout_ok =
                    !(req.flags & SC2_FLAG_A0_VTOUT) ||
                    (!(req.flags & (SC2_FLAG_TRANSPORT_ONLY |
                                    SC2_FLAG_TRIG_SELFTRIG |
                                    SC2_FLAG_A0_SKIP_POSTATN |
                                    SC2_FLAG_A0_GATEUP |
                                    SC2_FLAG_A0_QKVREUSE)) &&
                     sub_probe == 0);
                /* VT geometry (fail-closed, pre-token): UP rows_per
                 * %32==0 (no vtmp tail spill into a neighbour slice)
                 * and the disjoint tail fits the acquired VTCM. */
                const int sub_vtout_geom_ok =
                    !(req.flags & SC2_FLAG_A0_VTOUT) ||
                    ((SC2_FFN_DIM / c->nth) % 32u == 0 &&
                     vt_interm_off(c) + 4ull * SC2_FFN_DIM + 128ull <=
                         (uint64_t)c->vtcm_size);
                /* DEFER-UP1 (bit15): seq UP only -- refused with
                 * transport/selftrig/skip-postattn (no E1 smuggle),
                 * gateup/qkvreuse (no reuse combination), vtout
                 * (mutually exclusive mechanisms), any nonzero probe
                 * bits, or the pooled selector (no pooled scope). */
                const int sub_defer_ok =
                    !(req.flags & SC2_FLAG_A0_DEFER) ||
                    (!(req.flags & (SC2_FLAG_TRANSPORT_ONLY |
                                    SC2_FLAG_TRIG_SELFTRIG |
                                    SC2_FLAG_A0_SKIP_POSTATN |
                                    SC2_FLAG_A0_GATEUP |
                                    SC2_FLAG_A0_QKVREUSE |
                                    SC2_FLAG_A0_VTOUT)) &&
                     sub_probe == 0 && !sub_pooled);
#if defined(SC2_A0_PRIV_BENCH)
                /* PRIV (bench latch, no wire bit; bit16 stays
                 * refused by >>16 in both latch states): while
                 * latched, seq compute only -- refuse transport/
                 * selftrig/skip/gateup/qkvreuse/vtout/defer/probe/
                 * pooled. TIMING bit orthogonal and allowed. */
                const int sub_priv_ok = !c->priv_on ||
                    (!(req.flags & (SC2_FLAG_TRANSPORT_ONLY |
                                     SC2_FLAG_TRIG_SELFTRIG |
                                     SC2_FLAG_A0_SKIP_POSTATN |
                                     SC2_FLAG_A0_GATEUP |
                                     SC2_FLAG_A0_QKVREUSE |
                                     SC2_FLAG_A0_VTOUT |
                                     SC2_FLAG_A0_DEFER)) &&
                     sub_probe == 0 && !sub_pooled);
#endif
                const int sub_pool_ok =
                    (req.flags >> 16) == 0 && sub_probe == 0 &&
#if defined(SC2_A0_PRIV_BENCH)
                    sub_priv_ok &&
#endif
                    sub_gateup_ok && sub_qkvreuse_ok &&
                    sub_qkvreuse_geom_ok &&
                    sub_vtout_ok && sub_vtout_geom_ok && sub_defer_ok &&
                    (!sub_pooled ? (sub_code == 0) :
                     (sub_active != 0 &&
                      !(req.flags & (SC2_FLAG_TRANSPORT_ONLY |
                                     SC2_FLAG_TRIG_SELFTRIG))));
                if (req.flags & SC2_FLAG_TRIG_SELFTRIG &&
                    req.pos > ELEM_ROPE_SELFTRIG_POS_MAX) {
                    /* C1 wiring: refused BEFORE any compute/buffer touch */
                    rsp.status = SC2_ST_POS_LIMIT;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.token >= SC2_VOCAB) {
                    rsp.status = SC2_ST_TOKEN_RANGE; atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.pos >= SC2_SEQ_MAX) {
                    rsp.status = SC2_ST_POS_RANGE;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (!sub_pool_ok) {
                    rsp.status = SC2_ST_MODE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.flags & SC2_FLAG_TRANSPORT_ONLY) {
                    atomic_fetch_add(&c->transport_tokens, 1);
                    rsp.status = SC2_ST_OK;
                } else if (sub_pooled) {
                    /* Checked caller contract (RAW template): lock rc
                     * checked; on failure latch the terminal fault and
                     * skip compute. Unlock only if still held; rc-check
                     * the unlock. Aggregates ride the existing rsp
                     * fields -- no extra packet. */
                    c->pool_active_cur = sub_active;
                    c->pool_probe_cur = 0;
                    c->pool_graph_cur = 1;
                    int lock_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
                    int lock_held = (lock_rc == 0) ? 1 : 0;
                    int rc = -22;
                    if (!lock_held) {
                        atomic_fetch_add_explicit(&c->pool_lock_errors, 1,
                                                  memory_order_acq_rel);
                        atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
                        atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
                        c->fault_terminal = 1;
                        FARF(ERROR, "sc2: pooled SUBMIT HVX lock rc=%d (compute skipped, fault latched)",
                             lock_rc);
                    } else {
                        rc = sc2_compute_token(c, req.token, req.pos,
                                               req.flags, &rsp, &lock_held);
                    }
                    if (lock_held) {
                        int urc = qurt_hvx_unlock();
                        if (urc != 0) {
                            atomic_fetch_add_explicit(&c->pool_lock_errors, 1,
                                                      memory_order_acq_rel);
                            atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
                            atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
                            c->fault_terminal = 1;
                            FARF(ERROR, "sc2: pooled SUBMIT HVX unlock rc=%d (fault latched)",
                                 urc);
                            if (rc == 0) rc = -22;
                        }
                    }
                    if (rc != 0 && !c->fault_terminal && c->pool_agg_count > 0) {
                        /* Fail closed on ANY mid-token error after >=1
                         * pooled GEMV completed in this token. Guard-
                         * class returns are included (e.g. KV_TYPE:
                         * attention validation runs after the Q/K/V
                         * GEMVs, so a nonterminal reset would expose
                         * a half-updated KV bitmap). Latch terminal so
                         * no reset/retry can follow in this session.
                         * Genuine preflight create/ring/guard refusals
                         * return with agg_count==0 (nothing published)
                         * and stay non-terminal -- sequential work
                         * survives those, per the partial-create
                         * lifecycle contract. */
                        atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
                        atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
                        c->fault_terminal = 1;
                        FARF(ERROR, "sc2: pooled SUBMIT mid-token rc=%d after %u pooled GEMVs (fault latched terminal; no retry)",
                             rc, c->pool_agg_count);
                    }
                    touched_arena = 1;
                    rsp.a0_reserved0 = pool_pack_summary(c, sub_active,
                                                         c->pool_agg_badseg);
                    rsp.a0_pool_wall_ticks = c->pool_agg_wall;
                    rsp.a0_pool_worker_sum_ticks = c->pool_agg_sum;
                    rsp.a0_pool_window_ticks = c->pool_agg_window;
                    rsp.a0_pool_sync_ticks = c->pool_agg_sync;
                    rsp.a0_pool_worker_max_ticks = c->pool_agg_worker_max;
                    rsp.a0_pool_arrived = c->pool_agg_arrived;
                    rsp.a0_pool_reserved1 = c->pool_agg_pairs;
                    rsp.a0_pool_reserved2 = c->pool_agg_count;
                    if (rc != 0) rsp.aux = (uint32_t)(-rc);
                    if (rc == 0) { atomic_fetch_add(&c->tokens_computed, 1); rsp.status = SC2_ST_OK; }
                    else if (rc == SC2_ST_POS_LIMIT ||
                             rc == SC2_ST_MODE_GUARD ||
                             rc == SC2_ST_KV_TYPE || rc == SC2_ST_VTCM_NEED) {
                        rsp.status = rc; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else { rsp.status = SC2_ST_GEMV_BAD; atomic_fetch_add(&c->bad_packets, 1); }
                } else {
                    qurt_hvx_lock(QURT_HVX_MODE_128B);
                    int rc = sc2_compute_token(c, req.token, req.pos,
                                               req.flags, &rsp, NULL);
                    qurt_hvx_unlock();
#if defined(SC2_A0_PRIV_BENCH)
                    if (rc != 0) rsp.aux = (uint32_t)(-rc); /* drain-cause diagnostic, pooled-line precedent */
#endif
                    touched_arena = 1;
                    if (rc == 0) { atomic_fetch_add(&c->tokens_computed, 1); rsp.status = SC2_ST_OK; }
                    else if (rc == SC2_ST_POS_LIMIT ||
                             rc == SC2_ST_MODE_GUARD ||
                             rc == SC2_ST_KV_TYPE || rc == SC2_ST_VTCM_NEED) {
                        rsp.status = rc; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else { rsp.status = SC2_ST_GEMV_BAD; atomic_fetch_add(&c->bad_packets, 1); }
                }
            } else if (req.op == SC2_OP_RAW_GEMV) {
                /* no-default guard: explicit session-matching mode only.
                 * A0: flag bit 2 (SC2_FLAG_A0_TIMING) is stripped here;
                 * low 2 bits remain resid_mode (0/1/2, >2 refused).
                 * Pool (RAW only): bit3 pooled, bits4-6 log2 CODE
                 * (0->1, 1->2, 2->4, 3->8; codes 4-7 refused), bits7-10
                 * probe 0..10, bit11 SC2_A0_POOL_RAW_MARKER required iff
                 * pooled. A literal active count in bits4-6 from a
                 * pre-log2 host has no marker and is refused loudly
                 * (never silently reinterpreted as a different active);
                 * literal 8 would collide with probe bit7. Bits >=12
                 * refused. Graph (SUBMIT) validation above unchanged. */
                const uint32_t raw_resid_mode = req.flags & 3u;
                const uint32_t raw_pooled = (req.flags & SC2_FLAG_A0_POOLED) ? 1u : 0u;
                const uint32_t raw_marker = (req.flags & SC2_A0_POOL_RAW_MARKER) ? 1u : 0u;
                const uint32_t raw_code =
                    (req.flags >> SC2_A0_POOL_ACTIVE_SHIFT) & 7u;
                const uint32_t raw_active =
                    raw_pooled ? sc2_graph_pool_decode_active(raw_code) : 0u;
                const uint32_t raw_probe =
                    (req.flags >> SC2_A0_POOL_PROBE_SHIFT) & 0xFu;
                const int raw_pool_ok =
                    (!raw_pooled && !raw_marker && raw_code == 0 && raw_probe == 0) ||
                    (raw_pooled && raw_marker && raw_active != 0 &&
                     raw_probe <= SC2_A0_POOL_PROBE_WORKER_DELAY_LONG);
                if (req.mode != c->mode || req.mode == 0 ||
                    (req.flags >> 12) != 0 || !raw_pool_ok || raw_resid_mode > 2) {
                    rsp.status = SC2_ST_MODE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.R == 0 || req.K == 0 || (req.K % 256) != 0 ||
                           (req.R % c->nth) != 0 || req.R > (1u<<20) ||
                           req.K > (1u<<20)) {
                    rsp.status = SC2_ST_SHAPE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    const struct sc2_arena_header *h = c->hdr;
                    const uint32_t rows_per = req.R / c->nth;
                    const uint64_t blob_bytes = (uint64_t)c->nth *
                        (((uint64_t)rows_per + 31) / 32) * (req.K/32) *
                        gemv_kernels_tiled_tile_bytes(req.mode);
                    const uint64_t act_bytes =
                        gemv_kernels_tiled_act_bytes(req.mode, req.K);
                    if (h->raw_blob_off + blob_bytes > h->raw_act_off ||
                        h->raw_act_off + act_bytes > h->raw_out_off ||
                        (uint64_t)h->raw_out_off + (uint64_t)req.R*4 >
                            h->raw_resid_off ||
                        (uint64_t)h->raw_resid_off + (uint64_t)req.R*4 >
                            (uint64_t)h->raw_blob_off + h->raw_size) {
                        rsp.status = SC2_ST_SHAPE_GUARD;
                        atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else {
                        c->pool_active_cur = raw_pooled ? raw_active : 0;
                        c->pool_probe_cur = raw_pooled ? raw_probe : 0;
                        int lock_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
                        int lock_held = (lock_rc == 0) ? 1 : 0;
                        int32_t arc = -22;
                        int rc = -22;
                        if (!lock_held) {
                            atomic_fetch_add_explicit(&c->pool_lock_errors, 1,
                                                      memory_order_acq_rel);
                            atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
                            atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
                            c->fault_terminal = 1;
                            FARF(ERROR, "sc2: RAW caller HVX lock rc=%d (kernel skipped, fault latched)",
                                 lock_rc);
                        } else {
                            arc = eng_act_dma(c, req.mode,
                                c->arena + h->raw_act_off, req.K, rows_per);
                            rc = arc;
                            if (arc == 0) {
                                struct eng_gemv_cfg g;
                                memset(&g, 0, sizeof(g));
                                g.mode = req.mode; g.R = req.R; g.K = req.K;
                                g.blob = c->arena + h->raw_blob_off;
                                g.out = c->arena + h->raw_out_off;
                                g.resid_mode = raw_resid_mode;
                                if (raw_resid_mode)
                                    g.resid = (const float *)(c->arena + h->raw_resid_off);
                                memcpy(&g.resid_scale, &req.resid_scale_bits, 4);
                                rc = eng_gemv_run(c, &g, &lock_held);
                            }
                        }
                        if (lock_held) {
                            int urc = qurt_hvx_unlock();
                            if (urc != 0) {
                                atomic_fetch_add_explicit(&c->pool_lock_errors, 1,
                                                          memory_order_acq_rel);
                                atomic_store_explicit(&c->pool_fault, 1, memory_order_release);
                                atomic_store_explicit(&c->pool_failed, 1, memory_order_release);
                                c->fault_terminal = 1;
                                FARF(ERROR, "sc2: RAW caller HVX unlock rc=%d (fault latched)",
                                     urc);
                                if (rc == 0) rc = -22;
                            }
                        }
                        touched_arena = 1;
                        rsp.aux = (uint32_t)(-rc);
                        if (raw_pooled) { /* pool fields are zero unless set */
                            rsp.a0_reserved0 = c->pool_summary_last;
                            rsp.a0_pool_wall_ticks = c->pool_wall_last;
                            rsp.a0_pool_worker_sum_ticks = c->pool_sum_last;
                            rsp.a0_pool_window_ticks = c->pool_window_last;
                            rsp.a0_pool_sync_ticks = c->pool_sync_last;
                            rsp.a0_pool_worker_max_ticks = c->pool_worker_max_last;
                            rsp.a0_pool_arrived = c->pool_arrived_last;
                        }
                        if (rc == 0) rsp.status = SC2_ST_OK;
                        else { rsp.status = SC2_ST_GEMV_BAD; atomic_fetch_add(&c->bad_packets, 1); }
                    }
                }
            } else if (req.op == SC2_OP_GUARD_SELFTRIG) {
                const struct sc2_arena_header *h = c->hdr;
                float *gv = (float *)(c->arena + h->guard_v_off);
                const float *freq = (const float *)(c->arena + h->guard_freq_off);
                qurt_hvx_lock(QURT_HVX_MODE_128B);
                int32_t erc = elem_rope_apply_selftrig_f32(gv, 1, SC2_HEAD_DIM,
                                                           freq, req.pos);
                qurt_hvx_unlock();
                touched_arena = 1;
                rsp.aux = (uint32_t)erc;
                rsp.status = (erc == 0) ? SC2_ST_OK
                    : (erc == ELEM_ROPE_ERR_POS_LIMIT) ? SC2_ST_POS_LIMIT
                    : SC2_ST_BAD_ARG;
                if (erc) atomic_fetch_add(&c->guard_refusals, 1);
            } else if (req.op == SC2_OP_FOLD_DUMP) {
                /* diagnostic: run the RMSNorm fold on arena x/gamma into
                   VTCM act_lo, copy staged act + folded y to raw scratch
                   for host-side byte comparison (SC2_DIAG=1 only) */
                if (req.K == 0 || (req.K % 256) != 0 || req.K > SC2_D_MODEL) {
                    rsp.status = SC2_ST_SHAPE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    const struct sc2_arena_header *h = c->hdr;
                    const uint32_t cls = (c->mode == SC2_MODE_Q40) ? 1u : 5u;
                    uint8_t *act_lo = c->vtcm_base +
                        eng_act_off(c, c->mode, req.K, 64);
                    uint32_t bits = 0;
                    qurt_hvx_lock(QURT_HVX_MODE_128B);
                    cache_flush_invalidate_all_ctx(c);
                    int32_t rc = w2_prep_rmsnorm_fold(
                        (const float *)(c->arena + h->x_off),
                        (const float *)(c->arena + h->attn_norm_off[0]),
                        act_lo, req.K, cls, SC2_EPS,
                        (float *)(c->arena + h->raw_out_off), &bits);
                    if (rc == 0)
                        memcpy(c->arena + h->raw_act_off, act_lo,
                               (size_t)gemv_kernels_tiled_act_bytes(c->mode, req.K));
                    qurt_hvx_unlock();
                    touched_arena = 1;
                    rsp.aux = bits;
                    if (rc == 0) rsp.status = SC2_ST_OK;
                    else { rsp.status = SC2_ST_GEMV_BAD; atomic_fetch_add(&c->bad_packets, 1); }
                }
            } else if (req.op == SC2_OP_DMA_BENCH) {
                uint64_t bticks = 0;
                qurt_hvx_lock(QURT_HVX_MODE_128B);
                int rc = sc2_dma_bench(c, req.flags, req.R, req.K, &bticks);
                qurt_hvx_unlock();
                if (rc == 0) { rsp.status = SC2_ST_OK; rsp.aux = (uint32_t)bticks; }
                else if (rc == SC2_ST_VTCM_NEED || rc == SC2_ST_SHAPE_GUARD) {
                    rsp.status = rc; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else { rsp.status = SC2_ST_GEMV_BAD; atomic_fetch_add(&c->bad_packets, 1); }
            } else if (req.op == SC2_OP_QKV_BENCH) {
                if (req.flags > 1) {
                    rsp.status = SC2_ST_SHAPE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    qurt_hvx_lock(QURT_HVX_MODE_128B);
                    int rc = sc2_qkv_bench(c, req.flags, req.R);
                    qurt_hvx_unlock();
                    touched_arena = 1;
                    if (rc == 0) rsp.status = SC2_ST_OK;
                    else { rsp.status = SC2_ST_GEMV_BAD; atomic_fetch_add(&c->bad_packets, 1); }
                }
            } else if (req.op == SC2_OP_VTCM_GUARD) {
                rsp.aux = c->vtcm_size;
                if (req.R > c->vtcm_size) {
                    rsp.status = SC2_ST_VTCM_NEED;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else rsp.status = SC2_ST_OK;
            } else if (req.op == SC2_OP_POOL_STATS) {
                /* Test-build boundary setter on the stats packet
                 * itself (no SUBMIT/rsp ABI change; never inside a
                 * measured replay): flags 0 = read-only (exactly the
                 * pre-existing host behaviour), 1 = farf-success OFF,
                 * 2 = farf-success ON, >2 = BAD_ARG. Applies before
                 * the stats fill so the snapshot reports the new
                 * state. On a faulted session the fault gate above
                 * already answered FAULT_TERMINAL -- setter included. */
#if defined(SC2_A0_PRIV_BENCH)
                /* Bench setter codes: 0 read-only, 1/2 farf (stock,
                 * refused while priv ON), 3 priv OFF, 4 priv ON
                 * (validate-then-set; failure leaves latch
                 * byte-identical), >4 BAD_ARG. While priv ON only
                 * 0 and 3 succeed (farf frozen ON read-only). */
                int priv_bad = 0;
                uint64_t v_off = 0, v_bytes = 0;
                if (req.flags > 4) priv_bad = 1;
                else if (c->priv_on && req.flags != 0 && req.flags != 3)
                    priv_bad = 1;
                else if (req.flags == 4 &&
                         priv_validate_geometry(c, &v_off, &v_bytes) != 0)
                    priv_bad = 1;
                if (priv_bad) {
                    rsp.status = SC2_ST_BAD_ARG;
                    atomic_fetch_add(&c->bad_packets, 1);
                } else if (!c->hdr || (uint64_t)c->hdr->raw_out_off +
                               sizeof(struct sc2_pool_stats) > c->arena_size) {
                    rsp.status = SC2_ST_BAD_ARG; /* state untouched */
                    atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    if (req.flags == 1) c->pool_farf_success_on = 0;
                    else if (req.flags == 2) c->pool_farf_success_on = 1;
                    else if (req.flags == 3) {
                        c->priv_on = 0; c->priv_off = 0; c->priv_bytes = 0;
                    } else if (req.flags == 4) {
                        c->priv_on = 1;
                        c->priv_off = (uint32_t)v_off;
                        c->priv_bytes = (uint32_t)v_bytes;
                    }
#else
                if (req.flags > 2) {
                    rsp.status = SC2_ST_BAD_ARG;
                    atomic_fetch_add(&c->bad_packets, 1);
                } else if (!c->hdr || (uint64_t)c->hdr->raw_out_off +
                               sizeof(struct sc2_pool_stats) > c->arena_size) {
                    rsp.status = SC2_ST_BAD_ARG; /* state untouched */
                    atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    if (req.flags == 1) c->pool_farf_success_on = 0;
                    else if (req.flags == 2) c->pool_farf_success_on = 1;
#endif
                    if (pool_write_stats_to_arena(c) != 0) {
                        rsp.status = SC2_ST_BAD_ARG;
                        atomic_fetch_add(&c->bad_packets, 1);
                    } else {
                        rsp.status = SC2_ST_OK;
                        touched_arena = 1;
                    }
                }
            } else {
                rsp.status = SC2_ST_BAD_OP; atomic_fetch_add(&c->bad_packets, 1);
            }
        }
        {
            const uint64_t t_leg = HAP_perf_get_qtimer_count();
            rsp.dsp_ticks = t_leg - t0 + 1; /* legacy definition frozen */
            rsp.tokens_done = atomic_load(&c->tokens_computed);
#if defined(SC2_A0_PRIV_BENCH)
            /* Drain-unconfirmed refuses the wrapper flush too: no
             * flush (or reuse) may follow an unconfirmed drain. */
            if (touched_arena && !priv_unconfirmed(c)) {
#else
            if (touched_arena) {
#endif
                if (c->a0_on) {
                    qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
                    A0_CNT(c, SC2_A0_CNT_FINAL_FLUSH);
                } else {
                    cache_flush_invalidate_all();
                }
            }
            const uint64_t t_end = HAP_perf_get_qtimer_count();
            rsp.dsp_ticks_v2 = t_end - t0 + 1;
            if (c->a0_on) {
                /* Post-legacy interval: the final flush itself (when the
                 * arena was touched; graph/RAW always touch) plus the
                 * tokens_done snapshot taken just before it. Unconditional
                 * assignment keeps the v2 identity exact even for armed
                 * guard-refusal packets (count stays 0 when untouched). */
                c->a0_ticks[SC2_A0_FINAL_FLUSH] = t_end - t_leg;
                uint64_t sum_excl = 0;
                for (uint32_t ai = 0; ai < SC2_A0_ACT_DMA + 1; ai++)
                    sum_excl += c->a0_ticks[ai];
                c->a0_ticks[SC2_A0_RESIDUAL] =
                    (sum_excl <= rsp.dsp_ticks) ? (rsp.dsp_ticks - sum_excl) : 0;
                rsp.a0_timing_on = 1;
                memcpy(rsp.a0_ticks, c->a0_ticks, sizeof(rsp.a0_ticks));
                memcpy(rsp.a0_counts, c->a0_counts, sizeof(rsp.a0_counts));
            }
        }
        struct dspqueue_buffer wbuf;
        memset(&wbuf, 0, sizeof(wbuf));
        err = dspqueue_write(q, 0, 0, &wbuf, sizeof(rsp), (const uint8_t *)&rsp,
                             DSPQUEUE_TIMEOUT_NONE);
        if (err != 0) { c->last_err = (uint32_t)err; break; }
        if (quit) { atomic_store(&c->exited, 1); atomic_store(&c->killed, 1); break; }
    }
}

static void sc2_packet_cb(dspqueue_t q, int error, void *context) {
    (void)q; (void)error;
    struct sc2_ctx *c = (struct sc2_ctx *)context;
    if (c && c->queue) sc2_process(c);
}
static void sc2_error_cb(dspqueue_t q, int error, void *context) {
    (void)q;
    struct sc2_ctx *c = (struct sc2_ctx *)context;
    if (c) c->last_err = (uint32_t)error;
    FARF(ERROR, "sc2: dspqueue error callback 0x%08x", (unsigned)error);
}

#if defined(SC2_A0_PRIV_BENCH)
struct priv_handle_ctrl {           /* allocated once at open, NEVER freed (bench PD) */
    atomic_uint busy;               /* teardown ownership token: 0 free, 1 held */
    atomic_uint dead;               /* close completed destructive teardown */
};
#endif
struct sc2_handle { struct sc2_ctx *ctx;
#if defined(SC2_A0_PRIV_BENCH)
    struct priv_handle_ctrl *priv_ctrl;   /* immutable after open */
#endif
};

AEEResult engine_iface_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    struct sc2_handle *h = (struct sc2_handle *)calloc(1, sizeof(*h));
    if (!h) return AEE_ENOMEMORY;
#if defined(SC2_A0_PRIV_BENCH)
    h->priv_ctrl = (struct priv_handle_ctrl *)calloc(1, sizeof(*h->priv_ctrl));
    if (!h->priv_ctrl) { free(h); return AEE_ENOMEMORY; }
    atomic_init(&h->priv_ctrl->busy, 0);
    atomic_init(&h->priv_ctrl->dead, 0);
    /* priv_ctrl committed before *handle is published; the bench
     * handle+ctrl leak for the PD lifetime by design (bounded by
     * sessions per short-lived bench host process; bench close
     * never frees h). */
#endif
    *handle = (remote_handle64)h;
    FARF(ALWAYS, "sc2: open");
    return AEE_SUCCESS;
}

AEEResult engine_iface_ping(remote_handle64 handle, uint32_t x, uint32_t *y) {
    if (!handle || !y) return AEE_EBADPARM;
    *y = x * 2654435761u + 1u;
    return AEE_SUCCESS;
}

AEEResult engine_iface_session_init(remote_handle64 handle, uint64_t queue_id,
                                    uint32_t mode, uint32_t nth,
                                    uint32_t arena_fd, uint64_t arena_size,
                                    int32_t *stage, uint32_t *import_rc,
                                    uint32_t *power_rc, uint32_t *vtcm_rc,
                                    uint32_t *arena_rc, uint32_t *worker_tid,
                                    uint64_t *vtcm_base, uint32_t *vtcm_size)
{
    struct sc2_handle *h = (struct sc2_handle *)handle;
    *stage = 0; *import_rc = 0; *power_rc = 0; *vtcm_rc = 0; *arena_rc = 0;
    *worker_tid = 0; *vtcm_base = 0; *vtcm_size = 0;
    if (!h) return AEE_EBADPARM;
    if (h->ctx) { *stage = 90; return AEE_EITEMBUSY; }
    /* no-default guard at session scope: explicit 702|628, nth==8 only.
     * 730/731/732 are loader dispatch codes, never session defaults. */
    if (mode != SC2_MODE_F32 && mode != SC2_MODE_Q40) { *stage = 40; return AEE_SUCCESS; }
    if (nth != SC2_NTH) { *stage = 41; return AEE_SUCCESS; }
    if (arena_size == 0 || arena_size > (2ull<<30)) { *stage = 43; return AEE_SUCCESS; }

    struct sc2_ctx *c = (struct sc2_ctx *)calloc(1, sizeof(*c));
    if (!c) return AEE_ENOMEMORY;
    h->ctx = c;
    atomic_init(&c->killed, 0); atomic_init(&c->exited, 0); atomic_init(&c->needs_release, 0);
    atomic_init(&c->packets_seen, 0); atomic_init(&c->last_seq, 0);
    atomic_init(&c->bad_packets, 0); atomic_init(&c->guard_refusals, 0);
    atomic_init(&c->fault_packets, 0); atomic_init(&c->tokens_computed, 0);
    atomic_init(&c->transport_tokens, 0); atomic_init(&c->gemv_calls, 0);
    atomic_init(&c->gemv_bad, 0);
#if defined(SC2_A0_PRIV_BENCH)
    atomic_init(&c->priv_drain_fail_rc, 0);
    atomic_init(&c->priv_drain_unconfirmed, 0);
    c->priv_on = 0; c->priv_off = 0; c->priv_bytes = 0; /* session default OFF */
#endif
    atomic_init(&c->pool_gen, 0); atomic_init(&c->pool_next, 0);
    atomic_init(&c->pool_segdone, 0); atomic_init(&c->pool_wdone, 0);
    atomic_init(&c->pool_arrived, 0); atomic_init(&c->pool_abort, 0);
    atomic_init(&c->pool_failed, 0); atomic_init(&c->pool_exited_cnt, 0);
    atomic_init(&c->pool_lock_errors, 0); atomic_init(&c->pool_fault, 0);
    atomic_init(&c->pool_seg_ran_mask, 0);
    c->pool_last_timed_out = 0; c->pool_prio = 0;
    c->pool_farf_success_on = 1; /* test-build toggle default ON (retained
                                  * success logging; flipped only via the
                                  * SC2_OP_POOL_STATS boundary setter) */
    c->pool_joined = 0; c->pool_destroyed = 0; c->pool_sems_init = 0;
    for (uint32_t pi = 0; pi < SC2_POOL_MAX_THREADS; pi++) {
        atomic_init(&c->pool_seg_bad[pi], 0);
        c->pool_create_rc[pi] = 0; c->pool_join_rc[pi] = 0;
        c->pool_join_st[pi] = 0; c->pool_worker_tid[pi] = 0;
        c->pool_seg_worker[pi] = 0xFFFFFFFFu;
    }
    c->mode = mode; c->nth = nth; c->arena_size = arena_size;
    uint32_t pw = 0;
    int32_t fail_stage = 0;
    /* H1 hardening (S-C1 review): EVERY failure path below cleans up
     * whatever was acquired so far (queue, ringmem, VTCM, arena map,
     * ctx) and clears h->ctx before returning the stage code. A failed
     * session_init therefore leaves no leaked VTCM/arena/ctx behind
     * and the handle is reusable for a fresh open (host probe-tested
     * via the vtcm_need_force refusal in S-C2). */
    #define SC2_INIT_FAIL(st_) do { fail_stage = (st_); goto init_fail; } while (0)
    /* arena map (session scope, once) */
    {
        void *va = HAP_mmap2(NULL, (size_t)arena_size,
                             HAP_PROT_READ | HAP_PROT_WRITE, 0, (int)arena_fd, 0);
        if (va == (void *)-1 || !va) { *arena_rc = 1001; SC2_INIT_FAIL(44); }
        c->arena = (uint8_t *)va;
        const struct sc2_arena_header *hdr = (const struct sc2_arena_header *)va;
        if (hdr->magic != SC2_MAGIC_ARENA || hdr->version != SC2_VERSION ||
            hdr->mode != mode || hdr->nth != nth ||
            hdr->arena_size != arena_size ||
            hdr->n_layer < 1 || hdr->n_layer > SC2_N_LAYER_MAX ||
            hdr->n_desc != hdr->n_layer * SC2_DK_NKIND + 1 ||
            hdr->n_kv_blocks != hdr->n_layer * SC2_N_KV_HEAD * SC2_KV_BLOCKS_PER_HEAD ||
            hdr->kv_layout_tag != SC2_KV_LAYOUT_STAGED ||
            hdr->kv_type != SC2_KV_BF16) {
            *arena_rc = 1002; SC2_INIT_FAIL(45);
        }
        for (uint32_t i = 0; i < hdr->n_desc; i++) {
            uint32_t eR = 0, eK = 0;
            sc2_expect_shape(i, hdr->n_layer, &eR, &eK);
            /* Blob-extent check (same formula as the RAW scratch guard):
             * blob_off + nth*ceil((R/nth)/32)*(K/32)*tile_bytes(mode)
             * must fit the arena. eR/eK are the expected shapes and
             * equality with the descriptor is enforced just below, so
             * the extent is checked on validated shapes BEFORE any
             * VTCM acquire or compute touches the blob. */
            const uint64_t rows_per_e = (uint64_t)eR / (uint64_t)nth;
            const uint64_t blob_bytes_e = (uint64_t)nth *
                (((rows_per_e + 31ull) / 32ull) * (uint64_t)(eK / 32u) *
                 gemv_kernels_tiled_tile_bytes(mode));
            if (hdr->desc[i].mode != mode ||
                hdr->desc[i].R != eR || hdr->desc[i].K != eK ||
                hdr->desc[i].blob_off >= arena_size ||
                (uint64_t)hdr->desc[i].blob_off + blob_bytes_e > arena_size) {
                *arena_rc = 1003 + i; SC2_INIT_FAIL(46);
            }
        }
        /* KV block table validation: types must be the built bf16 arm
         * (q8 code is flag-gated behind a switch; q4 is not built). */
        {
            const struct sc2_kv_block *tab =
                (const struct sc2_kv_block *)(va + hdr->kv_table_off);
            for (uint32_t i = 0; i < hdr->n_kv_blocks; i++) {
                if (tab[i].type_k != SC2_KV_BF16 || tab[i].type_v != SC2_KV_BF16 ||
                    tab[i].k_plane_off >= arena_size || tab[i].v_plane_off >= arena_size) {
                    *arena_rc = 2000 + i; SC2_INIT_FAIL(48);
                }
            }
            if (hdr->kv_table_off + hdr->n_kv_blocks * sizeof(struct sc2_kv_block) > arena_size) {
                *arena_rc = 3001; SC2_INIT_FAIL(48);
            }
        }
        c->hdr = hdr;
    }
    /* VTCM-need guard (loud, at init): recomputed need (or the forced
     * test need) must fit the queried VTCM total BEFORE acquiring. */
    {
        unsigned int qtotal0 = 8388608, qavail0 = 0;
        compute_res_vtcm_page_t ql1, ql2; memset(&ql1,0,sizeof(ql1)); memset(&ql2,0,sizeof(ql2));
        HAP_compute_res_query_VTCM(0, &qtotal0, &ql1, &qavail0, &ql2);
        uint64_t need = sc2_vtcm_need(mode, (const struct sc2_arena_header *)c->arena);
        uint32_t forced = ((const struct sc2_arena_header *)c->arena)->vtcm_need_force;
        if (forced) need = forced;
        FARF(ALWAYS, "sc2: vtcm need=%llu total=%u forced=%u", (unsigned long long)need, qtotal0, forced);
        if (need > (qtotal0 ? qtotal0 : 8388608)) { *vtcm_rc = 4001; SC2_INIT_FAIL(42); }
    }
    /* power votes (burst set proven in earlier probes) */
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_apptype; rq.apptype=HAP_POWER_COMPUTE_CLIENT_CLASS; pw |= (uint32_t)(HAP_power_set((void*)c,&rq) != 0); }
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_DCVS_v3; rq.dcvs_v3.set_dcvs_enable=TRUE; rq.dcvs_v3.dcvs_enable=FALSE; rq.dcvs_v3.set_bus_params=TRUE; rq.dcvs_v3.bus_params.min_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.bus_params.max_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.bus_params.target_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.set_core_params=TRUE; rq.dcvs_v3.core_params.min_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.core_params.max_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.core_params.target_corner=HAP_DCVS_VCORNER_MAX; rq.dcvs_v3.set_sleep_disable=TRUE; rq.dcvs_v3.sleep_disable=TRUE;
#if (__HEXAGON_ARCH__ >= 79)
      HAP_set_dcvs_v3_protected_bus_corners(&rq, 1); HAP_set_ddr_perf_mode(&rq, 1);
#endif
      pw |= (uint32_t)(HAP_power_set((void*)c,&rq) != 0) << 1; }
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_HVX; rq.hvx.power_up=TRUE; pw |= (uint32_t)(HAP_power_set((void*)c,&rq) != 0) << 2; }
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_HMX_v2; rq.hmx_v2.set_power=TRUE; rq.hmx_v2.power_up=TRUE; rq.hmx_v2.set_clock=TRUE; rq.hmx_v2.target_corner=HAP_DCVS_EXP_VCORNER_MAX; rq.hmx_v2.min_corner=HAP_DCVS_EXP_VCORNER_MAX; rq.hmx_v2.max_corner=HAP_DCVS_EXP_VCORNER_MAX; rq.hmx_v2.perf_mode=HAP_CLK_PERF_HIGH; pw |= (uint32_t)(HAP_power_set((void*)c,&rq) != 0) << 3; }
    *power_rc = pw;
    /* VTCM: acquire cacheable, hold for the whole session */
    {
        unsigned int qtotal = 8388608, qavail = 0;
        compute_res_vtcm_page_t ql1, ql2; memset(&ql1,0,sizeof(ql1)); memset(&ql2,0,sizeof(ql2));
        HAP_compute_res_query_VTCM(0, &qtotal, &ql1, &qavail, &ql2);
        uint32_t want = qtotal ? qtotal : 8388608;
        compute_res_attr_t attr;
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_serialize(&attr, 0);
        HAP_compute_res_attr_set_cache_mode(&attr, 1);
        HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, want, want);
        HAP_compute_res_attr_set_hmx_param(&attr, 1);
        HAP_compute_res_attr_set_release_callback(&attr, sc2_vtcm_release_cb, c);
        uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000);
        if (!rctx) { *vtcm_rc = 1001; SC2_INIT_FAIL(5); }
        void *ptr = NULL; unsigned int psz = 0;
        if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &psz) != 0 || !ptr) {
            HAP_compute_res_release(rctx); *vtcm_rc = 1002; SC2_INIT_FAIL(5);
        }
        int arc = HAP_compute_res_acquire_cached(rctx, 10000000);
        if (arc != 0) { *vtcm_rc = (uint32_t)(arc + 2000); HAP_compute_res_release(rctx); SC2_INIT_FAIL(5); }
        uint64_t need = sc2_vtcm_need(mode, c->hdr);
        if (need > psz) { *vtcm_rc = 4002; HAP_compute_res_release_cached(rctx); HAP_compute_res_release(rctx); SC2_INIT_FAIL(42); }
        c->vtcm_rctx = rctx; c->vtcm_base = (uint8_t *)ptr; c->vtcm_size = psz;
        *vtcm_base = (uint64_t)(uintptr_t)ptr; *vtcm_size = psz;
    }
    c->ringmem = memalign(128, gg_ring_sizeof(256));
    if (!c->ringmem) SC2_INIT_FAIL(47);
    /* import queue: NULL-callback first, EBADPARM -> callbacks (E1 shape) */
    int err = dspqueue_import(queue_id, NULL, NULL, c, &c->queue);
    c->use_callbacks = 0;
    if (err == (int)AEE_EBADPARM) {
        err = dspqueue_import(queue_id, sc2_packet_cb, sc2_error_cb, c, &c->queue);
        c->use_callbacks = 1;
    }
    *import_rc = (uint32_t)err;
    if (err != 0) SC2_INIT_FAIL(6);
    c->worker_tid32 = (uint32_t)qurt_thread_get_id();
    *worker_tid = c->worker_tid32;
    *stage = (pw == 0) ? 8 : 4;
    FARF(ALWAYS, "sc2: init ok stage=%d import_rc=%u power_mask=0x%x vtcm=%p/%u worker=%u cb=%d arena=%p/%llu",
         *stage, *import_rc, pw, c->vtcm_base, c->vtcm_size, c->worker_tid32,
         c->use_callbacks, c->arena, (unsigned long long)c->arena_size);
    FARF(ALWAYS, "sc2-pool: lazy persistent pool created=%u (spawn on first pooled RAW_GEMV; cb=%d)",
         c->pool_created, c->use_callbacks);
    return AEE_SUCCESS;
init_fail:
    *stage = fail_stage;
    FARF(ERROR, "sc2: init FAIL stage=%d import_rc=%u vtcm_rc=%u arena_rc=%u (cleaning up)", fail_stage, *import_rc, *vtcm_rc, *arena_rc);
    /* Pool first: with lazy spawn this is normally a no-op (no worker
     * can exist before queue import), but the invariant (join before
     * ANY free) holds on every path. Split abort/join vs destroy; on
     * timeout/join failure leak the ctx deliberately (h->ctx retained,
     * handle wedged), never free memory live workers may touch. */
    pool_abort_mark(c);
    if (pool_abort_join(c) != 0 || pool_destroy(c) != 0) {
        FARF(ERROR, "sc2-pool: init_fail abort_join/destroy FAILED created=%u exited=%u (ctx LEAKED, nothing freed)",
             c->pool_created,
             (unsigned)atomic_load_explicit(&c->pool_exited_cnt, memory_order_acquire));
        return AEE_SUCCESS;
    }
    if (c->queue) { dspqueue_close(c->queue); c->queue = NULL; }
    if (c->ringmem) { free(c->ringmem); c->ringmem = NULL; }
    if (c->vtcm_rctx) {
        HAP_compute_res_release_cached(c->vtcm_rctx);
        HAP_compute_res_release(c->vtcm_rctx);
        c->vtcm_rctx = 0;
    }
    if (c->arena) { HAP_munmap2(c->arena, (size_t)c->arena_size); c->arena = NULL; }
#if (__HEXAGON_ARCH__ >= 79)
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_DCVS_v3; rq.dcvs_v3.set_dcvs_enable=TRUE; rq.dcvs_v3.dcvs_enable=TRUE; HAP_power_set((void*)c,&rq); }
#endif
    free(c);
    h->ctx = NULL;
    return AEE_SUCCESS;
    #undef SC2_INIT_FAIL
}


AEEResult engine_iface_session_stats(remote_handle64 handle, uint64_t *packets_seen,
                                     uint64_t *last_seq, uint32_t *worker_tid,
                                     uint32_t *alive, uint32_t *last_err,
                                     uint64_t *bad_packets, uint64_t *guard_refusals,
                                     uint64_t *fault_packets, uint64_t *tokens_computed,
                                     uint64_t *transport_tokens, uint64_t *gemv_calls,
                                     uint64_t *gemv_bad, uint32_t *use_callbacks,
                                     uint32_t *fault_terminal)
{
    struct sc2_handle *h = (struct sc2_handle *)handle;
    if (!h || !h->ctx) return AEE_EBADPARM;
    struct sc2_ctx *c = h->ctx;
    *packets_seen = atomic_load(&c->packets_seen); *last_seq = atomic_load(&c->last_seq);
    *worker_tid = c->worker_tid32;
    *alive = (!atomic_load(&c->exited) && !atomic_load(&c->killed)) ? 1 : 0;
    *last_err = c->last_err; *bad_packets = atomic_load(&c->bad_packets);
    *guard_refusals = atomic_load(&c->guard_refusals); *fault_packets = atomic_load(&c->fault_packets);
    *tokens_computed = atomic_load(&c->tokens_computed); *transport_tokens = atomic_load(&c->transport_tokens);
    *gemv_calls = atomic_load(&c->gemv_calls); *gemv_bad = atomic_load(&c->gemv_bad);
    *use_callbacks = (uint32_t)c->use_callbacks;
    *fault_terminal = c->fault_terminal;
    return AEE_SUCCESS;
}

#if defined(SC2_A0_PRIV_BENCH)
/* A0-PRIV-R1 bench teardown ownership (never-freed ctrl): busy is
 * acquired BEFORE any h->ctx read (entry derefs touch only the
 * never-freed handle/ctrl), dead is rechecked while holding busy
 * (again before any ctx read), every winner return funnels through
 * out: releasing busy exactly once, and h->ctx is nulled before
 * that release on every freed-ctx path. Bench close never frees h.
 * S1-S10/C1-C3 recheck unconfirmed (acquire) immediately before
 * every destructive step; no flush/free/reuse follows a refusal. */
static int priv_ctrl_acquire(struct sc2_handle *h)
{
    unsigned int exp = 0;
    if (!h || !h->priv_ctrl) return -1;
    if (!atomic_compare_exchange_weak_explicit(&h->priv_ctrl->busy, &exp, 1,
                                               memory_order_acq_rel,
                                               memory_order_acquire))
        return 0;
    return 1;
}
static void priv_ctrl_release(struct sc2_handle *h)
{
    if (h && h->priv_ctrl)
        atomic_store_explicit(&h->priv_ctrl->busy, 0, memory_order_release);
}
static int priv_ctrl_dead(struct sc2_handle *h)
{
    return (int)atomic_load_explicit(&h->priv_ctrl->dead,
                                     memory_order_acquire);
}
AEEResult engine_iface_session_stop(remote_handle64 handle, int32_t *stop_rc,
                                    uint32_t *close_rc, uint32_t *join_rc,
                                    uint64_t *packets_seen)
{
    struct sc2_handle *h = (struct sc2_handle *)handle;
    int32_t st = 0; uint32_t crc = 0, jrc = 0;
    *stop_rc = 0; *close_rc = 0; *join_rc = 0; *packets_seen = 0;
    if (!h) return AEE_EBADPARM;
    int acq = priv_ctrl_acquire(h); /* before any h->ctx read */
    if (acq == 0) return AEE_EITEMBUSY; /* loser: never reads ctx */
    if (acq < 0) return AEE_EBADPARM;
    AEEResult ret = AEE_EBADPARM;
    struct sc2_ctx *c = NULL;
    int ctx_freed = 0;
    if (priv_ctrl_dead(h)) { ret = AEE_EBADPARM; goto out; }
    c = h->ctx;
    if (!c) { ret = AEE_EBADPARM; goto out; }
    atomic_store(&c->killed, 1);
    for (int i = 0; i < 20000 && !atomic_load(&c->exited); i++) qurt_sleep(100);
    if (!atomic_load(&c->exited)) st = 31;
    if (st != 0) {
        pool_abort_mark(c);
        *packets_seen = atomic_load(&c->packets_seen);
        FARF(ERROR, "sc2-pool: stop st31 packet_exited=0 created=%u exited_cnt=%u (abort marked; SKIP join/destroy/all frees)",
             c->pool_created,
             (unsigned)atomic_load_explicit(&c->pool_exited_cnt, memory_order_acquire));
        *stop_rc = 31; *close_rc = crc; *join_rc = jrc;
        ret = AEE_SUCCESS; goto out;
    }
    if (priv_unconfirmed(c)) goto refuse31; /* S1 before pool_abort_join */
    {
        int pool_rc = pool_abort_join(c);
        if (pool_rc != 0) {
            *packets_seen = atomic_load(&c->packets_seen);
            FARF(ERROR, "sc2-pool: stop abort_join failed rc=%d created=%u exited_cnt=%u (SKIP destroy/all frees)",
                 pool_rc, c->pool_created,
                 (unsigned)atomic_load_explicit(&c->pool_exited_cnt, memory_order_acquire));
            *stop_rc = 31; *close_rc = crc; *join_rc = jrc;
            ret = AEE_SUCCESS; goto out;
        }
    }
    if (priv_unconfirmed(c)) goto refuse31; /* S2 before stats write + flush */
    if (pool_write_stats_to_arena(c) == 0) {
        qurt_mem_cache_clean((qurt_addr_t)0, 0,
                             QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL,
                             QURT_MEM_DCACHE);
    }
    if (priv_unconfirmed(c)) goto refuse31; /* S3 before pool_destroy */
    if (pool_destroy(c) != 0) {
        *packets_seen = atomic_load(&c->packets_seen);
        FARF(ERROR, "sc2-pool: stop destroy failed (SKIP all frees)");
        *stop_rc = 31; *close_rc = crc; *join_rc = jrc;
        ret = AEE_SUCCESS; goto out;
    }
    if (priv_unconfirmed(c)) goto refuse31; /* S4 before dspqueue_close */
    if (c->queue) { crc = (uint32_t)dspqueue_close(c->queue); c->queue = NULL; }
    if (priv_unconfirmed(c)) goto refuse31; /* S5 before free(ringmem) */
    if (c->ringmem) { free(c->ringmem); c->ringmem = NULL; }
    if (priv_unconfirmed(c)) goto refuse31; /* S6 before HAP_munmap2(arena) */
    if (c->arena) { HAP_munmap2(c->arena, (size_t)c->arena_size); c->arena = NULL; }
    if (c->vtcm_rctx) {
        if (priv_unconfirmed(c)) goto refuse31; /* S7 before release_cached */
        HAP_compute_res_release_cached(c->vtcm_rctx);
        if (priv_unconfirmed(c)) goto refuse31; /* S8 before release */
        HAP_compute_res_release(c->vtcm_rctx);
        c->vtcm_rctx = 0;
    }
    if (priv_unconfirmed(c)) goto refuse31; /* S9 before power-request block */
#if (__HEXAGON_ARCH__ >= 79)
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_DCVS_v3; rq.dcvs_v3.set_dcvs_enable=TRUE; rq.dcvs_v3.dcvs_enable=TRUE; HAP_power_set((void*)c,&rq); }
#endif
    *packets_seen = atomic_load(&c->packets_seen);
    FARF(ALWAYS, "sc2: stop rc=%d close=%u join=%u packets=%llu tokens=%llu bad=%llu guard=%llu fault=%llu",
         st, crc, jrc, (unsigned long long)atomic_load(&c->packets_seen),
         (unsigned long long)atomic_load(&c->tokens_computed), (unsigned long long)atomic_load(&c->bad_packets),
         (unsigned long long)atomic_load(&c->guard_refusals), (unsigned long long)atomic_load(&c->fault_packets));
    if (priv_unconfirmed(c)) goto refuse31; /* S10 before final free(c) */
    free(c); ctx_freed = 1; c = NULL;
    *stop_rc = st; *close_rc = crc; *join_rc = jrc;
    ret = AEE_SUCCESS;
    goto out;
refuse31:
    FARF(ERROR, "sc2-priv: stop REFUSED drain_unconfirmed rc=%d (no flush/destroy/free/unmap/release)",
         (int)atomic_load_explicit(&c->priv_drain_fail_rc, memory_order_acquire));
    *packets_seen = atomic_load(&c->packets_seen);
    *stop_rc = 31; *close_rc = 0; *join_rc = 0;
    ret = AEE_SUCCESS;
out:
    if (ctx_freed) h->ctx = NULL; /* nulled before busy release */
    priv_ctrl_release(h);         /* exactly once, every winner exit */
    return ret;
}

AEEResult engine_iface_close(remote_handle64 handle) {
    struct sc2_handle *h = (struct sc2_handle *)handle;
    if (!h) return AEE_EBADPARM;
    int acq = priv_ctrl_acquire(h); /* before any h->ctx read */
    if (acq == 0) return AEE_EITEMBUSY; /* loser: never reads ctx */
    if (acq < 0) return AEE_EBADPARM;
    AEEResult ret = AEE_EBADPARM;
    struct sc2_ctx *c = NULL;
    int ctx_freed = 0;
    if (priv_ctrl_dead(h)) { ret = AEE_EBADPARM; goto out; }
    c = h->ctx;
    if (!c) {
        /* Null path is a successful close: publish dead (release)
         * so later acquirers never touch a ctx; no free(c)
         * applies and bench h is never freed. */
        atomic_store_explicit(&h->priv_ctrl->dead, 1, memory_order_release);
        ret = AEE_SUCCESS; goto out;
    }
    FARF(ERROR, "sc2: close with live ctx (session_stop skipped)");
    atomic_store(&c->killed, 1);
    for (int i = 0; i < 20000 && !atomic_load(&c->exited); i++) qurt_sleep(100);
    if (!atomic_load(&c->exited)) {
        pool_abort_mark(c);
        FARF(ERROR, "sc2-pool: close packet_exited=0 (abort marked; ctx NOT freed)");
        ret = AEE_EFAILED; goto out;
    }
    if (priv_unconfirmed(c)) { /* C1 before pool_abort_join */
        FARF(ERROR, "sc2-priv: close REFUSED drain_unconfirmed rc=%d (no join/destroy/free)",
             (int)atomic_load_explicit(&c->priv_drain_fail_rc, memory_order_acquire));
        ret = AEE_EFAILED; goto out;
    }
    if (pool_abort_join(c) != 0) {
        FARF(ERROR, "sc2-pool: close abort_join failed (ctx NOT freed)");
        ret = AEE_EFAILED; goto out;
    }
    if (priv_unconfirmed(c)) { /* C2 before pool_destroy */
        FARF(ERROR, "sc2-priv: close REFUSED drain_unconfirmed rc=%d (no destroy/free)",
             (int)atomic_load_explicit(&c->priv_drain_fail_rc, memory_order_acquire));
        ret = AEE_EFAILED; goto out;
    }
    if (pool_destroy(c) != 0) {
        FARF(ERROR, "sc2-pool: close destroy failed (ctx NOT freed)");
        ret = AEE_EFAILED; goto out;
    }
    if (priv_unconfirmed(c)) { /* C3 before final free(c) */
        FARF(ERROR, "sc2-priv: close REFUSED drain_unconfirmed rc=%d (no free)",
             (int)atomic_load_explicit(&c->priv_drain_fail_rc, memory_order_acquire));
        ret = AEE_EFAILED; goto out;
    }
    atomic_store_explicit(&h->priv_ctrl->dead, 1, memory_order_release);
    free(c); ctx_freed = 1; c = NULL;
    ret = AEE_SUCCESS;
out:
    if (ctx_freed) h->ctx = NULL; /* nulled before busy release */
    priv_ctrl_release(h);         /* exactly once, every winner exit */
    /* bench close never free(h): handle/ctrl leak for PD lifetime */
    return ret;
}
#else
AEEResult engine_iface_session_stop(remote_handle64 handle, int32_t *stop_rc,
                                    uint32_t *close_rc, uint32_t *join_rc,
                                    uint64_t *packets_seen)
{
    struct sc2_handle *h = (struct sc2_handle *)handle;
    int32_t st = 0; uint32_t crc = 0, jrc = 0;
    *stop_rc = 0; *close_rc = 0; *join_rc = 0; *packets_seen = 0;
    if (!h || !h->ctx) return AEE_EBADPARM;
    struct sc2_ctx *c = h->ctx;
    atomic_store(&c->killed, 1);
    /* callback mode: wait bounded for the quit-driven drain exit */
    for (int i = 0; i < 20000 && !atomic_load(&c->exited); i++) qurt_sleep(100);
    if (!atomic_load(&c->exited)) st = 31;
    /* R3 split: worker abort mark is atomic-safe even if packet thread
     * is live; join+destroy happen ONLY after packet thread exit is
     * confirmed. If packet exit timed out, no join/destroy/free at all
     * (workers see abort at their bounded park slice). On join/destroy
     * failure likewise skip ALL frees/releases: ctx retained, host
     * process abort + fresh process recovery. */
    if (st != 0) {
        pool_abort_mark(c);
        *packets_seen = atomic_load(&c->packets_seen);
        FARF(ERROR, "sc2-pool: stop st31 packet_exited=0 created=%u exited_cnt=%u (abort marked; SKIP join/destroy/all frees)",
             c->pool_created,
             (unsigned)atomic_load_explicit(&c->pool_exited_cnt, memory_order_acquire));
        *stop_rc = 31; *close_rc = crc; *join_rc = jrc;
        return AEE_SUCCESS;
    }
    {
        int pool_rc = pool_abort_join(c);
        if (pool_rc != 0) {
            *packets_seen = atomic_load(&c->packets_seen);
            FARF(ERROR, "sc2-pool: stop abort_join failed rc=%d created=%u exited_cnt=%u (SKIP destroy/all frees)",
                 pool_rc, c->pool_created,
                 (unsigned)atomic_load_explicit(&c->pool_exited_cnt, memory_order_acquire));
            *stop_rc = 31; *close_rc = crc; *join_rc = jrc;
            return AEE_SUCCESS;
        }
        /* Join confirmed + packet exited: write post-stop stats (join rc
         * evidence) into host arena before unmap, flush, then destroy. */
        if (pool_write_stats_to_arena(c) == 0) {
            qurt_mem_cache_clean((qurt_addr_t)0, 0,
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL,
                                 QURT_MEM_DCACHE);
        }
        if (pool_destroy(c) != 0) {
            *packets_seen = atomic_load(&c->packets_seen);
            FARF(ERROR, "sc2-pool: stop destroy failed (SKIP all frees)");
            *stop_rc = 31; *close_rc = crc; *join_rc = jrc;
            return AEE_SUCCESS;
        }
    }
    if (c->queue) { crc = (uint32_t)dspqueue_close(c->queue); c->queue = NULL; }
    if (c->ringmem) { free(c->ringmem); c->ringmem = NULL; }
    if (c->arena) { HAP_munmap2(c->arena, (size_t)c->arena_size); c->arena = NULL; }
    if (c->vtcm_rctx) {
        HAP_compute_res_release_cached(c->vtcm_rctx);
        HAP_compute_res_release(c->vtcm_rctx);
        c->vtcm_rctx = 0;
    }
#if (__HEXAGON_ARCH__ >= 79)
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_DCVS_v3; rq.dcvs_v3.set_dcvs_enable=TRUE; rq.dcvs_v3.dcvs_enable=TRUE; HAP_power_set((void*)c,&rq); }
#endif
    *packets_seen = atomic_load(&c->packets_seen);
    FARF(ALWAYS, "sc2: stop rc=%d close=%u join=%u packets=%llu tokens=%llu bad=%llu guard=%llu fault=%llu",
         st, crc, jrc, (unsigned long long)atomic_load(&c->packets_seen),
         (unsigned long long)atomic_load(&c->tokens_computed), (unsigned long long)atomic_load(&c->bad_packets),
         (unsigned long long)atomic_load(&c->guard_refusals), (unsigned long long)atomic_load(&c->fault_packets));
    free(c);
    h->ctx = NULL;
    *stop_rc = st; *close_rc = crc; *join_rc = jrc;
    return AEE_SUCCESS;
}

AEEResult engine_iface_close(remote_handle64 handle) {
    struct sc2_handle *h = (struct sc2_handle *)handle;
    if (!h) return AEE_EBADPARM;
    if (h->ctx) {
        struct sc2_ctx *c = h->ctx;
        FARF(ERROR, "sc2: close with live ctx (session_stop skipped)");
        /* No free until packet exit AND joins confirmed; split
         * abort/join vs destroy idempotently with stop/init_fail. */
        atomic_store(&c->killed, 1);
        for (int i = 0; i < 20000 && !atomic_load(&c->exited); i++) qurt_sleep(100);
        if (!atomic_load(&c->exited)) {
            pool_abort_mark(c);
            FARF(ERROR, "sc2-pool: close packet_exited=0 (abort marked; ctx NOT freed)");
            return AEE_EFAILED;
        }
        if (pool_abort_join(c) != 0) {
            FARF(ERROR, "sc2-pool: close abort_join failed (ctx NOT freed)");
            return AEE_EFAILED;
        }
        if (pool_destroy(c) != 0) {
            FARF(ERROR, "sc2-pool: close destroy failed (ctx NOT freed)");
            return AEE_EFAILED;
        }
        free(c); h->ctx = NULL;
    }
    free(h);
    return AEE_SUCCESS;
}
#endif /* production stop/close (#else of SC2_A0_PRIV_BENCH) */
