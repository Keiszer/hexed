/*
 * S-C3 M5 Stage 4: Reusable HMX FP16 Prefill GEMM Module for
 *   - mode 734 (628-class Q4_0, 576 B/tile, pair-interleaved FP16 scales)
 *   - mode 735 (731-class Q4_1, 768 B/tile, contiguous tile with FP32 d/m)
 *
 * Computes C[M, N] (FP16 row-major) = A[M, K] (FP16 row-major) * W[N, K]^T
 *
 * Pipeline:
 *   - Coordinator thread (no HVX/HMX lock): unified Hexagon v81 2D DMA ring
 *   - Worker pool (1..6 HVX 128B lock): A interleave, mode 734/735 -> HMX FP16 dequant, C unpack
 *   - Dedicated HMX thread (HAP_compute_res_hmx_lock / weak qurt_hmx_lock, NO HVX lock)
 */
#ifndef SC3_HMX_PREFILL_H
#define SC3_HMX_PREFILL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SC3_HMX_MODE_734     734u
#define SC3_HMX_MODE_735     735u
#ifdef SC3_ALL_FORMATS
#define SC3_HMX_MODE_754     754u /* Q4_1, 640 B/tile: 735 with fp16 d, m pairs */
#endif
#define SC3_HMX_LAYER_NPROJ  7u

typedef struct sc3_hmx_prefill sc3_hmx_prefill_t;

typedef struct {
    /* Optional borrowed compute resource (all 3 non-zero to borrow;
     * otherwise sc3_hmx_prefill_init acquires VTCM + HMX compute resource). */
    unsigned int rctx;
    uint8_t     *vtcm_base;
    size_t       vtcm_size;

    /* Optional overrides (0 = auto-detect / inherit). */
    uint32_t     n_hvx_threads;   /* clamped to [1, 6], hw_nhvx, and hw_nth-2 */
    int          thread_prio;     /* 0 = inherit caller QuRT priority */
    int          manage_power;    /* 1 = power up/down HMX_v2 when owning rctx */
} sc3_hmx_prefill_cfg_t;

typedef struct {
    int32_t  hmx_lock_rc;
    uint32_t n_hvx_threads;
    uint32_t n_chunk_tiles;
    uint64_t ticks_total;
    uint64_t ticks_act_prep;
    uint64_t ticks_dma_wait;
    uint64_t ticks_dequant;
    uint64_t ticks_hmx;
    uint64_t ticks_out_pack;
} sc3_hmx_prefill_stats_t;

typedef struct {
    uint32_t    mode;      /* SC3_HMX_MODE_734 or SC3_HMX_MODE_735 */
    uint32_t    N;         /* output dim (R) */
    uint32_t    K;         /* input dim (K) */
    const void *W;         /* DSP-mapped weight pointer (DDR) */
    const void *A_f16;     /* DSP-mapped FP16 activation pointer [M, K] (DDR) */
    void       *C_f16;     /* DSP-mapped FP16 output pointer [M, N] (DDR) */
} sc3_hmx_prefill_proj_t;

/* Initialize HMX prefill context. Returns 0 on success, non-zero error code otherwise. */
int sc3_hmx_prefill_init(sc3_hmx_prefill_t **out_ctx,
                         const sc3_hmx_prefill_cfg_t *cfg);

/* Destroy context and release any owned resources (safe on NULL). */
void sc3_hmx_prefill_fini(sc3_hmx_prefill_t *ctx);

/* Execute C[M, N] = A[M, K] * W_m734[N, K]^T for `reps` iterations.
 *
 * Preconditions:
 *   - 1 <= M <= 256
 *   - N >= 256 && (N % 256) == 0   (nth=8 strips, rows_per multiple of 32)
 *   - K >= 64  && (K % 64) == 0    (nkt=K/32 even for pair-interleaved scales)
 *   - reps >= 1
 *   - W_m734, A_f16, C_f16 are DSP-mapped virtual addresses (DDR).
 *
 * HVX and HMX locks are acquired only for the duration of this call.
 * Returns 0 on success, non-zero error code otherwise. */
int sc3_hmx_gemm_m734(sc3_hmx_prefill_t *ctx,
                      uint32_t M,
                      uint32_t N,
                      uint32_t K,
                      const void *W_m734,
                      const void *A_f16,
                      void *C_f16,
                      uint32_t reps,
                      sc3_hmx_prefill_stats_t *stats_out);

/* Execute C[M, N] = A[M, K] * W_m735[N, K]^T for `reps` iterations.
 * W_m735 is stored in SC3 mode 735 (mode_pack="731" Q4_1, 768 B per 32x32 tile):
 *   - [0 .. 511]   : 4-K-grouped unsigned Q4_1 nibbles (q in 0..15)
 *   - [512 .. 639] : 32 FP32 scales d[row]
 *   - [640 .. 767] : 32 FP32 minimums m[row]
 *   - Dequant      : w = d * q + m
 *
 * Preconditions:
 *   - 1 <= M <= 256
 *   - N >= 256 && (N % 256) == 0
 *   - K >= 32  && (K % 32) == 0
 *   - reps >= 1
 *   - W_m735, A_f16, C_f16 are DSP-mapped virtual addresses (DDR).
 *
 * HVX and HMX locks are acquired only for the duration of this call.
 * Returns 0 on success, non-zero error code otherwise. */
int sc3_hmx_gemm_m735(sc3_hmx_prefill_t *ctx,
                      uint32_t M,
                      uint32_t N,
                      uint32_t K,
                      const void *W_m735,
                      const void *A_f16,
                      void *C_f16,
                      uint32_t reps,
                      sc3_hmx_prefill_stats_t *stats_out);

/* Execute all 7 linear projections of one transformer layer for `reps` iterations,
 * keeping worker threads and HVX/HMX locks alive across all projections in the call
 * and releasing them on return.
 *
 * `proj_stats` (optional) receives summed ticks over `reps` per projection.
 * `total_stats` (optional) receives total wall ticks and summed stage ticks over `reps`.
 * Returns 0 on success, non-zero error code otherwise. */
int sc3_hmx_prefill_layer_gemms(sc3_hmx_prefill_t *ctx,
                                uint32_t M,
                                const sc3_hmx_prefill_proj_t projs[SC3_HMX_LAYER_NPROJ],
                                uint32_t reps,
                                sc3_hmx_prefill_stats_t proj_stats[SC3_HMX_LAYER_NPROJ],
                                sc3_hmx_prefill_stats_t *total_stats);

/* Variable-length multi-GEMM: same one-spawn/one-join batching mechanism as
 * sc3_hmx_prefill_layer_gemms, generalized to 1..SC3_HMX_LAYER_NPROJ
 * projections executed back-to-back in the given order (plans precomputed,
 * unit scales/DMA ring/pipe set up once, worker threads and HVX/HMX locks
 * alive across all projections in the call, released on return). On failure
 * the inner loop breaks immediately (later projections are not executed)
 * and the error is propagated, preserving sequential-failure semantics.
 * `proj_stats` (optional) receives per-projection ticks for the first
 * n_projs entries; `total_stats` (optional) receives summed ticks.
 * Returns 0 on success, non-zero error code otherwise. */
int sc3_hmx_prefill_multi_gemm(sc3_hmx_prefill_t *ctx,
                               uint32_t M,
                               const sc3_hmx_prefill_proj_t *projs,
                               uint32_t n_projs,
                               uint32_t reps,
                               sc3_hmx_prefill_stats_t *proj_stats,
                               sc3_hmx_prefill_stats_t *total_stats);

#ifdef SC3_M5_HMX_RESIDENT
/* Stage-2 chunk-resident workers (semaphore-park form; requires
 * SC3_M5_PREFILL + SC3_M5_HMX_BATCH): spawn once at chunk entry
 * (sc3_hmx_resident_begin), wake+execute one group per
 * sc3_hmx_resident_wake (HVX+HMX unlock-on-park, scales re-init per
 * wake, generation recheck before any job), join-all before chunk
 * exit (sc3_hmx_resident_end, idempotent). Zero pool job kinds. */
int sc3_hmx_resident_begin(sc3_hmx_prefill_t *ctx);
int sc3_hmx_resident_wake(sc3_hmx_prefill_t *ctx,
                          uint32_t M,
                          const sc3_hmx_prefill_proj_t *projs,
                          uint32_t n_projs,
                          sc3_hmx_prefill_stats_t *proj_stats,
                          sc3_hmx_prefill_stats_t *total_stats);
int sc3_hmx_resident_end(sc3_hmx_prefill_t *ctx);
int sc3_hmx_resident_active(sc3_hmx_prefill_t *ctx);
/* Scales-reinit entry: rewrite unit scales at the VTCM base region
 * (all plans share this offset); called on every wake. */
void sc3_hmx_resident_scales_reinit(sc3_hmx_prefill_t *ctx);
#endif /* SC3_M5_HMX_RESIDENT */

#ifdef SC3_HMX_LIFE_PROBE
/* Dev-only Stage-0 lifecycle probe (never in validated builds; guarded
 * dev-only instrumentation agreed for that experiment): cumulative
 * QTimer sums (ticks) of the segments outside the exec window inside
 * sc3_hmx_prefill_multi_gemm, plus the multi-GEMM call count, plus the
 * NC-H5/NC-H7 fault-injection knobs (device negative controls, executed
 * only from the dev M5 probe harness; inert by default). */
typedef struct {
    uint64_t plan_ticks;    /* sc3_plan_gemm loop over the group */
    uint64_t setup_ticks;   /* unit scales + DMA ring reset + pipe alloc */
    uint64_t spawn_ticks;   /* sc3_spawn_workers */
    uint64_t join_ticks;    /* sc3_stop_and_join_workers */
    uint64_t calls;         /* sc3_hmx_prefill_multi_gemm invocations */
    int32_t  fail_at_proj;  /* NC-H7: >=0 fails before this proj index (rep 0) */
    uint32_t poison_after_first; /* NC-H5: nonzero XORs A after proj 0 (rep 0) */
#ifdef SC3_M5_HMX_RESIDENT
    /* Stage-2 resident counters (pack C; dev only). Samples are per-wake
     * QTimer ticks (sem_up->ready barrier, scales reinit included). */
    uint32_t res_spawns;
    uint32_t res_joins;
    uint32_t res_wakes;
    uint32_t res_lock_fail_hvx;
    uint32_t res_lock_fail_hmx;
    uint32_t res_wake_timeouts;
    uint64_t res_wake_ticks_total;
    uint64_t res_scales_ticks_total;
    uint64_t res_wake_samples[256];
    uint32_t res_wake_n;
    uint32_t res_force_wake_fail_at; /* T4 dev knob: 1-based wake idx to fail, 0=off */
    uint32_t res_skip_scales;        /* T3 dev knob: nonzero skips scales reinit */
#endif /* SC3_M5_HMX_RESIDENT */
} sc3_hmx_life_probe_t;
void sc3_hmx_life_probe_reset(void);
void sc3_hmx_life_probe_get(sc3_hmx_life_probe_t *out);
void sc3_hmx_life_probe_add_spawn_join(uint64_t spawn_ticks, uint64_t join_ticks);
void sc3_hmx_life_probe_set_fail_at(int32_t proj_idx);
void sc3_hmx_life_probe_set_poison_after_first(uint32_t on);
#ifdef SC3_M5_HMX_RESIDENT
void sc3_hmx_life_probe_set_res_force_wake_fail_at(uint32_t wake_idx);
void sc3_hmx_life_probe_set_res_skip_scales(uint32_t on);
#endif /* SC3_M5_HMX_RESIDENT */
#endif /* SC3_HMX_LIFE_PROBE */

#ifdef __cplusplus
}
#endif

#endif /* SC3_HMX_PREFILL_H */
