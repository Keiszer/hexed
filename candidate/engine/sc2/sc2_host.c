/* S-C2 host driver (adapted from S-C1): engine session over dspqueue
 * (E1 conditions), RAW factored-dispatch parity vs the stock m2 bodies
 * (poisoned dest, per-element bitwise compare), C1 guard probes,
 * N-layer in-DSP graph numerics vs the Slice-B fp32 (+ same-act-quant
 * for 628) oracles, WP-B4 benches (E6/D9/VTCM guard), transport
 * survival/latency with the shipped spin-then-block read policy, and
 * the fault->teardown/reopen proof. No tok/s is claimed: compute-token
 * wall times are observations only.
 * Usage: sc2_host2 <libengine-sc2-v81.so> <synth2.gguf> <702|628> <refdir> [spin_us]
 */
#define _DEFAULT_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <limits.h>
#include <unistd.h>
#include <signal.h>
#include <sys/stat.h>
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdDef.h"
#include <dspqueue.h>
#include "engine_iface.h"
#define GGML_COMMON_IMPL_C 1
#include "ggml-quants.h"
#include "synth_model.h"
#include "gguf_reader.h"
#include "cpu_ref.h"
#include "sc2_layout.h"
#include "sc2_writers.h"
#include "sc2_parity_gen.h"
#include "sc2_loader.h"

#ifndef SC2_HOST_NLAYER
#define SC2_HOST_NLAYER 2
#endif
_Static_assert(SC2_HOST_NLAYER >= 1 && SC2_HOST_NLAYER <= 8, "host nlayer 1..8");
_Static_assert(SC2_HOST_NLAYER == SLICEB_N_LAYER, "compile with -DSLICEB_N_LAYER matching -DSC2_HOST_NLAYER");
_Static_assert(SC2_D_MODEL == SLICEB_D_MODEL && SC2_VOCAB == SLICEB_VOCAB &&
               SC2_FFN_DIM == SLICEB_FFN_DIM && SC2_N_HEAD == SLICEB_N_HEAD &&
               SC2_N_KV_HEAD == SLICEB_N_KV_HEAD && SC2_HEAD_DIM == SLICEB_HEAD_DIM &&
               SC2_SEQ_MAX == SLICEB_SEQ_MAX && SC2_NTH == SLICEB_NTH,
               "sc2 dims must mirror synth_model.h");

static const int SEQ_TOKENS[] = { 11, 257, 3, 1024, 42, 1999, 7, 512,
                                  100, 800, 1500, 63, 2048, 17, 1234, 890 };
#define SEQ_LEN ((int)(sizeof SEQ_TOKENS / sizeof SEQ_TOKENS[0]))
#define RD_TIMEOUT_US 2000000u
#define WR_TIMEOUT_US 2000000u

/* ---------------- A0 timing (opt-in; default OFF) ----------------
 * SC2_A0_TIMING=1       -> every graph/raw packet armed
 * SC2_A0_TIMING_ALT=1   -> alternate off/on per graph pos / per raw call
 * SC2_A0_OVERHEAD=1     -> run the paired raw-GEMV off/on overhead phase
 * SC2_A0_OVERHEAD_REPS=N (default 20 pairs/case, ABBA per pair)
 * SC2_A0_POOL=1         -> isolated pool probe sessions first (opt-in)
 * Default (unset): no A0 flag is ever sent; numerics unchanged. */
/* SC2_A0_POOL=1 -> run the isolated pool probe sessions (paired
 * sequential/pooled RAW, partial-create + worker-hang injections)
 * before the main session; the main battery itself then runs with the
 * pooled bit never set (sequential regression in the same process). */
static int g_a0_pool_requested = 0;
static int g_a0_pool_terminal = 0;
static int g_a0_pool_recovery = 0;
/* A0-K8192 RAW phase (opt-in, fresh process per gated arm):
 * SC2_A0_K8192=1       -> enlarged RAW scratch only (compute_layout)
 * SC2_A0_K8192=seq|p1|p2|p4|p8|perf -> scratch + dedicated phase
 * SC2_A0_K8192_FORCE_SHORT=1 -> test-only: force the DEFAULT scratch
 *   while a K8192 phase is requested (negative bounds test; main
 *   refuses before alloc/write). Default sessions are unchanged:
 *   enlarged scratch is never carried into non-K8192 sessions, and
 *   graph/dispatch defaults are untouched. */
#define A0K8192_R 12096
#define A0K8192_K 8192
#define A0K8192_CASE_NAME "K12096x8192"
#define A0K8192_SEED 0x5C10000000000003ull /* MUST match sc2_parity_m2.c */
static int g_a0_k8192_scratch = 0;
static int g_a0_k8192_kind = 0; /* 0 none, 1 seq-gate, 2 pooled-gate, 3 perf, -1 bad */
static uint32_t g_a0_k8192_active = 0; /* pooled-gate active in {1,2,4,8} */
/* A0 pooled-graph phases (opt-in, fresh process each):
 * SC2_A0_GRAPH_G0=1      -> seq-only reset proof (kind 1, active 0)
 * SC2_A0_GRAPH_ACTIVE=N  -> correctness gate for active N in {1,2,4,8}
 * SC2_A0_GRAPH_ABBA=1    -> same-session ABBA perf (blocks env below)
 * SC2_A0_GRAPH_LIFE=1    -> lifecycle: pooled token -> fault -> no
 *                           reset/retry -> reopen; partial-create graph
 *                           failure; x20 open/close
 * SC2_A0_GRAPH_BLOCKS=N  -> ABBA blocks (default 5)
 * SC2_A0_RESID_ABBA=1    -> A0-residual Phase-1 bracket ABBA (kind 5)
 * SC2_A0_RESID_TOGGLE=1  -> A0-residual Phase-2 toggle ABBA (kind 6)
 * SC2_A0_RESID_DEBUG=1   -> A0-residual toggle/bitmap/fault spot-checks (kind 7)
 * SC2_A0_RESID_BLOCKS=N  -> resid ABBA blocks (default 5, minimum 5) */
static int g_a0_graph_kind = 0; /* 0 none, 1 g0, 2 gate, 3 abba, 4 life, -1 bad */
static uint32_t g_a0_graph_active = 0;
static int g_a0_graph_blocks = 5;
static int g_graph_pool_seen = 0; /* first pooled graph token per session = cold */
/* A0-residual phases (opt-in, fresh process each; kinds extend
 * g_a0_graph_kind): SC2_A0_RESID_ABBA=1 -> Phase-1 bracket ABBA
 * (p1/p8, >=5 blocks, arm-boundary snapshots, farf asserted ON);
 * SC2_A0_RESID_TOGGLE=1 -> gated Phase-2 FARF-toggle ABBA;
 * SC2_A0_RESID_DEBUG=1 -> toggle/bitmap/fault-gate spot-checks.
 * SC2_A0_RESID_BLOCKS=N -> blocks for ABBA kinds (default 5). */
static int g_a0_resid_blocks = 5;
/* A0 cal-graph phases (cal-only pair, opt-in, fresh process each):
 * SC2_A0_CAL_GRAPH=seq     -> strict seq-only 16-token gate (oracle
 *                             published strictly; no transferred
 *                             exceptions; guard probes after replay)
 * SC2_A0_CAL_GRAPH=p1|p2|p4|p8 -> pooled gate vs seq capture, bitwise
 *                             Tier-3 over all stages/logits/KV
 * SC2_A0_CAL_GRAPH=abba    -> same-session interleaved ABBA
 *                             [seq,A,A,seq] x >=5 blocks per active,
 *                             success-FARF OFF via the validated
 *                             boundary setter (restore ON at end),
 *                             cold token separated, timing-off
 *                             overhead arms (resid_snap machinery)
 * Refused at runtime unless this binary is the cal shape
 * (NL8/D2048/FFN2048/V4096/H16/KV8/HD128/SEQ64), so the default
 * synth2 binary can never silently run a "cal" session. */
static int g_a0_cal_kind = 0; /* 0 none, 1 seq, 2 pooled-gate, 3 abba, -1 bad */
static uint32_t g_a0_cal_active = 0;
static int g_a0_cal_blocks = 5;
/* A0-cache E1 phases (opt-in, fresh process each; synth2 or cal pair):
 * SC2_A0_CACHE_GRAPH=seq     -> A capture (oracle) + B (skip) seq arm
 *                               + guard probes (gateup/qkvreuse-invalid
 *                               combos and bits >=14 must refuse)
 * SC2_A0_CACHE_GRAPH=p1|p2|p4|p8 -> pooled B-flag gate vs A capture
 * SC2_A0_CACHE_GRAPH=abba    -> same-session [A,B,B,A] x>=5 seq ABBA
 *                               (+ timing-off A/B control arms)
 * SC2_A0_CACHE_BLOCKS=N      -> ABBA blocks (default 5, minimum 5)
 * Arms are named cA (flag clear) / cB (SC2_FLAG_A0_SKIP_POSTATN set). */
static int g_a0_cache_kind = 0; /* 0 none, 1 seq, 2 pooled-gate, 3 abba, -1 bad */
static uint32_t g_a0_cache_active = 0;
static int g_a0_cache_blocks = 5;
/* A0 Phase-2A gate/up phases (opt-in, fresh process each; synth2 or
 * cal pair, exact-shape preflight):
 * SC2_A0_GATEUP=seq -> stock capture (oracle) + gateup seq arm
 *                      + guard probes (gateup invalid combos refuse)
 * SC2_A0_GATEUP=p8  -> stock capture (oracle) + gateup pooled-p8 arm
 * SC2_A0_GATEUP=abba -> same-session [stock,opt,opt,stock] x>=5 blocks
 *                        per active in {0,8} (cal: FARF OFF validated +
 *                        resid snapshots; synth2: plain precedent),
 *                        plus timing-off stock/opt control arms.
 * SC2_A0_GATEUP_BLOCKS=N -> ABBA blocks (default 5, minimum 5).
 * Arms are named seq/p8 (stock) and seqGU/p8GU (gateup opt-in).
 * Stock arms are flag-clear; opt arms set SC2_FLAG_A0_GATEUP. */
static int g_a0_gateup_kind = 0; /* 0 none, 1 seq-gate, 2 p8-gate, 3 abba, -1 bad */
static int g_a0_gateup_blocks = 5;
/* A0 O1 QKV-reuse phases (opt-in, fresh process each; synth2 or cal
 * pair, exact-shape preflight):
 * SC2_A0_QKVREUSE=seq -> stock capture (oracle) + seq arms GU/QR/GQ
 *                        + guard probes (qkvreuse invalid combos refuse)
 * SC2_A0_QKVREUSE=p8  -> stock capture (oracle) + p8 arms GU/QR/GQ
 * SC2_A0_QKVREUSE=abba -> same-session marginal [ctrl,opt,opt,ctrl]
 *                         x>=5 blocks per active in {0,8}, ctrl =
 *                         gateup-only, opt = gateup+qkvreuse (cal:
 *                         FARF OFF validated + resid snapshots;
 *                         synth2: plain precedent), plus timing-off
 *                         ctrl/opt control arms.
 * SC2_A0_QKVREUSE_BLOCKS=N -> ABBA blocks (default 5, minimum 5).
 * Arms are named seq/p8 (stock), seqGU/p8GU (gateup only), seqQR/
 * p8QR (qkvreuse only), seqGQ/p8GQ (both bits). */
static int g_a0_qkvreuse_kind = 0; /* 0 none, 1 seq-gate, 2 p8-gate, 3 abba, -1 bad */
static int g_a0_qkvreuse_blocks = 5;
/* A0 combined-best ABBA (opt-in, fresh process; synth2 or cal pair,
 * exact-shape preflight; host-only -- no DSP change, bits 12+13 and
 * the pool wire flags already compose per token):
 * SC2_A0_COMBINED=abba -> same-session combined [stockSeq,optGQ,
 *                         optGQ,stockSeq] x>=5 blocks, opt active is
 *                         shape-selected (cal NL8: p8GQ; synth2: seqGQ
 *                         because synth2 pooling regresses),
 *                         FARF OFF validated + boundary snapshots on
 *                         BOTH shapes, stock-seq capture arm first,
 *                         timing-off stock/opt control pair last.
 * SC2_A0_COMBINED=abba_p8 -> same, opt active forced to 8 (p8GQ;
 *                         contextual synth2 pattern, excluded from
 *                         primary exit acceptance).
 * SC2_A0_COMBINED_BLOCKS=N -> ABBA blocks (default 5, minimum 5).
 * Arms are named seq (stockSeq, flag-clear) and p8GQ/seqGQ (bits
 * 12+13 set). Stock capture is the Tier-3/oracle reference. */
static int g_a0_combined_kind = 0; /* 0 none, 1 abba, 2 abba_p8, -1 bad */
static int g_a0_combined_blocks = 5;
/* A0 VT-UP1D phases (opt-in, fresh process each; synth2 or cal pair,
 * exact-shape preflight; default-OFF bit14, UP GEMV only):
 * SC2_A0_VTOUT=seq -> stock capture (oracle) + VT seq arm
 *                        + guard probes (bit15/VT-combo refusals)
 * SC2_A0_VTOUT=p8  -> stock capture (oracle) + VT pooled-p8 arm
 * SC2_A0_VTOUT=abba -> shape-selected ABBA (cal p8VT; synth2 seqVT)
 * SC2_A0_VTOUT=abba_seq -> ABBA force opt active 0 (seqVT)
 * SC2_A0_VTOUT=abba_p8  -> ABBA force opt active 8 (p8VT)
 * ABBA pattern (active-matched brackets): [stockActive, VTActive,
 * VTActive, stockActive] x>=5 blocks, stock-seq capture arm first,
 * cache_counts=1 + FARF OFF validated + boundary snapshots on both
 * shapes, timing-off stock/VT pair last. Arms seqVT/p8VT set
 * SC2_FLAG_A0_VTOUT; stock arms are flag-clear. No stage/poison/
 * oracle exemption: the DSP bulk drain materializes DDR up. */
static int g_a0_vtout_kind = 0; /* 0 none, 1 seq, 2 p8, 3 abba, 4 abba_seq, 5 abba_p8, -1 bad */
static int g_a0_vtout_blocks = 5;
/* A0 DEFER-UP1 phases (opt-in, fresh process each; synth2 or cal pair,
 * exact-shape preflight; default-OFF bit15, UP GEMV only, SEQUENTIAL
 * only -- pooled refused DSP-side):
 * SC2_A0_DEFER=seq  -> stock capture (oracle) + DEFER seq arm
 *                      + guard probes (bit16/defer-combo refusals)
 * SC2_A0_DEFER=abba -> three-arm ABBA seq (active 0):
 *   [stock, DEFER, VT, VT, DEFER, stock] x>=5 blocks, stock-seq
 *   capture first, FARF OFF validated + boundary snapshots,
 *   cache_counts=1, timing-off stock/DEFER/VT triple last.
 * DEFER arms set SC2_FLAG_A0_DEFER; VT arms set SC2_FLAG_A0_VTOUT;
 * stock arms are flag-clear. No stage/poison/oracle exemption. */
static int g_a0_defer_kind = 0; /* 0 none, 1 seq, 2 abba, -1 bad */
static int g_a0_defer_blocks = 5;
#if defined(SC2_A0_PRIV_BENCH)
/* A0-PRIV-R1 bench phases (opt-in, fresh process each; bench builds
 * only -- numbers below are host-side selectors, no wire bit):
 * SC2_A0_PRIV=seq -> stock capture (oracle) + PRIV arm (NC builds)
 * SC2_A0_PRIV=abba -> capture + [stock,PRIV,PRIV,stock] x>=5 timing-on
 *                     then timing-off, seq only, FARF ON read-only
 * SC2_A0_PRIV=gate -> sacrificial guard session (synth2, per mode)
 * SC2_A0_PRIV=simfail -> pre-push sim drain failure (process rc 4)
 * SC2_A0_PRIV=simclose -> sim fail + direct close refusal (rc 4)
 * SC2_A0_PRIV=recovery -> fresh-process stock RAW + close OK (rc 0)
 * SC2_A0_PRIV_BLOCKS=N (default 5, minimum 5)
 * SC2_A0_PRIV_TIMING=on|off (seq kind only, default on) */
static int g_a0_priv_kind = 0; /* 0 none, 1 seq, 2 abba, 3 gate, 4 simfail, 5 simclose, 6 recovery, -1 bad */
static int g_a0_priv_blocks = 5;
static int g_a0_priv_timing = 1;
#endif
static int g_a0_timing_mode = 0; /* 0 off, 1 on, 2 alt */
static int g_a0_overhead_requested = 0;
static int g_a0_overhead_reps_env = 20;
static uint32_t g_a0_raw_call_ctr = 0;
static uint32_t a0_graph_flag(int pos) {
    if (g_a0_timing_mode == 1) return SC2_FLAG_A0_TIMING;
    if (g_a0_timing_mode == 2) return (pos & 1) ? SC2_FLAG_A0_TIMING : 0u;
    return 0u;
}
static uint32_t a0_raw_flag_global(uint32_t resid_mode) {
    uint32_t f = resid_mode;
    if (g_a0_timing_mode == 1) f |= SC2_FLAG_A0_TIMING;
    else if (g_a0_timing_mode == 2) { if (g_a0_raw_call_ctr & 1u) f |= SC2_FLAG_A0_TIMING; }
    if (g_a0_timing_mode == 2) g_a0_raw_call_ctr++;
    return f;
}
/* Identity: legacy == sum(exclusive excl final)+residual;
 * v2 == sum(exclusive incl final)+residual; SUB <= parent. */
static int a0_identity_ok(const struct sc2_rsp *rsp) {
    if (!rsp->a0_timing_on) return 0;
    uint64_t sum_excl = 0;
    for (uint32_t i = 0; i <= SC2_A0_ACT_DMA; i++) sum_excl += rsp->a0_ticks[i];
    uint64_t resid = rsp->a0_ticks[SC2_A0_RESIDUAL];
    if (sum_excl + resid != rsp->dsp_ticks) return 0;
    if (sum_excl + rsp->a0_ticks[SC2_A0_FINAL_FLUSH] + resid != rsp->dsp_ticks_v2) return 0;
    if (rsp->a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA] > rsp->a0_ticks[SC2_A0_GEMV_KERNEL]) return 0;
    if (rsp->a0_ticks[SC2_A0_SUB_ATTN_DMA] > rsp->a0_ticks[SC2_A0_ATTN]) return 0;
    if (rsp->a0_ticks[SC2_A0_SUB_FLUSH_TARGETED] > rsp->a0_ticks[SC2_A0_KV_APPEND]) return 0;
    return 1;
}
/* Pool summary word (a0_reserved0, pooled packets only; see layout). */
static uint32_t pool_summary_active(uint32_t w) { return w & 0xFu; }
static uint32_t pool_summary_created(uint32_t w) { return (w >> 8) & 0xFu; }
static uint32_t pool_summary_badseg(uint32_t w) { return (w >> 16) & 0xFFu; }
static uint32_t pool_summary_lockform(uint32_t w) { return (w >> 24) & 0x3u; }
static int rsp_pool_fields_zero(const struct sc2_rsp *rsp) {
    return rsp->a0_reserved0 == 0 && rsp->a0_pool_wall_ticks == 0 &&
           rsp->a0_pool_worker_sum_ticks == 0 && rsp->a0_pool_window_ticks == 0 &&
           rsp->a0_pool_sync_ticks == 0 && rsp->a0_pool_worker_max_ticks == 0 &&
           rsp->a0_pool_arrived == 0 && rsp->a0_pool_reserved1 == 0 &&
           rsp->a0_pool_reserved2 == 0;
}
static uint64_t median_u64(const uint64_t *s, size_t n); /* def after cmp_u64 */

static uint64_t now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
static uint64_t median_u64(const uint64_t *s, size_t n) {
    if (!n) return 0;
    uint64_t *sorted = malloc(n * sizeof(uint64_t));
    if (!sorted) return 0;
    memcpy(sorted, s, n * sizeof(uint64_t));
    qsort(sorted, n, sizeof(uint64_t), cmp_u64);
    uint64_t v = sorted[n / 2];
    free(sorted);
    return v;
}
static void report(const char *phase, const uint64_t *s, size_t n, uint64_t errors) {
    if (n == 0) { printf("RESULT phase=%s n=0\n", phase); return; }
    uint64_t *sorted = malloc(n * sizeof(uint64_t));
    memcpy(sorted, s, n * sizeof(uint64_t));
    qsort(sorted, n, sizeof(uint64_t), cmp_u64);
    double sum = 0; for (size_t i = 0; i < n; i++) sum += (double)s[i];
    printf("RESULT phase=%s n=%zu mean_us=%.3f p50_us=%.3f p99_us=%.3f p999_us=%.3f min_us=%.3f max_us=%.3f errors=%llu\n",
           phase, n, sum / (double)n / 1000.0,
           sorted[n/2] / 1000.0, sorted[(size_t)(n*0.99)] / 1000.0,
           sorted[(size_t)(n*0.999)] / 1000.0, sorted[0] / 1000.0,
           sorted[n-1] / 1000.0, (unsigned long long)errors);
    fflush(stdout);
    free(sorted);
}
static double percentile_us(const uint64_t *s, size_t n, double q) {
    if (!n) return 0;
    uint64_t *sorted = malloc(n * sizeof(uint64_t));
    memcpy(sorted, s, n * sizeof(uint64_t));
    qsort(sorted, n, sizeof(uint64_t), cmp_u64);
    double v = sorted[(size_t)(n * q)] / 1000.0;
    free(sorted);
    return v;
}

/* ---------------- metrics (Slice-B formulas) ---------------- */
typedef struct { double cos, maxabs, maxref; } metrics_t;
static metrics_t metrics_of(const float *a, const float *b, int n) {
    double dot = 0, na = 0, nb = 0, mx = 0, mr = 0;
    for (int i = 0; i < n; i++) {
        double x = a[i], y = b[i], d = fabs(x - y);
        dot += x * y; na += x * x; nb += y * y;
        if (d > mx) mx = d;
        if (fabs(y) > mr) mr = fabs(y);
    }
    metrics_t m; m.cos = (na > 0 && nb > 0) ? dot / sqrt(na * nb) : 0.0;
    m.maxabs = mx; m.maxref = mr; return m;
}
typedef struct {
    double worst_cos, worst_rel;
    char worst_name[64];
    int miss9999, below999, nstages;
} cmp_stats_t;
static void cmp_stats_init(cmp_stats_t *s) { memset(s, 0, sizeof(*s)); s->worst_cos = 1.0; }
static void cmp_one(cmp_stats_t *st, const char *tag, int pos, const char *label,
                    const float *dsp, const float *ref, int n) {
    metrics_t mm = metrics_of(dsp, ref, n);
    double rel = mm.maxref > 0 ? mm.maxabs / mm.maxref : mm.maxabs;
    printf("%s pos=%d %-24s cos=%.8f maxabs=%.3g maxabs_rel=%.3g\n", tag, pos, label, mm.cos, mm.maxabs, rel);
    st->nstages++;
    if (mm.cos < st->worst_cos) { st->worst_cos = mm.cos; snprintf(st->worst_name, sizeof st->worst_name, "%s", label); }
    if (rel > st->worst_rel) st->worst_rel = rel;
    if (mm.cos < 0.9999) st->miss9999++;
    if (mm.cos < 0.999) st->below999++;
}

/* ---------------- domain / session (E1 pattern, replicated) ---------------- */
static uint32_t g_eff_domain = CDSP_DOMAIN_ID;
static char g_dom_name[64] = "cdsp";
static int try_effective(const char *name) {
    struct remote_rpc_effective_domain_id eff;
    memset(&eff, 0, sizeof(eff));
    eff.domain_name = (char *)name;
    eff.domain_name_len = (uint32_t)strlen(name);
    eff.session_id = 0;
    int err = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, (void *)&eff, sizeof(eff));
    printf("host: GET_EFFECTIVE_DOMAIN_ID(name=%s) rc=%d eff=%u\n", name, err, eff.effective_domain_id);
    if (err == 0 && eff.effective_domain_id != 0) {
        g_eff_domain = eff.effective_domain_id;
        snprintf(g_dom_name, sizeof(g_dom_name), "%s", name);
        return 0;
    }
    return -1;
}
static int resolve_effective_domain(void) {
    system_req_payload info;
    memset(&info, 0, sizeof(info));
    info.id = FASTRPC_GET_DOMAINS;
    info.sys.domains = NULL;
    info.sys.max_domains = 0;
    info.sys.flags = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);
    int err = remote_system_request(&info);
    printf("host: GET_DOMAINS(count probe) rc=%d num=%d\n", err, info.sys.num_domains);
    if (err == 0 && info.sys.num_domains > 0) {
        fastrpc_domain doms[16];
        memset(doms, 0, sizeof(doms));
        info.sys.domains = doms;
        info.sys.max_domains = 16;
        err = remote_system_request(&info);
        printf("host: GET_DOMAINS(fetch) rc=%d num=%d\n", err, info.sys.num_domains);
        int n = info.sys.num_domains < 16 ? info.sys.num_domains : 16;
        for (int i = 0; i < n; i++)
            printf("host: domain[%d] type=%d id=%d name='%s' status=%d instance=%d\n",
                   i, (int)doms[i].type, doms[i].id, doms[i].name, doms[i].status, doms[i].instance_id);
        for (int i = 0; i < n; i++) {
            if (doms[i].type != FASTRPC_NSP || !doms[i].status) continue;
            if (try_effective(doms[i].name) == 0) return 0;
            g_eff_domain = (uint32_t)doms[i].id;
            snprintf(g_dom_name, sizeof(g_dom_name), "%s", doms[i].name);
            printf("host: using discovered id=%u name=%s directly\n", g_eff_domain, g_dom_name);
            return 0;
        }
    }
    if (try_effective("nsp1000") == 0) return 0;
    if (try_effective("cdsp") == 0) return 0;
    printf("host: effective domain resolution failed, using physical %u/%s\n", g_eff_domain, g_dom_name);
    return -1;
}

struct session {
    remote_handle64 handle;
    dspqueue_t queue;
    uint64_t queue_id;
    uint32_t mode;
    uint32_t seq_next;      /* next expected seq (valid-magic writes) */
    uint64_t submitted;     /* every packet written */
    uint64_t errors;
    uint32_t worker_tid;
    uint32_t spin_us;       /* shipped spin-then-block budget */
    void *arena_base;
    int arena_fd;
    uint64_t arena_size;
    uint32_t vtcm_size;
};
static int send_req(struct session *s, struct sc2_req *req, int valid_magic,
                    int seq_override, uint32_t seq_value) {
    /* caller owns the filled template (op/token/mode/...); only the
       seq + magic words are stamped here */
    req->seq = seq_override ? seq_value : s->seq_next;
    req->magic = valid_magic ? SC2_MAGIC_PKT : 0xDEADBEEFu;
    int err = dspqueue_write(s->queue, 0, 0, NULL, sizeof(*req),
                             (const uint8_t *)req, WR_TIMEOUT_US);
    if (err != 0) { printf("host: dspqueue_write op=%u seq=%u rc=0x%x\n", req->op, req->seq, (unsigned)err); s->errors++; return err; }
    s->submitted++;
    if (valid_magic) s->seq_next++;
    return 0;
}
/* shipped read policy: spin dspqueue_read_noblock for spin_us, then block.
 * spin_us==0 is the pure-blocking policy (measured comparison only). */
static uint64_t g_rsp_mlen_validated = 0;
static int rsp_mlen_check(struct session *s, uint32_t mlen) {
    /* Explicit response-length validation (both read branches): a
     * mismatched host/DSP pair must fail loudly, never silently
     * truncate/pad. sizeof(sc2_rsp) is the v4 pair size. */
    if (mlen != sizeof(struct sc2_rsp)) {
        printf("host: RSP_MLEN_MISMATCH mlen=%u expect=%zu\n", mlen,
               sizeof(struct sc2_rsp));
        s->errors++;
        return -1;
    }
    if (g_rsp_mlen_validated++ == 0)
        printf("host: RSP_MLEN_OK first validated mlen=%u sizeof_rsp=%zu SC2_VERSION=%u\n",
               mlen, sizeof(struct sc2_rsp), SC2_VERSION);
    return 0;
}
static int recv_rsp(struct session *s, struct sc2_rsp *rsp, uint32_t spin_us) {
    if (spin_us) {
        uint64_t deadline = now_ns() + (uint64_t)spin_us * 1000ull;
        for (;;) {
            uint32_t flags = 0, nb = 0, mlen = sizeof(*rsp);
            struct dspqueue_buffer bufs[1];
            memset(bufs, 0, sizeof(bufs));
            memset(rsp, 0, sizeof(*rsp));
            int err = dspqueue_read_noblock(s->queue, &flags, 0, &nb, bufs,
                                            sizeof(*rsp), &mlen, (uint8_t *)rsp);
            if (err == 0) return rsp_mlen_check(s, mlen);
            if (err != (int)AEE_EWOULDBLOCK && err != (int)AEE_EEXPIRED) {
                printf("host: read_noblock rc=0x%x\n", (unsigned)err); s->errors++; return err;
            }
            if (now_ns() > deadline) break; /* fall through to blocking */
        }
    }
    uint32_t flags = 0, nb = 0, mlen = sizeof(*rsp);
    struct dspqueue_buffer bufs[1];
    memset(bufs, 0, sizeof(bufs));
    memset(rsp, 0, sizeof(*rsp));
    int err = dspqueue_read(s->queue, &flags, 0, &nb, bufs, sizeof(*rsp), &mlen,
                            (uint8_t *)rsp, RD_TIMEOUT_US);
    if (err != 0) { printf("host: dspqueue_read rc=0x%x\n", (unsigned)err); s->errors++; return err; }
    return rsp_mlen_check(s, mlen);
}
static int sync_packet(struct session *s, struct sc2_req *req, int valid_magic,
                       int seq_override, uint32_t seq_value, uint32_t spin_us,
                       struct sc2_rsp *rsp, uint64_t *rt_ns)
{
    uint64_t t0 = now_ns();
    if (send_req(s, req, valid_magic, seq_override, seq_value) != 0) return -1;
    if (recv_rsp(s, rsp, spin_us) != 0) return -1;
    if (rt_ns) *rt_ns = now_ns() - t0;
    return 0;
}

static int session_open(struct session *s, const char *abs_so, void *base,
                        int fd, uint64_t arena_size, uint32_t mode, uint32_t spin_us)
{
    memset(s, 0, sizeof(*s));
    s->mode = mode; s->spin_us = spin_us;
    s->arena_base = base; s->arena_fd = fd; s->arena_size = arena_size;
    char uri[1024];
    snprintf(uri, sizeof(uri), "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=%s&_session=0", abs_so, g_dom_name);
    int err = engine_iface_open(uri, &s->handle);
    printf("host: engine_iface_open rc=%d handle=%p\n", err, (void *)s->handle);
    if (err != 0) return err;
    /* Immediate FASTRPC_MAP_FD first (E1 pinned path; DELAYED packet maps
     * are the measured AEE_ENOSUCHMAP trap -- the arena ladder is logged
     * either way and MAP_FD is expected to win). */
    static const struct { const char *name; int flags; } tries[] = {
        { "FASTRPC_MAP_FD", FASTRPC_MAP_FD },
        { "FASTRPC_MAP_FD_DELAYED", FASTRPC_MAP_FD_DELAYED },
        { "FASTRPC_MAP_FD_DELAYED_EXTENDED", FASTRPC_MAP_FD_DELAYED_EXTENDED },
    };
    err = -1;
    for (size_t t = 0; t < sizeof(tries) / sizeof(tries[0]) && err != 0; t++) {
        err = fastrpc_mmap((int)g_eff_domain, fd, base, 0, (int)arena_size, tries[t].flags);
        printf("host: fastrpc_mmap(%s) rc=%d\n", tries[t].name, err);
    }
    if (err != 0) return err;
    {
        struct remote_rpc_control_latency l; memset(&l, 0, sizeof(l)); l.enable = 1;
        int qerr = remote_handle64_control(s->handle, DSPRPC_CONTROL_LATENCY, (void *)&l, sizeof(l));
        printf("host: DSPRPC_CONTROL_LATENCY enable rc=%d\n", qerr);
    }
    static const uint32_t qsizes[] = { 1u << 20, 256 * 1024, 64 * 1024 };
    err = -1;
    for (size_t t = 0; t < sizeof(qsizes) / sizeof(qsizes[0]) && err != 0; t++) {
        err = dspqueue_create((int)g_eff_domain, 0, qsizes[t], qsizes[t],
                              NULL, NULL, s, &s->queue);
        printf("host: dspqueue_create(size=%u) rc=0x%x\n", qsizes[t], (unsigned)err);
        if (err == 0) break;
    }
    if (err != 0) return err;
    err = dspqueue_export(s->queue, &s->queue_id);
    printf("host: dspqueue_export rc=0x%x queue_id=%llu\n", (unsigned)err, (unsigned long long)s->queue_id);
    if (err != 0) return err;
    int32_t stage = 0;
    uint32_t import_rc = 0, power_rc = 0, vtcm_rc = 0, arena_rc = 0, wt = 0, vtcm_size = 0;
    uint64 vtcm_base = 0;
    err = engine_iface_session_init(s->handle, s->queue_id, mode, SC2_NTH,
                                    (uint32_t)fd, arena_size, &stage, &import_rc,
                                    &power_rc, &vtcm_rc, &arena_rc, &wt,
                                    &vtcm_base, &vtcm_size);
    s->worker_tid = wt; s->vtcm_size = vtcm_size;
    printf("host: session_init rc=%d stage=%d import_rc=%u power_mask=0x%x vtcm_rc=%u arena_rc=%u worker_tid=%u vtcm_base=0x%llx vtcm_size=%u\n",
           err, stage, import_rc, power_rc, vtcm_rc, arena_rc, wt,
           (unsigned long long)vtcm_base, vtcm_size);
    if (err != 0 || (stage != 8 && stage != 4)) { printf("host: SESSION_INIT FAILED stage=%d\n", stage); return -1; }
    return 0;
}

static int session_stats(struct session *s, const char *tag,
                         uint64 *seen, uint64 *bad, uint64 *guard,
                         uint64 *fault, uint64 *computed, uint64 *transport,
                         uint64 *gemv_calls, uint64 *gemv_bad,
                         uint32_t *alive, uint32_t *wt, uint32_t *fault_term)
{
    uint64 last_seq = 0; uint32_t last_err = 0, use_cb = 0;
    int err = engine_iface_session_stats(s->handle, seen, &last_seq, wt, alive,
                                         &last_err, bad, guard, fault, computed,
                                         transport, gemv_calls, gemv_bad, &use_cb,
                                         fault_term);
    printf("STATS tag=%s rc=%d packets_seen=%llu submitted=%llu last_seq=%llu worker_tid=%u(expected %u) alive=%u last_err=%u bad=%llu guard=%llu fault=%llu computed=%llu transport=%llu gemv_calls=%llu gemv_bad=%llu use_callbacks=%u fault_terminal=%u\n",
           tag, err, (unsigned long long)*seen, (unsigned long long)s->submitted,
           (unsigned long long)last_seq, *wt, s->worker_tid, *alive, last_err,
           (unsigned long long)*bad, (unsigned long long)*guard,
           (unsigned long long)*fault, (unsigned long long)*computed,
           (unsigned long long)*transport, (unsigned long long)*gemv_calls,
           (unsigned long long)*gemv_bad, use_cb, *fault_term);
    return err;
}

/* R4: ANY nonzero stop/close/cleanup result means the DSP may still hold
 * a mapped arena / live worker state. Abort the host process immediately:
 * never munmap, reuse, reopen, or free the retained arena after a cleanup
 * failure. A fresh host process is the only recovery. */
static void cleanup_abort(const char *tag, const char *why, int rc)
{
    printf("host: CLEANUP_ABORT tag=%s why=%s rc=%d (no munmap/reuse/reopen/free retained arena; process exit)\n",
           tag, why, rc);
    fflush(stdout);
    _exit(4);
}
static int session_close(struct session *s, const char *tag) {
    struct sc2_req req; struct sc2_rsp rsp;
    memset(&req, 0, sizeof(req)); req.op = SC2_OP_QUIT;
    if (sync_packet(s, &req, 1, 0, 0, 0 /*blocking*/, &rsp, NULL) != 0) {
        printf("host: quit packet failed\n");
        cleanup_abort(tag, "quit_transport", -1);
    }
    printf("host: quit ack seq=%u status=%d\n", rsp.seq, (int)rsp.status);
    if (rsp.status != SC2_ST_OK) cleanup_abort(tag, "quit_status", (int)rsp.status);
    int32_t stop_rc = 0; uint32_t close_rc = 0, join_rc = 0; uint64 seen = 0;
    int err = engine_iface_session_stop(s->handle, &stop_rc, &close_rc, &join_rc, &seen);
    printf("host: session_stop tag=%s rc=%d stop_rc=%d close_rc=%u join_rc=%u packets_seen=%llu submitted=%llu\n",
           tag, err, stop_rc, close_rc, join_rc, (unsigned long long)seen,
           (unsigned long long)s->submitted);
    if (err != 0) cleanup_abort(tag, "session_stop_call", err);
    if (stop_rc != 0) cleanup_abort(tag, "stop_rc_nonzero", stop_rc);
    if (close_rc != 0) cleanup_abort(tag, "close_rc_nonzero", (int)close_rc);
    if (seen != s->submitted) {
        printf("host: packet count mismatch seen=%llu submitted=%llu\n",
               (unsigned long long)seen, (unsigned long long)s->submitted);
        cleanup_abort(tag, "packet_count_mismatch", -1);
    }
    if (s->queue) {
        int e2 = dspqueue_close(s->queue);
        printf("host: dspqueue_close rc=0x%x\n", (unsigned)e2);
        if (e2 != 0) cleanup_abort(tag, "dspqueue_close", e2);
        s->queue = NULL;
    }
    /* Unmap the arena BEFORE closing the remote handle (the mapped
     * device-node/session lifetime is handle-bound on this stack; old
     * session_close did the same, rc was previously ignored). If the
     * unmap fails, abort process rather than reuse the arena; if close
     * fails, abort before returning to any reopen path. */
    int e4 = fastrpc_munmap((int)g_eff_domain, s->arena_fd, s->arena_base, (int)s->arena_size);
    printf("host: fastrpc_munmap rc=%d\n", e4);
    if (e4 != 0) cleanup_abort(tag, "fastrpc_munmap", e4);
    int e3 = engine_iface_close(s->handle);
    printf("host: engine_iface_close rc=%d\n", e3);
    if (e3 != 0) cleanup_abort(tag, "engine_iface_close", e3);
    s->handle = 0;
    return 0;
}

/* ---------------- arena build (WP-B2/B3) ---------------- */
/* Descriptor kinds in per-layer order; head descriptor is last. */
static const struct { const char *suffix; int R, K; } KINDDEF[SC2_DK_NKIND] = {
    { "attn_q", SC2_DQ, SC2_D_MODEL }, { "attn_k", SC2_DKV, SC2_D_MODEL },
    { "attn_v", SC2_DKV, SC2_D_MODEL }, { "attn_output", SC2_D_MODEL, SC2_DQ },
    { "ffn_gate", SC2_FFN_DIM, SC2_D_MODEL }, { "ffn_up", SC2_FFN_DIM, SC2_D_MODEL },
    { "ffn_down", SC2_D_MODEL, SC2_FFN_DIM },
};
static void desc_shape(int idx, int n_layer, int *R, int *K) {
    if (idx == n_layer * (int)SC2_DK_NKIND) { *R = SC2_VOCAB; *K = SC2_D_MODEL; }
    else { int k = idx % (int)SC2_DK_NKIND; *R = KINDDEF[k].R; *K = KINDDEF[k].K; }
}
static const float *desc_wf(const sliceb_weights_t *w, int idx) {
    int n_layer = SC2_HOST_NLAYER;
    if (idx >= n_layer * (int)SC2_DK_NKIND) return w->whead;
    int L = idx / (int)SC2_DK_NKIND, k = idx % (int)SC2_DK_NKIND;
    const sliceb_layer_weights_t *lw = &w->layer[L];
    switch (k) {
        case SC2_DK_Q: return lw->wq;
        case SC2_DK_K: return lw->wk;
        case SC2_DK_V: return lw->wv;
        case SC2_DK_O: return lw->wo;
        case SC2_DK_GATE: return lw->wgate;
        case SC2_DK_UP: return lw->wup;
        case SC2_DK_DOWN: return lw->wdown;
        default: return w->whead;
    }
}
static float guard_pattern(int i) { return (float)(((i * 37) % 128) - 64) * 0.01f; }
static uint64_t align128(uint64_t x) { return (x + 127) & ~127ull; }
/* Steady-state host-copy accounting (WP-B2 gate, R2 revision: REAL
 * instrumentation). g_arena_write_bytes_total is incremented at every
 * host arena-write site in this file (arena_fill memset/memcpys/blob
 * staging, parity staging, guard restore, diag writes, VTCM probe)
 * via hc_note_arena_write(); graph_phase snapshots the total before
 * and after its decode loop and the delta is the measured steady-state
 * per-token host-copy term (the decode loop reads the arena and sends
 * packets only -- any future arena write inside it must go through
 * hc_note_arena_write() or the delta will silently miss it, so keep
 * new write sites wired). g_desc_table_builds counts compute_layout()
 * calls (descriptor-table builder invocations). */
static uint64_t g_arena_write_bytes_total = 0;
static uint64_t g_desc_table_builds = 0;
static void hc_note_arena_write(uint64_t n) { g_arena_write_bytes_total += n; }

/* Compute the full arena layout into *hdr (offsets only); returns total.
 * Called ONCE per session config (descriptor-table builder, WP-B2). */
static uint64_t compute_layout(uint32_t mode, struct sc2_arena_header *hdr) {
    g_desc_table_builds++; /* descriptor-table build counter (R2) */
    memset(hdr, 0, sizeof(*hdr));
    const int NL = SC2_HOST_NLAYER;
    hdr->n_layer = (uint32_t)NL;
    hdr->n_desc = (uint32_t)(NL * (int)SC2_DK_NKIND + 1);
    hdr->n_kv_blocks = (uint32_t)(NL * (int)SC2_N_KV_HEAD * (int)SC2_KV_BLOCKS_PER_HEAD);
    hdr->kv_layout_tag = SC2_KV_LAYOUT_STAGED;
    hdr->kv_type = SC2_KV_BF16;
    hdr->vtcm_need_force = 0;
    hdr->vtcm_need = 0;
    uint64_t cur = align128(sizeof(*hdr));
    if (cur < 4096) cur = 4096;
    for (int i = 0; i < (int)hdr->n_desc; i++) {
        int R = 0, K = 0; desc_shape(i, NL, &R, &K);
        /* WP-B3 shape gate: loud-fail at load, never a silent pad
         * beyond the documented tiled-blob zero pad rows. */
        if (sc2_loader_shape_gate((uint32_t)R, (uint32_t)K, SC2_NTH, "synth_desc") != 0) {
            fprintf(stderr, "sc2: SHAPE_GATE FAIL desc=%d R=%d K=%d (load refused)\n", i, R, K);
            exit(3);
        }
        hdr->desc[i].mode = mode;
        hdr->desc[i].R = (uint32_t)R;
        hdr->desc[i].K = (uint32_t)K;
        cur = align128(cur);
        hdr->desc[i].blob_off = (uint32_t)cur;
        cur += sc2_blob_bytes(mode, R, K, SC2_NTH);
    }
    #define ALLOC(field, bytes) do { cur = align128(cur); hdr->field = (uint32_t)cur; cur += (bytes); } while (0)
    #define ALLOCA(field, bytes) do { cur = align128(cur); hdr->field[0] = (uint32_t)cur; cur += (bytes); \
        for (int li = 1; li < NL; li++) { cur = align128(cur); hdr->field[li] = (uint32_t)cur; cur += (bytes); } } while (0)
    ALLOC(emb_off, (uint64_t)SC2_VOCAB * SC2_D_MODEL * 4);
    ALLOCA(attn_norm_off, SC2_D_MODEL * 4);
    ALLOCA(ffn_norm_off, SC2_D_MODEL * 4);
    ALLOC(out_norm_off, SC2_D_MODEL * 4);
    ALLOC(trig_off, (uint64_t)SC2_SEQ_MAX * SC2_HEAD_DIM * 4); /* [pos][cos(HD/2)|sin(HD/2)] */
    cur = align128(cur); hdr->kv_table_off = (uint32_t)cur;
    cur += (uint64_t)hdr->n_kv_blocks * sizeof(struct sc2_kv_block);
    ALLOC(kv_k_plane_off, (uint64_t)NL * SC2_N_KV_HEAD * SC2_SEQ_MAX * SC2_HEAD_DIM * 2);
    ALLOC(kv_v_plane_off, (uint64_t)NL * SC2_N_KV_HEAD * SC2_SEQ_MAX * SC2_HEAD_DIM * 2);
    ALLOC(x_off, SC2_D_MODEL * 4);
    ALLOCA(xn_off, SC2_D_MODEL * 4);
    ALLOCA(xn2_off, SC2_D_MODEL * 4);
    ALLOCA(x1_off, SC2_D_MODEL * 4);
    ALLOCA(x2_off, SC2_D_MODEL * 4);
    ALLOCA(q_off, SC2_DQ * 4);
    ALLOCA(k_off, SC2_DKV * 4);
    ALLOCA(v_off, SC2_DKV * 4);
    ALLOCA(attn_off, SC2_DQ * 4);
    ALLOCA(gate_off, SC2_FFN_DIM * 4);
    ALLOCA(up_off, SC2_FFN_DIM * 4);
    ALLOCA(swi_off, SC2_FFN_DIM * 4);
    ALLOC(xfin_off, SC2_D_MODEL * 4);
    cur = align128(cur); hdr->logits_off[0] = (uint32_t)cur; cur += (uint64_t)SC2_VOCAB * 4;
    cur = align128(cur); hdr->logits_off[1] = (uint32_t)cur; cur += (uint64_t)SC2_VOCAB * 4;
    ALLOC(stage_emb_off, SC2_D_MODEL * 4);
    ALLOC(zero_off, (uint64_t)SC2_VOCAB * 4);
    ALLOC(guard_v_off, SC2_HEAD_DIM * 4);
    ALLOC(guard_freq_off, (SC2_HEAD_DIM/2) * 4);
    /* raw scratch: max-case blob/act + head out/resid. The K8192
     * case {12096,8192} is included ONLY under the K8192 opt-in
     * (SC2_A0_K8192, parsed before compute_layout); default
     * sessions keep the baseline scratch sizes bit-identically. */
    uint64_t blob_max = 0, act_max = 0;
    int caseRK[3][2] = { {512, 512}, {2112, 512}, {A0K8192_R, A0K8192_K} };
    const int ncaseRK = g_a0_k8192_scratch ? 3 : 2;
    for (int i = 0; i < ncaseRK; i++) {
        uint64_t b = sc2_blob_bytes(mode, caseRK[i][0], caseRK[i][1], SC2_NTH);
        uint64_t a = sc2_act_bytes(mode, caseRK[i][1]);
        if (b > blob_max) blob_max = b;
        if (a > act_max) act_max = a;
    }
    const uint64_t raw_elems = g_a0_k8192_scratch && (uint64_t)A0K8192_R > (uint64_t)SC2_VOCAB
                               ? (uint64_t)A0K8192_R : (uint64_t)SC2_VOCAB;
    cur = align128(cur); hdr->raw_blob_off = (uint32_t)cur; cur += blob_max;
    cur = align128(cur); hdr->raw_act_off = (uint32_t)cur; cur += act_max;
    cur = align128(cur); hdr->raw_out_off = (uint32_t)cur; cur += raw_elems * 4;
    cur = align128(cur); hdr->raw_resid_off = (uint32_t)cur; cur += raw_elems * 4;
    hdr->raw_size = (uint32_t)(cur - hdr->raw_blob_off);
    /* E6 bench scratch: src chunk 128KiB + 32 dst slots x 128KiB DDR */
    cur = align128(cur); hdr->dma_src_off = (uint32_t)cur; cur += 128u * 1024;
    cur = align128(cur); hdr->dma_dst_off = (uint32_t)cur; cur += 32ull * 128 * 1024;
    hdr->dma_bytes = (uint32_t)(32ull * 128 * 1024);
    cur = align128(cur);
    hdr->magic = SC2_MAGIC_ARENA;
    hdr->version = SC2_VERSION;
    hdr->mode = mode;
    hdr->nth = SC2_NTH;
    hdr->arena_size = (uint32_t)cur;
    return cur;
}

/* Fill a freshly-sized arena at base (assumes total==hdr->arena_size).
 * Repack direct-to-arena (WP-B3): blobs are written straight into the
 * arena planes; for this synthetic geometry the arena is a single
 * <=1GiB DELAYED-style extent (fd << 2GiB, E2b-safe). */
static void arena_fill(uint8_t *base, const struct sc2_arena_header *hdr,
                       const sliceb_weights_t *w, uint8_t *const *wq_per_desc)
{
    memset(base, 0xAB, hdr->arena_size);
    hc_note_arena_write(hdr->arena_size); /* 0xAB memset below */
    memcpy(base, hdr, sizeof(*hdr));
    const int is_q40 = (hdr->mode == SC2_MODE_Q40);
    for (int i = 0; i < (int)hdr->n_desc; i++) {
        int R = 0, K = 0; desc_shape(i, (int)hdr->n_layer, &R, &K);
        uint8_t *blob = base + hdr->desc[i].blob_off;
        memset(blob, 0, (size_t)sc2_blob_bytes(hdr->mode, R, K, SC2_NTH));
        hc_note_arena_write((uint64_t)sc2_blob_bytes(hdr->mode, R, K, SC2_NTH));
        if (!is_q40) sc2_write_blob_702(blob, desc_wf(w, i), R, K, SC2_NTH);
        else sc2_write_blob_628(blob, wq_per_desc[i], R, K, SC2_NTH);
    }
    memcpy(base + hdr->emb_off, w->emb, (size_t)SC2_VOCAB * SC2_D_MODEL * 4);
    hc_note_arena_write((uint64_t)SC2_VOCAB * SC2_D_MODEL * 4);
    for (uint32_t L = 0; L < hdr->n_layer; L++) {
        memcpy(base + hdr->attn_norm_off[L], w->layer[L].attn_norm, SC2_D_MODEL * 4);
        memcpy(base + hdr->ffn_norm_off[L], w->layer[L].ffn_norm, SC2_D_MODEL * 4);
        hc_note_arena_write(2ull * SC2_D_MODEL * 4);
    }
    memcpy(base + hdr->out_norm_off, w->out_norm, SC2_D_MODEL * 4);
    hc_note_arena_write((uint64_t)SC2_D_MODEL * 4);
    /* host trig tables (double cos/sin -> f32), [pos][cos64|sin64] */
    float *trig = (float *)(base + hdr->trig_off);
    for (int p = 0; p < (int)SC2_SEQ_MAX; p++) {
        for (int i = 0; i < (int)(SC2_HEAD_DIM/2); i++) {
            double freq = pow((double)SLICEB_ROPE_THETA, -(double)(2*i) / (double)SC2_HEAD_DIM);
            double ang = (double)p * freq;
            trig[p * SC2_HEAD_DIM + i] = (float)cos(ang);
            trig[p * SC2_HEAD_DIM + SC2_HEAD_DIM / 2 + i] = (float)sin(ang);
        }
    }
    /* KV block table (built ONCE; DSP walks it, append sets bitmaps).
     * Planes stay 0xAB-poisoned: tail-poison checks reuse that. */
    {
        struct sc2_kv_block *tab = (struct sc2_kv_block *)(base + hdr->kv_table_off);
        uint32_t idx = 0;
        for (uint32_t L = 0; L < hdr->n_layer; L++)
            for (uint32_t kv = 0; kv < SC2_N_KV_HEAD; kv++)
                for (uint32_t b = 0; b < SC2_KV_BLOCKS_PER_HEAD; b++, idx++) {
                    memset(&tab[idx], 0, sizeof(tab[idx]));
                    tab[idx].layer = L; tab[idx].kv_head = kv;
                    tab[idx].pos_lo = b * SC2_KV_BLOCK_TOKENS;
                    tab[idx].bitmap = 0;
                    tab[idx].type_k = SC2_KV_BF16; tab[idx].type_v = SC2_KV_BF16;
                    uint32_t plane_pos = b * SC2_KV_BLOCK_TOKENS;
                    size_t koff = (size_t)((L * SC2_N_KV_HEAD + kv) * SC2_SEQ_MAX + plane_pos) * SC2_HEAD_DIM * 2;
                    tab[idx].k_plane_off = hdr->kv_k_plane_off + (uint32_t)koff;
                    tab[idx].v_plane_off = hdr->kv_v_plane_off + (uint32_t)koff;
                }
    }
    memset(base + hdr->zero_off, 0, (size_t)SC2_VOCAB * 4);
    float *gv = (float *)(base + hdr->guard_v_off);
    for (int i = 0; i < (int)SC2_HEAD_DIM; i++) gv[i] = guard_pattern(i);
    float *gf = (float *)(base + hdr->guard_freq_off);
    for (int i = 0; i < (int)(SC2_HEAD_DIM/2); i++)
        gf[i] = (float)pow((double)SLICEB_ROPE_THETA, -(double)(2*i) / (double)SC2_HEAD_DIM);
    /* E6 src pattern */
    for (size_t i = 0; i < 128u * 1024; i++) base[hdr->dma_src_off + i] = (uint8_t)(i * 131u + 7u);
    printf("sc2: arena filled size=%u mode=%u n_layer=%u n_desc=%u kv_blocks=%u emb_off=%u trig_off=%u kv_k_off=%u logits0=%u logits1=%u raw=%u+%u+%u+%u setup_hostcopy_bytes=%llu\n",
           hdr->arena_size, hdr->mode, hdr->n_layer, hdr->n_desc, hdr->n_kv_blocks,
           hdr->emb_off, hdr->trig_off, hdr->kv_k_plane_off, hdr->logits_off[0], hdr->logits_off[1],
           hdr->raw_blob_off, hdr->raw_act_off, hdr->raw_out_off, hdr->raw_resid_off,
           (unsigned long long)g_arena_write_bytes_total);
}


/* ---------------- parity cases ---------------- */
struct case_def { const char *name; int R, K; uint64_t seed; };
static const struct case_def CASES[] = {
    { "A512x512", 512, 512, 0x5C10000000000001ull },
    { "B2112x512", 2112, 512, 0x5C10000000000002ull },
};

/* a0_override: -1 = follow global timing mode, 0 = force off, 1 = force on */
static int run_raw_a0(struct session *s, const struct sc2_arena_header *hdr,
                      uint32_t mode, int R, int K, uint32_t resid_mode,
                      float scale, struct sc2_rsp *rsp, uint64_t *rt,
                      int a0_override)
{
    (void)hdr;
    struct sc2_req req;
    memset(&req, 0, sizeof(req));
    req.op = SC2_OP_RAW_GEMV;
    req.flags = (a0_override < 0) ? a0_raw_flag_global(resid_mode)
                                 : (resid_mode | (a0_override ? SC2_FLAG_A0_TIMING : 0u));
    req.mode = mode; req.R = (uint32_t)R; req.K = (uint32_t)K;
    memcpy(&req.resid_scale_bits, &scale, 4);
    return sync_packet(s, &req, 1, 0, 0, s->spin_us, rsp, rt);
}
static int run_raw(struct session *s, const struct sc2_arena_header *hdr,
                   uint32_t mode, int R, int K, uint32_t resid_mode,
                   float scale, struct sc2_rsp *rsp, uint64_t *rt)
{
    return run_raw_a0(s, hdr, mode, R, K, resid_mode, scale, rsp, rt, -1);
}

static int parity_phase(struct session *s, uint8_t *base,
                        const struct sc2_arena_header *hdr, const char *refdir)
{
    int fails = 0;
    const uint32_t mode = hdr->mode;
    for (size_t ci = 0; ci < sizeof CASES / sizeof CASES[0]; ci++) {
        const int R = CASES[ci].R, K = CASES[ci].K;
        float *Wf = malloc((size_t)R * K * 4);
        float *act = malloc((size_t)K * 4);
        float *resid = malloc((size_t)R * 4);
        float *expect = malloc((size_t)R * 4);
        float *refout = malloc((size_t)R * 4);
        int8_t *qa = malloc((size_t)K);
        uint8_t *wq = NULL;
        if (!Wf || !act || !resid || !expect || !refout || !qa) { fprintf(stderr, "sc2: OOM parity\n"); return 1; }
        sc2pg_case(CASES[ci].seed, R, K, Wf, act, resid);
        float asc = 1.0f;
        if (mode == SC2_MODE_Q40) {
            float amax = 0.0f;
            for (int i = 0; i < K; i++) { float a = fabsf(act[i]); if (a > amax) amax = a; }
            asc = amax > 0.0f ? amax / 127.0f : 1.0f;
            for (int i = 0; i < K; i++) {
                int v = (int)lroundf(act[i] / asc);
                if (v > 127) v = 127; else if (v < -127) v = -127;
                qa[i] = (int8_t)v;
            }
            wq = malloc((size_t)R * (K/32) * 18);
            for (int r = 0; r < R; r++)
                quantize_row_q4_0_ref(Wf + (size_t)r * K,
                                      (block_q4_0 *)(wq + (size_t)r * (K/32) * 18), K);
        }
        /* load m2 reference */
        char refpath[PATH_MAX];
        snprintf(refpath, sizeof refpath, "%s/ref-%u-%s.bin", refdir, mode, CASES[ci].name);
        FILE *f = fopen(refpath, "rb");
        if (!f) { printf("PARITYRAW mode=%u case=%s REF_MISSING file=%s\n", mode, CASES[ci].name, refpath); fails++; free(Wf); free(act); free(resid); free(expect); free(refout); free(qa); free(wq); continue; }
        uint32_t rh[5];
        if (fread(rh, 4, 5, f) != 5 || rh[0] != 0x53433252u || rh[1] != mode ||
            rh[2] != (uint32_t)R || rh[3] != (uint32_t)K ||
            fread(refout, 4, (size_t)R, f) != (size_t)R) {
            printf("PARITYRAW mode=%u case=%s REF_BADHDR\n", mode, CASES[ci].name); fails++;
            fclose(f); free(Wf); free(act); free(resid); free(expect); free(refout); free(qa); free(wq); continue;
        }
        fclose(f);
        float refasc; memcpy(&refasc, &rh[4], 4);
        if (mode == SC2_MODE_Q40 && memcmp(&refasc, &asc, 4) != 0) {
            printf("PARITYRAW mode=%u case=%s ASC_MISMATCH ref=%.9g host=%.9g\n", mode, CASES[ci].name, (double)refasc, (double)asc);
            fails++; /* H3 hardening (S-C1 review): asc mismatch is a fail */
        }

        /* bounds BEFORE any staging write (loud refusal, never an
         * overflowed memset into the next arena region) */
        {
            const uint64_t bb = sc2_blob_bytes(mode, R, K, SC2_NTH);
            const uint64_t ab = sc2_act_bytes(mode, K);
            const int bok = bb <= (uint64_t)(hdr->raw_act_off - hdr->raw_blob_off) &&
                            ab <= (uint64_t)(hdr->raw_out_off - hdr->raw_act_off) &&
                            (uint64_t)R * 4 <= (uint64_t)(hdr->raw_resid_off - hdr->raw_out_off) &&
                            (uint64_t)R * 4 <= (uint64_t)hdr->raw_blob_off + hdr->raw_size - hdr->raw_resid_off;
            if (!bok) {
                printf("PARITYRAW mode=%u case=%s BOUNDS_REFUSED blob_bytes=%llu act_bytes=%llu R=%d K=%d refused_before_write=1\n",
                       mode, CASES[ci].name, (unsigned long long)bb, (unsigned long long)ab, R, K);
                fails++; free(Wf); free(act); free(resid); free(expect); free(refout); free(qa); free(wq); continue;
            }
        }
        /* stage identical inputs into raw scratch */
        uint8_t *blob = base + hdr->raw_blob_off;
        uint8_t *actp = base + hdr->raw_act_off;
        float *outp = (float *)(base + hdr->raw_out_off);
        float *residp = (float *)(base + hdr->raw_resid_off);
        memset(blob, 0, (size_t)sc2_blob_bytes(mode, R, K, SC2_NTH));
        hc_note_arena_write((uint64_t)sc2_blob_bytes(mode, R, K, SC2_NTH) + (uint64_t)sc2_act_bytes(mode, K));
        if (mode == SC2_MODE_F32) {
            sc2_write_blob_702(blob, Wf, R, K, SC2_NTH);
            sc2_write_act_702(actp, act, K);
        } else {
            sc2_write_blob_628(blob, wq, R, K, SC2_NTH);
            sc2_write_act_628(actp, qa, K);
        }
        memcpy(residp, resid, (size_t)R * 4);
        hc_note_arena_write((uint64_t)R * 4);

        struct sc2_rsp rsp; uint64_t rt = 0;
        /* plain (resid_mode 0): bitwise vs m2 body, poisoned dest */
        memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
            hc_note_arena_write((uint64_t)R * 4);
        if (run_raw(s, hdr, mode, R, K, 0, 0.0f, &rsp, &rt) != 0 || rsp.status != SC2_ST_OK) {
            printf("PARITYRAW mode=%u case=%s plain STATUS_FAIL status=%d aux=%u\n", mode, CASES[ci].name, (int)rsp.status, rsp.aux);
            fails++;
        } else {
            int mism = 0, poison = 0;
            for (int i = 0; i < R; i++) {
                if (memcmp(&outp[i], &refout[i], 4) != 0) mism++;
                if (((const uint32_t *)outp)[i] == 0xABABABABul) poison++;
            }
            printf("PARITYRAW mode=%u case=%s plain mismatched_elements=%d poison_left=%d rt_us=%.3f\n",
                   mode, CASES[ci].name, mism, poison, rt / 1000.0);
            if (mism || poison) fails++;
        }
        /* fused: 702 resid add / 628 resid+asc*vacc (nit R2 order) */
        {
            uint32_t rm = (mode == SC2_MODE_Q40) ? 2u : 1u;
            for (int i = 0; i < R; i++) {
                if (mode == SC2_MODE_Q40) {
                    volatile float prod = asc * refout[i];
                    expect[i] = resid[i] + prod;
                } else expect[i] = refout[i] + resid[i];
            }
            memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
            hc_note_arena_write((uint64_t)R * 4);
            if (run_raw(s, hdr, mode, R, K, rm, asc, &rsp, &rt) != 0 || rsp.status != SC2_ST_OK) {
                printf("PARITYRAW mode=%u case=%s fused STATUS_FAIL status=%d\n", mode, CASES[ci].name, (int)rsp.status);
                fails++;
            } else {
                int mism = 0, poison = 0;
                for (int i = 0; i < R; i++) {
                    if (memcmp(&outp[i], &expect[i], 4) != 0) mism++;
                    if (((const uint32_t *)outp)[i] == 0xABABABABul) poison++;
                }
                printf("PARITYRAW mode=%u case=%s fused(resid_mode=%u,scale=%.9g) mismatched_elements=%d poison_left=%d\n",
                       mode, CASES[ci].name, rm, (double)((mode == SC2_MODE_Q40) ? asc : 1.0f), mism, poison);
                if (mism || poison) fails++;
            }
        }
        /* fused scaled with zero resid: out == scale*ref (628) / ref (702) */
        {
            memset(residp, 0, (size_t)R * 4);
            hc_note_arena_write((uint64_t)R * 4);
            uint32_t rm = (mode == SC2_MODE_Q40) ? 2u : 1u;
            float sc = (mode == SC2_MODE_Q40) ? asc : 1.0f;
            for (int i = 0; i < R; i++) {
                volatile float prod = sc * refout[i];
                expect[i] = (mode == SC2_MODE_Q40) ? (0.0f + prod) : (refout[i] + 0.0f);
            }
            memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
            hc_note_arena_write((uint64_t)R * 4);
            if (run_raw(s, hdr, mode, R, K, rm, sc, &rsp, &rt) != 0 || rsp.status != SC2_ST_OK) {
                printf("PARITYRAW mode=%u case=%s scaledzero STATUS_FAIL status=%d\n", mode, CASES[ci].name, (int)rsp.status);
                fails++;
            } else {
                int mism = 0;
                for (int i = 0; i < R; i++) if (memcmp(&outp[i], &expect[i], 4) != 0) mism++;
                printf("PARITYRAW mode=%u case=%s scaledzero mismatched_elements=%d\n", mode, CASES[ci].name, mism);
                if (mism) fails++;
            }
            memcpy(residp, resid, (size_t)R * 4);
        hc_note_arena_write((uint64_t)R * 4);
        }
        free(Wf); free(act); free(resid); free(expect); free(refout); free(qa); free(wq);
    }
    /* no-default guard: mode 0 / unknown / mismatched refused, out untouched */
    {
        uint32_t others[3] = { 0u, 9999u, (mode == SC2_MODE_F32) ? SC2_MODE_Q40 : SC2_MODE_F32 };
        const char *ond[3] = { "zero", "unknown9999", "mismatched" };
        for (int i = 0; i < 3; i++) {
            uint8_t *out_region = base + hdr->raw_out_off;
            memset(out_region, 0xAB, 512 * 4);
            hc_note_arena_write(512ull * 4);
            struct sc2_rsp rsp;
            if (run_raw(s, hdr, others[i], 512, 512, 0, 0.0f, &rsp, NULL) != 0) {
                printf("PARITYGUARD mode_arg=%u(%s) TRANSPORT_FAIL\n", others[i], ond[i]); fails++; continue;
            }
            int untouched = 1;
            for (int j = 0; j < 512*4; j++) if (out_region[j] != 0xAB) untouched = 0;
            printf("PARITYGUARD mode_arg=%u(%s) status=%d expect=%d untouched=%d\n",
                   others[i], ond[i], (int)rsp.status, SC2_ST_MODE_GUARD, untouched);
            if (rsp.status != SC2_ST_MODE_GUARD || !untouched) fails++;
        }
    }
    return fails;
}

/* ---------------- A0 overhead phase (opt-in) ----------------
 * Paired ABBA off/on RAW_GEMV reps in THIS session on identical staged
 * inputs (same binary, same session, matched inputs). Verifies per-
 * element that timing-on output is bitwise identical to the first
 * timing-off output, with 0xAB poison re-armed before every rep. */
static int a0_overhead_phase(struct session *s, uint8_t *base,
                             const struct sc2_arena_header *hdr)
{
    int fails = 0;
    const uint32_t mode = hdr->mode;
    const int reps = g_a0_overhead_reps_env > 0 ? g_a0_overhead_reps_env : 20;
    static const int arms[4] = { 0, 1, 1, 0 }; /* ABBA: off,on,on,off */
    for (size_t ci = 0; ci < sizeof CASES / sizeof CASES[0]; ci++) {
        const int R = CASES[ci].R, K = CASES[ci].K;
        float *Wf = malloc((size_t)R * K * 4);
        float *act = malloc((size_t)K * 4);
        float *resid = malloc((size_t)R * 4);
        float *firstout = malloc((size_t)R * 4);
        int8_t *qa = malloc((size_t)K);
        uint8_t *wq = NULL;
        if (!Wf || !act || !resid || !firstout || !qa) { fprintf(stderr, "sc2: OOM a0 overhead\n"); return 1; }
        sc2pg_case(CASES[ci].seed, R, K, Wf, act, resid);
        if (mode == SC2_MODE_Q40) {
            float amax = 0.0f;
            for (int i = 0; i < K; i++) { float a = fabsf(act[i]); if (a > amax) amax = a; }
            float asc = amax > 0.0f ? amax / 127.0f : 1.0f;
            for (int i = 0; i < K; i++) {
                int v = (int)lroundf(act[i] / asc);
                if (v > 127) v = 127; else if (v < -127) v = -127;
                qa[i] = (int8_t)v;
            }
            wq = malloc((size_t)R * (K/32) * 18);
            for (int r = 0; r < R; r++)
                quantize_row_q4_0_ref(Wf + (size_t)r * K,
                                      (block_q4_0 *)(wq + (size_t)r * (K/32) * 18), K);
        }
        uint8_t *blob = base + hdr->raw_blob_off;
        uint8_t *actp = base + hdr->raw_act_off;
        float *outp = (float *)(base + hdr->raw_out_off);
        float *residp = (float *)(base + hdr->raw_resid_off);
        {   /* bounds BEFORE any staging write (overhead phase) */
            const uint64_t bb = sc2_blob_bytes(mode, R, K, SC2_NTH);
            const uint64_t ab = sc2_act_bytes(mode, K);
            const int bok = bb <= (uint64_t)(hdr->raw_act_off - hdr->raw_blob_off) &&
                            ab <= (uint64_t)(hdr->raw_out_off - hdr->raw_act_off) &&
                            (uint64_t)R * 4 <= (uint64_t)(hdr->raw_resid_off - hdr->raw_out_off) &&
                            (uint64_t)R * 4 <= (uint64_t)hdr->raw_blob_off + hdr->raw_size - hdr->raw_resid_off;
            if (!bok) {
                printf("A0OVERHEAD mode=%u case=%s BOUNDS_REFUSED refused_before_write=1\n", mode, CASES[ci].name);
                fails++; free(Wf); free(act); free(resid); free(firstout); free(qa); free(wq); continue;
            }
        }
        memset(blob, 0, (size_t)sc2_blob_bytes(mode, R, K, SC2_NTH));
        hc_note_arena_write((uint64_t)sc2_blob_bytes(mode, R, K, SC2_NTH) + (uint64_t)sc2_act_bytes(mode, K) + (uint64_t)R * 4);
        if (mode == SC2_MODE_F32) {
            sc2_write_blob_702(blob, Wf, R, K, SC2_NTH);
            sc2_write_act_702(actp, act, K);
        } else {
            sc2_write_blob_628(blob, wq, R, K, SC2_NTH);
            sc2_write_act_628(actp, qa, K);
        }
        memcpy(residp, resid, (size_t)R * 4);
        printf("A0OVERHEAD_BEGIN mode=%u case=%s R=%d K=%d reps=%d pattern=ABBA-off-on-on-off\n",
               mode, CASES[ci].name, R, K, reps);
        for (int pair = 0; pair < reps; pair++) {
            for (int seq = 0; seq < 4; seq++) {
                const int on = arms[seq];
                memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
                hc_note_arena_write((uint64_t)R * 4);
                struct sc2_rsp rsp; uint64_t rt = 0;
                int src = run_raw_a0(s, hdr, mode, R, K, 0, 0.0f, &rsp, &rt, on);
                int mism = -1, poison = -1, ident = on ? (rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0) : 0;
                if (src == 0 && rsp.status == SC2_ST_OK) {
                    mism = 0; poison = 0;
                    for (int i = 0; i < R; i++) {
                        if (pair == 0 && seq == 0) firstout[i] = outp[i];
                        else if (memcmp(&outp[i], &firstout[i], 4) != 0) mism++;
                        if (((const uint32_t *)outp)[i] == 0xABABABABul) poison++;
                    }
                }
                printf("A0OVERHEAD mode=%u case=%s pair=%d seq=%d arm=%s status=%d rt_us=%.3f legacy=%llu v2=%llu timing_on=%u gemv_kernel=%llu inner_sub=%llu inner_waits=%u outsync=%llu act_dma=%llu identity_ok=%d mism_vs_firstoff=%d poison_left=%d\n",
                       mode, CASES[ci].name, pair, seq, on ? "on" : "off",
                       (int)rsp.status, rt / 1000.0,
                       (unsigned long long)rsp.dsp_ticks,
                       (unsigned long long)rsp.dsp_ticks_v2, rsp.a0_timing_on,
                       (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_KERNEL],
                       (unsigned long long)rsp.a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA],
                       rsp.a0_counts[SC2_A0_CNT_INNER_DMA_WAITS],
                       (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_OUTSYNC],
                       (unsigned long long)rsp.a0_ticks[SC2_A0_ACT_DMA],
                       ident, mism, poison);
                if (src != 0 || rsp.status != SC2_ST_OK || mism != 0 || poison != 0) fails++;
                if (on && (rsp.a0_timing_on != 1 || !ident)) fails++;
                if (!on && rsp.a0_timing_on != 0) fails++;
            }
        }
        free(Wf); free(act); free(resid); free(firstout); free(qa); free(wq);
    }
    printf("A0OVERHEAD_DONE fails=%d\n", fails);
    return fails;
}

/* ---------------- A0 pool probe phase (opt-in, SC2_A0_POOL=1) ----------------
 * Isolated sessions before the main session: PA paired sequential/
 * pooled RAW (bitwise poisoned per-element vs first-off, separate
 * wall/window/sum/max/sync evidence, per-segment kernel intervals via
 * SC2_OP_POOL_STATS, stress 1->2->1), PB partial-create injection,
 * PC worker-hang injection. Each sub-session is quit+stopped; post-stop
 * probe stats (create rc/prio/tids/join rc, use_callbacks) are read from
 * the arena before the next subsession refills it. The main battery
 * afterwards is the sequential regression + fault/reopen proof. */
struct pool_case {
    float *Wf, *act, *resid, *firstout;
    int8_t *qa;
    uint8_t *wq;
    int R, K;
    const char *name;
};
/* Bounds-before-writes for RAW scratch staging (shared by the pool
 * probe, the K8192 phase, and main's preflight): blob must fit
 * [raw_blob_off, raw_act_off), act [raw_act_off, raw_out_off), the
 * R-float output [raw_out_off, raw_resid_off), and the R-float
 * resid up to the end of the raw region. Pure arithmetic on the
 * header -- safe to call before any alloc/write. */
static int a0k8192_raw_bounds(const struct sc2_arena_header *hdr,
                              uint32_t mode, int R, int K,
                              uint64_t *blob_out, uint64_t *act_out)
{
    const uint64_t bb = sc2_blob_bytes(mode, R, K, SC2_NTH);
    const uint64_t ab = sc2_act_bytes(mode, K);
    if (blob_out) *blob_out = bb;
    if (act_out) *act_out = ab;
    if (hdr->raw_act_off < hdr->raw_blob_off || hdr->raw_out_off < hdr->raw_act_off ||
        hdr->raw_resid_off < hdr->raw_out_off) return 0;
    const uint64_t raw_end = (uint64_t)hdr->raw_blob_off + hdr->raw_size;
    if ((uint64_t)hdr->raw_resid_off > raw_end) return 0;
    return bb <= (uint64_t)(hdr->raw_act_off - hdr->raw_blob_off) &&
           ab <= (uint64_t)(hdr->raw_out_off - hdr->raw_act_off) &&
           (uint64_t)R * 4 <= (uint64_t)(hdr->raw_resid_off - hdr->raw_out_off) &&
           (uint64_t)R * 4 <= raw_end - hdr->raw_resid_off;
}
static uint64_t a0_mem_available_bytes(void)
{
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "MemAvailable: %llu kB", (unsigned long long *)&kb) == 1) break;
        kb = 0;
    }
    fclose(f);
    return kb * 1024ull;
}
/* RK-parameterized pool staging with bounds + (for large cases) a
 * free-RAM preflight checked BEFORE any arena write / staging
 * malloc. Returns 0 ok, -2 bounds refusal, -3 RAM refusal, -1 OOM. */
static int pool_stage_case_rk(uint8_t *base, const struct sc2_arena_header *hdr,
                              int R, int K, uint64_t seed, const char *name,
                              struct pool_case *pc)
{
    memset(pc, 0, sizeof(*pc));
    const uint32_t mode = hdr->mode;
    uint64_t bb = 0, ab = 0;
    const int bok = a0k8192_raw_bounds(hdr, mode, R, K, &bb, &ab);
    printf("A0K8192BOUNDS mode=%u case=%s R=%d K=%d blob_bytes=%llu act_bytes=%llu raw_blob_cap=%llu raw_act_cap=%llu raw_out_cap=%llu raw_resid_cap=%llu bounds_ok=%d refused_before_write=%d\n",
           mode, name, R, K, (unsigned long long)bb, (unsigned long long)ab,
           (unsigned long long)(hdr->raw_act_off - hdr->raw_blob_off),
           (unsigned long long)(hdr->raw_out_off - hdr->raw_act_off),
           (unsigned long long)(hdr->raw_resid_off - hdr->raw_out_off),
           (unsigned long long)((uint64_t)hdr->raw_blob_off + hdr->raw_size - hdr->raw_resid_off),
           bok, !bok);
    if (!bok) return -2;
    if ((uint64_t)R * (uint64_t)K * 4ull > 64ull * 1024 * 1024) {
        const uint64_t avail = a0_mem_available_bytes();
        const uint64_t required = 2ull * (uint64_t)hdr->arena_size +
                                  (uint64_t)R * (uint64_t)K * 4ull;
        const int ram_ok = avail != 0 && avail >= required;
        printf("A0K8192RAMPREFLIGHT stage=pool_stage mode=%u case=%s mem_available=%llu required_floor=%llu ram_ok=%d refused_before_write=%d\n",
               mode, name, (unsigned long long)avail,
               (unsigned long long)required, ram_ok, !ram_ok);
        if (!ram_ok) return -3;
    }
    pc->name = name; pc->R = R; pc->K = K;
    /* R/K below are the parameters (== pc->R/pc->K). */
    pc->Wf = malloc((size_t)R * K * 4);
    pc->act = malloc((size_t)K * 4);
    pc->resid = malloc((size_t)R * 4);
    pc->firstout = malloc((size_t)R * 4);
    pc->qa = malloc((size_t)K);
    if (!pc->Wf || !pc->act || !pc->resid || !pc->firstout || !pc->qa) return -1;
    sc2pg_case(seed, R, K, pc->Wf, pc->act, pc->resid);
    if (mode == SC2_MODE_Q40) {
        float amax = 0.0f;
        for (int i = 0; i < K; i++) { float a = fabsf(pc->act[i]); if (a > amax) amax = a; }
        float asc = amax > 0.0f ? amax / 127.0f : 1.0f;
        for (int i = 0; i < K; i++) {
            int v = (int)lroundf(pc->act[i] / asc);
            if (v > 127) v = 127; else if (v < -127) v = -127;
            pc->qa[i] = (int8_t)v;
        }
        pc->wq = malloc((size_t)R * (K / 32) * 18);
        if (!pc->wq) return -1;
        for (int r = 0; r < R; r++)
            quantize_row_q4_0_ref(pc->Wf + (size_t)r * K,
                                  (block_q4_0 *)(pc->wq + (size_t)r * (K / 32) * 18), K);
    }
    uint8_t *blob = base + hdr->raw_blob_off;
    uint8_t *actp = base + hdr->raw_act_off;
    memset(blob, 0, (size_t)sc2_blob_bytes(mode, R, K, SC2_NTH));
    hc_note_arena_write((uint64_t)sc2_blob_bytes(mode, R, K, SC2_NTH) +
                        (uint64_t)sc2_act_bytes(mode, K) + (uint64_t)R * 4);
    if (mode == SC2_MODE_F32) {
        sc2_write_blob_702(blob, pc->Wf, R, K, SC2_NTH);
        sc2_write_act_702(actp, pc->act, K);
    } else {
        sc2_write_blob_628(blob, pc->wq, R, K, SC2_NTH);
        sc2_write_act_628(actp, pc->qa, K);
    }
    memcpy(base + hdr->raw_resid_off, pc->resid, (size_t)R * 4);
    return 0;
}
static int pool_stage_case(uint8_t *base, const struct sc2_arena_header *hdr,
                           size_t ci, struct pool_case *pc)
{
    return pool_stage_case_rk(base, hdr, CASES[ci].R, CASES[ci].K,
                              CASES[ci].seed, CASES[ci].name, pc);
}
static void pool_free_case(struct pool_case *pc)
{
    free(pc->Wf); free(pc->act); free(pc->resid); free(pc->firstout);
    free(pc->qa); free(pc->wq); memset(pc, 0, sizeof(*pc));
}
static int run_raw_pool(struct session *s, uint32_t mode, int R, int K,
                        uint32_t active, uint32_t probe, int timing_on,
                        struct sc2_rsp *rsp, uint64_t *rt)
{
    struct sc2_req req;
    memset(&req, 0, sizeof(req));
    req.op = SC2_OP_RAW_GEMV;
    req.flags = SC2_A0_POOL_FLAGS(active, probe) |
                (timing_on ? SC2_FLAG_A0_TIMING : 0u); /* resid_mode 0 */
    req.mode = mode; req.R = (uint32_t)R; req.K = (uint32_t)K;
    return sync_packet(s, &req, 1, 0, 0, s->spin_us, rsp, rt);
}
static int pool_count_outcome(uint8_t *base, const struct sc2_arena_header *hdr,
                              int R, struct pool_case *pc, int capture_first)
{
    float *outp = (float *)(base + hdr->raw_out_off);
    int mism = 0, poison = 0;
    for (int i = 0; i < R; i++) {
        if (capture_first) pc->firstout[i] = outp[i];
        else if (memcmp(&outp[i], &pc->firstout[i], 4) != 0) mism++;
        if (((const uint32_t *)outp)[i] == 0xABABABABul) poison++;
    }
    return mism * 100000 + poison;
}
static int pool_read_stats_bytes(uint8_t *base, struct sc2_pool_stats *out)
{
    const struct sc2_arena_header *hdr = (const struct sc2_arena_header *)base;
    if ((uint64_t)hdr->raw_out_off + sizeof(*out) > hdr->arena_size) return -1;
    memcpy(out, base + hdr->raw_out_off, sizeof(*out));
    if (out->magic != SC2_POOL_STATS_MAGIC ||
        out->version != SC2_POOL_STATS_VERSION ||
        out->size != (uint32_t)sizeof(*out)) return -1;
    return 0;
}
static int pool_query_stats(struct session *s, uint8_t *base,
                            struct sc2_pool_stats *out)
{
    struct sc2_req req; struct sc2_rsp rsp;
    memset(&req, 0, sizeof(req));
    req.op = SC2_OP_POOL_STATS;
    if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, NULL) != 0) return -1;
    if (rsp.status != SC2_ST_OK) return -1;
    return pool_read_stats_bytes(base, out);
}
/* A0-residual boundary snapshot with optional test-build setter in
 * req.flags (0 = read-only, 1 = farf-success OFF, 2 = ON; the setter
 * applies before the DSP stats fill, so the returned snapshot reports
 * the new state). Boundary packets only -- never inside a measured
 * replay. status_out (if non-NULL) receives the raw rsp status so
 * BAD_ARG / FAULT_TERMINAL refusals are distinguishable in debug. */
static int pool_query_stats_flags(struct session *s, uint8_t *base,
                                  struct sc2_pool_stats *out,
                                  uint32_t flags, int32_t *status_out)
{
    struct sc2_req req; struct sc2_rsp rsp;
    memset(&req, 0, sizeof(req));
    req.op = SC2_OP_POOL_STATS; req.flags = flags;
    if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, NULL) != 0) return -1;
    if (status_out) *status_out = rsp.status;
    if (rsp.status != SC2_ST_OK) return -1;
    return pool_read_stats_bytes(base, out);
}
static uint32_t pool_host_overlap_pairs(const struct sc2_pool_stats *st)
{
    uint32_t n = 0;
    for (uint32_t a = 0; a < SC2_POOL_STATS_MAX_SEGS; a++) {
        if (!((st->seg_ran_mask >> a) & 1u)) continue;
        for (uint32_t b = a + 1; b < SC2_POOL_STATS_MAX_SEGS; b++) {
            if (!((st->seg_ran_mask >> b) & 1u)) continue;
            if (st->seg_worker[a] == st->seg_worker[b]) continue;
            uint64_t lo = st->seg_k0[a] > st->seg_k0[b] ? st->seg_k0[a] : st->seg_k0[b];
            uint64_t hi = st->seg_k1[a] < st->seg_k1[b] ? st->seg_k1[a] : st->seg_k1[b];
            if (lo < hi) n++;
        }
    }
    return n;
}
static void pool_print_seg_lines(uint32_t mode, const char *case_name, int rep,
                                 const char *arm, const struct sc2_pool_stats *st)
{
    for (uint32_t s = 0; s < SC2_POOL_STATS_MAX_SEGS; s++) {
        if (!((st->seg_ran_mask >> s) & 1u)) continue;
        printf("A0POOLSEG mode=%u case=%s rep=%d arm=%s seg=%u worker=%u k0=%llu k1=%llu inner_ticks=%llu inner_waits=%u\n",
               mode, case_name, rep, arm, s, st->seg_worker[s],
               (unsigned long long)st->seg_k0[s],
               (unsigned long long)st->seg_k1[s],
               (unsigned long long)st->seg_inner_ticks[s],
               st->seg_inner_waits[s]);
    }
}
static int pool_print_stats(const char *kind, uint32_t mode,
                            const struct sc2_pool_stats *st,
                            int require_join, uint32_t expect_created,
                            int allow_fault, int expect_timeout)
{
    int ok = 1;
    printf("A0POOLSTATS kind=%s mode=%u use_callbacks=%u created=%u prio=%u join_ok=%u join_cursor=%u exited_cnt=%u lock_errors=%u fault=%u last_timed_out=%u create_rc=[",
           kind, mode, st->use_callbacks, st->created, st->prio,
           st->join_ok, st->join_cursor, st->exited_cnt,
           st->lock_errors, st->fault, st->last_timed_out);
    for (uint32_t i = 0; i < SC2_POOL_STATS_MAX_THREADS; i++)
        printf("%s%d", i ? "," : "", st->create_rc[i]);
    printf("] tids=[");
    for (uint32_t i = 0; i < SC2_POOL_STATS_MAX_THREADS; i++)
        printf("%s%u", i ? "," : "", st->worker_tid[i]);
    printf("] join_rc=[");
    for (uint32_t i = 0; i < SC2_POOL_STATS_MAX_THREADS; i++)
        printf("%s%d", i ? "," : "", st->join_rc[i]);
    printf("] join_st=[");
    for (uint32_t i = 0; i < SC2_POOL_STATS_MAX_THREADS; i++)
        printf("%s%d", i ? "," : "", st->join_st[i]);
    printf("]\n");
    if (st->use_callbacks != 1) ok = 0;
    if (st->prio < 1 || st->prio > 254) ok = 0;
    if (st->created != expect_created) ok = 0;
    for (uint32_t i = 0; i < st->created; i++) {
        if (st->create_rc[i] != 0 || st->worker_tid[i] == 0) ok = 0;
        if (require_join) {
            int jr = st->join_rc[i];
            if (!(jr == 0 || jr == 30)) ok = 0; /* QURT_EOK / QURT_ENOTHREAD */
        }
    }
    if (require_join &&
        !(st->join_ok == 1 && st->join_cursor == st->created &&
          st->exited_cnt >= st->created)) ok = 0;
    if (!allow_fault && st->lock_errors != 0) ok = 0;
    if (!allow_fault && st->fault != 0) ok = 0;
    if (!expect_timeout && st->last_timed_out != 0) ok = 0;
    if (expect_timeout && st->last_timed_out != 1) ok = 0;
    return ok;
}
static int a0_pool_paired(struct session *s, uint8_t *base,
                          const struct sc2_arena_header *hdr)
{
    int fails = 0;
    static const int arms[8] = { 0, 1, 2, 2, 1, 0, 1, 2 }; /* 0=seq */
    static const int stress_arms[8] = { 1, 2, 1, 2, 1, 2, 1, 2 };
    int cold_seen = 0;
    /* A0-residual RAW bracket deltas: successive pooled stats
     * snapshots (existing per-rep precedent). Sequential reps do not
     * dispatch pooled, so the delta between consecutive pooled
     * snapshots is exactly that rep's B1..B5. First pooled rep of the
     * session (cold-create) has no predecessor: prev_valid=0. */
    struct sc2_pool_stats resid_prev;
    int resid_prev_ok = 0;
    memset(&resid_prev, 0, sizeof(resid_prev));
    for (size_t ci = 0; ci < sizeof CASES / sizeof CASES[0]; ci++) {
        struct pool_case pc;
        if (pool_stage_case(base, hdr, ci, &pc) != 0) {
            fprintf(stderr, "sc2: OOM pool stage\n"); pool_free_case(&pc); return 1;
        }
        const int R = pc.R, K = pc.K;
        uint64_t wall[3][8] = {0}, window[3][8] = {0}, sum[3][8] = {0},
                 wmax[3][8] = {0}, syncv[3][8] = {0}, kern[3][8] = {0},
                 outsync[3][8] = {0}, legacy[3][8] = {0}, hostns[3][8] = {0},
                 segsum[3][8] = {0}, segwin[3][8] = {0}, seginner[3][8] = {0};
        uint32_t segpairs[3][8] = {{0}};
        int coldf[3][8] = {{0}};
        int narm[3] = {0, 0, 0};
        uint64_t cold_legacy = 0, cold_hostns = 0, cold_wall = 0;
        printf("A0POOL_BEGIN mode=%u case=%s R=%d K=%d reps=8 arms=seq,p1,p2,p2,p1,seq,p1,p2 timing=on\n",
               hdr->mode, pc.name, R, K);
        for (int rep = 0; rep < 8; rep++) {
            const int arm = arms[rep];
            memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
            hc_note_arena_write((uint64_t)R * 4);
            struct sc2_rsp rsp; uint64_t rt = 0;
            int src = (arm == 0)
                ? run_raw_a0(s, hdr, hdr->mode, R, K, 0, 0.0f, &rsp, &rt, 1)
                : run_raw_pool(s, hdr->mode, R, K, (uint32_t)arm, 0, 1, &rsp, &rt);
            int mism = -1, poison = -1;
            if (src == 0 && rsp.status == SC2_ST_OK) {
                int v = pool_count_outcome(base, hdr, R, &pc, (rep == 0));
                mism = v / 100000; poison = v % 100000;
            }
            const int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
            int cold = 0;
            struct sc2_pool_stats st;
            memset(&st, 0, sizeof(st));
            int stats_ok = 1;
            if (arm != 0 && rsp.status == SC2_ST_OK) {
                if (!cold_seen) { cold = 1; cold_seen = 1; }
                if (pool_query_stats(s, base, &st) != 0) { stats_ok = 0; fails++; }
                uint32_t hp = pool_host_overlap_pairs(&st);
                if (stats_ok && hp != st.overlap_pairs) {
                    printf("A0POOLSTATS_MISMATCH mode=%u case=%s rep=%d host_pairs=%u dsp_pairs=%u\n",
                           hdr->mode, pc.name, rep, hp, st.overlap_pairs);
                    fails++;
                }
            }
            if (arm == 0) {
                if (!rsp_pool_fields_zero(&rsp)) fails++;
            } else {
                if (pool_summary_active(rsp.a0_reserved0) != (uint32_t)arm ||
                    pool_summary_created(rsp.a0_reserved0) != 8 ||
                    pool_summary_badseg(rsp.a0_reserved0) != 0 ||
                    pool_summary_lockform(rsp.a0_reserved0) != 0) fails++;
                if (!(rsp.a0_pool_wall_ticks > 0 && rsp.a0_pool_window_ticks > 0 &&
                      rsp.a0_pool_worker_sum_ticks >= rsp.a0_pool_window_ticks &&
                      rsp.a0_pool_sync_ticks + rsp.a0_pool_window_ticks ==
                          rsp.a0_pool_wall_ticks &&
                      rsp.a0_pool_worker_max_ticks > 0 &&
                      rsp.a0_pool_arrived >= 1 && rsp.a0_pool_arrived <= (uint32_t)arm &&
                      rsp.a0_ticks[SC2_A0_GEMV_KERNEL] == rsp.a0_pool_wall_ticks)) fails++;
                if (!stats_ok || st.seg_ran_mask != 0xFFu ||
                    st.kernel_sum == 0 || st.kernel_window == 0 ||
                    st.lock_errors != 0 || st.fault != 0) fails++;
                wall[arm][narm[arm]] = rsp.a0_pool_wall_ticks;
                window[arm][narm[arm]] = rsp.a0_pool_window_ticks;
                sum[arm][narm[arm]] = rsp.a0_pool_worker_sum_ticks;
                wmax[arm][narm[arm]] = rsp.a0_pool_worker_max_ticks;
                syncv[arm][narm[arm]] = rsp.a0_pool_sync_ticks;
                segsum[arm][narm[arm]] = st.kernel_sum;
                segwin[arm][narm[arm]] = st.kernel_window;
                seginner[arm][narm[arm]] = st.kernel_inner_sum;
                segpairs[arm][narm[arm]] = st.overlap_pairs;
                coldf[arm][narm[arm]] = cold;
                if (cold) {
                    cold_legacy = rsp.dsp_ticks;
                    cold_hostns = rt;
                    cold_wall = rsp.a0_pool_wall_ticks;
                }
            }
            kern[arm][narm[arm]] = rsp.a0_ticks[SC2_A0_GEMV_KERNEL];
            outsync[arm][narm[arm]] = rsp.a0_ticks[SC2_A0_GEMV_OUTSYNC];
            legacy[arm][narm[arm]] = rsp.dsp_ticks;
            hostns[arm][narm[arm]] = rt;
            printf("A0POOL mode=%u case=%s rep=%d arm=%s status=%d aux=%u rt_us=%.3f host_ns=%llu legacy=%llu legacy_v2=%llu timing_on=%u kernel_wall=%llu inner_sub_max=%llu outsync=%llu act_dma=%llu identity_ok=%d pool_wall=%llu pool_window=%llu pool_sum=%llu pool_max=%llu pool_sync=%llu pool_arrived=%u summary=0x%x sum_active=%u sum_created=%u sum_badseg=0x%x sum_lockform=%u mism_vs_firstseq=%d poison_left=%d cold=%d seg_kernel_sum=%llu seg_kernel_window=%llu seg_overlap_pairs=%u seg_inner_sum=%llu lock_errors=%u\n",
                   hdr->mode, pc.name, rep, arm == 0 ? "seq" : (arm == 1 ? "p1" : "p2"),
                   (int)rsp.status, rsp.aux, rt / 1000.0,
                   (unsigned long long)rt,
                   (unsigned long long)rsp.dsp_ticks,
                   (unsigned long long)rsp.dsp_ticks_v2, rsp.a0_timing_on,
                   (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_KERNEL],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_OUTSYNC],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_ACT_DMA], ident,
                   (unsigned long long)rsp.a0_pool_wall_ticks,
                   (unsigned long long)rsp.a0_pool_window_ticks,
                   (unsigned long long)rsp.a0_pool_worker_sum_ticks,
                   (unsigned long long)rsp.a0_pool_worker_max_ticks,
                   (unsigned long long)rsp.a0_pool_sync_ticks,
                   rsp.a0_pool_arrived, rsp.a0_reserved0,
                   pool_summary_active(rsp.a0_reserved0),
                   pool_summary_created(rsp.a0_reserved0),
                   pool_summary_badseg(rsp.a0_reserved0),
                   pool_summary_lockform(rsp.a0_reserved0),
                   mism, poison, cold,
                   (unsigned long long)st.kernel_sum,
                   (unsigned long long)st.kernel_window,
                   st.overlap_pairs,
                   (unsigned long long)st.kernel_inner_sum,
                   st.lock_errors);
            if (arm != 0 && stats_ok && rsp.status == SC2_ST_OK) {
                uint64_t db[5] = {0, 0, 0, 0, 0};
                int db_under = 0;
                if (resid_prev_ok) {
                    for (int bi = 0; bi < 5; bi++) {
                        if (st.resid_b[bi] >= resid_prev.resid_b[bi])
                            db[bi] = st.resid_b[bi] - resid_prev.resid_b[bi];
                        else db_under = 1;
                    }
                }
                printf("A0RESIDRAW mode=%u case=%s rep=%d arm=%s cold=%d prev_valid=%d b1=%llu b2=%llu b3=%llu b4=%llu b5=%llu sum_b=%llu underflow=%d farf_on=%u lock_errors=%u fault=%u legacy=%llu kernel_wall=%llu outsync=%llu act_dma=%llu\n",
                       hdr->mode, pc.name, rep, arm == 1 ? "p1" : "p2", cold,
                       resid_prev_ok, (unsigned long long)db[0],
                       (unsigned long long)db[1], (unsigned long long)db[2],
                       (unsigned long long)db[3], (unsigned long long)db[4],
                       (unsigned long long)(db[0] + db[1] + db[2] + db[3] + db[4]),
                       db_under, st.farf_success_on, st.lock_errors, st.fault,
                       (unsigned long long)rsp.dsp_ticks,
                       (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_KERNEL],
                       (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_OUTSYNC],
                       (unsigned long long)rsp.a0_ticks[SC2_A0_ACT_DMA]);
                resid_prev = st; resid_prev_ok = 1;
            }
            if (arm != 0) pool_print_seg_lines(hdr->mode, pc.name, rep,
                                               arm == 1 ? "p1" : "p2", &st);
            narm[arm]++;
            if (src != 0 || rsp.status != SC2_ST_OK || mism != 0 || poison != 0) fails++;
            if (rsp.a0_timing_on != 1 || !ident) fails++;
        }
        uint64_t med_kseq = median_u64(kern[0], (size_t)narm[0]);
        uint64_t med_oseq = median_u64(outsync[0], (size_t)narm[0]);
        uint64_t med_lseq = median_u64(legacy[0], (size_t)narm[0]);
        uint64_t med_hseq = median_u64(hostns[0], (size_t)narm[0]);
        for (int arm = 1; arm <= 2; arm++) {
            size_t n = (size_t)narm[arm];
            uint64_t mw = median_u64(wall[arm], n);
            uint64_t mwin = median_u64(window[arm], n);
            uint64_t msum = median_u64(sum[arm], n);
            uint64_t mleg = median_u64(legacy[arm], n);
            uint64_t mhost = median_u64(hostns[arm], n);
            uint64_t msegsum = median_u64(segsum[arm], n);
            uint64_t msegwin = median_u64(segwin[arm], n);
            uint64_t mseginner = median_u64(seginner[arm], n);
            uint64_t wmin = wall[arm][0], wmaxv = wall[arm][0];
            uint64_t hmin = hostns[arm][0], hmaxv = hostns[arm][0];
            uint64_t legacy_steady[8]; int nsteady = 0, ncold = 0;
            for (size_t k = 0; k < n; k++) {
                if (wall[arm][k] < wmin) wmin = wall[arm][k];
                if (wall[arm][k] > wmaxv) wmaxv = wall[arm][k];
                if (hostns[arm][k] < hmin) hmin = hostns[arm][k];
                if (hostns[arm][k] > hmaxv) hmaxv = hostns[arm][k];
                if (!coldf[arm][k]) legacy_steady[nsteady++] = legacy[arm][k];
                else ncold++;
            }
            /* per-rep median overlap_pairs is just median of uint32 array */
            uint32_t pv[8];
            for (size_t k = 0; k < n; k++) pv[k] = segpairs[arm][k];
            for (size_t a = 0; a < n; a++)
                for (size_t b = a + 1; b < n; b++)
                    if (pv[b] < pv[a]) { uint32_t t = pv[a]; pv[a] = pv[b]; pv[b] = t; }
            uint64_t mlegsteady = nsteady ? median_u64(legacy_steady, (size_t)nsteady) : 0;
            printf("A0POOLSUMMARY mode=%u case=%s arm=p%d n=%d med_wall=%llu med_wall_min=%llu med_wall_max=%llu med_window=%llu med_sum=%llu med_max=%llu med_sync=%llu med_host_us=%.3f med_host_us_min=%.3f med_host_us_max=%.3f med_legacy=%llu med_seg_kernel_sum=%llu med_seg_kernel_window=%llu med_seg_overlap_pairs=%u med_seg_inner_sum=%llu med_kernel_seq=%llu med_outsync_seq=%llu med_kernel_outsync_seq=%llu med_legacy_seq=%llu med_host_us_seq=%.3f wall_vs_seqkernel=%.4f wall_vs_seqkernel_outsync=%.4f wall_vs_seqlegacy=%.4f pooled_legacy_vs_seqlegacy=%.4f window_vs_sum=%.4f seg_window_vs_seg_sum=%.4f wall_spread_pct=%.2f cold_reps=%d cold_legacy=%llu cold_host_us=%.3f cold_wall=%llu steady_n=%d med_legacy_steady=%llu\n",
                   hdr->mode, pc.name, arm, narm[arm],
                   (unsigned long long)mw, (unsigned long long)wmin,
                   (unsigned long long)wmaxv,
                   (unsigned long long)mwin, (unsigned long long)msum,
                   (unsigned long long)median_u64(wmax[arm], n),
                   (unsigned long long)median_u64(syncv[arm], n),
                   mhost / 1000.0, hmin / 1000.0, hmaxv / 1000.0,
                   (unsigned long long)mleg,
                   (unsigned long long)msegsum, (unsigned long long)msegwin,
                   pv[n / 2], (unsigned long long)mseginner,
                   (unsigned long long)med_kseq, (unsigned long long)med_oseq,
                   (unsigned long long)(med_kseq + med_oseq),
                   (unsigned long long)med_lseq, med_hseq / 1000.0,
                   med_kseq ? (double)mw / (double)med_kseq : 0.0,
                   (med_kseq + med_oseq) ? (double)mw / (double)(med_kseq + med_oseq) : 0.0,
                   med_lseq ? (double)mw / (double)med_lseq : 0.0,
                   med_lseq ? (double)mleg / (double)med_lseq : 0.0,
                   msum ? (double)mwin / (double)msum : 0.0,
                   msegsum ? (double)msegwin / (double)msegsum : 0.0,
                   mw ? 100.0 * (double)(wmaxv - wmin) / (double)mw : 0.0,
                   ncold, (unsigned long long)(ncold ? cold_legacy : 0),
                   cold_hostns / 1000.0, (unsigned long long)cold_wall,
                   nsteady, (unsigned long long)mlegsteady);
        }
        int obs_reps = 0;
        for (size_t k = 0; k < (size_t)narm[2]; k++)
            if (segpairs[2][k] > 0 && segwin[2][k] < segsum[2][k]) obs_reps++;
        const int inconclusive = (hdr->mode == SC2_MODE_Q40 &&
                                  strcmp(pc.name, "A512x512") == 0);
        printf("A0POOLOVERLAP mode=%u case=%s verdict=%s obs_segment_overlap_reps=%d/%d note=segment_kernel_intervals_only_worker_busy_spans_excluded%s\n",
               hdr->mode, pc.name,
               inconclusive ? "INCONCLUSIVE" : (obs_reps ? "OBSERVED_SEGMENT_OVERLAP" : "INCONCLUSIVE"),
               obs_reps, narm[2],
               inconclusive ? "; 628-A512 inconclusive" : "");
        /* R1 stress 1->2->1 transitions (8 pooled dispatches, bitwise vs first seq). */
        int stress_fails = 0;
        for (int si = 0; si < 8; si++) {
            const int arm = stress_arms[si];
            memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
            hc_note_arena_write((uint64_t)R * 4);
            struct sc2_rsp rsp; uint64_t rt = 0;
            int src = run_raw_pool(s, hdr->mode, R, K, (uint32_t)arm, 0, 1, &rsp, &rt);
            int mism = -1, poison = -1;
            if (src == 0 && rsp.status == SC2_ST_OK) {
                int v = pool_count_outcome(base, hdr, R, &pc, 0);
                mism = v / 100000; poison = v % 100000;
            }
            struct sc2_pool_stats st; memset(&st, 0, sizeof(st));
            int sok = (src == 0 && rsp.status == SC2_ST_OK) ?
                      pool_query_stats(s, base, &st) : -1;
            int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
            printf("A0POOLSTRESS mode=%u case=%s idx=%d active=%u status=%d aux=%u mism_vs_firstseq=%d poison_left=%d identity_ok=%d summary_active=%u seg_kernel_sum=%llu seg_kernel_window=%llu seg_overlap_pairs=%u lock_errors=%u\n",
                   hdr->mode, pc.name, si, arm, (int)rsp.status, rsp.aux,
                   mism, poison, ident, pool_summary_active(rsp.a0_reserved0),
                   (unsigned long long)st.kernel_sum,
                   (unsigned long long)st.kernel_window,
                   st.overlap_pairs, st.lock_errors);
            if (src != 0 || rsp.status != SC2_ST_OK || mism != 0 || poison != 0 ||
                !ident || sok != 0 || pool_summary_active(rsp.a0_reserved0) != (uint32_t)arm ||
                st.lock_errors != 0 || st.fault != 0) stress_fails++;
        }
        printf("A0POOLSTRESS_DONE mode=%u case=%s pattern=1,2,1,2,1,2,1,2 fails=%d\n",
               hdr->mode, pc.name, stress_fails);
        fails += stress_fails;
        pool_free_case(&pc);
    }
    return fails;
}
static int a0_pool_partial(struct session *s, uint8_t *base,
                           const struct sc2_arena_header *hdr)
{
    int fails = 0;
    struct pool_case pc;
    if (pool_stage_case(base, hdr, 0, &pc) != 0) { pool_free_case(&pc); return 1; }
    const int R = pc.R, K = pc.K;
    struct sc2_rsp rsp; uint64_t rt = 0;
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    int src = run_raw_a0(s, hdr, hdr->mode, R, K, 0, 0.0f, &rsp, &rt, 1);
    int v = (src == 0 && rsp.status == SC2_ST_OK) ? pool_count_outcome(base, hdr, R, &pc, 1) : -1;
    if (src != 0 || rsp.status != SC2_ST_OK || v != 0) { printf("A0POOLPROBE kind=partial_create seq_baseline FAIL src=%d status=%d\n", src, (int)rsp.status); fails++; }
    /* injected partial creation: fail at worker 1 (created==1) */
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    src = run_raw_pool(s, hdr->mode, R, K, 2, SC2_A0_POOL_PROBE_FAIL_CREATE_AT(1), 1, &rsp, &rt);
    int untouched = 1;
    for (int i = 0; i < R * 4; i++) if (base[hdr->raw_out_off + i] != 0xAB) untouched = 0;
    int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
    printf("A0POOLPROBE kind=partial_create mode=%u status=%d expect=%d aux=%u expect=22 "
           "summary=0x%x created=%u active=%u identity_ok=%d out_untouched=%d rt_us=%.3f\n",
           hdr->mode, (int)rsp.status, SC2_ST_GEMV_BAD, rsp.aux, rsp.a0_reserved0,
           pool_summary_created(rsp.a0_reserved0), pool_summary_active(rsp.a0_reserved0),
           ident, untouched, rt / 1000.0);
    if (src != 0 || rsp.status != SC2_ST_GEMV_BAD || rsp.aux != 22 ||
        pool_summary_created(rsp.a0_reserved0) != 1 ||
        pool_summary_active(rsp.a0_reserved0) != 2 || !ident || !untouched) fails++;
    struct sc2_pool_stats st;
    if (pool_query_stats(s, base, &st) == 0) {
        int ok = pool_print_stats("partial_create_pre", hdr->mode, &st, 1, 1, 0, 0);
        if (st.create_rc[1] != -1) ok = 0; /* injection visible */
        if (!ok) fails++;
    } else { printf("A0POOLSTATS kind=partial_create_pre query FAIL\n"); fails++; }
    /* latched: a second pooled packet is refused the same way */
    src = run_raw_pool(s, hdr->mode, R, K, 2, 0, 1, &rsp, &rt);
    printf("A0POOLPROBE kind=partial_create_retry mode=%u status=%d aux=%u summary=0x%x created=%u\n",
           hdr->mode, (int)rsp.status, rsp.aux, rsp.a0_reserved0,
           pool_summary_created(rsp.a0_reserved0));
    if (src != 0 || rsp.status != SC2_ST_GEMV_BAD || rsp.aux != 22) fails++;
    /* sequential unaffected in the same session */
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    src = run_raw_a0(s, hdr, hdr->mode, R, K, 0, 0.0f, &rsp, &rt, 1);
    v = (src == 0 && rsp.status == SC2_ST_OK) ? pool_count_outcome(base, hdr, R, &pc, 0) : -1;
    printf("A0POOLPROBE kind=partial_create_seq_after mode=%u status=%d mism_vs_first=%d "
           "pool_zero=%d\n", hdr->mode, (int)rsp.status,
           v >= 0 ? v / 100000 : -1, rsp_pool_fields_zero(&rsp));
    if (src != 0 || rsp.status != SC2_ST_OK || v != 0 || !rsp_pool_fields_zero(&rsp)) fails++;
    pool_free_case(&pc);
    return fails;
}
static int a0_pool_hang(struct session *s, uint8_t *base,
                        const struct sc2_arena_header *hdr)
{
    int fails = 0;
    struct pool_case pc;
    if (pool_stage_case(base, hdr, 0, &pc) != 0) { pool_free_case(&pc); return 1; }
    const int R = pc.R, K = pc.K;
    struct sc2_rsp rsp; uint64_t rt = 0;
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    int src = run_raw_a0(s, hdr, hdr->mode, R, K, 0, 0.0f, &rsp, &rt, 1);
    int v = (src == 0 && rsp.status == SC2_ST_OK) ? pool_count_outcome(base, hdr, R, &pc, 1) : -1;
    if (src != 0 || rsp.status != SC2_ST_OK || v != 0) { printf("A0POOLPROBE kind=worker_hang seq_baseline FAIL\n"); fails++; }
    /* injected hang: worker0 sleeps 1.5s pre-kernel; dispatcher must
     * return GEMV_BAD(aux=24) at its 1s deadline, before the 2s RD
     * timeout; timeout path must read ZERO live worker slots so
     * sum/window/sync/max/inner_sub/worker-derived counts are all 0. */
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    src = run_raw_pool(s, hdr->mode, R, K, 2, SC2_A0_POOL_PROBE_WORKER_DELAY, 1, &rsp, &rt);
    int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
    double rt_ms = rt / 1.0e6;
    uint32_t worker_counts = rsp.a0_counts[SC2_A0_CNT_STRIPS] +
                             rsp.a0_counts[SC2_A0_CNT_OUTPUT_POPS] +
                             rsp.a0_counts[SC2_A0_CNT_INNER_DMA_WAITS];
    printf("A0POOLPROBE kind=worker_hang mode=%u status=%d expect=%d aux=%u expect=24 rt_ms=%.3f "
           "identity_ok=%d pool_wall=%llu pool_sum=%llu pool_window=%llu pool_sync=%llu pool_max=%u "
           "pool_arrived=%u inner_sub=%llu worker_counts=%u summary=0x%x created=%u badseg=0x%x\n",
           hdr->mode, (int)rsp.status, SC2_ST_GEMV_BAD, rsp.aux, rt_ms, ident,
           (unsigned long long)rsp.a0_pool_wall_ticks,
           (unsigned long long)rsp.a0_pool_worker_sum_ticks,
           (unsigned long long)rsp.a0_pool_window_ticks,
           (unsigned long long)rsp.a0_pool_sync_ticks,
           rsp.a0_pool_worker_max_ticks, rsp.a0_pool_arrived,
           (unsigned long long)rsp.a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA], worker_counts,
           rsp.a0_reserved0, pool_summary_created(rsp.a0_reserved0),
           pool_summary_badseg(rsp.a0_reserved0));
    if (src != 0 || rsp.status != SC2_ST_GEMV_BAD || rsp.aux != 24 || !ident ||
        !(rt_ms >= 800.0 && rt_ms < 1900.0) ||
        rsp.a0_pool_wall_ticks == 0 || rsp.a0_pool_worker_sum_ticks != 0 ||
        rsp.a0_pool_window_ticks != 0 || rsp.a0_pool_sync_ticks != 0 ||
        rsp.a0_pool_worker_max_ticks != 0 ||
        rsp.a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA] != 0 ||
        worker_counts != 0 ||
        pool_summary_created(rsp.a0_reserved0) != 8 ||
        pool_summary_active(rsp.a0_reserved0) != 2 ||
        pool_summary_badseg(rsp.a0_reserved0) != 0) fails++;
    /* fault latched: pooled and sequential both FAULT_TERMINAL now */
    src = run_raw_pool(s, hdr->mode, R, K, 1, 0, 1, &rsp, &rt);
    printf("A0POOLPROBE kind=worker_hang_post_pool mode=%u status=%d expect=%d\n",
           hdr->mode, (int)rsp.status, SC2_ST_FAULT_TERMINAL);
    if (src != 0 || rsp.status != SC2_ST_FAULT_TERMINAL) fails++;
    src = run_raw_a0(s, hdr, hdr->mode, R, K, 0, 0.0f, &rsp, &rt, 1);
    printf("A0POOLPROBE kind=worker_hang_post_seq mode=%u status=%d expect=%d\n",
           hdr->mode, (int)rsp.status, SC2_ST_FAULT_TERMINAL);
    if (src != 0 || rsp.status != SC2_ST_FAULT_TERMINAL) fails++;
    pool_free_case(&pc);
    return fails;
}
static int a0_pool_phase(const char *abs_so, uint8_t *base, int fd,
                         uint64_t arena_size, uint32_t mode, uint32_t spin_us,
                         const struct sc2_arena_header *hdr,
                         sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int fails = 0;
    struct { const char *name; int (*fn)(struct session *, uint8_t *,
                                         const struct sc2_arena_header *);
             uint32_t expect_created; int allow_fault; int expect_timeout; } subs[] = {
        { "paired", a0_pool_paired, 8, 0, 0 },
        { "partial_create", a0_pool_partial, 1, 0, 0 },
        { "worker_hang", a0_pool_hang, 8, 1, 1 },
    };
    for (size_t i = 0; i < sizeof subs / sizeof subs[0]; i++) {
        struct session s;
        arena_fill(base, hdr, W0, wqblk);
        if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
            printf("A0POOLPROBE kind=%s session_open FAIL\n", subs[i].name);
            fails++;
            continue;
        }
        fails += subs[i].fn(&s, base, hdr);
        if (session_close(&s, subs[i].name) != 0) {
            printf("A0POOLPROBE kind=%s session_close FAIL (join-before-free/teardown)\n", subs[i].name);
            fails++;
            cleanup_abort(subs[i].name, "pool_session_close", -1);
        } else {
            printf("A0POOLPROBE kind=%s session_close OK (quit+stop_rc0+join)\n", subs[i].name);
        }
        struct sc2_pool_stats st;
        char kind[64];
        snprintf(kind, sizeof(kind), "%s_post", subs[i].name);
        if (pool_read_stats_bytes(base, &st) != 0) {
            printf("A0POOLSTATS kind=%s read FAIL (post-stop stats missing/invalid)\n", kind);
            fails++;
        } else if (!pool_print_stats(kind, mode, &st, 1, subs[i].expect_created,
                                     subs[i].allow_fault, subs[i].expect_timeout)) {
            fails++;
        }
    }
    printf("A0POOLPROBE_DONE fails=%d\n", fails);
    return fails;
}

/* R4 terminal process: bounded pre-kernel delay 4s (> dispatcher 1s
 * deadline + 2s join deadline). Dispatcher returns aux=24 at ~1s; quit
 * ack then session_stop takes st=31 (join deadline expires with worker
 * still sleeping pre-kernel; NO real DMA hang forced). Host aborts the
 * process before any munmap/reuse/reopen/free and exits with code 42;
 * the probe script then launches a fresh-process recovery run. */
static int a0_pool_terminal_phase(const char *abs_so, uint8_t *base, int fd,
                                  uint64_t arena_size, uint32_t mode,
                                  uint32_t spin_us,
                                  const struct sc2_arena_header *hdr,
                                  sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    struct pool_case pc;
    arena_fill(base, hdr, W0, wqblk);
    if (pool_stage_case(base, hdr, 0, &pc) != 0) { pool_free_case(&pc); _exit(1); }
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0POOL_TERMINAL kind=session_open FAIL\n");
        fflush(stdout); _exit(1);
    }
    const int R = pc.R, K = pc.K;
    struct sc2_rsp rsp; uint64_t rt = 0;
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    int src = run_raw_a0(&s, hdr, mode, R, K, 0, 0.0f, &rsp, &rt, 1);
    int v = (src == 0 && rsp.status == SC2_ST_OK) ? pool_count_outcome(base, hdr, R, &pc, 1) : -1;
    if (src != 0 || rsp.status != SC2_ST_OK || v != 0) {
        printf("A0POOL_TERMINAL kind=seq_baseline FAIL src=%d status=%d\n", src, (int)rsp.status);
        fflush(stdout); _exit(1);
    }
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    src = run_raw_pool(&s, mode, R, K, 2, SC2_A0_POOL_PROBE_WORKER_DELAY_LONG, 1, &rsp, &rt);
    int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
    double rt_ms = rt / 1.0e6;
    printf("A0POOL_TERMINAL kind=timeout mode=%u status=%d expect=%d aux=%u expect=24 rt_ms=%.3f identity_ok=%d pool_wall=%llu pool_sum=%llu pool_window=%llu summary=0x%x delay_us=%u dispatcher_deadline_us=%u join_deadline_us=%u\n",
           mode, (int)rsp.status, SC2_ST_GEMV_BAD, rsp.aux, rt_ms, ident,
           (unsigned long long)rsp.a0_pool_wall_ticks,
           (unsigned long long)rsp.a0_pool_worker_sum_ticks,
           (unsigned long long)rsp.a0_pool_window_ticks,
           rsp.a0_reserved0, 4000000u, 1000000u, 2000000u);
    int bad = (src != 0 || rsp.status != SC2_ST_GEMV_BAD || rsp.aux != 24 ||
               !ident || !(rt_ms >= 800.0 && rt_ms < 1900.0) ||
               rsp.a0_pool_wall_ticks == 0 ||
               rsp.a0_pool_worker_sum_ticks != 0 ||
               rsp.a0_pool_window_ticks != 0);
    if (bad) { printf("A0POOL_TERMINAL kind=timeout FAIL\n"); fflush(stdout); _exit(1); }
    /* quit ack, then stop: join deadline must expire -> st=31 no frees */
    struct sc2_req qreq;
    memset(&qreq, 0, sizeof(qreq)); qreq.op = SC2_OP_QUIT;
    if (sync_packet(&s, &qreq, 1, 0, 0, 0, &rsp, NULL) != 0 ||
        rsp.status != SC2_ST_OK) {
        printf("A0POOL_TERMINAL kind=quit FAIL status=%d\n", (int)rsp.status);
        fflush(stdout); _exit(1);
    }
    int32_t stop_rc = 0; uint32_t close_rc = 0, join_rc = 0; uint64 seen = 0;
    int err = engine_iface_session_stop(s.handle, &stop_rc, &close_rc, &join_rc, &seen);
    printf("A0POOL_TERMINAL kind=st31 mode=%u stop_call_rc=%d stop_rc=%d close_rc=%u join_rc=%u packets_seen=%llu submitted=%llu expect_stop_rc=31\n",
           mode, err, stop_rc, close_rc, join_rc,
           (unsigned long long)seen, (unsigned long long)s.submitted);
    if (err != 0 || stop_rc != 31) {
        printf("A0POOL_TERMINAL kind=st31 FAIL (expected stop_rc=31 no-free path)\n");
        fflush(stdout); _exit(1);
    }
    printf("A0POOL_TERMINAL verdict=PASS mode=%u st31_no_frees=1 abort_process_before_unmap_reuse_reopen=1 exit_code=42\n",
           mode);
    fflush(stdout);
    _exit(42);
}
static int a0_pool_recovery_phase(const char *abs_so, uint8_t *base, int fd,
                                  uint64_t arena_size, uint32_t mode,
                                  uint32_t spin_us,
                                  const struct sc2_arena_header *hdr,
                                  sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int fails = 0;
    struct pool_case pc;
    arena_fill(base, hdr, W0, wqblk);
    if (pool_stage_case(base, hdr, 0, &pc) != 0) { pool_free_case(&pc); return 1; }
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0POOL_RECOVERY kind=session_open FAIL\n");
        pool_free_case(&pc); return 1;
    }
    const int R = pc.R, K = pc.K;
    struct sc2_rsp rsp; uint64_t rt = 0;
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    int src = run_raw_a0(&s, hdr, mode, R, K, 0, 0.0f, &rsp, &rt, 1);
    int v = (src == 0 && rsp.status == SC2_ST_OK) ? pool_count_outcome(base, hdr, R, &pc, 1) : -1;
    if (src != 0 || rsp.status != SC2_ST_OK || v != 0) fails++;
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    src = run_raw_pool(&s, mode, R, K, 2, 0, 1, &rsp, &rt);
    int mism = -1, poison = -1;
    if (src == 0 && rsp.status == SC2_ST_OK) {
        int vv = pool_count_outcome(base, hdr, R, &pc, 0);
        mism = vv / 100000; poison = vv % 100000;
    }
    int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
    struct sc2_pool_stats st; memset(&st, 0, sizeof(st));
    int sok = (src == 0 && rsp.status == SC2_ST_OK) ?
              pool_query_stats(&s, base, &st) : -1;
    printf("A0POOL_RECOVERY mode=%u dispatch status=%d aux=%u mism_vs_firstseq=%d poison_left=%d identity_ok=%d stats_ok=%d seg_kernel_sum=%llu seg_kernel_window=%llu seg_overlap_pairs=%u lock_errors=%u\n",
           mode, (int)rsp.status, rsp.aux, mism, poison, ident, sok == 0,
           (unsigned long long)st.kernel_sum,
           (unsigned long long)st.kernel_window, st.overlap_pairs,
           st.lock_errors);
    if (src != 0 || rsp.status != SC2_ST_OK || mism != 0 || poison != 0 ||
        !ident || sok != 0 || st.lock_errors != 0 || st.fault != 0) fails++;
    if (session_close(&s, "recovery") != 0) { fails++; cleanup_abort("recovery", "close", -1); }
    struct sc2_pool_stats post;
    if (pool_read_stats_bytes(base, &post) != 0 ||
        !pool_print_stats("recovery_post", mode, &post, 1, 8, 0, 0)) fails++;
    printf("A0POOL_RECOVERY verdict=%s fails=%d fresh_process=1\n",
           fails ? "FAIL" : "PASS", fails);
    pool_free_case(&pc);
    return fails;
}

/* ---------------- A0-K8192 RAW phase (opt-in) ----------------
 * Dedicated {12096x8192} RAW measurement on the synth2 build pair.
 * Tier-1 refs come from sc2_parity_m2 (stock m2, K8192 case);
 * pooled reps are additionally checked bitwise vs the in-process
 * first sequential rep (Tier-3). Gains are staged only via the
 * bounds-checked pool_stage_case_rk(). The perf kind runs the
 * same-session palindrome seq,p1,p2,p4,p8,p8,p4,p2,p1,seq for
 * >=5 blocks (first pooled rep marked cold and separated by the
 * analyzer) plus timing-off seq/p1 overhead pairs, with the
 * per-GEMV success FARF explicitly OFF via the existing boundary
 * setter (flags=1) for measured pooled arms; the session default
 * (ON) is validated before/after and restored, and FARF(ERROR)
 * paths are untouched. Graph/dispatch defaults unchanged. */
static int a0k8192_load_ref(const char *refdir, uint32_t mode,
                            float **out, float *asc_out)
{
    *out = NULL;
    float *refout = malloc((size_t)A0K8192_R * 4);
    if (!refout) { printf("A0K8192REF mode=%u OOM\n", mode); return -1; }
    char refpath[PATH_MAX];
    snprintf(refpath, sizeof refpath, "%s/ref-%u-%s.bin", refdir, mode,
             A0K8192_CASE_NAME);
    FILE *f = fopen(refpath, "rb");
    if (!f) {
        printf("A0K8192REF mode=%u case=%s REF_MISSING file=%s\n", mode,
               A0K8192_CASE_NAME, refpath);
        free(refout); return -1;
    }
    uint32_t rh[5];
    if (fread(rh, 4, 5, f) != 5 || rh[0] != 0x53433252u || rh[1] != mode ||
        rh[2] != (uint32_t)A0K8192_R || rh[3] != (uint32_t)A0K8192_K ||
        fread(refout, 4, (size_t)A0K8192_R, f) != (size_t)A0K8192_R) {
        printf("A0K8192REF mode=%u case=%s REF_BADHDR file=%s\n", mode,
               A0K8192_CASE_NAME, refpath);
        fclose(f); free(refout); return -1;
    }
    fclose(f);
    memcpy(asc_out, &rh[4], 4);
    *out = refout;
    printf("A0K8192REF mode=%u case=%s R=%d K=%d asc=%.9g file=%s\n", mode,
           A0K8192_CASE_NAME, A0K8192_R, A0K8192_K, (double)*asc_out, refpath);
    return 0;
}
static int a0k8192_run_rep(struct session *s, uint8_t *base,
                           const struct sc2_arena_header *hdr,
                           struct pool_case *pc, const float *refout,
                           const char *phase, const char *arm,
                           uint32_t active, int timing_on, int block,
                           int rep, int capture_first, int cold,
                           int farf_expect, int *fails_io)
{
    const int R = pc->R, K = pc->K;
    memset(base + hdr->raw_out_off, 0xAB, (size_t)R * 4);
    hc_note_arena_write((uint64_t)R * 4);
    struct sc2_rsp rsp; memset(&rsp, 0, sizeof rsp);
    uint64_t rt = 0;
    int src = (active == 0)
        ? run_raw_a0(s, hdr, hdr->mode, R, K, 0, 0.0f, &rsp, &rt, timing_on ? 1 : 0)
        : run_raw_pool(s, hdr->mode, R, K, active, 0, timing_on, &rsp, &rt);
    int mism_first = -1, mism_ref = -1, poison = -1;
    if (src == 0 && rsp.status == SC2_ST_OK) {
        int v = pool_count_outcome(base, hdr, R, pc, capture_first);
        mism_first = v / 100000; poison = v % 100000;
        const float *outp = (const float *)(base + hdr->raw_out_off);
        mism_ref = 0;
        for (int i = 0; i < R; i++)
            if (memcmp(&outp[i], &refout[i], 4) != 0) mism_ref++;
    }
    const int ident = timing_on ? (rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0)
                                : (rsp.a0_timing_on == 0);
    const int poolzero_ok = (active == 0) ? rsp_pool_fields_zero(&rsp) : 1;
    int summary_ok = 1, wall_ok = 1;
    if (active != 0) {
        summary_ok = pool_summary_active(rsp.a0_reserved0) == active &&
                     pool_summary_created(rsp.a0_reserved0) == 8 &&
                     pool_summary_badseg(rsp.a0_reserved0) == 0 &&
                     pool_summary_lockform(rsp.a0_reserved0) == 0;
        wall_ok = rsp.a0_pool_wall_ticks > 0 && rsp.a0_pool_window_ticks > 0 &&
                  rsp.a0_pool_sync_ticks + rsp.a0_pool_window_ticks ==
                      rsp.a0_pool_wall_ticks &&
                  rsp.a0_pool_worker_sum_ticks >= rsp.a0_pool_window_ticks &&
                  rsp.a0_pool_worker_max_ticks > 0;
        if (timing_on)
            wall_ok = wall_ok &&
                      rsp.a0_ticks[SC2_A0_GEMV_KERNEL] == rsp.a0_pool_wall_ticks &&
                      rsp.a0_pool_arrived >= 1 && rsp.a0_pool_arrived <= active;
    }
    struct sc2_pool_stats st; memset(&st, 0, sizeof st);
    int stats_ok = 1, segx_ok = 1, farf_on = -1;
    if (active != 0 && src == 0 && rsp.status == SC2_ST_OK) {
        if (pool_query_stats(s, base, &st) != 0) {
            stats_ok = 0;
        } else {
            farf_on = (int)st.farf_success_on;
            if (timing_on) {
                uint32_t hp = pool_host_overlap_pairs(&st);
                if (hp != st.overlap_pairs) {
                    segx_ok = 0;
                    printf("A0K8192STATS_MISMATCH mode=%u case=%s rep=%d arm=%s host_pairs=%u dsp_pairs=%u\n",
                           hdr->mode, pc->name, rep, arm, hp, st.overlap_pairs);
                }
            }
        }
    }
    int seg_ok = 1;
    if (active != 0 && timing_on && stats_ok)
        seg_ok = st.seg_ran_mask == 0xFFu && st.lock_errors == 0 && st.fault == 0 &&
                 st.kernel_sum > 0 && st.kernel_window > 0;
    if (active != 0 && !timing_on && stats_ok)
        seg_ok = st.lock_errors == 0 && st.fault == 0;
    const int ok = src == 0 && rsp.status == SC2_ST_OK && mism_first == 0 &&
                   mism_ref == 0 && poison == 0 && ident == 1 && poolzero_ok &&
                   summary_ok && wall_ok && stats_ok && segx_ok && seg_ok &&
                   (farf_expect < 0 || farf_on == farf_expect);
    printf("A0K8192 mode=%u case=%s phase=%s block=%d rep=%d arm=%s active=%u timing_on=%d cold=%d status=%d aux=%u rt_us=%.3f host_ns=%llu legacy=%llu legacy_v2=%llu timing_flag=%u kernel_wall=%llu inner_sub_max=%llu outsync=%llu act_dma=%llu identity_ok=%d pool_wall=%llu pool_window=%llu pool_sum=%llu pool_max=%u pool_sync=%llu pool_arrived=%u summary=0x%x sum_active=%u sum_created=%u sum_badseg=0x%x mism_vs_firstseq=%d mism_vs_tier1=%d poison_left=%d seg_kernel_sum=%llu seg_kernel_window=%llu seg_overlap_pairs=%u seg_inner_sum=%llu lock_errors=%u farf_on=%d ok=%d\n",
           hdr->mode, pc->name, phase, block, rep, arm, active, timing_on, cold,
           (int)rsp.status, rsp.aux, rt / 1000.0, (unsigned long long)rt,
           (unsigned long long)rsp.dsp_ticks, (unsigned long long)rsp.dsp_ticks_v2,
           rsp.a0_timing_on,
           (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_KERNEL],
           (unsigned long long)rsp.a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA],
           (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_OUTSYNC],
           (unsigned long long)rsp.a0_ticks[SC2_A0_ACT_DMA], ident,
           (unsigned long long)rsp.a0_pool_wall_ticks,
           (unsigned long long)rsp.a0_pool_window_ticks,
           (unsigned long long)rsp.a0_pool_worker_sum_ticks,
           rsp.a0_pool_worker_max_ticks,
           (unsigned long long)rsp.a0_pool_sync_ticks,
           rsp.a0_pool_arrived, rsp.a0_reserved0,
           pool_summary_active(rsp.a0_reserved0),
           pool_summary_created(rsp.a0_reserved0),
           pool_summary_badseg(rsp.a0_reserved0),
           mism_first, mism_ref, poison,
           (unsigned long long)st.kernel_sum,
           (unsigned long long)st.kernel_window, st.overlap_pairs,
           (unsigned long long)st.kernel_inner_sum, st.lock_errors,
           farf_on, ok);
    if (active != 0 && timing_on && stats_ok)
        pool_print_seg_lines(hdr->mode, pc->name, rep, arm, &st);
    if (!ok) (*fails_io)++;
    return ok;
}
static int a0_k8192_phase(const char *abs_so, uint8_t *base, int fd,
                          uint64_t arena_size, uint32_t mode,
                          uint32_t spin_us,
                          const struct sc2_arena_header *hdr,
                          sliceb_weights_t *W0, uint8_t *const *wqblk,
                          const char *refdir)
{
    int fails = 0;
    const char *kind_name = g_a0_k8192_kind == 1 ? "seq-gate" :
                            g_a0_k8192_kind == 2 ? "pooled-gate" : "perf";
    uint64_t bb = 0, ab = 0;
    if (!a0k8192_raw_bounds(hdr, mode, A0K8192_R, A0K8192_K, &bb, &ab)) {
        printf("A0K8192 kind=%s mode=%u short_scratch_refused=1 blob_bytes=%llu act_bytes=%llu refused_before_write=1 (no session opened, no staging write)\n",
               kind_name, mode, (unsigned long long)bb, (unsigned long long)ab);
        return 1;
    }
    arena_fill(base, hdr, W0, wqblk);
    struct pool_case pc;
    int stage_rc = pool_stage_case_rk(base, hdr, A0K8192_R, A0K8192_K,
                                      A0K8192_SEED, A0K8192_CASE_NAME, &pc);
    if (stage_rc != 0) {
        printf("A0K8192 kind=%s mode=%u stage FAIL rc=%d refused_before_write=%d\n",
               kind_name, mode, stage_rc, stage_rc < 0);
        pool_free_case(&pc);
        return 1;
    }
    float *refout = NULL, refasc = 0.0f;
    if (a0k8192_load_ref(refdir, mode, &refout, &refasc) != 0) {
        pool_free_case(&pc);
        return 1;
    }
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0K8192 kind=%s mode=%u session_open FAIL\n", kind_name, mode);
        free(refout); pool_free_case(&pc);
        return 1;
    }
    int rep_global = 0, cold_seen = 0;
    if (g_a0_k8192_kind == 1) {
        for (int rep = 0; rep < 3; rep++)
            a0k8192_run_rep(&s, base, hdr, &pc, refout, "seq-gate", "seq",
                            0, 1, 0, rep_global++, rep == 0, 0, -1, &fails);
        struct sc2_pool_stats st; int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.created == 0 &&
                 st.lock_errors == 0 && st.fault == 0;
        printf("A0K8192STATS kind=seq_default_on mode=%u status=%d farf_on=%u created=%u lock_errors=%u fault=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.created,
               st.lock_errors, st.fault, ok);
        if (!ok) fails++;
    } else if (g_a0_k8192_kind == 2) {
        const uint32_t active = g_a0_k8192_active;
        char arm[8]; snprintf(arm, sizeof arm, "p%u", active);
        a0k8192_run_rep(&s, base, hdr, &pc, refout, "pooled-gate", "seq",
                        0, 1, 0, rep_global++, 1, 0, -1, &fails);
        for (int rep = 0; rep < 3; rep++) {
            const int cold = !cold_seen; cold_seen = 1;
            a0k8192_run_rep(&s, base, hdr, &pc, refout, "pooled-gate", arm,
                            active, 1, 0, rep_global++, 0, cold, 1, &fails);
        }
    } else {
        struct sc2_pool_stats st; int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1;
        printf("A0K8192FARF kind=default_on mode=%u status=%d farf_on=%u expect=1 ok=%d\n",
               mode, (int)status, st.farf_success_on, ok);
        if (!ok) fails++;
        ok = pool_query_stats_flags(&s, base, &st, 1u, &status) == 0 &&
             st.farf_success_on == 0;
        printf("A0K8192FARF kind=setter_off mode=%u status=%d farf_on=%u expect=0 ok=%d\n",
               mode, (int)status, st.farf_success_on, ok);
        if (!ok) fails++;
        static const int pal[10] = { 0, 1, 2, 4, 8, 8, 4, 2, 1, 0 };
        for (int block = 0; block < 5; block++) {
            for (int j = 0; j < 10; j++) {
                const uint32_t active = (uint32_t)pal[j];
                char arm[8];
                if (active == 0) snprintf(arm, sizeof arm, "seq");
                else snprintf(arm, sizeof arm, "p%u", active);
                const int cold = (active != 0 && !cold_seen) ? 1 : 0;
                if (cold) cold_seen = 1;
                a0k8192_run_rep(&s, base, hdr, &pc, refout, "perf", arm,
                                active, 1, block, rep_global++,
                                block == 0 && j == 0, cold,
                                active ? 0 : -1, &fails);
            }
        }
        static const int oh[4] = { 0, 1, 1, 0 };
        for (int pair = 0; pair < 5; pair++) {
            for (int j = 0; j < 4; j++) {
                const uint32_t active = (uint32_t)oh[j];
                char arm[8];
                if (active == 0) snprintf(arm, sizeof arm, "seq");
                else snprintf(arm, sizeof arm, "p%u", active);
                a0k8192_run_rep(&s, base, hdr, &pc, refout, "overhead", arm,
                                active, 0, pair, rep_global++, 0, 0,
                                active ? 0 : -1, &fails);
            }
        }
        ok = pool_query_stats_flags(&s, base, &st, 2u, &status) == 0 &&
             st.farf_success_on == 1;
        printf("A0K8192FARF kind=setter_restore_on mode=%u status=%d farf_on=%u expect=1 ok=%d\n",
               mode, (int)status, st.farf_success_on, ok);
        if (!ok) fails++;
    }
    if (session_close(&s, "k8192") != 0) fails++;
    {
        struct sc2_pool_stats post;
        if (pool_read_stats_bytes(base, &post) != 0) {
            printf("A0K8192STATS kind=k8192_post read FAIL\n");
            fails++;
        } else if (g_a0_k8192_kind == 1) {
            int ok = post.created == 0 && post.lock_errors == 0 &&
                     post.fault == 0 && post.farf_success_on == 1;
            printf("A0K8192STATS kind=k8192_post mode=%u created=%u lock_errors=%u fault=%u farf_on=%u ok=%d\n",
                   mode, post.created, post.lock_errors, post.fault,
                   post.farf_success_on, ok);
            if (!ok) fails++;
        } else if (!pool_print_stats("k8192_post", mode, &post, 1, 8, 0, 0)) {
            fails++;
        }
    }
    printf("A0K8192_DONE kind=%s mode=%u active=%u fails=%d\n",
           kind_name, mode, g_a0_k8192_active, fails);
    free(refout);
    pool_free_case(&pc);
    return fails;
}

/* ---------------- guard phase ---------------- */
static int guard_phase(struct session *s, uint8_t *base,
                       const struct sc2_arena_header *hdr)
{
    int fails = 0;
    float *gv = (float *)(base + hdr->guard_v_off);
    float pattern[SC2_HEAD_DIM];
    for (int i = 0; i < (int)SC2_HEAD_DIM; i++) pattern[i] = guard_pattern(i);
    struct { uint32_t pos; int32_t expect_status; int expect_unchanged; } gc[3] = {
        { 100000u, SC2_ST_POS_LIMIT, 1 },
        { 8192u,   SC2_ST_POS_LIMIT, 1 },
        { 8191u,   SC2_ST_OK,        0 },
    };
    for (int i = 0; i < 3; i++) {
        struct sc2_req req; struct sc2_rsp rsp;
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_GUARD_SELFTRIG; req.pos = gc[i].pos;
        if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, NULL) != 0) {
            printf("GUARD pos=%u TRANSPORT_FAIL\n", gc[i].pos); fails++; continue;
        }
        int unchanged = (memcmp(gv, pattern, sizeof(pattern)) == 0);
        printf("GUARD pos=%u status=%d expect=%d aux_rc=%d(s32) buffer_unchanged=%d expect_unchanged=%d\n",
               gc[i].pos, (int)rsp.status, gc[i].expect_status, (int32_t)rsp.aux,
               unchanged, gc[i].expect_unchanged);
        if (rsp.status != gc[i].expect_status || unchanged != gc[i].expect_unchanged) fails++;
        memcpy(gv, pattern, sizeof(pattern)); /* restore between probes */
        hc_note_arena_write(sizeof(pattern));
    }
    /* graph-level refusal: self-trig submit at pos 8192 */
    {
        struct sc2_req req; struct sc2_rsp rsp;
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_SUBMIT_TOKEN; req.flags = SC2_FLAG_TRIG_SELFTRIG;
        req.token = 11; req.pos = 8192;
        if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, NULL) != 0) {
            printf("GUARD submit_selftrig_pos8192 TRANSPORT_FAIL\n"); fails++;
        } else {
            printf("GUARD submit_selftrig_pos8192 status=%d expect=%d tokens_done=%llu\n",
                   (int)rsp.status, SC2_ST_POS_LIMIT, (unsigned long long)rsp.tokens_done);
            if (rsp.status != SC2_ST_POS_LIMIT || rsp.tokens_done != 0) fails++;
        }
    }
    return fails;
}

/* ---------------- graph phase (WP-B1/B2, N-layer) ---------------- */
static float bf16_to_f32_h(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static int graph_phase(struct session *s, uint8_t *base,
                       const struct sc2_arena_header *hdr,
                       sliceb_weights_t *Wo, int is_q40)
{
    int fails = 0;
    const int NL = (int)hdr->n_layer;
    cpu_ref_model_t ref, refaq;
    int have_aq = is_q40;
    memset(&refaq, 0, sizeof(refaq));
    if (cpu_ref_init(&ref, Wo, 0) || (have_aq && cpu_ref_init(&refaq, Wo, 1))) {
        fprintf(stderr, "sc2: oracle init OOM\n"); return 1;
    }
    cmp_stats_t st_fp, st_aq;
    cmp_stats_init(&st_fp); cmp_stats_init(&st_aq);
    int argmax_mm_fp = 0, argmax_mm_aq = 0;
    uint64_t *compute_rt = calloc((size_t)SEQ_LEN, sizeof(uint64_t));
    /* WP-B2 steady-state host-copy measurement: snapshot the counter;
     * the decode loop below must write ZERO bytes into the arena. */
    uint64_t hostcopy_before = g_arena_write_bytes_total;
    int desc_table_builds = (int)g_desc_table_builds; /* real counter (R2) */
    for (int pos = 0; pos < SEQ_LEN; pos++) {
        int token = SEQ_TOKENS[pos];
        cpu_ref_step(&ref, token, pos);
        if (have_aq) cpu_ref_step(&refaq, token, pos);
        struct sc2_req req; struct sc2_rsp rsp; uint64_t rt = 0;
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_SUBMIT_TOKEN; req.flags = a0_graph_flag(pos);
        req.token = (uint32_t)token; req.pos = (uint32_t)pos;
        if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, &rt) != 0 ||
            rsp.status != SC2_ST_OK) {
            printf("sc2: GRAPH pos=%d token=%d STATUS_FAIL status=%d\n", pos, token, (int)rsp.status);
            fails++; break;
        }
        {
            const int expect_on = (req.flags & SC2_FLAG_A0_TIMING) != 0;
            const int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
            if (expect_on && (rsp.a0_timing_on != 1 || !ident)) fails++;
            if (!expect_on && rsp.a0_timing_on != 0) fails++;
            if (!rsp_pool_fields_zero(&rsp)) fails++; /* graph never pooled */
            printf("A0TIMING pos=%d timing_on=%u expect_on=%d identity_ok=%d legacy=%llu v2=%llu host_rt_us=%.3f flush_full=%llu prep_fold=%llu prep_stage=%llu gemv_kernel=%llu gemv_outsync=%llu attn=%llu kv_append=%llu act_dma=%llu final_flush=%llu residual=%llu sub_inner=%llu sub_attn_dma=%llu sub_flush_targeted=%llu cnt_flush=%u cnt_targeted=%u cnt_final=%u cnt_gemv=%u cnt_strips=%u cnt_pops=%u cnt_folds=%u cnt_prepstage=%u cnt_attn=%u cnt_attn_dma_pops=%u cnt_kvapp=%u cnt_inner_waits=%u\n",
                   pos, rsp.a0_timing_on, expect_on, ident,
                   (unsigned long long)rsp.dsp_ticks,
                   (unsigned long long)rsp.dsp_ticks_v2, rt / 1000.0,
                   (unsigned long long)rsp.a0_ticks[SC2_A0_FLUSH_FULL],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_PREP_FOLD],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_PREP_STAGE],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_KERNEL],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_OUTSYNC],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_ATTN],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_KV_APPEND],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_ACT_DMA],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_FINAL_FLUSH],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_RESIDUAL],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_SUB_ATTN_DMA],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_SUB_FLUSH_TARGETED],
                   rsp.a0_counts[SC2_A0_CNT_FLUSH_FULL],
                   rsp.a0_counts[SC2_A0_CNT_FLUSH_TARGETED],
                   rsp.a0_counts[SC2_A0_CNT_FINAL_FLUSH],
                   rsp.a0_counts[SC2_A0_CNT_GEMV_CALLS],
                   rsp.a0_counts[SC2_A0_CNT_STRIPS],
                   rsp.a0_counts[SC2_A0_CNT_OUTPUT_POPS],
                   rsp.a0_counts[SC2_A0_CNT_FOLDS],
                   rsp.a0_counts[SC2_A0_CNT_PREP_STAGE],
                   rsp.a0_counts[SC2_A0_CNT_ATTN_CALLS],
                   rsp.a0_counts[SC2_A0_CNT_ATTN_DMA_POPS],
                   rsp.a0_counts[SC2_A0_CNT_KV_APPEND_CALLS],
                   rsp.a0_counts[SC2_A0_CNT_INNER_DMA_WAITS]);
        }
        compute_rt[pos] = rt;
        uint32_t slot_off = hdr->logits_off[pos & 1];
        if (rsp.logits_off != slot_off) { printf("sc2: GRAPH pos=%d logits double-buffer slot mismatch rsp=%u expect=%u\n", pos, rsp.logits_off, slot_off); fails++; }
        /* emb stage */
        cmp_one(&st_fp, "fp32", pos, "emb", (const float *)(base + hdr->stage_emb_off), ref.emb, SC2_D_MODEL);
        if (have_aq) cmp_one(&st_aq, "aq", pos, "emb", (const float *)(base + hdr->stage_emb_off), refaq.emb, SC2_D_MODEL);
        for (int L = 0; L < NL; L++) {
            const cpu_ref_layer_t *rl = &ref.layer[L];
            const cpu_ref_layer_t *ra = have_aq ? &refaq.layer[L] : NULL;
            char lab[40];
            struct { const char *name; const float *dsp; const float *rf; const float *ra; int n; uint32_t off; } stages[] = {
                { "attn_norm_out", NULL, rl->xn,  ra ? ra->xn : NULL,  SC2_D_MODEL, hdr->xn_off[L] },
                { "q_postrope",    NULL, rl->q,   ra ? ra->q : NULL,   SC2_DQ,      hdr->q_off[L] },
                { "k_postrope",    NULL, rl->k,   ra ? ra->k : NULL,   SC2_DKV,     hdr->k_off[L] },
                { "v",             NULL, rl->v,   ra ? ra->v : NULL,   SC2_DKV,     hdr->v_off[L] },
                { "attn_out",      NULL, rl->attn,ra ? ra->attn : NULL,SC2_DQ,      hdr->attn_off[L] },
                { "resid1",        NULL, rl->x1,  ra ? ra->x1 : NULL,  SC2_D_MODEL, hdr->x1_off[L] },
                { "ffn_norm_out",  NULL, rl->xn2, ra ? ra->xn2 : NULL, SC2_D_MODEL, hdr->xn2_off[L] },
                { "gate",          NULL, rl->gate,ra ? ra->gate : NULL,SC2_FFN_DIM, hdr->gate_off[L] },
                { "up",            NULL, rl->up,  ra ? ra->up : NULL,  SC2_FFN_DIM, hdr->up_off[L] },
                { "swiglu",        NULL, rl->swi, ra ? ra->swi : NULL, SC2_FFN_DIM, hdr->swi_off[L] },
                { "resid2",        NULL, rl->x2,  ra ? ra->x2 : NULL,  SC2_D_MODEL, hdr->x2_off[L] },
            };
            for (size_t si = 0; si < sizeof stages / sizeof stages[0]; si++) {
                snprintf(lab, sizeof lab, "L%d.%s", L, stages[si].name);
                const float *dsp = (const float *)(base + stages[si].off);
                cmp_one(&st_fp, "fp32", pos, lab, dsp, stages[si].rf, stages[si].n);
                if (have_aq) cmp_one(&st_aq, "aq", pos, lab, dsp, stages[si].ra, stages[si].n);
            }
        }
        cmp_one(&st_fp, "fp32", pos, "final_norm_out", (const float *)(base + hdr->xfin_off), ref.xfin, SC2_D_MODEL);
        if (have_aq) cmp_one(&st_aq, "aq", pos, "final_norm_out", (const float *)(base + hdr->xfin_off), refaq.xfin, SC2_D_MODEL);
        cmp_one(&st_fp, "fp32", pos, "logits", (const float *)(base + slot_off), ref.logits, SC2_VOCAB);
        if (have_aq) cmp_one(&st_aq, "aq", pos, "logits", (const float *)(base + slot_off), refaq.logits, SC2_VOCAB);
        const float *logits = (const float *)(base + slot_off);
        int am = 0; for (int i = 1; i < (int)SC2_VOCAB; i++) if (logits[i] > logits[am]) am = i;
        if ((int)rsp.argmax != am) { printf("sc2: GRAPH pos=%d argmax slot mismatch rsp=%u slot=%d\n", pos, rsp.argmax, am); fails++; }
        if (rsp.argmax != (uint32_t)ref.argmax) argmax_mm_fp++;
        if (have_aq && rsp.argmax != (uint32_t)refaq.argmax) argmax_mm_aq++;
        printf("sc2: GRAPH pos=%d token=%d argmax=%u fp_argmax=%d rt_us=%.3f\n",
               pos, token, rsp.argmax, ref.argmax, rt / 1000.0);
    }
    uint64_t hostcopy_decode_delta = g_arena_write_bytes_total - hostcopy_before;
    printf("HOSTCOPY decode_phase_bytes=%llu per_token_bytes=%llu desc_table_builds=%d setup_total_bytes=%llu (steady-state host-copy term; counter wired to all host arena-write sites, R2)\n",
           (unsigned long long)hostcopy_decode_delta,
           (unsigned long long)(SEQ_LEN ? hostcopy_decode_delta / (uint64_t)SEQ_LEN : 0),
           desc_table_builds, (unsigned long long)hostcopy_before);
    if (hostcopy_decode_delta != 0) fails++;
    printf("A0SUMMARY mode=%u timing_mode=%d submitted_at_graph_end=%llu desc_table_builds=%d hostcopy_decode_bytes=%llu setup_total_bytes=%llu rsp_size=%zu\n",
           hdr->mode, g_a0_timing_mode, (unsigned long long)s->submitted,
           desc_table_builds, (unsigned long long)hostcopy_decode_delta,
           (unsigned long long)hostcopy_before, sizeof(struct sc2_rsp));
    /* KV persistence: bf16 planes vs fp32 oracle caches (widened) +
     * tail poison (arena was 0xAB-filled; planes past SEQ_LEN must
     * remain 0xAB) + block-table bitmap audit. */
    int tail_bad = 0, bitmap_bad = 0;
    double kv_worst = 1.0;
    {
        const uint16_t *kp = (const uint16_t *)(base + hdr->kv_k_plane_off);
        const uint16_t *vp = (const uint16_t *)(base + hdr->kv_v_plane_off);
        float tmpk[SC2_HEAD_DIM], tmpv[SC2_HEAD_DIM];
        for (int L = 0; L < NL; L++) {
            for (int kv = 0; kv < (int)SC2_N_KV_HEAD; kv++) {
                for (int p = 0; p < SEQ_LEN; p++) {
                    const uint16_t *krow = kp + ((size_t)(L * SC2_N_KV_HEAD + kv) * SC2_SEQ_MAX + p) * SC2_HEAD_DIM;
                    const uint16_t *vrow = vp + ((size_t)(L * SC2_N_KV_HEAD + kv) * SC2_SEQ_MAX + p) * SC2_HEAD_DIM;
                    for (int i = 0; i < (int)SC2_HEAD_DIM; i++) { tmpk[i] = bf16_to_f32_h(krow[i]); tmpv[i] = bf16_to_f32_h(vrow[i]); }
                    metrics_t mk1 = metrics_of(tmpk, ref.layer[L].kcache + ((size_t)kv*SC2_SEQ_MAX+p)*SC2_HEAD_DIM, SC2_HEAD_DIM);
                    metrics_t mk2 = metrics_of(tmpv, ref.layer[L].vcache + ((size_t)kv*SC2_SEQ_MAX+p)*SC2_HEAD_DIM, SC2_HEAD_DIM);
                    if (mk1.cos < kv_worst) kv_worst = mk1.cos;
                    if (mk2.cos < kv_worst) kv_worst = mk2.cos;
                }
                const uint8_t *kb = (const uint8_t *)(kp + (size_t)(L * SC2_N_KV_HEAD + kv) * SC2_SEQ_MAX * SC2_HEAD_DIM);
                const uint8_t *vb = (const uint8_t *)(vp + (size_t)(L * SC2_N_KV_HEAD + kv) * SC2_SEQ_MAX * SC2_HEAD_DIM);
                size_t tail_off = (size_t)SEQ_LEN * SC2_HEAD_DIM * 2;
                size_t tail_len = (size_t)(SC2_SEQ_MAX - SEQ_LEN) * SC2_HEAD_DIM * 2;
                for (size_t i = 0; i < tail_len; i++) {
                    if (kb[tail_off+i] != 0xAB) tail_bad++;
                    if (vb[tail_off+i] != 0xAB) tail_bad++;
                }
            }
        }
        const struct sc2_kv_block *tab = (const struct sc2_kv_block *)(base + hdr->kv_table_off);
        for (uint32_t idx = 0; idx < hdr->n_kv_blocks; idx++) {
            uint32_t lo = tab[idx].pos_lo;
            uint32_t expect = 0;
            for (uint32_t t = 0; t < SC2_KV_BLOCK_TOKENS; t++)
                if (lo + t < (uint32_t)SEQ_LEN) expect |= (1u << t);
            if (tab[idx].bitmap != expect || tab[idx].type_k != SC2_KV_BF16 || tab[idx].type_v != SC2_KV_BF16) {
                printf("KV_BLOCK bad idx=%u L=%u kv=%u lo=%u bitmap=0x%x expect=0x%x type_k=%u type_v=%u\n",
                       idx, tab[idx].layer, tab[idx].kv_head, lo, tab[idx].bitmap, expect, tab[idx].type_k, tab[idx].type_v);
                bitmap_bad++;
            }
        }
        printf("KV_TABLE n_blocks=%u bitmap_bad=%d layout_tag=%u (STAGED=0: A/B/A' not frozen) type=bf16\n",
               hdr->n_kv_blocks, bitmap_bad, hdr->kv_layout_tag);
    }
    uint64_t rt_min = UINT64_MAX, rt_max = 0; double rt_sum = 0;
    for (int i = 0; i < SEQ_LEN; i++) {
        if (compute_rt[i] < rt_min) rt_min = compute_rt[i];
        if (compute_rt[i] > rt_max) rt_max = compute_rt[i];
        rt_sum += (double)compute_rt[i];
    }
    free(compute_rt);
    int exploratory = (NL == 3);
    printf("SC2-GRAPH mode=%u n_layer=%d exploratory=%d fp32[worst_cos=%.8f worst_stage=%s miss9999=%d below999=%d stages=%d argmax_mismatch=%d] aq[worst_cos=%.8f worst_stage=%s miss9999=%d below999=%d stages=%d argmax_mismatch=%d applicable=%d] kv_worst_cos=%.8f kv_tail_violations=%d kv_bitmap_bad=%d hostcopy_decode_bytes=%llu compute_rt_us[min=%.3f mean=%.3f max=%.3f] (OBSERVATION ONLY -- no tok/s claim)\n",
           hdr->mode, NL, exploratory, st_fp.worst_cos, st_fp.worst_name, st_fp.miss9999, st_fp.below999,
           st_fp.nstages, argmax_mm_fp,
           st_aq.worst_cos, st_aq.worst_name, st_aq.miss9999, st_aq.below999,
           st_aq.nstages, argmax_mm_aq, have_aq, kv_worst, tail_bad, bitmap_bad,
           (unsigned long long)hostcopy_decode_delta,
           rt_min/1000.0, rt_sum/SEQ_LEN/1000.0, rt_max/1000.0);
    if (tail_bad || bitmap_bad) fails++;
    if (argmax_mm_fp && !exploratory) fails++;
    if (!is_q40) {
        if (st_fp.worst_cos < 0.9999 || st_fp.miss9999 != 0) fails++;
    } else {
        if (!exploratory) {
            if (st_fp.worst_cos < 0.999 || st_fp.below999 != 0) fails++;
        } else {
            printf("SC2-EXPLORE L=3 fp32 compounding probe (not a gate): worst_cos=%.8f below999=%d argmax_mm_fp=%d\n",
                   st_fp.worst_cos, st_fp.below999, argmax_mm_fp);
        }
        if (st_aq.worst_cos < 0.999 || st_aq.below999 != 0) fails++;
        if (argmax_mm_aq && !exploratory) { /* fp argmax is the hard gate */ }
    }
    cpu_ref_free(&ref);
    if (have_aq) cpu_ref_free(&refaq);
    return fails;
}

/* ---------------- A0 pooled-graph replay (opt-in env phases) ----------------
 * Full synth2 graph at active 0/1/2/4/8 via SC2_OP_GRAPH_RESET between
 * same-session 16-token arms (no descriptor rebuild, no arena refill;
 * stale KV planes unread because bitmaps gate attention). The first
 * sequential arm captures per-pos stage buffers + logits + KV planes;
 * every later arm must match bitwise (stages incl. residuals, logits,
 * argmax, KV pos<16), with the unchanged fp32/aq oracle compare run on
 * the capture arm only (known exceptions counted once: 702 pos15
 * argmax, 628 aq below999=1). Perf arms ride per-token rsp aggregates
 * -- no stats/debug packets inside a measured replay. */
struct graph_stage_desc {
    char name[32];
    uint32_t off, n, cap_off;
};
struct graph_capture {
    int nstages;
    uint32_t stage_bytes; /* per pos */
    struct graph_stage_desc *stages;
    uint8_t *stage_data;  /* SEQ_LEN * stage_bytes */
    float *logits;        /* SEQ_LEN * SC2_VOCAB */
    size_t plane_bytes;
    uint8_t *kvk, *kvvec;
};
static void graph_add_stage(struct graph_capture *cap, int *idx,
                            uint32_t *off, const char *name,
                            uint32_t o, uint32_t n)
{
    struct graph_stage_desc *st = &cap->stages[*idx];
    snprintf(st->name, sizeof(st->name), "%s", name);
    st->off = o; st->n = n; st->cap_off = *off;
    *off += n * 4; (*idx)++;
}
static int graph_capture_alloc(const struct sc2_arena_header *hdr,
                               struct graph_capture *cap)
{
    memset(cap, 0, sizeof(*cap));
    const int NL = (int)hdr->n_layer;
    cap->stages = calloc((size_t)(1 + NL * 11 + 1), sizeof(*cap->stages));
    if (!cap->stages) return -1;
    int idx = 0; uint32_t off = 0; char lab[32];
    graph_add_stage(cap, &idx, &off, "emb", hdr->stage_emb_off, SC2_D_MODEL);
    for (int L = 0; L < NL; L++) {
        struct { const char *sfx; uint32_t o, n; } defs[11] = {
            { "attn_norm_out", hdr->xn_off[L], SC2_D_MODEL },
            { "q_postrope", hdr->q_off[L], SC2_DQ },
            { "k_postrope", hdr->k_off[L], SC2_DKV },
            { "v", hdr->v_off[L], SC2_DKV },
            { "attn_out", hdr->attn_off[L], SC2_DQ },
            { "resid1", hdr->x1_off[L], SC2_D_MODEL },
            { "ffn_norm_out", hdr->xn2_off[L], SC2_D_MODEL },
            { "gate", hdr->gate_off[L], SC2_FFN_DIM },
            { "up", hdr->up_off[L], SC2_FFN_DIM },
            { "swiglu", hdr->swi_off[L], SC2_FFN_DIM },
            { "resid2", hdr->x2_off[L], SC2_D_MODEL },
        };
        for (int i = 0; i < 11; i++) {
            snprintf(lab, sizeof(lab), "L%d.%s", L, defs[i].sfx);
            graph_add_stage(cap, &idx, &off, lab, defs[i].o, defs[i].n);
        }
    }
    graph_add_stage(cap, &idx, &off, "final_norm_out", hdr->xfin_off, SC2_D_MODEL);
    cap->nstages = idx; cap->stage_bytes = off;
    cap->stage_data = calloc((size_t)SEQ_LEN, off);
    cap->logits = calloc((size_t)SEQ_LEN * SC2_VOCAB, sizeof(float));
    cap->plane_bytes = (size_t)NL * SC2_N_KV_HEAD * SC2_SEQ_MAX *
                       SC2_HEAD_DIM * 2;
    cap->kvk = malloc(cap->plane_bytes);
    cap->kvvec = malloc(cap->plane_bytes);
    if (!cap->stage_data || !cap->logits || !cap->kvk || !cap->kvvec) return -1;
    return 0;
}
static void graph_capture_free(struct graph_capture *cap)
{
    free(cap->stages); free(cap->stage_data); free(cap->logits);
    free(cap->kvk); free(cap->kvvec);
    memset(cap, 0, sizeof(*cap));
}
/* Between-arm poison (counted setup bytes; snapshot taken after). */
static uint64_t graph_poison_stages(uint8_t *base,
                                    const struct sc2_arena_header *hdr,
                                    const struct graph_capture *cap)
{
    uint64_t bytes = 0;
    for (int i = 0; i < cap->nstages; i++) {
        memset(base + cap->stages[i].off, 0xAB,
               (size_t)cap->stages[i].n * 4);
        bytes += (uint64_t)cap->stages[i].n * 4;
    }
    for (int s = 0; s < 2; s++) {
        memset(base + hdr->logits_off[s], 0xAB, (size_t)SC2_VOCAB * 4);
        bytes += (uint64_t)SC2_VOCAB * 4;
    }
    hc_note_arena_write(bytes);
    return bytes;
}
static int graph_reset_packet(struct session *s, const char *tag,
                              uint64_t *tokens_done_out)
{
    struct sc2_req req; struct sc2_rsp rsp; uint64_t rt = 0;
    memset(&req, 0, sizeof(req));
    req.op = SC2_OP_GRAPH_RESET; req.flags = 0;
    int src = sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, &rt);
    int fails = 0;
    if (src != 0 || rsp.status != SC2_ST_OK) fails++;
    if (!rsp_pool_fields_zero(&rsp)) fails++;
    if (tokens_done_out) *tokens_done_out = rsp.tokens_done;
    printf("A0GRAPHRESET tag=%s status=%d tokens_done=%llu pool_zero=%d rt_us=%.3f\n",
           tag, (int)rsp.status, (unsigned long long)rsp.tokens_done,
           rsp_pool_fields_zero(&rsp), rt / 1000.0);
    return fails;
}
static int graph_kv_audit(uint8_t *base, const struct sc2_arena_header *hdr,
                          struct graph_capture *cap, int do_capture,
                          const char *arm_name, uint32_t active)
{
    int fails = 0;
    const int NL = (int)hdr->n_layer;
    const uint16_t *kp = (const uint16_t *)(base + hdr->kv_k_plane_off);
    const uint16_t *vp = (const uint16_t *)(base + hdr->kv_v_plane_off);
    int mism = 0;
    if (do_capture) {
        memcpy(cap->kvk, kp, cap->plane_bytes);
        memcpy(cap->kvvec, vp, cap->plane_bytes);
    } else {
        const uint16_t *ck = (const uint16_t *)cap->kvk;
        const uint16_t *cv = (const uint16_t *)cap->kvvec;
        size_t nelem = cap->plane_bytes / 2;
        for (size_t i = 0; i < nelem; i++) {
            if (kp[i] != ck[i]) mism++;
            if (vp[i] != cv[i]) mism++;
        }
    }
    int tail_bad = 0;
    for (int L = 0; L < NL; L++) {
        for (int kv = 0; kv < (int)SC2_N_KV_HEAD; kv++) {
            const uint8_t *kb = (const uint8_t *)(kp +
                (size_t)(L * SC2_N_KV_HEAD + kv) * SC2_SEQ_MAX * SC2_HEAD_DIM);
            const uint8_t *vb = (const uint8_t *)(vp +
                (size_t)(L * SC2_N_KV_HEAD + kv) * SC2_SEQ_MAX * SC2_HEAD_DIM);
            size_t tail_off = (size_t)SEQ_LEN * SC2_HEAD_DIM * 2;
            size_t tail_len = (size_t)(SC2_SEQ_MAX - SEQ_LEN) * SC2_HEAD_DIM * 2;
            for (size_t i = 0; i < tail_len; i++) {
                if (kb[tail_off + i] != 0xAB) tail_bad++;
                if (vb[tail_off + i] != 0xAB) tail_bad++;
            }
        }
    }
    int bitmap_bad = 0;
    {
        const struct sc2_kv_block *tab =
            (const struct sc2_kv_block *)(base + hdr->kv_table_off);
        for (uint32_t bi = 0; bi < hdr->n_kv_blocks; bi++) {
            uint32_t lo = tab[bi].pos_lo, expect = 0;
            for (uint32_t t = 0; t < SC2_KV_BLOCK_TOKENS; t++)
                if (lo + t < (uint32_t)SEQ_LEN) expect |= (1u << t);
            if (tab[bi].bitmap != expect) bitmap_bad++;
        }
    }
    printf("A0GRAPHKV mode=%u arm=%s active=%u kv_mism_elems=%d tail_bad=%d bitmap_bad=%d\n",
           hdr->mode, arm_name, active, mism, tail_bad, bitmap_bad);
    if (mism || tail_bad || bitmap_bad) fails++;
    return fails;
}
struct graph_arm_cfg {
    uint32_t active;       /* 0 = sequential */
    int timing_on;
    int do_oracle;         /* capture arm only */
    int do_capture;        /* first sequential arm */
    const char *arm_name;  /* seq / p1 / p2 / p4 / p8 */
    int block, seqidx, target_active;
    /* A0-residual arm-boundary snapshots (0 = legacy arm behaviour,
     * byte-identical accounting): when resid_snap, one stats packet
     * is taken before token 0 (after reset+poison; submitted-token
     * accounting starts after it) and one after token 15 (deltas
     * captured before it). farf_on: -1 = read-only/no-set (snapshot
     * must report the session state), 0/1 = setter OFF/ON combined
     * into the before snapshot. resid_phase: 1 = Phase-1 (farf must
     * stay ON in every snapshot), 2 = Phase-2 toggle. */
    int resid_snap;
    int farf_on;
    int resid_phase;
    /* A0-cache E1: skip_postatn sets SC2_FLAG_A0_SKIP_POSTATN on every
     * token of this arm; cache_counts enforces the per-arm timing-on
     * flush counts (A: 12*NL+2, B: 11*NL+2, final flush 1). Zero =
     * legacy arm behaviour (all pre-existing callers). */
    int skip_postatn;
    int cache_counts;
    /* A0 Phase-2A gateup: 1 sets SC2_FLAG_A0_GATEUP on every token of
     * this arm (UP reuses gate's staged act + prep bits; folds/token
     * drop by NL: stock 5*NL+1, opt 4*NL+1). Init-last field so all
     * positional initializers above stay valid (zero = stock). */
    int gateup;
    /* A0 O1 QKV reuse: 1 sets SC2_FLAG_A0_QKVREUSE on every token of
     * this arm (K/V reuse Q's staged act + prep bits; folds/token
     * drop by 2*NL on top of gateup). Zero = off. */
    int qkvreuse;
    /* A0 VT-UP1D: 1 sets SC2_FLAG_A0_VTOUT on every token of this
     * arm (UP direct-VTCM + swiglu-from-VTCM + one bulk drain/layer;
     * folds unchanged, pops drop by 7*NL). Init-last; zero = off. */
    int vtout;
    /* A0 DEFER-UP1: 1 sets SC2_FLAG_A0_DEFER on every token of this
     * arm (UP same-ring deferred push batch; folds/pops/strips
     * counts identical to stock). Init-last; zero = off. */
    int defer;
#if defined(SC2_A0_PRIV_BENCH)
    /* A0-PRIV-R1 bench (init-last; zero = legacy arms untouched):
     * priv_bench arms run the boundary-setter snapshot pair
     * (mutually exclusive with resid_snap), priv_on selects setter
     * code 3=OFF/4=ON (no wire flag exists), priv_counts enforces
     * the per-token flush/pops table (stock 12*NL+2 / 456|120,
     * priv 8*NL+2 / 268|76, final flush 1, timing-on only). */
    int priv_bench;
    int priv_on;
    int priv_counts;
#endif
};
static int graph_replay_arm(struct session *s, uint8_t *base,
                            const struct sc2_arena_header *hdr,
                            sliceb_weights_t *Wo, int is_q40,
                            struct graph_capture *cap,
                            const struct graph_arm_cfg *cfg)
{
    int fails = 0;
    const int NL = (int)hdr->n_layer;
    const uint32_t expect_gemvs = (uint32_t)(7 * NL + 1);
    const uint32_t active = cfg->active;
    const int timing_on = cfg->timing_on;
    uint64_t tokens_before = 0;
    /* A0-residual boundary state (only touched when cfg->resid_snap). */
    int bitmap_bad_reset = 0;
    struct sc2_pool_stats rs_before, rs_after;
    int rs_before_ok = 0, rs_after_ok = 0;
    memset(&rs_before, 0, sizeof(rs_before));
    memset(&rs_after, 0, sizeof(rs_after));
#if defined(SC2_A0_PRIV_BENCH)
    struct sc2_pool_stats pv_before, pv_after;
    int pv_before_ok = 0, pv_after_ok = 0;
    int32_t pv_before_status = 0, pv_after_status = 0;
    uint64_t pv_drain_ticks = 0, pv_drain_pops = 0;
    uint64_t pv_fence_ticks = 0, pv_fence_cnt = 0;
    uint64_t pv_init_ticks = 0, pv_init_cnt = 0, pv_vtoff_cnt = 0;
    uint32_t pv_on_before = 0, pv_on_after = 0, pv_off_before = 0;
    uint64_t pv_off_before64 = 0, pv_bytes_before64 = 0;
    uint64_t pv_off_after64 = 0, pv_bytes_after64 = 0;
    uint32_t pv_farf_before = 0, pv_farf_after = 0;
    uint32_t pv_created_before = 0, pv_created_after = 0;
    int pv_lock_delta = 0;
    uint32_t pv_fault_after = 0;
    int pv_geom_after_ok = 0;
    memset(&pv_before, 0, sizeof(pv_before));
    memset(&pv_after, 0, sizeof(pv_after));
#endif
    fails += graph_reset_packet(s, cfg->arm_name, &tokens_before);
    if (fails) {
        printf("A0GRAPHARM mode=%u arm=%s active=%u timing_on=%d block=%d seqidx=%d ABORT=reset submitted=%llu fails=%d\n",
               hdr->mode, cfg->arm_name, active, timing_on, cfg->block,
               cfg->seqidx, (unsigned long long)s->submitted, fails);
        return fails;
    }
#if defined(SC2_A0_PRIV_BENCH)
    if (cfg->resid_snap || cfg->priv_bench) {
#else
    if (cfg->resid_snap) {
#endif
        /* Direct host-side check of the cleared reset bitmaps in the
         * mapped arena (no packet): every block bitmap must be 0
         * immediately after GRAPH_RESET (the reset packet's wrapper
         * full flush completed before its rsp, hence before poison:
         * no DSP packet / destination touch intervenes below). */
        const struct sc2_kv_block *tab =
            (const struct sc2_kv_block *)(base + hdr->kv_table_off);
        for (uint32_t bi = 0; bi < hdr->n_kv_blocks; bi++)
            if (tab[bi].bitmap != 0) bitmap_bad_reset++;
        if (bitmap_bad_reset) fails++;
    }
    uint64_t poison_bytes = graph_poison_stages(base, hdr, cap);
#if defined(SC2_A0_PRIV_BENCH)
    if (cfg->priv_bench) {
        /* Pre-token order proof: printed ONLY on the path where the
         * reset packet already returned OK (abort above otherwise),
         * immediately after poison, before the boundary setter.
         * The end-of-arm setup_poison_bytes field is a cross-check
         * only, never order evidence. An ABORT=snapshot_before arm
         * DOES carry this marker (poison precedes the snapshot);
         * only an ABORT=reset arm lacks it. */
        printf("A0PRIVPOISON mode=%u arm=%s active=%u timing_on=%d block=%d seqidx=%d bytes=%llu reset_ok=1\n",
               hdr->mode, cfg->arm_name, active, timing_on, cfg->block,
               cfg->seqidx, (unsigned long long)poison_bytes);
        fflush(stdout);
    }
#endif
    if (cfg->resid_snap) {
        /* Boundary snapshot BEFORE token 0 (setter combined in for
         * Phase-2): the submitted-token accounting point moves below
         * this packet, so the decode delta stays exactly SEQ_LEN and
         * no stats packet ever lands inside the 16-token replay. */
        const uint32_t set_flags = cfg->farf_on == 0 ? 1u :
                                   cfg->farf_on == 1 ? 2u : 0u;
        rs_before_ok = (pool_query_stats_flags(s, base, &rs_before,
                                               set_flags, NULL) == 0);
        if (!rs_before_ok) {
            /* Fail closed: a failed boundary snapshot discards the
             * session -- no token runs after it in this arm and the
             * resid caller stops the phase (no reset/retry). */
            fails++;
            printf("A0GRAPHARM mode=%u arm=%s active=%u timing_on=%d block=%d seqidx=%d ABORT=snapshot_before submitted=%llu fails=%d\n",
                   hdr->mode, cfg->arm_name, active, timing_on, cfg->block,
                   cfg->seqidx, (unsigned long long)s->submitted, fails);
            return fails;
        }
    }
#if defined(SC2_A0_PRIV_BENCH)
    if (cfg->priv_bench) {
        /* Boundary setter snapshot (mutually exclusive with
         * resid_snap): code 3=OFF / 4=ON applied before the stats
         * fill, readback in the same packet. FARF stays default ON
         * read-only. submitted accounting starts AFTER this packet
         * (submitted_before below), so the delta stays SEQ_LEN. */
        if (cfg->resid_snap) fails++;
        const uint32_t set_flags = cfg->priv_on ? 4u : 3u;
        pv_before_ok = (pool_query_stats_flags(s, base, &pv_before,
                                               set_flags,
                                               &pv_before_status) == 0);
        pv_on_before = pv_before.priv_on;
        pv_off_before64 = pv_before.priv_off;
        pv_bytes_before64 = pv_before.priv_bytes;
        pv_off_before = (uint32_t)pv_before.priv_off;
        (void)pv_off_before;
        pv_farf_before = pv_before.farf_success_on;
        pv_created_before = pv_before.created;
        const int is_cal_shape = (SC2_HOST_NLAYER == 8);
        const uint64_t exp_off =
            is_cal_shape ? (hdr->mode == SC2_MODE_Q40 ? 1200128ull : 2641920ull)
                         : (hdr->mode == SC2_MODE_Q40 ? 571392ull : 2242560ull);
        const uint64_t exp_bytes = is_cal_shape ? 196608ull : 12288ull;
        int geom_ok;
        if (cfg->priv_on)
            geom_ok = (pv_before.priv_off == exp_off &&
                       pv_before.priv_bytes == exp_bytes);
        else
            geom_ok = (pv_before.priv_off == 0 && pv_before.priv_bytes == 0);
        const int intent_ok = ((int)pv_before.priv_on == (cfg->priv_on ? 1 : 0));
        printf("A0PRIVBOUNDARY mode=%u arm=%s active=%u timing_on=%d block=%d seqidx=%d intent_priv_on=%d status=%d priv_on=%u priv_off=%llu priv_bytes=%llu farf_success_on=%u version=%u size=%u ok=%d\n",
               hdr->mode, cfg->arm_name, active, timing_on, cfg->block,
               cfg->seqidx, cfg->priv_on ? 1 : 0, (int)pv_before_status,
               pv_before.priv_on,
               (unsigned long long)pv_before.priv_off,
               (unsigned long long)pv_before.priv_bytes,
               pv_before.farf_success_on, pv_before.version,
               pv_before.size,
               (pv_before_ok && intent_ok && geom_ok &&
                pv_before.farf_success_on == 1 &&
                pv_before.version == SC2_POOL_STATS_VERSION &&
                pv_before.size == (uint32_t)sizeof(struct sc2_pool_stats)) ? 1 : 0);
        fflush(stdout);
        if (!pv_before_ok || !intent_ok || !geom_ok ||
            pv_before.farf_success_on != 1 ||
            pv_before.version != SC2_POOL_STATS_VERSION ||
            pv_before.size != (uint32_t)sizeof(struct sc2_pool_stats)) {
            fails++;
            printf("A0GRAPHARM mode=%u arm=%s active=%u timing_on=%d block=%d seqidx=%d ABORT=snapshot_before submitted=%llu fails=%d\n",
                   hdr->mode, cfg->arm_name, active, timing_on, cfg->block,
                   cfg->seqidx, (unsigned long long)s->submitted, fails);
            return fails;
        }
    }
#endif
    const uint64_t submitted_before = s->submitted;
    const uint64_t hostcopy_before = g_arena_write_bytes_total;
    const uint64_t desc_before = g_desc_table_builds;
    cpu_ref_model_t ref, refaq;
    int have_aq = is_q40;
    int oracle_ok = 1;
    memset(&refaq, 0, sizeof(refaq));
    cmp_stats_t st_fp, st_aq;
    cmp_stats_init(&st_fp); cmp_stats_init(&st_aq);
    int argmax_mm_fp = 0, argmax_mm_aq = 0;
    if (cfg->do_oracle) {
        if (cpu_ref_init(&ref, Wo, 0) || (have_aq && cpu_ref_init(&refaq, Wo, 1))) {
            fprintf(stderr, "sc2: oracle init OOM\n");
            return fails + 1;
        }
    } else {
        memset(&ref, 0, sizeof(ref));
    }
    uint64_t last_tokens_done = tokens_before;
    int mism_total = 0, poison_total = 0, completed = 0;
    for (int pos = 0; pos < SEQ_LEN; pos++) {
        const int token = SEQ_TOKENS[pos];
        if (cfg->do_oracle) {
            cpu_ref_step(&ref, token, pos);
            if (have_aq) cpu_ref_step(&refaq, token, pos);
        }
        struct sc2_req req; struct sc2_rsp rsp; uint64_t rt = 0;
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_SUBMIT_TOKEN;
        req.flags = (timing_on ? SC2_FLAG_A0_TIMING : 0u) |
                    (active ? SC2_GRAPH_POOL_FLAGS(active) : 0u) |
                    (cfg->skip_postatn ? SC2_FLAG_A0_SKIP_POSTATN : 0u) |
                    (cfg->gateup ? SC2_FLAG_A0_GATEUP : 0u) |
                    (cfg->qkvreuse ? SC2_FLAG_A0_QKVREUSE : 0u) |
                    (cfg->vtout ? SC2_FLAG_A0_VTOUT : 0u) |
                    (cfg->defer ? SC2_FLAG_A0_DEFER : 0u);
        req.token = (uint32_t)token; req.pos = (uint32_t)pos;
        const int cold = (active && !g_graph_pool_seen) ? 1 : 0;
        int src = sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, &rt);
        if (active) g_graph_pool_seen = 1;
        if (src != 0) {
            printf("A0GRAPHREPLAY mode=%u arm=%s active=%u pos=%d TRANSPORT_FAIL\n",
                   hdr->mode, cfg->arm_name, active, pos);
            fails++; break;
        }
        last_tokens_done = rsp.tokens_done;
        const int status = (int)rsp.status;
        int mism_stage = 0, mism_logits = 0, poison_left = 0;
        uint32_t slot_off = hdr->logits_off[pos & 1];
        if (status == SC2_ST_OK) {
            if (rsp.logits_off != slot_off) fails++;
            if (timing_on) {
                if (rsp.a0_timing_on != 1 || !a0_identity_ok(&rsp)) fails++;
                if (cfg->cache_counts) {
                    const uint32_t exp_flush =
                        (uint32_t)(12 * NL + 2 - (cfg->skip_postatn ? NL : 0));
                    if (rsp.a0_counts[SC2_A0_CNT_FLUSH_FULL] != exp_flush ||
                        rsp.a0_counts[SC2_A0_CNT_FINAL_FLUSH] != 1u) fails++;
                }
#if defined(SC2_A0_PRIV_BENCH)
                if (cfg->priv_counts) {
                    /* PRIV-R1 exact counts (timing-on only): flush
                     * 8*NL+2 priv / 12*NL+2 stock (+final 1);
                     * PHYSICAL pops (hot+drain binding) 268|76
                     * priv / 456|120 stock for NL8|NL2. 264/72 is
                     * the hot diagnostic / NC-P2 only, never here. */
                    const uint32_t exp_pflush =
                        (uint32_t)((cfg->priv_on ? 8 : 12) * NL + 2);
                    const uint32_t exp_ppops = (NL == 8)
                        ? (cfg->priv_on ? 268u : 456u)
                        : (cfg->priv_on ? 76u : 120u);
                    if (rsp.a0_counts[SC2_A0_CNT_FLUSH_FULL] != exp_pflush ||
                        rsp.a0_counts[SC2_A0_CNT_FINAL_FLUSH] != 1u ||
                        rsp.a0_counts[SC2_A0_CNT_OUTPUT_POPS] != exp_ppops)
                        fails++;
                }
#endif
            } else if (rsp.a0_timing_on != 0) fails++;
            if (!active) {
                if (!rsp_pool_fields_zero(&rsp)) fails++;
            } else {
                if (pool_summary_active(rsp.a0_reserved0) != active ||
                    pool_summary_created(rsp.a0_reserved0) != 8 ||
                    pool_summary_badseg(rsp.a0_reserved0) != 0 ||
                    pool_summary_lockform(rsp.a0_reserved0) != 0) fails++;
                if (rsp.a0_pool_wall_ticks == 0) fails++;
                if (timing_on &&
                    rsp.a0_pool_wall_ticks != rsp.a0_ticks[SC2_A0_GEMV_KERNEL]) fails++;
                if (rsp.a0_pool_reserved2 != expect_gemvs) fails++;
                if (rsp.a0_pool_arrived == 0 ||
                    rsp.a0_pool_arrived > expect_gemvs * active) fails++;
                if (rsp.a0_pool_window_ticks + rsp.a0_pool_sync_ticks !=
                    rsp.a0_pool_wall_ticks) fails++;
                if (active == 1 && rsp.a0_pool_reserved1 != 0) fails++;
                if (!timing_on && rsp.a0_pool_reserved1 != 0) fails++;
            }
            /* stage/logits poison survival (0xABABABAB bit pattern) */
            for (int si = 0; si < cap->nstages; si++) {
                const uint32_t *w = (const uint32_t *)(base + cap->stages[si].off);
                for (uint32_t i = 0; i < cap->stages[si].n; i++)
                    if (w[i] == 0xABABABABul) poison_left++;
            }
            {
                const uint32_t *lw = (const uint32_t *)(base + slot_off);
                for (uint32_t i = 0; i < SC2_VOCAB; i++)
                    if (lw[i] == 0xABABABABul) poison_left++;
            }
            if (poison_left) fails++;
            /* slot argmax (strict >) must equal rsp.argmax every arm */
            {
                const float *logits = (const float *)(base + slot_off);
                int am = 0;
                for (int i = 1; i < (int)SC2_VOCAB; i++)
                    if (logits[i] > logits[am]) am = i;
                if ((int)rsp.argmax != am) fails++;
            }
            if (cfg->do_capture) {
                for (int si = 0; si < cap->nstages; si++)
                    memcpy(cap->stage_data + (size_t)pos * cap->stage_bytes +
                           cap->stages[si].cap_off,
                           base + cap->stages[si].off,
                           (size_t)cap->stages[si].n * 4);
                memcpy(cap->logits + (size_t)pos * SC2_VOCAB,
                       base + slot_off, (size_t)SC2_VOCAB * 4);
            } else {
                for (int si = 0; si < cap->nstages; si++) {
                    const uint8_t *got = base + cap->stages[si].off;
                    const uint8_t *exp = cap->stage_data +
                        (size_t)pos * cap->stage_bytes + cap->stages[si].cap_off;
                    if (memcmp(got, exp, (size_t)cap->stages[si].n * 4) != 0) {
                        const uint32_t *gw = (const uint32_t *)got;
                        const uint32_t *ew = (const uint32_t *)exp;
                        int first = -1;
                        for (uint32_t i = 0; i < cap->stages[si].n; i++) {
                            if (gw[i] != ew[i]) { mism_stage++; if (first < 0) first = (int)i; }
                        }
                        printf("A0GRAPHMISMATCH mode=%u arm=%s active=%u pos=%d stage=%s first_idx=%d got_bits=0x%08x exp_bits=0x%08x\n",
                               hdr->mode, cfg->arm_name, active, pos,
                               cap->stages[si].name, first,
                               first >= 0 ? gw[first] : 0u, first >= 0 ? ew[first] : 0u);
                    }
                }
                {
                    const float *got = (const float *)(base + slot_off);
                    const float *exp = cap->logits + (size_t)pos * SC2_VOCAB;
                    if (memcmp(got, exp, (size_t)SC2_VOCAB * 4) != 0) {
                        int first = -1; uint32_t gb = 0, eb = 0;
                        for (uint32_t i = 0; i < SC2_VOCAB; i++) {
                            uint32_t g2, e2;
                            memcpy(&g2, &got[i], 4); memcpy(&e2, &exp[i], 4);
                            if (g2 != e2) { mism_logits++; if (first < 0) { first = (int)i; gb = g2; eb = e2; } }
                        }
                        printf("A0GRAPHMISMATCH mode=%u arm=%s active=%u pos=%d stage=logits first_idx=%d got_bits=0x%08x exp_bits=0x%08x\n",
                               hdr->mode, cfg->arm_name, active, pos, first, gb, eb);
                    }
                }
                if (mism_stage || mism_logits) fails++;
            }
            if (cfg->do_oracle) {
                cmp_one(&st_fp, "fp32", pos, "emb",
                        (const float *)(base + hdr->stage_emb_off), ref.emb, SC2_D_MODEL);
                if (have_aq) cmp_one(&st_aq, "aq", pos, "emb",
                        (const float *)(base + hdr->stage_emb_off), refaq.emb, SC2_D_MODEL);
                for (int L = 0; L < NL; L++) {
                    const cpu_ref_layer_t *rl = &ref.layer[L];
                    const cpu_ref_layer_t *ra = have_aq ? &refaq.layer[L] : NULL;
                    char lab2[40];
                    struct { const char *name; const float *rf; const float *ra; int n; uint32_t off; } stages[] = {
                        { "attn_norm_out", rl->xn,  ra ? ra->xn : NULL,  SC2_D_MODEL, hdr->xn_off[L] },
                        { "q_postrope",    rl->q,   ra ? ra->q : NULL,   SC2_DQ,      hdr->q_off[L] },
                        { "k_postrope",    rl->k,   ra ? ra->k : NULL,   SC2_DKV,     hdr->k_off[L] },
                        { "v",             rl->v,   ra ? ra->v : NULL,   SC2_DKV,     hdr->v_off[L] },
                        { "attn_out",      rl->attn,ra ? ra->attn : NULL,SC2_DQ,      hdr->attn_off[L] },
                        { "resid1",        rl->x1,  ra ? ra->x1 : NULL,  SC2_D_MODEL, hdr->x1_off[L] },
                        { "ffn_norm_out",  rl->xn2, ra ? ra->xn2 : NULL, SC2_D_MODEL, hdr->xn2_off[L] },
                        { "gate",          rl->gate,ra ? ra->gate : NULL,SC2_FFN_DIM, hdr->gate_off[L] },
                        { "up",            rl->up,  ra ? ra->up : NULL,  SC2_FFN_DIM, hdr->up_off[L] },
                        { "swiglu",        rl->swi, ra ? ra->swi : NULL, SC2_FFN_DIM, hdr->swi_off[L] },
                        { "resid2",        rl->x2,  ra ? ra->x2 : NULL,  SC2_D_MODEL, hdr->x2_off[L] },
                    };
                    for (size_t si = 0; si < sizeof stages / sizeof stages[0]; si++) {
                        snprintf(lab2, sizeof lab2, "L%d.%s", L, stages[si].name);
                        const float *dsp = (const float *)(base + stages[si].off);
                        cmp_one(&st_fp, "fp32", pos, lab2, dsp, stages[si].rf, stages[si].n);
                        if (have_aq) cmp_one(&st_aq, "aq", pos, lab2, dsp, stages[si].ra, stages[si].n);
                    }
                }
                cmp_one(&st_fp, "fp32", pos, "final_norm_out", (const float *)(base + hdr->xfin_off), ref.xfin, SC2_D_MODEL);
                if (have_aq) cmp_one(&st_aq, "aq", pos, "final_norm_out", (const float *)(base + hdr->xfin_off), refaq.xfin, SC2_D_MODEL);
                cmp_one(&st_fp, "fp32", pos, "logits", (const float *)(base + slot_off), ref.logits, SC2_VOCAB);
                if (have_aq) cmp_one(&st_aq, "aq", pos, "logits", (const float *)(base + slot_off), refaq.logits, SC2_VOCAB);
                if (rsp.argmax != (uint32_t)ref.argmax) argmax_mm_fp++;
                if (have_aq && rsp.argmax != (uint32_t)refaq.argmax) argmax_mm_aq++;
            }
            if (pos == SEQ_LEN - 1) completed = 1;
        } else {
            fails++;
#if defined(SC2_A0_PRIV_BENCH)
            if (cfg->priv_bench)
                printf("A0PRIVDRAINFAIL mode=%u arm=%s active=%u pos=%d status=%d aux=%u timing_on=%d cnt_flush=%u cnt_final=%u cnt_pops=%u tokens_done=%llu\n",
                       hdr->mode, cfg->arm_name, active, pos, status,
                       rsp.aux, timing_on,
                       rsp.a0_counts[SC2_A0_CNT_FLUSH_FULL],
                       rsp.a0_counts[SC2_A0_CNT_FINAL_FLUSH],
                       rsp.a0_counts[SC2_A0_CNT_OUTPUT_POPS],
                       (unsigned long long)rsp.tokens_done);
#endif
        }
        mism_total += mism_stage + mism_logits;
        poison_total += poison_left;
        {
            const int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
            printf("A0GRAPHREPLAY mode=%u arm=%s active=%u target_active=%d block=%d seqidx=%d pos=%d token=%d status=%d aux=%u timing_on=%d cold=%d host_ns=%llu rt_us=%.3f legacy=%llu legacy_v2=%llu gemv_kernel=%llu gemv_outsync=%llu flush_full=%llu prep_fold=%llu prep_stage=%llu attn=%llu kv_append=%llu act_dma=%llu final_flush=%llu residual=%llu sub_inner=%llu pool_wall=%llu pool_sum=%llu pool_window=%llu pool_sync=%llu pool_max=%u pool_arrived=%u pairs=%u gemv_count=%u summary=0x%x identity_ok=%d argmax=%u mism_stage=%d mism_logits=%d poison_left=%d cnt_flush=%u cnt_flush_targeted=%u cnt_final=%u cnt_gemv=%u cnt_strips=%u cnt_pops=%u cnt_folds=%u cnt_prepstage=%u cnt_attn=%u cnt_attn_dma_pops=%u cnt_kvapp=%u cnt_inner_waits=%u gateup=%d qkvreuse=%d vtout=%d defer=%d\n",
                   hdr->mode, cfg->arm_name, active, cfg->target_active,
                   cfg->block, cfg->seqidx, pos, token, status, rsp.aux,
                   timing_on, cold, (unsigned long long)rt, rt / 1000.0,
                   (unsigned long long)rsp.dsp_ticks,
                   (unsigned long long)rsp.dsp_ticks_v2,
                   (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_KERNEL],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_GEMV_OUTSYNC],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_FLUSH_FULL],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_PREP_FOLD],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_PREP_STAGE],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_ATTN],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_KV_APPEND],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_ACT_DMA],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_FINAL_FLUSH],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_RESIDUAL],
                   (unsigned long long)rsp.a0_ticks[SC2_A0_SUB_GEMV_INNER_DMA],
                   (unsigned long long)rsp.a0_pool_wall_ticks,
                   (unsigned long long)rsp.a0_pool_worker_sum_ticks,
                   (unsigned long long)rsp.a0_pool_window_ticks,
                   (unsigned long long)rsp.a0_pool_sync_ticks,
                   rsp.a0_pool_worker_max_ticks, rsp.a0_pool_arrived,
                   rsp.a0_pool_reserved1, rsp.a0_pool_reserved2,
                   rsp.a0_reserved0, ident, rsp.argmax, mism_stage,
                   mism_logits, poison_left,
                   rsp.a0_counts[SC2_A0_CNT_FLUSH_FULL],
                   rsp.a0_counts[SC2_A0_CNT_FLUSH_TARGETED],
                   rsp.a0_counts[SC2_A0_CNT_FINAL_FLUSH],
                   rsp.a0_counts[SC2_A0_CNT_GEMV_CALLS],
                   rsp.a0_counts[SC2_A0_CNT_STRIPS],
                   rsp.a0_counts[SC2_A0_CNT_OUTPUT_POPS],
                   rsp.a0_counts[SC2_A0_CNT_FOLDS],
                   rsp.a0_counts[SC2_A0_CNT_PREP_STAGE],
                   rsp.a0_counts[SC2_A0_CNT_ATTN_CALLS],
                   rsp.a0_counts[SC2_A0_CNT_ATTN_DMA_POPS],
                   rsp.a0_counts[SC2_A0_CNT_KV_APPEND_CALLS],
                   rsp.a0_counts[SC2_A0_CNT_INNER_DMA_WAITS],
                   cfg->gateup, cfg->qkvreuse, cfg->vtout, cfg->defer);
        }
        if (status != SC2_ST_OK) break;
    }
    if (cfg->do_oracle) {
        int ofails = 0;
        const int exploratory = (NL == 3);
        if (!is_q40) {
            if (st_fp.worst_cos < 0.9999 || st_fp.miss9999 != 0) ofails++;
        } else {
            if (!exploratory && (st_fp.worst_cos < 0.999 || st_fp.below999 != 0)) ofails++;
            if (st_aq.worst_cos < 0.999 || st_aq.below999 != 0) ofails++;
        }
        if (argmax_mm_fp && !exploratory) ofails++;
        printf("A0GRAPH_ORACLE mode=%u fp[worst_cos=%.8f worst_stage=%s miss9999=%d below999=%d stages=%d argmax_mismatch=%d] aq[worst_cos=%.8f worst_stage=%s miss9999=%d below999=%d stages=%d argmax_mismatch=%d applicable=%d] oracle_fails=%d\n",
               hdr->mode, st_fp.worst_cos, st_fp.worst_name, st_fp.miss9999,
               st_fp.below999, st_fp.nstages, argmax_mm_fp, st_aq.worst_cos,
               st_aq.worst_name, st_aq.miss9999, st_aq.below999, st_aq.nstages,
               argmax_mm_aq, have_aq, ofails);
        fails += ofails;
        (void)oracle_ok;
        cpu_ref_free(&ref);
        if (have_aq) cpu_ref_free(&refaq);
    }
    if (completed)
        fails += graph_kv_audit(base, hdr, cap, cfg->do_capture,
                                cfg->arm_name, active);
    {
        const uint64_t submitted_delta = s->submitted - submitted_before;
        const uint64_t tokens_delta = last_tokens_done - tokens_before;
        const uint64_t hostcopy_delta = g_arena_write_bytes_total - hostcopy_before;
        if (completed && submitted_delta != (uint64_t)SEQ_LEN) fails++;
        if (completed && tokens_delta != (uint64_t)SEQ_LEN) fails++;
        if (hostcopy_delta != 0) fails++;
        if (g_desc_table_builds != desc_before) fails++;
        uint64_t db[5] = {0, 0, 0, 0, 0};
        /* A0-attribution arm deltas (stats v3, same snapshot pair):
         * [0..6] pooled-only (seginner min/max/sum, straggler,
         * segkernel window, sync head/tail), [7..8] fold sub1
         * ticks/count. Gate (corrected vs the research draft, which
         * wrongly required fold deltas to vanish on seq): timing-off
         * ALL == 0; timing-on seq: first 7 == 0 AND fold fields
         * >0 with cnt == tokens*(5*NL+1); timing-on pooled: first 7
         * >0 EXCEPT straggler (may be 0) AND fold fields >0/exact.
         * A0-prep (stats v4): [9..10] fold amax ticks/count appended;
         * timing-off == 0, timing-on cnt == sub1 cnt and ticks <=
         * sub1 ticks (host resid gate; sub1 definition unchanged). */
        /* A0-vtresid (stats v5): d9[11..20] vt pricing appended
         * (drain fence/init, cons fence, swiglu, off ticks+cnt pairs);
         * timing-off == 0 any mode/active; timing-on SEQ exact cnt
         * formulas per SEQ_LEN-token arm (drain/init/off VT-only,
         * cons/swiglu both arms, NL = SC2_HOST_NLAYER); timing-on
         * pooled carries only the timing-off-zero gate (pooled is
         * not priced by this run). Ticks never gated >0 (cnt is the
         * structural gate, fold_amax precedent). */
        uint64_t d9[21] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        int db_underflow = 0;
        int d9_underflow = 0;
        if (cfg->resid_snap) {
            /* Boundary snapshot AFTER token 15; arm deltas above were
             * captured first, so this packet cannot inflate them. */
            rs_after_ok = (pool_query_stats_flags(s, base, &rs_after,
                                                  0u, NULL) == 0);
            if (!rs_after_ok) fails++;
            if (rs_before_ok && rs_after_ok) {
                const int exp_before = cfg->farf_on >= 0 ? cfg->farf_on :
                                       cfg->resid_phase == 1 ? 1 :
                                       (int)rs_before.farf_success_on;
                const int exp_after = cfg->farf_on >= 0 ? cfg->farf_on :
                                      exp_before;
                if ((int)rs_before.farf_success_on != exp_before) fails++;
                if ((int)rs_after.farf_success_on != exp_after) fails++;
                if (rs_after.lock_errors != rs_before.lock_errors) fails++;
                if (rs_after.fault != 0 || rs_after.last_timed_out != 0) fails++;
                if (rs_after.created != 8) fails++;
                for (int bi = 0; bi < 5; bi++) {
                    if (rs_after.resid_b[bi] >= rs_before.resid_b[bi])
                        db[bi] = rs_after.resid_b[bi] - rs_before.resid_b[bi];
                    else db_underflow = 1;
                }
                if (db_underflow) fails++;
                const uint64_t dsum = db[0] + db[1] + db[2] + db[3] + db[4];
                if (!timing_on && dsum != 0) fails++; /* gating: off = 0 */
                if (timing_on && !active && dsum != 0) fails++;
                if (timing_on && active && dsum == 0) fails++;
                {
                    const uint64_t ab[21] = {
                        rs_before.seginner_min_sum, rs_before.seginner_max_sum,
                        rs_before.seginner_sum, rs_before.seginner_straggler_cnt,
                        rs_before.segkernel_window_sum, rs_before.sync_head_sum,
                        rs_before.sync_tail_sum, rs_before.fold_sub1_ticks,
                        rs_before.fold_sub1_cnt, rs_before.fold_amax_ticks,
                        rs_before.fold_amax_cnt, rs_before.vt_drain_fence_ticks,
                        rs_before.vt_drain_fence_cnt, rs_before.vt_drain_init_ticks,
                        rs_before.vt_drain_init_cnt, rs_before.vt_cons_fence_ticks,
                        rs_before.vt_cons_fence_cnt, rs_before.vt_swiglu_ticks,
                        rs_before.vt_swiglu_cnt, rs_before.vt_off_ticks,
                        rs_before.vt_off_cnt };
                    const uint64_t aa[21] = {
                        rs_after.seginner_min_sum, rs_after.seginner_max_sum,
                        rs_after.seginner_sum, rs_after.seginner_straggler_cnt,
                        rs_after.segkernel_window_sum, rs_after.sync_head_sum,
                        rs_after.sync_tail_sum, rs_after.fold_sub1_ticks,
                        rs_after.fold_sub1_cnt, rs_after.fold_amax_ticks,
                        rs_after.fold_amax_cnt, rs_after.vt_drain_fence_ticks,
                        rs_after.vt_drain_fence_cnt, rs_after.vt_drain_init_ticks,
                        rs_after.vt_drain_init_cnt, rs_after.vt_cons_fence_ticks,
                        rs_after.vt_cons_fence_cnt, rs_after.vt_swiglu_ticks,
                        rs_after.vt_swiglu_cnt, rs_after.vt_off_ticks,
                        rs_after.vt_off_cnt };
                    for (int di = 0; di < 21; di++) {
                        if (aa[di] >= ab[di]) d9[di] = aa[di] - ab[di];
                        else d9_underflow = 1;
                    }
                    if (d9_underflow) fails++;
                    /* Gateup-opt arms execute NL fewer folds/token
                     * (the UP fold is served from gate's staged act);
                     * QKV-reuse-opt arms execute 2*NL fewer (K/V folds
                     * served from Q's staged act): stock 5*NL+1/token,
                     * gateup-only 4*NL+1, qkvreuse-only 3*NL+1, both
                     * 2*NL+1. cnt_folds and fold_sub1_cnt both count
                     * executed kind-0 folds only. */
                    const uint64_t exp_folds =
                        (uint64_t)SEQ_LEN * (uint64_t)(5 * SC2_HOST_NLAYER + 1 -
                        (cfg->gateup ? SC2_HOST_NLAYER : 0) -
                        (cfg->qkvreuse ? 2 * SC2_HOST_NLAYER : 0));
                    if (!timing_on) {
                        for (int di = 0; di < 21; di++)
                            if (d9[di] != 0) fails++;
                    } else if (!active) {
                        for (int di = 0; di < 7; di++)
                            if (d9[di] != 0) fails++;
                        if (d9[7] == 0 || d9[8] == 0) fails++;
                        if (completed && d9[8] != exp_folds) fails++;
                        /* A0-prep resid gate: amax cnt == sub1 cnt,
                         * amax ticks <= sub1 ticks (ticks may be
                         * reported 0 only if cnt also matched; cnt
                         * equality is the hard structural gate). */
                        if (d9[10] != d9[8]) fails++;
                        if (d9[9] > d9[7]) fails++;
                        /* A0-vtresid seq cnt gate (stats v5): exact
                         * per-arm counts -- drain fence/init NL/token
                         * VT only (stock 0), cons fence + swiglu
                         * NL/token BOTH arms (stock cons interval is
                         * the dummy baseline), off (3*NL+1)/token VT
                         * only (2 defense + 1 consumer per layer +
                         * 1 SUBMIT geometry per token). Ticks never
                         * gated >0. Only on completed arms (fold
                         * precedent: incomplete arms have no exact
                         * token count to price). */
                        if (completed) {
                            const uint64_t vt_nl_tok =
                                (uint64_t)SEQ_LEN * (uint64_t)SC2_HOST_NLAYER;
                            const uint64_t exp_drain =
                                cfg->vtout ? vt_nl_tok : 0u;
                            const uint64_t exp_off =
                                cfg->vtout ? (uint64_t)SEQ_LEN *
                                    (uint64_t)(3 * SC2_HOST_NLAYER + 1) : 0u;
                            if (d9[12] != exp_drain) fails++;
                            if (d9[14] != exp_drain) fails++;
                            if (d9[16] != vt_nl_tok) fails++;
                            if (d9[18] != vt_nl_tok) fails++;
                            if (d9[20] != exp_off) fails++;
                        }
                    } else {
                        for (int di = 0; di < 7; di++) {
                            if (di == 3) continue; /* straggler may be 0 */
                            if (d9[di] == 0) fails++;
                        }
                        if (d9[7] == 0 || d9[8] == 0) fails++;
                        if (completed && d9[8] != exp_folds) fails++;
                        if (d9[10] != d9[8]) fails++;
                        if (d9[9] > d9[7]) fails++;
                        /* A0-vtresid: pooled timing-on arms carry NO
                         * vt_* cnt gate in this run (pooled excluded;
                         * only the timing-off-zero gate above applies
                         * to pooled arms). */
                    }
                }
            }
        }
#if defined(SC2_A0_PRIV_BENCH)
        if (cfg->priv_bench) {
            /* After-snapshot (read-only flags=0): deltas vs the
             * boundary snapshot taken before token 0. Gate: ON arm
             * timing-on drain_pops=64 fence_cnt=16 init_cnt=16
             * vt_off_cnt=16 (per 16-token arm); timing-off all 0;
             * stock arms all 0 in drain fields + vt_off. priv_on
             * intent, FARF=1, lock delta 0, fault 0, created
             * unchanged (seq-only: NO pooled created==8 gate). */
            pv_after_ok = (pool_query_stats_flags(s, base, &pv_after,
                                                  0u, &pv_after_status) == 0);
            pv_on_after = pv_after.priv_on;
            pv_off_after64 = pv_after.priv_off;
            pv_bytes_after64 = pv_after.priv_bytes;
            (void)pv_off_after64; (void)pv_bytes_after64;
            pv_farf_after = pv_after.farf_success_on;
            pv_created_after = pv_after.created;
            pv_lock_delta = (int)pv_after.lock_errors -
                            (int)pv_before.lock_errors;
            pv_fault_after = pv_after.fault;
            if (!pv_after_ok) fails++;
            {
                /* After-snapshot geometry (latched state persists
                 * across the arm): shape/mode exact table from the
                 * table fixed in advance: ON synth2-628 571392,
                 * synth2-702 2242560, cal-628 1200128, cal-702
                 * 2641920; bytes synth2 12288 / cal 196608; OFF
                 * 0 / 0. Mismatch increments fails. */
                const int is_cal_shape = (SC2_HOST_NLAYER == 8);
                const uint64_t exp_off =
                    is_cal_shape
                        ? (hdr->mode == SC2_MODE_Q40 ? 1200128ull : 2641920ull)
                        : (hdr->mode == SC2_MODE_Q40 ? 571392ull : 2242560ull);
                const uint64_t exp_bytes = is_cal_shape ? 196608ull : 12288ull;
                if (pv_after_ok) {
                    if (cfg->priv_on)
                        pv_geom_after_ok = (pv_after.priv_off == exp_off &&
                                            pv_after.priv_bytes == exp_bytes);
                    else
                        pv_geom_after_ok = (pv_after.priv_off == 0 &&
                                            pv_after.priv_bytes == 0);
                    if (!pv_geom_after_ok) fails++;
                }
            }
            if (pv_before_ok && pv_after_ok) {
                pv_drain_ticks = pv_after.priv_drain_ticks - pv_before.priv_drain_ticks;
                pv_drain_pops = pv_after.priv_drain_pops - pv_before.priv_drain_pops;
                pv_fence_ticks = pv_after.priv_drain_fence_ticks - pv_before.priv_drain_fence_ticks;
                pv_fence_cnt = pv_after.priv_drain_fence_cnt - pv_before.priv_drain_fence_cnt;
                pv_init_ticks = pv_after.priv_drain_init_ticks - pv_before.priv_drain_init_ticks;
                pv_init_cnt = pv_after.priv_drain_init_cnt - pv_before.priv_drain_init_cnt;
                pv_vtoff_cnt = pv_after.vt_off_cnt - pv_before.vt_off_cnt;
                if (pv_after.priv_drain_ticks < pv_before.priv_drain_ticks ||
                    pv_after.priv_drain_pops < pv_before.priv_drain_pops ||
                    pv_after.priv_drain_fence_cnt < pv_before.priv_drain_fence_cnt ||
                    pv_after.priv_drain_init_cnt < pv_before.priv_drain_init_cnt ||
                    pv_after.vt_off_cnt < pv_before.vt_off_cnt) fails++;
                if ((int)pv_after.priv_on != (cfg->priv_on ? 1 : 0)) fails++;
                if (pv_before.farf_success_on != 1 || pv_after.farf_success_on != 1) fails++;
                if (pv_lock_delta != 0) fails++;
                if (pv_after.fault != 0 || pv_after.last_timed_out != 0) fails++;
                if (pv_after.created != pv_before.created) fails++;
                if (!timing_on) {
                    if (pv_drain_pops != 0 || pv_fence_cnt != 0 ||
                        pv_init_cnt != 0 || pv_vtoff_cnt != 0 ||
                        pv_drain_ticks != 0) fails++;
                } else if (cfg->priv_on) {
                    if (completed && (pv_drain_pops != 64 ||
                        pv_fence_cnt != 16 || pv_init_cnt != 16 ||
                        pv_vtoff_cnt != 16)) fails++;
                } else {
                    if (pv_drain_pops != 0 || pv_fence_cnt != 0 ||
                        pv_init_cnt != 0 || pv_vtoff_cnt != 0) fails++;
                }
            }
        }
#endif
        printf("A0GRAPHARM mode=%u arm=%s active=%u target_active=%d timing_on=%d block=%d seqidx=%d pos_completed=%d submitted_delta=%llu tokens_delta=%llu hostcopy_delta=%llu desc_builds=%llu setup_poison_bytes=%llu mism_total=%d poison_total=%d gateup=%d qkvreuse=%d vtout=%d defer=%d fails_arm=%d\n",
               hdr->mode, cfg->arm_name, active, cfg->target_active,
               timing_on, cfg->block, cfg->seqidx, completed ? SEQ_LEN : -1,
               (unsigned long long)submitted_delta,
               (unsigned long long)tokens_delta,
               (unsigned long long)hostcopy_delta,
               (unsigned long long)g_desc_table_builds,
               (unsigned long long)poison_bytes, mism_total, poison_total,
               cfg->gateup, cfg->qkvreuse, cfg->vtout, cfg->defer, fails);
#if defined(SC2_A0_PRIV_BENCH)
        if (cfg->priv_bench) {
            printf("A0PRIVARM mode=%u arm=%s active=%u timing_on=%d block=%d seqidx=%d priv_intent=%d priv_before=%u priv_after=%u priv_off=%llu priv_bytes=%llu priv_off_after=%llu priv_bytes_after=%llu geom_after_ok=%d farf_before=%u farf_after=%u created_before=%u created_after=%u lock_delta=%d fault_after=%u drain_ticks=%llu drain_pops=%llu drain_fence_ticks=%llu drain_fence_cnt=%llu drain_init_ticks=%llu drain_init_cnt=%llu vt_off_cnt=%llu snap_before_ok=%d snap_after_ok=%d snap_after_status=%d bitmap_bad_after_reset=%d submitted_delta=%llu tokens_delta=%llu fails_arm=%d\n",
                   hdr->mode, cfg->arm_name, active, timing_on, cfg->block,
                   cfg->seqidx, cfg->priv_on ? 1 : 0, pv_on_before,
                   pv_on_after, (unsigned long long)pv_off_before64,
                   (unsigned long long)pv_bytes_before64,
                   (unsigned long long)pv_off_after64,
                   (unsigned long long)pv_bytes_after64, pv_geom_after_ok,
                   pv_farf_before,
                   pv_farf_after, pv_created_before, pv_created_after,
                   pv_lock_delta, pv_fault_after,
                   (unsigned long long)pv_drain_ticks,
                   (unsigned long long)pv_drain_pops,
                   (unsigned long long)pv_fence_ticks,
                   (unsigned long long)pv_fence_cnt,
                   (unsigned long long)pv_init_ticks,
                   (unsigned long long)pv_init_cnt,
                   (unsigned long long)pv_vtoff_cnt, pv_before_ok,
                   pv_after_ok, (int)pv_after_status, bitmap_bad_reset,
                   (unsigned long long)submitted_delta,
                   (unsigned long long)tokens_delta, fails);
            fflush(stdout);
        }
#endif
        if (cfg->resid_snap) {
            printf("A0RESIDARM mode=%u arm=%s active=%u target_active=%d timing_on=%d block=%d seqidx=%d phase=%d farf_set=%d snap_before_ok=%d snap_after_ok=%d bitmap_bad_after_reset=%d farf_before=%u farf_after=%u lock_before=%u lock_after=%u lock_delta=%d fault_after=%u timedout_after=%u created_before=%u created_after=%u b1=%llu b2=%llu b3=%llu b4=%llu b5=%llu sum_b=%llu underflow=%d submitted_delta=%llu tokens_delta=%llu seginner_min_sum=%llu seginner_max_sum=%llu seginner_sum=%llu seginner_straggler_cnt=%llu segkernel_window_sum=%llu sync_head_sum=%llu sync_tail_sum=%llu fold_sub1_ticks=%llu fold_sub1_cnt=%llu gateup=%d qkvreuse=%d vtout=%d defer=%d fails_arm=%d fold_amax_ticks=%llu fold_amax_cnt=%llu vt_drain_fence_ticks=%llu vt_drain_fence_cnt=%llu vt_drain_init_ticks=%llu vt_drain_init_cnt=%llu vt_cons_fence_ticks=%llu vt_cons_fence_cnt=%llu vt_swiglu_ticks=%llu vt_swiglu_cnt=%llu vt_off_ticks=%llu vt_off_cnt=%llu\n",
                   hdr->mode, cfg->arm_name, active, cfg->target_active,
                   timing_on, cfg->block, cfg->seqidx, cfg->resid_phase,
                   cfg->farf_on, rs_before_ok, rs_after_ok, bitmap_bad_reset,
                   rs_before.farf_success_on, rs_after.farf_success_on,
                   rs_before.lock_errors, rs_after.lock_errors,
                   (int)rs_after.lock_errors - (int)rs_before.lock_errors,
                   rs_after.fault, rs_after.last_timed_out,
                   rs_before.created, rs_after.created,
                   (unsigned long long)db[0], (unsigned long long)db[1],
                   (unsigned long long)db[2], (unsigned long long)db[3],
                   (unsigned long long)db[4],
                   (unsigned long long)(db[0] + db[1] + db[2] + db[3] + db[4]),
                   (db_underflow || d9_underflow) ? 1 : 0,
                   (unsigned long long)submitted_delta,
                   (unsigned long long)tokens_delta,
                   (unsigned long long)d9[0], (unsigned long long)d9[1],
                   (unsigned long long)d9[2], (unsigned long long)d9[3],
                   (unsigned long long)d9[4], (unsigned long long)d9[5],
                   (unsigned long long)d9[6], (unsigned long long)d9[7],
                   (unsigned long long)d9[8], cfg->gateup, cfg->qkvreuse, cfg->vtout, cfg->defer, fails,
                   (unsigned long long)d9[9], (unsigned long long)d9[10],
                   (unsigned long long)d9[11], (unsigned long long)d9[12],
                   (unsigned long long)d9[13], (unsigned long long)d9[14],
                   (unsigned long long)d9[15], (unsigned long long)d9[16],
                   (unsigned long long)d9[17], (unsigned long long)d9[18],
                   (unsigned long long)d9[19], (unsigned long long)d9[20]);
        }
    }
    return fails;
}
/* One pooled RAW warm-up packet in the session (creates all 8 workers;
 * counted setup, before every snapshot). */
static int graph_warmup_raw(struct session *s, uint8_t *base,
                            const struct sc2_arena_header *hdr)
{
    struct pool_case pc;
    if (pool_stage_case(base, hdr, 0, &pc) != 0) { pool_free_case(&pc); return 1; }
    memset(base + hdr->raw_out_off, 0xAB, (size_t)pc.R * 4);
    hc_note_arena_write((uint64_t)pc.R * 4);
    struct sc2_rsp rsp; uint64_t rt = 0;
    int src = run_raw_pool(s, hdr->mode, pc.R, pc.K, 1, 0, 1, &rsp, &rt);
    int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
    int fails = 0;
    printf("A0GRAPHWARMUP mode=%u status=%d aux=%u pool_wall=%llu summary=0x%x created=%u active=%u identity_ok=%d rt_us=%.3f\n",
           hdr->mode, (int)rsp.status, rsp.aux,
           (unsigned long long)rsp.a0_pool_wall_ticks, rsp.a0_reserved0,
           pool_summary_created(rsp.a0_reserved0),
           pool_summary_active(rsp.a0_reserved0), ident, rt / 1000.0);
    if (src != 0 || rsp.status != SC2_ST_OK || !ident ||
        pool_summary_created(rsp.a0_reserved0) != 8 ||
        pool_summary_active(rsp.a0_reserved0) != 1) fails++;
    pool_free_case(&pc);
    return fails;
}
static int graph_lock_stats(struct session *s, uint8_t *base,
                            const char *when, uint32_t *lock_errors_out)
{
    struct sc2_pool_stats st;
    memset(&st, 0, sizeof(st));
    int fails = 0;
    if (pool_query_stats(s, base, &st) != 0) {
        printf("A0GRAPHLOCKSTATS when=%s query=FAIL\n", when);
        return 1;
    }
    printf("A0GRAPHLOCKSTATS when=%s mode=%u created=%u lock_errors=%u fault=%u last_timed_out=%u farf_on=%u resid_b_sum=%llu\n",
           when, s->mode, st.created, st.lock_errors, st.fault, st.last_timed_out,
           st.farf_success_on,
           (unsigned long long)(st.resid_b[0] + st.resid_b[1] + st.resid_b[2] +
                                st.resid_b[3] + st.resid_b[4]));
    if (st.lock_errors != 0 || st.fault != 0 || st.created != 8) fails++;
    if (lock_errors_out) *lock_errors_out = st.lock_errors;
    return fails;
}
/* G0 guard probes (debug packets, after the replays): encoding refusals
 * must be MODE_GUARD and must not compute a token. */
static int graph_guard_probes(struct session *s, uint8_t *base,
                              const struct sc2_arena_header *hdr)
{
    int fails = 0;
    /* Phase-2A/O1/VT/DEFER: bit12 (gateup), bit13 (qkvreuse), bit14
     * (vtout) and bit15 (defer) alone are now valid selectors, so
     * the old "submit_bit12/13/14/15 must refuse" probes are
     * replaced by bit16 (submit_bit16 below: the request's flags
     * word is uint32_t end to end; the loop asserts bit16 is present
     * in the constructed req pre-send, so the refusal cannot be
     * vacuous from a truncated flags word) and the invalid
     * combinations (transport/selftrig/skip-postattn/probe-bit/
     * pooled, gateup/qkvreuse/VT/DEFER crosses, plus both-bits x
     * transport), all of which must refuse MODE_GUARD with no token
     * computed (tokens_done pinned to the first probe's reference). */
    struct { const char *kind; uint32_t op, flags; int32_t expect; } probes[29] = {
        { "reset_flags1", SC2_OP_GRAPH_RESET, 1u, SC2_ST_MODE_GUARD },
        { "submit_probe_bit", SC2_OP_SUBMIT_TOKEN,
          SC2_GRAPH_POOL_FLAGS(1) | (1u << SC2_A0_POOL_PROBE_SHIFT), SC2_ST_MODE_GUARD },
        { "submit_pooled_transport", SC2_OP_SUBMIT_TOKEN,
          SC2_GRAPH_POOL_FLAGS(1) | SC2_FLAG_TRANSPORT_ONLY, SC2_ST_MODE_GUARD },
        { "submit_pooled_selftrig", SC2_OP_SUBMIT_TOKEN,
          SC2_GRAPH_POOL_FLAGS(1) | SC2_FLAG_TRIG_SELFTRIG, SC2_ST_MODE_GUARD },
        { "submit_code4", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_POOLED | (4u << SC2_A0_POOL_ACTIVE_SHIFT), SC2_ST_MODE_GUARD },
        { "submit_bit16", SC2_OP_SUBMIT_TOKEN, ((uint32_t)1u << 16), SC2_ST_MODE_GUARD },
        { "submit_gateup_transport", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_GATEUP | SC2_FLAG_TRANSPORT_ONLY, SC2_ST_MODE_GUARD },
        { "submit_gateup_selftrig", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_GATEUP | SC2_FLAG_TRIG_SELFTRIG, SC2_ST_MODE_GUARD },
        { "submit_gateup_skip_postattn", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_GATEUP | SC2_FLAG_A0_SKIP_POSTATN, SC2_ST_MODE_GUARD },
        { "submit_gateup_probe_bit", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_GATEUP | SC2_GRAPH_POOL_FLAGS(1) |
          (1u << SC2_A0_POOL_PROBE_SHIFT), SC2_ST_MODE_GUARD },
        { "submit_qkvreuse_transport", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_QKVREUSE | SC2_FLAG_TRANSPORT_ONLY, SC2_ST_MODE_GUARD },
        { "submit_qkvreuse_selftrig", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_QKVREUSE | SC2_FLAG_TRIG_SELFTRIG, SC2_ST_MODE_GUARD },
        { "submit_qkvreuse_skip_postattn", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_QKVREUSE | SC2_FLAG_A0_SKIP_POSTATN, SC2_ST_MODE_GUARD },
        { "submit_qkvreuse_probe_bit", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_QKVREUSE | SC2_GRAPH_POOL_FLAGS(1) |
          (1u << SC2_A0_POOL_PROBE_SHIFT), SC2_ST_MODE_GUARD },
        { "submit_both_transport", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_GATEUP | SC2_FLAG_A0_QKVREUSE |
          SC2_FLAG_TRANSPORT_ONLY, SC2_ST_MODE_GUARD },
        { "submit_vtout_transport", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_VTOUT | SC2_FLAG_TRANSPORT_ONLY, SC2_ST_MODE_GUARD },
        { "submit_vtout_selftrig", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_VTOUT | SC2_FLAG_TRIG_SELFTRIG, SC2_ST_MODE_GUARD },
        { "submit_vtout_skip_postattn", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_VTOUT | SC2_FLAG_A0_SKIP_POSTATN, SC2_ST_MODE_GUARD },
        { "submit_vtout_gateup", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_VTOUT | SC2_FLAG_A0_GATEUP, SC2_ST_MODE_GUARD },
        { "submit_vtout_qkvreuse", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_VTOUT | SC2_FLAG_A0_QKVREUSE, SC2_ST_MODE_GUARD },
        { "submit_vtout_probe_bit", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_VTOUT | SC2_GRAPH_POOL_FLAGS(1) |
          (1u << SC2_A0_POOL_PROBE_SHIFT), SC2_ST_MODE_GUARD },
        { "submit_defer_transport", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_DEFER | SC2_FLAG_TRANSPORT_ONLY, SC2_ST_MODE_GUARD },
        { "submit_defer_selftrig", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_DEFER | SC2_FLAG_TRIG_SELFTRIG, SC2_ST_MODE_GUARD },
        { "submit_defer_skip_postattn", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_DEFER | SC2_FLAG_A0_SKIP_POSTATN, SC2_ST_MODE_GUARD },
        { "submit_defer_gateup", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_DEFER | SC2_FLAG_A0_GATEUP, SC2_ST_MODE_GUARD },
        { "submit_defer_qkvreuse", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_DEFER | SC2_FLAG_A0_QKVREUSE, SC2_ST_MODE_GUARD },
        { "submit_defer_vtout", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_DEFER | SC2_FLAG_A0_VTOUT, SC2_ST_MODE_GUARD },
        { "submit_defer_probe_bit", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_DEFER | SC2_GRAPH_POOL_FLAGS(1) |
          (1u << SC2_A0_POOL_PROBE_SHIFT), SC2_ST_MODE_GUARD },
        { "submit_defer_pooled", SC2_OP_SUBMIT_TOKEN,
          SC2_FLAG_A0_DEFER | SC2_GRAPH_POOL_FLAGS(1), SC2_ST_MODE_GUARD },
    };
    uint64_t tok_ref = UINT64_MAX;
    for (int i = 0; i < (int)(sizeof(probes) / sizeof(probes[0])); i++) {
        struct sc2_req req; struct sc2_rsp rsp; uint64_t rt = 0;
        memset(&req, 0, sizeof(req));
        req.op = probes[i].op; req.flags = probes[i].flags;
        req.token = 11; req.pos = 0;
        /* Anti-truncation self-check (bit16 probe above all): the
         * uint32_t flags word must carry every intended probe bit
         * into the packet -- a vacuous refusal (bit lost before
         * send) fails the probe here, before any packet is sent. */
        const int intended_bit16 = (probes[i].flags >> 16) & 1u;
        const int sent_bit16 = (req.flags >> 16) & 1u;
        int src = sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, &rt);
        if (tok_ref == UINT64_MAX) tok_ref = rsp.tokens_done;
        int ok = (src == 0 && rsp.status == probes[i].expect &&
                  rsp.tokens_done == tok_ref &&
                  sent_bit16 == intended_bit16);
        printf("A0GRAPHGUARD kind=%s flags=0x%x bit16_sent=%d status=%d expect=%d tokens_done=%llu ref=%llu ok=%d\n",
               probes[i].kind, req.flags, sent_bit16,
               (int)rsp.status, (int)probes[i].expect,
               (unsigned long long)rsp.tokens_done,
               (unsigned long long)tok_ref, ok);
        if (!ok) fails++;
    }
    /* session still alive + bitmap untouched by the refused reset */
    {
        struct sc2_req req; struct sc2_rsp rsp;
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_SUBMIT_TOKEN; req.flags = SC2_FLAG_TRANSPORT_ONLY;
        req.token = 11; req.pos = 0;
        int src = sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, NULL);
        int ok = (src == 0 && rsp.status == SC2_ST_OK &&
                  rsp.tokens_done == tok_ref && rsp.argmax == 0xFFFFFFFFu);
        printf("A0GRAPHGUARD kind=transport_alive status=%d tokens_done=%llu ok=%d\n",
               (int)rsp.status, (unsigned long long)rsp.tokens_done, ok);
        if (!ok) fails++;
        const struct sc2_kv_block *tab =
            (const struct sc2_kv_block *)(base + hdr->kv_table_off);
        int bitmap_bad = 0;
        for (uint32_t bi = 0; bi < hdr->n_kv_blocks; bi++) {
            uint32_t lo = tab[bi].pos_lo, expect = 0;
            for (uint32_t t = 0; t < SC2_KV_BLOCK_TOKENS; t++)
                if (lo + t < (uint32_t)SEQ_LEN) expect |= (1u << t);
            if (tab[bi].bitmap != expect) bitmap_bad++;
        }
        printf("A0GRAPHGUARD kind=bitmap_after_refused_reset bitmap_bad=%d\n", bitmap_bad);
        if (bitmap_bad) fails++;
    }
    return fails;
}
static int a0_graph_gate_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk,
                               int active_gate)
{
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    g_graph_pool_seen = 0;
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0GRAPH_GATE kind=%s session_open FAIL\n", active_gate ? "gate" : "g0");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0GRAPH_GATE capture_alloc FAIL\n");
        session_close(&s, "graph_gate");
        return 1;
    }
    if (active_gate > 0) fails += graph_warmup_raw(&s, base, hdr);
    {
        struct graph_arm_cfg cfg = { 0, 1, 1, 1, "seq", -1, 0, 0 };
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    if (active_gate > 0) {
        uint32_t lock_before = 0, lock_after = 0;
        fails += graph_lock_stats(&s, base, "gate_before", &lock_before);
        char armname[16];
        snprintf(armname, sizeof(armname), "p%d", active_gate);
        struct graph_arm_cfg cfg = { (uint32_t)active_gate, 1, 0, 0,
                                     armname, -1, 1, active_gate };
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
        fails += graph_lock_stats(&s, base, "gate_after", &lock_after);
        if (lock_after != lock_before) fails++;
        printf("A0GRAPHLOCKDELTA mode=%u active=%d before=%u after=%u delta_ok=%d\n",
               mode, active_gate, lock_before, lock_after,
               lock_after == lock_before);
    } else {
        struct graph_arm_cfg cfg = { 0, 1, 0, 0, "seq", -1, 1, 0 };
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
        fails += graph_guard_probes(&s, base, hdr);
    }
    if (session_close(&s, active_gate ? "graph_gate" : "graph_g0") != 0)
        fails++;
    printf("A0GRAPH_GATE kind=%s mode=%u active=%d desc_table_builds=%llu fails=%d verdict=%s\n",
           active_gate ? "gate" : "g0", mode, active_gate,
           (unsigned long long)g_desc_table_builds, fails,
           fails ? "FAIL" : "PASS");
    graph_capture_free(&cap);
    return fails;
}
static int a0_graph_abba_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    static const uint32_t actives[4] = { 1u, 2u, 4u, 8u };
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int blocks = g_a0_graph_blocks > 0 ? g_a0_graph_blocks : 5;
    g_graph_pool_seen = 0;
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0GRAPH_ABBA session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0GRAPH_ABBA capture_alloc FAIL\n");
        session_close(&s, "graph_abba");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr);
    printf("A0GRAPH_ABBA_BEGIN mode=%u blocks=%d actives=1,2,4,8 pattern=ABBA[seq,A,A,seq] timing=on\n",
           mode, blocks);
    int first = 1;
    for (int ai = 0; ai < 4; ai++) {
        const uint32_t A = actives[ai];
        char armname[16];
        snprintf(armname, sizeof(armname), "p%u", A);
        for (int b = 0; b < blocks; b++) {
            struct graph_arm_cfg c0 = { 0, 1, first, first, "seq", b, 0, (int)A };
            fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c0);
            first = 0;
            struct graph_arm_cfg c1 = { A, 1, 0, 0, armname, b, 1, (int)A };
            fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c1);
            struct graph_arm_cfg c2 = { A, 1, 0, 0, armname, b, 2, (int)A };
            fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c2);
            struct graph_arm_cfg c3 = { 0, 1, 0, 0, "seq", b, 3, (int)A };
            fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c3);
        }
        /* timing off/on overhead arms (same session/binary/workload;
         * excluded from timing-on medians by the analyzer). */
        struct graph_arm_cfg o0 = { 0, 0, 0, 0, "seq", -2, 0, (int)A };
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &o0);
        struct graph_arm_cfg o1 = { A, 0, 0, 0, armname, -2, 1, (int)A };
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &o1);
    }
    fails += graph_lock_stats(&s, base, "abba_post", NULL);
    if (session_close(&s, "graph_abba") != 0) fails++;
    printf("A0GRAPH_ABBA_DONE mode=%u blocks=%d fails=%d desc_table_builds=%llu\n",
           mode, blocks, fails, (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* ---------------- A0-residual phases (test-build brackets/toggle) ----------------
 * Fail-closed discipline: any unexpected arm failure (beyond the one
 * known oracle exception on the capture arm) stops the phase
 * immediately -- the session is closed (QUIT only) and no further
 * reset/arm/retry is issued on it. Recovery is a fresh process. */
static int a0_resid_abba_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    static const uint32_t actives[2] = { 1u, 8u };
    int blocks = g_a0_resid_blocks > 0 ? g_a0_resid_blocks : 5;
    if (blocks < 5) blocks = 5; /* pre-registered minimum */
    int fails = 0, stop = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    g_graph_pool_seen = 0;
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0RESID_ABBA session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0RESID_ABBA capture_alloc FAIL\n");
        session_close(&s, "resid_abba");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr);
    printf("A0RESID_ABBA_BEGIN mode=%u blocks=%d actives=1,8 pattern=ABBA[seq,A,A,seq] timing=on phase=1 farf=on_asserted boundsnapshots=1\n",
           mode, blocks);
    {   /* capture arm (sequential, oracle) -- expected fails=1 known only */
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 1; c.do_oracle = 1; c.do_capture = 1;
        c.arm_name = "seq"; c.block = -1; c.seqidx = 0; c.target_active = 0;
        c.resid_snap = 1; c.farf_on = -1; c.resid_phase = 1;
        int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
        fails += r;
        if (r > 1) stop = 1;
    }
    for (int ai = 0; ai < 2 && !stop; ai++) {
        const uint32_t A = actives[ai];
        char armname[16];
        snprintf(armname, sizeof(armname), "p%u", A);
        for (int b = 0; b < blocks && !stop; b++) {
            for (int si = 0; si < 4 && !stop; si++) {
                struct graph_arm_cfg c;
                memset(&c, 0, sizeof(c));
                c.active = (si == 1 || si == 2) ? A : 0u;
                c.timing_on = 1;
                c.arm_name = c.active ? armname : "seq";
                c.block = b; c.seqidx = si; c.target_active = (int)A;
                c.resid_snap = 1; c.farf_on = -1; c.resid_phase = 1;
                int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
                fails += r;
                if (r > 0) {
                    stop = 1;
                    printf("A0RESID_STOP kind=phase1_arm mode=%u active=%u block=%d seqidx=%d arm_fails=%d (no reset/retry; session discarded)\n",
                           mode, A, b, si, r);
                }
            }
        }
        /* timing-off overhead arms (brackets must contribute exactly 0) */
        for (int si = 0; si < 2 && !stop; si++) {
            struct graph_arm_cfg c;
            memset(&c, 0, sizeof(c));
            c.active = si == 1 ? A : 0u;
            c.timing_on = 0;
            c.arm_name = c.active ? armname : "seq";
            c.block = -2; c.seqidx = si; c.target_active = (int)A;
            c.resid_snap = 1; c.farf_on = -1; c.resid_phase = 1;
            int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
            fails += r;
            if (r > 0) {
                stop = 1;
                printf("A0RESID_STOP kind=phase1_overhead mode=%u active=%u seqidx=%d arm_fails=%d (no reset/retry; session discarded)\n",
                       mode, A, si, r);
            }
        }
    }
    if (!stop) fails += graph_lock_stats(&s, base, "resid_abba_post", NULL);
    if (session_close(&s, "resid_abba") != 0) fails++;
    printf("A0RESID_ABBA_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
static int a0_resid_toggle_phase(const char *abs_so, uint8_t *base, int fd,
                                 uint64_t arena_size, uint32_t mode,
                                 uint32_t spin_us,
                                 const struct sc2_arena_header *hdr,
                                 sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    static const uint32_t actives[2] = { 8u, 1u }; /* 8 primary, 1 corroborating */
    static const int pattern[4] = { 1, 0, 0, 1 };  /* ON,OFF,OFF,ON */
    int blocks = g_a0_resid_blocks > 0 ? g_a0_resid_blocks : 5;
    if (blocks < 5) blocks = 5;
    int fails = 0, stop = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    g_graph_pool_seen = 0;
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0RESID_TOGGLE session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0RESID_TOGGLE capture_alloc FAIL\n");
        session_close(&s, "resid_toggle");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr);
    printf("A0RESID_TOGGLE_BEGIN mode=%u blocks=%d actives=8,1 pattern=seq,ON,OFF,OFF,ON,seq timing=off_then_on phase=2\n",
           mode, blocks);
    {
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 1; c.do_oracle = 1; c.do_capture = 1;
        c.arm_name = "seq"; c.block = -1; c.seqidx = 0; c.target_active = 0;
        c.resid_snap = 1; c.farf_on = -1; c.resid_phase = 2;
        int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
        fails += r;
        if (r > 1) stop = 1;
    }
    for (int ai = 0; ai < 2 && !stop; ai++) {
        const uint32_t A = actives[ai];
        char armname[16];
        snprintf(armname, sizeof(armname), "p%u", A);
        for (int ton = 0; ton <= 1 && !stop; ton++) {
            for (int b = 0; b < blocks && !stop; b++) {
                /* Paired toggle ON,OFF,OFF,ON stays contiguous inside
                 * each block; same-session seq controls bracket the
                 * pair (seqidx 0 before, 5 after) without changing the
                 * farf state (farf_on=-1 read-only). */
                for (int si = 0; si < 6 && !stop; si++) {
                    const int is_seq = (si == 0 || si == 5);
                    const int pidx = is_seq ? 0 : (si - 1);
                    struct graph_arm_cfg c;
                    memset(&c, 0, sizeof(c));
                    c.active = is_seq ? 0u : A;
                    c.timing_on = ton;
                    c.arm_name = is_seq ? "seq" : armname;
                    c.block = b; c.seqidx = si; c.target_active = (int)A;
                    c.resid_snap = 1;
                    c.farf_on = is_seq ? -1 : pattern[pidx];
                    c.resid_phase = 2;
                    int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
                    fails += r;
                    if (r > 0) {
                        stop = 1;
                        printf("A0RESID_STOP kind=phase2_arm mode=%u active=%u timing_on=%d block=%d seqidx=%d farf_on=%d arm_fails=%d (no reset/retry; session discarded)\n",
                               mode, c.active, ton, b, si, c.farf_on, r);
                    }
                }
            }
        }
    }
    if (!stop) fails += graph_lock_stats(&s, base, "resid_toggle_post", NULL);
    if (session_close(&s, "resid_toggle") != 0) fails++;
    printf("A0RESID_TOGGLE_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* ---------------- A0 cal-graph phases (cal-only pair) ----------------
 * Gate semantics mirror a0_graph_gate_phase, but the DONE line keeps
 * this phase's own tag and the runner/analyzer separate the strict
 * Tier-2 oracle verdict (A0GRAPH_ORACLE on the capture arm, thresholds
 * unchanged, NO transferred synth2 exceptions) from Tier-3 pooled
 * correctness (fails on non-capture arms, where no oracle runs).
 * ABBA semantics reuse the resid_snap boundary snapshots: one stats
 * packet before token 0 (setter combined) and one after token 15,
 * never inside a replay; submitted/token accounting stays 16/arm. */
static int a0_cal_shape_ok(void)
{
    return SC2_D_MODEL == 2048u && SC2_HOST_NLAYER == 8 &&
           SC2_FFN_DIM == 2048u && SC2_VOCAB == 4096u &&
           SC2_N_HEAD == 16u && SC2_N_KV_HEAD == 8u &&
           SC2_HEAD_DIM == 128u && SC2_SEQ_MAX == 64u;
}
static int a0_cal_gate_phase(const char *abs_so, uint8_t *base, int fd,
                             uint64_t arena_size, uint32_t mode,
                             uint32_t spin_us,
                             const struct sc2_arena_header *hdr,
                             sliceb_weights_t *W0, uint8_t *const *wqblk,
                             int active_gate)
{
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    g_graph_pool_seen = 0;
    printf("A0CALCONFIG mode=%u version=%u rsp_size=%zu d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u arena_bytes=%llu\n",
           mode, SC2_VERSION, sizeof(struct sc2_rsp), SC2_D_MODEL,
           SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB, SC2_N_HEAD,
           SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX,
           (unsigned long long)arena_size);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0CAL_GATE kind=%s session_open FAIL\n",
               active_gate ? "gate" : "seq");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0CAL_GATE capture_alloc FAIL\n");
        session_close(&s, "cal_gate");
        return 1;
    }
    if (active_gate > 0) fails += graph_warmup_raw(&s, base, hdr);
    {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1; cfg.do_oracle = 1;
        cfg.do_capture = 1; cfg.arm_name = "seq";
        cfg.block = -1; cfg.seqidx = 0; cfg.target_active = 0;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    if (active_gate > 0) {
        uint32_t lock_before = 0, lock_after = 0;
        fails += graph_lock_stats(&s, base, "cal_gate_before", &lock_before);
        char armname[16];
        snprintf(armname, sizeof(armname), "p%d", active_gate);
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = (uint32_t)active_gate; cfg.timing_on = 1;
        cfg.arm_name = armname; cfg.block = -1; cfg.seqidx = 1;
        cfg.target_active = active_gate;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
        fails += graph_lock_stats(&s, base, "cal_gate_after", &lock_after);
        if (lock_after != lock_before) fails++;
        printf("A0GRAPHLOCKDELTA mode=%u active=%d before=%u after=%u delta_ok=%d\n",
               mode, active_gate, lock_before, lock_after,
               lock_after == lock_before);
    } else {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1; cfg.arm_name = "seq";
        cfg.block = -1; cfg.seqidx = 1; cfg.target_active = 0;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
        fails += graph_guard_probes(&s, base, hdr);
    }
    if (session_close(&s, active_gate ? "cal_gate" : "cal_seq") != 0)
        fails++;
    printf("A0CAL_GATE kind=%s mode=%u active=%d desc_table_builds=%llu fails=%d verdict=%s\n",
           active_gate ? "gate" : "seq", mode, active_gate,
           (unsigned long long)g_desc_table_builds, fails,
           fails ? "FAIL" : "PASS");
    graph_capture_free(&cap);
    return fails;
}
static int a0_cal_abba_phase(const char *abs_so, uint8_t *base, int fd,
                             uint64_t arena_size, uint32_t mode,
                             uint32_t spin_us,
                             const struct sc2_arena_header *hdr,
                             sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    static const uint32_t actives[4] = { 1u, 2u, 4u, 8u };
    int blocks = g_a0_cal_blocks > 0 ? g_a0_cal_blocks : 5;
    if (blocks < 5) blocks = 5; /* pre-registered minimum */
    int fails = 0, stop = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    g_graph_pool_seen = 0;
    printf("A0CALCONFIG mode=%u version=%u rsp_size=%zu d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u arena_bytes=%llu\n",
           mode, SC2_VERSION, sizeof(struct sc2_rsp), SC2_D_MODEL,
           SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB, SC2_N_HEAD,
           SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX,
           (unsigned long long)arena_size);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0CAL_ABBA session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0CAL_ABBA capture_alloc FAIL\n");
        session_close(&s, "cal_abba");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr); /* creates 8 workers */
    /* Validated success-FARF setter: default ON -> explicit OFF ->
     * every measured arm is boundary-snapshotted at OFF (resid_snap
     * fails the arm otherwise) -> explicit restore ON at the end. */
    {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.created == 8 &&
                 st.lock_errors == 0;
        printf("A0CALFARF kind=default_on mode=%u status=%d farf_on=%u created=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.created,
               st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    if (!stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 1u, &status) == 0 &&
                 st.farf_success_on == 0 && st.lock_errors == 0;
        printf("A0CALFARF kind=setter_off mode=%u status=%d farf_on=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    printf("A0CAL_ABBA_BEGIN mode=%u blocks=%d actives=1,2,4,8 pattern=ABBA[seq,A,A,seq] timing=on farf=off_validated boundsnapshots=1\n",
           mode, blocks);
    if (!stop) {   /* capture arm (sequential, strict oracle) */
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 1; c.do_oracle = 1; c.do_capture = 1;
        c.arm_name = "seq"; c.block = -1; c.seqidx = 0; c.target_active = 0;
        c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2;
        /* Tier-2 verdict is published on A0GRAPH_ORACLE and separated
         * by the runner/analyzer; a capture-only oracle failure does
         * not stop Tier-3 calibration (research sec.7). Any Tier-3
         * failure on a measured (non-oracle) arm stops fail-closed. */
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
    }
    for (int ai = 0; ai < 4 && !stop; ai++) {
        const uint32_t A = actives[ai];
        char armname[16];
        snprintf(armname, sizeof(armname), "p%u", A);
        for (int b = 0; b < blocks && !stop; b++) {
            for (int si = 0; si < 4 && !stop; si++) {
                struct graph_arm_cfg c;
                memset(&c, 0, sizeof(c));
                c.active = (si == 1 || si == 2) ? A : 0u;
                c.timing_on = 1;
                c.arm_name = c.active ? armname : "seq";
                c.block = b; c.seqidx = si; c.target_active = (int)A;
                c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2;
                int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
                fails += r;
                if (r > 0) {
                    stop = 1;
                    printf("A0CAL_STOP kind=abba_arm mode=%u active=%u block=%d seqidx=%d arm_fails=%d (no reset/retry; session discarded)\n",
                           mode, A, b, si, r);
                }
            }
        }
        /* timing-off overhead arms (same session/binary/workload) */
        for (int si = 0; si < 2 && !stop; si++) {
            struct graph_arm_cfg c;
            memset(&c, 0, sizeof(c));
            c.active = si == 1 ? A : 0u;
            c.timing_on = 0;
            c.arm_name = c.active ? armname : "seq";
            c.block = -2; c.seqidx = si; c.target_active = (int)A;
            c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2;
            int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
            fails += r;
            if (r > 0) {
                stop = 1;
                printf("A0CAL_STOP kind=abba_overhead mode=%u active=%u seqidx=%d arm_fails=%d (no reset/retry; session discarded)\n",
                       mode, A, si, r);
            }
        }
    }
    if (!stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 2u, &status) == 0 &&
                 st.farf_success_on == 1 && st.lock_errors == 0 && st.fault == 0;
        printf("A0CALFARF kind=setter_restore_on mode=%u status=%d farf_on=%u lock_errors=%u fault=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors,
               st.fault, ok);
        if (!ok) fails++;
        fails += graph_lock_stats(&s, base, "cal_abba_post", NULL);
    }
    if (session_close(&s, "cal_abba") != 0) fails++;
    printf("A0CAL_ABBA_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* ---------------- A0-cache E1 phases ----------------
 * One mechanism: B arms set SC2_FLAG_A0_SKIP_POSTATN (skip the
 * post-attention flush only); A arms are flag-clear. Every non-capture
 * arm is Tier-3 compared bitwise vs the A capture in the same session
 * (stages + logits + KV audit inside graph_replay_arm). Capture-arm
 * oracle failures (synth2 known exceptions; cal NL8 strict verdict)
 * are published on A0GRAPH_ORACLE and separated by the runner: they
 * never stop Tier-3, and any Tier-3 failure on a measured arm stops
 * fail-closed (A0CACHE_STOP, no reset/retry, session discarded).
 * Cal shape additionally validates FARF OFF via the boundary setter
 * (restore ON at end) and snapshots every arm, mirroring cal ABBA;
 * synth2 runs the plain precedent (FARF default ON, as synth ABBA). */
static int a0_cache_shape_ok(void)
{
    const int synth2 = SC2_D_MODEL == 512u && SC2_HOST_NLAYER == 2 &&
                       SC2_FFN_DIM == 1024u && SC2_VOCAB == 2112u &&
                       SC2_N_HEAD == 4u && SC2_N_KV_HEAD == 2u &&
                       SC2_HEAD_DIM == 128u && SC2_SEQ_MAX == 64u;
    return synth2 || a0_cal_shape_ok();
}
static void a0_cache_config_print(uint32_t mode, const struct sc2_arena_header *hdr,
                                  uint64_t arena_size)
{
    printf("A0CACHECONFIG mode=%u version=%u nl=%u nkv=%u d=%u ffn=%u vocab=%u exp_flush_a=%u exp_flush_b=%u exp_final=1 arena_bytes=%llu\n",
           mode, SC2_VERSION, hdr->n_layer, SC2_N_KV_HEAD, SC2_D_MODEL,
           SC2_FFN_DIM, SC2_VOCAB, 12u * hdr->n_layer + 2u,
           11u * hdr->n_layer + 2u, (unsigned long long)arena_size);
}
static int a0_cache_gate_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk,
                               int active_gate)
{
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    g_graph_pool_seen = 0;
    a0_cache_config_print(mode, hdr, arena_size);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0CACHE_GATE kind=%s session_open FAIL\n",
               active_gate ? "gate" : "seq");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0CACHE_GATE capture_alloc FAIL\n");
        session_close(&s, "cache_gate");
        return 1;
    }
    if (active_gate > 0) fails += graph_warmup_raw(&s, base, hdr);
    {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1; cfg.do_oracle = 1;
        cfg.do_capture = 1; cfg.arm_name = "cA";
        cfg.block = -1; cfg.seqidx = 0; cfg.target_active = active_gate;
        cfg.cache_counts = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    if (active_gate > 0) {
        uint32_t lock_before = 0, lock_after = 0;
        fails += graph_lock_stats(&s, base, "cache_gate_before", &lock_before);
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = (uint32_t)active_gate; cfg.timing_on = 1;
        cfg.arm_name = "cB"; cfg.block = -1; cfg.seqidx = 1;
        cfg.target_active = active_gate;
        cfg.skip_postatn = 1; cfg.cache_counts = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
        fails += graph_lock_stats(&s, base, "cache_gate_after", &lock_after);
        if (lock_after != lock_before) fails++;
        printf("A0GRAPHLOCKDELTA mode=%u active=%d before=%u after=%u delta_ok=%d\n",
               mode, active_gate, lock_before, lock_after,
               lock_after == lock_before);
    } else {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1; cfg.arm_name = "cB";
        cfg.block = -1; cfg.seqidx = 1; cfg.target_active = 0;
        cfg.skip_postatn = 1; cfg.cache_counts = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
        fails += graph_guard_probes(&s, base, hdr);
    }
    if (session_close(&s, active_gate ? "cache_gate" : "cache_seq") != 0)
        fails++;
    printf("A0CACHE_GATE kind=%s mode=%u active=%d desc_table_builds=%llu fails=%d verdict=%s\n",
           active_gate ? "gate" : "seq", mode, active_gate,
           (unsigned long long)g_desc_table_builds, fails,
           fails ? "FAIL" : "PASS");
    graph_capture_free(&cap);
    return fails;
}
static int a0_cache_abba_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int blocks = g_a0_cache_blocks > 0 ? g_a0_cache_blocks : 5;
    if (blocks < 5) blocks = 5; /* pre-registered minimum */
    int fails = 0, stop = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int is_cal = a0_cal_shape_ok();
    g_graph_pool_seen = 0;
    a0_cache_config_print(mode, hdr, arena_size);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0CACHE_ABBA session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0CACHE_ABBA capture_alloc FAIL\n");
        session_close(&s, "cache_abba");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr); /* creates 8 workers */
    if (is_cal) {
        /* Validated success-FARF setter, cal precedent: default ON ->
         * explicit OFF -> every arm boundary-snapshotted at OFF ->
         * explicit restore ON at the end. */
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.created == 8 &&
                 st.lock_errors == 0;
        printf("A0CALFARF kind=default_on mode=%u status=%d farf_on=%u created=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.created,
               st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    if (is_cal && !stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 1u, &status) == 0 &&
                 st.farf_success_on == 0 && st.lock_errors == 0;
        printf("A0CALFARF kind=setter_off mode=%u status=%d farf_on=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    printf("A0CACHE_ABBA_BEGIN mode=%u blocks=%d pattern=ABBA[cA,cB,cB,cA] timing=on cal=%d farf=%s\n",
           mode, blocks, is_cal, is_cal ? "off_validated_boundsnapshots=1" : "default_on_plain");
    if (!stop) {   /* capture arm (sequential A, strict oracle) */
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 1; c.do_oracle = 1; c.do_capture = 1;
        c.arm_name = "cA"; c.block = -1; c.seqidx = 0; c.target_active = 0;
        c.cache_counts = 1;
        if (is_cal) { c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; }
        /* Capture-arm oracle failures are Tier-2 (published, separated
         * by the runner); they do not stop Tier-3 ABBA. */
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
    }
    for (int b = 0; b < blocks && !stop; b++) {
        for (int si = 0; si < 4 && !stop; si++) {
            struct graph_arm_cfg c;
            memset(&c, 0, sizeof(c));
            c.active = 0; c.timing_on = 1;
            c.arm_name = (si == 1 || si == 2) ? "cB" : "cA";
            c.skip_postatn = (si == 1 || si == 2) ? 1 : 0;
            c.block = b; c.seqidx = si; c.target_active = 0;
            c.cache_counts = 1;
            if (is_cal) { c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; }
            int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
            fails += r;
            if (r > 0) {
                stop = 1;
                printf("A0CACHE_STOP kind=abba_arm mode=%u block=%d seqidx=%d arm=%s arm_fails=%d (no reset/retry; session discarded)\n",
                       mode, b, si, c.arm_name, r);
            }
        }
    }
    /* Timing-off control arms (same session/workload): cA vs cB with
     * timing off must be bitwise-identical to the A capture; counts are
     * not booked timing-off (cache_counts gates timing-on tokens). */
    for (int si = 0; si < 2 && !stop; si++) {
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 0;
        c.arm_name = si == 1 ? "cB" : "cA";
        c.skip_postatn = si == 1 ? 1 : 0;
        c.block = -2; c.seqidx = si; c.target_active = 0;
        if (is_cal) { c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; }
        int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
        fails += r;
        if (r > 0) {
            stop = 1;
            printf("A0CACHE_STOP kind=timingoff_arm mode=%u seqidx=%d arm=%s arm_fails=%d (no reset/retry; session discarded)\n",
                   mode, si, c.arm_name, r);
        }
    }
    if (is_cal && !stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 2u, &status) == 0 &&
                 st.farf_success_on == 1 && st.lock_errors == 0 && st.fault == 0;
        printf("A0CALFARF kind=setter_restore_on mode=%u status=%d farf_on=%u lock_errors=%u fault=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors,
               st.fault, ok);
        if (!ok) fails++;
    }
    if (!stop) fails += graph_lock_stats(&s, base, "cache_abba_post", NULL);
    if (session_close(&s, "cache_abba") != 0) fails++;
    printf("A0CACHE_ABBA_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* ---------------- A0 Phase-2A gateup phases ----------------
 * One mechanism: opt arms set SC2_FLAG_A0_GATEUP (UP reuses gate's
 * staged act + prep bits); stock arms are flag-clear. Every non-
 * capture arm is Tier-3 compared bitwise vs the stock-seq capture
 * in the same session (all stages + logits + poison + KV audit
 * inside graph_replay_arm). Capture-arm oracle failures are
 * published on A0GRAPH_ORACLE and separated by the runner (702 cal
 * PASS / 628 cal oracle_fails=3 / synth2 known exceptions); they
 * never stop Tier-3, and any Tier-3 failure on a measured arm
 * stops fail-closed (A0GATEUP_STOP, no reset/retry). Cal shape
 * additionally validates FARF OFF and snapshots every arm,
 * mirroring cal ABBA; synth2 runs the plain precedent. */
static void a0_gateup_config_print(uint32_t mode,
                                   const struct sc2_arena_header *hdr,
                                   uint64_t arena_size)
{
    printf("A0GATEUPCONFIG mode=%u version=%u nl=%u nkv=%u d=%u ffn=%u vocab=%u exp_folds_stock=%u exp_folds_opt=%u sub_one_submit_per_token=1 arena_bytes=%llu\n",
           mode, SC2_VERSION, hdr->n_layer, SC2_N_KV_HEAD, SC2_D_MODEL,
           SC2_FFN_DIM, SC2_VOCAB, 5u * hdr->n_layer + 1u,
           4u * hdr->n_layer + 1u, (unsigned long long)arena_size);
}
static int a0_gateup_gate_phase(const char *abs_so, uint8_t *base, int fd,
                                uint64_t arena_size, uint32_t mode,
                                uint32_t spin_us,
                                const struct sc2_arena_header *hdr,
                                sliceb_weights_t *W0, uint8_t *const *wqblk,
                                int active_gate)
{
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    g_graph_pool_seen = 0;
    a0_gateup_config_print(mode, hdr, arena_size);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0GATEUP_GATE kind=%s session_open FAIL\n",
               active_gate ? "p8" : "seq");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0GATEUP_GATE capture_alloc FAIL\n");
        session_close(&s, "gateup_gate");
        return 1;
    }
    if (active_gate > 0) fails += graph_warmup_raw(&s, base, hdr);
    {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1; cfg.do_oracle = 1;
        cfg.do_capture = 1; cfg.arm_name = "seq";
        cfg.block = -1; cfg.seqidx = 0; cfg.target_active = active_gate;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    if (active_gate > 0) {
        uint32_t lock_before = 0, lock_after = 0;
        fails += graph_lock_stats(&s, base, "gateup_gate_before", &lock_before);
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = (uint32_t)active_gate; cfg.timing_on = 1;
        cfg.arm_name = "p8GU"; cfg.block = -1; cfg.seqidx = 1;
        cfg.target_active = active_gate;
        cfg.gateup = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
        fails += graph_lock_stats(&s, base, "gateup_gate_after", &lock_after);
        if (lock_after != lock_before) fails++;
        printf("A0GRAPHLOCKDELTA mode=%u active=%d before=%u after=%u delta_ok=%d\n",
               mode, active_gate, lock_before, lock_after,
               lock_after == lock_before);
    } else {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1; cfg.arm_name = "seqGU";
        cfg.block = -1; cfg.seqidx = 1; cfg.target_active = 0;
        cfg.gateup = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
        fails += graph_guard_probes(&s, base, hdr);
    }
    if (session_close(&s, active_gate ? "gateup_gate" : "gateup_seq") != 0)
        fails++;
    printf("A0GATEUP_GATE kind=%s mode=%u active=%d gateup=1 desc_table_builds=%llu fails=%d verdict=%s\n",
           active_gate ? "p8" : "seq", mode, active_gate,
           (unsigned long long)g_desc_table_builds, fails,
           fails ? "FAIL" : "PASS");
    graph_capture_free(&cap);
    return fails;
}
static int a0_gateup_abba_phase(const char *abs_so, uint8_t *base, int fd,
                                uint64_t arena_size, uint32_t mode,
                                uint32_t spin_us,
                                const struct sc2_arena_header *hdr,
                                sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    static const uint32_t actives[2] = { 0u, 8u };
    int blocks = g_a0_gateup_blocks > 0 ? g_a0_gateup_blocks : 5;
    if (blocks < 5) blocks = 5; /* pre-registered minimum */
    int fails = 0, stop = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int is_cal = a0_cal_shape_ok();
    g_graph_pool_seen = 0;
    a0_gateup_config_print(mode, hdr, arena_size);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0GATEUP_ABBA session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0GATEUP_ABBA capture_alloc FAIL\n");
        session_close(&s, "gateup_abba");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr); /* creates 8 workers */
    if (is_cal) {
        /* Validated success-FARF setter, cal precedent: default ON ->
         * explicit OFF -> every arm boundary-snapshotted at OFF ->
         * explicit restore ON at the end. */
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.created == 8 &&
                 st.lock_errors == 0;
        printf("A0CALFARF kind=default_on mode=%u status=%d farf_on=%u created=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.created,
               st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    if (is_cal && !stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 1u, &status) == 0 &&
                 st.farf_success_on == 0 && st.lock_errors == 0;
        printf("A0CALFARF kind=setter_off mode=%u status=%d farf_on=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    printf("A0GATEUP_ABBA_BEGIN mode=%u blocks=%d actives=0,8 pattern=ABBA[stock,opt,opt,stock] timing=on cal=%d farf=%s boundsnapshots=%d\n",
           mode, blocks, is_cal, is_cal ? "off_validated" : "default_on_plain",
           is_cal ? 1 : 0);
    if (!stop) {   /* stock-seq capture arm (strict oracle) */
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 1; c.do_oracle = 1; c.do_capture = 1;
        c.arm_name = "seq"; c.block = -1; c.seqidx = 0; c.target_active = 0;
        if (is_cal) { c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; }
        /* Capture-arm oracle failures are Tier-2 (published,
         * separated by the runner); they do not stop Tier-3. */
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
    }
    for (int ai = 0; ai < 2 && !stop; ai++) {
        const uint32_t A = actives[ai];
        for (int b = 0; b < blocks && !stop; b++) {
            for (int si = 0; si < 4 && !stop; si++) {
                struct graph_arm_cfg c;
                memset(&c, 0, sizeof(c));
                c.active = A;
                c.timing_on = 1;
                c.gateup = (si == 1 || si == 2) ? 1 : 0;
                c.arm_name = A == 0 ? (c.gateup ? "seqGU" : "seq")
                                    : (c.gateup ? "p8GU" : "p8");
                c.block = b; c.seqidx = si; c.target_active = (int)A;
                if (is_cal) { c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; }
                int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
                fails += r;
                if (r > 0) {
                    stop = 1;
                    printf("A0GATEUP_STOP kind=abba_arm mode=%u active=%u block=%d seqidx=%d arm=%s gateup=%d arm_fails=%d (no reset/retry; session discarded)\n",
                           mode, A, b, si, c.arm_name, c.gateup, r);
                }
            }
        }
        /* Timing-off control arms (same session/binary/workload):
         * stock vs opt with timing off, bitwise vs the capture. */
        for (int si = 0; si < 2 && !stop; si++) {
            struct graph_arm_cfg c;
            memset(&c, 0, sizeof(c));
            c.active = A;
            c.timing_on = 0;
            c.gateup = si == 1 ? 1 : 0;
            c.arm_name = A == 0 ? (c.gateup ? "seqGU" : "seq")
                                : (c.gateup ? "p8GU" : "p8");
            c.block = -2; c.seqidx = si; c.target_active = (int)A;
            if (is_cal) { c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; }
            int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
            fails += r;
            if (r > 0) {
                stop = 1;
                printf("A0GATEUP_STOP kind=timingoff_arm mode=%u active=%u seqidx=%d arm=%s gateup=%d arm_fails=%d (no reset/retry; session discarded)\n",
                       mode, A, si, c.arm_name, c.gateup, r);
            }
        }
    }
    if (is_cal && !stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 2u, &status) == 0 &&
                 st.farf_success_on == 1 && st.lock_errors == 0 && st.fault == 0;
        printf("A0CALFARF kind=setter_restore_on mode=%u status=%d farf_on=%u lock_errors=%u fault=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors,
               st.fault, ok);
        if (!ok) fails++;
    }
    if (!stop) fails += graph_lock_stats(&s, base, "gateup_abba_post", NULL);
    if (session_close(&s, "gateup_abba") != 0) fails++;
    printf("A0GATEUP_ABBA_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* ---------------- A0 O1 QKV-reuse phases ----------------
 * Gate phases: stock-seq capture (oracle) + standalone combination
 * arms GU (gateup only), QR (qkvreuse only), GQ (both bits), each
 * Tier-3 compared bitwise vs the capture in the same session (all
 * stages + logits + poison + KV audit inside graph_replay_arm);
 * the seq gate adds graph_guard_probes. ABBA phase: marginal
 * same-session [ctrl,opt,opt,ctrl] x>=5 blocks per active {0,8},
 * ctrl = gateup-only (bit12), opt = gateup+qkvreuse (bits12+13);
 * cal shape validates FARF OFF and snapshots every arm like the
 * gateup ABBA. Capture-arm oracle failures are published on
 * A0GRAPH_ORACLE and separated by the runner; any Tier-3 failure on
 * a measured arm stops fail-closed (A0QKVREUSE_STOP). */
static void a0_qkvreuse_config_print(uint32_t mode,
                                     const struct sc2_arena_header *hdr,
                                     uint64_t arena_size)
{
    printf("A0QKVREUSECONFIG mode=%u version=%u nl=%u nkv=%u d=%u ffn=%u vocab=%u exp_folds_stock=%u exp_folds_gateup=%u exp_folds_qkvreuse=%u exp_folds_both=%u sub_one_submit_per_token=1 arena_bytes=%llu\n",
           mode, SC2_VERSION, hdr->n_layer, SC2_N_KV_HEAD, SC2_D_MODEL,
           SC2_FFN_DIM, SC2_VOCAB, 5u * hdr->n_layer + 1u,
           4u * hdr->n_layer + 1u, 3u * hdr->n_layer + 1u,
           2u * hdr->n_layer + 1u, (unsigned long long)arena_size);
}
static int a0_qkvreuse_gate_phase(const char *abs_so, uint8_t *base, int fd,
                                  uint64_t arena_size, uint32_t mode,
                                  uint32_t spin_us,
                                  const struct sc2_arena_header *hdr,
                                  sliceb_weights_t *W0, uint8_t *const *wqblk,
                                  int active_gate)
{
    /* Standalone combination arms (gateup, qkvreuse, arm suffix). */
    static const struct { int gateup, qkvreuse; const char *suffix; } combos[3] = {
        { 1, 0, "GU" }, { 0, 1, "QR" }, { 1, 1, "GQ" },
    };
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    g_graph_pool_seen = 0;
    a0_qkvreuse_config_print(mode, hdr, arena_size);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0QKVREUSE_GATE kind=%s session_open FAIL\n",
               active_gate ? "p8" : "seq");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0QKVREUSE_GATE capture_alloc FAIL\n");
        session_close(&s, "qkvreuse_gate");
        return 1;
    }
    if (active_gate > 0) fails += graph_warmup_raw(&s, base, hdr);
    {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1; cfg.do_oracle = 1;
        cfg.do_capture = 1; cfg.arm_name = "seq";
        cfg.block = -1; cfg.seqidx = 0; cfg.target_active = active_gate;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    uint32_t lock_before = 0, lock_after = 0;
    if (active_gate > 0)
        fails += graph_lock_stats(&s, base, "qkvreuse_gate_before", &lock_before);
    for (int ci = 0; ci < 3; ci++) {
        char armname[16];
        snprintf(armname, sizeof(armname), "%s%s",
                 active_gate ? "p8" : "seq", combos[ci].suffix);
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = (uint32_t)active_gate; cfg.timing_on = 1;
        cfg.arm_name = armname; cfg.block = -1; cfg.seqidx = 1 + ci;
        cfg.target_active = active_gate;
        cfg.gateup = combos[ci].gateup;
        cfg.qkvreuse = combos[ci].qkvreuse;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    if (active_gate > 0) {
        fails += graph_lock_stats(&s, base, "qkvreuse_gate_after", &lock_after);
        if (lock_after != lock_before) fails++;
        printf("A0GRAPHLOCKDELTA mode=%u active=%d before=%u after=%u delta_ok=%d\n",
               mode, active_gate, lock_before, lock_after,
               lock_after == lock_before);
    } else {
        fails += graph_guard_probes(&s, base, hdr);
    }
    if (session_close(&s, active_gate ? "qkvreuse_gate" : "qkvreuse_seq") != 0)
        fails++;
    printf("A0QKVREUSE_GATE kind=%s mode=%u active=%d arms=GU,QR,GQ desc_table_builds=%llu fails=%d verdict=%s\n",
           active_gate ? "p8" : "seq", mode, active_gate,
           (unsigned long long)g_desc_table_builds, fails,
           fails ? "FAIL" : "PASS");
    graph_capture_free(&cap);
    return fails;
}
static int a0_qkvreuse_abba_phase(const char *abs_so, uint8_t *base, int fd,
                                  uint64_t arena_size, uint32_t mode,
                                  uint32_t spin_us,
                                  const struct sc2_arena_header *hdr,
                                  sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    static const uint32_t actives[2] = { 0u, 8u };
    int blocks = g_a0_qkvreuse_blocks > 0 ? g_a0_qkvreuse_blocks : 5;
    if (blocks < 5) blocks = 5; /* pre-registered minimum */
    int fails = 0, stop = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int is_cal = a0_cal_shape_ok();
    g_graph_pool_seen = 0;
    a0_qkvreuse_config_print(mode, hdr, arena_size);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0QKVREUSE_ABBA session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0QKVREUSE_ABBA capture_alloc FAIL\n");
        session_close(&s, "qkvreuse_abba");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr); /* creates 8 workers */
    if (is_cal) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.created == 8 &&
                 st.lock_errors == 0;
        printf("A0CALFARF kind=default_on mode=%u status=%d farf_on=%u created=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.created,
               st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    if (is_cal && !stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 1u, &status) == 0 &&
                 st.farf_success_on == 0 && st.lock_errors == 0;
        printf("A0CALFARF kind=setter_off mode=%u status=%d farf_on=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    printf("A0QKVREUSE_ABBA_BEGIN mode=%u blocks=%d actives=0,8 pattern=marginal[ctrlGU,optGQ,optGQ,ctrlGU] timing=on cal=%d farf=%s boundsnapshots=%d\n",
           mode, blocks, is_cal, is_cal ? "off_validated" : "default_on_plain",
           is_cal ? 1 : 0);
    if (!stop) {   /* stock-seq capture arm (strict oracle) */
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 1; c.do_oracle = 1; c.do_capture = 1;
        c.arm_name = "seq"; c.block = -1; c.seqidx = 0; c.target_active = 0;
        if (is_cal) { c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; }
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
    }
    for (int ai = 0; ai < 2 && !stop; ai++) {
        const uint32_t A = actives[ai];
        for (int b = 0; b < blocks && !stop; b++) {
            for (int si = 0; si < 4 && !stop; si++) {
                struct graph_arm_cfg c;
                memset(&c, 0, sizeof(c));
                c.active = A;
                c.timing_on = 1;
                /* Marginal: ctrl = gateup-only; opt = both bits. */
                c.gateup = 1;
                c.qkvreuse = (si == 1 || si == 2) ? 1 : 0;
                c.arm_name = A == 0 ? (c.qkvreuse ? "seqGQ" : "seqGU")
                                    : (c.qkvreuse ? "p8GQ" : "p8GU");
                c.block = b; c.seqidx = si; c.target_active = (int)A;
                if (is_cal) { c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; }
                int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
                fails += r;
                if (r > 0) {
                    stop = 1;
                    printf("A0QKVREUSE_STOP kind=abba_arm mode=%u active=%u block=%d seqidx=%d arm=%s gateup=%d qkvreuse=%d arm_fails=%d (no reset/retry; session discarded)\n",
                           mode, A, b, si, c.arm_name, c.gateup, c.qkvreuse, r);
                }
            }
        }
        /* Timing-off control arms: ctrl (gateup-only) vs opt (both). */
        for (int si = 0; si < 2 && !stop; si++) {
            struct graph_arm_cfg c;
            memset(&c, 0, sizeof(c));
            c.active = A;
            c.timing_on = 0;
            c.gateup = 1;
            c.qkvreuse = si == 1 ? 1 : 0;
            c.arm_name = A == 0 ? (c.qkvreuse ? "seqGQ" : "seqGU")
                                : (c.qkvreuse ? "p8GQ" : "p8GU");
            c.block = -2; c.seqidx = si; c.target_active = (int)A;
            if (is_cal) { c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; }
            int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
            fails += r;
            if (r > 0) {
                stop = 1;
                printf("A0QKVREUSE_STOP kind=timingoff_arm mode=%u active=%u seqidx=%d arm=%s gateup=%d qkvreuse=%d arm_fails=%d (no reset/retry; session discarded)\n",
                       mode, A, si, c.arm_name, c.gateup, c.qkvreuse, r);
            }
        }
    }
    if (is_cal && !stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 2u, &status) == 0 &&
                 st.farf_success_on == 1 && st.lock_errors == 0 && st.fault == 0;
        printf("A0CALFARF kind=setter_restore_on mode=%u status=%d farf_on=%u lock_errors=%u fault=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors,
               st.fault, ok);
        if (!ok) fails++;
    }
    if (!stop) fails += graph_lock_stats(&s, base, "qkvreuse_abba_post", NULL);
    if (session_close(&s, "qkvreuse_abba") != 0) fails++;
    printf("A0QKVREUSE_ABBA_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* ---------------- A0 combined-best ABBA phase ----------------
 * Direct same-session combined-vs-stock measurement (research
 * 2026-12-17-a0-exit.md sec.5). One host kind only, cloned from
 * a0_qkvreuse_abba_phase (capture arm, validated FARF OFF sequence,
 * boundary snapshots, timing-off controls, fail-closed STOP):
 * arms [stockSeq,optGQ,optGQ,stockSeq] x>=5 blocks, one opt per
 * session. Opt active is shape-selected for kind=abba (cal -> 8
 * p8GQ; synth2 -> 0 seqGQ) and forced to 8 for kind=abba_p8
 * (contextual synth2 p8GQ). FARF validated-off sequence is applied
 * on BOTH shapes (synth2 included, unlike the qkvreuse precedent's
 * cal-only validation); any setter validation failure stops the
 * session before tokens. Capture-arm oracle failures are published
 * on A0GRAPH_ORACLE and separated by the runner/analyzer (no exceptions,
 * ever); any Tier-3 failure on a measured arm stops fail-closed
 * (A0COMBINED_STOP, no reset/retry, session discarded). Zero DSP
 * source change: bits 12+13 (+pool wire flags) compose per token
 * in graph_replay_arm. */
static void a0_combined_config_print(uint32_t mode,
                                     const struct sc2_arena_header *hdr,
                                     uint64_t arena_size, int is_cal,
                                     uint32_t opt_active)
{
    printf("A0COMBINEDCONFIG mode=%u version=%u nl=%u nkv=%u d=%u ffn=%u vocab=%u shape=%s opt_active=%u exp_folds_stock=%u exp_folds_opt=%u sub_one_submit_per_token=1 arena_bytes=%llu\n",
           mode, SC2_VERSION, hdr->n_layer, SC2_N_KV_HEAD, SC2_D_MODEL,
           SC2_FFN_DIM, SC2_VOCAB, is_cal ? "cal" : "synth2", opt_active,
           5u * hdr->n_layer + 1u, 2u * hdr->n_layer + 1u,
           (unsigned long long)arena_size);
}
static int a0_combined_abba_phase(const char *abs_so, uint8_t *base, int fd,
                                  uint64_t arena_size, uint32_t mode,
                                  uint32_t spin_us,
                                  const struct sc2_arena_header *hdr,
                                  sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int blocks = g_a0_combined_blocks > 0 ? g_a0_combined_blocks : 5;
    if (blocks < 5) blocks = 5; /* pre-registered minimum */
    int fails = 0, stop = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int is_cal = a0_cal_shape_ok();
    const int shape_ok = a0_cache_shape_ok(); /* synth2 || cal */
    const uint32_t opt_active = g_a0_combined_kind == 2 ? 8u :
                                (is_cal ? 8u : 0u);
    const char *opt_name = opt_active ? "p8GQ" : "seqGQ";
    g_graph_pool_seen = 0;
    a0_combined_config_print(mode, hdr, arena_size, is_cal, opt_active);
    if (!shape_ok) {
        printf("A0COMBINED_ABBA_FAIL kind=shape_refused mode=%u shape_ok=0 (exit before session_open)\n",
               mode);
        return 1;
    }
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0COMBINED_ABBA session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0COMBINED_ABBA capture_alloc FAIL\n");
        session_close(&s, "combined_abba");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr); /* creates 8 workers */
    /* Validated success-FARF setter, both shapes: default ON ->
     * explicit OFF -> every arm boundary-snapshotted at OFF
     * (resid_snap fails the arm otherwise) -> restore ON at end. */
    {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.created == 8 &&
                 st.lock_errors == 0;
        printf("A0CALFARF kind=default_on mode=%u status=%d farf_on=%u created=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.created,
               st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    if (!stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 1u, &status) == 0 &&
                 st.farf_success_on == 0 && st.lock_errors == 0;
        printf("A0CALFARF kind=setter_off mode=%u status=%d farf_on=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    printf("A0COMBINED_ABBA_BEGIN mode=%u blocks=%d pattern=combined[stockSeq,optGQ,optGQ,stockSeq] timing=on shape=%s opt_active=%u opt_arm=%s combined_kind=%d farf=off_validated boundsnapshots=1\n",
           mode, blocks, is_cal ? "cal" : "synth2", opt_active, opt_name,
           g_a0_combined_kind);
    if (!stop) {   /* stock-seq capture arm (strict oracle) */
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 1; c.do_oracle = 1; c.do_capture = 1;
        c.arm_name = "seq"; c.block = -1; c.seqidx = 0; c.target_active = 0;
        c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2;
        /* Tier-2 verdict is published on A0GRAPH_ORACLE and separated
         * by the runner/analyzer; a capture-only oracle failure does
         * not stop Tier-3 measurement (known signatures preserved
         * verbatim, no exceptions). Any Tier-3 failure on a measured
         * (non-oracle) arm stops fail-closed below. */
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
    }
    for (int b = 0; b < blocks && !stop; b++) {
        for (int si = 0; si < 4 && !stop; si++) {
            struct graph_arm_cfg c;
            memset(&c, 0, sizeof(c));
            const int is_opt = (si == 1 || si == 2);
            /* Combined: stockSeq = flag-clear sequential; opt =
             * bits 12+13 at the session opt_active (8 cal/context,
             * 0 synth2 primary). */
            c.active = is_opt ? opt_active : 0u;
            c.timing_on = 1;
            c.gateup = is_opt ? 1 : 0;
            c.qkvreuse = is_opt ? 1 : 0;
            c.arm_name = is_opt ? opt_name : "seq";
            c.block = b; c.seqidx = si; c.target_active = (int)opt_active;
            c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2;
            int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
            fails += r;
            if (r > 0) {
                stop = 1;
                printf("A0COMBINED_STOP kind=abba_arm mode=%u active=%u block=%d seqidx=%d arm=%s gateup=%d qkvreuse=%d arm_fails=%d (no reset/retry; session discarded)\n",
                       mode, c.active, b, si, c.arm_name, c.gateup,
                       c.qkvreuse, r);
            }
        }
    }
    /* Timing-off control arms: stockSeq vs opt (same session). */
    for (int si = 0; si < 2 && !stop; si++) {
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        const int is_opt = (si == 1);
        c.active = is_opt ? opt_active : 0u;
        c.timing_on = 0;
        c.gateup = is_opt ? 1 : 0;
        c.qkvreuse = is_opt ? 1 : 0;
        c.arm_name = is_opt ? opt_name : "seq";
        c.block = -2; c.seqidx = si; c.target_active = (int)opt_active;
        c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2;
        int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
        fails += r;
        if (r > 0) {
            stop = 1;
            printf("A0COMBINED_STOP kind=timingoff_arm mode=%u active=%u seqidx=%d arm=%s gateup=%d qkvreuse=%d arm_fails=%d (no reset/retry; session discarded)\n",
                   mode, c.active, si, c.arm_name, c.gateup, c.qkvreuse, r);
        }
    }
    if (!stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 2u, &status) == 0 &&
                 st.farf_success_on == 1 && st.lock_errors == 0 && st.fault == 0;
        printf("A0CALFARF kind=setter_restore_on mode=%u status=%d farf_on=%u lock_errors=%u fault=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors,
               st.fault, ok);
        if (!ok) fails++;
    }
    if (!stop) fails += graph_lock_stats(&s, base, "combined_abba_post", NULL);
    if (session_close(&s, "combined_abba") != 0) fails++;
    printf("A0COMBINED_ABBA_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* ---------------- A0 VT-UP1D gate + ABBA phases ----------------
 * Gate: stock-seq capture (oracle) + single VT arm (seqVT/p8VT),
 * Tier-3 bitwise vs capture over ALL stages incl. up (the DSP bulk
 * drain materializes DDR up; no exemption), cache_counts=1 on both
 * arms; seq gate adds graph_guard_probes, p8 gate adds lock delta.
 * ABBA: cloned from the combined phase (validated FARF OFF on both
 * shapes, boundary snapshots, timing-off controls, fail-closed
 * STOP) with active-matched brackets [stockA, VTA, VTA, stockA]
 * (A = opt_active selected by kind), so the paired VT delta is
 * isolated at the same active; the capture arm is stock-seq. */
static void a0_vtout_config_print(uint32_t mode,
                                  const struct sc2_arena_header *hdr,
                                  uint64_t arena_size, int is_cal,
                                  uint32_t opt_active)
{
    printf("A0VTOUTCONFIG mode=%u version=%u nl=%u nkv=%u d=%u ffn=%u vocab=%u shape=%s opt_active=%u exp_folds=%u exp_pops_stock=%u exp_pops_opt=%u sub_one_submit_per_token=1 arena_bytes=%llu\n",
           mode, SC2_VERSION, hdr->n_layer, SC2_N_KV_HEAD, SC2_D_MODEL,
           SC2_FFN_DIM, SC2_VOCAB, is_cal ? "cal" : "synth2", opt_active,
           5u * hdr->n_layer + 1u,
           8u * (7u * hdr->n_layer + 1u),
           8u * (7u * hdr->n_layer + 1u) - 7u * hdr->n_layer,
           (unsigned long long)arena_size);
}
static int a0_vtout_gate_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk,
                               int active_gate)
{
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int is_cal = a0_cal_shape_ok();
    g_graph_pool_seen = 0;
    a0_vtout_config_print(mode, hdr, arena_size, is_cal,
                          (uint32_t)active_gate);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0VTOUT_GATE kind=%s session_open FAIL\n",
               active_gate ? "p8" : "seq");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0VTOUT_GATE capture_alloc FAIL\n");
        session_close(&s, "vtout_gate");
        return 1;
    }
    if (active_gate > 0) fails += graph_warmup_raw(&s, base, hdr);
    {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1; cfg.do_oracle = 1;
        cfg.do_capture = 1; cfg.arm_name = "seq";
        cfg.block = -1; cfg.seqidx = 0; cfg.target_active = active_gate;
        cfg.cache_counts = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    uint32_t lock_before = 0, lock_after = 0;
    if (active_gate > 0)
        fails += graph_lock_stats(&s, base, "vtout_gate_before", &lock_before);
    {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = (uint32_t)active_gate; cfg.timing_on = 1;
        cfg.arm_name = active_gate ? "p8VT" : "seqVT";
        cfg.block = -1; cfg.seqidx = 1; cfg.target_active = active_gate;
        cfg.cache_counts = 1;
        cfg.vtout = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    if (active_gate > 0) {
        fails += graph_lock_stats(&s, base, "vtout_gate_after", &lock_after);
        if (lock_after != lock_before) fails++;
        printf("A0GRAPHLOCKDELTA mode=%u active=%d before=%u after=%u delta_ok=%d\n",
               mode, active_gate, lock_before, lock_after,
               lock_after == lock_before);
    } else {
        fails += graph_guard_probes(&s, base, hdr);
    }
    if (session_close(&s, active_gate ? "vtout_gate" : "vtout_seq") != 0)
        fails++;
    printf("A0VTOUT_GATE kind=%s mode=%u active=%d arm=%s desc_table_builds=%llu fails=%d verdict=%s\n",
           active_gate ? "p8" : "seq", mode, active_gate,
           active_gate ? "p8VT" : "seqVT",
           (unsigned long long)g_desc_table_builds, fails,
           fails ? "FAIL" : "PASS");
    graph_capture_free(&cap);
    return fails;
}
static int a0_vtout_abba_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int blocks = g_a0_vtout_blocks > 0 ? g_a0_vtout_blocks : 5;
    if (blocks < 5) blocks = 5; /* pre-registered minimum */
    int fails = 0, stop = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int is_cal = a0_cal_shape_ok();
    const int shape_ok = a0_cache_shape_ok(); /* synth2 || cal */
    const uint32_t opt_active =
        g_a0_vtout_kind == 5 ? 8u : g_a0_vtout_kind == 4 ? 0u :
        (is_cal ? 8u : 0u);
    const char *opt_name = opt_active ? "p8VT" : "seqVT";
    const char *stock_name = opt_active ? "p8" : "seq";
    g_graph_pool_seen = 0;
    a0_vtout_config_print(mode, hdr, arena_size, is_cal, opt_active);
    if (!shape_ok) {
        printf("A0VTOUT_ABBA_FAIL kind=shape_refused mode=%u shape_ok=0 (exit before session_open)\n",
               mode);
        return 1;
    }
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0VTOUT_ABBA session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0VTOUT_ABBA capture_alloc FAIL\n");
        session_close(&s, "vtout_abba");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr); /* creates 8 workers */
    {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.created == 8 &&
                 st.lock_errors == 0;
        printf("A0CALFARF kind=default_on mode=%u status=%d farf_on=%u created=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.created,
               st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    if (!stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 1u, &status) == 0 &&
                 st.farf_success_on == 0 && st.lock_errors == 0;
        printf("A0CALFARF kind=setter_off mode=%u status=%d farf_on=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    printf("A0VTOUT_ABBA_BEGIN mode=%u blocks=%d pattern=vtout[stock,optVT,optVT,stock] timing=on shape=%s opt_active=%u opt_arm=%s stock_arm=%s vtout_kind=%d farf=off_validated boundsnapshots=1 cache_counts=1\n",
           mode, blocks, is_cal ? "cal" : "synth2", opt_active, opt_name,
           stock_name, g_a0_vtout_kind);
    if (!stop) {   /* stock-seq capture arm (strict oracle) */
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 1; c.do_oracle = 1; c.do_capture = 1;
        c.arm_name = "seq"; c.block = -1; c.seqidx = 0; c.target_active = (int)opt_active;
        c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; c.cache_counts = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
    }
    for (int b = 0; b < blocks && !stop; b++) {
        for (int si = 0; si < 4 && !stop; si++) {
            struct graph_arm_cfg c;
            memset(&c, 0, sizeof(c));
            const int is_opt = (si == 1 || si == 2);
            c.active = opt_active;
            c.timing_on = 1;
            c.vtout = is_opt ? 1 : 0;
            c.arm_name = is_opt ? opt_name : stock_name;
            c.block = b; c.seqidx = si; c.target_active = (int)opt_active;
            c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; c.cache_counts = 1;
            int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
            fails += r;
            if (r > 0) {
                stop = 1;
                printf("A0VTOUT_STOP kind=abba_arm mode=%u active=%u block=%d seqidx=%d arm=%s vtout=%d arm_fails=%d (no reset/retry; session discarded)\n",
                       mode, c.active, b, si, c.arm_name, c.vtout, r);
            }
        }
    }
    for (int si = 0; si < 2 && !stop; si++) {
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        const int is_opt = (si == 1);
        c.active = opt_active;
        c.timing_on = 0;
        c.vtout = is_opt ? 1 : 0;
        c.arm_name = is_opt ? opt_name : stock_name;
        c.block = -2; c.seqidx = si; c.target_active = (int)opt_active;
        c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; c.cache_counts = 1;
        int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
        fails += r;
        if (r > 0) {
            stop = 1;
            printf("A0VTOUT_STOP kind=timingoff_arm mode=%u active=%u seqidx=%d arm=%s vtout=%d arm_fails=%d (no reset/retry; session discarded)\n",
                   mode, c.active, si, c.arm_name, c.vtout, r);
        }
    }
    if (!stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 2u, &status) == 0 &&
                 st.farf_success_on == 1 && st.lock_errors == 0 && st.fault == 0;
        printf("A0CALFARF kind=setter_restore_on mode=%u status=%d farf_on=%u lock_errors=%u fault=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors,
               st.fault, ok);
        if (!ok) fails++;
    }
    if (!stop) fails += graph_lock_stats(&s, base, "vtout_abba_post", NULL);
    if (session_close(&s, "vtout_abba") != 0) fails++;
    printf("A0VTOUT_ABBA_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* DEFER-UP1 phases (seq only; pooled refused DSP-side and by design
 * here -- no pooled arm exists in this file for defer). Gate: stock
 * capture (oracle) + seqDEFER arm + guard probes. ABBA: three-arm
 * palindromic [stock, seqDEFER, seqVT, seqVT, seqDEFER, stock] x>=5
 * blocks (seqidx 0..5), stock-seq capture first, FARF OFF validated
 * + restoration checked, boundary snapshots every arm,
 * cache_counts=1, timing-off stock/DEFER/VT triple last. */
static void a0_defer_config_print(uint32_t mode,
                                  const struct sc2_arena_header *hdr,
                                  uint64_t arena_size, int is_cal)
{
    printf("A0DEFERCONFIG mode=%u version=%u nl=%u nkv=%u d=%u ffn=%u vocab=%u shape=%s opt_active=0 exp_folds=%u exp_pops_stock=%u exp_pops_defer=%u exp_pops_vt=%u sub_one_submit_per_token=1 arena_bytes=%llu\n",
           mode, SC2_VERSION, hdr->n_layer, SC2_N_KV_HEAD, SC2_D_MODEL,
           SC2_FFN_DIM, SC2_VOCAB, is_cal ? "cal" : "synth2",
           5u * hdr->n_layer + 1u,
           8u * (7u * hdr->n_layer + 1u),
           8u * (7u * hdr->n_layer + 1u),
           8u * (7u * hdr->n_layer + 1u) - 7u * hdr->n_layer,
           (unsigned long long)arena_size);
}
static int a0_defer_gate_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int is_cal = a0_cal_shape_ok();
    g_graph_pool_seen = 0;
    a0_defer_config_print(mode, hdr, arena_size, is_cal);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0DEFER_GATE kind=seq session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0DEFER_GATE capture_alloc FAIL\n");
        session_close(&s, "defer_gate");
        return 1;
    }
    {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1; cfg.do_oracle = 1;
        cfg.do_capture = 1; cfg.arm_name = "seq";
        cfg.block = -1; cfg.seqidx = 0; cfg.target_active = 0;
        cfg.cache_counts = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    {
        struct graph_arm_cfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.active = 0; cfg.timing_on = 1;
        cfg.arm_name = "seqDEFER";
        cfg.block = -1; cfg.seqidx = 1; cfg.target_active = 0;
        cfg.cache_counts = 1;
        cfg.defer = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &cfg);
    }
    fails += graph_guard_probes(&s, base, hdr);
    if (session_close(&s, "defer_gate") != 0)
        fails++;
    printf("A0DEFER_GATE kind=seq mode=%u active=0 arm=seqDEFER desc_table_builds=%llu fails=%d verdict=%s\n",
           mode, (unsigned long long)g_desc_table_builds, fails,
           fails ? "FAIL" : "PASS");
    graph_capture_free(&cap);
    return fails;
}
static int a0_defer_abba_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int blocks = g_a0_defer_blocks > 0 ? g_a0_defer_blocks : 5;
    if (blocks < 5) blocks = 5; /* pre-registered minimum */
    int fails = 0, stop = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int is_cal = a0_cal_shape_ok();
    const int shape_ok = a0_cache_shape_ok(); /* synth2 || cal */
    g_graph_pool_seen = 0;
    a0_defer_config_print(mode, hdr, arena_size, is_cal);
    if (!shape_ok) {
        printf("A0DEFER_ABBA_FAIL kind=shape_refused mode=%u shape_ok=0 (exit before session_open)\n",
               mode);
        return 1;
    }
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0DEFER_ABBA session_open FAIL\n");
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0DEFER_ABBA capture_alloc FAIL\n");
        session_close(&s, "defer_abba");
        return 1;
    }
    fails += graph_warmup_raw(&s, base, hdr); /* creates 8 workers */
    {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.created == 8 &&
                 st.lock_errors == 0;
        printf("A0CALFARF kind=default_on mode=%u status=%d farf_on=%u created=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.created,
               st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    if (!stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 1u, &status) == 0 &&
                 st.farf_success_on == 0 && st.lock_errors == 0;
        printf("A0CALFARF kind=setter_off mode=%u status=%d farf_on=%u lock_errors=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors, ok);
        if (!ok) { fails++; stop = 1; }
    }
    printf("A0DEFER_ABBA_BEGIN mode=%u blocks=%d pattern=defer[stock,seqDEFER,seqVT,seqVT,seqDEFER,stock] timing=on shape=%s opt_active=0 defer_kind=%d farf=off_validated boundsnapshots=1 cache_counts=1\n",
           mode, blocks, is_cal ? "cal" : "synth2", g_a0_defer_kind);
    if (!stop) {   /* stock-seq capture arm (strict oracle) */
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        c.active = 0; c.timing_on = 1; c.do_oracle = 1; c.do_capture = 1;
        c.arm_name = "seq"; c.block = -1; c.seqidx = 0; c.target_active = 0;
        c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; c.cache_counts = 1;
        fails += graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
    }
    for (int b = 0; b < blocks && !stop; b++) {
        for (int si = 0; si < 6 && !stop; si++) {
            struct graph_arm_cfg c;
            memset(&c, 0, sizeof(c));
            const int is_defer = (si == 1 || si == 4);
            const int is_vt = (si == 2 || si == 3);
            c.active = 0;
            c.timing_on = 1;
            c.defer = is_defer ? 1 : 0;
            c.vtout = is_vt ? 1 : 0;
            c.arm_name = is_defer ? "seqDEFER" : (is_vt ? "seqVT" : "seq");
            c.block = b; c.seqidx = si; c.target_active = 0;
            c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; c.cache_counts = 1;
            int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
            fails += r;
            if (r > 0) {
                stop = 1;
                printf("A0DEFER_STOP kind=abba_arm mode=%u active=0 block=%d seqidx=%d arm=%s defer=%d vtout=%d arm_fails=%d (no reset/retry; session discarded)\n",
                       mode, b, si, c.arm_name, c.defer, c.vtout, r);
            }
        }
    }
    for (int si = 0; si < 3 && !stop; si++) {
        struct graph_arm_cfg c;
        memset(&c, 0, sizeof(c));
        const int is_defer = (si == 1);
        const int is_vt = (si == 2);
        c.active = 0;
        c.timing_on = 0;
        c.defer = is_defer ? 1 : 0;
        c.vtout = is_vt ? 1 : 0;
        c.arm_name = is_defer ? "seqDEFER" : (is_vt ? "seqVT" : "seq");
        c.block = -2; c.seqidx = si; c.target_active = 0;
        c.resid_snap = 1; c.farf_on = 0; c.resid_phase = 2; c.cache_counts = 1;
        int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
        fails += r;
        if (r > 0) {
            stop = 1;
            printf("A0DEFER_STOP kind=timingoff_arm mode=%u active=0 seqidx=%d arm=%s defer=%d vtout=%d arm_fails=%d (no reset/retry; session discarded)\n",
                   mode, si, c.arm_name, c.defer, c.vtout, r);
        }
    }
    if (!stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 2u, &status) == 0 &&
                 st.farf_success_on == 1 && st.lock_errors == 0 && st.fault == 0;
        printf("A0CALFARF kind=setter_restore_on mode=%u status=%d farf_on=%u lock_errors=%u fault=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.lock_errors,
               st.fault, ok);
        if (!ok) fails++;
    }
    if (!stop) fails += graph_lock_stats(&s, base, "defer_abba_post", NULL);
    if (session_close(&s, "defer_abba") != 0) fails++;
    printf("A0DEFER_ABBA_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
static int transport_one(struct session *s, uint32_t spin_us, uint64_t *rt_out);
static int graph_pos0_oracle(uint8_t *base, const struct sc2_arena_header *hdr,
                             sliceb_weights_t *Wo, int is_q40,
                             uint32_t dsp_argmax, const char *tag)
{
    cpu_ref_model_t ref;
    if (cpu_ref_init(&ref, Wo, 0)) return 1;
    cpu_ref_step(&ref, SEQ_TOKENS[0], 0);
    metrics_t mm = metrics_of((const float *)(base + hdr->logits_off[0]),
                              ref.logits, SC2_VOCAB);
    double gate = is_q40 ? 0.999 : 0.9999;
    int ok = (mm.cos >= gate && dsp_argmax == (uint32_t)ref.argmax);
    printf("A0GRAPH_LIFE kind=pos0_oracle tag=%s logits_cos=%.8f argmax=%u oracle_argmax=%d gate=%.4f ok=%d\n",
           tag, mm.cos, dsp_argmax, ref.argmax, gate, ok);
    cpu_ref_free(&ref);
    return ok ? 0 : 1;
}
static int a0_graph_life_phase(const char *abs_so, uint8_t *base, int fd,
                               uint64_t arena_size, uint32_t mode,
                               uint32_t spin_us,
                               const struct sc2_arena_header *hdr,
                               sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    /* Session 1: pooled token -> fault-inject -> reset/retry refused. */
    {
        arena_fill(base, hdr, W0, wqblk);
        struct session s;
        if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
            printf("A0GRAPH_LIFE kind=fault_session_open FAIL\n");
            return fails + 1;
        }
        g_graph_pool_seen = 0;
        fails += graph_warmup_raw(&s, base, hdr);
        struct sc2_req req; struct sc2_rsp rsp; uint64_t rt = 0;
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_SUBMIT_TOKEN;
        req.flags = SC2_FLAG_A0_TIMING | SC2_GRAPH_POOL_FLAGS(2);
        req.token = (uint32_t)SEQ_TOKENS[0]; req.pos = 0;
        int src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, &rt);
        int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
        const uint32_t expect_gemvs = (uint32_t)(7 * (int)hdr->n_layer + 1);
        int ok = (src == 0 && rsp.status == SC2_ST_OK && ident == 1 &&
                  rsp.a0_pool_reserved2 == expect_gemvs &&
                  pool_summary_active(rsp.a0_reserved0) == 2);
        printf("A0GRAPH_LIFE kind=pooled_token_before_fault mode=%u status=%d aux=%u identity_ok=%d gemv_count=%u expect=%u pairs=%u ok=%d\n",
               mode, (int)rsp.status, rsp.aux, ident,
               rsp.a0_pool_reserved2, expect_gemvs, rsp.a0_pool_reserved1, ok);
        if (!ok) fails++;
        if (ok) fails += graph_pos0_oracle(base, hdr, W0, is_q40, rsp.argmax, "pooled_before_fault");
        /* fault-inject latches terminal */
        memset(&req, 0, sizeof(req)); req.op = SC2_OP_FAULT_INJECT;
        src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, NULL);
        ok = (src == 0 && rsp.status == SC2_ST_FAULT_TERMINAL);
        printf("A0GRAPH_LIFE kind=fault_inject status=%d expect=%d ok=%d\n",
               (int)rsp.status, SC2_ST_FAULT_TERMINAL, ok);
        if (!ok) fails++;
        uint64_t tok_before = rsp.tokens_done;
        /* no GRAPH_RESET and no retry on a faulted session */
        static const struct { const char *kind; uint32_t op, flags; } refused[3] = {
            { "reset_after_fault", SC2_OP_GRAPH_RESET, 0u },
            { "pooled_submit_after_fault", SC2_OP_SUBMIT_TOKEN,
              SC2_FLAG_A0_TIMING | SC2_GRAPH_POOL_FLAGS(2) },
            { "seq_submit_after_fault", SC2_OP_SUBMIT_TOKEN, SC2_FLAG_A0_TIMING },
        };
        for (int i = 0; i < 3; i++) {
            memset(&req, 0, sizeof(req));
            req.op = refused[i].op; req.flags = refused[i].flags;
            req.token = (uint32_t)SEQ_TOKENS[0]; req.pos = 0;
            src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, NULL);
            ok = (src == 0 && rsp.status == SC2_ST_FAULT_TERMINAL &&
                  rsp.tokens_done == tok_before);
            printf("A0GRAPH_LIFE kind=%s status=%d expect=%d tokens_done=%llu expect_tokens=%llu ok=%d\n",
                   refused[i].kind, (int)rsp.status, SC2_ST_FAULT_TERMINAL,
                   (unsigned long long)rsp.tokens_done,
                   (unsigned long long)tok_before, ok);
            if (!ok) fails++;
        }
        if (session_close(&s, "graph_life_fault") != 0) fails++;
        else printf("A0GRAPH_LIFE kind=fault_session_close ok=1\n");
    }
    /* Session 2: reopen on a freshly filled arena (pos0 vs oracle). */
    {
        arena_fill(base, hdr, W0, wqblk);
        struct session s;
        if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
            printf("A0GRAPH_LIFE kind=reopen_open FAIL\n");
            fails++;
        } else {
            struct sc2_req req; struct sc2_rsp rsp;
            memset(&req, 0, sizeof(req));
            req.op = SC2_OP_SUBMIT_TOKEN; req.flags = SC2_FLAG_A0_TIMING;
            req.token = (uint32_t)SEQ_TOKENS[0]; req.pos = 0;
            int src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, NULL);
            int ok = (src == 0 && rsp.status == SC2_ST_OK &&
                      rsp_pool_fields_zero(&rsp));
            printf("A0GRAPH_LIFE kind=reopen_seq_pos0 status=%d pool_zero=%d ok=%d\n",
                   (int)rsp.status, rsp_pool_fields_zero(&rsp), ok);
            if (!ok) fails++;
            else fails += graph_pos0_oracle(base, hdr, W0, is_q40, rsp.argmax, "reopen");
            if (session_close(&s, "graph_life_reopen") != 0) fails++;
        }
    }
    /* Session 3: RAW partial-create latches pool_failed; a pooled graph
     * token then fails loudly (GEMV_BAD aux=22, no count, sentinel
     * argmax) while the sequential graph in the same session still works. */
    {
        struct pool_case pc;
        arena_fill(base, hdr, W0, wqblk);
        if (pool_stage_case(base, hdr, 0, &pc) != 0) {
            pool_free_case(&pc);
            printf("A0GRAPH_LIFE kind=partial_stage FAIL\n");
            fails++;
        } else {
            struct session s;
            if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
                printf("A0GRAPH_LIFE kind=partial_open FAIL\n");
                fails++;
            } else {
                struct sc2_rsp rsp; uint64_t rt = 0;
                memset(base + hdr->raw_out_off, 0xAB, (size_t)pc.R * 4);
                hc_note_arena_write((uint64_t)pc.R * 4);
                int src = run_raw_a0(&s, hdr, mode, pc.R, pc.K, 0, 0.0f, &rsp, &rt, 1);
                int v = (src == 0 && rsp.status == SC2_ST_OK) ?
                        pool_count_outcome(base, hdr, pc.R, &pc, 1) : -1;
                int ok = (src == 0 && rsp.status == SC2_ST_OK && v == 0);
                printf("A0GRAPH_LIFE kind=partial_seq_raw_baseline status=%d ok=%d\n",
                       (int)rsp.status, ok);
                if (!ok) fails++;
                memset(base + hdr->raw_out_off, 0xAB, (size_t)pc.R * 4);
                hc_note_arena_write((uint64_t)pc.R * 4);
                src = run_raw_pool(&s, mode, pc.R, pc.K, 2,
                                   SC2_A0_POOL_PROBE_FAIL_CREATE_AT(1), 1, &rsp, &rt);
                ok = (src == 0 && rsp.status == SC2_ST_GEMV_BAD && rsp.aux == 22 &&
                      pool_summary_created(rsp.a0_reserved0) == 1);
                printf("A0GRAPH_LIFE kind=partial_create_raw status=%d aux=%u expect_aux=22 created=%u ok=%d\n",
                       (int)rsp.status, rsp.aux,
                       pool_summary_created(rsp.a0_reserved0), ok);
                if (!ok) fails++;
                /* pooled graph token must fail at the first GEMV */
                struct sc2_req req;
                memset(&req, 0, sizeof(req));
                req.op = SC2_OP_SUBMIT_TOKEN;
                req.flags = SC2_FLAG_A0_TIMING | SC2_GRAPH_POOL_FLAGS(2);
                req.token = (uint32_t)SEQ_TOKENS[0]; req.pos = 0;
                src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, &rt);
                ok = (src == 0 && rsp.status == SC2_ST_GEMV_BAD && rsp.aux == 22 &&
                      rsp.argmax == 0xFFFFFFFFu && rsp.a0_pool_reserved2 == 0 &&
                      pool_summary_active(rsp.a0_reserved0) == 2 &&
                      pool_summary_created(rsp.a0_reserved0) == 1);
                printf("A0GRAPH_LIFE kind=partial_create_graph status=%d aux=%u expect_aux=22 argmax=0x%x gemv_count=%u summary_active=%u summary_created=%u ok=%d\n",
                       (int)rsp.status, rsp.aux, rsp.argmax,
                       rsp.a0_pool_reserved2,
                       pool_summary_active(rsp.a0_reserved0),
                       pool_summary_created(rsp.a0_reserved0), ok);
                if (!ok) fails++;
                /* sequential graph unaffected in the same session */
                memset(&req, 0, sizeof(req));
                req.op = SC2_OP_SUBMIT_TOKEN; req.flags = SC2_FLAG_A0_TIMING;
                req.token = (uint32_t)SEQ_TOKENS[0]; req.pos = 0;
                src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, &rt);
                ok = (src == 0 && rsp.status == SC2_ST_OK &&
                      rsp_pool_fields_zero(&rsp));
                printf("A0GRAPH_LIFE kind=partial_seq_graph_after status=%d pool_zero=%d ok=%d\n",
                       (int)rsp.status, rsp_pool_fields_zero(&rsp), ok);
                if (!ok) fails++;
                else fails += graph_pos0_oracle(base, hdr, W0, is_q40, rsp.argmax, "partial_seq_after");
                if (session_close(&s, "graph_life_partial") != 0) fails++;
                struct sc2_pool_stats st;
                if (pool_read_stats_bytes(base, &st) != 0 ||
                    !pool_print_stats("life_partial_post", mode, &st, 1, 1, 0, 0)) {
                    printf("A0GRAPH_LIFE kind=partial_post_stats FAIL\n");
                    fails++;
                }
            }
            pool_free_case(&pc);
        }
    }
    /* x20 open/close (transport token per session; arena content is
     * transport-invariant and session_init revalidates the header). */
    {
        int done = 0;
        for (int i = 0; i < 20; i++) {
            struct session s;
            if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
                printf("A0GRAPH_LIFE kind=open_close_x20 FAIL iter=%d open\n", i);
                fails++; break;
            }
            uint64_t rt = 0;
            if (transport_one(&s, spin_us, &rt) != 0) {
                printf("A0GRAPH_LIFE kind=open_close_x20 FAIL iter=%d transport\n", i);
                fails++;
                if (session_close(&s, "graph_life_x20") != 0) fails++;
                break;
            }
            if (session_close(&s, "graph_life_x20") != 0) { fails++; break; }
            done++;
        }
        printf("A0GRAPH_LIFE kind=open_close_x20 done=%d/20 fails_so_far=%d\n", done, fails);
        if (done != 20) fails++;
    }
    printf("A0GRAPH_LIFE_DONE mode=%u fails=%d\n", mode, fails);
    return fails;
}

/* A0-residual debug spot-checks (own fresh process; never inside
 * gate/perf arms): default-ON snapshot, setter OFF/ON, BAD_ARG on
 * flags>2, direct cleared-bitmap read after GRAPH_RESET, one pooled
 * pos0 token vs oracle, then fault-inject -> setter/stats/reset/
 * submit all FAULT_TERMINAL with tokens_done unchanged -> quit ->
 * reopen (fresh session reports farf ON again). */
static int a0_resid_debug_phase(const char *abs_so, uint8_t *base, int fd,
                                uint64_t arena_size, uint32_t mode,
                                uint32_t spin_us,
                                const struct sc2_arena_header *hdr,
                                sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int fails = 0;
    const int is_q40 = (mode == SC2_MODE_Q40);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0RESIDDEBUG kind=session_open FAIL\n");
        return 1;
    }
    g_graph_pool_seen = 0;
    fails += graph_warmup_raw(&s, base, hdr);
    struct sc2_pool_stats st;
    memset(&st, 0, sizeof(st));
    int32_t status = 0;
    int ok = (pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
              st.farf_success_on == 1 && st.created == 8 && st.lock_errors == 0);
    printf("A0RESIDDEBUG kind=initial_on mode=%u status=%d farf_on=%u created=%u lock_errors=%u ok=%d\n",
           mode, (int)status, st.farf_success_on, st.created, st.lock_errors, ok);
    if (!ok) fails++;
    ok = (pool_query_stats_flags(&s, base, &st, 1u, &status) == 0 &&
          st.farf_success_on == 0);
    printf("A0RESIDDEBUG kind=setter_off status=%d farf_on=%u ok=%d\n",
           (int)status, st.farf_success_on, ok);
    if (!ok) fails++;
    int badrc = pool_query_stats_flags(&s, base, &st, 3u, &status);
    ok = (badrc != 0 && status == SC2_ST_BAD_ARG);
    printf("A0RESIDDEBUG kind=setter_badarg status=%d expect=%d ok=%d\n",
           (int)status, SC2_ST_BAD_ARG, ok);
    if (!ok) fails++;
    ok = (pool_query_stats_flags(&s, base, &st, 2u, &status) == 0 &&
          st.farf_success_on == 1);
    printf("A0RESIDDEBUG kind=setter_on status=%d farf_on=%u ok=%d\n",
           (int)status, st.farf_success_on, ok);
    if (!ok) fails++;
    {   /* direct cleared-bitmap check after GRAPH_RESET (mapped arena) */
        uint64_t tok_dummy = 0;
        fails += graph_reset_packet(&s, "resid_debug", &tok_dummy);
        const struct sc2_kv_block *tab =
            (const struct sc2_kv_block *)(base + hdr->kv_table_off);
        int bitmap_bad = 0;
        for (uint32_t bi = 0; bi < hdr->n_kv_blocks; bi++)
            if (tab[bi].bitmap != 0) bitmap_bad++;
        ok = (bitmap_bad == 0);
        printf("A0RESIDDEBUG kind=bitmap_after_reset bitmap_bad=%d ok=%d\n",
               bitmap_bad, ok);
        if (!ok) fails++;
    }
    {   /* one pooled pos0 token with the toggle back ON */
        struct sc2_req req; struct sc2_rsp rsp; uint64_t rt = 0;
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_SUBMIT_TOKEN;
        req.flags = SC2_FLAG_A0_TIMING | SC2_GRAPH_POOL_FLAGS(1);
        req.token = (uint32_t)SEQ_TOKENS[0]; req.pos = 0;
        int src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, &rt);
        int ident = rsp.a0_timing_on ? a0_identity_ok(&rsp) : 0;
        const uint32_t expect_gemvs = (uint32_t)(7 * (int)hdr->n_layer + 1);
        ok = (src == 0 && rsp.status == SC2_ST_OK && ident == 1 &&
              rsp.a0_pool_reserved2 == expect_gemvs);
        printf("A0RESIDDEBUG kind=pooled_pos0_on status=%d aux=%u identity_ok=%d gemv_count=%u expect=%u ok=%d\n",
               (int)rsp.status, rsp.aux, ident, rsp.a0_pool_reserved2,
               expect_gemvs, ok);
        if (!ok) fails++;
        else fails += graph_pos0_oracle(base, hdr, W0, is_q40, rsp.argmax, "resid_debug_on");
        ok = (pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
              st.farf_success_on == 1 && st.lock_errors == 0);
        printf("A0RESIDDEBUG kind=after_token_on status=%d farf_on=%u lock_errors=%u ok=%d\n",
               (int)status, st.farf_success_on, st.lock_errors, ok);
        if (!ok) fails++;
    }
    {   /* fault gate covers the setter too (automatically, by op) */
        struct sc2_req req; struct sc2_rsp rsp;
        memset(&req, 0, sizeof(req)); req.op = SC2_OP_FAULT_INJECT;
        int src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, NULL);
        ok = (src == 0 && rsp.status == SC2_ST_FAULT_TERMINAL);
        printf("A0RESIDDEBUG kind=fault_inject status=%d expect=%d ok=%d\n",
               (int)rsp.status, SC2_ST_FAULT_TERMINAL, ok);
        if (!ok) fails++;
        uint64_t tok_before = rsp.tokens_done;
        static const struct { const char *kind; uint32_t op, flags; } refused[4] = {
            { "setter_off_after_fault", SC2_OP_POOL_STATS, 1u },
            { "stats_after_fault", SC2_OP_POOL_STATS, 0u },
            { "reset_after_fault", SC2_OP_GRAPH_RESET, 0u },
            { "pooled_submit_after_fault", SC2_OP_SUBMIT_TOKEN,
              SC2_FLAG_A0_TIMING | SC2_GRAPH_POOL_FLAGS(1) },
        };
        for (int i = 0; i < 4; i++) {
            memset(&req, 0, sizeof(req));
            req.op = refused[i].op; req.flags = refused[i].flags;
            req.token = (uint32_t)SEQ_TOKENS[0]; req.pos = 0;
            src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, NULL);
            ok = (src == 0 && rsp.status == SC2_ST_FAULT_TERMINAL &&
                  rsp.tokens_done == tok_before);
            printf("A0RESIDDEBUG kind=%s status=%d expect=%d tokens_done=%llu expect_tokens=%llu ok=%d\n",
                   refused[i].kind, (int)rsp.status, SC2_ST_FAULT_TERMINAL,
                   (unsigned long long)rsp.tokens_done,
                   (unsigned long long)tok_before, ok);
            if (!ok) fails++;
        }
    }
    if (session_close(&s, "resid_debug_fault") != 0) fails++;
    else printf("A0RESIDDEBUG kind=fault_session_close ok=1\n");
    {   /* reopen: fresh session defaults the toggle ON again */
        arena_fill(base, hdr, W0, wqblk);
        struct session s2;
        if (session_open(&s2, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
            printf("A0RESIDDEBUG kind=reopen_open FAIL\n");
            fails++;
        } else {
            uint64_t rt = 0;
            int tok_ok = (transport_one(&s2, spin_us, &rt) == 0);
            ok = tok_ok &&
                 pool_query_stats_flags(&s2, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.created == 0;
            printf("A0RESIDDEBUG kind=reopen_default_on transport_ok=%d status=%d farf_on=%u created=%u ok=%d\n",
                   tok_ok, (int)status, st.farf_success_on, st.created, ok);
            if (!ok) fails++;
            if (session_close(&s2, "resid_debug_reopen") != 0) fails++;
        }
    }
    {   /* Natural mid-token guard-class fault latch (both modes):
         * fresh session, GRAPH_RESET, then pooled pos=1 WITHOUT pos0.
         * Layer-0 Q/K/V complete (3 pooled GEMVs), kv_append sets KV
         * bitmap bit1 (row mutated), attention returns SC2_ST_KV_TYPE
         * because bit0 is missing; pool_agg_count>0 => terminal latch.
         * The subsequent GRAPH_RESET must answer FAULT_TERMINAL (no
         * retry, close). Not pos0->1 and not an artificial fault. */
        struct session sk;
        arena_fill(base, hdr, W0, wqblk);
        if (session_open(&sk, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
            printf("A0RESIDDEBUG kind=kvtype_missing_bit0_open FAIL\n");
            fails++;
        } else {
            g_graph_pool_seen = 0;
            uint64_t tok_done = 0;
            fails += graph_reset_packet(&sk, "resid_debug_kvtype", &tok_done);
            struct sc2_req kreq; struct sc2_rsp krsp; uint64_t krt = 0;
            memset(&kreq, 0, sizeof(kreq));
            kreq.op = SC2_OP_SUBMIT_TOKEN;
            kreq.flags = SC2_FLAG_A0_TIMING | SC2_GRAPH_POOL_FLAGS(1);
            kreq.token = (uint32_t)SEQ_TOKENS[1]; kreq.pos = 1;
            int ksrc = sync_packet(&sk, &kreq, 1, 0, 0, sk.spin_us, &krsp, &krt);
            uint32_t bmp0 = 0xFFFFFFFFu;
            int bitmap_ok = 0;
            if (ksrc == 0) {
                const struct sc2_kv_block *ktab =
                    (const struct sc2_kv_block *)(base + hdr->kv_table_off);
                if (hdr->n_kv_blocks > 0) bmp0 = ktab[0].bitmap;
                bitmap_ok = ((bmp0 & 1u) == 0u && (bmp0 & (1u << 1)) != 0u) ? 1 : 0;
            }
            int kok = (ksrc == 0 && krsp.status == SC2_ST_KV_TYPE &&
                       krsp.aux == (uint32_t)(-SC2_ST_KV_TYPE) &&
                       krsp.a0_pool_reserved2 == 3u &&
                       krsp.a0_timing_on == 1 && bitmap_ok == 1);
            printf("A0RESIDDEBUG kind=kvtype_missing_bit0 status=%d expect=%d aux=%u gemv_count=%u expect_gemvs=3 bitmap0=0x%x bit0_clear_bit1_set=%d ok=%d\n",
                   (int)krsp.status, SC2_ST_KV_TYPE, krsp.aux,
                   krsp.a0_pool_reserved2, bmp0, bitmap_ok, kok);
            if (!kok) fails++;
            memset(&kreq, 0, sizeof(kreq));
            kreq.op = SC2_OP_GRAPH_RESET; kreq.flags = 0;
            ksrc = sync_packet(&sk, &kreq, 1, 0, 0, sk.spin_us, &krsp, NULL);
            kok = (ksrc == 0 && krsp.status == SC2_ST_FAULT_TERMINAL);
            printf("A0RESIDDEBUG kind=kvtype_reset_after_fault status=%d expect=%d ok=%d\n",
                   (int)krsp.status, SC2_ST_FAULT_TERMINAL, kok);
            if (!kok) fails++;
            if (session_close(&sk, "resid_debug_kvtype") != 0) fails++;
            else printf("A0RESIDDEBUG kind=kvtype_session_close ok=1\n");
        }
    }
    {   /* Separate genuine preflight guard refusal (0 pooled GEMVs)
         * stays non-terminal: GRAPH_RESET in the same session succeeds. */
        struct session sg;
        arena_fill(base, hdr, W0, wqblk);
        if (session_open(&sg, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
            printf("A0RESIDDEBUG kind=preflight_guard_open FAIL\n");
            fails++;
        } else {
            g_graph_pool_seen = 0;
            uint64_t tok_done = 0;
            fails += graph_reset_packet(&sg, "resid_debug_preflight_guard", &tok_done);
            struct sc2_req greq; struct sc2_rsp grsp;
            memset(&greq, 0, sizeof(greq));
            greq.op = SC2_OP_SUBMIT_TOKEN;
            greq.flags = SC2_GRAPH_POOL_FLAGS(1) | SC2_FLAG_TRANSPORT_ONLY;
            greq.token = (uint32_t)SEQ_TOKENS[0]; greq.pos = 0;
            int gsrc = sync_packet(&sg, &greq, 1, 0, 0, sg.spin_us, &grsp, NULL);
            int gok = (gsrc == 0 && grsp.status == SC2_ST_MODE_GUARD);
            printf("A0RESIDDEBUG kind=preflight_guard_refusal status=%d expect=%d ok=%d\n",
                   (int)grsp.status, SC2_ST_MODE_GUARD, gok);
            if (!gok) fails++;
            memset(&greq, 0, sizeof(greq));
            greq.op = SC2_OP_GRAPH_RESET; greq.flags = 0;
            gsrc = sync_packet(&sg, &greq, 1, 0, 0, sg.spin_us, &grsp, NULL);
            gok = (gsrc == 0 && grsp.status == SC2_ST_OK);
            printf("A0RESIDDEBUG kind=preflight_guard_reset status=%d expect=%d ok=%d\n",
                   (int)grsp.status, SC2_ST_OK, gok);
            if (!gok) fails++;
            if (session_close(&sg, "resid_debug_preflight_guard") != 0) fails++;
        }
    }
    {   /* Separate genuine preflight create refusal (RAW partial
         * create injection -> pool_failed, pooled graph token fails
         * GEMV_BAD aux=22 with gemv_count=0) stays non-terminal:
         * GRAPH_RESET still succeeds in the same session. */
        struct pool_case pc2;
        arena_fill(base, hdr, W0, wqblk);
        if (pool_stage_case(base, hdr, 0, &pc2) != 0) {
            pool_free_case(&pc2);
            printf("A0RESIDDEBUG kind=preflight_create_stage FAIL\n");
            fails++;
        } else {
            struct session sc;
            if (session_open(&sc, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
                printf("A0RESIDDEBUG kind=preflight_create_open FAIL\n");
                fails++;
            } else {
                g_graph_pool_seen = 0;
                struct sc2_rsp crsp; uint64_t crt = 0;
                memset(base + hdr->raw_out_off, 0xAB, (size_t)pc2.R * 4);
                hc_note_arena_write((uint64_t)pc2.R * 4);
                int csrc = run_raw_pool(&sc, mode, pc2.R, pc2.K, 2,
                                        SC2_A0_POOL_PROBE_FAIL_CREATE_AT(1), 1,
                                        &crsp, &crt);
                int cok = (csrc == 0 && crsp.status == SC2_ST_GEMV_BAD &&
                           crsp.aux == 22 &&
                           pool_summary_created(crsp.a0_reserved0) == 1);
                printf("A0RESIDDEBUG kind=preflight_create_inject status=%d aux=%u created=%u ok=%d\n",
                       (int)crsp.status, crsp.aux,
                       pool_summary_created(crsp.a0_reserved0), cok);
                if (!cok) fails++;
                struct sc2_req creq;
                memset(&creq, 0, sizeof(creq));
                creq.op = SC2_OP_SUBMIT_TOKEN;
                creq.flags = SC2_FLAG_A0_TIMING | SC2_GRAPH_POOL_FLAGS(2);
                creq.token = (uint32_t)SEQ_TOKENS[0]; creq.pos = 0;
                csrc = sync_packet(&sc, &creq, 1, 0, 0, sc.spin_us, &crsp, &crt);
                cok = (csrc == 0 && crsp.status == SC2_ST_GEMV_BAD &&
                       crsp.aux == 22 && crsp.a0_pool_reserved2 == 0u &&
                       crsp.argmax == 0xFFFFFFFFu);
                printf("A0RESIDDEBUG kind=preflight_create_refusal status=%d aux=%u gemv_count=%u ok=%d\n",
                       (int)crsp.status, crsp.aux, crsp.a0_pool_reserved2, cok);
                if (!cok) fails++;
                memset(&creq, 0, sizeof(creq));
                creq.op = SC2_OP_GRAPH_RESET; creq.flags = 0;
                csrc = sync_packet(&sc, &creq, 1, 0, 0, sc.spin_us, &crsp, NULL);
                cok = (csrc == 0 && crsp.status == SC2_ST_OK);
                printf("A0RESIDDEBUG kind=preflight_create_reset status=%d expect=%d ok=%d\n",
                       (int)crsp.status, SC2_ST_OK, cok);
                if (!cok) fails++;
                if (session_close(&sc, "resid_debug_preflight_create") != 0) fails++;
            }
            pool_free_case(&pc2);
        }
    }
    printf("A0RESIDDEBUG_DONE mode=%u fails=%d\n", mode, fails);
    return fails;
}

/* ---------------- bench phases (WP-B4 E6/D9 + guards) ---------------- */
static int bench_phase(struct session *s, const struct sc2_arena_header *hdr)
{
    int fails = 0;
    struct sc2_req req; struct sc2_rsp rsp; uint64_t rt = 0;
    /* E6: in-graph DMA depth 2/8/32 @128KiB chunk */
    static const uint32_t depths[3] = { 2u, 8u, 32u };
    static const uint32_t reps_d[3] = { 128u, 128u, 64u };
    for (int di = 0; di < 3; di++) {
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_DMA_BENCH; req.flags = depths[di];
        req.R = 128u * 1024; req.K = reps_d[di];
        if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, &rt) != 0 || rsp.status != SC2_ST_OK) {
            printf("E6 depth=%u STATUS_FAIL status=%d\n", depths[di], (int)rsp.status); fails++; continue;
        }
        double bytes = (double)reps_d[di] * 128.0 * 1024.0;
        double gb_s_wall = bytes / (double)rt; /* bytes/ns == GB/s (R4 label fix) */
        /* qtimer ticks at 19.2MHz*? -- report ticks + wall GB/s (wall is
         * the measured basis; dsp_ticks printed raw for the record). */
        printf("E6 depth=%u chunk=%u reps=%u wall_us=%.3f dsp_ticks=%llu aux_ticks=%u wall_gbs=%.3f\n",
               depths[di], 128u*1024, reps_d[di], rt/1000.0,
               (unsigned long long)rsp.dsp_ticks, rsp.aux, gb_s_wall);
    }
    /* D9: fused-QKV (shared act-prep) vs separate (shipped graph form) */
    {
        uint64_t rt_sep = 0, rt_fused = 0;
        struct sc2_rsp r1, r2;
        memset(&req, 0, sizeof(req)); req.op = SC2_OP_QKV_BENCH; req.flags = 0; req.R = 20;
        if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &r1, &rt_sep) != 0 || r1.status != SC2_ST_OK) {
            printf("D9 separate STATUS_FAIL status=%d\n", (int)r1.status); fails++;
        }
        memset(&req, 0, sizeof(req)); req.op = SC2_OP_QKV_BENCH; req.flags = 1; req.R = 20;
        if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &r2, &rt_fused) != 0 || r2.status != SC2_ST_OK) {
            printf("D9 fused STATUS_FAIL status=%d\n", (int)r2.status); fails++;
        }
        {
            /* decision computed from THIS measurement (R4): shipped
             * graph is separate; print fused-faster only if measured. */
            const char *decision = (rt_fused && rt_sep && rt_fused < rt_sep)
                ? "fused-measured-faster" : "separate-ships(fused_measured_slower_or_equal;actprep_sharing_counted)";
            printf("D9 reps=20 separate_wall_us=%.3f fused_wall_us=%.3f separate_dsp_ticks=%llu fused_dsp_ticks=%llu fused_vs_separate_wall_ratio=%.4f decision=%s\n",
                   rt_sep/1000.0, rt_fused/1000.0,
                   (unsigned long long)r1.dsp_ticks, (unsigned long long)r2.dsp_ticks,
                   rt_sep ? (double)rt_fused / (double)rt_sep : 0.0, decision);
        }
    }
    /* VTCM-need guard probe: oversize need refused loudly, small need ok */
    {
        memset(&req, 0, sizeof(req)); req.op = SC2_OP_VTCM_GUARD; req.R = s->vtcm_size + 1u;
        if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, NULL) != 0 || rsp.status != SC2_ST_VTCM_NEED) {
            printf("VTCMGUARD oversize wrong answer status=%d expect=%d\n", (int)rsp.status, SC2_ST_VTCM_NEED); fails++;
        } else {
            printf("VTCMGUARD oversize_need=%u vtcm_size=%u status=%d refused=1\n", req.R, rsp.aux, (int)rsp.status);
        }
        memset(&req, 0, sizeof(req)); req.op = SC2_OP_VTCM_GUARD; req.R = 1024;
        if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, NULL) != 0 || rsp.status != SC2_ST_OK) {
            printf("VTCMGUARD small wrong answer status=%d\n", (int)rsp.status); fails++;
        } else {
            printf("VTCMGUARD small_need=1024 status=0 vtcm_size=%u\n", rsp.aux);
        }
    }
    (void)hdr;
    return fails;
}


/* ---------------- transport phase ---------------- */
static int transport_one(struct session *s, uint32_t spin_us, uint64_t *rt_out) {
    struct sc2_req req; struct sc2_rsp rsp;
    memset(&req, 0, sizeof(req));
    req.op = SC2_OP_SUBMIT_TOKEN; req.flags = SC2_FLAG_TRANSPORT_ONLY;
    req.token = (uint32_t)(s->submitted % SC2_VOCAB);
    req.pos = (uint32_t)(s->submitted % SC2_SEQ_MAX);
    if (sync_packet(s, &req, 1, 0, 0, spin_us, &rsp, rt_out) != 0) return -1;
    if (rsp.status != SC2_ST_OK || rsp.argmax != 0xFFFFFFFFu) return -2;
    return 0;
}

#if defined(SC2_A0_PRIV_BENCH)
/* ---------------- A0-PRIV-R1 bench phases ----------------
 * Bench builds only in practice (host compiled -DSC2_A0_PRIV_BENCH);
 * every phase is env-opt-in and every session is a fresh process
 * (probe runner per-invocation), arena_fill'd at phase start.
 * Claim ceiling (printed in probe/analyzer outcomes): PRIV-R1
 * bench-latch mechanism measured; production flag form unbuilt;
 * bit16 unallocated; no formal pass claimed. */
static int a0_priv_expected_oracle_fails(uint32_t mode, int is_cal)
{
    if (is_cal) return (mode == SC2_MODE_Q40) ? 3 : 0;
    return 1; /* synth2 both modes (exact known signatures) */
}
static void a0_priv_make_cfg(struct graph_arm_cfg *c, const char *arm,
                             int timing_on, int oracle, int capture,
                             int block, int seqidx, int priv_on)
{
    memset(c, 0, sizeof(*c));
    c->active = 0;
    c->timing_on = timing_on;
    c->do_oracle = oracle;
    c->do_capture = capture;
    c->arm_name = arm;
    c->block = block;
    c->seqidx = seqidx;
    c->target_active = 0;
    c->priv_bench = 1;
    c->priv_on = priv_on;
    c->priv_counts = 1;
}
/* seq kind (NC builds + clean cross-check): in-process stock OFF
 * capture (oracle+capture, hooks inert OFF) then PRIV ON arm Tier-3
 * vs that capture in the same binary. Timing from SC2_A0_PRIV_TIMING. */
static int a0_priv_seq_phase(const char *abs_so, uint8_t *base, int fd,
                             uint64_t arena_size, uint32_t mode,
                             uint32_t spin_us,
                             const struct sc2_arena_header *hdr,
                             sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int timing_on = g_a0_priv_timing ? 1 : 0;
    int fails = 0, stop = 0;
    printf("A0PRIVCONFIG kind=seq mode=%u timing_on=%d shape=%s nl=%d exp_flush_priv=%d exp_pops_priv=%u exp_flush_stock=%d exp_pops_stock=%u\n",
           mode, timing_on, a0_cal_shape_ok() ? "cal" : "synth2",
           (int)hdr->n_layer,
           8 * (int)hdr->n_layer + 2,
           (hdr->n_layer == 8) ? 268u : 76u,
           12 * (int)hdr->n_layer + 2,
           (hdr->n_layer == 8) ? 456u : 120u);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0PRIV_SEQ session_open FAIL mode=%u\n", mode);
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0PRIV_SEQ capture_alloc FAIL mode=%u\n", mode);
        session_close(&s, "priv_seq");
        return 1;
    }
    {
        struct graph_arm_cfg c;
        a0_priv_make_cfg(&c, "seq", timing_on, 1, 1, -1, 0, 0);
        int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
        fails += r;
        const int exp_of = a0_priv_expected_oracle_fails(mode, a0_cal_shape_ok());
        if (r != exp_of) {
            stop = 1;
            printf("A0PRIV_STOP kind=seq_capture mode=%u timing_on=%d arm_fails=%d expect_oracle_fails=%d (no PRIV arm; session discarded)\n",
                   mode, timing_on, r, exp_of);
        }
    }
    if (!stop) {
        struct graph_arm_cfg c;
        a0_priv_make_cfg(&c, "seqPRIV", timing_on, 0, 0, -1, 1, 1);
        int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
        fails += r;
        if (r > 0) {
            printf("A0PRIV_SEQ_ARM mode=%u timing_on=%d arm=seqPRIV arm_fails=%d (NC detection / failure evidence; session discarded after close)\n",
                   mode, timing_on, r);
        }
    }
    if (session_close(&s, "priv_seq") != 0) fails++;
    printf("A0PRIV_SEQ_DONE mode=%u timing_on=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, timing_on, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* abba kind: capture + [stock,PRIV,PRIV,stock] x>=5 timing-on then
 * timing-off, same session/binary. FARF default ON read-only
 * (never toggled in priv phases). No pooled warmup (created stays
 * unchanged). Stop on first arm failure beyond the capture arm's
 * exact known oracle signature. */
static int a0_priv_abba_phase(const char *abs_so, uint8_t *base, int fd,
                              uint64_t arena_size, uint32_t mode,
                              uint32_t spin_us,
                              const struct sc2_arena_header *hdr,
                              sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int blocks = g_a0_priv_blocks > 0 ? g_a0_priv_blocks : 5;
    if (blocks < 5) blocks = 5;
    const int is_q40 = (mode == SC2_MODE_Q40);
    const int is_cal = a0_cal_shape_ok();
    int fails = 0, stop = 0;
    if (!a0_cache_shape_ok()) {
        printf("A0PRIV_ABBA_FAIL kind=shape_refused mode=%u shape_ok=0\n", mode);
        return 1;
    }
    printf("A0PRIVCONFIG kind=abba mode=%u blocks=%d shape=%s nl=%d exp_flush_priv=%d exp_pops_priv=%u exp_flush_stock=%d exp_pops_stock=%u claimed=bench_latch_only bit16_unallocated=1\n",
           mode, blocks, is_cal ? "cal" : "synth2", (int)hdr->n_layer,
           8 * (int)hdr->n_layer + 2, (hdr->n_layer == 8) ? 268u : 76u,
           12 * (int)hdr->n_layer + 2, (hdr->n_layer == 8) ? 456u : 120u);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0PRIV_ABBA session_open FAIL mode=%u\n", mode);
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0PRIV_ABBA capture_alloc FAIL mode=%u\n", mode);
        session_close(&s, "priv_abba");
        return 1;
    }
    {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.priv_on == 0 &&
                 st.priv_off == 0 && st.priv_bytes == 0 &&
                 st.lock_errors == 0 && st.version == SC2_POOL_STATS_VERSION;
        printf("A0PRIVFARF kind=default_on mode=%u status=%d farf_on=%u priv_on=%u created=%u lock_errors=%u version=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.priv_on,
               st.created, st.lock_errors, st.version, ok);
        if (!ok) { fails++; stop = 1; }
    }
    printf("A0PRIV_ABBA_BEGIN mode=%u blocks=%d pattern=priv[stock,PRIV,PRIV,stock] timing=on_then_off shape=%s farf=on_readonly boundsnapshots=1 priv_counts=1 seqonly=1\n",
           mode, blocks, is_cal ? "cal" : "synth2");
    if (!stop) {
        struct graph_arm_cfg c;
        a0_priv_make_cfg(&c, "seq", 1, 1, 1, -1, 0, 0);
        int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
        fails += r;
        const int exp_of = a0_priv_expected_oracle_fails(mode, is_cal);
        if (r != exp_of) {
            stop = 1;
            printf("A0PRIV_STOP kind=capture mode=%u arm_fails=%d expect_oracle_fails=%d (bench suspect; no ABBA arms)\n",
                   mode, r, exp_of);
        }
    }
    for (int phase = 0; phase < 2 && !stop; phase++) {
        const int timing_on = (phase == 0) ? 1 : 0;
        for (int b = 0; b < blocks && !stop; b++) {
            for (int si = 0; si < 4 && !stop; si++) {
                const int priv_on = (si == 1 || si == 2) ? 1 : 0;
                struct graph_arm_cfg c;
                a0_priv_make_cfg(&c, priv_on ? "seqPRIV" : "seq",
                                 timing_on, 0, 0, b, si, priv_on);
                int r = graph_replay_arm(&s, base, hdr, W0, is_q40, &cap, &c);
                fails += r;
                if (r > 0) {
                    stop = 1;
                    printf("A0PRIV_STOP kind=abba_arm mode=%u timing_on=%d block=%d seqidx=%d arm=%s priv_on=%d arm_fails=%d (no reset/retry; session discarded)\n",
                           mode, timing_on, b, si, c.arm_name, priv_on, r);
                }
            }
        }
    }
    if (!stop) {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                 st.farf_success_on == 1 && st.priv_on == 0 &&
                 st.lock_errors == 0 && st.fault == 0 &&
                 st.priv_drain_unconfirmed == 0;
        printf("A0PRIVFARF kind=final_on mode=%u status=%d farf_on=%u priv_on=%u lock_errors=%u fault=%u unconfirmed=%u ok=%d\n",
               mode, (int)status, st.farf_success_on, st.priv_on,
               st.lock_errors, st.fault, st.priv_drain_unconfirmed, ok);
        if (!ok) fails++;
    }
    if (session_close(&s, "priv_abba") != 0) fails++;
    printf("A0PRIV_ABBA_DONE mode=%u blocks=%d fails=%d stopped=%d desc_table_builds=%llu\n",
           mode, blocks, fails, stop,
           (unsigned long long)g_desc_table_builds);
    graph_capture_free(&cap);
    return fails;
}
/* Generic sacrificial-gate packet: send req, expect status, pin
 * tokens_done to tok_ref, print one A0PRIVGATE line. */
static int priv_gate_expect(struct session *s, const char *kind,
                            struct sc2_req *req, int32_t expect,
                            uint64_t tok_ref, struct sc2_rsp *rsp_out)
{
    struct sc2_rsp rsp;
    uint64_t rt = 0;
    int src = sync_packet(s, req, 1, 0, 0, s->spin_us, &rsp, &rt);
    if (rsp_out) *rsp_out = rsp;
    const int bit16_sent = (int)((req->flags >> 16) & 1u);
    int ok = (src == 0 && rsp.status == expect &&
              rsp.tokens_done == tok_ref);
    printf("A0PRIVGATE kind=%s op=%u flags=0x%x bit16_sent=%d status=%d expect=%d aux=%u tokens_done=%llu ref=%llu rt_us=%.3f ok=%d\n",
           kind, req->op, req->flags, bit16_sent, (int)rsp.status,
           (int)expect, rsp.aux, (unsigned long long)rsp.tokens_done,
           (unsigned long long)tok_ref, rt / 1000.0, ok);
    fflush(stdout);
    return ok ? 0 : 1;
}
static void priv_gate_req(struct sc2_req *req, uint32_t op, uint32_t flags,
                          uint32_t token, uint32_t pos)
{
    memset(req, 0, sizeof(*req));
    req->op = op; req->flags = flags; req->token = token; req->pos = pos;
}
/* gate kind: standalone sacrificial synth2 session per mode. A
 * 16-token stock seed (no capture reference taken, no oracle)
 * sets the KV bitmap the later 29-probe bitmap check expects;
 * debug OFF positives (RAW/QKV/DMA/FOLD/GUARD/VTCM/transport)
 * run only here and the process is discarded after. */
static int a0_priv_gate_phase(const char *abs_so, uint8_t *base, int fd,
                              uint64_t arena_size, uint32_t mode,
                              uint32_t spin_us,
                              const struct sc2_arena_header *hdr,
                              sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int fails = 0;
    struct pool_case pc;
    memset(&pc, 0, sizeof(pc));
    if (a0_cal_shape_ok() || hdr->n_layer != 2) {
        printf("A0PRIV_GATE_FAIL kind=shape_refused mode=%u nl=%u (synth2 only)\n",
               mode, hdr->n_layer);
        return 1;
    }
    printf("A0PRIVCONFIG kind=gate mode=%u shape=synth2 nl=2 sacrificial=1\n", mode);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0PRIV_GATE session_open FAIL mode=%u\n", mode);
        return 1;
    }
    uint64_t tok_ref = 0;
    for (int pos = 0; pos < SEQ_LEN; pos++) {
        struct sc2_req req; struct sc2_rsp rsp;
        priv_gate_req(&req, SC2_OP_SUBMIT_TOKEN, 0u,
                      (uint32_t)SEQ_TOKENS[pos], (uint32_t)pos);
        int src = sync_packet(&s, &req, 1, 0, 0, s.spin_us, &rsp, NULL);
        if (src != 0 || rsp.status != SC2_ST_OK) fails++;
        tok_ref = rsp.tokens_done;
    }
    printf("A0PRIVGATE kind=seed16_tokens status=%d tokens_done=%llu expect_ref=16 ok=%d\n",
           0, (unsigned long long)tok_ref, (tok_ref == 16 && !fails) ? 1 : 0);
    if (tok_ref != 16) fails++;
    if (pool_stage_case(base, hdr, 0, &pc) != 0) {
        printf("A0PRIVGATE kind=pool_stage_case FAIL\n");
        pool_free_case(&pc);
        session_close(&s, "priv_gate");
        return fails + 1;
    }
    const int pcR = pc.R, pcK = pc.K;
    /* OFF positives (nonvacuous) */
    {
        struct sc2_rsp rsp; uint64_t rt = 0;
        int src = run_raw_a0(&s, hdr, mode, pcR, pcK, 0, 0.0f, &rsp, &rt, 1);
        int ok = (src == 0 && rsp.status == SC2_ST_OK &&
                  rsp.tokens_done == tok_ref &&
                  rsp.a0_counts[SC2_A0_CNT_GEMV_CALLS] == 1);
        printf("A0PRIVGATE kind=raw_seq_off op=%u status=%d expect=%d aux=%u tokens_done=%llu ref=%llu cnt_gemv=%u ok=%d\n",
               SC2_OP_RAW_GEMV, (int)rsp.status, (int)SC2_ST_OK, rsp.aux,
               (unsigned long long)rsp.tokens_done,
               (unsigned long long)tok_ref,
               rsp.a0_counts[SC2_A0_CNT_GEMV_CALLS], ok);
        if (!ok) fails++;
    }
    {
        struct sc2_req req;
        struct sc2_rsp rsp;
        priv_gate_req(&req, SC2_OP_QKV_BENCH, 0u, 0, 0); req.R = 20;
        fails += priv_gate_expect(&s, "qkv_bench_off", &req, SC2_ST_OK, tok_ref, &rsp);
        priv_gate_req(&req, SC2_OP_DMA_BENCH, 2u, 0, 0);
        req.R = 128u * 1024u; req.K = 128;
        fails += priv_gate_expect(&s, "dma_bench_off", &req, SC2_ST_OK, tok_ref, &rsp);
        priv_gate_req(&req, SC2_OP_FOLD_DUMP, 0u, 0, 0); req.K = 512;
        fails += priv_gate_expect(&s, "fold_dump_off", &req, SC2_ST_OK, tok_ref, &rsp);
        priv_gate_req(&req, SC2_OP_VTCM_GUARD, 0u, 0, 0); req.R = 1024;
        int vf = priv_gate_expect(&s, "vtcm_guard_off", &req, SC2_ST_OK, tok_ref, &rsp);
        if (rsp.aux == 0) vf++;
        fails += vf;
        priv_gate_req(&req, SC2_OP_SUBMIT_TOKEN, SC2_FLAG_TRANSPORT_ONLY, 11, 0);
        int tf = priv_gate_expect(&s, "submit_transport_off", &req, SC2_ST_OK, tok_ref, &rsp);
        if (rsp.argmax != 0xFFFFFFFFu) tf++;
        fails += tf;
    }
    {
        float *gv = (float *)(base + hdr->guard_v_off);
        float pattern[SC2_HEAD_DIM];
        for (int i = 0; i < (int)SC2_HEAD_DIM; i++) pattern[i] = guard_pattern(i);
        memcpy(gv, pattern, sizeof(pattern));
        hc_note_arena_write(sizeof(pattern));
        struct sc2_req req; struct sc2_rsp rsp;
        priv_gate_req(&req, SC2_OP_GUARD_SELFTRIG, 0u, 0, 8191);
        int gf = priv_gate_expect(&s, "guard_selftrig_off", &req, SC2_ST_OK, tok_ref, &rsp);
        int unchanged = (memcmp(gv, pattern, sizeof(pattern)) == 0);
        printf("A0PRIVGATE kind=guard_selftrig_off_changed aux_rc=%d buffer_changed=%d ok=%d\n",
               (int32_t)rsp.aux, unchanged ? 0 : 1,
               (!gf && (int32_t)rsp.aux == 0 && !unchanged) ? 1 : 0);
        if (gf || (int32_t)rsp.aux != 0 || unchanged) fails++;
        memcpy(gv, pattern, sizeof(pattern));
        hc_note_arena_write(sizeof(pattern));
    }
    /* setter ON readback */
    {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        const uint64_t exp_off = (mode == SC2_MODE_Q40) ? 571392ull : 2242560ull;
        int ok = pool_query_stats_flags(&s, base, &st, 4u, &status) == 0 &&
                 status == SC2_ST_OK && st.priv_on == 1 &&
                 st.priv_off == exp_off && st.priv_bytes == 12288 &&
                 st.farf_success_on == 1 &&
                 st.version == SC2_POOL_STATS_VERSION;
        printf("A0PRIVBOUNDARY mode=%u arm=gate timing_on=0 block=-1 seqidx=2 intent_priv_on=1 status=%d priv_on=%u priv_off=%llu priv_bytes=%llu farf_success_on=%u version=%u size=%u ok=%d\n",
               mode, (int)status, st.priv_on,
               (unsigned long long)st.priv_off,
               (unsigned long long)st.priv_bytes, st.farf_success_on,
               st.version, st.size, ok);
        fflush(stdout);
        if (!ok) fails++;
    }
    /* ON refusals: 10 SUBMIT combos */
    {
        static const struct { const char *kind; uint32_t flags; } combos[8] = {
            { "submit_transport_on", SC2_FLAG_TRANSPORT_ONLY },
            { "submit_skip_postattn_on", SC2_FLAG_A0_SKIP_POSTATN },
            { "submit_gateup_on", SC2_FLAG_A0_GATEUP },
            { "submit_qkvreuse_on", SC2_FLAG_A0_QKVREUSE },
            { "submit_vtout_on", SC2_FLAG_A0_VTOUT },
            { "submit_defer_on", SC2_FLAG_A0_DEFER },
            { "submit_pooled_on", SC2_GRAPH_POOL_FLAGS(1) },
            { "submit_pooled_probe_on",
              SC2_GRAPH_POOL_FLAGS(1) | (1u << SC2_A0_POOL_PROBE_SHIFT) },
        };
        for (size_t i = 0; i < sizeof(combos) / sizeof(combos[0]); i++) {
            struct sc2_req req; struct sc2_rsp rsp;
            priv_gate_req(&req, SC2_OP_SUBMIT_TOKEN, combos[i].flags, 11, 0);
            fails += priv_gate_expect(&s, combos[i].kind, &req,
                                      SC2_ST_MODE_GUARD, tok_ref, &rsp);
        }
        {
            struct sc2_req req; struct sc2_rsp rsp;
            priv_gate_req(&req, SC2_OP_SUBMIT_TOKEN,
                          SC2_FLAG_TRIG_SELFTRIG, 11, 0);
            fails += priv_gate_expect(&s, "submit_selftrig_pos0_on", &req,
                                      SC2_ST_MODE_GUARD, tok_ref, &rsp);
            priv_gate_req(&req, SC2_OP_SUBMIT_TOKEN, (1u << 16), 11, 0);
            fails += priv_gate_expect(&s, "submit_bit16_on", &req,
                                      SC2_ST_MODE_GUARD, tok_ref, &rsp);
        }
    }
    /* ON refusals: RAW x2 + debug ops + FAULT_INJECT */
    {
        struct sc2_req req; struct sc2_rsp rsp;
        priv_gate_req(&req, SC2_OP_RAW_GEMV,
                      SC2_FLAG_A0_TIMING, 0, 0);
        req.mode = mode; req.R = (uint32_t)pcR; req.K = (uint32_t)pcK;
        fails += priv_gate_expect(&s, "raw_seq_on", &req,
                                  SC2_ST_MODE_GUARD, tok_ref, &rsp);
        priv_gate_req(&req, SC2_OP_RAW_GEMV,
                      SC2_A0_POOL_FLAGS(1, 0) | SC2_FLAG_A0_TIMING, 0, 0);
        req.mode = mode; req.R = (uint32_t)pcR; req.K = (uint32_t)pcK;
        fails += priv_gate_expect(&s, "raw_pooled_on", &req,
                                  SC2_ST_MODE_GUARD, tok_ref, &rsp);
        priv_gate_req(&req, SC2_OP_QKV_BENCH, 0u, 0, 0); req.R = 20;
        fails += priv_gate_expect(&s, "qkv_bench_on", &req,
                                  SC2_ST_MODE_GUARD, tok_ref, &rsp);
        priv_gate_req(&req, SC2_OP_DMA_BENCH, 2u, 0, 0);
        req.R = 128u * 1024u; req.K = 128;
        fails += priv_gate_expect(&s, "dma_bench_on", &req,
                                  SC2_ST_MODE_GUARD, tok_ref, &rsp);
        priv_gate_req(&req, SC2_OP_FOLD_DUMP, 0u, 0, 0); req.K = 512;
        fails += priv_gate_expect(&s, "fold_dump_on", &req,
                                  SC2_ST_MODE_GUARD, tok_ref, &rsp);
        priv_gate_req(&req, SC2_OP_VTCM_GUARD, 0u, 0, 0); req.R = 1024;
        int vf = priv_gate_expect(&s, "vtcm_guard_on", &req,
                                  SC2_ST_MODE_GUARD, tok_ref, &rsp);
        if (rsp.aux != 0) vf++;
        fails += vf;
        priv_gate_req(&req, SC2_OP_FAULT_INJECT, 0u, 0, 0);
        fails += priv_gate_expect(&s, "fault_inject_on", &req,
                                  SC2_ST_MODE_GUARD, tok_ref, &rsp);
    }
    {
        float *gv = (float *)(base + hdr->guard_v_off);
        float pattern[SC2_HEAD_DIM];
        for (int i = 0; i < (int)SC2_HEAD_DIM; i++) pattern[i] = guard_pattern(i);
        memcpy(gv, pattern, sizeof(pattern));
        hc_note_arena_write(sizeof(pattern));
        struct sc2_req req; struct sc2_rsp rsp;
        priv_gate_req(&req, SC2_OP_GUARD_SELFTRIG, 0u, 0, 8191);
        int gf = priv_gate_expect(&s, "guard_selftrig_on", &req,
                                  SC2_ST_MODE_GUARD, tok_ref, &rsp);
        int unchanged = (memcmp(gv, pattern, sizeof(pattern)) == 0);
        printf("A0PRIVGATE kind=guard_selftrig_on_unchanged buffer_unchanged=%d ok=%d\n",
               unchanged, (!gf && unchanged) ? 1 : 0);
        if (gf || !unchanged) fails++;
    }
    /* ON POOL_STATS sequence: flags1 BAD_ARG -> fresh flags0 FARF=1;
     * flags2 BAD_ARG -> flags0; flags4 re-ON BAD_ARG -> flags0. */
    {
        static const struct { const char *kind; uint32_t flags; int32_t expect; } seq[6] = {
            { "stats_farf1_on", 1u, SC2_ST_BAD_ARG },
            { "stats_read_on_a", 0u, SC2_ST_OK },
            { "stats_farf2_on", 2u, SC2_ST_BAD_ARG },
            { "stats_read_on_b", 0u, SC2_ST_OK },
            { "stats_reon4_on", 4u, SC2_ST_BAD_ARG },
            { "stats_read_on_c", 0u, SC2_ST_OK },
        };
        for (size_t i = 0; i < sizeof(seq) / sizeof(seq[0]); i++) {
            struct sc2_pool_stats st;
            memset(&st, 0, sizeof(st));
            int32_t status = 0;
            int src = pool_query_stats_flags(&s, base, &st, seq[i].flags, &status);
            int ok = (status == seq[i].expect);
            if (seq[i].expect == SC2_ST_OK)
                ok = ok && (src == 0) && st.farf_success_on == 1 && st.priv_on == 1;
            else
                ok = ok && (src != 0);
            printf("A0PRIVGATE kind=%s op=%u flags=%u status=%d expect=%d priv_on=%u farf_success_on=%u ok=%d\n",
                   seq[i].kind, SC2_OP_POOL_STATS, seq[i].flags,
                   (int)status, (int)seq[i].expect, st.priv_on,
                   st.farf_success_on, ok);
            fflush(stdout);
            if (!ok) fails++;
        }
    }
    /* setter OFF + bad-code probe + readback unchanged */
    {
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int ok = pool_query_stats_flags(&s, base, &st, 3u, &status) == 0 &&
                 status == SC2_ST_OK && st.priv_on == 0 &&
                 st.priv_off == 0 && st.priv_bytes == 0 &&
                 st.farf_success_on == 1;
        printf("A0PRIVBOUNDARY mode=%u arm=gate timing_on=0 block=-1 seqidx=3 intent_priv_on=0 status=%d priv_on=%u priv_off=%llu priv_bytes=%llu farf_success_on=%u version=%u size=%u ok=%d\n",
               mode, (int)status, st.priv_on,
               (unsigned long long)st.priv_off,
               (unsigned long long)st.priv_bytes, st.farf_success_on,
               st.version, st.size, ok);
        fflush(stdout);
        if (!ok) fails++;
        memset(&st, 0, sizeof(st));
        status = 0;
        int src5 = pool_query_stats_flags(&s, base, &st, 5u, &status);
        int ok5 = (src5 != 0 && status == SC2_ST_BAD_ARG);
        printf("A0PRIVGATE kind=stats_badcode5_off op=%u flags=5 status=%d expect=%d ok=%d\n",
               SC2_OP_POOL_STATS, (int)status, (int)SC2_ST_BAD_ARG, ok5);
        if (!ok5) fails++;
        memset(&st, 0, sizeof(st));
        status = 0;
        int ok0 = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                  status == SC2_ST_OK && st.priv_on == 0 &&
                  st.farf_success_on == 1;
        printf("A0PRIVGATE kind=stats_read_after_badcode op=%u flags=0 status=%d priv_on=%u farf_success_on=%u ok=%d\n",
               SC2_OP_POOL_STATS, (int)status, st.priv_on,
               st.farf_success_on, ok0);
        if (!ok0) fails++;
    }
    fails += graph_guard_probes(&s, base, hdr);
    if (session_close(&s, "priv_gate") != 0) fails++;
    printf("A0PRIV_GATE_DONE mode=%u fails=%d tokens_ref=%llu (sacrificial session discarded)\n",
           mode, fails, (unsigned long long)tok_ref);
    pool_free_case(&pc);
    return fails;
}
/* Shared sim setup: setter ON, one timing-on token 0. Returns rsp
 * fields via out params; poison scan over capture stages printed
 * verbatim (q/k/v/attn stay 0xAB: sim never pushes). */
static int a0_priv_sim_token0(struct session *s, uint8_t *base,
                              const struct sc2_arena_header *hdr,
                              struct graph_capture *cap,
                              uint32_t mode, struct sc2_rsp *rsp_out)
{
    struct sc2_pool_stats st;
    memset(&st, 0, sizeof(st));
    int32_t status = 0;
    const uint64_t exp_off = (mode == SC2_MODE_Q40) ? 571392ull : 2242560ull;
    int ok = pool_query_stats_flags(s, base, &st, 4u, &status) == 0 &&
             status == SC2_ST_OK && st.priv_on == 1 &&
             st.priv_off == exp_off && st.priv_bytes == 12288 &&
             st.farf_success_on == 1;
    printf("A0PRIVBOUNDARY mode=%u arm=sim timing_on=1 block=-1 seqidx=0 intent_priv_on=1 status=%d priv_on=%u priv_off=%llu priv_bytes=%llu farf_success_on=%u version=%u size=%u ok=%d\n",
           mode, (int)status, st.priv_on,
           (unsigned long long)st.priv_off,
           (unsigned long long)st.priv_bytes, st.farf_success_on,
           st.version, st.size, ok);
    fflush(stdout);
    if (!ok) return 1;
    struct sc2_req req; struct sc2_rsp rsp; uint64_t rt = 0;
    memset(&req, 0, sizeof(req));
    req.op = SC2_OP_SUBMIT_TOKEN; req.flags = SC2_FLAG_A0_TIMING;
    req.token = (uint32_t)SEQ_TOKENS[0]; req.pos = 0;
    int src = sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, &rt);
    if (rsp_out) *rsp_out = rsp;
    int poison_left = 0;
    for (int si = 0; si < cap->nstages; si++) {
        const uint32_t *w = (const uint32_t *)(base + cap->stages[si].off);
        for (uint32_t i = 0; i < cap->stages[si].n; i++)
            if (w[i] == 0xABABABABul) poison_left++;
    }
    {
        const uint32_t *lw = (const uint32_t *)(base + hdr->logits_off[0]);
        for (int i = 0; i < (int)SC2_VOCAB; i++)
            if (lw[i] == 0xABABABABul) poison_left++;
    }
    const int exp_flush = 8 * (int)hdr->n_layer + 2;
    const uint32_t exp_pops = 72u; /* synth2 sim: hot-only 72 */
    /* Expected poison: NL*(2*DQ+2*DKV)=3072 drained-stage words
     * (q/k/v/attn DDR untouched by priv producers, sim pushes
     * nothing) PLUS SC2_D_MODEL=512 xfin words: the HEAD fold's
     * CPU-written DDR xfin line stays DSP-dirty because the
     * wrapper final flush is skipped while unconfirmed, so the
     * host still reads the stale 0xAB poison there. Total 3584
     * (deterministic both modes; the +512 is itself a live
     * signature of the skipped final flush). */
    const int exp_poison = (int)hdr->n_layer * (2 * (int)SC2_DQ + 2 * (int)SC2_DKV) + (int)SC2_D_MODEL;
    int tok_ok = (src == 0 && rsp.status == SC2_ST_GEMV_BAD && rsp.aux == 22 &&
                  rsp.a0_timing_on == 1 &&
                  rsp.a0_counts[SC2_A0_CNT_FLUSH_FULL] == (uint32_t)exp_flush &&
                  rsp.a0_counts[SC2_A0_CNT_FINAL_FLUSH] == 0 &&
                  rsp.a0_counts[SC2_A0_CNT_OUTPUT_POPS] == exp_pops &&
                  rsp.tokens_done == 0 && poison_left == exp_poison);
    printf("A0PRIVSIM kind=token0 mode=%u status=%d expect=%d aux=%u expect_aux=22 timing_on=%d cnt_flush=%u expect_flush=%d cnt_final=%u expect_final=0 cnt_pops=%u expect_pops=%u tokens_done=%llu poison_left=%d expect_poison=%d rt_us=%.3f ok=%d\n",
           mode, (int)rsp.status, (int)SC2_ST_GEMV_BAD, rsp.aux,
           (int)rsp.a0_timing_on, rsp.a0_counts[SC2_A0_CNT_FLUSH_FULL],
           exp_flush, rsp.a0_counts[SC2_A0_CNT_FINAL_FLUSH],
           rsp.a0_counts[SC2_A0_CNT_OUTPUT_POPS], exp_pops,
           (unsigned long long)rsp.tokens_done, poison_left,
           exp_poison,
           rt / 1000.0, tok_ok);
    printf("A0PRIVDRAINFAIL mode=%u arm=sim active=0 pos=0 status=%d aux=%u timing_on=1 cnt_flush=%u cnt_final=%u cnt_pops=%u tokens_done=%llu\n",
           mode, (int)rsp.status, rsp.aux,
           rsp.a0_counts[SC2_A0_CNT_FLUSH_FULL],
           rsp.a0_counts[SC2_A0_CNT_FINAL_FLUSH],
           rsp.a0_counts[SC2_A0_CNT_OUTPUT_POPS],
           (unsigned long long)rsp.tokens_done);
    fflush(stdout);
    return tok_ok ? 0 : 1;
}
static int a0_priv_simfail_phase(const char *abs_so, uint8_t *base, int fd,
                                 uint64_t arena_size, uint32_t mode,
                                 uint32_t spin_us,
                                 const struct sc2_arena_header *hdr,
                                 sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    if (a0_cal_shape_ok() || hdr->n_layer != 2) {
        printf("A0PRIVSIM_FAIL kind=shape_refused mode=%u nl=%u (synth2 only)\n",
               mode, hdr->n_layer);
        return 1;
    }
    printf("A0PRIVCONFIG kind=simfail mode=%u shape=synth2 prepush_sim_only=1 live_dma_fault=0\n", mode);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0PRIVSIM session_open FAIL mode=%u\n", mode);
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0PRIVSIM capture_alloc FAIL mode=%u\n", mode);
        return 1;
    }
    /* Frozen arm-boundary timeline: reset packet (its wrapper full
     * flush completes before rsp) -> poison -> setter snapshot in
     * a0_priv_sim_token0. No DSP packet/destination touch between
     * reset rsp and poison. */
    {
        uint64_t tok_dummy = 0;
        if (graph_reset_packet(&s, "sim", &tok_dummy) != 0) {
            printf("A0PRIVSIM_FAIL kind=reset mode=%u\n", mode);
            fflush(stdout);
            graph_capture_free(&cap);
            _exit(1);
        }
    }
    (void)graph_poison_stages(base, hdr, &cap);
    struct sc2_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    if (a0_priv_sim_token0(&s, base, hdr, &cap, mode, &rsp) != 0) {
        printf("A0PRIVSIM_FAIL kind=token0_signature mode=%u (process exits 1; no close attempted)\n", mode);
        fflush(stdout);
        graph_capture_free(&cap);
        _exit(1);
    }
    /* Post-failure probes: every non-QUIT packet FAULT_TERMINAL. */
    {
        struct sc2_req req; struct sc2_rsp r2;
        priv_gate_req(&req, SC2_OP_SUBMIT_TOKEN, SC2_FLAG_TRANSPORT_ONLY, 11, 0);
        int f1 = priv_gate_expect(&s, "sim_post_submit_transport", &req,
                                  SC2_ST_FAULT_TERMINAL, 0, &r2);
        priv_gate_req(&req, SC2_OP_POOL_STATS, 0u, 0, 0);
        int f2 = priv_gate_expect(&s, "sim_post_pool_stats", &req,
                                  SC2_ST_FAULT_TERMINAL, 0, &r2);
        priv_gate_req(&req, SC2_OP_GRAPH_RESET, 0u, 0, 0);
        int f3 = priv_gate_expect(&s, "sim_post_graph_reset", &req,
                                  SC2_ST_FAULT_TERMINAL, 0, &r2);
        priv_gate_req(&req, SC2_OP_RAW_GEMV, 0u, 0, 0);
        req.mode = mode; req.R = 512; req.K = 512;
        int f4 = priv_gate_expect(&s, "sim_post_raw", &req,
                                  SC2_ST_FAULT_TERMINAL, 0, &r2);
        if (f1 || f2 || f3 || f4) {
            printf("A0PRIVSIM_FAIL kind=post_probes mode=%u\n", mode);
            fflush(stdout);
            graph_capture_free(&cap);
            _exit(1);
        }
    }
    printf("A0PRIVSIM kind=post_probes mode=%u all_fault_terminal=1 tokens_done=0 (closing: QUIT ok, stop_rc=31, CLEANUP_ABORT rc=4 expected)\n",
           mode);
    fflush(stdout);
    graph_capture_free(&cap);
    /* session_close: QUIT ok -> session_stop refuse31 -> host
     * cleanup_abort _exit(4). Never returns on correct behavior. */
    session_close(&s, "priv_simfail");
    printf("A0PRIVSIM_FAIL kind=close_returned mode=%u (expected process rc 4 via cleanup_abort)\n", mode);
    fflush(stdout);
    _exit(1);
}
static int a0_priv_simclose_phase(const char *abs_so, uint8_t *base, int fd,
                                  uint64_t arena_size, uint32_t mode,
                                  uint32_t spin_us,
                                  const struct sc2_arena_header *hdr,
                                  sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    if (a0_cal_shape_ok() || hdr->n_layer != 2) {
        printf("A0PRIVSIM_FAIL kind=shape_refused mode=%u nl=%u (synth2 only)\n",
               mode, hdr->n_layer);
        return 1;
    }
    printf("A0PRIVCONFIG kind=simclose mode=%u shape=synth2 prepush_sim_only=1 live_dma_fault=0\n", mode);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0PRIVSIMCLOSE session_open FAIL mode=%u\n", mode);
        return 1;
    }
    struct graph_capture cap;
    if (graph_capture_alloc(hdr, &cap) != 0) {
        printf("A0PRIVSIMCLOSE capture_alloc FAIL mode=%u\n", mode);
        return 1;
    }
    {
        uint64_t tok_dummy = 0;
        if (graph_reset_packet(&s, "simclose", &tok_dummy) != 0) {
            printf("A0PRIVSIMCLOSE_FAIL kind=reset mode=%u\n", mode);
            fflush(stdout);
            graph_capture_free(&cap);
            _exit(1);
        }
    }
    (void)graph_poison_stages(base, hdr, &cap);
    struct sc2_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    if (a0_priv_sim_token0(&s, base, hdr, &cap, mode, &rsp) != 0) {
        printf("A0PRIVSIMCLOSE_FAIL kind=token0_signature mode=%u\n", mode);
        fflush(stdout);
        graph_capture_free(&cap);
        _exit(1);
    }
    graph_capture_free(&cap);
    {
        struct sc2_req req; struct sc2_rsp r2;
        priv_gate_req(&req, SC2_OP_QUIT, 0u, 0, 0);
        int qf = priv_gate_expect(&s, "simclose_quit", &req, SC2_ST_OK, 0, &r2);
        if (qf) {
            printf("A0PRIVCLOSE_FAIL kind=quit mode=%u\n", mode);
            fflush(stdout);
            _exit(1);
        }
    }
    printf("A0PRIVSIMCLOSE kind=quit_ok mode=%u (direct engine_iface_close next, skip stop)\n", mode);
    fflush(stdout);
    /* Pre-close stats prove the drain latch fired on this handle
     * (fault_terminal=1, gemv_bad>=1) before the close attempt. */
    {
        uint64 seen = 0, bad = 0, guard = 0, fault = 0, computed = 0;
        uint64 transport = 0, gcalls = 0, gbad = 0;
        uint32_t alive = 0, wt = 0, fterm = 0;
        int serr = session_stats(&s, "priv_simclose_pre", &seen, &bad, &guard,
                                 &fault, &computed, &transport, &gcalls, &gbad,
                                 &alive, &wt, &fterm);
        printf("A0PRIVSIMCLOSE kind=pre_close_stats mode=%u stats_rc=%d fault_terminal=%u alive=%u computed=%llu gemv_bad=%llu\n",
               mode, serr, fterm, alive, (unsigned long long)computed,
               (unsigned long long)gbad);
        fflush(stdout);
        if (serr != 0 || fterm != 1) {
            printf("A0PRIVCLOSE_FAIL kind=pre_close_stats mode=%u\n", mode);
            fflush(stdout);
            _exit(5);
        }
    }
    /* Direct engine_iface_close (skip stop), then PROCESS ABORT.
     * Observed FastRPC semantics (runs 3/4 + smoke): the QAIC
     * close stub is remote_handle64_close -- it destroys the
     * host handle either way and returned 0 even when the DSP
     * impl refused; a raw method-1 invoke returned runtime
     * EBADSTATE (0x8000040d) without reaching the impl. The
     * impl AEEResult is therefore NOT host-observable on this
     * stack: refusal is proved by the pre-close stats above
     * (fault_terminal=1, gemv_bad=1) + this attempt, the C1-C3
     * branch is diff-trace-verified, and the stop-path refusal
     * on the same latch is live-proved by simfail. After the
     * attempt the handle is gone and the ctx fate unobservable,
     * so the only safe protocol is process abort (rc 4), never
     * reuse -- exactly the fresh-process recovery the teardown
     * design mandates. Limitation documented, not excused. */
    int crc = engine_iface_close(s.handle);
    printf("A0PRIVSIMCLOSE kind=close_attempt mode=%u close_rc=%d via=engine_iface_close\n",
           mode, crc);
    printf("A0PRIVCLOSE_ATTEMPT mode=%u close_rc=%d pre_fault_terminal=1 impl_rc_unobservable_via_qaic_close_stub=1 process_abort_rc4=1 marker=A0PRIVCLOSE_ATTEMPT\n",
           mode, crc);
    fflush(stdout);
    _exit(4);
}
static int a0_priv_recovery_phase(const char *abs_so, uint8_t *base, int fd,
                                  uint64_t arena_size, uint32_t mode,
                                  uint32_t spin_us,
                                  const struct sc2_arena_header *hdr,
                                  sliceb_weights_t *W0, uint8_t *const *wqblk)
{
    int fails = 0;
    struct pool_case pc;
    memset(&pc, 0, sizeof(pc));
    printf("A0PRIVCONFIG kind=recovery mode=%u fresh_process=1\n", mode);
    arena_fill(base, hdr, W0, wqblk);
    struct session s;
    if (session_open(&s, abs_so, base, fd, arena_size, mode, spin_us) != 0) {
        printf("A0PRIVRECOVERY session_open FAIL mode=%u\n", mode);
        return 1;
    }
    if (pool_stage_case(base, hdr, 0, &pc) != 0) {
        pool_free_case(&pc);
        fails++;
    } else {
        struct sc2_rsp rsp; uint64_t rt = 0;
        memset(base + hdr->raw_out_off, 0xAB, (size_t)pc.R * 4);
        hc_note_arena_write((uint64_t)pc.R * 4);
        int src = run_raw_a0(&s, hdr, mode, pc.R, pc.K, 0, 0.0f, &rsp, &rt, 1);
        int ok = (src == 0 && rsp.status == SC2_ST_OK &&
                  rsp.a0_counts[SC2_A0_CNT_GEMV_CALLS] == 1);
        printf("A0PRIVRECOVERY kind=raw_seq mode=%u status=%d cnt_gemv=%u ok=%d fresh_process=1\n",
               mode, (int)rsp.status, rsp.a0_counts[SC2_A0_CNT_GEMV_CALLS], ok);
        if (!ok) fails++;
        struct sc2_pool_stats st;
        memset(&st, 0, sizeof(st));
        int32_t status = 0;
        int sok = pool_query_stats_flags(&s, base, &st, 0u, &status) == 0 &&
                  st.priv_on == 0 && st.farf_success_on == 1 &&
                  st.priv_drain_unconfirmed == 0 && st.lock_errors == 0;
        printf("A0PRIVRECOVERY kind=stats mode=%u status=%d priv_on=%u unconfirmed=%u farf_on=%u ok=%d\n",
               mode, (int)status, st.priv_on, st.priv_drain_unconfirmed,
               st.farf_success_on, sok);
        if (!sok) fails++;
    }
    pool_free_case(&pc);
    if (session_close(&s, "priv_recovery") != 0) fails++;
    printf("A0PRIVRECOVERY verdict=%s mode=%u fails=%d fresh_process=1 session_close_ok=1\n",
           fails ? "FAIL" : "PASS", mode, fails);
    return fails;
}
#endif /* bench-only guard */
static int bench_policy(struct session *s, const char *phase, uint32_t spin_us,
                        size_t n, uint64_t *survival_samples, size_t *survival_n)
{
    uint64_t *arr = malloc(n * sizeof(uint64_t));
    size_t ok = 0; int bad = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t rt = 0;
        if (transport_one(s, spin_us, &rt) != 0) { bad++; break; }
        arr[ok++] = rt;
        if (survival_samples && survival_n) survival_samples[(*survival_n)++] = rt;
    }
    report(phase, arr, ok, (uint64_t)bad);
    free(arr);
    return bad;
}

/* ---------------- diagnostics (SC2_DIAG=1 only) ---------------- */
static void diag_phase(struct session *s, uint8_t *base,
                       const struct sc2_arena_header *hdr,
                       const sliceb_weights_t *w, uint8_t *const *wqblk)
{
    /* BLOBCHECK: desc blobs in the arena vs freshly regenerated staging */
    for (int i = 0; i < (int)hdr->n_desc; i++) {
        int R = 0, K = 0; desc_shape(i, (int)hdr->n_layer, &R, &K);
        size_t nb = (size_t)sc2_blob_bytes(hdr->mode, R, K, SC2_NTH);
        uint8_t *tmp = malloc(nb);
        memset(tmp, 0, nb);
        if (hdr->mode == SC2_MODE_F32) sc2_write_blob_702(tmp, desc_wf(w, i), R, K, SC2_NTH);
        else sc2_write_blob_628(tmp, wqblk[i], R, K, SC2_NTH);
        size_t mism = 0; int first = -1;
        const uint8_t *got = base + hdr->desc[i].blob_off;
        for (size_t j = 0; j < nb; j++) if (got[j] != tmp[j]) { if (first < 0) first = (int)j; mism++; }
        printf("diag: BLOBCHECK desc=%d mode=%u R=%d K=%d bytes=%zu mismatched=%zu first=%d\n",
               i, hdr->mode, R, K, nb, mism, first);
        free(tmp);
    }
    /* FOLDDUMP: DSP fold(x,gamma) staged bytes vs host staging */
    {
        const int K = 512;
        float *tx = malloc((size_t)K * 4), *tg = malloc((size_t)K * 4);
        float *ty = malloc((size_t)K * 4);
        int8_t *qa = malloc((size_t)K);
        sc2pg_seed(0xD1A6000000000001ull);
        for (int i = 0; i < K; i++) tx[i] = sc2pg_gauss() * 0.7f;
        for (int i = 0; i < K; i++) tg[i] = 1.0f + 0.05f * sc2pg_gauss();
        float ss = 0.0f; for (int i = 0; i < K; i++) ss += tx[i] * tx[i];
        float inv = 1.0f / sqrtf(ss / (float)K + SC2_EPS);
        float amax = 0.0f;
        for (int i = 0; i < K; i++) { ty[i] = tx[i] * inv * tg[i]; float a = fabsf(ty[i]); if (a > amax) amax = a; }
        float asc = amax > 0.0f ? amax / 127.0f : 1.0f;
        for (int i = 0; i < K; i++) {
            int v = (int)lroundf(ty[i] / asc);
            if (v > 127) v = 127; else if (v < -127) v = -127;
            qa[i] = (int8_t)v;
        }
        uint64_t actb = sc2_act_bytes(hdr->mode, K);
        uint8_t *exp_act = calloc(1, (size_t)actb);
        if (hdr->mode == SC2_MODE_F32) sc2_write_act_702(exp_act, ty, K);
        else sc2_write_act_628(exp_act, qa, K);
        memcpy(base + hdr->x_off, tx, (size_t)K * 4);
        memcpy(base + hdr->attn_norm_off[0], tg, (size_t)K * 4);
        hc_note_arena_write(2ull * (uint64_t)K * 4);
        struct sc2_req req; struct sc2_rsp rsp;
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_FOLD_DUMP; req.K = (uint32_t)K;
        if (sync_packet(s, &req, 1, 0, 0, s->spin_us, &rsp, NULL) != 0 || rsp.status != SC2_ST_OK) {
            printf("diag: FOLDDUMP status=%d FAIL\n", (int)rsp.status);
        } else {
            const uint8_t *got = base + hdr->raw_act_off;
            size_t mism = 0; int first = -1;
            for (size_t j = 0; j < actb; j++) if (got[j] != exp_act[j]) { if (first < 0) first = (int)j; mism++; }
            metrics_t my = metrics_of((const float *)(base + hdr->raw_out_off), ty, K);
            float dasc; memcpy(&dasc, &rsp.aux, 4);
            printf("diag: FOLDDUMP mode=%u act_bytes=%llu mismatched_bytes=%zu first=%d dsp_asc=%.9g host_asc=%.9g y_cos=%.8f y_maxabs=%.3g\n",
                   hdr->mode, (unsigned long long)actb, mism, first,
                   (double)dasc, (double)asc, my.cos, my.maxabs);
            if (first >= 0) {
                int kt = first / (hdr->mode == SC2_MODE_F32 ? 4096 : 1024);
                printf("diag: FOLDDUMP first mismatch kt=%d byte_in_tile=%d got=%02x exp=%02x\n",
                       kt, first % (hdr->mode == SC2_MODE_F32 ? 4096 : 1024), got[first], exp_act[first]);
            }
        }
        /* restore real gamma (x_off is overwritten by the graph gather) */
        memcpy(base + hdr->attn_norm_off[0], w->layer[0].attn_norm, SC2_D_MODEL * 4);
        hc_note_arena_write((uint64_t)SC2_D_MODEL * 4);
        free(tx); free(tg); free(ty); free(qa); free(exp_act);
    }
}

/* ---------------- main ---------------- */
static void watchdog(int sig) {
    (void)sig;
    const char msg[] = "host: WATCHDOG timeout, exiting\n";
    (void)!write(STDERR_FILENO, msg, sizeof(msg) - 1);
    _exit(3);
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    alarm(1200);
    signal(SIGALRM, watchdog);
    if (argc < 5) {
        fprintf(stderr, "usage: %s <libengine-sc2-v81.so> <synth2.gguf> <702|628> <refdir> [spin_us]\n", argv[0]);
        return 2;
    }
    const char *so_path = argv[1], *gguf_path = argv[2], *refdir = argv[4];
    uint32_t mode = (uint32_t)atoi(argv[3]);
    uint32_t spin_us = (argc > 5) ? (uint32_t)atoi(argv[5]) : 200u;
    if (mode != SC2_MODE_F32 && mode != SC2_MODE_Q40) {
        fprintf(stderr, "sc2: bad mode %u (explicit 702|628 only, no default)\n", mode);
        return 2;
    }
    const int is_q40 = (mode == SC2_MODE_Q40);
    /* A0 env (opt-in; unset = off, shipped behavior) */
    {
        const char *e1 = getenv("SC2_A0_TIMING");
        const char *e2 = getenv("SC2_A0_TIMING_ALT");
        const char *e3 = getenv("SC2_A0_OVERHEAD");
        const char *e4 = getenv("SC2_A0_OVERHEAD_REPS");
        const char *e5 = getenv("SC2_A0_POOL");
        const char *e6 = getenv("SC2_A0_POOL_TERMINAL");
        const char *e7 = getenv("SC2_A0_POOL_RECOVERY");
        const char *g0 = getenv("SC2_A0_GRAPH_G0");
        const char *ga = getenv("SC2_A0_GRAPH_ACTIVE");
        const char *gb = getenv("SC2_A0_GRAPH_ABBA");
        const char *gl = getenv("SC2_A0_GRAPH_LIFE");
        const char *gbl = getenv("SC2_A0_GRAPH_BLOCKS");
        if (e1 && !strcmp(e1, "1")) g_a0_timing_mode = 1;
        if (e2 && !strcmp(e2, "1")) g_a0_timing_mode = 2;
        if (e3 && !strcmp(e3, "1")) g_a0_overhead_requested = 1;
        if (e4) { int v = atoi(e4); if (v > 0) g_a0_overhead_reps_env = v; }
        if (e5 && !strcmp(e5, "1")) g_a0_pool_requested = 1;
        if (e6 && !strcmp(e6, "1")) g_a0_pool_terminal = 1;
        if (e7 && !strcmp(e7, "1")) g_a0_pool_recovery = 1;
        if (g0 && !strcmp(g0, "1")) { g_a0_graph_kind = 1; g_a0_graph_active = 0; }
        if (ga) {
            int v = atoi(ga);
            if (v == 1 || v == 2 || v == 4 || v == 8) {
                g_a0_graph_kind = 2; g_a0_graph_active = (uint32_t)v;
            } else g_a0_graph_kind = -1;
        }
        if (gb && !strcmp(gb, "1")) g_a0_graph_kind = 3;
        if (gl && !strcmp(gl, "1")) g_a0_graph_kind = 4;
        if (gbl) { int v = atoi(gbl); if (v > 0) g_a0_graph_blocks = v; }
        {   /* A0-residual kinds 5/6/7 (fresh process; last one wins) */
            const char *r1 = getenv("SC2_A0_RESID_ABBA");
            const char *r2 = getenv("SC2_A0_RESID_TOGGLE");
            const char *r3 = getenv("SC2_A0_RESID_DEBUG");
            const char *rbl = getenv("SC2_A0_RESID_BLOCKS");
            if (r1 && !strcmp(r1, "1")) g_a0_graph_kind = 5;
            if (r2 && !strcmp(r2, "1")) g_a0_graph_kind = 6;
            if (r3 && !strcmp(r3, "1")) g_a0_graph_kind = 7;
            if (rbl) { int v = atoi(rbl); if (v > 0) g_a0_resid_blocks = v; }
        }
        {   /* A0 cal-graph opt-in (fresh process per gated arm) */
            const char *cg = getenv("SC2_A0_CAL_GRAPH");
            const char *cbl = getenv("SC2_A0_CAL_BLOCKS");
            if (cg) {
                if (!strcmp(cg, "seq")) {
                    g_a0_cal_kind = 1; g_a0_cal_active = 0;
                } else if (!strcmp(cg, "p1") || !strcmp(cg, "p2") ||
                           !strcmp(cg, "p4") || !strcmp(cg, "p8")) {
                    g_a0_cal_kind = 2;
                    g_a0_cal_active = (uint32_t)atoi(cg + 1);
                } else if (!strcmp(cg, "abba")) {
                    g_a0_cal_kind = 3;
                } else if (!strcmp(cg, "0")) {
                    /* explicitly off */
                } else {
                    g_a0_cal_kind = -1;
                }
            }
            if (cbl) { int v = atoi(cbl); if (v > 0) g_a0_cal_blocks = v; }
        }
        {   /* A0-cache E1 opt-in (fresh process per gated arm) */
            const char *cg = getenv("SC2_A0_CACHE_GRAPH");
            const char *cbl = getenv("SC2_A0_CACHE_BLOCKS");
            if (cg) {
                if (!strcmp(cg, "seq")) {
                    g_a0_cache_kind = 1; g_a0_cache_active = 0;
                } else if (!strcmp(cg, "p1") || !strcmp(cg, "p2") ||
                           !strcmp(cg, "p4") || !strcmp(cg, "p8")) {
                    g_a0_cache_kind = 2;
                    g_a0_cache_active = (uint32_t)atoi(cg + 1);
                } else if (!strcmp(cg, "abba")) {
                    g_a0_cache_kind = 3;
                } else if (!strcmp(cg, "0")) {
                    /* explicitly off */
                } else {
                    g_a0_cache_kind = -1;
                }
            }
            if (cbl) { int v = atoi(cbl); if (v > 0) g_a0_cache_blocks = v; }
        }
        {   /* A0 Phase-2A gateup opt-in (fresh process per arm) */
            const char *gu = getenv("SC2_A0_GATEUP");
            const char *gubl = getenv("SC2_A0_GATEUP_BLOCKS");
            if (gu) {
                if (!strcmp(gu, "seq")) {
                    g_a0_gateup_kind = 1;
                } else if (!strcmp(gu, "p8")) {
                    g_a0_gateup_kind = 2;
                } else if (!strcmp(gu, "abba")) {
                    g_a0_gateup_kind = 3;
                } else if (!strcmp(gu, "0")) {
                    /* explicitly off */
                } else {
                    g_a0_gateup_kind = -1;
                }
            }
            if (gubl) { int v = atoi(gubl); if (v > 0) g_a0_gateup_blocks = v; }
        }
        {   /* A0 O1 QKV-reuse opt-in (fresh process per arm) */
            const char *qr = getenv("SC2_A0_QKVREUSE");
            const char *qrbl = getenv("SC2_A0_QKVREUSE_BLOCKS");
            if (qr) {
                if (!strcmp(qr, "seq")) {
                    g_a0_qkvreuse_kind = 1;
                } else if (!strcmp(qr, "p8")) {
                    g_a0_qkvreuse_kind = 2;
                } else if (!strcmp(qr, "abba")) {
                    g_a0_qkvreuse_kind = 3;
                } else if (!strcmp(qr, "0")) {
                    /* explicitly off */
                } else {
                    g_a0_qkvreuse_kind = -1;
                }
            }
            if (qrbl) { int v = atoi(qrbl); if (v > 0) g_a0_qkvreuse_blocks = v; }
        }
        {   /* A0 combined-best ABBA opt-in (fresh process per session) */
            const char *cb = getenv("SC2_A0_COMBINED");
            const char *cbbl = getenv("SC2_A0_COMBINED_BLOCKS");
            if (cb) {
                if (!strcmp(cb, "abba")) {
                    g_a0_combined_kind = 1;
                } else if (!strcmp(cb, "abba_p8")) {
                    g_a0_combined_kind = 2;
                } else if (!strcmp(cb, "0")) {
                    /* explicitly off */
                } else {
                    g_a0_combined_kind = -1;
                }
            }
            if (cbbl) { int v = atoi(cbbl); if (v > 0) g_a0_combined_blocks = v; }
        }
        {   /* A0 VT-UP1D opt-in (fresh process per session) */
            const char *vt = getenv("SC2_A0_VTOUT");
            const char *vtbl = getenv("SC2_A0_VTOUT_BLOCKS");
            if (vt) {
                if (!strcmp(vt, "seq")) {
                    g_a0_vtout_kind = 1;
                } else if (!strcmp(vt, "p8")) {
                    g_a0_vtout_kind = 2;
                } else if (!strcmp(vt, "abba")) {
                    g_a0_vtout_kind = 3;
                } else if (!strcmp(vt, "abba_seq")) {
                    g_a0_vtout_kind = 4;
                } else if (!strcmp(vt, "abba_p8")) {
                    g_a0_vtout_kind = 5;
                } else if (!strcmp(vt, "0")) {
                    /* explicitly off */
                } else {
                    g_a0_vtout_kind = -1;
                }
            }
            if (vtbl) { int v = atoi(vtbl); if (v > 0) g_a0_vtout_blocks = v; }
        }
        {   /* A0 DEFER-UP1 opt-in (fresh process per session) */
            const char *df = getenv("SC2_A0_DEFER");
            const char *dfbl = getenv("SC2_A0_DEFER_BLOCKS");
            if (df) {
                if (!strcmp(df, "seq")) {
                    g_a0_defer_kind = 1;
                } else if (!strcmp(df, "abba")) {
                    g_a0_defer_kind = 2;
                } else if (!strcmp(df, "0")) {
                    /* explicitly off */
                } else {
                    g_a0_defer_kind = -1;
                }
            }
            if (dfbl) { int v = atoi(dfbl); if (v > 0) g_a0_defer_blocks = v; }
        }
#if defined(SC2_A0_PRIV_BENCH)
        {   /* A0-PRIV-R1 bench opt-in (fresh process per session) */
            const char *pv = getenv("SC2_A0_PRIV");
            const char *pvbl = getenv("SC2_A0_PRIV_BLOCKS");
            const char *pvt = getenv("SC2_A0_PRIV_TIMING");
            if (pv) {
                if (!strcmp(pv, "seq")) {
                    g_a0_priv_kind = 1;
                } else if (!strcmp(pv, "abba")) {
                    g_a0_priv_kind = 2;
                } else if (!strcmp(pv, "gate")) {
                    g_a0_priv_kind = 3;
                } else if (!strcmp(pv, "simfail")) {
                    g_a0_priv_kind = 4;
                } else if (!strcmp(pv, "simclose")) {
                    g_a0_priv_kind = 5;
                } else if (!strcmp(pv, "recovery")) {
                    g_a0_priv_kind = 6;
                } else if (!strcmp(pv, "0")) {
                    /* explicitly off */
                } else {
                    g_a0_priv_kind = -1;
                }
            }
            if (pvbl) { int v = atoi(pvbl); if (v > 0) g_a0_priv_blocks = v; }
            if (pvt) {
                if (!strcmp(pvt, "on")) g_a0_priv_timing = 1;
                else if (!strcmp(pvt, "off")) g_a0_priv_timing = 0;
                else g_a0_priv_timing = -1;
            }
        }
#endif
        {   /* A0-K8192 opt-in (parsed BEFORE compute_layout) */
            const char *k8 = getenv("SC2_A0_K8192");
            const char *k8short = getenv("SC2_A0_K8192_FORCE_SHORT");
            if (k8) {
                if (!strcmp(k8, "1")) {
                    g_a0_k8192_scratch = 1;
                } else if (!strcmp(k8, "seq")) {
                    g_a0_k8192_scratch = 1; g_a0_k8192_kind = 1;
                } else if (!strcmp(k8, "p1") || !strcmp(k8, "p2") ||
                           !strcmp(k8, "p4") || !strcmp(k8, "p8")) {
                    g_a0_k8192_scratch = 1; g_a0_k8192_kind = 2;
                    g_a0_k8192_active = (uint32_t)atoi(k8 + 1);
                } else if (!strcmp(k8, "perf")) {
                    g_a0_k8192_scratch = 1; g_a0_k8192_kind = 3;
                } else if (!strcmp(k8, "0")) {
                    /* explicitly off */
                } else {
                    g_a0_k8192_kind = -1;
                }
            }
            if (k8short && !strcmp(k8short, "1"))
                g_a0_k8192_scratch = 0; /* test-only short-scratch negative */
        }
        printf("A0CONFIG timing_mode=%d overhead_requested=%d overhead_reps=%d pool_requested=%d graph_kind=%d graph_active=%u graph_blocks=%d resid_blocks=%d cal_kind=%d cal_active=%u cal_blocks=%d cache_kind=%d cache_active=%u cache_blocks=%d gateup_kind=%d gateup_blocks=%d qkvreuse_kind=%d qkvreuse_blocks=%d combined_kind=%d combined_blocks=%d vtout_kind=%d vtout_blocks=%d defer_kind=%d defer_blocks=%d k8192_kind=%d k8192_active=%u k8192_scratch=%d rsp_size=%zu SC2_VERSION=%u (host CLOCK_MONOTONIC; DSP qtimer raw ticks, no freq conversion in code)\n",
               g_a0_timing_mode, g_a0_overhead_requested, g_a0_overhead_reps_env,
               g_a0_pool_requested, g_a0_graph_kind, g_a0_graph_active,
               g_a0_graph_blocks, g_a0_resid_blocks,
               g_a0_cal_kind, g_a0_cal_active, g_a0_cal_blocks,
               g_a0_cache_kind, g_a0_cache_active, g_a0_cache_blocks,
               g_a0_gateup_kind, g_a0_gateup_blocks,
               g_a0_qkvreuse_kind, g_a0_qkvreuse_blocks,
               g_a0_combined_kind, g_a0_combined_blocks,
               g_a0_vtout_kind, g_a0_vtout_blocks,
               g_a0_defer_kind, g_a0_defer_blocks,
               g_a0_k8192_kind, g_a0_k8192_active, g_a0_k8192_scratch,
               sizeof(struct sc2_rsp), SC2_VERSION);
        if (g_a0_cal_kind < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_CAL_GRAPH (want seq|p1|p2|p4|p8|abba)\n");
            return 2;
        }
        if (g_a0_cache_kind < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_CACHE_GRAPH (want seq|p1|p2|p4|p8|abba)\n");
            return 2;
        }
        if (g_a0_gateup_kind < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_GATEUP (want seq|p8|abba)\n");
            return 2;
        }
        if (g_a0_qkvreuse_kind < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_QKVREUSE (want seq|p8|abba)\n");
            return 2;
        }
        if (g_a0_combined_kind < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_COMBINED (want abba|abba_p8)\n");
            return 2;
        }
        if (g_a0_vtout_kind < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_VTOUT (want seq|p8|abba|abba_seq|abba_p8)\n");
            return 2;
        }
        if (g_a0_defer_kind < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_DEFER (want seq|abba)\n");
            return 2;
        }
#if defined(SC2_A0_PRIV_BENCH)
        if (g_a0_priv_kind < 0 || g_a0_priv_timing < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_PRIV (want seq|abba|gate|simfail|simclose|recovery) or SC2_A0_PRIV_TIMING (want on|off)\n");
            return 2;
        }
#endif
        if (g_a0_graph_kind < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_GRAPH_ACTIVE (want 1|2|4|8)\n");
            return 2;
        }
        if (g_a0_k8192_kind < 0) {
            fprintf(stderr, "sc2: bad SC2_A0_K8192 (want 1|seq|p1|p2|p4|p8|perf)\n");
            return 2;
        }
    }
    char abs_path[PATH_MAX];
    if (realpath(so_path, abs_path) == NULL) {
        char cwd[PATH_MAX]; if (!getcwd(cwd, sizeof(cwd))) return 2;
        snprintf(abs_path, sizeof(abs_path), "%s/%s", cwd, so_path);
    }
    printf("sc2: mode=%u spin_us=%u (shipped spin-then-block)\n", mode, spin_us);
    resolve_effective_domain();
    printf("host: domain name=%s effective_id=%u (physical CDSP=%d)\n", g_dom_name, g_eff_domain, CDSP_DOMAIN_ID);
    struct remote_rpc_control_unsigned_module um = { .domain = (int)g_eff_domain, .enable = 1 };
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&um, sizeof(um));
    printf("host: remote_session_control(UNSIGNED_MODULE) rc=%d\n", err);
    if (err) return 1;

    gguf_model_t gm;
    if (gguf_load(gguf_path, &gm)) { fprintf(stderr, "sc2: gguf_load failed\n"); return 1; }
    sliceb_weights_t W0; char gerr[256] = {0};
    if (sliceb_weights_from_gguf(&gm, &W0, gerr, sizeof(gerr))) {
        fprintf(stderr, "sc2: weights bind failed: %s\n", gerr); return 2;
    }
    printf("sc2: loaded GGUF %s tensors=%d n_layer=%d vocab=%d\n", gguf_path, gm.ntensors, SLICEB_N_LAYER, SLICEB_VOCAB);

    /* per-desc host weights for this arm (dequantized oracle + wq blobs) */
    float *deq[SC2_N_DESC_MAX] = {0};
    uint8_t *wqblk[SC2_N_DESC_MAX] = {0};
    sliceb_weights_t Wo = W0;
    const int n_desc_host = SC2_HOST_NLAYER * (int)SC2_DK_NKIND + 1;
    if (is_q40) {
        for (int i = 0; i < n_desc_host; i++) {
            int R = 0, K = 0; desc_shape(i, SC2_HOST_NLAYER, &R, &K); int nkt = K / 32;
            deq[i] = malloc((size_t)R * K * 4);
            wqblk[i] = malloc((size_t)R * nkt * 18);
            if (!deq[i] || !wqblk[i]) { fprintf(stderr, "sc2: OOM q40 arm\n"); return 1; }
            const float *Wf = desc_wf(&W0, i);
            for (int r = 0; r < R; r++) {
                quantize_row_q4_0_ref(Wf + (size_t)r * K, (block_q4_0 *)(wqblk[i] + (size_t)r * nkt * 18), K);
                dequantize_row_q4_0((const block_q4_0 *)(wqblk[i] + (size_t)r * nkt * 18), deq[i] + (size_t)r * K, K);
            }
        }
        for (int L = 0; L < SC2_HOST_NLAYER; L++) {
            Wo.layer[L].wq = deq[SC2_DESC_L(L, SC2_DK_Q)]; Wo.layer[L].wk = deq[SC2_DESC_L(L, SC2_DK_K)];
            Wo.layer[L].wv = deq[SC2_DESC_L(L, SC2_DK_V)]; Wo.layer[L].wo = deq[SC2_DESC_L(L, SC2_DK_O)];
            Wo.layer[L].wgate = deq[SC2_DESC_L(L, SC2_DK_GATE)]; Wo.layer[L].wup = deq[SC2_DESC_L(L, SC2_DK_UP)];
            Wo.layer[L].wdown = deq[SC2_DESC_L(L, SC2_DK_DOWN)];
        }
        Wo.whead = deq[SC2_HOST_NLAYER * (int)SC2_DK_NKIND];
    }

    struct sc2_arena_header hdr;
    uint64_t arena_size = compute_layout(mode, &hdr);
    printf("sc2: arena bytes=%llu (fd < 2GiB trap-free)\n", (unsigned long long)arena_size);
    if (arena_size >= (1ull << 31)) {
        fprintf(stderr, "sc2: arena_size %llu >= 2GiB DSP cap, refused before alloc\n",
                (unsigned long long)arena_size);
        return 2;
    }
    if (g_a0_k8192_kind > 0) {
        /* K8192 preflight BEFORE alloc/arena_fill/any write: scratch
         * bounds for {12096x8192} + free-RAM floor (>= 2x arena +
         * f32 staging Wf + GGUF bytes). Loud exit 2 on refusal --
         * the shape is never silently shrunk. */
        uint64_t bb = 0, ab = 0;
        const int bok = a0k8192_raw_bounds(&hdr, mode, A0K8192_R, A0K8192_K, &bb, &ab);
        uint64_t gguf_bytes = 0;
        struct stat stbuf;
        if (stat(gguf_path, &stbuf) == 0) gguf_bytes = (uint64_t)stbuf.st_size;
        const uint64_t staging = (uint64_t)A0K8192_R * (uint64_t)A0K8192_K * 4ull;
        const uint64_t required = 2ull * arena_size + staging + gguf_bytes;
        const uint64_t avail = a0_mem_available_bytes();
        const int ram_ok = avail != 0 && avail >= required;
        printf("A0K8192PREFLIGHT kind=%d mode=%u R=%d K=%d blob_bytes=%llu act_bytes=%llu raw_blob_cap=%llu raw_act_cap=%llu raw_out_cap=%llu raw_resid_cap=%llu bounds_ok=%d arena_bytes=%llu gguf_bytes=%llu staging_wf_bytes=%llu mem_available=%llu required_floor=%llu ram_ok=%d refused_before_write=%d\n",
               g_a0_k8192_kind, mode, A0K8192_R, A0K8192_K,
               (unsigned long long)bb, (unsigned long long)ab,
               (unsigned long long)(hdr.raw_act_off - hdr.raw_blob_off),
               (unsigned long long)(hdr.raw_out_off - hdr.raw_act_off),
               (unsigned long long)(hdr.raw_resid_off - hdr.raw_out_off),
               (unsigned long long)((uint64_t)hdr.raw_blob_off + hdr.raw_size - hdr.raw_resid_off),
               bok, (unsigned long long)arena_size, (unsigned long long)gguf_bytes,
               (unsigned long long)staging, (unsigned long long)avail,
               (unsigned long long)required, ram_ok, !(bok && ram_ok));
        if (!bok || !ram_ok) {
            printf("A0K8192PREFLIGHT verdict=REFUSED mode=%u bounds_ok=%d ram_ok=%d (exit before alloc/write; shape never shrunk)\n",
                   mode, bok, ram_ok);
            return 2;
        }
    }
    if (g_a0_cal_kind > 0) {
        /* Cal preflight BEFORE alloc/arena_fill/any arena write:
         * exact cal shape in this binary, arena <= 1GiB cal bound
         * (and < 2GiB DSP cap checked above), free-RAM floor
         * >= 2*arena + GGUF bytes. Loud exit 2 on refusal; the
         * shape is never silently shrunk or substituted. */
        const int shape_ok = a0_cal_shape_ok();
        const int arena_ok = arena_size <= (1ull << 30);
        uint64_t gguf_bytes = 0;
        struct stat stbuf;
        if (stat(gguf_path, &stbuf) == 0) gguf_bytes = (uint64_t)stbuf.st_size;
        const uint64_t required = 2ull * arena_size + gguf_bytes;
        const uint64_t avail = a0_mem_available_bytes();
        const int ram_ok = avail != 0 && avail >= required;
        printf("A0CALPREFLIGHT kind=%d mode=%u shape_ok=%d d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u version=%u arena_bytes=%llu arena_le_1gib=%d gguf_bytes=%llu mem_available=%llu required_floor=%llu ram_ok=%d refused_before_write=%d\n",
               g_a0_cal_kind, mode, shape_ok, SC2_D_MODEL,
               SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB, SC2_N_HEAD,
               SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX, SC2_VERSION,
               (unsigned long long)arena_size, arena_ok,
               (unsigned long long)gguf_bytes,
               (unsigned long long)avail,
               (unsigned long long)required, ram_ok,
               !(shape_ok && arena_ok && ram_ok));
        if (!shape_ok || !arena_ok || !ram_ok) {
            printf("A0CALPREFLIGHT verdict=REFUSED mode=%u shape_ok=%d arena_ok=%d ram_ok=%d (exit before alloc/write; shape never shrunk)\n",
                   mode, shape_ok, arena_ok, ram_ok);
            return 2;
        }
    }
    if (g_a0_cache_kind > 0) {
        /* Cache preflight BEFORE alloc/arena_fill/any arena write:
         * this binary must be exactly the synth2 or cal shape (the
         * other shape's counts would be silently wrong). Loud exit 2. */
        const int shape_ok = a0_cache_shape_ok();
        printf("A0CACHEPREFLIGHT kind=%d mode=%u shape_ok=%d d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u refused_before_write=%d\n",
               g_a0_cache_kind, mode, shape_ok, SC2_D_MODEL,
               SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB,
               SC2_N_HEAD, SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX,
               !shape_ok);
        if (!shape_ok) {
            printf("A0CACHEPREFLIGHT verdict=REFUSED mode=%u shape_ok=0 (exit before alloc/write)\n",
                   mode);
            return 2;
        }
    }
    if (g_a0_gateup_kind > 0) {
        /* Gateup preflight BEFORE alloc/arena_fill/any arena write:
         * this binary must be exactly the synth2 or cal shape (the
         * other shape's fold counts would be silently wrong). */
        const int shape_ok = a0_cache_shape_ok();
        printf("A0GATEUPPREFLIGHT kind=%d mode=%u shape_ok=%d d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u refused_before_write=%d\n",
               g_a0_gateup_kind, mode, shape_ok, SC2_D_MODEL,
               SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB,
               SC2_N_HEAD, SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX,
               !shape_ok);
        if (!shape_ok) {
            printf("A0GATEUPPREFLIGHT verdict=REFUSED mode=%u shape_ok=0 (exit before alloc/write)\n",
                   mode);
            return 2;
        }
    }
    if (g_a0_qkvreuse_kind > 0) {
        /* QKV-reuse preflight BEFORE alloc/arena_fill/any arena write:
         * this binary must be exactly the synth2 or cal shape (the
         * other shape's fold counts would be silently wrong). */
        const int shape_ok = a0_cache_shape_ok();
        printf("A0QKVREUSEPREFLIGHT kind=%d mode=%u shape_ok=%d d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u refused_before_write=%d\n",
               g_a0_qkvreuse_kind, mode, shape_ok, SC2_D_MODEL,
               SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB,
               SC2_N_HEAD, SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX,
               !shape_ok);
        if (!shape_ok) {
            printf("A0QKVREUSEPREFLIGHT verdict=REFUSED mode=%u shape_ok=0 (exit before alloc/write)\n",
                   mode);
            return 2;
        }
    }
    if (g_a0_combined_kind > 0) {
        /* Combined preflight BEFORE alloc/arena_fill/any arena write:
         * this binary must be exactly the synth2 or cal shape (the
         * other shape's fold/opt-active selection would be silently
         * wrong). Loud exit 2 on refusal. */
        const int shape_ok = a0_cache_shape_ok();
        const int is_cal = a0_cal_shape_ok();
        printf("A0COMBINEDPREFLIGHT kind=%d mode=%u shape_ok=%d shape=%s d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u refused_before_write=%d\n",
               g_a0_combined_kind, mode, shape_ok,
               is_cal ? "cal" : (shape_ok ? "synth2" : "unknown"),
               SC2_D_MODEL, SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB,
               SC2_N_HEAD, SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX,
               !shape_ok);
        if (!shape_ok) {
            printf("A0COMBINEDPREFLIGHT verdict=REFUSED mode=%u shape_ok=0 (exit before alloc/write)\n",
                   mode);
            return 2;
        }
    }
    if (g_a0_vtout_kind > 0) {
        /* VT-UP1D preflight BEFORE alloc/arena_fill/any arena write:
         * this binary must be exactly the synth2 or cal shape (the
         * other shape's pop/opt-active counts would be silently
         * wrong). Loud exit 2 on refusal. */
        const int shape_ok = a0_cache_shape_ok();
        const int is_cal = a0_cal_shape_ok();
        printf("A0VTOUTPREFLIGHT kind=%d mode=%u shape_ok=%d shape=%s d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u refused_before_write=%d\n",
               g_a0_vtout_kind, mode, shape_ok,
               is_cal ? "cal" : (shape_ok ? "synth2" : "unknown"),
               SC2_D_MODEL, SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB,
               SC2_N_HEAD, SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX,
               !shape_ok);
        if (!shape_ok) {
            printf("A0VTOUTPREFLIGHT verdict=REFUSED mode=%u shape_ok=0 (exit before alloc/write)\n",
                   mode);
            return 2;
        }
    }
    if (g_a0_defer_kind > 0) {
        /* DEFER-UP1 preflight BEFORE alloc/arena_fill/any arena write:
         * this binary must be exactly the synth2 or cal shape (the
         * other shape's pop/opt counts would be silently wrong).
         * Loud exit 2 on refusal. */
        const int shape_ok = a0_cache_shape_ok();
        const int is_cal = a0_cal_shape_ok();
        printf("A0DEFERPREFLIGHT kind=%d mode=%u shape_ok=%d shape=%s d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u refused_before_write=%d\n",
               g_a0_defer_kind, mode, shape_ok,
               is_cal ? "cal" : (shape_ok ? "synth2" : "unknown"),
               SC2_D_MODEL, SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB,
               SC2_N_HEAD, SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX,
               !shape_ok);
        if (!shape_ok) {
            printf("A0DEFERPREFLIGHT verdict=REFUSED mode=%u shape_ok=0 (exit before alloc/write)\n",
                   mode);
            return 2;
        }
    }
#if defined(SC2_A0_PRIV_BENCH)
    if (g_a0_priv_kind > 0) {
        /* PRIV preflight BEFORE alloc/arena_fill/any arena write:
         * exactly synth2 or cal shape (counts are shape-exact). */
        const int shape_ok = a0_cache_shape_ok();
        const int is_cal = a0_cal_shape_ok();
        printf("A0PRIVPREFLIGHT kind=%d mode=%u shape_ok=%d shape=%s d=%u nl=%d ffn=%u vocab=%u nhead=%u nkv=%u hd=%u seqmax=%u refused_before_write=%d\n",
               g_a0_priv_kind, mode, shape_ok,
               is_cal ? "cal" : (shape_ok ? "synth2" : "unknown"),
               SC2_D_MODEL, SC2_HOST_NLAYER, SC2_FFN_DIM, SC2_VOCAB,
               SC2_N_HEAD, SC2_N_KV_HEAD, SC2_HEAD_DIM, SC2_SEQ_MAX,
               !shape_ok);
        if (!shape_ok) {
            printf("A0PRIVPREFLIGHT verdict=REFUSED mode=%u shape_ok=0 (exit before alloc/write)\n",
                   mode);
            return 2;
        }
    }
#endif
    rpcmem_init();
    void *base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)arena_size);
    if (!base) { fprintf(stderr, "sc2: rpcmem_alloc2 failed\n"); return 1; }
    int fd = rpcmem_to_fd(base);
    printf("sc2: rpcmem base=%p fd=%d size=%llu\n", base, fd, (unsigned long long)arena_size);
    if (fd < 0) return 1;
    arena_fill((uint8_t *)base, &hdr, &W0, wqblk);

    int fails = 0;
    /* WP-B VTCM-need guard at init (loud refusal + H1 cleanup probe):
     * force an oversize need in the header, expect session_init stage
     * 42 refusal with no leaked session, then restore and proceed. */
    {
        struct sc2_arena_header hdr_save = hdr;
        ((struct sc2_arena_header *)base)->vtcm_need_force = 64u * 1024 * 1024;
        hc_note_arena_write(4);
        struct session sprobe;
        int prc = session_open(&sprobe, abs_path, base, fd, arena_size, mode, spin_us);
        printf("VTCMGUARD_INIT force_need=%u probe_rc=%d expect_refused=1 stage42_or_fail_expected\n",
               64u * 1024 * 1024, prc);
        if (prc == 0) { printf("VTCMGUARD_INIT FAIL: oversize session opened\n"); fails++; session_close(&sprobe, "probe"); }
        else if (sprobe.handle) {
            if (sprobe.queue) { int qe = dspqueue_close(sprobe.queue); printf("VTCMGUARD_INIT probe_queue_close rc=0x%x\n", qe); sprobe.queue = NULL; }
            { int me = fastrpc_munmap((int)g_eff_domain, fd, base, (int)arena_size); printf("VTCMGUARD_INIT probe_munmap rc=%d (host-side release for retry)\n", me); }
            int ce = engine_iface_close(sprobe.handle);
            printf("VTCMGUARD_INIT probe_close rc=%d (DSP ctx cleaned by hardened init)\n", ce); sprobe.handle = 0;
        }
        memcpy(base, &hdr_save, sizeof(hdr_save));
        hdr = hdr_save;
        arena_fill((uint8_t *)base, &hdr, &W0, wqblk);
    }
    if (g_a0_pool_terminal)
        return a0_pool_terminal_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                      mode, spin_us, &hdr, &W0, wqblk);
    if (g_a0_pool_recovery) {
        int rf = a0_pool_recovery_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                        mode, spin_us, &hdr, &W0, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return rf ? 1 : 0;
    }
    if (g_a0_k8192_kind > 0) {
        int kf = a0_k8192_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                mode, spin_us, &hdr, &W0, wqblk, refdir);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return kf ? 1 : 0;
    }
    if (g_a0_graph_kind == 1 || g_a0_graph_kind == 2) {
        int gf = a0_graph_gate_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk,
                                     (int)g_a0_graph_active);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_graph_kind == 3) {
        int gf = a0_graph_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_graph_kind == 4) {
        int gf = a0_graph_life_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_graph_kind == 5) {
        int gf = a0_resid_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_graph_kind == 6) {
        int gf = a0_resid_toggle_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                       mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_graph_kind == 7) {
        int gf = a0_resid_debug_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                      mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_cal_kind == 1 || g_a0_cal_kind == 2) {
        int gf = a0_cal_gate_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                   mode, spin_us, &hdr, &Wo, wqblk,
                                   (int)g_a0_cal_active);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_cal_kind == 3) {
        int gf = a0_cal_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                   mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_cache_kind == 1 || g_a0_cache_kind == 2) {
        int gf = a0_cache_gate_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk,
                                     (int)g_a0_cache_active);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_cache_kind == 3) {
        int gf = a0_cache_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_gateup_kind == 1 || g_a0_gateup_kind == 2) {
        int gf = a0_gateup_gate_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                      mode, spin_us, &hdr, &Wo, wqblk,
                                      g_a0_gateup_kind == 2 ? 8 : 0);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_gateup_kind == 3) {
        int gf = a0_gateup_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                      mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_qkvreuse_kind == 1 || g_a0_qkvreuse_kind == 2) {
        int gf = a0_qkvreuse_gate_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                        mode, spin_us, &hdr, &Wo, wqblk,
                                        g_a0_qkvreuse_kind == 2 ? 8 : 0);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_qkvreuse_kind == 3) {
        int gf = a0_qkvreuse_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                        mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_combined_kind == 1 || g_a0_combined_kind == 2) {
        int gf = a0_combined_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                        mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_defer_kind == 1) {
        int gf = a0_defer_gate_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_defer_kind >= 2) {
        int gf = a0_defer_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_vtout_kind == 1 || g_a0_vtout_kind == 2) {
        int gf = a0_vtout_gate_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk,
                                     g_a0_vtout_kind == 2 ? 8 : 0);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
    if (g_a0_vtout_kind >= 3) {
        int gf = a0_vtout_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                     mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return gf ? 1 : 0;
    }
#if defined(SC2_A0_PRIV_BENCH)
    if (g_a0_priv_kind > 0) {
        int pf = 1;
        if (g_a0_priv_kind == 1)
            pf = a0_priv_seq_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                   mode, spin_us, &hdr, &Wo, wqblk);
        else if (g_a0_priv_kind == 2)
            pf = a0_priv_abba_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                    mode, spin_us, &hdr, &Wo, wqblk);
        else if (g_a0_priv_kind == 3)
            pf = a0_priv_gate_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                    mode, spin_us, &hdr, &Wo, wqblk);
        else if (g_a0_priv_kind == 4)
            pf = a0_priv_simfail_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                       mode, spin_us, &hdr, &Wo, wqblk);
        else if (g_a0_priv_kind == 5)
            pf = a0_priv_simclose_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                        mode, spin_us, &hdr, &Wo, wqblk);
        else if (g_a0_priv_kind == 6)
            pf = a0_priv_recovery_phase(abs_path, (uint8_t *)base, fd, arena_size,
                                        mode, spin_us, &hdr, &Wo, wqblk);
        for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
        rpcmem_free(base);
        rpcmem_deinit();
        return pf ? 1 : 0;
    }
#endif
    if (g_a0_pool_requested)
        fails += a0_pool_phase(abs_path, (uint8_t *)base, fd, arena_size,
                               mode, spin_us, &hdr, &W0, wqblk);
    struct session s;
    if (session_open(&s, abs_path, base, fd, arena_size, mode, spin_us) != 0) {
        printf("RESULT session=open FAIL\n"); return 1;
    }
    {   /* ping sanity */
        uint32_t y = 0;
        int e = engine_iface_ping(s.handle, 42u, &y);
        printf("host: ping rc=%d y=%u expect=%u\n", e, y, 42u * 2654435761u + 1u);
        if (e != 0 || y != 42u * 2654435761u + 1u) fails++;
    }

    if (getenv("SC2_DIAG")) diag_phase(&s, (uint8_t *)base, &hdr, &W0, wqblk);
    fails += parity_phase(&s, (uint8_t *)base, &hdr, refdir);
    if (g_a0_overhead_requested) fails += a0_overhead_phase(&s, (uint8_t *)base, &hdr);
    fails += guard_phase(&s, (uint8_t *)base, &hdr);
    fails += graph_phase(&s, (uint8_t *)base, &hdr, &Wo, is_q40);
    fails += bench_phase(&s, &hdr);
    if (fails) printf("sc2: FAILS so far=%d (continuing to transport for evidence)\n", fails);

    /* ---- transport: policy comparison + survival ---- */
    uint64_t *survival = malloc(10000 * sizeof(uint64_t));
    size_t survival_n = 0;
    if (bench_policy(&s, "warmup_transport_shipped", spin_us, 200, NULL, NULL)) fails++;
    if (bench_policy(&s, "transport_blocking_only", 0, 1000, NULL, NULL)) fails++;
    if (bench_policy(&s, "transport_spin50_then_block", 50, 1000, NULL, NULL)) fails++;
    if (bench_policy(&s, "transport_spin200_then_block", 200, 1000, NULL, NULL)) fails++;
    {
        int bad_ok = 0, bad_tried = 0;
        size_t done = 0;
        while (done < 10000) {
            uint64_t rt = 0;
            if (transport_one(&s, spin_us, &rt) != 0) { printf("sc2: SURVIVAL transport fail at %zu\n", done); fails++; break; }
            survival[survival_n++] = rt;
            done++;
            if (done % 1000 == 0 && done < 10000) {
                /* >=10 bad packets interspersed, all answered with error */
                struct sc2_req req; struct sc2_rsp rsp;
                for (int b = 0; b < 2; b++) {
                    memset(&req, 0, sizeof(req));
                    if (b == 0) { req.op = 99u; }
                    else { req.op = SC2_OP_SUBMIT_TOKEN; req.flags = SC2_FLAG_TRANSPORT_ONLY; req.token = 99999u; req.pos = 0; }
                    bad_tried++;
                    if (sync_packet(&s, &req, 1, 0, 0, spin_us, &rsp, NULL) == 0 && rsp.status < 0) bad_ok++;
                    else printf("sc2: SURVIVAL bad-packet %d wrong answer status=%d\n", b, (int)rsp.status);
                }
            }
            if (done == 5000) {
                struct sc2_req req; struct sc2_rsp rsp;
                memset(&req, 0, sizeof(req));
                req.op = SC2_OP_SUBMIT_TOKEN; req.flags = SC2_FLAG_TRANSPORT_ONLY;
                bad_tried++;
                if (sync_packet(&s, &req, 0 /*bad magic*/, 0, 0, spin_us, &rsp, NULL) == 0 &&
                    rsp.status == SC2_ST_BAD_MAGIC) bad_ok++;
                else printf("sc2: SURVIVAL bad-magic wrong answer status=%d\n", (int)rsp.status);
                /* seq mismatch: valid magic, wrong seq (consumes one slot) */
                memset(&req, 0, sizeof(req));
                req.op = SC2_OP_SUBMIT_TOKEN; req.flags = SC2_FLAG_TRANSPORT_ONLY;
                bad_tried++;
                if (sync_packet(&s, &req, 1, 1, s.seq_next + 5, spin_us, &rsp, NULL) == 0 &&
                    rsp.status == SC2_ST_SEQ) bad_ok++;
                else printf("sc2: SURVIVAL bad-seq wrong answer status=%d\n", (int)rsp.status);
            }
        }
        printf("SURVIVAL transport_done=%zu bad_answered=%d/%d\n", done, bad_ok, bad_tried);
        if (done < 10000 || bad_ok < 10) fails++;
    }
    report("transport_survival_shipped", survival, survival_n, 0);
    double surv_p99 = percentile_us(survival, survival_n, 0.99);
    printf("TRANSPORT shipped_p99_us=%.3f gate_us=500.000 (2%% of 25ms ref token)\n", surv_p99);
    if (surv_p99 >= 500.0) fails++;
    free(survival);

    {
        uint64 seen=0, bad=0, guard=0, fault=0, computed=0, transport=0, gcalls=0, gbad=0;
        uint32_t alive=0, wt=0, fterm=0;
        int e = session_stats(&s, "pre-fault", &seen, &bad, &guard, &fault, &computed,
                              &transport, &gcalls, &gbad, &alive, &wt, &fterm);
        if (e != 0 || seen != s.submitted || !alive || wt != s.worker_tid ||
            computed != (uint64)SEQ_LEN || transport < 10000 ||
            bad < 10 || guard < 6 || gbad != 0 || fterm != 0) {
            printf("sc2: STATS pre-fault check FAIL\n"); fails++;
        }
    }

    /* ---- fault -> teardown/reopen ---- */
    {
        struct sc2_req req; struct sc2_rsp rsp;
        memset(&req, 0, sizeof(req)); req.op = SC2_OP_FAULT_INJECT;
        if (sync_packet(&s, &req, 1, 0, 0, spin_us, &rsp, NULL) != 0 ||
            rsp.status != SC2_ST_FAULT_TERMINAL) {
            printf("FAULT inject wrong answer status=%d\n", (int)rsp.status); fails++;
        }
        uint64_t tok_before = rsp.tokens_done;
        memset(&req, 0, sizeof(req));
        req.op = SC2_OP_SUBMIT_TOKEN; req.token = 11; req.pos = 0;
        if (sync_packet(&s, &req, 1, 0, 0, spin_us, &rsp, NULL) != 0 ||
            rsp.status != SC2_ST_FAULT_TERMINAL || rsp.tokens_done != tok_before) {
            printf("FAULT post-inject submit wrong answer status=%d tokens_done=%llu expect %llu\n",
                   (int)rsp.status, (unsigned long long)rsp.tokens_done, (unsigned long long)tok_before);
            fails++;
        } else {
            printf("FAULT terminal latched: inject+post-submit answered FAULT_TERMINAL, tokens_done=%llu unchanged\n",
                   (unsigned long long)tok_before);
        }
        uint64 seen=0, bad=0, guard=0, fault=0, computed=0, transport=0, gcalls=0, gbad=0;
        uint32_t alive=0, wt=0, fterm=0;
        int e = session_stats(&s, "faulted", &seen, &bad, &guard, &fault, &computed,
                              &transport, &gcalls, &gbad, &alive, &wt, &fterm);
        if (e != 0 || fault < 2 || fterm != 1 || computed != (uint64)SEQ_LEN) {
            printf("sc2: STATS faulted check FAIL\n"); fails++;
        }
    }
    if (session_close(&s, "faulted") != 0) { printf("sc2: faulted session teardown FAIL\n"); fails++; }

    /* reopen on a freshly filled arena (same fd/base, re-mmap) */
    arena_fill((uint8_t *)base, &hdr, &W0, wqblk);
    struct session s2;
    if (session_open(&s2, abs_path, base, fd, arena_size, mode, spin_us) != 0) {
        printf("RESULT session=reopen FAIL\n"); fails++;
    } else {
        cpu_ref_model_t ref2;
        if (cpu_ref_init(&ref2, &Wo, 0)) { fprintf(stderr, "sc2: OOM reopen oracle\n"); fails++; }
        else {
            cpu_ref_step(&ref2, SEQ_TOKENS[0], 0);
            struct sc2_req req; struct sc2_rsp rsp;
            memset(&req, 0, sizeof(req));
            req.op = SC2_OP_SUBMIT_TOKEN; req.token = (uint32_t)SEQ_TOKENS[0]; req.pos = 0;
            if (sync_packet(&s2, &req, 1, 0, 0, spin_us, &rsp, NULL) != 0 || rsp.status != SC2_ST_OK) {
                printf("REOPEN compute status=%d FAIL\n", (int)rsp.status); fails++;
            } else {
                metrics_t mm = metrics_of((const float *)(base + hdr.logits_off[0]), ref2.logits, SC2_VOCAB);
                printf("REOPEN compute logits cos=%.8f maxabs_rel=%.3g argmax=%u oracle_argmax=%d\n",
                       mm.cos, mm.maxref > 0 ? mm.maxabs/mm.maxref : mm.maxabs, rsp.argmax, ref2.argmax);
                double gate = is_q40 ? 0.999 : 0.9999;
                if (mm.cos < gate || rsp.argmax != (uint32_t)ref2.argmax) fails++;
            }
            cpu_ref_free(&ref2);
        }
        for (int i = 0; i < 10; i++) {
            uint64_t rt = 0;
            if (transport_one(&s2, spin_us, &rt) != 0) { printf("REOPEN transport fail\n"); fails++; break; }
        }
        uint64 seen=0, bad=0, guard=0, fault=0, computed=0, transport=0, gcalls=0, gbad=0;
        uint32_t alive=0, wt=0, fterm=0;
        int e = session_stats(&s2, "reopened", &seen, &bad, &guard, &fault, &computed,
                              &transport, &gcalls, &gbad, &alive, &wt, &fterm);
        if (e != 0 || seen != s2.submitted || computed != 1 || transport != 10 ||
            bad != 0 || fault != 0) {
            printf("sc2: STATS reopened check FAIL\n"); fails++;
        }
        if (session_close(&s2, "reopened") != 0) { printf("sc2: reopened session close FAIL\n"); fails++; }
    }

    for (int i = 0; i < n_desc_host; i++) { free(deq[i]); free(wqblk[i]); }
    rpcmem_free(base);
    rpcmem_deinit();
    printf("RESULT mode=%u overall=%s fails=%d\n", mode, fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
