/* SC3 S1 session DSP (isolated native dspqueue session).
 * Contract: the sc3-session design note.
 *
 * One reusable core: callback dspqueue worker + a single sess_gemv
 * helper (bench: w2_actprep_mode732(cls(desc.mode)) -> DMA strips
 * nth=8 -> 628 in-body mode2 | 731/670 probe post-epilogue ->
 * cleans; returns asc_bits). SESSION_GEMV (S1) and the future S2
 * compute_token both call this helper; no second strip loop exists.
 * Mechanism cloned from the shipped SC2 session (init_fail frees
 * all and leaves the handle reusable, FAULT_TERMINAL latch until
 * QUIT+stop, seq discipline, callback import) and the S0 join_gemv
 * strip loop; shipped gemv_kernels.c/elem_hvx.c are LINKED only.
 * No pooled/A0 flag machinery is carried over.
 */
#ifndef SC3_LOOP_SHIFT /* with SC3_ALIGN128 every function begins on a 128-byte line; 32 bytes of nop then keep the ends of these functions' long loops off such lines (sim-test/loop-starts.py --128) */
#ifdef SC3_ALIGN128
#define SC3_LOOP_SHIFT __asm__ __volatile__(".rept 8\n{ nop }\n.endr");
#else
#define SC3_LOOP_SHIFT
#endif
#endif
#include "sc3_kv_keq.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <HAP_farf.h>
#include <HAP_compute_res.h>
#include <HAP_mem.h>
/* Older firmware shells (the Retroid's vela image, for one) do not export HAP_mem_request; a strong
 * reference would make the skeleton fail to load there at all. Extended arenas are only asked for
 * from v81 on (the loader sets far_ok from the library's version), so where the symbol is missing
 * there are no extended arenas to map and the call never happens; the guards below say so. */
__attribute__((weak)) extern int HAP_mem_request(HAP_mem_req_payload_t *mem_payload);
#include <HAP_power.h>
#include "../sc3_power.h"
#include <HAP_dcvs.h>
#include <HAP_perf.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_thread.h>
#include <qurt_timer.h>
#include <dspqueue.h>
#include "sc3session_iface.h"
#include "sc3_session_layout.h"
#include "gemv_kernels.h"
#include "elem_hvx.h"
#ifdef SC3_QWEN4_MOE
#include "sc3_moe_route.h"
#ifdef SC3_QWEN4_MOE_POOL
#include "sc3_qwen4_moe_pool.h"
#ifdef SC3_QWEN4_MOE_OPT
#include "sc3_qwen4_moe_opt.h"
#endif
#ifdef SC3_MOE_ANY
#include "sc3_moe_any.h"
#endif
#endif
#endif
#if defined(SC3_P3_PROF) && defined(SC3_P3_PFPROF)
#error "SC3_P3_PROF and SC3_P3_PFPROF are mutually exclusive (legacy PROF stays off in A1-1)"
#endif
#if defined(SC3_P3_PF_SWIGLU_CHECK) && !defined(SC3_P3_PF_SWIGLU_HVX)
#error "SC3_P3_PF_SWIGLU_CHECK requires SC3_P3_PF_SWIGLU_HVX"
#endif
#if defined(SC3_P3_PF_SWIGLU_CHECK) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_SWIGLU_CHECK requires SC3_P3_PFPROF (telemetry rides the 128B publish only)"
#endif
#if defined(SC3_P3_PF_SWIGLU_HVX) && !defined(SC3_M5_PREFILL)
#error "SC3_P3_PF_SWIGLU_HVX requires SC3_M5_PREFILL (prefill stage-7 slot)"
#endif
#if defined(SC3_P3_PF_SWIGLU_HVX) && !defined(SC3_P3_POOL)
#error "SC3_P3_PF_SWIGLU_HVX requires SC3_P3_POOL (pool quiescence guard)"
#endif
#if defined(SC3_P3_PF_SWIGLU_HVX) && !defined(SC3_P3_W3)
#error "SC3_P3_PF_SWIGLU_HVX requires SC3_P3_W3"
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL) && !defined(SC3_P3_PF_SWIGLU_HVX)
#error "SC3_P3_PF_SWIGLU_POOL requires SC3_P3_PF_SWIGLU_HVX"
#endif
/* Validated Branch B: POOL does not require PFPROF (dev required it only
 * because dev timing rode the 128B publish; dispatch + all timing
 * brackets are independently PFPROF-guarded). PFPROF stays required
 * for CHECK telemetry only. */
#if defined(SC3_P3_PF_SWIGLU_POOL) && defined(SC3_P3_PF_SWIGLU_CHECK)
#error "SC3_P3_PF_SWIGLU_POOL forbids SC3_P3_PF_SWIGLU_CHECK (CHECK pollutes pool windows; run stays CHECK reference)"
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL) && defined(SC3_P3_PROF)
#error "SC3_P3_PF_SWIGLU_POOL forbids SC3_P3_PROF (legacy PROF stays off in pool dev builds)"
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL) && !defined(SC3_P3_PF_SWIGLU_POOL)
#error "SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL requires SC3_P3_PF_SWIGLU_POOL (NC-B1 dev only)"
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT) && !defined(SC3_P3_PF_SWIGLU_POOL)
#error "SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT requires SC3_P3_PF_SWIGLU_POOL (NC-B2 dev only)"
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE) && !defined(SC3_P3_PF_SWIGLU_POOL)
#error "SC3_P3_PF_SWIGLU_POOL_WAKE requires SC3_P3_PF_SWIGLU_POOL (wake floor dev only)"
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL) && defined(SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT)
#error "SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL and TIMEOUT are mutually exclusive (NC-B1/NC-B2 separate builds)"
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE) && (defined(SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL) || defined(SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT))
#error "SC3_P3_PF_SWIGLU_POOL_WAKE is mutually exclusive with POOL force injection (separate dev builds)"
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD) && !defined(SC3_P3_PF_SWIGLU_POOL)
#error "SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD requires SC3_P3_PF_SWIGLU_POOL (two-generation build lives in the pool window)"
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD) && defined(SC3_P3_PF_SWIGLU_POOL_WAKE)
#error "SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD is mutually exclusive with SC3_P3_PF_SWIGLU_POOL_WAKE (wake floor already measured)"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL) && !defined(SC3_M5_PREFILL)
#error "SC3_P3_PF_RMSNORM_POOL requires SC3_M5_PREFILL (prefill s1/s6 RMSNorm)"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL) && !defined(SC3_P3_POOL)
#error "SC3_P3_PF_RMSNORM_POOL requires SC3_P3_POOL (existing 8-context pool fan-out)"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL) && !defined(SC3_P3_W3)
#error "SC3_P3_PF_RMSNORM_POOL requires SC3_P3_W3"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL) && defined(SC3_P3_PROF)
#error "SC3_P3_PF_RMSNORM_POOL forbids SC3_P3_PROF (legacy PROF stays off)"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK) && !defined(SC3_P3_PF_RMSNORM_POOL)
#error "SC3_P3_PF_RMSNORM_POOL_CHECK requires SC3_P3_PF_RMSNORM_POOL (D2 probe)"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_RMSNORM_POOL_CHECK requires SC3_P3_PFPROF (dev publish rides pfprof)"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL) && !defined(SC3_P3_PF_RMSNORM_POOL)
#error "SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL requires SC3_P3_PF_RMSNORM_POOL (NC-1 dev only)"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT) && !defined(SC3_P3_PF_RMSNORM_POOL)
#error "SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT requires SC3_P3_PF_RMSNORM_POOL (NC-2 dev only)"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL) && defined(SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT)
#error "SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL and FORCE_TIMEOUT are mutually exclusive (separate dev builds)"
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK) && (defined(SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL) || defined(SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT))
#error "SC3_P3_PF_RMSNORM_POOL_CHECK is mutually exclusive with RMSPOOL force injection (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX) && !defined(SC3_M5_PREFILL)
#error "SC3_P3_PF_STAGE3_CONV_HVX requires SC3_M5_PREFILL (prefill-only fused widen)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX) && !defined(SC3_P3_POOL)
#error "SC3_P3_PF_STAGE3_CONV_HVX requires SC3_P3_POOL (worker pool)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX) && !defined(SC3_P3_W3)
#error "SC3_P3_PF_STAGE3_CONV_HVX requires SC3_P3_W3"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX) && !defined(SC3_P3_W4)
#error "SC3_P3_PF_STAGE3_CONV_HVX requires SC3_P3_W4"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX) && !defined(SC3_P3_PF_SWIGLU_HVX)
#error "SC3_P3_PF_STAGE3_CONV_HVX requires SC3_P3_PF_SWIGLU_HVX (widen64 idiom)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX) && defined(SC3_P3_PROF)
#error "SC3_P3_PF_STAGE3_CONV_HVX forbids SC3_P3_PROF (legacy PROF stays off)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK) && !defined(SC3_P3_PF_STAGE3_CONV_HVX)
#error "SC3_P3_PF_STAGE3_CONV_CHECK requires SC3_P3_PF_STAGE3_CONV_HVX (SS5 bit proof)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_STAGE3_CONV_CHECK requires SC3_P3_PFPROF (dev publish rides pfprof)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK) && (defined(SC3_P3_PF_SWIGLU_CHECK) || defined(SC3_P3_PF_RMSNORM_POOL_CHECK))
#error "SC3_P3_PF_STAGE3_CONV_CHECK is mutually exclusive with other CHECK facets (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL) && !defined(SC3_P3_PF_STAGE3_CONV_HVX)
#error "SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL requires SC3_P3_PF_STAGE3_CONV_HVX (NC-S33 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL requires SC3_P3_PFPROF (NC-S33 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK) && defined(SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL)
#error "SC3_P3_PF_STAGE3_CONV_CHECK is mutually exclusive with FORCE_LOCKFAIL (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH) && !defined(SC3_P3_PF_STAGE3_CONV_HVX)
#error "SC3_P3_PF_STAGE3_MBATCH requires SC3_P3_PF_STAGE3_CONV_HVX (Phase-2 bundles Phase-1B widen)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH) && !defined(SC3_M5_PREFILL)
#error "SC3_P3_PF_STAGE3_MBATCH requires SC3_M5_PREFILL (prefill-only M-batch)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH) && !defined(SC3_P3_POOL)
#error "SC3_P3_PF_STAGE3_MBATCH requires SC3_P3_POOL (worker pool)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH) && !defined(SC3_P3_W3)
#error "SC3_P3_PF_STAGE3_MBATCH requires SC3_P3_W3"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH) && !defined(SC3_P3_W4)
#error "SC3_P3_PF_STAGE3_MBATCH requires SC3_P3_W4"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH) && defined(SC3_P3_PROF)
#error "SC3_P3_PF_STAGE3_MBATCH forbids SC3_P3_PROF (legacy PROF stays off)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH) && defined(SC3_P3_PF_STAGE3_CONV_CHECK)
#error "SC3_P3_PF_STAGE3_MBATCH is mutually exclusive with CONV_CHECK (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL) && !defined(SC3_P3_PF_STAGE3_MBATCH)
#error "SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL requires SC3_P3_PF_STAGE3_MBATCH (NC-MB1 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL requires SC3_P3_PFPROF (NC-MB1 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT) && !defined(SC3_P3_PF_STAGE3_MBATCH)
#error "SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT requires SC3_P3_PF_STAGE3_MBATCH (NC-MB2 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT requires SC3_P3_PFPROF (NC-MB2 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL) && defined(SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT)
#error "SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL and FORCE_TIMEOUT are mutually exclusive (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && !defined(SC3_P3_PF_STAGE3_MBATCH)
#error "SC3_P3_PF_STAGE3_ABATCH requires SC3_P3_PF_STAGE3_MBATCH (Phase-3 bundles Phase-2 append-all ordering)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && !defined(SC3_P3_PF_STAGE3_CONV_HVX)
#error "SC3_P3_PF_STAGE3_ABATCH requires SC3_P3_PF_STAGE3_CONV_HVX (Phase-3 bundles Phase-1B widen)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && !defined(SC3_M5_PREFILL)
#error "SC3_P3_PF_STAGE3_ABATCH requires SC3_M5_PREFILL (prefill-only batched attention)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && !defined(SC3_P3_POOL)
#error "SC3_P3_PF_STAGE3_ABATCH requires SC3_P3_POOL (worker pool)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && !defined(SC3_P3_W3)
#error "SC3_P3_PF_STAGE3_ABATCH requires SC3_P3_W3"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && !defined(SC3_P3_W4)
#error "SC3_P3_PF_STAGE3_ABATCH requires SC3_P3_W4"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && defined(SC3_P3_PROF)
#error "SC3_P3_PF_STAGE3_ABATCH forbids SC3_P3_PROF (legacy PROF stays off)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && defined(SC3_P3_PF_STAGE3_CONV_CHECK)
#error "SC3_P3_PF_STAGE3_ABATCH is mutually exclusive with CONV_CHECK (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL) && !defined(SC3_P3_PF_STAGE3_ABATCH)
#error "SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL requires SC3_P3_PF_STAGE3_ABATCH (NC-AB1 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL requires SC3_P3_PFPROF (NC-AB1 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT) && !defined(SC3_P3_PF_STAGE3_ABATCH)
#error "SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT requires SC3_P3_PF_STAGE3_ABATCH (NC-AB2 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT requires SC3_P3_PFPROF (NC-AB2 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL) && defined(SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT)
#error "SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL and FORCE_TIMEOUT are mutually exclusive (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && !defined(SC3_P3_PF_STAGE3_ABATCH)
#error "SC3_P3_PF_STAGE3_ABPACK requires SC3_P3_PF_STAGE3_ABATCH (epilogue pack lives inside the kind-15 task)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && !defined(SC3_P3_PF_STAGE3_MBATCH)
#error "SC3_P3_PF_STAGE3_ABPACK requires SC3_P3_PF_STAGE3_MBATCH (Phase-3 bundles Phase-2 append-all ordering)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && !defined(SC3_P3_PF_STAGE3_CONV_HVX)
#error "SC3_P3_PF_STAGE3_ABPACK requires SC3_P3_PF_STAGE3_CONV_HVX (Phase-3 bundles Phase-1B widen)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && !defined(SC3_M5_PREFILL)
#error "SC3_P3_PF_STAGE3_ABPACK requires SC3_M5_PREFILL (prefill-only batched attention)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && !defined(SC3_P3_POOL)
#error "SC3_P3_PF_STAGE3_ABPACK requires SC3_P3_POOL (worker pool)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && !defined(SC3_P3_W3)
#error "SC3_P3_PF_STAGE3_ABPACK requires SC3_P3_W3"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && !defined(SC3_P3_W4)
#error "SC3_P3_PF_STAGE3_ABPACK requires SC3_P3_W4"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && defined(SC3_P3_PROF)
#error "SC3_P3_PF_STAGE3_ABPACK forbids SC3_P3_PROF (legacy PROF stays off)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && defined(SC3_P3_PF_STAGE3_CONV_CHECK)
#error "SC3_P3_PF_STAGE3_ABPACK is mutually exclusive with CONV_CHECK (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK) && defined(SC3_P3_PF_STAGE3_AB_CHECK)
#error "SC3_P3_PF_STAGE3_ABPACK is mutually exclusive with AB_CHECK (separate dev builds; AB_CHECK compiles the pack form via its own macro)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL) && !defined(SC3_P3_PF_STAGE3_ABPACK)
#error "SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL requires SC3_P3_PF_STAGE3_ABPACK (NC-PK1 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL requires SC3_P3_PFPROF (NC-PK1 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT) && !defined(SC3_P3_PF_STAGE3_ABPACK)
#error "SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT requires SC3_P3_PF_STAGE3_ABPACK (NC-PK2 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT requires SC3_P3_PFPROF (NC-PK2 dev only)"
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL) && defined(SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT)
#error "SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL and FORCE_TIMEOUT are mutually exclusive (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK) && !defined(SC3_P3_POOL)
#error "SC3_P3_PF_STAGE3_AB_CHECK requires SC3_P3_POOL (prefill window invariants; CHECK-exclusivity is vs ABATCH/MBATCH/PROF/other CHECK publishes)"
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK) && defined(SC3_P3_PF_SWIGLU_CHECK)
#error "SC3_P3_PF_STAGE3_AB_CHECK is mutually exclusive with SWIGLU_CHECK (separate publish vehicles)"
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK) && defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
#error "SC3_P3_PF_STAGE3_AB_CHECK is mutually exclusive with RMSNORM_POOL_CHECK (separate publish vehicles)"
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK) && defined(SC3_P3_PF_STAGE3_CONV_CHECK)
#error "SC3_P3_PF_STAGE3_AB_CHECK is mutually exclusive with CONV_CHECK (separate publish vehicles)"
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK) && defined(SC3_P3_PF_STAGE3_ABATCH)
#error "SC3_P3_PF_STAGE3_AB_CHECK is mutually exclusive with ABATCH (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK) && defined(SC3_P3_PF_STAGE3_MBATCH)
#error "SC3_P3_PF_STAGE3_AB_CHECK is mutually exclusive with MBATCH (separate dev builds)"
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK) && !defined(SC3_P3_PFPROF)
#error "SC3_P3_PF_STAGE3_AB_CHECK requires SC3_P3_PFPROF (publish vehicle)"
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK) && defined(SC3_P3_PROF)
#error "SC3_P3_PF_STAGE3_AB_CHECK forbids SC3_P3_PROF"
#endif
#ifdef SC3_M5_PREFILL
#include "sc3_hmx_prefill.h"
#endif
#if defined(SC3_P3_W6) && (!defined(SC3_P3_W5_8T) || !defined(SC3_P3_W4) || !defined(SC3_P3_W3))
#error "SC3_P3_W6 requires SC3_P3_W3, SC3_P3_W4, and SC3_P3_W5_8T"
#endif
#if defined(SC3_P3_W5_8T) && defined(SC3_P3_W4_DEPTH4)
#error "SC3_P3_W5_8T (8 threads) is incompatible with SC3_P3_W4_DEPTH4 (VTCM 8*wb)"
#endif
#if defined(SC3_P3_W5_8T) && !defined(SC3_P3_W2)
#error "SC3_P3_W5_8T requires SC3_P3_W2"
#endif
#if defined(SC3_P3_W4_DEPTH4) && (!defined(SC3_P3_POOL) || !defined(SC3_P3_W2))
#error "SC3_P3_W4_DEPTH4 requires SC3_P3_POOL and SC3_P3_W2 (3+1 = 4 workers)"
#endif
#ifdef SC3_P3_POOL
#include <stdio.h>
#include <qurt_sem.h>
#ifdef SC3_P3_W2
#ifdef SC3_P3_W5_8T
#define SC3_P3_NWORKERS (SC3_POOL_THREADS - 1u) /* 7 background + main thread = 8 HVX contexts; v73: 3 + 1 */
#define SC3_P3_NTHREADS SC3_POOL_THREADS
#else
#define SC3_P3_NWORKERS 3u /* 3 background + main thread = 4 HVX contexts */
#define SC3_P3_NTHREADS 4u
#endif
#else
#define SC3_P3_NWORKERS 4u
#define SC3_P3_NTHREADS 4u
#endif
#ifdef SC3_TWIN_SESSION /* v73: the session's code runs on a twin's half, too (sc3_twin.inc), and v73's frames are larger (sc3_chip_old.h): 64 KB for every half: the deepest path seen was 28 KB (sim-test/chip/stack.sh, 2026-12-29), and calls through pointers are not counted */
#if !defined SC3_TWINS || !defined SC3_P3_OPT || !defined SC3_P3_W2
#error "SC3_TWIN_SESSION needs SC3_TWINS, SC3_P3_OPT and SC3_P3_W2"
#endif
#define SC3_P3_STK_BYTES 65536u
#define SC3_TWIN_OFF(w) ((w).twin >= 2u) /* a share without a thread of its own: beside a worker (2) or beside the session (3) */
/* The session's thread carries share 0 beside its own: HVX is locked once for both, so every lock of this library goes through the twin's count (sc3_share_hvx calls the real ones) */
static int sc3_share_hvx(int lock);
#define qurt_hvx_lock(m) ((void)(m), sc3_share_hvx(1))
#define qurt_hvx_unlock() sc3_share_hvx(0)
/* and where it waits for the pool, share 0 must get its turn */
#define SC3_POOL_WAITING(c) (sc3_share_yield(), atomic_load_explicit(&(c)->pool_done, memory_order_acquire) < SC3_P3_NWORKERS)
#else
#define SC3_P3_STK_BYTES 16384u
#define SC3_TWIN_OFF(w) ((w).twin == 2u)
#define SC3_POOL_WAITING(c) (atomic_load_explicit(&(c)->pool_done, memory_order_acquire) < SC3_P3_NWORKERS)
#endif
struct sc3_ctx;
#ifdef SC3_QWEN4_GDN
#include "sc3_gdn.h"
#endif
#ifdef SC3_QWEN4_GDN_OPT
#include "sc3_gdn_opt.h"
#ifdef SC3_TWO_TOK
#include "sc3_gdn_tokens.h"
#include "sc3_moe_two.h"
#ifdef SC3_PP_SMALL
#include "sc3_moe_few.h"
#ifdef SC3_PP_SMALL_SWITCH
uint32_t sc3_few_off; /* sc3_pp_small.h */
#endif
#define SC3_PP_KIND0 47u /* the first job kind of the batches */
#define SC3_PP_KEEP_N 81u /* sites of mixes */
#else
#define SC3_PP_KIND0 48u
#endif
#ifdef SC3_TWO_STAGE
#include "sc3_twostage.h"
#endif
#ifdef SC3_PP_BATCH
#include "sc3_pp_moe.h"
#include "sc3_pp_gdn_layer.h"
#include "sc3_pp_hc.h"
#include "sc3_pp_fa.h"
#include "sc3_pp_ie.h"
#ifdef SC3_DFLASH2
#include "sc3_dflash2.h"
#endif
#endif
#endif
#ifdef SC3_QWEN4_HC
#include "sc3_qwen4_hc.h"
#ifdef SC3_QWEN4_HC_OPT
#define SC3_HC_DOWN sc3_hc_opt_down_worker
#define SC3_HC_UP sc3_hc_opt_up_worker
#define SC3_HC_FINISH sc3_hc_opt_down_finish
#else
#define SC3_HC_DOWN sc3_hc_down_worker
#define SC3_HC_UP sc3_hc_up_worker
#define SC3_HC_FINISH sc3_hc_down_finish
#endif
#endif
#endif
#ifdef SC3_QWEN4_FA
#include "sc3_qwen4_fa.h"
#include "sc3_kv_rows.h"
#ifdef SC3_QWEN4_FA_TILES
#include "sc3_qwen4_fa_tiles.h"
#endif
#if defined(SC3_TWO_TOK) && defined(SC3_QWEN4_FA_OPT) && defined(SC3_QWEN4_LEAN_CACHE) && defined(SC3_QWEN4_QSA)
#define SC3_FA_PAIR 1
#include "sc3_fa_tokens.h"
#endif
#ifdef SC3_QWEN4_FA_OPT
#ifdef SC3_QWEN4_QSA_ATTN
/* attention over the rows the indexer selects */
#include "sc3_qwen4_qsa_attn.h"
#define SC3_QSA_ATTN_LAYERS 64u
#define SC3_FA_DECODE(q, g, k, v, n, s, sc, pg, go, ti, nth) (c->fa_kv ? sc3_fa_kv_decode_worker(q, g, k, v, n, s, sc, pg, go, c->fa_sel, c->fa_kv, ti) : sc3_fa_opt_decode_worker(q, g, k, v, n, s, sc, pg, go, c->fa_sel, ti, nth))
#else
#define SC3_FA_DECODE(q, g, k, v, n, s, sc, pg, go, ti, nth) (c->fa_kv ? sc3_fa_kv_decode_worker(q, g, k, v, n, s, sc, pg, go, NULL, c->fa_kv, ti) : sc3_fa_opt_decode_worker(q, g, k, v, n, s, sc, pg, go, ti, nth))
#endif
#else
#define SC3_FA_DECODE sc3_fa_dense_decode_worker
#endif
#if defined(SC3_QWEN4_FA) && defined(SC3_QWEN4_QSA)
#include "sc3_qwen4_indexer.h"
#ifdef SC3_QWEN4_QSA_HVX
#include "sc3_qwen4_indexer_hvx.h"
#ifdef SC3_QWEN4_QSA_Q8
#include "sc3_qsa_q8.h"
#endif
#endif
#endif
#endif
#if defined(SC3_QWEN4_QUASAR) || defined(SC3_ALL_FORMATS)
#include "sc3_quasar_kern.h"
/* Tile bytes of any layout this build accepts. */
static uint64_t sc3_tile_bytes(uint32_t mode) {
    const uint32_t b = sc3_qk_tile_bytes(mode);
    return b ? b : gemv_kernels_tiled_tile_bytes(mode);
}
#define SC3_QK_MODE(m) (sc3_qk_tile_bytes(m) != 0u && (m) != SC3_MODE_BF16_PROBE && (m) != SC3_MODE_F32_PROBE)
#ifdef SC3_ALL_FORMATS
#define SC3_QK_JOB_ACT map.act_off
#else
#define SC3_QK_JOB_ACT SC3_QK_ACT_OFF
#endif
#if defined(SC3_ALL_FORMATS) && (!defined(SC3_QWEN4_QUASAR) || defined(SC3_UNIVERSAL))
/* Qwen3 weights in any format (sc3_fmt_host.c): strips back to back, any row count */
#define SC3_FMT_DESC(m) (sc3_qk_tile_bytes(m) != 0u)
#define SC3_FMT_EXT(m, R, K) (((uint64_t)(R) + 31u) / 32u * (((K) / 32u) * sc3_qk_tile_bytes(m) + (SC3_QK_ROW_SCALED(m) ? 128u : 0u)))
#endif
#else
#define sc3_tile_bytes(m) gemv_kernels_tiled_tile_bytes(m)
#define SC3_QK_MODE(m) 0
#endif
#ifdef SC3_QWEN4_PLE
#include "sc3_qwen4_ple.h"
#endif
#ifdef SC3_FMT_DESC
#define SC3_PREP_MODE(h, i, m) ((h)->desc[i].mode)
#else
#define SC3_PREP_MODE(h, i, m) (m)
#endif
struct sc3_p3_job {
#ifdef SC3_FMT_DESC
    uint32_t prep_mode;   /* staged form for prep_cls 30 */
    atomic_int *prep_err; /* first bad input */
#endif
#ifdef SC3_P3_W2_ATTN
    uint32_t job_kind; /* 0=GEMV, 1=ATTN, 2=PREP, 3=SWIGLU, 4=QKNORM, 5=KV_APPEND, 6=FUSED_GEMV */
    uint32_t attn_layer, attn_pos;
    const float *attn_q;
    float *attn_out;
#endif
#ifdef SC3_P3_W3
    const float *prep_in;
    uint8_t *prep_vtcm_dst;
    uint32_t prep_K, prep_cls;
    const float *swi_gate, *swi_up;
    float *swi_out;
    uint32_t swi_n;
    const float *qk_qpre, *qk_kpre, *qk_qgamma, *qk_kgamma, *qk_ct, *qk_st;
    float *qk_qn, *qk_kn, *qk_q, *qk_k;
    float qk_eps;
#endif
#ifdef SC3_P3_W4
    uint32_t kv_layer, kv_pos;
    const float *kv_k, *kv_v;
    uint32_t fused_nsub;
    uint32_t fused_R[3];
    uint64_t fused_rows_per[3];
    uint8_t *fused_w_ddr[3]; SC3_JOB_FUSED_W64
    const float *fused_resid[3];
    float *fused_out[3];
#endif
#if defined(SC3_P3_W6) || defined(SC3_M5_PREFILL)
    uint32_t fused_skip_resid;
    const float *rms_x, *rms_gamma;
    float *rms_out;
    float rms_inv;
#endif
#if defined(SC3_P3_PF_SWIGLU_HVX)
    uint16_t *pf_gate;
    uint16_t *pf_up;
    uint16_t *pf_out;
    float *pf_tab;
    uint32_t pf_n;
    uint32_t pf_comp;
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL)
    const float *pf_rms_x;
    uint16_t *pf_rms_out;
    const float *pf_rms_gamma;
    float pf_rms_inv_d, pf_rms_eps;
    uint32_t pf_rms_m, pf_rms_n;
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX)
    /* Phase-1B fused stage3 widen (kind 13, prefill only). Guarded
     * fields: decode-only job layout is unchanged with the macro OFF. */
    const uint16_t *s3_q_f16, *s3_k_f16, *s3_v_f16;
    uint32_t s3_layer, s3_pos, s3_comp;
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH)
    /* Phase-2 M-batched stage3 (kind 14, prefill only): workers loop
     * m=0..mb_m-1 over their head slice; trig base + pos0 give per-token
     * ct/st (pos0+m, never a single ct/st). Guarded: decode-only and
     * MBATCH-OFF job layout is unchanged. */
    const float *mb_trig;
    float *mb_qtile;
    uint32_t mb_pos0, mb_m;
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH)
    /* Phase-3 shared-KV batched attention (kind 15, prefill only):
     * per-KV-head task loops all M queries over the resident
     * superblock; guarded so decode-only and ABATCH-OFF job layout
     * is unchanged. */
    const float *ab_qtile;
    float *ab_attn_tile;
    uint32_t ab_layer, ab_pos0, ab_m;
#if defined(SC3_P3_PF_STAGE3_ABPACK)
    /* ABPACK rescue: fp16 A_f16 destination for the in-register
     * epilogue pack; guarded so macro-OFF layout is unchanged. */
    uint16_t *ab_a_f16;
#endif
#endif
    uint8_t *w_ddr; SC3_JOB_W64
    uint8_t *vtcm_base;
    uint64_t act_off_v;
    uint64_t wb;
    uint64_t scr_base;
    uint64_t scr_bytes;
    uint64_t rows_per;
    uint32_t R, K, mode, nth;
    const float *resid;
    float *out;
    float ascf;
#ifdef SC3_QWEN4_GDN
    const uint8_t *gdn_w;
    const float *gdn_x;
    float *gdn_y;
    uint32_t gdn_R, gdn_K, gdn_mode;
    float *gdn_ring;
    const float *gdn_conv_w;
    float *gdn_conv_out;
    float *gdn_state;
    const float *gdn_q, *gdn_k, *gdn_v, *gdn_g, *gdn_beta, *gdn_z, *gdn_norm;
    float *gdn_out;
    float gdn_eps;
#endif
#ifdef SC3_QWEN4_GDN_OPT
    const float *gdn_dt, *gdn_a;
    float *gdn_g_out, *gdn_beta_out, *gdn_step_out;
    int32_t *gdn_err;
#endif
};
struct sc3_p3_worker {
    struct sc3_ctx *c;
    uint32_t idx;
    void *ringmem;
    dma_ring *ring;
    uint8_t *stk;
#ifdef SC3_TWINS
    uint32_t twin; /* 1: its thread also carries another share; 2: it is that one (sc3_twin.inc) */
#endif
};
#endif
#ifdef SC3_QWEN4_AHEAD
/* First weights of a block, queued by the threads of the block before it: sc3_ahead.inc */
enum { SC3_AHEAD_NONE = 0, SC3_AHEAD_MIX, SC3_AHEAD_EXPERTS, SC3_AHEAD_GDN, SC3_AHEAD_QUERY };
struct sc3_ahead {
    uint32_t want, have;                     /* what the running block queues for the next one; what the block before it queued for the running one */
    uint8_t got[8];                          /* threads that have queued it */
    uint8_t in[8];                           /* with more: chunks of the next mix that a thread has seen arrive during the experts */
    uint32_t more, had;                      /* more of the next mix is queued (sc3_ahead_more); it was for the running one */
    uint32_t first, had_first;               /* the running block, the experts, queues the first part at its start and all the rest later; it did for the running mix */
    const uint8_t *down; const float *gamma; /* the next mix's */
    uint32_t groups;
    uint64_t router;                         /* the next experts' */
    atomic_uint used;                        /* threads that have read GDN's early strips */
};
#endif
struct sc3_ctx {
    dspqueue_t queue;
    int use_callbacks;
    atomic_int killed;
    atomic_int exited;
    atomic_uint needs_release;
    uint32_t nth;
    uint8_t *w_base;
    uint64_t w_size;
    uint8_t *s_base;
    uint64_t s_size;
    const struct sc3_header *hdr;
    uint8_t *vtcm_base;
    uint32_t vtcm_size;
    uint32_t vtcm_rctx;
#ifdef SC3_SESSION_YIELD
    uint32_t vtcm_away; /* 1: handed back between requests */
#endif
    uint32_t worker_tid32;
#ifdef SC3_QK_PROF
    uint32_t pf[SC3_PF_SLOTS][SC3_PF_F]; uint64_t pf_last[SC3_PF_F];
#endif
    void *ringmem;
#ifdef SC3_P3_OPT
    dma_ring *ring;
#endif
#ifdef SC3_P3_W2
    uint64_t last_act_off_v;
    uint32_t last_act_mode;
    uint32_t last_act_K;
    uint32_t last_asc_bits;
    float last_ascf;
#endif
#ifdef SC3_P3_PROF
    uint64_t prof[24];
#endif
#ifdef SC3_P3_PFPROF
    uint64_t pfprof[16];
#endif
#if defined(SC3_P3_PF_SWIGLU_HVX)
    uint32_t pf_sig_built;
    uint32_t pf_swiglu_comp;
    uint64_t pf_swiglu_fallbacks;
#if defined(SC3_P3_PF_SWIGLU_POOL)
    uint64_t pf_pool_fallbacks;
    uint64_t pf_pool_tier_a;
    uint64_t pf_pool_tier_b;
    uint64_t pf_pool_windows;
    uint64_t pf_pool_elems;
    uint64_t pf_pool_last_n;
    volatile uint32_t pf_pool_force_lockfail;
    volatile uint32_t pf_pool_force_timeout;
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE)
    uint64_t pf_wake_sum;
    uint64_t pf_wake_windows;
#endif
#ifdef SC3_P3_PF_SWIGLU_CHECK
    uint64_t pf_chk_real_mismatch;
    uint64_t pf_chk_real_first;
    uint64_t pf_chk_real_checked;
    uint64_t pf_chk_synth_mismatch;
    uint64_t pf_chk_synth_checked;
    uint64_t pf_chk_nonfinite_mismatch;
    uint64_t pf_chk_nonfinite_checked;
    uint64_t pf_chk_pack_mismatch;
    uint64_t pf_chk_pack_checked;
    uint64_t pf_chk_tail_mismatch;
    uint64_t pf_chk_tail_checked;
    uint64_t pf_chk_widen_mismatch;
    uint32_t pf_chk_nc_mask;
    uint32_t pf_chk_widen_mask;
    uint32_t pf_chk_comp_mask;
    uint64_t pf_chk_nc_obs13;
    uint32_t pf_chk_canary_post[8];
    uint64_t pf_chk_canary_fail;
    uint64_t pf_chk_synth_fallbacks;
    uint32_t pf_chk_comp_fb[4];
    uint32_t pf_chk_comp_proven;
#endif
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL)
    uint64_t pf_rms_windows;
    uint64_t pf_rms_rows;
    uint64_t pf_rms_tier_a;
    uint64_t pf_rms_tier_b;
    uint64_t pf_rms_seg_guard;
    uint64_t pf_rms_seg_dispatch;
    uint64_t pf_rms_seg_mainslice;
    uint64_t pf_rms_seg_donespin;
    uint64_t pf_rms_seg_unlock;
    uint64_t pf_rms_seg_quiesce;
    volatile uint32_t pf_rms_force_lockfail;
    volatile uint32_t pf_rms_force_timeout;
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
    uint64_t pf_rms_chk_synth_mm;
    uint64_t pf_rms_chk_synth_checked;
    uint64_t pf_rms_chk_real_mm;
    uint64_t pf_rms_chk_real_checked;
    uint32_t pf_rms_chk_real_first;
    uint64_t pf_rms_chk_nonfin_mm;
    uint64_t pf_rms_chk_nonfin_checked;
    uint64_t pf_rms_chk_wrongassoc_mm;
    uint64_t pf_rms_chk_fbshape;
    uint64_t pf_rms_chk_mm_row;
    uint64_t pf_rms_chk_mm_direct;
    uint64_t pf_rms_chk_mm_wrongoracle;
    uint64_t pf_rms_chk_mm_offset;
    uint64_t pf_rms_chk_mm_bnd;
    uint32_t pf_rms_chk_synth_first;
    uint32_t pf_rms_chk_synth_first_prod;
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX)
    uint64_t pf_s3_fallbacks;
    uint64_t pf_s3_windows;
    volatile uint32_t pf_s3_force_lockfail;
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH)
    uint64_t pf_mb_fallbacks;
    uint64_t pf_mb_windows;
    volatile uint32_t pf_mb_force_lockfail;
    volatile uint32_t pf_mb_force_timeout;
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH)
    uint64_t pf_ab_fallbacks;
    uint64_t pf_ab_windows;
    volatile uint32_t pf_ab_force_lockfail;
    volatile uint32_t pf_ab_force_timeout;
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK)
    volatile uint32_t pf_abpack_force_lockfail;
    volatile uint32_t pf_abpack_force_timeout;
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK)
    uint64_t pf_abc_mm, pf_abc_checked;
    uint32_t pf_abc_first;
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK)
    uint64_t pf_s3c_widen_fin_mm, pf_s3c_widen_fin_checked;
    uint64_t pf_s3c_widen_nf_mm, pf_s3c_widen_nf_checked;
    uint64_t pf_s3c_pack_fin_mm, pf_s3c_pack_fin_checked;
    uint64_t pf_s3c_pack_nf_mm, pf_s3c_pack_nf_checked;
    uint64_t pf_s3c_pack_real_mm, pf_s3c_pack_real_checked;
    uint64_t pf_s3c_slice_mm, pf_s3c_slice_checked;
    uint32_t pf_s3c_nc_mask;
    uint32_t pf_s3c_comp_mask;
    uint32_t pf_s3c_comp_used;
    uint32_t pf_s3c_nc31_mm, pf_s3c_nc32_mm, pf_s3c_nc32b_mm;
#endif
#if defined(SC3_P3_W6) || defined(SC3_M5_PREFILL)
    int main_hvx_locked;
#endif
#ifdef SC3_M5_PREFILL
    sc3_hmx_prefill_t *hmx_ctx;
    atomic_uint pool_hvx_locked;
#endif
#ifdef SC3_P3_POOL
    qurt_thread_t pool_tids[SC3_P3_NWORKERS];
    qurt_sem_t pool_go[SC3_P3_NWORKERS];
    struct sc3_p3_worker pool_workers[SC3_P3_NWORKERS];
    uint32_t pool_created;
    uint32_t pool_joined;
    uint32_t pool_sems_init;
    atomic_uint pool_active;
    atomic_uint pool_gen;
    atomic_uint pool_next;
    atomic_uint pool_done;
    atomic_int pool_bad;
    atomic_int pool_abort;
    atomic_uint pool_exited;
    struct sc3_p3_job p3_job;
#ifdef SC3_TWIN_SESSION
    qurt_thread_t sess_tid; qurt_sem_t sess_go; uint8_t *sess_stk; uint32_t sess_on; /* the thread that answers requests, with share 0 beside it (sc3_twin.inc) */
#endif
#endif
    atomic_ullong packets_seen;
    atomic_ullong last_seq;
    uint32_t last_err;
    atomic_ullong bad_packets;
    atomic_ullong guard_refusals;
    atomic_ullong fault_packets;
    atomic_ullong tokens_computed;
    atomic_ullong transport_tokens;
    atomic_ullong gemv_calls;
    atomic_ullong gemv_bad;
    uint32_t expected_seq;   /* packet thread only */
    uint32_t fault_terminal; /* latched by FAULT_INJECT */
#ifdef SC3_MULTI_ARENA
    uint8_t *arena_base[36]; uint64_t arena_size[36]; uint64_t arena_va64[36]; uint32_t arena_kind[36]; uint32_t n_w_arenas; uint32_t n_s_arenas; uint32_t n_mapped; uint32_t ma_power_rc; atomic_uint ma_complete; atomic_uint ma_dispatched; uint8_t *s_bases[4]; uint64_t s_sizes[4]; /* Q1-4 table-order W+S entries (32W+4S); [0]==w_base/s_bases[0]==s_base */
#endif
#ifdef SC3_QWEN4_FA
    /* Published under pool_gen and immutable until pool_done. Keep FA
       payload out of the per-generation Qwen3 worker snapshot. */
    const float *fa_qgate, *fa_k_in, *fa_q_norm, *fa_k_norm, *fa_cos, *fa_sin, *fa_q_normed;
    const uint8_t *fa_k_cache, *fa_v_cache; uint32_t fa_kv; /* their kinds, sc3_kv_rows.h */
    float *fa_q_out, *fa_k_out, *fa_pregate, *fa_gated;
    uint32_t fa_n_vis, fa_seq_max, fa_peak;
#ifdef SC3_QWEN4_FA_OPT
    const float *fa_v_in; uint8_t *fa_k_dst, *fa_v_dst; uint32_t fa_pos;
#endif
    float fa_eps, fa_scale;
#ifdef SC3_QWEN4_QSA_ATTN
    const uint32_t *fa_sel;                  /* rows of this block's decode, NULL: all */
    uint32_t qsa_sel_at[SC3_QSA_ATTN_LAYERS]; /* per layer: position + 1 the saved selection was made for, 0: none */
#ifdef SC3_QWEN4_AHEAD
    uint32_t qsa_plain[SC3_QSA_ATTN_LAYERS]; /* per layer: see sc3_qsa_job.plain */
#endif
#ifdef SC3_FA_PAIR
    uint32_t fa_sel0[SC3_QSA_MAX_SEL], fa_sel0_n, fa_sel0_li, fa_sel0_at; /* the first of two tokens: its rows (n = 0: all), layer, position + 1 (0: none) */
#endif
#endif
#ifdef SC3_FA_PAIR
    struct sc3_fa2 fa2; /* job kind 35 */
#endif
#endif
#ifdef SC3_QWEN4_MOE_POOL
    struct sc3_moep_job moep_job; /* published under pool_gen */
#ifdef SC3_QWEN4_MOE_OPT
    struct sc3_moeo moeo;         /* likewise */
#endif
#ifdef SC3_MOE_ANY
    struct sc3_moea moea;         /* likewise; moep_job.phase says which of them runs */
#endif
#endif
#ifdef SC3_QWEN4_HC
    struct sc3_hc_job hc_job; /* published under pool_gen */
#ifdef SC3_QWEN4_HC_EARLY
    const float *hc_y; /* block output that the next mix adds to the residual first, or NULL */
#ifdef SC3_QK_PROF
    uint32_t hc_pf[SC3_HC_NT][32]; /* cycles in each part of the last mix; rows apart in the cache */
#endif
#endif
#ifdef SC3_TWO_TOK
    struct sc3_hc_job hc_job2; /* the second token of job kind 34 */
#endif
#endif
#if defined(SC3_QWEN4_QUASAR) || defined(SC3_ALL_FORMATS)
    struct sc3_qk_job qk_job; /* published under pool_gen */
#ifdef SC3_QWEN4_GDN_EARLY
    struct sc3_qk_job gdn_out_job; /* the output matrix of the GDN step in progress */
#ifdef SC3_QWEN4_GDN_LAZY
    struct sc3_gdn_lazy *gdn_lazy, *gdn_lz; uint32_t gdn_lazy_none; /* the layers' lists of postponed state updates; the one of the layer in work */
#ifdef SC3_PP_SMALL
    /* A draft being checked (SC3_PP_DRAFT): n tokens at pos, of which the next request's position tells how many are accepted (sc3_draft_take). Every layer has two lists, used in turns
     * (gdn_side); draft_eng: the engram step's rows from before, by token. draft_on: the request in work checks one. */
    struct { uint32_t pos, n; } draft; uint32_t draft_full /* the lists hold SC3_GDN_LAZY_T tokens, and the drafter was asked since: a single token has no place in them */, draft_on; uint8_t gdn_side[32]; uint32_t code_next; /* SC3_CODE_*: the step behind the mix at work, 0: do not ask */ float *draft_eng; __fp16 *draft_conv; /* by layer: sc3_ppl.keep */
#endif
#endif
#ifdef SC3_QWEN4_GDN_LATE_Z
    struct sc3_qk_job gdn_z_job;   /* the last third of its input matrix */
#ifdef SC3_QWEN4_AHEAD
    struct sc3_ahead ahead;
    /* p: the strips the mix has queued */
    struct sc3_gdn_late { struct sc3_qk_fifo f; struct sc3_qk_run i, z, o, p; uint32_t st; uint8_t apart[128]; } gdn_late[SC3_QK_NT]; /* st: queue number of the first state load */
#else
    struct sc3_gdn_late { struct sc3_qk_fifo f; struct sc3_qk_run i, z, o; uint32_t st; uint8_t apart[128]; } gdn_late[SC3_QK_NT]; /* st: queue number of the first state load */
#endif
#endif
#ifdef SC3_QWEN4_FA_EARLY
    struct sc3_qk_job fa_job[4];   /* query, key, value and output matrix of the attention in progress */
#ifdef SC3_QWEN4_AHEAD
    /* p: the query matrix's strips the indexer has queued; rows: the cached rows, SC3_FAE_LOADS blocks of 32 under way: queue numbers, and where groups of four are (keys, values) */
#define SC3_FAE_LOADS 9u
    struct sc3_fa_loads { const uint32_t *sel; size_t head; uint32_t kv, b0, n, pushed, done, slots, copied, seq[SC3_FAE_LOADS]; const uint8_t *at[SC3_FAE_LOADS][2][8]; };
    struct sc3_fa_early { struct sc3_qk_fifo f; struct sc3_qk_run m[4], p[2]; struct sc3_fa_loads rows; uint8_t apart[128]; } fa_early[SC3_QK_NT];
    uint32_t fa_next, fa_mem; /* the attention's cached rows below fa_mem are in memory if the next token is at fa_next */
    struct sc3_fa_keep { uint32_t group[512] __attribute__((aligned(128))), sel[2048 + 32]; uint8_t fresh[512]; uint32_t *place, pools, next, news; uint8_t *rows; } *fa_keep[SC3_QSA_ATTN_LAYERS], *fa_kept; /* sc3_fak_plan:
        what lies where, the list in that order, which groups are new; place: by group; next: the token it holds for. fa_kept: of the attention in progress, or NULL */
    uint32_t fak_none;        /* no memory for them */
#ifdef SC3_QWEN4_FA_TILES
    struct sc3_fa_tiles { uint32_t group[512] __attribute__((aligned(128))), *place, pools, next, m, open, last, news, rounds; uint8_t fresh[512], *tab; } *fa_tiles[SC3_QSA_ATTN_LAYERS], *fat; /* sc3_fat_plan: group[i]: the group of
        four rows at place i, m of them; open rows of group last come after them; place: by group; next: the token it holds for; fresh: to be arranged; rounds: of blocks a table. fat: of the attention in progress, or NULL */
    struct sc3_fat_run { struct { atomic_uint v; uint8_t apart[124]; } in[SC3_QK_NT], hmx, tops, soft; uint32_t held, ready; float f[16]; uint8_t apart[128]; } fat_run; /* rounds: each thread's blocks there, used by HMX; threads that
        have their largest scores, their weights; HMX held; the factors f of the queries' sums known */
    struct sc3_fat_thread { uint32_t pushed, done, topped, soft, raw_in, raw_out, stored, first[11], seq[11], back[11]; uint8_t apart[128]; } fat_thread[SC3_QK_NT]; /* rounds queued, filled, looked through; by slot: first cache rows, queue numbers */
    uint32_t fat_none;        /* no memory for them */
#endif
#else
    struct sc3_fa_early { struct sc3_qk_fifo f; struct sc3_qk_run m[4]; uint8_t apart[128]; } fa_early[SC3_QK_NT]; /* apart: no cache line shared by two threads; the context itself is only 8-byte aligned */
#endif
#endif
#endif
    struct sc3_qk_top qk_top[SC3_QK_NT];
    atomic_uint qk_ready;     /* shares whose start is done */
    atomic_int qk_err;        /* first start error */
#ifdef SC3_ALL_FORMATS
    uint32_t qk_flush;        /* each share writes its result back to memory */
#ifdef SC3_TWO_TOK
    struct sc3_qk_job2 qk_job2;
    struct sc3_qk_top qk_top2[SC3_QK_NT]; /* the second token's highest rows */
#ifdef SC3_QWEN4_PLE
    struct sc3_ple2 ple2; /* job kind 36 */
#endif
    const struct sc3_gdn_tokens *gdn_tokens; /* read by the shares of job kind 31 */
    struct sc3_moe2 moe2;                    /* job kind 33 */
#ifdef SC3_PP_BATCH
#ifdef SC3_PP_SMALL
    struct sc3_moef moef; /* job kind 47 */
    const uint8_t *ahead_want, *ahead_have; uint32_t ahead_due, ahead_steps, code_steps /* mixes that asked for a GDN layer's code */; /* the same between a GDN layer and the mix behind it, but these units may still be on their way (due: some may be in the rings); mixes that found them */
    const uint8_t *carry_want, *carry_have; uint32_t carry_units, unit_keep, unit_held, unit_takes, quick_steps; /* the matrix unit: sc3_unit_lock. The next mix's first matrix: the experts may load its first units; they have, and nothing used VTCM since */
    struct { uint8_t *at; uint64_t w; uint32_t gen, ok; } tops[32]; uint32_t tops_none, tops_used, arena_gen, tight_steps /* the experts' steps of this check with the closer map (sc3_moef.tight) */; /* sc3_pp_tops.inc; used: layers of this check that found them */
    uint8_t *hc_keep[SC3_PP_KEEP_N]; uint32_t hc_keep_none; /* the mixes' kept factors by site, made when first needed (sc3_pp_hc_keep); 1: no memory for more */
#endif
#ifdef SC3_DFLASH2
    struct sc3_df2 *df2; /* job kind 55 */
#endif
#ifdef SC3_TWO_STAGE
    struct sc3_ts *ts; struct sc3_ts_file ts_head; uint32_t ts_k, ts_id, ts_rows, ts_whole; float ts_far; /* job kind 57; ts_rows: rows of the running request that have been answered so */
#endif
    struct sc3_ppm ppm; struct sc3_ppl ppl; struct sc3_pph pph; struct sc3_ppa ppa; struct sc3_ppx ppx; struct sc3_ppe ppe; SC3_STEPS_CTX
#if defined SC3_PP_SMALL && defined SC3_PP_INT
    struct sc3_pxf pxf; uint32_t pxf_on; /* job kind 52 runs pxf instead of ppx */
    uint32_t few_users[SC3_MOEF_M + 1u]; /* a request's experts by the number of its tokens that chose them; [0]: layers */
#endif
    uint64_t pp_use[7][4]; uint32_t pp_opt; /* K of the batch at work: SC3_PP_NO_RESULT, SC3_PP_HELP */ uint32_t pp_awake; /* the workers stay awake between steps */ uint64_t pp_ticks[8][SC3_PPM_T_N]; /* job kinds 48 and 49 */
#ifdef SC3_PP_PROF
    uint64_t pp_edge[SC3_PP_EDGE_K][SC3_PP_EDGE_N], pp_e_end, pp_e_in[8], pp_e_out[8], pp_e_unit[2], pp_e_last; uint32_t pp_alone[SC3_PP_EDGE_K][SC3_PP_ALONE_N], pp_e_m[SC3_PP_ALONE_N]; /* sc3_tok_phase: what lies around the threads' work, by job kind */
    uint64_t pp_pf[8][SC3_PPM_D_N], pp_exp[SC3_PPM_D_N], pp_exps[40][SC3_PPM_D_N], pp_gdn[SC3_PPM_D_N], pp_gdns[40][SC3_PPM_D_N], pp_iew[8], pp_hcs[SC3_PPM_D_N]; /* the mixes of a request, SC3_PPH_D_*; */ /* and of GDN layers, SC3_PPL_D_*; the last MoE block by thread and summed, and the blocks of a request */
#endif
#endif
#endif
#endif
#endif
#ifdef SC3_QWEN4_QSA_HVX
    struct sc3_qsa_job qsa_job; /* published under pool_gen, like the FA payload */
#ifdef SC3_QWEN4_QSA_OPT
    uint32_t qsa_no_scores; /* the caller does not read the queries and scores (a chained layer) */
#endif
#endif
};
struct sc3_handle { struct sc3_ctx *ctx; };
static int sc3_vtcm_release_cb(unsigned int rctx, void *state) {
    (void)rctx;
    struct sc3_ctx *c = (struct sc3_ctx *)state;
    if (c) atomic_store(&c->needs_release, 1);
    return 0;
}
static inline uint64_t sc3_align128(uint64_t x) { return (x + 127ull) & ~127ull; }
#ifdef SC3_UNIVERSAL
#define SC3_N_W(c) ((c)->n_w_arenas ? (c)->n_w_arenas : 1u) /* a Qwen3 session (session_init) has its one weight area in slot 0 and no table */
#else
#define SC3_N_W(c) ((c)->n_w_arenas)
#endif
#ifdef SC3_MULTI_ARENA /* Q1-1 resolver; OFF = legacy expression (identity gate) */
static inline uint8_t *sc3_w_ptr(const struct sc3_ctx *c, const struct sc3_desc *d) { return c->arena_base[d->arena_id] + d->blob_off; }
#else
static inline uint8_t *sc3_w_ptr(const struct sc3_ctx *c, const struct sc3_desc *d) { return c->w_base + d->blob_off; }
#endif
static void sc3_expect_shape(uint32_t desc_idx, uint32_t *R, uint32_t *K) {
    static const struct { uint32_t R, K; } kind[SC3_DK_NKIND] = {
        {2048, 2048}, {1024, 2048}, {1024, 2048}, {2048, 2048},
        {6144, 2048}, {6144, 2048}, {2048, 6144},
    };
    if (desc_idx == SC3_DESC_HEAD_IDX) { *R = SC3_VOCAB; *K = SC3_D_MODEL; }
    else { uint32_t k = desc_idx % SC3_DK_NKIND; *R = kind[k].R; *K = kind[k].K; }
}
#if defined(SC3_QWEN4_MIXED) && defined(SC3_QWEN4_FA)
/* Is this descriptor the output projection of a full-attention layer? */
static int sc3_is_fa_wo(const struct sc3_ctx *c, uint32_t desc_idx) {
    const struct sc3_fa_layer *fl = (const struct sc3_fa_layer *)(c->w_base + c->hdr->fa_tab_off);
    for (uint32_t L = 0; L < c->hdr->fa_n_layers; L++)
        if (fl[L].wo_desc == desc_idx) return 1;
    return 0;
}
#endif
static uint32_t sc3_cls_of(uint32_t mode) {
#ifdef SC3_ACTB_B
    if (mode == SC3_MODE_Q40_ACTB) return 6u;
    if (mode == SC3_MODE_Q41_ACTB) return 7u;
    if (mode == SC3_MODE_Q6K_ACTB) return 8u;
#endif
    return mode == SC3_MODE_Q41_STAT ? 0u : 1u; /* {628:1, 731:0, 670:1} */
}
/* Per-descriptor VTCM need (eng_gemv_run formula, desc.mode sizing),
 * floored by the shipped attn/dma reserve form. */
static uint64_t sc3_gemv_need_for(uint32_t mode, uint32_t R, uint32_t K) {
#ifdef SC3_QWEN4_QUASAR
    if (SC3_QK_MODE(mode)) return SC3_QK_VTCM;
#endif
    const uint32_t rows_per = R / SC3_NTH;
    const uint64_t nb = K / 256;
    const uint64_t ppb = gemv_kernels_ppb_for(mode);
    const uint64_t wb = gemv_kernels_wbuf_bytes_for(mode, nb, rows_per, ppb, 0, 0);
    const uint64_t sb = gemv_kernels_sbuf_bytes_for(mode, nb, rows_per, ppb, 0, 0);
    const uint64_t act_off = sc3_align128(SC3_NTH * (wb + sb));
    const uint64_t act_bytes = gemv_kernels_tiled_act_bytes(mode, K);
    const uint64_t scr_base = sc3_align128(act_off + act_bytes);
    const uint64_t scr_bytes = sc3_align128(1024ull + 4ull * rows_per);
    return scr_base + (uint64_t)SC3_NTH * scr_bytes + 4096ull;
}
static uint64_t sc3_vtcm_need(const struct sc3_header *hdr) {
    uint64_t worst = 0;
    if (!hdr || hdr->n_desc != SC3_N_DESC) return UINT64_MAX;
    for (uint32_t i = 0; i < hdr->n_desc; i++) {
        uint64_t need = sc3_gemv_need_for(hdr->desc[i].mode, hdr->desc[i].R, hdr->desc[i].K);
        if (need > worst) worst = need;
    }
    /* shipped reserve form: attention scratch + DMA depth slots */
    uint64_t base = worst > 96ull * 1024 ? worst : 96ull * 1024;
    if (base < 2ull * 128 * 1024) base = 2ull * 128 * 1024;
    return base;
}
static void sc3_cache_flush_all(void) {
    qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
}
#ifdef SC3_QWEN4_LEAN_CACHE
/* Lean cache rules for the Qwen4 packets (a successful one no longer ends
 * with a full D-cache flush):
 *  - host input is dropped from the cache on entry (sc3_lean_in);
 *  - host-readable output and all S-arena scratch is written back on exit
 *    (sc3_lean_out): the scratch overlaps other packets' host-input areas,
 *    where a late write-back would overwrite new input;
 *  - state arenas stay cached. The host sends SC3_OP_QWEN4_STATE_SYNC before
 *    it reads or writes them, except before the first packet of a session.
 * SC3_QWEN4_LEAN_CACHE_NEG drops both helpers: a build that must fail. */
static inline void sc3_lean_in(const void *p, size_t n) {
#ifndef SC3_QWEN4_LEAN_CACHE_NEG
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)p, (qurt_size_t)n, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#else
    (void)p; (void)n;
#endif
}
static inline void sc3_lean_out(const void *p, size_t n) {
#ifndef SC3_QWEN4_LEAN_CACHE_NEG
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)127, e = ((uintptr_t)p + n + 127u) & ~(uintptr_t)127;
    qurt_mem_cache_clean((qurt_addr_t)a, (qurt_size_t)(e - a), QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#else
    (void)p; (void)n;
#endif
}
#endif
static inline int sc3_main_hvx_enter(struct sc3_ctx *c) {
#if defined(SC3_P3_W6) || defined(SC3_M5_PREFILL)
    if (c->main_hvx_locked) return 0;
#else
    (void)c;
#endif
    return qurt_hvx_lock(QURT_HVX_MODE_128B);
}
static inline void sc3_main_hvx_exit(struct sc3_ctx *c) {
#if defined(SC3_P3_W6) || defined(SC3_M5_PREFILL)
    if (c->main_hvx_locked) return;
#else
    (void)c;
#endif
    (void)qurt_hvx_unlock();
}
#ifdef SC3_P3_POOL
#ifdef SC3_P3_W2_ATTN
static int sc3_attention_kv_head(struct sc3_ctx *c, uint32_t layer, uint32_t pos,
                                 uint32_t kv, const float *q, float *attn_out,
                                 dma_ring *r, uint8_t *scr);
#endif
#ifdef SC3_QWEN4_GDN_OPT
#ifdef SC3_QWEN4_GDN_EARLY
/* The GDN step in three phases with the transfers of the next part queued during the one before:
 *   40  input matrix, then this thread's gates; the state loads go in behind the last weights
 *   41  first strips of the output matrix queued, convolution and norms
 *   42  state update, gated norm, output matrix
 *   43  after an error: empty the queue
 * 40 and 42 have one meeting point each, between _a and _b. Memory: the input matrix has its usual place below 6 MiB;
 * the state heads have the top 2 MiB; the output matrix's strips and input lie below the state. */
#define SC3_GDN_EARLY_STATE 0x600000u
#define SC3_GDN_EARLY_VTCM  0x800000u
static const struct sc3_qk_ahead sc3_gdn_early_lay = { 0xB4000u, 0x5B0000u };
_Static_assert(8u * 0xB4000u <= 0x5B0000u && SC3_GDN_EARLY_STATE + 8u * SC3_GDN_OPT_VTCM_T <= SC3_GDN_EARLY_VTCM, "early GDN memory map");
#ifdef SC3_QWEN4_GDN_LATE_Z
/* The input matrix's last 4,096 rows (z) are needed only by the gated norm: they load behind the state and are multiplied four strips
 * before each head. Its slots lie above the staged inputs; the output matrix has the input matrix's old slots and, once z is done, z's. */
#define SC3_GDN_LATE_T   0x60000u
#define SC3_GDN_LATE_IN  0x300000u
#define SC3_GDN_LATE_OUT 0x330000u
#define SC3_GDN_LATE_Z   0x380000u
#define SC3_GDN_LATE_Z_T 0x50000u
_Static_assert(8u * SC3_GDN_LATE_T <= SC3_GDN_LATE_IN && SC3_GDN_LATE_Z + 8u * SC3_GDN_LATE_Z_T <= SC3_GDN_EARLY_STATE, "late z memory map");
#if defined SC3_QK_SWITCH && defined SC3_PP_SMALL_SWITCH && defined SC3_PP_BATCH && defined SC3_SESSION_YIELD && defined SC3_QWEN4_AHEAD && defined SC3_QWEN4_HC_EARLY && defined SC3_QWEN4_FA_TILES && defined SC3_QWEN4_GDN_LAZY && defined SC3_QWEN4_MOE_STREAM && defined SC3_QWEN4_QSA_BLOCKS && defined SC3_QWEN4_QSA_Q8
#include "sc3_one.inc"
#endif
#ifdef SC3_QWEN4_AHEAD
#include "sc3_ahead.inc"
#define SC3_FAK_CLEAN(p) asm volatile("dccleana(%0)" :: "r"(p) : "memory") /* one line, from both caches: tested on the DSP, 2026-12-25-a1-hxrows-r2-dev */
#endif
/* The heads of each share in the state step: from [share] on. Heads can't be cut, so with two shares on a thread the 32 are shared out among the threads: 7, 7, 6, 6, 6 instead of 8, 8, 8, 4, 4 on five */
#ifndef SC3_TWINS
const /* always four heads each, which the compiler then knows */
#endif
static uint8_t g_gdn_from[SC3_QK_NT + 1u] = { 0, 4, 8, 12, 16, 20, 24, 28, 32 };
/* The output matrix's input is staged in blocks of 256 numbers, two heads. With other shares than four heads each a block may belong to two of them: the one that finishes its second head stages it.
 * (Staged by equal shares, a block could be read before another share had written it: wrong scores, 2026-12-27.) */
static _Atomic uint32_t g_gdn_pair[16];
static int sc3_gdn_head_done(struct sc3_ctx *c, uint32_t h) {
    const uint32_t b = h >> 1; if (atomic_fetch_add_explicit(&g_gdn_pair[b], 1u, memory_order_acq_rel) != 1u) return 0;
    atomic_store_explicit(&g_gdn_pair[b], 0u, memory_order_relaxed); /* for the next layer: nobody comes to this block again before all have met */
    return sc3_qk_act(c->gdn_out_job.mode, c->gdn_out_job.x, c->vtcm_base + SC3_GDN_LATE_OUT, b, b + 1u); }
#ifdef SC3_TWINS
static void sc3_gdn_by_work(const uint8_t *thread, uint32_t threads) { /* thread: which carries each share; NULL: four heads each. Only while nobody works */
    uint32_t left[8], shares[8] = { 0 }, extra = 32u % threads; if (thread) for (uint32_t s = 0; s < SC3_QK_NT; s++) shares[thread[s]]++;
    for (uint32_t t = 0; t < threads; t++) { left[t] = 32u / threads; if (shares[t] > 1u && extra) { left[t]++; extra--; } }
    for (uint32_t t = 0; t < threads && extra; t++) if (shares[t] < 2u) { left[t]++; extra--; } /* the session's own thread, the last, comes last */
    for (uint32_t s = 0; s < SC3_QK_NT; s++) { uint32_t n = 4u; if (thread) { const uint32_t t = thread[s]; n = (left[t] + shares[t] - 1u) / shares[t]; left[t] -= n; shares[t]--; } g_gdn_from[s + 1u] = (uint8_t)(g_gdn_from[s] + n); }
}
#endif
#ifdef SC3_QK_PROF
#define SC3_PF_GDN_STEPS 1 /* 1: GDN's steps in the rows SC3_PF_FAE; take it out for the attention's */
/* As sc3_moeo_pf, for GDN: 0 start of the input matrix, 1 its strips, 2 gates, 3 convolution and norms, 4 heads, 5 output matrix. The fourth number: transfers not finished yet when the step begins. */
static uint64_t sc3_gdn_pf[8][8][4] __attribute__((aligned(128)));
static struct { uint64_t c, w; } sc3_gdn_pf0[8] __attribute__((aligned(128)));
static void sc3_gdns_in(uint32_t tid, uint32_t s, const dma_ring *r) {
    for (uint32_t i = r->pop_idx; i != r->push_idx; i = (i + 1u) & r->idx_mask) sc3_gdn_pf[tid][s][3] += ((const volatile dma_descriptor_2d *)&r->desc[i])->done ? 0u : 64u;
    sc3_gdn_pf0[tid].w = r->pf_wait; sc3_gdn_pf0[tid].c = sc3_pf_cycles(); }
static void sc3_gdns_out(uint32_t tid, uint32_t s, const dma_ring *r) { sc3_gdn_pf[tid][s][0] += sc3_pf_cycles() - sc3_gdn_pf0[tid].c; sc3_gdn_pf[tid][s][1] += r->pf_wait - sc3_gdn_pf0[tid].w; }
#define SC3_GDNS_IN(s) sc3_gdns_in(tid, (s), r)
#define SC3_GDNS_OUT(s) sc3_gdns_out(tid, (s), r)
#else
#define SC3_GDNS_IN(s) ((void)0)
#define SC3_GDNS_OUT(s) ((void)0)
#endif
static int sc3_gdn_early_a(struct sc3_ctx *c, const struct sc3_p3_job *j, dma_ring *r, uint32_t tid) {
    struct sc3_gdn_late *L = &c->gdn_late[tid]; const uint32_t h0 = g_gdn_from[tid], n = g_gdn_from[tid + 1u] - h0; int rc;
    if (j->job_kind == 40u) {
#ifdef SC3_QWEN4_AHEAD
        const uint32_t early = c->ahead.have == SC3_AHEAD_GDN;
        if (!early) { L->p.n = L->p.done = 0u; L->f = (struct sc3_qk_fifo){ .r = r }; } /* else the queue goes on */
#else
        L->f = (struct sc3_qk_fifo){ .r = r };
#endif
        sc3_qk_run_init(&L->i, &c->qk_job, tid, c->vtcm_base + tid * SC3_GDN_LATE_T, SC3_GDN_LATE_T, NULL, 0u, c->vtcm_base + SC3_GDN_LATE_IN);
        sc3_qk_run_init(&L->z, &c->gdn_z_job, tid, c->vtcm_base + SC3_GDN_LATE_Z + tid * SC3_GDN_LATE_Z_T, SC3_GDN_LATE_Z_T, NULL, 0u, c->vtcm_base + SC3_GDN_LATE_IN);
#ifdef SC3_TWINS
        sc3_qk_run_part(&L->z, &c->gdn_z_job, 4u * h0, 4u * n); /* 128 strips, four a head */
#endif
#ifdef SC3_QWEN4_AHEAD
        if (early) { const uint32_t k = L->p.n; L->i.src += (uint64_t)k * L->i.bytes; L->i.out += k * 32u; L->i.n -= k; L->i.cap = L->i.n; }
#endif
        if ((rc = sc3_qk_run_push(&L->i, &L->f)) != 0) return rc;
        return sc3_qk_act(c->qk_job.mode, j->gdn_x, c->vtcm_base + SC3_GDN_LATE_IN, tid, tid + 1u); /* 2,048 inputs: one block each */
    }
    uint8_t *st = c->vtcm_base + SC3_GDN_EARLY_STATE + h0 * 65536u; const uint32_t per = 4u, own = g_gdn_from[1] != 4u; /* own: uneven shares */
    sc3_qk_run_init(&L->o, &c->gdn_out_job, tid, c->vtcm_base + tid * SC3_GDN_LATE_T, SC3_GDN_LATE_T, c->vtcm_base + SC3_GDN_LATE_Z + tid * SC3_GDN_LATE_Z_T, SC3_GDN_LATE_Z_T,
                    c->vtcm_base + SC3_GDN_LATE_OUT);
    L->o.cap = L->o.na;
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t k = 0; k < per; k++) {
            if ((rc = sc3_qk_run_take(&L->z, &L->f)) != 0 || (rc = sc3_qk_run_push(&L->z, &L->f)) != 0) return rc;
            if (L->z.done == L->z.n) L->o.cap = L->o.n;
            if (L->z.pushed == L->z.n && (rc = sc3_qk_run_push(&L->o, &L->f)) != 0) return rc;
        }
        if ((rc = sc3_qk_fifo_to(&L->f, L->st + i)) != 0) return rc;
#ifdef SC3_QWEN4_GDN_LAZY
        if (c->gdn_lz) { uint32_t stored = 0;
            if ((rc = sc3_gdn_lazy_head(r, st + i * 65536u, j->gdn_state, c->gdn_lz, j->gdn_q, j->gdn_k, j->gdn_v, j->gdn_g, j->gdn_beta, j->gdn_step_out, j->gdn_z, j->gdn_norm, j->gdn_out, j->gdn_eps, h0 + i, &stored)) != 0) return rc;
            if (stored) L->f.in++;
            if (own && (rc = sc3_gdn_head_done(c, h0 + i)) != 0) return rc;
            continue; }
#endif
        if ((rc = sc3_gdn_late_head(r, st + i * 65536u, j->gdn_state, j->gdn_q, j->gdn_k, j->gdn_v, j->gdn_g, j->gdn_beta, j->gdn_step_out, j->gdn_z, j->gdn_norm, j->gdn_out, j->gdn_eps, h0 + i)) != 0) return rc;
        L->f.in++;
        if (own && (rc = sc3_gdn_head_done(c, h0 + i)) != 0) return rc;
    }
    if (own) return 0;
    const uint32_t nb = c->gdn_out_job.K / 256u;
    return sc3_qk_act(c->gdn_out_job.mode, c->gdn_out_job.x, c->vtcm_base + SC3_GDN_LATE_OUT, nb * tid / SC3_QK_NT, nb * (tid + 1u) / SC3_QK_NT);
}
static int sc3_gdn_early_b(struct sc3_ctx *c, const struct sc3_p3_job *j, dma_ring *r, uint32_t tid) {
    struct sc3_gdn_late *L = &c->gdn_late[tid]; const uint32_t h0 = g_gdn_from[tid], n = g_gdn_from[tid + 1u] - h0; int rc;
    if (j->job_kind == 42u) {
#ifdef SC3_QWEN4_AHEAD
        while (L->o.done < L->o.n) {
            if ((rc = sc3_qk_run_push(&L->o, &L->f)) != 0 || (L->o.pushed == L->o.n && (rc = sc3_ahead_queue(c, r, tid)) != 0) || (rc = sc3_qk_run_take(&L->o, &L->f)) != 0) return rc;
        }
#else
        while (L->o.done < L->o.n) if ((rc = sc3_qk_run_push(&L->o, &L->f)) != 0 || (rc = sc3_qk_run_take(&L->o, &L->f)) != 0) return rc;
#endif
        return sc3_qk_fifo_to(&L->f, L->f.in);
    }
    sc3_gdn_opt2_prefetch(j->gdn_w, j->gdn_mode == SC3_MODE_BF16_PROBE, j->gdn_conv_w, tid, c->nth);
    L->st = 0u;
#ifdef SC3_QWEN4_AHEAD
    uint32_t zq = 1u; /* z may be queued: its memory is free */
    if (L->p.n) {
        while (L->p.done < L->p.n) if ((rc = sc3_qk_run_take(&L->p, &L->f)) != 0) return rc;
        zq = atomic_fetch_add_explicit(&c->ahead.used, 1u, memory_order_acq_rel) + 1u == SC3_QK_NT;
    }
#endif
    while (L->i.done < L->i.n) {
        if ((rc = sc3_qk_run_push(&L->i, &L->f)) != 0) return rc;
        if (L->st == 0u && L->i.pushed == L->i.n) {
            L->st = L->f.in + 1u;
            for (uint32_t i = 0; i < n; i++, L->f.in++)
                if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(c->vtcm_base + SC3_GDN_EARLY_STATE + (h0 + i) * 65536u),
                               (dma_addr_t)(uintptr_t)(j->gdn_state + (uint64_t)(h0 + i) * 16384u), 512u, 512u, 512u, 128u)) return -41;
#ifdef SC3_QWEN4_AHEAD
        }
        if (!zq) zq = atomic_load_explicit(&c->ahead.used, memory_order_acquire) == SC3_QK_NT;
        if (L->st != 0u && zq == 1u) {
            zq = 2u;
#endif
            if ((rc = sc3_qk_run_push(&L->z, &L->f)) != 0) return rc;
        }
        if ((rc = sc3_qk_run_take(&L->i, &L->f)) != 0) return rc;
    }
#ifdef SC3_QWEN4_AHEAD
    if (zq != 2u) { /* another thread is more than 30 strips behind */
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        while (atomic_load_explicit(&c->ahead.used, memory_order_acquire) != SC3_QK_NT) if (SC3_YIELD(), HAP_perf_get_qtimer_count() - t0 > 38400000ull) return -41;
        if ((rc = sc3_qk_run_push(&L->z, &L->f)) != 0) return rc;
    }
#endif
    SC3_GDNS_OUT(1); SC3_GDNS_IN(2);
    sc3_gdn_opt_ba_gate_worker(j->gdn_w, j->gdn_mode == SC3_MODE_BF16_PROBE, j->gdn_x, j->gdn_y, j->gdn_dt, j->gdn_a,
                               j->gdn_beta_out, j->gdn_g_out, j->gdn_err, tid, c->nth);
    sc3_gdn_opt2_prefetch_ring(j->gdn_ring, tid, c->nth);
    SC3_GDNS_OUT(2);
    return 0;
}
#else
static int sc3_gdn_early_a(struct sc3_ctx *c, const struct sc3_p3_job *j, dma_ring *r, uint32_t tid) {
    if (j->job_kind == 40u) return sc3_qk_start(&c->qk_job, r, tid);
    const int rc = sc3_gdn_early_step_worker(r, c->vtcm_base + SC3_GDN_EARLY_STATE + (uint64_t)tid * SC3_GDN_OPT_VTCM_T, j->gdn_state,
                                             j->gdn_q, j->gdn_k, j->gdn_v, j->gdn_g, j->gdn_beta, j->gdn_step_out,
                                             j->gdn_z, j->gdn_norm, j->gdn_out, j->gdn_eps, tid, c->nth);
    return rc ? rc : sc3_qk_ahead_stage(&c->gdn_out_job, &sc3_gdn_early_lay, tid); /* the four heads just written */
}
static int sc3_gdn_early_b(struct sc3_ctx *c, const struct sc3_p3_job *j, dma_ring *r, uint32_t tid) {
    if (j->job_kind == 42u) return sc3_qk_ahead_finish(&c->gdn_out_job, &sc3_gdn_early_lay, r, tid, 32u / c->nth);
    const struct sc3_qk_next st = { c->vtcm_base + SC3_GDN_EARLY_STATE + (uint64_t)tid * SC3_GDN_OPT_VTCM_T,
                                    (uint64_t)(uintptr_t)(j->gdn_state + (uint64_t)tid * (32u / c->nth) * 16384u), 32u / c->nth, 512u, 128u };
    sc3_gdn_opt2_prefetch(j->gdn_w, j->gdn_mode == SC3_MODE_BF16_PROBE, j->gdn_conv_w, tid, c->nth);
    const int rc = sc3_qk_finish_next(&c->qk_job, r, tid, &st);
    if (rc) return rc;
    sc3_gdn_opt_ba_gate_worker(j->gdn_w, j->gdn_mode == SC3_MODE_BF16_PROBE, j->gdn_x, j->gdn_y, j->gdn_dt, j->gdn_a,
                               j->gdn_beta_out, j->gdn_g_out, j->gdn_err, tid, c->nth);
    sc3_gdn_opt2_prefetch_ring(j->gdn_ring, tid, c->nth);
    return 0;
}
#endif
static int sc3_gdn_early_share(struct sc3_ctx *c, const struct sc3_p3_job *j, dma_ring *r, uint32_t tid) {
    if (j->job_kind == 43u) { while (r->push_idx != r->pop_idx) if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; return 0; }
#ifdef SC3_QWEN4_GDN_LAZY
    if (j->job_kind == 54u) return sc3_gdn_lazy_settle_share(r, c->vtcm_base + SC3_GDN_EARLY_STATE + (uint64_t)tid * SC3_GDN_OPT_VTCM_T, j->gdn_state, c->gdn_lz, tid, c->nth);
#ifdef SC3_TWINS
    if (j->job_kind == 41u && c->gdn_lz) sc3_gdn_lazy_ahead_of(c->gdn_lz, g_gdn_from[tid], g_gdn_from[tid + 1u] - g_gdn_from[tid]);
#else
    if (j->job_kind == 41u && c->gdn_lz) sc3_gdn_lazy_ahead(c->gdn_lz, tid, c->nth);
#endif
#endif
    if (j->job_kind == 41u) {
#ifndef SC3_QWEN4_GDN_LATE_Z /* there the queue is full of z by now */
        const int rc = sc3_qk_ahead_push(&c->gdn_out_job, &sc3_gdn_early_lay, r, tid);
        if (rc) return rc;
#endif
        SC3_GDNS_IN(3);
        const uint32_t p0 = g_gdn_from[tid], p1 = g_gdn_from[tid + 1u]; /* in 32 parts of 256 channels, like the heads */
        if (p1 - p0 == 4u && p0 == 4u * tid) sc3_gdn_opt_conv_norm_worker(j->gdn_ring, j->gdn_x, j->gdn_conv_w, j->gdn_conv_out, j->gdn_eps, tid, c->nth);
        else for (uint32_t p = p0; p < p1; p++) sc3_gdn_opt_conv_norm_worker(j->gdn_ring, j->gdn_x, j->gdn_conv_w, j->gdn_conv_out, j->gdn_eps, p, 32u);
        SC3_GDNS_OUT(3);
        return 0;
    }
    SC3_GDNS_IN(j->job_kind == 42u ? 4u : 0u);
    const int rc = sc3_gdn_early_a(c, j, r, tid);
    SC3_GDNS_OUT(j->job_kind == 42u ? 4u : 0u);
    if (rc) atomic_store_explicit(&c->qk_err, rc, memory_order_relaxed);
    (void)atomic_fetch_add_explicit(&c->qk_ready, 1u, memory_order_acq_rel);
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (atomic_load_explicit(&c->qk_ready, memory_order_acquire) < SC3_QK_NT)
        if (SC3_YIELD(), HAP_perf_get_qtimer_count() - t0 > 384000000ull) return -38;
    const int err = atomic_load_explicit(&c->qk_err, memory_order_relaxed);
#ifdef SC3_QK_PROF
    if (!err && j->job_kind == 42u) { SC3_GDNS_IN(5); const int brc = sc3_gdn_early_b(c, j, r, tid); SC3_GDNS_OUT(5); return brc; }
    SC3_GDNS_IN(1);
#endif
    return err ? err : sc3_gdn_early_b(c, j, r, tid);
}
#endif
#ifdef SC3_QWEN4_FA_EARLY
#include "sc3_fa_early.inc"
#endif
/* One thread's share of a GDN phase; j->job_kind selects it. */
static int sc3_gdn_opt_share(struct sc3_ctx *c, const struct sc3_p3_job *j, dma_ring *r, uint32_t tid) {
#ifdef SC3_QWEN4_GDN_OPT2
    if (j->job_kind == 26u) {
        sc3_gdn_opt2_prefetch(j->gdn_w, j->gdn_mode == SC3_MODE_BF16_PROBE, j->gdn_conv_w, tid, c->nth);
        int lrc = sc3_gdn_opt2_load_state(r, c->vtcm_base + (uint64_t)tid * SC3_GDN_OPT_VTCM_T, j->gdn_state, tid, c->nth);
        if (lrc != 0) return lrc;
    } else if (j->job_kind == 27u) sc3_gdn_opt2_prefetch_ring(j->gdn_ring, tid, c->nth);
    else if (j->gdn_out == NULL) return sc3_gdn_opt2_drain(r, c->nth); /* a refused token */
#endif
    if (j->job_kind == 26u)
        sc3_gdn_opt_ba_gate_worker(j->gdn_w, j->gdn_mode == SC3_MODE_BF16_PROBE, j->gdn_x, j->gdn_y, j->gdn_dt, j->gdn_a,
                                   j->gdn_beta_out, j->gdn_g_out, j->gdn_err, tid, c->nth);
    else if (j->job_kind == 27u)
        sc3_gdn_opt_conv_norm_worker(j->gdn_ring, j->gdn_x, j->gdn_conv_w, j->gdn_conv_out, j->gdn_eps, tid, c->nth);
    else
        return sc3_gdn_opt_step_norm_worker(r, c->vtcm_base + (uint64_t)tid * SC3_GDN_OPT_VTCM_T, j->gdn_state,
                                            j->gdn_q, j->gdn_k, j->gdn_v, j->gdn_g, j->gdn_beta, j->gdn_step_out,
                                            j->gdn_z, j->gdn_norm, j->gdn_out, j->gdn_eps, tid, c->nth);
    return 0;
}
#endif
#ifdef SC3_QWEN4_HC
/* One thread's share of a hyper-connection phase. */
static int sc3_hc_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    uint8_t *vt = c->vtcm_base + (uint64_t)tid * SC3_HC_VTCM_T;
    return c->hc_job.phase ? SC3_HC_UP(&c->hc_job, r, vt, tid) : SC3_HC_DOWN(&c->hc_job, r, vt, tid);
}
#endif
#ifdef SC3_QWEN4_HC_EARLY
#include "sc3_hc_early.inc"
#endif
#if defined(SC3_QWEN4_QUASAR) || defined(SC3_ALL_FORMATS)
/* One thread's share of a matrix in one of the loader's formats. Each thread
 * queues its first weights, stages its part of the input, and waits for the
 * other parts before it multiplies. */
static int sc3_qk_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    const struct sc3_qk_job *j = &c->qk_job;
    const int rc = sc3_qk_start(j, r, tid);
    if (rc) atomic_store_explicit(&c->qk_err, rc, memory_order_relaxed);
    (void)atomic_fetch_add_explicit(&c->qk_ready, 1u, memory_order_acq_rel);
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (atomic_load_explicit(&c->qk_ready, memory_order_acquire) < SC3_QK_NT)
        if (SC3_YIELD(), HAP_perf_get_qtimer_count() - t0 > 384000000ull) { if (rc == 0) sc3_qk_cancel(j, r); return -38; }
    const int err = atomic_load_explicit(&c->qk_err, memory_order_relaxed);
    if (err) { if (rc == 0) sc3_qk_cancel(j, r); return err; }
#ifdef SC3_ALL_FORMATS
    SC3_STEPS_HEAD_T0 const int frc = sc3_qk_finish(j, r, tid); SC3_STEPS_HEAD_T1
    if (frc == 0 && c->qk_flush) {
        const uint32_t S = (j->R + 31u) / 32u, a = S * tid / SC3_QK_NT, b = S * (tid + 1u) / SC3_QK_NT;
        if (b > a) qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(j->out + a * 32u), (qurt_size_t)((b - a) * 128u), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    }
    return frc;
#else
    return sc3_qk_finish(j, r, tid);
#endif
}
#endif
#ifdef SC3_TWO_TOK
#ifdef SC3_PP_BATCH
static int sc3_pp_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
static int sc3_pp_moe_run(struct sc3_ctx *c, uint32_t layer, uint32_t M, uint32_t cap);
static int sc3_pp_gdn_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
#ifdef SC3_PP_SMALL
static int sc3_pp_moef_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
#endif
#ifdef SC3_QWEN4_HC
static inline __attribute__((always_inline)) int sc3_pp_hc_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
#endif
#ifdef SC3_QWEN4_FA_OPT
static int sc3_pp_fa_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
#endif
static int sc3_pp_mat_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
static int sc3_pp_ie_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid); SC3_STEPS_DECL
static int sc3_pp_gdn_run(struct sc3_ctx *c, uint32_t layer, uint32_t M, uint32_t cap);
static void sc3_pp_chain_request(struct sc3_ctx *c, const struct sc3_req *req, struct sc3_rsp *rsp);
#ifdef SC3_DFLASH2
static void sc3_df2_request(struct sc3_ctx *c, const struct sc3_req *req, struct sc3_rsp *rsp);
#endif
#endif
/* One thread's share of a several-token job: 31 a GDN phase, 32 one matrix with two inputs, 33 MoE, 34 a hyper-connection phase. */
#ifdef SC3_DFLASH2
static int sc3_df2_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
#endif
#ifdef SC3_TWO_STAGE
static int sc3_ts_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
static int sc3_ts_go(struct sc3_ctx *c, const float *const *x, uint32_t M, struct sc3_ts_out *out);
static void sc3_ts_request(struct sc3_ctx *c, const struct sc3_req *req, struct sc3_rsp *rsp);
#endif
static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) {
#ifdef SC3_QWEN4_HC_OPT
    if (kind == 34u) {
        struct sc3_hc_job *const j[2] = { &c->hc_job, &c->hc_job2 };
        uint8_t *vt = c->vtcm_base + (uint64_t)tid * SC3_HC_VTCM_T;
        return c->hc_job.phase ? sc3_hc_opt_up2_worker(j, r, vt, tid) : sc3_hc_opt_down2_worker(j, r, vt, tid);
    }
#endif
#ifdef SC3_FA_PAIR
    if (kind == 35u) return sc3_fa2_share(&c->fa2, tid, c->nth);
#endif
#ifdef SC3_QWEN4_PLE
    if (kind == 36u) { sc3_ple2_share(&c->ple2, tid); return 0; }
#endif
#ifdef SC3_PP_BATCH
#ifdef SC3_PP_SMALL
    if (kind == 47u) return sc3_pp_moef_share(c, r, tid);
#endif
#ifdef SC3_PP_FIVE
    if (kind >= 48u && kind <= 52u) { tid = sc3_pp_tid(tid); if (tid == SC3_PP_NONE) return 0; } /* the same thread has the same share in all of them, and its own ring */
#endif
    if (kind == 48u) return sc3_pp_share(c, r, tid);
    if (kind == 49u) return sc3_pp_gdn_share(c, r, tid);
#ifdef SC3_QWEN4_HC
    if (kind == 50u) return sc3_pp_hc_share(c, r, tid);
#endif
#ifdef SC3_QWEN4_FA_OPT
    if (kind == 51u) return sc3_pp_fa_share(c, r, tid);
#endif
#ifdef SC3_PP_SMALL
    if (kind == 56u) return sc3_moeo_drain(r); /* sc3_ahead_drain */
#endif
    if (kind == 52u) return sc3_pp_mat_share(c, r, tid);
    if (kind == 53u) return sc3_pp_ie_share(c, r, tid); SC3_STEPS_SHARE
#ifdef SC3_DFLASH2
    if (kind == 55u) return sc3_df2_share(c, r, tid);
#endif
#ifdef SC3_TWO_STAGE
    if (kind == 57u) return sc3_ts_share(c, r, tid);
#endif
#endif
    if (kind == 33u) return sc3_moe2_run(&c->moe2, r, tid);
    if (kind == 31u) return sc3_gdn_tokens_share(c->gdn_tokens, r, c->vtcm_base + (uint64_t)tid * SC3_GDN_OPT_VTCM_T, tid, c->nth);
    const int rc = sc3_qk_start2(&c->qk_job2, r, tid);
    if (rc) atomic_store_explicit(&c->qk_err, rc, memory_order_relaxed);
    (void)atomic_fetch_add_explicit(&c->qk_ready, 1u, memory_order_acq_rel);
    const uint64_t t0 = HAP_perf_get_qtimer_count(); int late = 0;
    while (atomic_load_explicit(&c->qk_ready, memory_order_acquire) < SC3_QK_NT)
        if (SC3_YIELD(), HAP_perf_get_qtimer_count() - t0 > 384000000ull) { late = -38; break; }
    const int err = late ? late : atomic_load_explicit(&c->qk_err, memory_order_relaxed);
    if (err) { if (rc == 0) sc3_qk_cancel2(&c->qk_job2, r); return err; }
    return sc3_qk_finish2(&c->qk_job2, r, tid);
}
#ifdef SC3_PP_PROF
static int sc3_tok_share_timed(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) { c->pp_e_in[tid] = HAP_perf_get_qtimer_count(); const int rc = sc3_tok_share(c, kind, r, tid); c->pp_e_out[tid] = HAP_perf_get_qtimer_count(); return rc; }
#define sc3_tok_share sc3_tok_share_timed
#define SC3_E_MARK(c, k) do { const uint64_t m_ = HAP_perf_get_qtimer_count(); (c)->pp_e_m[k] += (uint32_t)(m_ - (c)->pp_e_last); (c)->pp_e_last = m_; } while (0)
static int sc3_e_lock(struct sc3_ctx *c, uint32_t r) { const uint64_t t = HAP_perf_get_qtimer_count(); const int rc = HAP_compute_res_hmx_lock(r); c->pp_e_unit[0] += HAP_perf_get_qtimer_count() - t; return rc; }
static void sc3_e_unlock(struct sc3_ctx *c, uint32_t r) { const uint64_t t = HAP_perf_get_qtimer_count(); HAP_compute_res_hmx_unlock(r); c->pp_e_unit[1] += HAP_perf_get_qtimer_count() - t; }
#endif
#endif
static void sc3_p3_run_gemv_work(struct sc3_ctx *c, const struct sc3_p3_job *j, dma_ring *r, uint32_t tid) {
    struct gemv_params w;
    memset(&w, 0, sizeof(w));
    w.vtcm = j->vtcm_base;
    SC3_W_DDR_FROM_JOB(w, j);
    w.R = j->R; w.K = j->K; w.mode = j->mode; w.nth = j->nth; w.reps = 1; w.cfg = 0;
    if (j->mode == 628) { w.resid_mode = 2; w.resid_scale = j->ascf; }
#ifdef SC3_ACTB_B
    else if (j->mode == 734) { w.resid_mode = 1; }
#endif
#ifdef SC3_P3_W6
    int one_shot = (j->nth == SC3_P3_NTHREADS);
    for (int _iter = 0; ; _iter++) {
        uint32_t t;
        if (one_shot) {
            if (_iter > 0) break;
            t = tid;
        } else {
            t = atomic_fetch_add_explicit(&c->pool_next, 1, memory_order_acq_rel);
            if (t >= j->nth) break;
        }
#else
    for (;;) {
        uint32_t t = atomic_fetch_add_explicit(&c->pool_next, 1, memory_order_acq_rel);
        if (t >= j->nth) break;
#endif
#ifdef SC3_P3_W4_DEPTH4
        uint8_t *myW = j->vtcm_base + (uint64_t)tid * (2ull * j->wb);
        uint8_t *scr = j->vtcm_base + j->scr_base + (uint64_t)tid * j->scr_bytes;
#else
        (void)tid;
        uint8_t *myW = j->vtcm_base + (uint64_t)t * j->wb;
        uint8_t *scr = j->vtcm_base + j->scr_base + (uint64_t)t * j->scr_bytes;
#endif
        uint8_t *vtmp = scr + 256;
        float *oV = (float *)(scr + 1024);
        w.rows0 = (uint32_t)((uint64_t)t * j->rows_per);
        w.rows1 = (uint32_t)(((uint64_t)t + 1ull) * j->rows_per);
        w.tidx = t; w.bad = 0;
        if (j->mode == 628
#ifdef SC3_ACTB_B
            || j->mode == 734
#endif
           ) w.resid = j->resid + (uint64_t)t * j->rows_per;
        int tb = gemv_kernels_run_tiled(&w, r, myW, j->vtcm_base + j->act_off_v,
                                        oV, vtmp, (uint32_t)j->rows_per);
        if (tb != 0 || w.bad) {
            atomic_store_explicit(&c->pool_bad, -40, memory_order_release);
            break;
        }
#ifdef SC3_QWEN4_GDN_OPT
        if (j->mode == 650) sc3_gdn_opt_scale(oV, (uint32_t)j->rows_per, j->ascf);
#endif
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(j->out + (uint64_t)t * j->rows_per),
                     (dma_addr_t)(uintptr_t)oV, (size_t)(j->rows_per * 4ull))
            || gg_pop_timeout(r, 20000000ull) < 0) {
            atomic_store_explicit(&c->pool_bad, -41, memory_order_release);
            break;
        }
    }
}
#ifdef SC3_P3_W2_ATTN
static void sc3_p3_run_attn_work(struct sc3_ctx *c, const struct sc3_p3_job *j,
                                 dma_ring *r, uint8_t *scr) {
    for (;;) {
        uint32_t kv = atomic_fetch_add_explicit(&c->pool_next, 1, memory_order_acq_rel);
        if (kv >= SC3_N_KV_HEAD) break;
        int rc = sc3_attention_kv_head(c, j->attn_layer, j->attn_pos, kv,
                                       j->attn_q, j->attn_out, r, scr);
        if (rc != 0) {
            atomic_store_explicit(&c->pool_bad, rc, memory_order_release);
            break;
        }
    }
}
#endif
#ifdef SC3_P3_W3
static inline uint32_t sc3w3_fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float sc3w3_frd32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static float sc3w3_fp16_to_f32_bits(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 31) bits = sign | (0xffu << 23) | (frac << 13);
    else if (exp == 0) {
        if (!frac) return sc3w3_frd32(sign);
        int e = -14;
        while (!(frac & 0x400u)) { frac <<= 1; e--; }
        frac &= 0x3ffu;
        bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
    } else bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    return sc3w3_frd32(bits);
}
static uint16_t sc3w3_f32_to_fp16_rne(float f) {
    uint32_t x = sc3w3_fbits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int xf = (int)((x >> 23) & 0xff);
    int e = xf - 112;
    uint32_t m = x & 0x7fffffu;
    if (xf == 255) {
        if (!m) return (uint16_t)(sign | 0x7c00u);
        uint32_t p = m >> 13; if (!p) p = 1;
        return (uint16_t)(sign | 0x7c00u | p);
    }
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        m |= 0x800000u;
        int shift = 14 - e;
        if (shift > 24) return (uint16_t)sign;
        uint32_t res = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t res = ((uint32_t)e << 10) | (m >> 13);
    uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
    return (uint16_t)(sign | res);
}
static inline HVX_Vector sc3w3_rne_hvx(HVX_Vector pv, HVX_Vector halfv, HVX_Vector neghalfv,
                                       HVX_Vector one, HVX_Vector negone, HVX_Vector zero) {
    HVX_Vector nv = Q6_Vw_equals_Vsf(pv);
    HVX_Vector nf = Q6_Vsf_equals_Vw(nv);
    HVX_Vector frac = Q6_Vsf_vsub_VsfVsf(pv, nf);
    HVX_Vector is_odd = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(nv, one), one), one, zero);
    HVX_VectorPred oddp = Q6_Q_vcmp_eq_VwVw(is_odd, one);
    HVX_VectorPred p_inc = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VsfVsf(frac, halfv),
                                      Q6_Q_and_QQ(Q6_Q_vcmp_eq_VwVw(frac, halfv), oddp));
    HVX_VectorPred p_dec = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VsfVsf(neghalfv, frac),
                                      Q6_Q_and_QQ(Q6_Q_vcmp_eq_VwVw(frac, neghalfv), oddp));
    HVX_Vector inc = Q6_V_vmux_QVV(p_inc, one, zero);
    HVX_Vector dec = Q6_V_vmux_QVV(p_dec, negone, zero);
    return Q6_Vw_vadd_VwVw(nv, Q6_Vw_vadd_VwVw(inc, dec));
}
static inline uint32_t sc3w3_amax_bits32_hvx(HVX_Vector xv, HVX_Vector absmask) {
    HVX_Vector av = Q6_V_vand_VV(xv, absmask);
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 64));
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 32));
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 16));
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 8));
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 4));
    uint32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = av;
    return tmp[0];
}
static void sc3_p3_run_prep_work(const struct sc3_p3_job *j, uint32_t tid) {
    const float *in = j->prep_in;
    uint8_t *out = j->prep_vtcm_dst;
    const uint32_t K = j->prep_K;
    const uint32_t cls = j->prep_cls;
#ifdef SC3_FMT_DESC
    if (cls == 30u) { /* a bad input stages zeros in its block; the scores check on the host then fails */
        const uint32_t nbk = K / 256u, b0 = nbk * tid / SC3_P3_NTHREADS, b1 = nbk * (tid + 1u) / SC3_P3_NTHREADS;
        if (sc3_qk_act(j->prep_mode, in, out, b0, b1) != 0) atomic_store_explicit(j->prep_err, -55, memory_order_relaxed);
        return;
    }
#endif
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one = Q6_V_vsplat_R(1);
    const HVX_Vector negone = Q6_V_vsplat_R(-1);
    const HVX_Vector halfv = Q6_V_vsplat_R(0x3F000000);
    const HVX_Vector neghalfv = Q6_V_vsplat_R((int32_t)0xBF000000);
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector onesB = Q6_V_vsplat_R(0x01010101);
    const HVX_Vector lim127 = Q6_V_vsplat_R(127);
    const HVX_Vector limn127 = Q6_V_vsplat_R(-127);
    if (cls == 8u) {
        const uint32_t nb = K / 256u;
        const uint32_t b0 = (nb * tid) / SC3_P3_NTHREADS;
        const uint32_t b1 = (nb * (tid + 1u)) / SC3_P3_NTHREADS;
        for (uint32_t b = b0; b < b1; b++) {
            const float *xp = in + (uint64_t)b * 256u;
            uint32_t best_bits = 0;
            int best_idx = 0;
            for (int i = 0; i < 256; i++) {
                uint32_t bt = sc3w3_fbits(xp[i]) & 0x7fffffffu;
                if (bt > best_bits) { best_bits = bt; best_idx = i; }
            }
            if (best_bits == 0u) {
                for (uint32_t kt = 0; kt < 8u; kt++) {
                    uint8_t *dst = out + (uint64_t)(b * 8u + kt) * 1152ull;
                    for (int g = 0; g < 9; g++)
                        *(HVX_Vector *)(dst + (uint64_t)g * 128ull) = zero;
                }
                continue;
            }
            float iscale = -127.0f / xp[best_idx];
            float da = 1.0f / iscale;
            const HVX_Vector iv = Q6_V_vsplat_R((int32_t)sc3w3_fbits(iscale));
            const HVX_Vector dav = Q6_V_vsplat_R((int32_t)sc3w3_fbits(da));
            for (uint32_t kt = 0; kt < 8u; kt++) {
                HVX_Vector xv = *(const HVX_Vector *)(xp + kt * 32u);
                HVX_Vector pv = Q6_Vsf_vmpy_VsfVsf(xv, iv);
                HVX_Vector qv = sc3w3_rne_hvx(pv, halfv, neghalfv, one, negone, zero);
                qv = Q6_Vw_vmin_VwVw(qv, lim127);
                HVX_Vector hv = Q6_Vh_vpack_VwVw_sat(qv, qv);
                HVX_Vector bv = Q6_Vb_vpack_VhVh_sat(hv, hv);
                uint32_t words[32] __attribute__((aligned(128)));
                *(HVX_Vector *)words = bv;
                uint8_t *dst = out + (uint64_t)(b * 8u + kt) * 1152ull;
                for (int g = 0; g < 8; g++)
                    *(HVX_Vector *)(dst + (uint64_t)g * 128ull) = Q6_V_vsplat_R((int32_t)words[g]);
                *(HVX_Vector *)(dst + 1024) = dav;
            }
        }
        return;
    }
    const uint64_t stride = (cls == 7u) ? 1280ull : 1152ull;
    const uint32_t nkt = K / 32u;
    const uint32_t k0 = (nkt * tid) / SC3_P3_NTHREADS;
    const uint32_t k1 = (nkt * (tid + 1u)) / SC3_P3_NTHREADS;
    for (uint32_t kt = k0; kt < k1; kt++) {
        uint8_t *dst = out + (uint64_t)kt * stride;
        HVX_Vector xv = *(const HVX_Vector *)(in + (uint64_t)kt * 32u);
        uint32_t ab = sc3w3_amax_bits32_hvx(xv, absmask);
        if (ab == 0u) {
            for (int g = 0; g < (cls == 7u ? 10 : 9); g++)
                *(HVX_Vector *)(dst + (uint64_t)g * 128ull) = zero;
            continue;
        }
        float amax = sc3w3_frd32(ab);
        float dpre = amax / 127.0f;
        float id = 1.0f / dpre;
        HVX_Vector idv = Q6_V_vsplat_R((int32_t)sc3w3_fbits(id));
        HVX_Vector pv = Q6_Vsf_vmpy_VsfVsf(xv, idv);
        HVX_Vector qv = sc3w3_rne_hvx(pv, halfv, neghalfv, one, negone, zero);
        qv = Q6_Vw_vmin_VwVw(qv, lim127);
        qv = Q6_Vw_vmax_VwVw(qv, limn127);
        HVX_Vector hv = Q6_Vh_vpack_VwVw_sat(qv, qv);
        HVX_Vector bv = Q6_Vb_vpack_VhVh_sat(hv, hv);
        uint32_t words[32] __attribute__((aligned(128)));
        *(HVX_Vector *)words = bv;
        for (int g = 0; g < 8; g++)
            *(HVX_Vector *)(dst + (uint64_t)g * 128ull) = Q6_V_vsplat_R((int32_t)words[g]);
        float da = sc3w3_fp16_to_f32_bits(sc3w3_f32_to_fp16_rne(dpre));
        *(HVX_Vector *)(dst + 1024) = Q6_V_vsplat_R((int32_t)sc3w3_fbits(da));
        if (cls == 7u) {
            HVX_Vector sv = Q6_Vw_vrmpyacc_VwVbVb(zero, onesB, bv);
            int32_t stmp[32] __attribute__((aligned(128)));
            *(HVX_Vector *)stmp = sv;
            int32_t asum = stmp[0]+stmp[1]+stmp[2]+stmp[3]+stmp[4]+stmp[5]+stmp[6]+stmp[7];
            volatile float sp = dpre * (float)asum;
            float sa = sc3w3_fp16_to_f32_bits(sc3w3_f32_to_fp16_rne(sp));
            *(HVX_Vector *)(dst + 1152) = Q6_V_vsplat_R((int32_t)sc3w3_fbits(sa));
        }
    }
}
static void sc3_p3_run_swiglu_work(const struct sc3_p3_job *j, uint32_t tid) {
    uint32_t chunk = j->swi_n / SC3_P3_NTHREADS;
    uint32_t off = tid * chunk;
    elem_swiglu(j->swi_gate + off, j->swi_up + off, j->swi_out + off, chunk);
}
#if defined(SC3_P3_PF_SWIGLU_HVX)
/* Branch B kind-9 slice helper: forward declaration only (definition after
 * the validated sc3_pf_swiglu_hvx_core, which it reuses verbatim per slice). */
__attribute__((noinline)) static void sc3_p3_run_pf_swiglu_work(const struct sc3_p3_job *j, uint32_t tid);
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD)
/* Branch B two-generation kind-11 slice helper: forward declaration only
 * (definition beside sc3_p3_run_pf_swiglu_work, verbatim scalar body). */
__attribute__((noinline)) static void sc3_p3_run_pf_tabbuild_work(const struct sc3_p3_job *j, uint32_t tid);
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL)
/* RMSNorm row-parallel kind-12 slice helper: forward declaration only
 * (definition beside sc3_m5_rsqrt_f32; kind 11 is the validated twogen
 * SwiGLU table-build kind in the stacked baseline, so RMSNorm uses the
 * next free kind 12). */
__attribute__((noinline)) static void sc3_p3_run_pf_rmsnorm_work(const struct sc3_p3_job *j, uint32_t tid);
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX)
/* Phase-1B fused stage3 kind-13 slice helper: forward declaration only
 * (definition beside the validated SwiGLU HVX core, reusing
 * sc3_pf_widen64 verbatim per head slice; kind 13 is the next free
 * kind in the stacked RMSNorm baseline: 9/10/11/12 consumed). */
__attribute__((noinline)) static void sc3_p3_run_pf_stage3_work(struct sc3_ctx *c, const struct sc3_p3_job *j, uint32_t tid);
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH)
/* Phase-2 M-batched stage3 kind-14 slice helper: forward declaration
 * only (definition beside the kind-13 work; kind 14 is the lowest
 * unused kind >=14 in the validated Phase-1B stack: kinds 0-13 consumed
 * incl. 9/11/12/13, kind 10 is dev-wake only, 20-23 measurement-only). */
__attribute__((noinline)) static void sc3_p3_run_pf_mb_work(struct sc3_ctx *c, const struct sc3_p3_job *j, uint32_t tid);
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && defined(SC3_M6_KV_Q8)
/* Phase-3 shared-KV batched attention kind-15 slice helper: forward
 * declaration only (definition beside the grouped attention; kind 15
 * is the lowest unused kind in the validated Phase-2 stack: kinds
 * 1/4/5 decode, 9/11/12/13/14 consumed, 10 dev-wake, 20-23 meas.). */
__attribute__((noinline)) static void sc3_p3_run_pf_ab_work(struct sc3_ctx *c, const struct sc3_p3_job *j, dma_ring *r, uint8_t *scr);
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE)
__attribute__((noinline)) static void sc3_p3_run_pool_wake_work(const struct sc3_p3_job *j, uint32_t tid) {
    /* Branch B wake kind-10 no-op (dev wake floor only). Volatile probe +
     * barrier keep the empty body emitted (prevent DCE/inline-away);
     * writes nothing outside its own volatile stack slot. */
    volatile uint32_t pf_wake_probe = j->pf_n + j->pf_comp + tid;
    (void)pf_wake_probe;
    asm volatile("" ::: "memory");
}
#endif
static void sc3_p3_run_qknorm_work(const struct sc3_p3_job *j, uint32_t tid) {
    const uint32_t q_per = SC3_N_HEAD / SC3_P3_NTHREADS;
    const uint32_t k_per = SC3_N_KV_HEAD / SC3_P3_NTHREADS;
    for (uint32_t h = tid * q_per; h < (tid + 1u) * q_per; h++) {
        elem_rmsnorm(j->qk_qpre + h * SC3_HEAD_DIM, j->qk_qgamma,
                     j->qk_qn + h * SC3_HEAD_DIM, SC3_HEAD_DIM, j->qk_eps);
        memcpy(j->qk_q + h * SC3_HEAD_DIM, j->qk_qn + h * SC3_HEAD_DIM,
               (size_t)SC3_HEAD_DIM * sizeof(float));
        elem_rope_apply_table(j->qk_q + h * SC3_HEAD_DIM, 1u, SC3_HEAD_DIM, j->qk_ct, j->qk_st);
    }
    for (uint32_t h = tid * k_per; h < (tid + 1u) * k_per; h++) {
        elem_rmsnorm(j->qk_kpre + h * SC3_HEAD_DIM, j->qk_kgamma,
                     j->qk_kn + h * SC3_HEAD_DIM, SC3_HEAD_DIM, j->qk_eps);
        memcpy(j->qk_k + h * SC3_HEAD_DIM, j->qk_kn + h * SC3_HEAD_DIM,
               (size_t)SC3_HEAD_DIM * sizeof(float));
        elem_rope_apply_table(j->qk_k + h * SC3_HEAD_DIM, 1u, SC3_HEAD_DIM, j->qk_ct, j->qk_st);
    }
}
#endif
#ifdef SC3_P3_W4
static int sc3_kv_append_impl(struct sc3_ctx *c, uint32_t layer, uint32_t kv,
                              uint32_t pos, const float *kvec, const float *vvec,
                              int update_tab);
static void sc3_p3_run_kv_append_work(struct sc3_ctx *c, const struct sc3_p3_job *j, uint32_t tid) {
    const uint32_t kv_per = SC3_N_KV_HEAD / SC3_P3_NTHREADS;
    uint32_t kv0 = tid * kv_per;
    for (uint32_t kv = kv0; kv < kv0 + kv_per; kv++) {
        int rc = sc3_kv_append_impl(c, j->kv_layer, kv, j->kv_pos,
                                    j->kv_k + kv * SC3_HEAD_DIM,
                                    j->kv_v + kv * SC3_HEAD_DIM, 0);
        if (rc != 0) {
            atomic_store_explicit(&c->pool_bad, rc, memory_order_release);
            break;
        }
    }
}
static void sc3_p3_run_fused_gemv_work(struct sc3_ctx *c, const struct sc3_p3_job *j,
                                       dma_ring *r, uint32_t tid) {
    struct gemv_params w;
    memset(&w, 0, sizeof(w));
    w.vtcm = j->vtcm_base;
    w.K = j->K;
    w.mode = j->mode;
    w.nth = j->nth;
    w.reps = 1;
    w.cfg = 0;
    w.resid_mode = 1;
#ifdef SC3_P3_W6
    if (j->fused_skip_resid) w.resid_mode = 0;
#endif
#ifdef SC3_P3_W4_DEPTH4
    uint8_t *myW = j->vtcm_base + (uint64_t)tid * (2ull * j->wb);
#else
    uint8_t *myW = j->vtcm_base + (uint64_t)tid * j->wb;
#endif
    uint8_t *scr = j->vtcm_base + j->scr_base + (uint64_t)tid * j->scr_bytes;
    uint8_t *vtmp = scr + 256;
    float *oV = (float *)(scr + 1024);
    const uint32_t total = j->fused_nsub * j->nth;
    for (;;) {
        uint32_t s = atomic_fetch_add_explicit(&c->pool_next, 1, memory_order_acq_rel);
        if (s >= total) break;
        uint32_t sub = s / j->nth;
        uint32_t t = s % j->nth;
        uint64_t rows_per = j->fused_rows_per[sub];
        SC3_W_DDR_FROM_FUSED(w, j, sub);
        w.R = j->fused_R[sub];
        w.rows0 = (uint32_t)((uint64_t)t * rows_per);
        w.rows1 = (uint32_t)(((uint64_t)t + 1ull) * rows_per);
        w.tidx = t;
        w.bad = 0;
#ifdef SC3_P3_W6
        w.resid = j->fused_skip_resid ? NULL : (j->fused_resid[sub] + (uint64_t)t * rows_per);
#else
        w.resid = j->fused_resid[sub] + (uint64_t)t * rows_per;
#endif
        int tb = gemv_kernels_run_tiled(&w, r, myW, j->vtcm_base + j->act_off_v,
                                        oV, vtmp, (uint32_t)rows_per);
        if (tb != 0 || w.bad) {
            atomic_store_explicit(&c->pool_bad, -40, memory_order_release);
            break;
        }
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(j->fused_out[sub] + (uint64_t)t * rows_per),
                     (dma_addr_t)(uintptr_t)oV, (size_t)(rows_per * 4ull))
            || gg_pop_timeout(r, 20000000ull) < 0) {
            atomic_store_explicit(&c->pool_bad, -41, memory_order_release);
            break;
        }
    }
}
#endif
#if defined(SC3_P3_W6) || defined(SC3_M5_PREFILL)
static void sc3_p3_run_rmsnorm_prep_work(const struct sc3_p3_job *j, uint32_t tid) { SC3_LOOP_SHIFT
    const HVX_Vector inv_v = elem_splatf(j->rms_inv);
#ifdef SC3_FMT_DESC
    if (j->prep_cls == 8u || j->prep_cls == 30u) {
#else
    if (j->prep_cls == 8u) {
#endif
        const uint32_t nb = j->prep_K / 256u;
        const uint32_t b0 = (nb * tid) / SC3_P3_NTHREADS;
        const uint32_t b1 = (nb * (tid + 1u)) / SC3_P3_NTHREADS;
        for (uint32_t b = b0; b < b1; b++) {
            const float *xp = j->rms_x + (uint64_t)b * 256u;
            const float *gp = j->rms_gamma + (uint64_t)b * 256u;
            float *op = j->rms_out + (uint64_t)b * 256u;
            for (uint32_t kt = 0; kt < 8u; kt++) {
                HVX_Vector xv = Q6_Vsf_vmpy_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(xp + kt * 32u), inv_v),
                    *(const HVX_Vector *)(gp + kt * 32u));
                *(HVX_Vector *)(op + kt * 32u) = xv;
            }
        }
        sc3_p3_run_prep_work(j, tid);
        return;
    }
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one = Q6_V_vsplat_R(1);
    const HVX_Vector negone = Q6_V_vsplat_R(-1);
    const HVX_Vector halfv = Q6_V_vsplat_R(0x3F000000);
    const HVX_Vector neghalfv = Q6_V_vsplat_R((int32_t)0xBF000000);
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector lim127 = Q6_V_vsplat_R(127);
    const HVX_Vector limn127 = Q6_V_vsplat_R(-127);
    const uint32_t nkt = j->prep_K / 32u;
    const uint32_t k0 = (nkt * tid) / SC3_P3_NTHREADS;
    const uint32_t k1 = (nkt * (tid + 1u)) / SC3_P3_NTHREADS;
    uint8_t *out = j->prep_vtcm_dst;
    for (uint32_t kt = k0; kt < k1; kt++) {
        HVX_Vector xv = Q6_Vsf_vmpy_VsfVsf(
            Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(j->rms_x + (uint64_t)kt * 32u), inv_v),
            *(const HVX_Vector *)(j->rms_gamma + (uint64_t)kt * 32u));
        *(HVX_Vector *)(j->rms_out + (uint64_t)kt * 32u) = xv;
        uint8_t *dst = out + (uint64_t)kt * 1152ull;
        uint32_t ab = sc3w3_amax_bits32_hvx(xv, absmask);
        if (ab == 0u) {
            for (int g = 0; g < 9; g++)
                *(HVX_Vector *)(dst + (uint64_t)g * 128ull) = zero;
            continue;
        }
        float amax = sc3w3_frd32(ab);
        float dpre = amax / 127.0f;
        float id = 1.0f / dpre;
        HVX_Vector idv = Q6_V_vsplat_R((int32_t)sc3w3_fbits(id));
        HVX_Vector pv = Q6_Vsf_vmpy_VsfVsf(xv, idv);
        HVX_Vector qv = sc3w3_rne_hvx(pv, halfv, neghalfv, one, negone, zero);
        qv = Q6_Vw_vmin_VwVw(qv, lim127);
        qv = Q6_Vw_vmax_VwVw(qv, limn127);
        HVX_Vector hv = Q6_Vh_vpack_VwVw_sat(qv, qv);
        HVX_Vector bv = Q6_Vb_vpack_VhVh_sat(hv, hv);
        uint32_t words[32] __attribute__((aligned(128)));
        *(HVX_Vector *)words = bv;
        for (int g = 0; g < 8; g++)
            *(HVX_Vector *)(dst + (uint64_t)g * 128ull) = Q6_V_vsplat_R((int32_t)words[g]);
        float da = sc3w3_fp16_to_f32_bits(sc3w3_f32_to_fp16_rne(dpre));
        *(HVX_Vector *)(dst + 1024) = Q6_V_vsplat_R((int32_t)sc3w3_fbits(da));
    }
}
static void sc3_p3_run_swiglu_prep_work(const struct sc3_p3_job *j, uint32_t tid) {
    sc3_p3_run_swiglu_work(j, tid);
    sc3_p3_run_prep_work(j, tid);
}
#endif
#ifdef SC3_QK_PROF
#ifndef SC3_QWEN4_CHAIN
#error "SC3_QK_PROF requires SC3_QWEN4_CHAIN"
#endif
/* Everything since the last mark belongs to `slot`; the workers are idle here. slot SC3_PF_SLOTS: only start counting. */
static void sc3_pf_mark(struct sc3_ctx *c, uint32_t slot) {
    uint64_t n[SC3_PF_F] = { HAP_perf_get_qtimer_count(), 0, 0, c->ring->pf_bytes, c->ring->pf_wait, c->ring->pf_empty };
    for (uint32_t i = 0; i < SC3_P3_NWORKERS; i++) { const dma_ring *r = c->pool_workers[i].ring; n[1] += r->pf_busy; n[2] += r->pf_wait; n[3] += r->pf_bytes; n[5] += r->pf_empty; }
    if (slot == SC3_PF_SLOTS) memset(c->pf, 0, sizeof c->pf);
    else for (uint32_t k = 0; k < SC3_PF_F; k++) c->pf[slot][k] += (uint32_t)(n[k] - c->pf_last[k]);
    memcpy(c->pf_last, n, sizeof n);
}
#define SC3_PF_MARK(slot) sc3_pf_mark(c, (slot))
/* Adds what the eight threads counted in up to six steps to the rows from slot on, and clears it; the threads are idle here. */
static void sc3_pf_steps(struct sc3_ctx *c, uint32_t slot, uint64_t t[8][8][4]) {
    for (uint32_t s = 0; s < 6u; s++) { for (uint32_t k = 0; k < 4u; k++) { uint64_t v = 0; for (uint32_t i = 0; i < 8u; i++) v += t[i][s][k]; c->pf[slot + s][k] += (uint32_t)(v >> 6); } c->pf[slot + s][4] += (uint32_t)(t[7][s][0] >> 6); }
    memset(t, 0, 8u * 8u * 4u * 8u);
}
_Static_assert(SC3_PF_LAYERS * SC3_CHAIN_STAGES * 4u + sizeof(((struct sc3_ctx *)0)->pf) <= SC3_CHAIN_MAX * SC3_CHAIN_STAGES * 4u, "profile rows exceed the tick area");
#else
#define SC3_PF_MARK(slot) ((void)0)
#endif
#ifdef SC3_MOE_ANY
/* One thread's share of the MoE phase just published. */
static int sc3_moe_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    if (c->moep_job.phase >= SC3_MOEA_PH_ROUTER0) return sc3_moea_worker(&c->moea, r, tid);
#ifdef SC3_QWEN4_MOE_OPT
    if (c->moep_job.phase == SC3_MOEP_ALL) return sc3_moeo_run(&c->moeo, r, tid);
#endif
    return sc3_moep_worker(&c->moep_job, r, tid);
}
#endif
#ifdef SC3_TWINS
#include "sc3_twin.inc"
#endif
static void sc3_p3_worker_fn(void *arg) {
    struct sc3_p3_worker *pw = (struct sc3_p3_worker *)arg;
    struct sc3_ctx *c = pw->c;
    uint32_t my_gen = 0;
#ifdef SC3_P3_W2
    for (;;) {
        if (atomic_load_explicit(&c->pool_abort, memory_order_acquire)) break;
        if (atomic_load_explicit(&c->pool_active, memory_order_acquire) == 0u) {
#ifdef SC3_TWINS
            sc3_share_sleep(c, pw->idx);
#else
            (void)qurt_sem_down_timed(&c->pool_go[pw->idx], 10000);
#endif
            continue;
        }
#ifdef SC3_TWINS
        int hvx_locked = sc3_share_hvx(1) == 0;
#else
        int hvx_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0);
#endif
#ifdef SC3_M5_PREFILL
        if (hvx_locked) atomic_fetch_add_explicit(&c->pool_hvx_locked, 1u, memory_order_acq_rel);
#endif
        while (!atomic_load_explicit(&c->pool_abort, memory_order_acquire) &&
               atomic_load_explicit(&c->pool_active, memory_order_acquire) != 0u) {
            uint32_t gen = atomic_load_explicit(&c->pool_gen, memory_order_acquire);
            if (gen == my_gen) { SC3_YIELD(); continue; }
            my_gen = gen;
#ifdef SC3_QK_PROF
            const uint64_t pf0 = sc3_pf_cycles();
#endif
            if (!hvx_locked) {
                atomic_store_explicit(&c->pool_bad, -40, memory_order_release);
            } else {
                const struct sc3_p3_job j = c->p3_job;
#ifdef SC3_P3_W2_ATTN
                if (j.job_kind == 1u) {
#ifdef SC3_M6_KV_Q8
                    sc3_p3_run_attn_work(c, &j, pw->ring, c->vtcm_base + (uint64_t)pw->idx * 49152u);
#elif defined(SC3_M6_ATTN)
                    sc3_p3_run_attn_work(c, &j, pw->ring, c->vtcm_base + (uint64_t)pw->idx * 32768u);
#else
                    sc3_p3_run_attn_work(c, &j, pw->ring, c->vtcm_base + (uint64_t)pw->idx * 16384u);
#endif
                } else
#endif
#ifdef SC3_P3_W3
                if (j.job_kind == 2u) {
                    sc3_p3_run_prep_work(&j, pw->idx);
                } else if (j.job_kind == 3u) {
                    sc3_p3_run_swiglu_work(&j, pw->idx);
                } else if (j.job_kind == 4u) {
                    sc3_p3_run_qknorm_work(&j, pw->idx);
                } else
#endif
#ifdef SC3_P3_W4
                if (j.job_kind == 5u) {
                    sc3_p3_run_kv_append_work(c, &j, pw->idx);
                } else if (j.job_kind == 6u) {
                    sc3_p3_run_fused_gemv_work(c, &j, pw->ring, pw->idx);
                } else
#endif
#if defined(SC3_P3_W6) || defined(SC3_M5_PREFILL)
                if (j.job_kind == 7u) {
                    sc3_p3_run_rmsnorm_prep_work(&j, pw->idx);
                } else if (j.job_kind == 8u) {
                    sc3_p3_run_swiglu_prep_work(&j, pw->idx);
#if defined(SC3_P3_PF_SWIGLU_HVX)
                } else if (j.job_kind == 9u) {
                    sc3_p3_run_pf_swiglu_work(&j, pw->idx);
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD)
                } else if (j.job_kind == 11u) {
                    sc3_p3_run_pf_tabbuild_work(&j, pw->idx);
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL)
                } else if (j.job_kind == 12u) {
                    sc3_p3_run_pf_rmsnorm_work(&j, pw->idx);
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX)
                } else if (j.job_kind == 13u) {
                    sc3_p3_run_pf_stage3_work(c, &j, pw->idx);
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH)
                } else if (j.job_kind == 14u) {
                    sc3_p3_run_pf_mb_work(c, &j, pw->idx);
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) && defined(SC3_M6_KV_Q8)
                } else if (j.job_kind == 15u) {
                    sc3_p3_run_pf_ab_work(c, &j, pw->ring, c->vtcm_base + (uint64_t)pw->idx * 49152u);
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE)
                } else if (j.job_kind == 10u) {
                    sc3_p3_run_pool_wake_work(&j, pw->idx);
#endif
#if defined(SC3_QWEN4_GDN)
                } else if (j.job_kind == 16u) {
                    if (j.gdn_mode == SC3_MODE_BF16_PROBE)
                        sc3_gdn_bf16_gemv_worker((const uint16_t *)j.gdn_w, j.gdn_x, j.gdn_y, j.gdn_R, j.gdn_K, pw->idx, c->nth);
                    else
                        sc3_gdn_q80_gemv_worker(j.gdn_w, j.gdn_x, j.gdn_y, j.gdn_R, j.gdn_K, pw->idx, c->nth);
                } else if (j.job_kind == 17u) {
                    sc3_gdn_conv_silu_worker(j.gdn_ring, j.gdn_x, j.gdn_conv_w, j.gdn_conv_out, pw->idx, c->nth);
                } else if (j.job_kind == 18u) {
                    sc3_gdn_l2norm_qk_worker(j.gdn_conv_out, j.gdn_conv_out + 2048u, j.gdn_eps, pw->idx, c->nth);
                } else if (j.job_kind == 19u) {
                    int grc = sc3_gdn_step_dma_worker(pw->ring, c->vtcm_base + (uint64_t)pw->idx * 73728ull,
                                                      j.gdn_state, j.gdn_q, j.gdn_k, j.gdn_v, j.gdn_g, j.gdn_beta, j.gdn_out, pw->idx, c->nth);
                    if (grc != 0) atomic_store_explicit(&c->pool_bad, grc, memory_order_release);
                } else if (j.job_kind == 20u) {
                    sc3_gdn_gated_rmsnorm_worker(j.gdn_x, j.gdn_z, j.gdn_norm, j.gdn_out, j.gdn_eps, pw->idx, c->nth);
#endif
#if defined(SC3_QWEN4_GDN_OPT)
#ifdef SC3_QWEN4_GDN_EARLY
#ifdef SC3_QWEN4_GDN_LAZY
                } else if ((j.job_kind >= 40u && j.job_kind <= 43u) || j.job_kind == 54u) {
#else
                } else if (j.job_kind >= 40u && j.job_kind <= 43u) {
#endif
                    int erc = sc3_gdn_early_share(c, &j, pw->ring, pw->idx);
                    if (erc != 0) atomic_store_explicit(&c->pool_bad, erc, memory_order_release);
#endif
#ifdef SC3_QWEN4_FA_EARLY
                } else if (j.job_kind == 44u || j.job_kind == 45u) {
                    int erc = sc3_fa_early_share(c, j.job_kind, pw->ring, pw->idx);
                    if (erc != 0) atomic_store_explicit(&c->pool_bad, erc, memory_order_release);
#endif
                } else if (j.job_kind >= 26u && j.job_kind <= 28u) {
                    int orc = sc3_gdn_opt_share(c, &j, pw->ring, pw->idx);
                    if (orc != 0) atomic_store_explicit(&c->pool_bad, orc, memory_order_release);
#endif
#if defined(SC3_QWEN4_HC)
                } else if (j.job_kind == 29u) {
                    int hrc = sc3_hc_share(c, pw->ring, pw->idx);
                    if (hrc != 0) atomic_store_explicit(&c->pool_bad, hrc, memory_order_release);
#ifdef SC3_QWEN4_HC_EARLY
                } else if (j.job_kind == 46u) {
                    int erc = sc3_hc_early_share(c, pw->ring, pw->idx);
                    if (erc != 0) atomic_store_explicit(&c->pool_bad, erc, memory_order_release);
#endif
#endif
#if defined(SC3_QWEN4_QUASAR) || defined(SC3_ALL_FORMATS)
                } else if (j.job_kind == 30u) {
                    int qrc = sc3_qk_share(c, pw->ring, pw->idx);
                    if (qrc != 0) atomic_store_explicit(&c->pool_bad, qrc, memory_order_release);
#endif
#ifdef SC3_TWO_STAGE
                } else if (j.job_kind == 57u) {
                    int trc = sc3_ts_share(c, pw->ring, pw->idx);
                    if (trc != 0) atomic_store_explicit(&c->pool_bad, trc, memory_order_release);
#endif
#ifdef SC3_DFLASH2
                } else if (j.job_kind == 55u) {
                    int drc = sc3_df2_share(c, pw->ring, pw->idx);
                    if (drc != 0) atomic_store_explicit(&c->pool_bad, drc, memory_order_release);
#endif
#ifdef SC3_TWO_TOK
#ifdef SC3_PP_BATCH
                } else if ((j.job_kind >= 31u && j.job_kind <= 36u) || (j.job_kind >= SC3_PP_KIND0 && j.job_kind <= 53u) || j.job_kind == 56u SC3_STEPS_POOL(j.job_kind)) {
#else
                } else if (j.job_kind >= 31u && j.job_kind <= 36u) {
#endif
                    int trc = sc3_tok_share(c, j.job_kind, pw->ring, pw->idx);
                    if (trc != 0) atomic_store_explicit(&c->pool_bad, trc, memory_order_release);
#endif
#if defined(SC3_QWEN4_FA)
                } else if (j.job_kind == 21u) {
                    sc3_fa_qk_norm_rope_worker(c->fa_qgate, c->fa_k_in, c->fa_q_norm, c->fa_k_norm,
                                               c->fa_cos, c->fa_sin, c->fa_eps, c->fa_q_out, c->fa_k_out,
                                               pw->idx, c->nth);
#ifdef SC3_QWEN4_FA_OPT
                    if (pw->idx < 2u) sc3_fa_kv_append(c->fa_k_out, c->fa_v_in, c->fa_k_dst, c->fa_v_dst, c->fa_pos, c->fa_seq_max, pw->idx, c->fa_kv);
#endif
                } else if (j.job_kind == 22u) {
                    int frc = SC3_FA_DECODE(c->fa_q_normed, c->fa_qgate, c->fa_k_cache, c->fa_v_cache,
                                                         c->fa_n_vis, c->fa_seq_max, c->fa_scale,
                                                         c->fa_pregate, c->fa_gated, pw->idx, c->nth);
                    if (frc != 0) atomic_store_explicit(&c->pool_bad, frc, memory_order_release);
#endif
#if defined(SC3_QWEN4_QSA_HVX)
                } else if (j.job_kind == 23u) {
#ifdef SC3_QWEN4_QSA_OPT
                    int prc = sc3_qsa_opt_proj_worker(&c->qsa_job, pw->ring, pw->idx, c->nth);
                    if (prc != 0) atomic_store_explicit(&c->pool_bad, prc, memory_order_release);
#else
                    sc3_qsa_hvx_proj_worker(&c->qsa_job, pw->idx, c->nth);
#endif
                } else if (j.job_kind == 24u) {
#ifdef SC3_QWEN4_QSA_BLOCKS
                    int src = sc3_qsa_blk_score_worker(&c->qsa_job, pw->ring, pw->idx, c->nth);
#else
                    int src = sc3_qsa_hvx_score_worker(&c->qsa_job, pw->idx, c->nth);
#endif
                    if (src != 0) atomic_store_explicit(&c->pool_bad, src, memory_order_release);
#endif
#if defined(SC3_QWEN4_MOE_POOL)
                } else if (j.job_kind == 25u) {
#ifdef SC3_MOE_ANY
                    int mrc = sc3_moe_share(c, pw->ring, pw->idx);
#elif defined(SC3_QWEN4_MOE_OPT)
                    int mrc = c->moep_job.phase == SC3_MOEP_ALL ? sc3_moeo_run(&c->moeo, pw->ring, pw->idx) : sc3_moep_worker(&c->moep_job, pw->ring, pw->idx);
#else
                    int mrc = sc3_moep_worker(&c->moep_job, pw->ring, pw->idx);
#endif
                    if (mrc != 0) atomic_store_explicit(&c->pool_bad, mrc, memory_order_release);
#endif
                } else
#endif
                {
                    sc3_p3_run_gemv_work(c, &j, pw->ring, pw->idx);
                }
            }
#ifdef SC3_QK_PROF
            pw->ring->pf_busy += sc3_pf_cycles() - pf0;
#endif
            atomic_fetch_add_explicit(&c->pool_done, 1, memory_order_acq_rel);
        }
        if (hvx_locked) {
#ifdef SC3_TWINS
            (void)sc3_share_hvx(0);
#else
            (void)qurt_hvx_unlock();
#endif
#ifdef SC3_M5_PREFILL
            atomic_fetch_sub_explicit(&c->pool_hvx_locked, 1u, memory_order_acq_rel);
#endif
        }
    }
#else
    for (;;) {
        if (atomic_load_explicit(&c->pool_abort, memory_order_acquire)) break;
        if (atomic_load_explicit(&c->pool_active, memory_order_acquire) == 0u) {
            (void)qurt_sem_down_timed(&c->pool_go[pw->idx], 10000);
            continue;
        }
        uint32_t gen = atomic_load_explicit(&c->pool_gen, memory_order_acquire);
        if (gen == my_gen) continue;
        my_gen = gen;
        const struct sc3_p3_job j = c->p3_job;
        int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (lrc != 0) {
            atomic_store_explicit(&c->pool_bad, -40, memory_order_release);
        } else {
            sc3_p3_run_gemv_work(c, &j, pw->ring, pw->idx);
            (void)qurt_hvx_unlock();
        }
        atomic_fetch_add_explicit(&c->pool_done, 1, memory_order_acq_rel);
    }
#endif
    atomic_fetch_add_explicit(&c->pool_exited, 1, memory_order_acq_rel);
}
static void sc3_p3_pool_stop(struct sc3_ctx *c) {
    atomic_store_explicit(&c->pool_abort, 1, memory_order_release);
    atomic_store_explicit(&c->pool_active, 0, memory_order_release);
    if (c->pool_sems_init) {
        for (uint32_t i = 0; i < c->pool_created; i++)
            (void)qurt_sem_up(&c->pool_go[i]);
    }
    for (uint32_t i = 0; i < c->pool_created; i++) {
#ifdef SC3_TWINS
        if (SC3_TWIN_OFF(c->pool_workers[i])) continue;
#endif
        int status = 0;
        (void)qurt_thread_join(c->pool_tids[i], &status);
    }
#ifdef SC3_TWIN_SESSION
    sc3_twin_session_stop(c);
#endif
    c->pool_joined = c->pool_created;
    for (uint32_t i = 0; i < SC3_P3_NWORKERS; i++) {
        if (c->pool_workers[i].ringmem) { free(c->pool_workers[i].ringmem); c->pool_workers[i].ringmem = NULL; }
#ifdef SC3_TWINS
        if (SC3_TWIN_OFF(c->pool_workers[i])) { c->pool_workers[i].twin = 0u; c->pool_workers[i].stk = NULL; }
#endif
        if (c->pool_workers[i].stk) { free(c->pool_workers[i].stk); c->pool_workers[i].stk = NULL; }
    }
    if (c->pool_sems_init) {
        for (uint32_t i = 0; i < SC3_P3_NWORKERS; i++)
            qurt_sem_destroy(&c->pool_go[i]);
        c->pool_sems_init = 0;
    }
#ifdef SC3_TWINS
    g_share_now = 0u; /* the next session chooses for itself */
#endif
}
static int sc3_p3_pool_init(struct sc3_ctx *c) {
    atomic_store_explicit(&c->pool_abort, 0, memory_order_release);
    atomic_store_explicit(&c->pool_active, 0, memory_order_release);
    atomic_store_explicit(&c->pool_gen, 0, memory_order_release);
    atomic_store_explicit(&c->pool_exited, 0, memory_order_release);
    c->pool_created = 0;
    c->pool_joined = 0;
    for (uint32_t i = 0; i < SC3_P3_NWORKERS; i++)
        qurt_sem_init_val(&c->pool_go[i], 0);
    c->pool_sems_init = 1;
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
#ifdef SC3_TWINS
    /* pairs from the middle: shares 0 and 1 also append keys and values, 6 works out a gate, 7 is the session's thread */
    static const uint8_t with[3][2] = { { 2u, 4u }, { 3u, 5u }, { 1u, 6u } }; if (!g_share_now) { g_share_now = sc3_share_threads(c, 0); g_share_prio = prio; } const uint32_t threads = g_share_now; prio = g_share_prio; g_twins = 0u; /* made anew by the thread that answers requests: with the priority of the first ones */
#ifdef SC3_TWIN_SESSION
    if (threads < 4u) { sc3_p3_pool_stop(c); return -3; }
    const uint32_t pairs = threads == 4u ? 3u : 8u - threads, with_session = threads == 4u; /* four: share 0 on the session's thread, too (sc3_twin.inc) */
#else
    if (threads < 5u) { sc3_p3_pool_stop(c); return -3; }
    const uint32_t pairs = 8u - threads;
#endif
    for (uint32_t i = 0; i < SC3_P3_NWORKERS; i++) c->pool_workers[i].twin = 0u;
    for (uint32_t i = 0; i < pairs; i++) { c->pool_workers[with[i][0]].twin = 1u; c->pool_workers[with[i][1]].twin = 2u; }
#ifdef SC3_TWIN_SESSION
    if (with_session) c->pool_workers[0].twin = 3u;
#endif
#if defined(SC3_QWEN4_MOE_STREAM) && defined(SC3_QWEN4_AHEAD)
    { /* the experts of single tokens by work instead of by equal shares; bit 24 beside the power mode: as before, for comparisons */
        uint8_t on[SC3_P3_NWORKERS + 1u]; uint32_t t = 0; for (uint32_t i = 0; i <= SC3_P3_NWORKERS; i++) if (i == SC3_P3_NWORKERS || !SC3_TWIN_OFF(c->pool_workers[i])) on[i] = (uint8_t)t++;
        for (uint32_t i = 0; i < pairs; i++) on[with[i][1]] = on[with[i][0]];
#ifdef SC3_TWIN_SESSION
        if (with_session) on[0] = on[SC3_P3_NWORKERS];
#endif
        (void)sc3_moeo_by_work(threads < 8u && !(c->hdr && c->hdr->power_mode >> 24 & 1u) ? on : NULL);
        sc3_gdn_by_work(threads < 8u && !(c->hdr && c->hdr->power_mode >> 27 & 1u) ? on : NULL, threads);
        sc3_qk_by_work(threads < 8u ? on : NULL); /* GDN and attention: bits 25 and 26 for equal shares */
#ifdef SC3_PP_SMALL
        sc3_moef_by_work(threads < 8u && !(c->hdr && c->hdr->power_mode >> 28 & 1u) ? on : NULL); /* the experts of a check; bit 28: eight equal shares, for comparisons */
#endif
    }
#endif
#endif
    for (uint32_t i = 0; i < SC3_P3_NWORKERS; i++) {
        struct sc3_p3_worker *pw = &c->pool_workers[i];
        pw->c = c; pw->idx = i;
#ifdef SC3_TWINS
        if (pw->twin != 2u)
#endif
        pw->ringmem = memalign(128, gg_ring_sizeof(256));
#ifdef SC3_TWINS
        uint32_t stack = SC3_P3_STK_BYTES; void (*entry)(void *) = sc3_p3_worker_fn; void *with_ = pw;
        if (pw->twin == 2u) { if (!pw->ringmem) { sc3_p3_pool_stop(c); return -1; } c->pool_created++; continue; } /* its thread is there; its queue was made with it */
#ifdef SC3_TWIN_SESSION
        if (pw->twin == 3u) { if (!pw->ringmem) { sc3_p3_pool_stop(c); return -1; } pw->ring = gg_ring_init(pw->ringmem, 256); pw->ring->at = &c->ring->tail; c->pool_created++; continue; } /* the session's thread, made below */
#endif
        if (pw->twin == 1u) { stack = SC3_TWIN_BLOCK; pw->stk = (uint8_t *)memalign(SC3_TWIN_BLOCK, SC3_TWIN_BLOCK); } else
#else
        const uint32_t stack = SC3_P3_STK_BYTES;
#endif
        pw->stk = (uint8_t *)memalign(128, SC3_P3_STK_BYTES);
        if (!pw->ringmem || !pw->stk) { sc3_p3_pool_stop(c); return -1; }
        pw->ring = gg_ring_init(pw->ringmem, 256);
#ifdef SC3_TWINS
        if (pw->twin == 1u) { struct sc3_twin *t = g_twin + g_twins; struct sc3_p3_worker *o = &c->pool_workers[with[g_twins][1]]; o->c = c; o->idx = with[g_twins][1]; o->twin = 2u;
            o->ringmem = memalign(128, gg_ring_sizeof(256)); if (!o->ringmem) { sc3_p3_pool_stop(c); return -1; }
            o->ring = gg_ring_init(o->ringmem, 256); o->ring->at = &pw->ring->tail; *t = (struct sc3_twin){ .block = (uintptr_t)pw->stk, .w = { pw, o } }; g_twins++; entry = sc3_twin_thread; with_ = t; }
#endif
        qurt_thread_attr_t ta;
        char nm[16];
        qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, pw->stk);
        qurt_thread_attr_set_stack_size(&ta, stack);
        qurt_thread_attr_set_priority(&ta, (unsigned short)prio);
        snprintf(nm, sizeof(nm), "sc3-p3-%u", (unsigned)i);
        qurt_thread_attr_set_name(&ta, nm);
        qurt_thread_attr_set_detachstate(&ta, QURT_THREAD_ATTR_CREATE_JOINABLE);
#ifdef SC3_TWINS
        int rc = qurt_thread_create(&c->pool_tids[i], &ta, entry, with_);
#else
        int rc = qurt_thread_create(&c->pool_tids[i], &ta, sc3_p3_worker_fn, pw);
#endif
        if (rc != 0) { sc3_p3_pool_stop(c); return -2; }
        c->pool_created++;
    }
#ifdef SC3_TWIN_SESSION
    if (with_session) return sc3_twin_session_start(c, prio);
#endif
    return 0;
}
#endif

/* ================= sess_gemv (the shared helper) =================
 * bench: ws_actprep_mode732(cls(desc.mode)) -> DMA strips (nth=8)
 * -> 628 in-body mode2 | 731/670 probe post-epilogue -> cleans.
 * act_f32/resid/out are S-arena pointers (validated). resid rules:
 * 628 in-body (per-strip rows of resid; handler passes the zero
 * page), 731 post-epilogue operand, 670 ignored.
 * Returns 0 ok (*asc_bits_out set) or a negative internal code:
 * -51 combo, -77 bounds, -42 vtcm need, -38 prep, -40 kernel tbad,
 * -41 DMA fail. */
#if defined(SC3_QWEN4_QUASAR) || defined(SC3_ALL_FORMATS)
/* Pooled multiply for the loader's formats, and for BF16/F32 matrices inside a
 * block. Outputs are true values, written through the cache: no epilogue, no
 * output DMA. Same error codes as sess_gemv, plus -55 for Inf/NaN inputs. */
#ifdef SC3_ALL_FORMATS
/* add: NULL, or [R] added to the result. flush: write the result back to memory, for the host. */
static int sess_gemv_qk_add(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, const float *add, float *out, int reuse_act, int flush, struct sc3_qk_top *top) {
    const uint64_t R32 = ((uint64_t)d->R + 31u) & ~31ull, ext = R32 / 32u * (d->K / 32u) * sc3_qk_tile_bytes(d->mode);
    const struct sc3_qk_map map = (d->K == 0u || d->K % 256u) ? (struct sc3_qk_map){ 0, 0, 0 } : sc3_qk_map_of(d->mode, d->K);
    if (map.need == 0u || d->R == 0u) return -51;
#ifdef SC3_FMT_DESC
    const float *mul = SC3_QK_ROW_SCALED(d->mode) ? (const float *)(uintptr_t)(SC3_W_PTR64(c, d) + ext) : NULL; /* init checked that it lies in the arena */
#endif
#else
static int sess_gemv_qk(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, float *out, int reuse_act, struct sc3_qk_top *top) {
    const uint64_t ext = (uint64_t)d->R / 32u * (d->K / 32u) * sc3_qk_tile_bytes(d->mode);
#endif
    const uint8_t *Sva = c->s_base;
#ifndef SC3_ALL_FORMATS
    if (d->K == 0u || d->K % 512u || d->K > SC3_QK_KMAX || d->R == 0u || d->R % 256u) return -51;
#endif
    if (c->nth != SC3_QK_NT || c->pool_created != SC3_P3_NWORKERS || SC3_P3_NWORKERS + 1u != SC3_QK_NT) return -38;
#ifdef SC3_ALL_FORMATS
    if (c->vtcm_size < map.need) return -42;
#else
    if ((uint64_t)c->vtcm_size < SC3_QK_VTCM) return -42;
#endif
#ifdef SC3_MULTI_ARENA
    if (d->arena_id >= SC3_N_W(c) || (uint64_t)d->blob_off > c->arena_size[d->arena_id] || ext > c->arena_size[d->arena_id] - (uint64_t)d->blob_off) return -77;
#else
    if ((uint64_t)d->blob_off > c->w_size || ext > c->w_size - (uint64_t)d->blob_off) return -77;
#endif
    if (!SC3_S_OK(c, Sva, x) || !SC3_S_OK(c, Sva, out)) return -77;
#ifdef SC3_ALL_FORMATS
    if (add && (!SC3_S_OK(c, Sva, add) || (SC3_S_OFF(c, Sva, add) & 127ull) || R32 * 4ull > c->s_size - SC3_S_OFF(c, Sva, add))) return -77;
    if (R32 * 4ull > c->s_size - SC3_S_OFF(c, Sva, out)) return -77;
#endif
    const uint64_t xo = SC3_S_OFF(c, Sva, x), oo = SC3_S_OFF(c, Sva, out);
    if (((xo | oo) & 127ull) || xo > c->s_size || (uint64_t)d->K * 4ull > c->s_size - xo || oo > c->s_size || (uint64_t)d->R * 4ull > c->s_size - oo) return -77;
    /* the caller promises the same x; the mode and K decide whether its staged form is still there */
    const uint32_t reuse = reuse_act && c->last_act_mode == d->mode && c->last_act_K == d->K && c->last_act_off_v == SC3_QK_JOB_ACT;
    c->last_act_mode = 0u;
    c->qk_job = (struct sc3_qk_job){ .vtcm = c->vtcm_base, .w = SC3_W_PTR64(c, d), .x = x, .out = out, .mode = d->mode, .R = d->R, .K = d->K, .reuse = reuse, .top = top };
#ifdef SC3_ALL_FORMATS
    c->qk_job.add = add;
#ifdef SC3_FMT_DESC
    c->qk_job.mul = mul;
#endif
    c->qk_flush = (uint32_t)flush; SC3_STEPS_HEAD_JOB
#endif
    atomic_store_explicit(&c->qk_ready, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->qk_err, 0, memory_order_relaxed);
    c->p3_job.job_kind = 30u;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    int rc = -38;
    if (sc3_main_hvx_enter(c) == 0) {
        rc = sc3_qk_share(c, c->ring, SC3_P3_NWORKERS);
        sc3_main_hvx_exit(c);
    }
    const uint64_t wt0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c))
        if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -38;
    const int bad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    if (bad) rc = bad;
    if (rc == 0) { c->last_act_mode = d->mode; c->last_act_K = d->K; c->last_act_off_v = SC3_QK_JOB_ACT; }
    return rc;
}
#ifdef SC3_ALL_FORMATS
static int sess_gemv_qk(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, float *out, int reuse_act, struct sc3_qk_top *top) { return sess_gemv_qk_add(c, d, x, NULL, out, reuse_act, 0, top); }
#endif
#endif
static int sess_gemv(struct sc3_ctx *c, uint32_t desc_idx,
                     const float *act_f32, const float *resid, float *out,
                     uint32_t *asc_bits_out, int is_standalone, int reuse_act) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_desc *d = &hdr->desc[desc_idx];
#if defined(SC3_QWEN4_QUASAR) || defined(SC3_ALL_FORMATS)
    if (SC3_QK_MODE(d->mode) || (!is_standalone && sc3_qk_tile_bytes(d->mode) != 0u)) { *asc_bits_out = 0u; 
#ifdef SC3_UNIVERSAL
        /* one library for both: the header says which model this session runs */
        if (hdr->version != SC3_VERSION) return sess_gemv_qk(c, d, act_f32, out, reuse_act, NULL);
#endif
#if defined(SC3_ALL_FORMATS) && (!defined(SC3_QWEN4_QUASAR) || defined(SC3_UNIVERSAL))
        /* Qwen3: the residual is part of the multiply, and the host reads the scores (and any single test multiply) */
        return sess_gemv_qk_add(c, d, act_f32, resid, out, reuse_act, is_standalone || desc_idx == SC3_DESC_HEAD_IDX, NULL); }
#else
        return sess_gemv_qk(c, d, act_f32, out, reuse_act, NULL); }
#endif
#endif
    const uint32_t mode = d->mode, R = d->R, K = d->K;
    const uint32_t nth = c->nth;
    const uint64_t rows_per = R / nth;
    const uint64_t ntiles = (rows_per + 31ull) / 32ull;
    const uint64_t tb = gemv_kernels_tiled_tile_bytes(mode);
    const uint64_t extent = (uint64_t)nth * ntiles * (K / 32ull) * tb;
#ifdef SC3_ACTB_B
    if (mode != 628 && mode != 731 && mode != 670 && mode != 734 && mode != 735 && mode != 736 && !SC3_PROBE_OK(mode, hdr)) return -51;
#else
    if (mode != 628 && mode != 731 && mode != 670 && !SC3_PROBE_OK(mode, hdr)) return -51;
#endif
    if (K == 0 || (K % 256u) != 0 || (R % nth) != 0) return -51;
#ifdef SC3_MULTI_ARENA
    if (d->arena_id >= SC3_N_W(c) || (uint64_t)d->blob_off > c->arena_size[d->arena_id] || extent > c->arena_size[d->arena_id] - (uint64_t)d->blob_off) return -77;
#else
    if ((uint64_t)d->blob_off > c->w_size || extent > c->w_size - (uint64_t)d->blob_off) return -77;
#endif
    /* S-pointer bounds (offsets via the S base; 128-aligned act) */
    const uint8_t *Sva = c->s_base;
    if (!SC3_S_OK(c, Sva, act_f32)) return -77;
    {
        uint64_t in_off = SC3_S_OFF(c, Sva, act_f32);
        if ((in_off & 127ull) != 0 || in_off > c->s_size || (uint64_t)K * 4ull > c->s_size - in_off) return -77;
    }
    if (!SC3_S_OK(c, Sva, out)) return -77;
    {
        uint64_t out_off = SC3_S_OFF(c, Sva, out);
        if (out_off > c->s_size || (uint64_t)R * 4ull > c->s_size - out_off) return -77;
    }
#ifdef SC3_ACTB_B
    if (mode == 628 || mode == 731 || mode == 734 || mode == 735) {
#else
    if (mode == 628 || mode == 731) {
#endif
        if (!resid) return -51;
        if (!SC3_S_OK(c, Sva, resid)) return -77;
        uint64_t r_off = SC3_S_OFF(c, Sva, resid);
        if (r_off > c->s_size || (uint64_t)R * 4ull > c->s_size - r_off) return -77;
    }
    /* VTCM layout/need (eng_gemv_run formula, kernel-mode sizing) */
    const uint64_t nb = K / 256ull;
    const uint64_t ppb = gemv_kernels_ppb_for(mode);
    const uint64_t wb = gemv_kernels_wbuf_bytes_for(mode, nb, (uint32_t)rows_per, ppb, 0, 0);
    const uint64_t sb = gemv_kernels_sbuf_bytes_for(mode, nb, (uint32_t)rows_per, ppb, 0, 0);
    const uint64_t act_off_v = sc3_align128((uint64_t)nth * (wb + sb));
    const uint64_t act_bytes_v = gemv_kernels_tiled_act_bytes(mode, K);
    const uint64_t scr_base = sc3_align128(act_off_v + act_bytes_v);
    const uint64_t scr_bytes = sc3_align128(1024ull + 4ull * rows_per);
    const uint64_t need = scr_base + (uint64_t)nth * scr_bytes + 4096ull;
    if (need > (uint64_t)c->vtcm_size) return -42;
#ifdef SC3_QWEN4_FA
    if ((hdr->ma_flags & SC3_MA_FLAG_FA) && need > c->fa_peak) c->fa_peak = (uint32_t)need;
#endif
    const uint32_t cls = (is_standalone && SC3_PROBE_OK(mode, hdr) && (mode == 701u || mode == 702u)) ? 5u : sc3_cls_of(mode);
    const uint64_t in_off = SC3_S_OFF(c, Sva, act_f32);
    const uint64_t stage_off = hdr->raw_act_off;
#ifdef SC3_ACTB_B
    const uint64_t prep_out_bytes = gemv_kernels_tiled_act_bytes(mode, K);
#else
    const uint64_t prep_out_bytes = (K / 32ull) * (cls == 0 ? 1152ull : 1024ull);
#endif
    const uint64_t stage_extent = sc3_align128(prep_out_bytes) + 8ull;
    if (stage_off > c->s_size || stage_extent > c->s_size - stage_off) return -77;
    /* 1. Act-prep + clean + DMA staged act S -> VTCM act_lo (skippable via shared reuse_act). */
    float ascf = 0.0f;
#ifdef SC3_P3_W2
    int did_reuse = (reuse_act && !is_standalone &&
                     mode == c->last_act_mode && K == c->last_act_K && act_off_v == c->last_act_off_v);
    if (did_reuse) {
        ascf = c->last_ascf;
        *asc_bits_out = c->last_asc_bits;
    } else
#else
    (void)reuse_act;
#endif
    {
        uint64_t o0 = 0, o1 = 0, o2 = 0;
        int32_t prc;
#ifdef SC3_P3_PROF
        uint64_t pt0 = HAP_perf_get_qtimer_count();
#endif
#ifdef SC3_P3_W3
        if (!is_standalone && cls >= 6u && c->pool_created == SC3_P3_NWORKERS) {
            c->p3_job.job_kind = 2u;
            c->p3_job.prep_in = act_f32;
            c->p3_job.prep_vtcm_dst = c->vtcm_base + act_off_v;
            c->p3_job.prep_K = K;
            c->p3_job.prep_cls = cls;
#ifdef SC3_QWEN4_FA
            /* Q6_K mode 736 consumes the same 1152-byte activation tiles
               as class 6. Only FA wo uses an independent scale per tile. */
            if ((hdr->ma_flags & SC3_MA_FLAG_FA) && mode == SC3_MODE_Q6K_ACTB &&
#ifdef SC3_QWEN4_MIXED
                sc3_is_fa_wo(c, desc_idx) && /* GDN ssm_out has the same mode and shape */
#endif
                K == 4096u && R == 2048u)
                c->p3_job.prep_cls = 6u;
#endif
            atomic_store_explicit(&c->pool_done, 0, memory_order_release);
            atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
            (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
            if (sc3_main_hvx_enter(c) == 0) {
                sc3_p3_run_prep_work(&c->p3_job, SC3_P3_NWORKERS);
                sc3_main_hvx_exit(c);
            } else {
                atomic_store_explicit(&c->pool_bad, -38, memory_order_release);
            }
            uint64_t wt0 = HAP_perf_get_qtimer_count();
            while (SC3_POOL_WAITING(c)) {
                if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -38;
            }
            if (atomic_load_explicit(&c->pool_bad, memory_order_acquire) != 0) return -38;
#ifdef SC3_P3_PROF
            uint64_t pt1 = HAP_perf_get_qtimer_count();
            c->prof[0] += (pt1 - pt0);
#endif
            ascf = 0.0f;
            *asc_bits_out = 0u;
        } else
#endif
        {
#ifdef SC3_ACTB_B
            if (cls >= 6u) {
                prc = w2_actprep_b(SC3_S_AP_BASE(c, stage_off), SC3_S_AP_SIZE(c, stage_off),
                                   (uint64_t)cls | (1ull << 8), K,
                                   (in_off - SC3_S_FD_OFF(c, stage_off)) | ((stage_off - SC3_S_FD_OFF(c, stage_off)) << 32), &o0, &o1, &o2);
                if (prc != 6 || (uint32_t)o2 != 0) return -38;
            } else {
                prc = w2_actprep_mode732(SC3_S_AP_BASE(c, stage_off), SC3_S_AP_SIZE(c, stage_off),
                                         (uint64_t)cls | (1ull << 8), K,
                                         (in_off - SC3_S_FD_OFF(c, stage_off)) | ((stage_off - SC3_S_FD_OFF(c, stage_off)) << 32), &o0, &o1, &o2);
                if (prc != 6) return -38;
            }
#else
            prc = w2_actprep_mode732(SC3_S_AP_BASE(c, stage_off), SC3_S_AP_SIZE(c, stage_off),
                                     (uint64_t)cls | (1ull << 8), K,
                                     (in_off - SC3_S_FD_OFF(c, stage_off)) | ((stage_off - SC3_S_FD_OFF(c, stage_off)) << 32), &o0, &o1, &o2);
            if (prc != 6) return -38;
#endif
#ifdef SC3_P3_PROF
            uint64_t pt1 = HAP_perf_get_qtimer_count();
            c->prof[0] += (pt1 - pt0);
#endif
            { uint32_t b = (uint32_t)o2; memcpy(&ascf, &b, 4); }
            *asc_bits_out = (uint32_t)o2;
            /* staged act is DSP-CPU-written in S: clean FULL stage_extent (incl. 8-byte stats word) before DMA reads it */
            qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(SC3_S_AT(Sva, c, stage_off)),
                                 (qurt_size_t)stage_extent,
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#ifdef SC3_P3_PROF
            uint64_t pt2 = HAP_perf_get_qtimer_count();
            c->prof[1] += (pt2 - pt1);
#endif
            /* 2. DMA staged act S -> VTCM act_lo (eng_act_dma form). */
#ifdef SC3_P3_OPT
            dma_ring *r0 = c->ring;
#else
            dma_ring *r0 = gg_ring_init(c->ringmem, 256);
#endif
            if (!gg_push(r0, (dma_addr_t)(uintptr_t)(c->vtcm_base + act_off_v),
                         (dma_addr_t)(uintptr_t)(SC3_S_AT(Sva, c, stage_off)), (size_t)act_bytes_v)
                || gg_pop_timeout(r0, 20000000ull) < 0) return -41;
#ifdef SC3_P3_PROF
            c->prof[2] += (HAP_perf_get_qtimer_count() - pt2);
#endif
        }
#ifdef SC3_P3_W2
        if (!is_standalone) {
            c->last_act_mode = mode;
            c->last_act_K = K;
            c->last_act_off_v = act_off_v;
            c->last_ascf = ascf;
            c->last_asc_bits = (uint32_t)o2;
        }
#endif
    }
    /* 3. Strip loop (4-HVX worker pool when SC3_P3_POOL, else sequential). */
#ifdef SC3_P3_PROF
    uint64_t gp0 = HAP_perf_get_qtimer_count();
#endif
#ifdef SC3_P3_OPT
    /* Drain any dirty lines in out from a prior token before DMA-out writes DDR. */
#if defined(SC3_QWEN4_LEAN_CACHE) && !defined(SC3_QWEN4_QUASAR)
    /* Pooled 650 output is scaled in VTCM and written by DMA only: never dirty.
     * Not so with QUASAR: another layer's qkvz may be written through the cache. */
    if (mode != 650 || is_standalone || c->pool_created != SC3_P3_NWORKERS)
#endif
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, (qurt_size_t)((uint64_t)R * 4ull),
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
#ifdef SC3_P3_PROF
    uint64_t gp1 = HAP_perf_get_qtimer_count();
    c->prof[3] += (gp1 - gp0);
#endif
    int tbad = 0, dma_fail = 0;
#ifdef SC3_P3_POOL
    if (!is_standalone && c->pool_created == SC3_P3_NWORKERS) {
#ifdef SC3_P3_W2_ATTN
        c->p3_job.job_kind = 0u;
#endif
        SC3_JOB_W_ASSIGN(c, d);
        c->p3_job.vtcm_base = c->vtcm_base;
        c->p3_job.act_off_v = act_off_v;
        c->p3_job.wb = wb;
        c->p3_job.scr_base = scr_base;
        c->p3_job.scr_bytes = scr_bytes;
        c->p3_job.rows_per = rows_per;
        c->p3_job.R = R; c->p3_job.K = K; c->p3_job.mode = mode; c->p3_job.nth = nth;
        c->p3_job.resid = resid;
        c->p3_job.out = out;
        c->p3_job.ascf = ascf;
        atomic_store_explicit(&c->pool_next, 0, memory_order_release);
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
#ifdef SC3_P3_W2
        if (sc3_main_hvx_enter(c) == 0) {
            sc3_p3_run_gemv_work(c, &c->p3_job, c->ring, SC3_P3_NWORKERS);
            sc3_main_hvx_exit(c);
        } else {
            atomic_store_explicit(&c->pool_bad, -40, memory_order_release);
        }
#endif
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { tbad = -40; break; }
        }
        int pbad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
        if (pbad == -40) tbad = -40;
        else if (pbad == -41) dma_fail = 1;
    } else
#endif
    {
#ifdef SC3_P3_OPT
        dma_ring *r = c->ring;
#else
        dma_ring *r = gg_ring_init(c->ringmem, 256);
#endif
        struct gemv_params w;
        memset(&w, 0, sizeof(w));
        w.vtcm = c->vtcm_base; SC3_W_DDR_ASSIGN(w, c, d);
        w.R = R; w.K = K; w.mode = mode; w.nth = nth; w.reps = 1; w.cfg = 0;
        if (mode == 628) { w.resid_mode = 2; w.resid_scale = ascf; }
#ifdef SC3_ACTB_B
        else if (mode == 734) { w.resid_mode = 1; }
#endif
        (void)qurt_hvx_lock(QURT_HVX_MODE_128B);
        for (uint32_t t = 0; t < nth; t++) {
#ifdef SC3_P3_W4_DEPTH4
            uint8_t *myW = c->vtcm_base;
            uint8_t *scr = c->vtcm_base + scr_base;
#else
            uint8_t *myW = c->vtcm_base + (uint64_t)t * wb;
            uint8_t *scr = c->vtcm_base + scr_base + (uint64_t)t * scr_bytes;
#endif
            uint8_t *vtmp = scr + 256;
            float *oV = (float *)(scr + 1024);
            w.rows0 = (uint32_t)((uint64_t)t * rows_per);
            w.rows1 = (uint32_t)(((uint64_t)t + 1ull) * rows_per);
            w.tidx = t; w.bad = 0;
            if (mode == 628
#ifdef SC3_ACTB_B
                || mode == 734
#endif
               ) w.resid = resid + (uint64_t)t * rows_per;
            int tb = gemv_kernels_run_tiled(&w, r, myW, c->vtcm_base + act_off_v, oV, vtmp,
                                            (uint32_t)rows_per);
            if (tb != 0 || w.bad) { tbad = tb ? tb : (int)w.bad; break; }
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(out + (uint64_t)t * rows_per),
                         (dma_addr_t)(uintptr_t)oV, (size_t)(rows_per * 4ull))
                || gg_pop_timeout(r, 20000000ull) < 0) { dma_fail = 1; break; }
        }
        (void)qurt_hvx_unlock();
    }
    if (tbad) return -40;
    if (dma_fail) return -41;
#ifdef SC3_P3_PROF
    uint64_t gp2 = HAP_perf_get_qtimer_count();
    c->prof[4] += (gp2 - gp1);
    if (desc_idx == SC3_DESC_HEAD_IDX) c->prof[14] += (gp2 - gp1);
    else c->prof[15] += (gp2 - gp1);
#endif
#ifdef SC3_P3_OPT
    /* Discard any speculatively fetched lines in out so CPU sees DMA-written DDR. */
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, (qurt_size_t)((uint64_t)R * 4ull),
                         QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#endif
#ifdef SC3_P3_PROF
    uint64_t gp3 = HAP_perf_get_qtimer_count();
    c->prof[5] += (gp3 - gp2);
#endif
    /* 4. Probe post-epilogue (731/670 only; 628 already fused).
     *    Labelled probe code -- NOT a kernel feature. */
    if (mode == 731) {
        for (uint32_t i = 0; i < R; i++) {
            volatile float prod = ascf * out[i];
            out[i] = resid[i] + prod;
        }
    } else if (mode == 670
#ifdef SC3_QWEN4_GDN
               || mode == 650
#endif
              ) {
#ifdef SC3_QWEN4_GDN_OPT
        /* pooled 650: every worker already scaled its share */
        if (mode != 650 || is_standalone || c->pool_created != SC3_P3_NWORKERS)
#endif
        for (uint32_t i = 0; i < R; i++) {
            volatile float prod = ascf * out[i];
            out[i] = prod;
        }
    }
#ifdef SC3_ACTB_B
    else if (mode == 735) {
        for (uint32_t i = 0; i < R; i++) {
            out[i] = resid[i] + out[i];
        }
    }
    /* mode 736: already true float32 units, no post-epilogue */
#endif
#ifdef SC3_P3_PROF
    c->prof[6] += (HAP_perf_get_qtimer_count() - gp3);
#endif
    /* 5. Clean out + FULL stage_extent (incl. 8-byte stats word) before the response. */
#ifdef SC3_P3_OPT
    if (is_standalone) {
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, (qurt_size_t)((uint64_t)R * 4ull),
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(SC3_S_AT(Sva, c, stage_off)),
                             (qurt_size_t)stage_extent,
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
#else
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, (qurt_size_t)((uint64_t)R * 4ull),
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(SC3_S_AT(Sva, c, stage_off)),
                         (qurt_size_t)stage_extent,
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
    return 0;
}


/* ================= S2 compute_token (mode-1 graph) =================
 * Materialised-norm graph only: elem_rmsnorm writes the xn planes and
 * sess_gemv prepares from them. Sectional HVX locks (rc checked,
 * unlock only after a successful lock) wrap elem/KV/attention work
 * and are never held across a sess_gemv call, whose prep and strip
 * loop lock internally. Error returns are negative internal codes;
 * the packet handler maps a compute failure to GEMV_BAD with the
 * negated code in aux and latches fault_terminal. */
static inline uint16_t sc3_f32_to_bf16_rne(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
typedef HVX_Vector sc3_vvec1 __attribute__((aligned(1), may_alias));
static inline HVX_Vector sc3_vload(const void *p) { return *(const sc3_vvec1 *)p; }
static inline void sc3_vstore(void *p, HVX_Vector v) { *(sc3_vvec1 *)p = v; }
static void sc3_load_bf16_row_p(const uint8_t *p, HVX_Vector out[4]) {
    HVX_Vector hi16 = Q6_V_vsplat_R(0x0000FFFF);
    HVX_Vector w0 = sc3_vload(p), w1 = sc3_vload(p + 128);
    out[0] = Q6_Vw_vasl_VwR(Q6_V_vand_VV(w0, hi16), 16);
    out[2] = Q6_V_vand_VV(w0, Q6_V_vsplat_R((int32_t)0xFFFF0000));
    out[1] = Q6_Vw_vasl_VwR(Q6_V_vand_VV(w1, hi16), 16);
    out[3] = Q6_V_vand_VV(w1, Q6_V_vsplat_R((int32_t)0xFFFF0000));
}
static inline HVX_Vector sc3_vtree_sum(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 4));
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, (HVX_Vector)Q6_V_vror_VR(v, 64));
    return v;
}
static float sc3_vhsum_tree(HVX_Vector v) {
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = sc3_vtree_sum(v);
    return tmp[0];
}
#if defined(SC3_M6_KV_Q8) || defined(SC3_P3_PF_SWIGLU_HVX) || defined(SC3_P3_PF_RMSNORM_POOL)
static inline HVX_Vector sc3_hvx_f32_to_f16(HVX_Vector v0, HVX_Vector v1) {
#if __HVX_ARCH__ >= 81
    HVX_Vector q0 = Q6_Vqf32_equals_Vsf(v0);
    HVX_Vector q1 = Q6_Vqf32_equals_Vsf(v1);
#else
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, Q6_V_vzero());
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, Q6_V_vzero());
#endif
    return Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
}
#endif
#ifdef SC3_M6_KV_Q8
static void sc3_q8_quant_1scale_hvx(const float *x, HVX_Vector *out_i8, float *d_out) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one = Q6_V_vsplat_R(1);
    const HVX_Vector negone = Q6_V_vsplat_R(-1);
    const HVX_Vector halfv = Q6_V_vsplat_R(0x3F000000);
    const HVX_Vector neghalfv = Q6_V_vsplat_R((int32_t)0xBF000000);
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector lim127 = Q6_V_vsplat_R(127);
    const HVX_Vector limn127 = Q6_V_vsplat_R(-127);
    HVX_Vector xv[4];
    HVX_Vector av = zero;
    for (uint32_t c = 0; c < 4u; c++) {
        xv[c] = sc3_vload(x + c * 32u);
        av = Q6_Vw_vmax_VwVw(av, Q6_V_vand_VV(xv[c], absmask));
    }
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 64));
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 32));
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 16));
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 8));
    av = Q6_Vw_vmax_VwVw(av, Q6_V_vror_VR(av, 4));
    uint32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = av;
    uint32_t ab = tmp[0];
    if (ab == 0u) {
        *d_out = 0.0f;
        *out_i8 = zero;
        return;
    }
    float dv = sc3w3_frd32(ab) / 127.0f;
    float id = 1.0f / dv;
    *d_out = dv;
    HVX_Vector idv = Q6_V_vsplat_R((int32_t)sc3w3_fbits(id));
    HVX_Vector qv[4];
    for (uint32_t c = 0; c < 4u; c++) {
        HVX_Vector pv = Q6_Vsf_vmpy_VsfVsf(xv[c], idv);
        HVX_Vector q = sc3w3_rne_hvx(pv, halfv, neghalfv, one, negone, zero);
        q = Q6_Vw_vmin_VwVw(q, lim127);
        qv[c] = Q6_Vw_vmax_VwVw(q, limn127);
    }
    HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(qv[1], qv[0]);
    HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(qv[3], qv[2]);
    *out_i8 = Q6_Vb_vpack_VhVh_sat(h23, h01);
}
static void sc3_q8_quant_row_hvx(const float *x, HVX_Vector *out_i8, float d_out[4]) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one = Q6_V_vsplat_R(1);
    const HVX_Vector negone = Q6_V_vsplat_R(-1);
    const HVX_Vector halfv = Q6_V_vsplat_R(0x3F000000);
    const HVX_Vector neghalfv = Q6_V_vsplat_R((int32_t)0xBF000000);
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector lim127 = Q6_V_vsplat_R(127);
    const HVX_Vector limn127 = Q6_V_vsplat_R(-127);
    HVX_Vector qv[4];
    for (uint32_t c = 0; c < 4u; c++) {
        HVX_Vector xv = sc3_vload(x + c * 32u);
        uint32_t ab = sc3w3_amax_bits32_hvx(xv, absmask);
        if (ab == 0u) {
            d_out[c] = 0.0f;
            qv[c] = zero;
            continue;
        }
        float amax = sc3w3_frd32(ab);
        float dpre = amax / 127.0f;
        float id = 1.0f / dpre;
        d_out[c] = dpre;
        HVX_Vector pv = Q6_Vsf_vmpy_VsfVsf(xv, Q6_V_vsplat_R((int32_t)sc3w3_fbits(id)));
        HVX_Vector q = sc3w3_rne_hvx(pv, halfv, neghalfv, one, negone, zero);
        q = Q6_Vw_vmin_VwVw(q, lim127);
        q = Q6_Vw_vmax_VwVw(q, limn127);
        qv[c] = q;
    }
    HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(qv[1], qv[0]);
    HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(qv[3], qv[2]);
    *out_i8 = Q6_Vb_vpack_VhVh_sat(h23, h01);
}
static int sc3_q8_push_sb(struct sc3_ctx *c, const struct sc3_kv_block *tab,
                          uint32_t layer, uint32_t kv, uint32_t pos,
                          uint32_t sb_blk0, uint32_t nblk,
                          dma_ring *r, uint8_t *kdst, uint8_t *vdst,
                          uint32_t *nb_out, uint32_t *cnt_tot_out) {
    uint32_t nb = nblk - sb_blk0;
    if (nb > 4u) nb = 4u;
    uint32_t base_idx = (layer * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD + sb_blk0;
    const struct sc3_kv_block *b0 = &tab[base_idx];
    uint32_t cnt_tot = 0u;
    for (uint32_t j = 0; j < nb; j++) {
        const struct sc3_kv_block *bj = &tab[base_idx + j];
        if (bj->type_k != SC3_KV_Q8_0 || bj->type_v != SC3_KV_Q8_0) return -65;
        if (bj->k_plane_off != b0->k_plane_off + j * SC3_KV_BLOCK_BYTES) return -65;
        if (bj->v_plane_off != b0->v_plane_off + j * SC3_KV_BLOCK_BYTES) return -65;
        uint32_t lo = (sb_blk0 + j) * SC3_KV_BLOCK_TOKENS;
        uint32_t cnt = pos + 1u - lo;
        if (cnt > SC3_KV_BLOCK_TOKENS) cnt = SC3_KV_BLOCK_TOKENS;
        for (uint32_t t = 0; t < cnt; t++)
            if (!(bj->bitmap & (1u << t))) return -65;
        cnt_tot += cnt;
    }
    size_t nbytes = (size_t)nb * SC3_KV_BLOCK_BYTES;
    if (!gg_push(r, (dma_addr_t)(uintptr_t)kdst,
                 (dma_addr_t)(uintptr_t)(SC3_S_PTR(c, b0->k_plane_off)), nbytes)) return -62;
    if (!gg_push(r, (dma_addr_t)(uintptr_t)vdst,
                 (dma_addr_t)(uintptr_t)(SC3_S_PTR(c, b0->v_plane_off)), nbytes)) return -63;
    *nb_out = nb;
    *cnt_tot_out = cnt_tot;
    return 0;
}
#endif
static int sc3_kv_append_impl(struct sc3_ctx *c, uint32_t layer, uint32_t kv,
                              uint32_t pos, const float *kvec, const float *vvec,
                              int update_tab) {
    const struct sc3_header *hdr = c->hdr;
    struct sc3_kv_block *tab = (struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
    const uint32_t blk = pos / SC3_KV_BLOCK_TOKENS;
    const uint32_t idx = (layer * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD + blk;
    if (idx >= hdr->kv_blocks) return -70;
    struct sc3_kv_block *b = &tab[idx];
    if (b->layer != layer || b->kv_head != kv || b->pos_lo != blk * SC3_KV_BLOCK_TOKENS)
        return -70;
#ifdef SC3_M6_KV_Q8
    if (b->type_k != SC3_KV_Q8_0 || b->type_v != SC3_KV_Q8_0)
        return -70;
    uint32_t t = pos - b->pos_lo;
    HVX_Vector k_i8, v_i8;
    float dk = 0.0f, dv = 0.0f;
    sc3_q8_quant_1scale_hvx(SC3_KEQ_K(kvec, layer, kv), &k_i8, &dk);
    uint8_t *kdst = SC3_S_PTR(c, b->k_plane_off + t * SC3_HEAD_DIM);
    float *kddst = (float *)(SC3_S_PTR(c, b->k_plane_off + SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM + t * 16u));
    sc3_vstore(kdst, k_i8);
    kddst[0] = dk; kddst[1] = dk; kddst[2] = dk; kddst[3] = dk;
    qurt_mem_cache_clean((qurt_addr_t)kdst, 128, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)kddst & ~(uintptr_t)127), 128,
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    sc3_q8_quant_1scale_hvx(vvec, &v_i8, &dv);
    uint8_t *vdst = SC3_S_PTR(c, b->v_plane_off + t * SC3_HEAD_DIM);
    float *vddst = (float *)(SC3_S_PTR(c, b->v_plane_off + SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM + t * 16u));
    sc3_vstore(vdst, v_i8);
    vddst[0] = dv; vddst[1] = dv; vddst[2] = dv; vddst[3] = dv;
    qurt_mem_cache_clean((qurt_addr_t)vdst, 128, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)vddst & ~(uintptr_t)127), 128,
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    if (update_tab) {
        b->bitmap |= (1u << t);
        qurt_mem_cache_clean((qurt_addr_t)b, sizeof(*b), QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
    return 0;
#else
    if (b->type_k != SC3_KV_BF16 || b->type_v != SC3_KV_BF16)
        return -70;
    uint16_t tmp[SC3_HEAD_DIM] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < SC3_HEAD_DIM; i++) tmp[i] = sc3_f32_to_bf16_rne(kvec[i]);
    uint8_t *kdst = SC3_S_PTR(c, b->k_plane_off + (pos - b->pos_lo) * (SC3_HEAD_DIM * 2u));
    sc3_vstore(kdst, sc3_vload(tmp));
    sc3_vstore(kdst + 128, sc3_vload(tmp + 64));
    qurt_mem_cache_clean((qurt_addr_t)kdst, 256, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    for (uint32_t i = 0; i < SC3_HEAD_DIM; i++) tmp[i] = sc3_f32_to_bf16_rne(vvec[i]);
    uint8_t *vdst = SC3_S_PTR(c, b->v_plane_off + (pos - b->pos_lo) * (SC3_HEAD_DIM * 2u));
    sc3_vstore(vdst, sc3_vload(tmp));
    sc3_vstore(vdst + 128, sc3_vload(tmp + 64));
    qurt_mem_cache_clean((qurt_addr_t)vdst, 256, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    if (update_tab) {
        b->bitmap |= (1u << (pos - b->pos_lo));
        qurt_mem_cache_clean((qurt_addr_t)b, sizeof(*b), QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
    return 0;
#endif
}
#if defined(SC3_P3_PF_STAGE3_MBATCH)
/* Phase-2 no-clean KV append: verbatim sc3_kv_append_impl body (guards,
 * quantize, stores, scale replication) minus the per-row cache cleans
 * and minus update_tab. Coherence is deferred to the coordinator
 * batched range cleans + bitmap clean after the kind-14 gen barrier
 * (append-all -> clean -> attend, frozen ordering); standalone clean
 * dropping without those cleans remains forbidden. */
static int sc3_kv_append_impl_mb(struct sc3_ctx *c, uint32_t layer, uint32_t kv,
                                 uint32_t pos, const float *kvec, const float *vvec) {
    const struct sc3_header *hdr = c->hdr;
    struct sc3_kv_block *tab = (struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
    const uint32_t blk = pos / SC3_KV_BLOCK_TOKENS;
    const uint32_t idx = (layer * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD + blk;
    if (idx >= hdr->kv_blocks) return -70;
    struct sc3_kv_block *b = &tab[idx];
    if (b->layer != layer || b->kv_head != kv || b->pos_lo != blk * SC3_KV_BLOCK_TOKENS)
        return -70;
#ifdef SC3_M6_KV_Q8
    if (b->type_k != SC3_KV_Q8_0 || b->type_v != SC3_KV_Q8_0)
        return -70;
    uint32_t t = pos - b->pos_lo;
    HVX_Vector k_i8, v_i8;
    float dk = 0.0f, dv = 0.0f;
    sc3_q8_quant_1scale_hvx(SC3_KEQ_K(kvec, layer, kv), &k_i8, &dk);
    uint8_t *kdst = SC3_S_PTR(c, b->k_plane_off + t * SC3_HEAD_DIM);
    float *kddst = (float *)(SC3_S_PTR(c, b->k_plane_off + SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM + t * 16u));
    sc3_vstore(kdst, k_i8);
    kddst[0] = dk; kddst[1] = dk; kddst[2] = dk; kddst[3] = dk;
    sc3_q8_quant_1scale_hvx(vvec, &v_i8, &dv);
    uint8_t *vdst = SC3_S_PTR(c, b->v_plane_off + t * SC3_HEAD_DIM);
    float *vddst = (float *)(SC3_S_PTR(c, b->v_plane_off + SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM + t * 16u));
    sc3_vstore(vdst, v_i8);
    vddst[0] = dv; vddst[1] = dv; vddst[2] = dv; vddst[3] = dv;
    return 0;
#else
    if (b->type_k != SC3_KV_BF16 || b->type_v != SC3_KV_BF16)
        return -70;
    uint16_t tmp[SC3_HEAD_DIM] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < SC3_HEAD_DIM; i++) tmp[i] = sc3_f32_to_bf16_rne(kvec[i]);
    uint8_t *kdst = SC3_S_PTR(c, b->k_plane_off + (pos - b->pos_lo) * (SC3_HEAD_DIM * 2u));
    sc3_vstore(kdst, sc3_vload(tmp));
    sc3_vstore(kdst + 128, sc3_vload(tmp + 64));
    for (uint32_t i = 0; i < SC3_HEAD_DIM; i++) tmp[i] = sc3_f32_to_bf16_rne(vvec[i]);
    uint8_t *vdst = SC3_S_PTR(c, b->v_plane_off + (pos - b->pos_lo) * (SC3_HEAD_DIM * 2u));
    sc3_vstore(vdst, sc3_vload(tmp));
    sc3_vstore(vdst + 128, sc3_vload(tmp + 64));
    return 0;
#endif
}
#endif
static int sc3_kv_append(struct sc3_ctx *c, uint32_t layer, uint32_t kv,
                         uint32_t pos, const float *kvec, const float *vvec) {
    return sc3_kv_append_impl(c, layer, kv, pos, kvec, vvec, 1);
}
static int sc3_attention_kv_head(struct sc3_ctx *c, uint32_t layer, uint32_t pos,
                                 uint32_t kv, const float *q, float *attn_out,
                                 dma_ring *r, uint8_t *scr) {
    const struct sc3_header *hdr = c->hdr;
    const float scale = 0.08838834764831845f;
    const float log2e = 1.4426950408889634f;
    const uint32_t group = SC3_N_HEAD / SC3_N_KV_HEAD;
#ifdef SC3_M6_KV_Q8
    (void)group;
    uint8_t *kbuf[2] = { scr, scr + 9216u };
    uint8_t *vbuf[2] = { scr + 18432u, scr + 27648u };
    struct sc3_kv_block *tab = (struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
    uint32_t hh0 = kv * 2u;
    HVX_Vector q0_i8, q1_i8;
    float qd0 = 0.0f, qd1 = 0.0f;
    sc3_q8_quant_1scale_hvx(SC3_KEQ_Q(q + hh0 * SC3_HEAD_DIM, layer, kv), &q0_i8, &qd0);
    sc3_q8_quant_1scale_hvx(SC3_KEQ_Q(q + (hh0 + 1u) * SC3_HEAD_DIM, layer, kv), &q1_i8, &qd1);
    const float qd0s = qd0 * scale;
    const float qd1s = qd1 * scale;
    HVX_VectorPair a0_p[2], a1_p[2];
    a0_p[0] = Q6_W_vzero();
    a0_p[1] = Q6_W_vzero();
    a1_p[0] = Q6_W_vzero();
    a1_p[1] = Q6_W_vzero();
    float m[2] = { -1.0e30f, -1.0e30f };
    float l[2] = { 0.0f, 0.0f };
    uint32_t nblk = (pos + 1u + SC3_KV_BLOCK_TOKENS - 1u) / SC3_KV_BLOCK_TOKENS;
    uint32_t nsb = (nblk + 3u) / 4u;
    uint32_t nb_b[2] = { 0u, 0u };
    uint32_t cnt_b[2] = { 0u, 0u };
    /* Prime superblock 0 DMA (up to 4 blocks = 64 tokens = 9216 B per K/V) */
    {
        int prc = sc3_q8_push_sb(c, tab, layer, kv, pos, 0u, nblk,
                                 r, kbuf[0], vbuf[0], &nb_b[0], &cnt_b[0]);
        if (prc != 0) return prc;
    }
    for (uint32_t sb = 0; sb < nsb; sb++) {
        uint32_t cur = sb & 1u;
        uint32_t nxt = cur ^ 1u;
        uint32_t nb = nb_b[cur];
        uint32_t cnt_tot = cnt_b[cur];
#ifdef SC3_P3_PROF
        uint64_t _at0 = (kv == 0u) ? HAP_perf_get_qtimer_count() : 0ull;
#endif
        if (gg_pop_timeout(r, 20000000ull) < 0) return -64;
        if (gg_pop_timeout(r, 20000000ull) < 0) return -64;
        if (sb + 1u < nsb) {
            int prc = sc3_q8_push_sb(c, tab, layer, kv, pos, (sb + 1u) * 4u, nblk,
                                     r, kbuf[nxt], vbuf[nxt], &nb_b[nxt], &cnt_b[nxt]);
            if (prc != 0) return prc;
        }
#ifdef SC3_P3_PROF
        if (kv == 0u) c->prof[16] += HAP_perf_get_qtimer_count() - _at0;
#endif
        /* Pass 1: batched Q8_0 Q.K via vrmpy, 100% L1-cached stack (ZERO VTCM scalar loads!) */
        float s_blk[2][64] __attribute__((aligned(128)));
        float m_blk[2] = { -1.0e30f, -1.0e30f };
        int32_t d0_l1[4][32] __attribute__((aligned(128)));
        int32_t d1_l1[4][32] __attribute__((aligned(128)));
        float kd_l1[64] __attribute__((aligned(128)));
        uint32_t tok_idx = 0u;
        for (uint32_t j = 0; j < nb; j++) {
            const uint8_t *kp = kbuf[cur] + j * SC3_KV_BLOCK_BYTES;
            uint32_t rem = cnt_tot - tok_idx;
            uint32_t tlim = (rem > SC3_KV_BLOCK_TOKENS) ? SC3_KV_BLOCK_TOKENS : rem;
#ifdef SC3_P3_PROF
            uint64_t _kt0 = (kv == 0u) ? HAP_perf_get_qtimer_count() : 0ull;
#endif
            *(HVX_Vector *)(kd_l1 + 0u)  = *(const HVX_Vector *)(kp + 2048u);
            *(HVX_Vector *)(kd_l1 + 32u) = *(const HVX_Vector *)(kp + 2176u);
#ifdef SC3_P3_PROF
            if (kv == 0u) c->prof[17] += HAP_perf_get_qtimer_count() - _kt0;
#endif
            for (uint32_t u = 0; u < tlim; u += 4u) {
                uint32_t b_cnt = (tlim - u < 4u) ? (tlim - u) : 4u;
#ifdef SC3_P3_PROF
                uint64_t _ht0 = (kv == 0u) ? HAP_perf_get_qtimer_count() : 0ull;
#endif
                for (uint32_t b = 0; b < b_cnt; b++) {
                    HVX_Vector kv_v = *(const HVX_Vector *)(kp + (u + b) * SC3_HEAD_DIM);
                    HVX_Vector d0 = Q6_Vw_vrmpy_VbVb(q0_i8, kv_v);
                    HVX_Vector d1 = Q6_Vw_vrmpy_VbVb(q1_i8, kv_v);
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 4));
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 8));
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 16));
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 32));
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 64));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 4));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 8));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 16));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 32));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 64));
                    *(HVX_Vector *)d0_l1[b] = d0;
                    *(HVX_Vector *)d1_l1[b] = d1;
                }
#ifdef SC3_P3_PROF
                uint64_t _dt0 = (kv == 0u) ? HAP_perf_get_qtimer_count() : 0ull;
                if (kv == 0u) c->prof[17] += _dt0 - _ht0;
#endif
                for (uint32_t b = 0; b < b_cnt; b++) {
                    float kd = kd_l1[(u + b) * 4u];
                    float s0 = (float)d0_l1[b][0] * (qd0s * kd);
                    float s1 = (float)d1_l1[b][0] * (qd1s * kd);
                    s_blk[0][tok_idx] = s0;
                    s_blk[1][tok_idx] = s1;
                    if (s0 > m_blk[0]) m_blk[0] = s0;
                    if (s1 > m_blk[1]) m_blk[1] = s1;
                    tok_idx++;
                }
#ifdef SC3_P3_PROF
                if (kv == 0u) c->prof[18] += HAP_perf_get_qtimer_count() - _dt0;
#endif
            }
        }
        /* Block-level V-skip for negligible blocks (< exp(-16) ~= 1.1e-7) */
        if (l[0] > 0.0f && (m_blk[0] - m[0]) < -16.0f &&
            l[1] > 0.0f && (m_blk[1] - m[1]) < -16.0f) {
            continue;
        }
#ifdef SC3_P3_PROF
        uint64_t _st0 = (kv == 0u) ? HAP_perf_get_qtimer_count() : 0ull;
#endif
        /* Gather 1-scale vd[0] via HVX copy to L1 stack (ZERO VTCM scalar loads!) */
        float vd_sb[64] __attribute__((aligned(128)));
        float vd_l1[64] __attribute__((aligned(128)));
        {
            uint32_t ti = 0u;
            for (uint32_t j = 0; j < nb; j++) {
                const uint8_t *vp = vbuf[cur] + j * SC3_KV_BLOCK_BYTES;
                *(HVX_Vector *)(vd_l1 + 0u)  = *(const HVX_Vector *)(vp + 2048u);
                *(HVX_Vector *)(vd_l1 + 32u) = *(const HVX_Vector *)(vp + 2176u);
                uint32_t rem = cnt_tot - ti;
                uint32_t tlim = (rem > SC3_KV_BLOCK_TOKENS) ? SC3_KV_BLOCK_TOKENS : rem;
                for (uint32_t u = 0; u < tlim; u++)
                    vd_sb[ti++] = vd_l1[u * 4u];
            }
            while (ti < 64u) vd_sb[ti++] = 0.0f;
        }
        /* Online softmax ONCE per 64-token superblock (vectorized z & hw f32->f16 p*vd*256) */
        uint16_t p_hf[2][64] __attribute__((aligned(128)));
        const HVX_Vector log2ev = elem_splatf(log2e);
        const HVX_Vector vd0v = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(vd_sb + 0u), elem_splatf(256.0f));
        const HVX_Vector vd1v = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(vd_sb + 32u), elem_splatf(256.0f));
        for (uint32_t g = 0; g < 2u; g++) {
            float m_new = (m_blk[g] > m[g]) ? m_blk[g] : m[g];
            if (l[g] > 0.0f && m_new > m[g]) {
                float alpha = elem_exp2_f32((m[g] - m_new) * log2e);
                HVX_Vector av = elem_splatf(alpha);
                if (g == 0u) {
                    a0_p[0] = Q6_W_vcombine_VV(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(a0_p[0]), av),
                                               Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(a0_p[0]), av));
                    a0_p[1] = Q6_W_vcombine_VV(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(a0_p[1]), av),
                                               Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(a0_p[1]), av));
                } else {
                    a1_p[0] = Q6_W_vcombine_VV(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(a1_p[0]), av),
                                               Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(a1_p[0]), av));
                    a1_p[1] = Q6_W_vcombine_VV(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(a1_p[1]), av),
                                               Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(a1_p[1]), av));
                }
                l[g] *= alpha;
            }
            m[g] = m_new;
            HVX_Vector mnv = elem_splatf(m_new);
            for (uint32_t t = cnt_tot; t < 64u; t++) s_blk[g][t] = m_new - 126.0f;
            HVX_Vector z0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(*(const HVX_Vector *)(s_blk[g] + 0u), mnv), log2ev);
            HVX_Vector p0 = elem_exp2_hvx(z0);
            HVX_Vector p1 = Q6_V_vzero();
            if (cnt_tot > 32u) {
                HVX_Vector z1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(*(const HVX_Vector *)(s_blk[g] + 32u), mnv), log2ev);
                p1 = elem_exp2_hvx(z1);
            }
            /* Mask tail lanes cleanly for l_add (vd_sb tail is already 0.0f) */
            float pt[64] __attribute__((aligned(128)));
            *(HVX_Vector *)(pt + 0u) = p0;
            *(HVX_Vector *)(pt + 32u) = p1;
            float l_add = 0.0f;
            for (uint32_t t = 0; t < cnt_tot; t++) l_add += pt[t];
            l[g] += l_add;
            /* Single hardware HVX f32->f16 conversion for all 64 (p * vd * 256) weights! */
            *(HVX_Vector *)(p_hf[g]) = sc3_hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(p0, vd0v),
                                                          Q6_Vsf_vmpy_VsfVsf(p1, vd1v));
        }
#ifdef SC3_P3_PROF
        uint64_t _p2t0 = (kv == 0u) ? HAP_perf_get_qtimer_count() : 0ull;
        if (kv == 0u) c->prof[19] += _p2t0 - _st0;
#endif
        /* Pass 2: ultra-lean P.V (1 Wh_vunpack_Vb + 2 Vhf_equals_Vh + 4 Wsf_vmpyacc_WsfVhfVhf, 0 scalar fp16!) */
        tok_idx = 0u;
        for (uint32_t j = 0; j < nb; j++) {
            const uint8_t *vp = vbuf[cur] + j * SC3_KV_BLOCK_BYTES;
            uint32_t rem = cnt_tot - tok_idx;
            uint32_t tlim = (rem > SC3_KV_BLOCK_TOKENS) ? SC3_KV_BLOCK_TOKENS : rem;
            for (uint32_t u = 0; u < tlim; u++) {
                HVX_VectorPair vp16 = Q6_Wh_vunpack_Vb(*(const HVX_Vector *)(vp + u * SC3_HEAD_DIM));
                HVX_Vector v01_hf = Q6_Vhf_equals_Vh(Q6_V_lo_W(vp16));
                HVX_Vector v23_hf = Q6_Vhf_equals_Vh(Q6_V_hi_W(vp16));
                HVX_Vector p0v = Q6_Vh_vsplat_R((int32_t)(uint32_t)p_hf[0][tok_idx]);
                HVX_Vector p1v = Q6_Vh_vsplat_R((int32_t)(uint32_t)p_hf[1][tok_idx]);
                a0_p[0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a0_p[0], v01_hf, p0v);
                a0_p[1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a0_p[1], v23_hf, p0v);
                a1_p[0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a1_p[0], v01_hf, p1v);
                a1_p[1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a1_p[1], v23_hf, p1v);
                tok_idx++;
            }
        }
#ifdef SC3_P3_PROF
        if (kv == 0u) c->prof[20] += HAP_perf_get_qtimer_count() - _p2t0;
#endif
    }
    /* De-interleave Wsf pairs ONCE at end, normalize (undo 256x scale), write directly */
    for (uint32_t g = 0; g < 2u; g++) {
        float inv_l = (l[g] > 0.0f) ? (elem_recip_f32(l[g]) * (1.0f / 256.0f)) : 0.0f;
        HVX_Vector iv = elem_splatf(inv_l);
        float *oh = attn_out + (hh0 + g) * SC3_HEAD_DIM;
        HVX_VectorPair ap0 = (g == 0u) ? a0_p[0] : a1_p[0];
        HVX_VectorPair ap1 = (g == 0u) ? a0_p[1] : a1_p[1];
        HVX_VectorPair lin0 = Q6_W_vshuff_VVR(Q6_V_hi_W(ap0), Q6_V_lo_W(ap0), -4);
        HVX_VectorPair lin1 = Q6_W_vshuff_VVR(Q6_V_hi_W(ap1), Q6_V_lo_W(ap1), -4);
        *(HVX_Vector *)(oh + 0u)  = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(lin0), iv);
        *(HVX_Vector *)(oh + 32u) = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(lin0), iv);
        *(HVX_Vector *)(oh + 64u) = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(lin1), iv);
        *(HVX_Vector *)(oh + 96u) = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(lin1), iv);
    }
    return 0;
#elif defined(SC3_M6_ATTN)
    (void)group;
    uint8_t *kbuf[2] = { scr, scr + 4096u };
    uint8_t *vbuf[2] = { scr + 8192u, scr + 12288u };
    struct sc3_kv_block *tab = (struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
    float qP_tmp[2][SC3_HEAD_DIM] __attribute__((aligned(128)));
    uint32_t hh0 = kv * 2u;
    for (uint32_t g = 0; g < 2u; g++) {
        const float *qh = q + (hh0 + g) * SC3_HEAD_DIM;
        float *qp = qP_tmp[g];
        for (uint32_t i = 0; i < 32; i++) qp[i] = qh[2u * i];
        for (uint32_t i = 0; i < 32; i++) qp[32u + i] = qh[64u + 2u * i];
        for (uint32_t i = 0; i < 32; i++) qp[64u + i] = qh[2u * i + 1u];
        for (uint32_t i = 0; i < 32; i++) qp[96u + i] = qh[64u + 2u * i + 1u];
    }
    HVX_Vector q0[4], q1[4], a0[4], a1[4];
    for (int ch = 0; ch < 4; ch++) {
        q0[ch] = *(const HVX_Vector *)(qP_tmp[0] + ch * 32);
        q1[ch] = *(const HVX_Vector *)(qP_tmp[1] + ch * 32);
        a0[ch] = Q6_V_vzero();
        a1[ch] = Q6_V_vzero();
    }
    float m[2] = { -1.0e30f, -1.0e30f };
    float l[2] = { 0.0f, 0.0f };
    uint32_t nblk = (pos + 1u + SC3_KV_BLOCK_TOKENS - 1u) / SC3_KV_BLOCK_TOKENS;
    uint32_t cnt_b[2] = { 0u, 0u };
    /* Prime block 0 DMA */
    {
        uint32_t idx0 = (layer * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD;
        struct sc3_kv_block *b0 = &tab[idx0];
        if (b0->type_k != SC3_KV_BF16 || b0->type_v != SC3_KV_BF16) return -65;
        uint32_t cnt0 = pos + 1u;
        if (cnt0 > SC3_KV_BLOCK_TOKENS) cnt0 = SC3_KV_BLOCK_TOKENS;
        for (uint32_t t = 0; t < cnt0; t++)
            if (!(b0->bitmap & (1u << t))) return -65;
        cnt_b[0] = cnt0;
        if (!gg_push(r, (dma_addr_t)(uintptr_t)kbuf[0],
                     (dma_addr_t)(uintptr_t)(SC3_S_PTR(c, b0->k_plane_off)),
                     (size_t)cnt0 * SC3_HEAD_DIM * 2u)) return -62;
        if (!gg_push(r, (dma_addr_t)(uintptr_t)vbuf[0],
                     (dma_addr_t)(uintptr_t)(SC3_S_PTR(c, b0->v_plane_off)),
                     (size_t)cnt0 * SC3_HEAD_DIM * 2u)) return -63;
    }
    for (uint32_t blk = 0; blk < nblk; blk++) {
        uint32_t cur = blk & 1u;
        uint32_t nxt = cur ^ 1u;
        uint32_t cnt = cnt_b[cur];
        if (gg_pop_timeout(r, 20000000ull) < 0) return -64;
        if (gg_pop_timeout(r, 20000000ull) < 0) return -64;
        if (blk + 1u < nblk) {
            uint32_t nb = blk + 1u;
            uint32_t idxn = (layer * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD + nb;
            struct sc3_kv_block *bn = &tab[idxn];
            if (bn->type_k != SC3_KV_BF16 || bn->type_v != SC3_KV_BF16) return -65;
            uint32_t lo = nb * SC3_KV_BLOCK_TOKENS;
            uint32_t cntn = pos + 1u - lo;
            if (cntn > SC3_KV_BLOCK_TOKENS) cntn = SC3_KV_BLOCK_TOKENS;
            for (uint32_t t = 0; t < cntn; t++)
                if (!(bn->bitmap & (1u << t))) return -65;
            cnt_b[nxt] = cntn;
            if (!gg_push(r, (dma_addr_t)(uintptr_t)kbuf[nxt],
                         (dma_addr_t)(uintptr_t)(SC3_S_PTR(c, bn->k_plane_off)),
                         (size_t)cntn * SC3_HEAD_DIM * 2u)) return -62;
            if (!gg_push(r, (dma_addr_t)(uintptr_t)vbuf[nxt],
                         (dma_addr_t)(uintptr_t)(SC3_S_PTR(c, bn->v_plane_off)),
                         (size_t)cntn * SC3_HEAD_DIM * 2u)) return -63;
        }
        /* Pass 1: scores for all cnt tokens in this block */
        float s_blk[2][SC3_KV_BLOCK_TOKENS];
        float m_blk[2] = { -1.0e30f, -1.0e30f };
        for (uint32_t t = 0; t < cnt; t++) {
            HVX_Vector kvv[4];
            sc3_load_bf16_row_p(kbuf[cur] + (size_t)t * SC3_HEAD_DIM * 2u, kvv);
            HVX_Vector d0 = Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q0[0], kvv[0]), Q6_Vsf_vmpy_VsfVsf(q0[1], kvv[1])),
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q0[2], kvv[2]), Q6_Vsf_vmpy_VsfVsf(q0[3], kvv[3])));
            HVX_Vector d1 = Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q1[0], kvv[0]), Q6_Vsf_vmpy_VsfVsf(q1[1], kvv[1])),
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q1[2], kvv[2]), Q6_Vsf_vmpy_VsfVsf(q1[3], kvv[3])));
            float s0 = sc3_vhsum_tree(d0) * scale;
            float s1 = sc3_vhsum_tree(d1) * scale;
            s_blk[0][t] = s0;
            s_blk[1][t] = s1;
            if (s0 > m_blk[0]) m_blk[0] = s0;
            if (s1 > m_blk[1]) m_blk[1] = s1;
        }
        /* Online softmax update ONCE per block per head with vectorized elem_exp2_hvx */
        float p_blk[2][32] __attribute__((aligned(128)));
        for (uint32_t g = 0; g < 2u; g++) {
            float m_new = (m_blk[g] > m[g]) ? m_blk[g] : m[g];
            if (l[g] > 0.0f && m_new > m[g]) {
                float alpha = elem_exp2_f32((m[g] - m_new) * log2e);
                HVX_Vector av = elem_splatf(alpha);
                if (g == 0u) {
                    for (int ch = 0; ch < 4; ch++) a0[ch] = Q6_Vsf_vmpy_VsfVsf(a0[ch], av);
                } else {
                    for (int ch = 0; ch < 4; ch++) a1[ch] = Q6_Vsf_vmpy_VsfVsf(a1[ch], av);
                }
                l[g] *= alpha;
            }
            m[g] = m_new;
            float z[32] __attribute__((aligned(128)));
            for (uint32_t t = 0; t < 32u; t++)
                z[t] = (t < cnt) ? (s_blk[g][t] - m_new) * log2e : -126.0f;
            HVX_Vector pv = elem_exp2_hvx(*(const HVX_Vector *)z);
            *(HVX_Vector *)p_blk[g] = pv;
            float l_add = 0.0f;
            for (uint32_t t = 0; t < cnt; t++) l_add += p_blk[g][t];
            l[g] += l_add;
        }
        /* Pass 2: accumulate V into register-resident a0/a1 */
        for (uint32_t t = 0; t < cnt; t++) {
            HVX_Vector vvv[4];
            sc3_load_bf16_row_p(vbuf[cur] + (size_t)t * SC3_HEAD_DIM * 2u, vvv);
            HVX_Vector p0v = elem_splatf(p_blk[0][t]);
            HVX_Vector p1v = elem_splatf(p_blk[1][t]);
            for (int ch = 0; ch < 4; ch++) {
                a0[ch] = Q6_Vsf_vadd_VsfVsf(a0[ch], Q6_Vsf_vmpy_VsfVsf(p0v, vvv[ch]));
                a1[ch] = Q6_Vsf_vadd_VsfVsf(a1[ch], Q6_Vsf_vmpy_VsfVsf(p1v, vvv[ch]));
            }
        }
    }
    /* Normalize & un-permute to attn_out */
    for (uint32_t g = 0; g < 2u; g++) {
        float inv_l = (l[g] > 0.0f) ? elem_recip_f32(l[g]) : 0.0f;
        HVX_Vector iv = elem_splatf(inv_l);
        float tmp[SC3_HEAD_DIM] __attribute__((aligned(128)));
        for (int ch = 0; ch < 4; ch++) {
            HVX_Vector v = (g == 0u) ? a0[ch] : a1[ch];
            *(HVX_Vector *)(tmp + ch * 32) = Q6_Vsf_vmpy_VsfVsf(v, iv);
        }
        float *oh = attn_out + (hh0 + g) * SC3_HEAD_DIM;
        for (uint32_t i = 0; i < 32; i++) oh[2u * i] = tmp[i];
        for (uint32_t i = 0; i < 32; i++) oh[64u + 2u * i] = tmp[32u + i];
        for (uint32_t i = 0; i < 32; i++) oh[2u * i + 1u] = tmp[64u + i];
        for (uint32_t i = 0; i < 32; i++) oh[64u + 2u * i + 1u] = tmp[96u + i];
    }
    return 0;
#else
    uint8_t *kbuf = scr;
    uint8_t *vbuf = scr + SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM * 2u;
    float *qP = (float *)(scr + 2u * SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM * 2u);
    float *accP = (float *)(scr + 2u * SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM * 2u +
                            group * SC3_HEAD_DIM * 4u);
    struct sc3_kv_block *tab = (struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
    {
        uint32_t hh0 = kv * group;
        for (uint32_t g = 0; g < group; g++) {
            const float *qh = q + (hh0 + g) * SC3_HEAD_DIM;
            float *qp = qP + g * SC3_HEAD_DIM;
            for (uint32_t i = 0; i < 32; i++) qp[i] = qh[2u * i];
            for (uint32_t i = 0; i < 32; i++) qp[32u + i] = qh[64u + 2u * i];
            for (uint32_t i = 0; i < 32; i++) qp[64u + i] = qh[2u * i + 1u];
            for (uint32_t i = 0; i < 32; i++) qp[96u + i] = qh[64u + 2u * i + 1u];
            for (uint32_t i = 0; i < SC3_HEAD_DIM; i++) accP[g * SC3_HEAD_DIM + i] = 0.0f;
        }
        float m[2]; float l[2];
        for (uint32_t g = 0; g < group; g++) { m[g] = -1.0e30f; l[g] = 0.0f; }
        uint32_t nblk = (pos + 1u + SC3_KV_BLOCK_TOKENS - 1u) / SC3_KV_BLOCK_TOKENS;
        for (uint32_t blk = 0; blk < nblk; blk++) {
            uint32_t idx = (layer * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD + blk;
            struct sc3_kv_block *b = &tab[idx];
            if (b->type_k != SC3_KV_BF16 || b->type_v != SC3_KV_BF16) return -65;
            uint32_t lo = blk * SC3_KV_BLOCK_TOKENS;
            uint32_t cnt = pos + 1u - lo; if (cnt > SC3_KV_BLOCK_TOKENS) cnt = SC3_KV_BLOCK_TOKENS;
            for (uint32_t t = 0; t < cnt; t++)
                if (!(b->bitmap & (1u << t))) return -65;
            if (!gg_push(r, (dma_addr_t)(uintptr_t)kbuf,
                         (dma_addr_t)(uintptr_t)(SC3_S_PTR(c, b->k_plane_off)),
                         (size_t)cnt * SC3_HEAD_DIM * 2u)) return -62;
            if (!gg_push(r, (dma_addr_t)(uintptr_t)vbuf,
                         (dma_addr_t)(uintptr_t)(SC3_S_PTR(c, b->v_plane_off)),
                         (size_t)cnt * SC3_HEAD_DIM * 2u)) return -63;
            if (gg_pop_timeout(r, 20000000ull) < 0) return -64;
            if (gg_pop_timeout(r, 20000000ull) < 0) return -64;
            for (uint32_t t = 0; t < cnt; t++) {
                HVX_Vector kvv[SC3_HEAD_DIM / 32u], vvv[SC3_HEAD_DIM / 32u];
                sc3_load_bf16_row_p(kbuf + (size_t)t * SC3_HEAD_DIM * 2u, kvv);
                sc3_load_bf16_row_p(vbuf + (size_t)t * SC3_HEAD_DIM * 2u, vvv);
                for (uint32_t g = 0; g < group; g++) {
                    const float *qp = qP + g * SC3_HEAD_DIM;
                    float acc = 0.0f;
                    for (uint32_t chunk = 0; chunk < SC3_HEAD_DIM / 32u; chunk++) {
                        HVX_Vector qv = sc3_vload(qp + chunk * 32u);
                        HVX_Vector pr = Q6_Vsf_vmpy_VsfVsf(qv, kvv[chunk]);
                        acc += sc3_vhsum_tree(pr);
                    }
                    float s = acc * scale;
                    float p;
                    if (s > m[g]) {
                        float alpha = (l[g] == 0.0f) ? 0.0f
                            : elem_exp2_f32((m[g] - s) * log2e);
                        HVX_Vector av = elem_splatf(alpha);
                        float *ap = accP + g * SC3_HEAD_DIM;
                        for (uint32_t chunk = 0; chunk < SC3_HEAD_DIM / 32u; chunk++) {
                            HVX_Vector a0 = sc3_vload(ap + chunk * 32u);
                            sc3_vstore(ap + chunk * 32u, Q6_Vsf_vmpy_VsfVsf(a0, av));
                        }
                        l[g] *= alpha; m[g] = s; p = 1.0f;
                    } else {
                        p = elem_exp2_f32((s - m[g]) * log2e);
                    }
                    l[g] += p;
                    HVX_Vector pv = elem_splatf(p);
                    float *ap = accP + g * SC3_HEAD_DIM;
                    for (uint32_t chunk = 0; chunk < SC3_HEAD_DIM / 32u; chunk++) {
                        HVX_Vector a0 = sc3_vload(ap + chunk * 32u);
                        sc3_vstore(ap + chunk * 32u,
                            Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(pv, vvv[chunk])));
                    }
                }
            }
        }
        for (uint32_t g = 0; g < group; g++) {
            float inv_l = (l[g] > 0.0f) ? elem_recip_f32(l[g]) : 0.0f;
            const float *ap = accP + g * SC3_HEAD_DIM;
            float *oh = attn_out + (hh0 + g) * SC3_HEAD_DIM;
            for (uint32_t i = 0; i < 32; i++) oh[2u * i] = ap[i] * inv_l;
            for (uint32_t i = 0; i < 32; i++) oh[64u + 2u * i] = ap[32u + i] * inv_l;
            for (uint32_t i = 0; i < 32; i++) oh[2u * i + 1u] = ap[64u + i] * inv_l;
            for (uint32_t i = 0; i < 32; i++) oh[64u + 2u * i + 1u] = ap[96u + i] * inv_l;
        }
    }
    return 0;
#endif
}
static int sc3_attention_grouped(struct sc3_ctx *c, uint32_t layer,
                                 uint32_t pos, const float *q, float *attn_out) {
    const uint32_t group = SC3_N_HEAD / SC3_N_KV_HEAD;
    if ((uint64_t)(2u * SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM * 2u +
                   2u * group * SC3_HEAD_DIM * 4u) > (uint64_t)c->vtcm_size)
        return -61;
    for (uint32_t kv = 0; kv < SC3_N_KV_HEAD; kv++) {
#ifdef SC3_P3_OPT
        dma_ring *r = c->ring;
#else
        dma_ring *r = gg_ring_init(c->ringmem, 256);
#endif
        int rc = sc3_attention_kv_head(c, layer, pos, kv, q, attn_out, r, c->vtcm_base);
        if (rc) return rc;
    }
    return 0;
}
#if defined(SC3_M6_KV_Q8) && (defined(SC3_P3_PF_STAGE3_ABATCH) || defined(SC3_P3_PF_STAGE3_AB_CHECK))
/* Phase-3 shared-KV batched attention, one KV head (Q8_0 only):
 * push the resident superblock ONCE with max-pos (bitmap assert is
 * the superset; the coordinator batched cleans + bitmap from
 * Phase 2 have already run, append-all -> clean -> attend), then
 * loop all M queries over the resident K/V buffers reusing the
 * verbatim per-query body of sc3_attention_kv_head (pass1 vrmpy
 * tree, block V-skip, online softmax once per superblock per
 * query, pass2 accumulation order, epilogue lane order). Caller
 * guard guarantees a single superblock (pos0+M<=64, nsb==1 for
 * every query); longer positions take the verbatim per-query path
 * at the dispatch site. Per-query state (accumulators, m, l) is
 * fresh per query and discarded after its epilogue, exactly as in
 * the per-query body. VTCM: single K/V buffer pair at scr[0] and
 * scr+9216 inside the unchanged 49,152 B worker stride (double
 * buffers to 36,864 B unchanged); stack locals identical in shape
 * to the per-query body (16 KiB worker stacks unchanged). */
static int sc3_pf_ab_kv_head_task(struct sc3_ctx *c, uint32_t layer, uint32_t pos0,
                                  uint32_t M, uint32_t kv,
                                  const float *qtile, float *attn_tile,
                                  uint16_t *a_f16,
                                  dma_ring *r, uint8_t *scr) {
    const struct sc3_header *hdr = c->hdr;
    const float scale = 0.08838834764831845f;
    const float log2e = 1.4426950408889634f;
    uint8_t *kbuf = scr;
    uint8_t *vbuf = scr + 9216u;
    struct sc3_kv_block *tab = (struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
    uint32_t hh0 = kv * 2u;
    if (M == 0u || pos0 + M > 64u) return -65;
    uint32_t max_pos = pos0 + M - 1u;
    uint32_t nblk_max = (max_pos + 1u + SC3_KV_BLOCK_TOKENS - 1u) / SC3_KV_BLOCK_TOKENS;
    {
        uint32_t nb_o = 0u, cnt_o = 0u;
        int prc = sc3_q8_push_sb(c, tab, layer, kv, max_pos, 0u, nblk_max,
                                 r, kbuf, vbuf, &nb_o, &cnt_o);
        if (prc != 0) return prc;
        if (nb_o != nblk_max) return -65;
    }
    if (gg_pop_timeout(r, 20000000ull) < 0) return -64;
    if (gg_pop_timeout(r, 20000000ull) < 0) return -64;
    for (uint32_t m = 0; m < M; m++) {
        uint32_t pos = pos0 + m;
        const float *q = qtile + (size_t)m * SC3_D_MODEL;
        HVX_Vector q0_i8, q1_i8;
        float qd0 = 0.0f, qd1 = 0.0f;
        sc3_q8_quant_1scale_hvx(SC3_KEQ_Q(q + hh0 * SC3_HEAD_DIM, layer, kv), &q0_i8, &qd0);
        sc3_q8_quant_1scale_hvx(SC3_KEQ_Q(q + (hh0 + 1u) * SC3_HEAD_DIM, layer, kv), &q1_i8, &qd1);
        const float qd0s = qd0 * scale;
        const float qd1s = qd1 * scale;
        HVX_VectorPair a0_p[2], a1_p[2];
        a0_p[0] = Q6_W_vzero();
        a0_p[1] = Q6_W_vzero();
        a1_p[0] = Q6_W_vzero();
        a1_p[1] = Q6_W_vzero();
        float m_run[2] = { -1.0e30f, -1.0e30f };
        float l_run[2] = { 0.0f, 0.0f };
        uint32_t nb = (pos + 1u + SC3_KV_BLOCK_TOKENS - 1u) / SC3_KV_BLOCK_TOKENS;
        uint32_t cnt_tot = pos + 1u;
        float s_blk[2][64] __attribute__((aligned(128)));
        float m_blk[2] = { -1.0e30f, -1.0e30f };
        int32_t d0_l1[4][32] __attribute__((aligned(128)));
        int32_t d1_l1[4][32] __attribute__((aligned(128)));
        float kd_l1[64] __attribute__((aligned(128)));
        uint32_t tok_idx = 0u;
        for (uint32_t j = 0; j < nb; j++) {
            const uint8_t *kp = kbuf + j * SC3_KV_BLOCK_BYTES;
            uint32_t rem = cnt_tot - tok_idx;
            uint32_t tlim = (rem > SC3_KV_BLOCK_TOKENS) ? SC3_KV_BLOCK_TOKENS : rem;
            *(HVX_Vector *)(kd_l1 + 0u)  = *(const HVX_Vector *)(kp + 2048u);
            *(HVX_Vector *)(kd_l1 + 32u) = *(const HVX_Vector *)(kp + 2176u);
            for (uint32_t u = 0; u < tlim; u += 4u) {
                uint32_t b_cnt = (tlim - u < 4u) ? (tlim - u) : 4u;
                for (uint32_t b = 0; b < b_cnt; b++) {
                    HVX_Vector kv_v = *(const HVX_Vector *)(kp + (u + b) * SC3_HEAD_DIM);
                    HVX_Vector d0 = Q6_Vw_vrmpy_VbVb(q0_i8, kv_v);
                    HVX_Vector d1 = Q6_Vw_vrmpy_VbVb(q1_i8, kv_v);
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 4));
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 8));
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 16));
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 32));
                    d0 = Q6_Vw_vadd_VwVw(d0, (HVX_Vector)Q6_V_vror_VR(d0, 64));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 4));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 8));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 16));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 32));
                    d1 = Q6_Vw_vadd_VwVw(d1, (HVX_Vector)Q6_V_vror_VR(d1, 64));
                    *(HVX_Vector *)d0_l1[b] = d0;
                    *(HVX_Vector *)d1_l1[b] = d1;
                }
                for (uint32_t b = 0; b < b_cnt; b++) {
                    float kd = kd_l1[(u + b) * 4u];
                    float s0 = (float)d0_l1[b][0] * (qd0s * kd);
                    float s1 = (float)d1_l1[b][0] * (qd1s * kd);
                    s_blk[0][tok_idx] = s0;
                    s_blk[1][tok_idx] = s1;
                    if (s0 > m_blk[0]) m_blk[0] = s0;
                    if (s1 > m_blk[1]) m_blk[1] = s1;
                    tok_idx++;
                }
            }
        }
        if (l_run[0] > 0.0f && (m_blk[0] - m_run[0]) < -16.0f &&
            l_run[1] > 0.0f && (m_blk[1] - m_run[1]) < -16.0f) {
            /* Block-level V-skip for this query (l==0 on the single
             * superblock, so this never fires here; kept verbatim). */
#if defined(SC3_P3_PF_STAGE3_ABPACK) || defined(SC3_P3_PF_STAGE3_AB_CHECK)
            /* ABPACK form: fp16 zeros (0x0000) to the same A_f16
             * slices via vector zero stores (uint16_t lanes; each
             * HVX_Vector store covers 64 fp16 elems, 128B aligned:
             * row stride 4096 B, head stride 256 B). Never fires at
             * validated single-superblock shapes but must be exact. */
            uint16_t *zh0 = a_f16 + (size_t)m * SC3_D_MODEL + hh0 * SC3_HEAD_DIM;
            uint16_t *zh1 = a_f16 + (size_t)m * SC3_D_MODEL + (hh0 + 1u) * SC3_HEAD_DIM;
            *(HVX_Vector *)(zh0 + 0u)  = Q6_V_vzero();
            *(HVX_Vector *)(zh0 + 64u) = Q6_V_vzero();
            *(HVX_Vector *)(zh1 + 0u)  = Q6_V_vzero();
            *(HVX_Vector *)(zh1 + 64u) = Q6_V_vzero();
#else
            float *oh0 = attn_tile + (size_t)m * SC3_D_MODEL + hh0 * SC3_HEAD_DIM;
            float *oh1 = attn_tile + (size_t)m * SC3_D_MODEL + (hh0 + 1u) * SC3_HEAD_DIM;
            for (uint32_t i = 0; i < SC3_HEAD_DIM; i++) { oh0[i] = 0.0f; oh1[i] = 0.0f; }
#endif
            continue;
        }
        float vd_sb[64] __attribute__((aligned(128)));
        float vd_l1[64] __attribute__((aligned(128)));
        {
            uint32_t ti = 0u;
            for (uint32_t j = 0; j < nb; j++) {
                const uint8_t *vp = vbuf + j * SC3_KV_BLOCK_BYTES;
                *(HVX_Vector *)(vd_l1 + 0u)  = *(const HVX_Vector *)(vp + 2048u);
                *(HVX_Vector *)(vd_l1 + 32u) = *(const HVX_Vector *)(vp + 2176u);
                uint32_t rem = cnt_tot - ti;
                uint32_t tlim = (rem > SC3_KV_BLOCK_TOKENS) ? SC3_KV_BLOCK_TOKENS : rem;
                for (uint32_t u = 0; u < tlim; u++)
                    vd_sb[ti++] = vd_l1[u * 4u];
            }
            while (ti < 64u) vd_sb[ti++] = 0.0f;
        }
        uint16_t p_hf[2][64] __attribute__((aligned(128)));
        const HVX_Vector log2ev = elem_splatf(log2e);
        const HVX_Vector vd0v = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(vd_sb + 0u), elem_splatf(256.0f));
        const HVX_Vector vd1v = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(vd_sb + 32u), elem_splatf(256.0f));
        for (uint32_t g = 0; g < 2u; g++) {
            float m_new = (m_blk[g] > m_run[g]) ? m_blk[g] : m_run[g];
            if (l_run[g] > 0.0f && m_new > m_run[g]) {
                float alpha = elem_exp2_f32((m_run[g] - m_new) * log2e);
                HVX_Vector av = elem_splatf(alpha);
                if (g == 0u) {
                    a0_p[0] = Q6_W_vcombine_VV(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(a0_p[0]), av),
                                               Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(a0_p[0]), av));
                    a0_p[1] = Q6_W_vcombine_VV(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(a0_p[1]), av),
                                               Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(a0_p[1]), av));
                } else {
                    a1_p[0] = Q6_W_vcombine_VV(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(a1_p[0]), av),
                                               Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(a1_p[0]), av));
                    a1_p[1] = Q6_W_vcombine_VV(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(a1_p[1]), av),
                                               Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(a1_p[1]), av));
                }
                l_run[g] *= alpha;
            }
            m_run[g] = m_new;
            HVX_Vector mnv = elem_splatf(m_new);
            for (uint32_t t = cnt_tot; t < 64u; t++) s_blk[g][t] = m_new - 126.0f;
            HVX_Vector z0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(*(const HVX_Vector *)(s_blk[g] + 0u), mnv), log2ev);
            HVX_Vector p0 = elem_exp2_hvx(z0);
            HVX_Vector p1 = Q6_V_vzero();
            if (cnt_tot > 32u) {
                HVX_Vector z1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(*(const HVX_Vector *)(s_blk[g] + 32u), mnv), log2ev);
                p1 = elem_exp2_hvx(z1);
            }
            float pt[64] __attribute__((aligned(128)));
            *(HVX_Vector *)(pt + 0u) = p0;
            *(HVX_Vector *)(pt + 32u) = p1;
            float l_add = 0.0f;
            for (uint32_t t = 0; t < cnt_tot; t++) l_add += pt[t];
            l_run[g] += l_add;
            *(HVX_Vector *)(p_hf[g]) = sc3_hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(p0, vd0v),
                                                          Q6_Vsf_vmpy_VsfVsf(p1, vd1v));
        }
        tok_idx = 0u;
        for (uint32_t j = 0; j < nb; j++) {
            const uint8_t *vp = vbuf + j * SC3_KV_BLOCK_BYTES;
            uint32_t rem = cnt_tot - tok_idx;
            uint32_t tlim = (rem > SC3_KV_BLOCK_TOKENS) ? SC3_KV_BLOCK_TOKENS : rem;
            for (uint32_t u = 0; u < tlim; u++) {
                HVX_VectorPair vp16 = Q6_Wh_vunpack_Vb(*(const HVX_Vector *)(vp + u * SC3_HEAD_DIM));
                HVX_Vector v01_hf = Q6_Vhf_equals_Vh(Q6_V_lo_W(vp16));
                HVX_Vector v23_hf = Q6_Vhf_equals_Vh(Q6_V_hi_W(vp16));
                HVX_Vector p0v = Q6_Vh_vsplat_R((int32_t)(uint32_t)p_hf[0][tok_idx]);
                HVX_Vector p1v = Q6_Vh_vsplat_R((int32_t)(uint32_t)p_hf[1][tok_idx]);
                a0_p[0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a0_p[0], v01_hf, p0v);
                a0_p[1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a0_p[1], v23_hf, p0v);
                a1_p[0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a1_p[0], v01_hf, p1v);
                a1_p[1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a1_p[1], v23_hf, p1v);
                tok_idx++;
            }
        }
        for (uint32_t g = 0; g < 2u; g++) {
            float inv_l = (l_run[g] > 0.0f) ? (elem_recip_f32(l_run[g]) * (1.0f / 256.0f)) : 0.0f;
            HVX_Vector iv = elem_splatf(inv_l);
            HVX_VectorPair ap0 = (g == 0u) ? a0_p[0] : a1_p[0];
            HVX_VectorPair ap1 = (g == 0u) ? a0_p[1] : a1_p[1];
            HVX_VectorPair lin0 = Q6_W_vshuff_VVR(Q6_V_hi_W(ap0), Q6_V_lo_W(ap0), -4);
            HVX_VectorPair lin1 = Q6_W_vshuff_VVR(Q6_V_hi_W(ap1), Q6_V_lo_W(ap1), -4);
#if defined(SC3_P3_PF_STAGE3_ABPACK) || defined(SC3_P3_PF_STAGE3_AB_CHECK)
            /* ABPACK rescue: identical shuffles/multiplies; only the
             * conversion site/destination change. The four f32
             * products are HW-packed in-register via the proven
             * sc3_hvx_f32_to_f16 idiom (v0 lanes 0..31 then v1 lanes
             * 0..31) and stored directly to A_f16[m] at this head's
             * offset — no 256 KiB f32 tile, no coordinator pack.
             * Disjoint across kind-15 tasks (unique kv pull). */
            uint16_t *oh16 = a_f16 + (size_t)m * SC3_D_MODEL + (hh0 + g) * SC3_HEAD_DIM;
            HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(lin0), iv);
            HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(lin0), iv);
            HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(lin1), iv);
            HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(lin1), iv);
            *(HVX_Vector *)(oh16 + 0u)  = sc3_hvx_f32_to_f16(v0, v1); /* elems 0..63 */
            *(HVX_Vector *)(oh16 + 64u) = sc3_hvx_f32_to_f16(v2, v3); /* elems 64..127 */
#else
            float *oh = attn_tile + (size_t)m * SC3_D_MODEL + (hh0 + g) * SC3_HEAD_DIM;
            *(HVX_Vector *)(oh + 0u)  = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(lin0), iv);
            *(HVX_Vector *)(oh + 32u) = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(lin0), iv);
            *(HVX_Vector *)(oh + 64u) = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(lin1), iv);
            *(HVX_Vector *)(oh + 96u) = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(lin1), iv);
#endif
        }
    }
    return 0;
}
#if defined(SC3_P3_PF_STAGE3_ABATCH)
/* Phase-3 kind-15 pool slice: pull KV heads from pool_next (same
 * work-stealing shape as kind 1); each task loops all M queries
 * over its resident superblock. Prefill-only; decode kind 1 and
 * the grouped fallback are untouched. */
__attribute__((noinline)) static void sc3_p3_run_pf_ab_work(struct sc3_ctx *c, const struct sc3_p3_job *j,
                                                           dma_ring *r, uint8_t *scr) {
    for (;;) {
        uint32_t kv = atomic_fetch_add_explicit(&c->pool_next, 1, memory_order_acq_rel);
        if (kv >= SC3_N_KV_HEAD) break;
#if defined(SC3_P3_PF_STAGE3_ABPACK)
        int rc = sc3_pf_ab_kv_head_task(c, j->ab_layer, j->ab_pos0, j->ab_m, kv,
                                        j->ab_qtile, j->ab_attn_tile, j->ab_a_f16, r, scr);
#else
        int rc = sc3_pf_ab_kv_head_task(c, j->ab_layer, j->ab_pos0, j->ab_m, kv,
                                        j->ab_qtile, j->ab_attn_tile, (uint16_t *)0, r, scr);
#endif
        if (rc != 0) {
            atomic_store_explicit(&c->pool_bad, rc, memory_order_release);
            break;
        }
    }
}
#endif
#endif
static int sc3_gemv_counted(struct sc3_ctx *c, uint32_t desc_idx,
                            const float *act, const float *resid, float *out, int reuse_act) {
    uint32_t asc_bits = 0;
    int rc = sess_gemv(c, desc_idx, act, resid, out, &asc_bits, 0, reuse_act);
    if (rc == 0) atomic_fetch_add(&c->gemv_calls, 1);
    else atomic_fetch_add(&c->gemv_bad, 1);
    return rc;
}
#ifdef SC3_P3_W4
static int sc3_gemv_fused_multi(struct sc3_ctx *c, uint32_t nsub,
                                const uint32_t desc_idx[3],
                                const float *act_f32,
                                const float *const resid[3],
                                float *const out[3]
#ifdef SC3_P3_W6
                                , int reuse_act, int skip_resid
#endif
                               ) {
    const struct sc3_header *hdr = c->hdr;
    const uint32_t nth = c->nth;
    const uint8_t *Sva = c->s_base;
    int can_fuse = (c->pool_created == SC3_P3_NWORKERS && nsub >= 2u && nsub <= 3u);
    uint32_t K = 0;
    uint64_t max_rows_per = 0;
    if (can_fuse) {
        if (!SC3_S_OK(c, Sva, act_f32))
            can_fuse = 0;
    }
    if (can_fuse) {
        K = hdr->desc[desc_idx[0]].K;
        if (K == 0 || (K % 256u) != 0) can_fuse = 0;
        else {
            uint64_t in_off = SC3_S_OFF(c, Sva, act_f32);
            if ((in_off & 127ull) != 0 || in_off > c->s_size || (uint64_t)K * 4ull > c->s_size - in_off)
                can_fuse = 0;
        }
    }
    if (can_fuse) {
        for (uint32_t i = 0; i < nsub; i++) {
            const struct sc3_desc *d = &hdr->desc[desc_idx[i]];
            if (d->mode != SC3_MODE_Q40_ACTB || d->K != K || (d->R % nth) != 0 || !resid[i]) {
                can_fuse = 0; break;
            }
            uint64_t rp = d->R / nth;
            uint64_t ntiles = (rp + 31ull) / 32ull;
            uint64_t tb = gemv_kernels_tiled_tile_bytes(d->mode);
            uint64_t extent = (uint64_t)nth * ntiles * (K / 32ull) * tb;
#ifdef SC3_MULTI_ARENA
            if (d->arena_id >= SC3_N_W(c) || (uint64_t)d->blob_off > c->arena_size[d->arena_id] || extent > c->arena_size[d->arena_id] - (uint64_t)d->blob_off) {
                can_fuse = 0; break;
            }
#else
            if ((uint64_t)d->blob_off > c->w_size || extent > c->w_size - (uint64_t)d->blob_off) {
                can_fuse = 0; break;
            }
#endif
            if (!SC3_S_OK(c, Sva, out[i]) ||
                SC3_S_OFF(c, Sva, out[i]) > c->s_size ||
                (uint64_t)d->R * 4ull > c->s_size - SC3_S_OFF(c, Sva, out[i])) {
                can_fuse = 0; break;
            }
            if (!SC3_S_OK(c, Sva, resid[i]) ||
                SC3_S_OFF(c, Sva, resid[i]) > c->s_size ||
                (uint64_t)d->R * 4ull > c->s_size - SC3_S_OFF(c, Sva, resid[i])) {
                can_fuse = 0; break;
            }
            if (rp > max_rows_per) max_rows_per = rp;
        }
    }
    if (!can_fuse) {
        for (uint32_t i = 0; i < nsub; i++) {
#ifdef SC3_P3_W6
            int rc = sc3_gemv_counted(c, desc_idx[i], act_f32, resid[i], out[i], i > 0 ? 1 : reuse_act);
#else
            int rc = sc3_gemv_counted(c, desc_idx[i], act_f32, resid[i], out[i], i > 0 ? 1 : 0);
#endif
            if (rc) return rc;
        }
        return 0;
    }
    const uint32_t mode = SC3_MODE_Q40_ACTB;
    const uint64_t nb = K / 256ull;
    const uint64_t ppb = gemv_kernels_ppb_for(mode);
    const uint64_t wb = gemv_kernels_wbuf_bytes_for(mode, nb, (uint32_t)max_rows_per, ppb, 0, 0);
    const uint64_t sb = gemv_kernels_sbuf_bytes_for(mode, nb, (uint32_t)max_rows_per, ppb, 0, 0);
    const uint64_t act_off_v = sc3_align128((uint64_t)nth * (wb + sb));
    const uint64_t act_bytes_v = gemv_kernels_tiled_act_bytes(mode, K);
    const uint64_t scr_base = sc3_align128(act_off_v + act_bytes_v);
    const uint64_t scr_bytes = sc3_align128(1024ull + 4ull * max_rows_per);
    const uint64_t need = scr_base + (uint64_t)nth * scr_bytes + 4096ull;
    if (need > (uint64_t)c->vtcm_size) {
        atomic_fetch_add(&c->gemv_bad, 1);
        return -42;
    }
    /* 1. Parallel direct-to-VTCM act-prep once for all sub-descriptors (skippable via reuse_act). */
#ifdef SC3_P3_W6
    int did_reuse = (reuse_act && mode == c->last_act_mode && K == c->last_act_K && act_off_v == c->last_act_off_v);
    if (!did_reuse)
#endif
    {
#ifdef SC3_P3_PROF
    uint64_t pt0 = HAP_perf_get_qtimer_count();
#endif
    c->p3_job.job_kind = 2u;
    c->p3_job.prep_in = act_f32;
    c->p3_job.prep_vtcm_dst = c->vtcm_base + act_off_v;
    c->p3_job.prep_K = K;
    c->p3_job.prep_cls = 6u;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    if (sc3_main_hvx_enter(c) == 0) {
        sc3_p3_run_prep_work(&c->p3_job, SC3_P3_NWORKERS);
        sc3_main_hvx_exit(c);
    } else {
        atomic_store_explicit(&c->pool_bad, -38, memory_order_release);
    }
    {
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) {
                atomic_fetch_add(&c->gemv_bad, 1);
                return -38;
            }
        }
    }
    if (atomic_load_explicit(&c->pool_bad, memory_order_acquire) != 0) {
        atomic_fetch_add(&c->gemv_bad, 1);
        return -38;
    }
#ifdef SC3_P3_PROF
    c->prof[0] += (HAP_perf_get_qtimer_count() - pt0);
#endif
    c->last_act_mode = mode;
    c->last_act_K = K;
    c->last_act_off_v = act_off_v;
    c->last_ascf = 0.0f;
    c->last_asc_bits = 0u;
    }
    /* 2. Pre-clean all output buffers before DMA-out. */
#ifdef SC3_P3_PROF
    uint64_t gp0 = HAP_perf_get_qtimer_count();
#endif
    for (uint32_t i = 0; i < nsub; i++) {
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out[i],
                             (qurt_size_t)((uint64_t)hdr->desc[desc_idx[i]].R * 4ull),
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
#ifdef SC3_P3_PROF
    uint64_t gp1 = HAP_perf_get_qtimer_count();
    c->prof[3] += (gp1 - gp0);
#endif
    /* 3. Fused work-stealing dispatch across all nsub*nth strips with ONE barrier. */
    c->p3_job.job_kind = 6u;
    c->p3_job.vtcm_base = c->vtcm_base;
    c->p3_job.act_off_v = act_off_v;
    c->p3_job.wb = wb;
    c->p3_job.scr_base = scr_base;
    c->p3_job.scr_bytes = scr_bytes;
    c->p3_job.K = K;
    c->p3_job.mode = mode;
    c->p3_job.nth = nth;
    c->p3_job.fused_nsub = nsub;
#ifdef SC3_P3_W6
    c->p3_job.fused_skip_resid = (uint32_t)(skip_resid ? 1u : 0u);
#endif
    for (uint32_t i = 0; i < nsub; i++) {
        const struct sc3_desc *d = &hdr->desc[desc_idx[i]];
        c->p3_job.fused_R[i] = d->R;
        c->p3_job.fused_rows_per[i] = d->R / nth;
        SC3_JOB_FUSED_ASSIGN(c, i, d);
        c->p3_job.fused_resid[i] = resid[i];
        c->p3_job.fused_out[i] = out[i];
    }
    atomic_store_explicit(&c->pool_next, 0, memory_order_release);
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    if (sc3_main_hvx_enter(c) == 0) {
        sc3_p3_run_fused_gemv_work(c, &c->p3_job, c->ring, SC3_P3_NWORKERS);
        sc3_main_hvx_exit(c);
    } else {
        atomic_store_explicit(&c->pool_bad, -40, memory_order_release);
    }
    int tbad = 0, dma_fail = 0;
    {
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { tbad = -40; break; }
        }
    }
    int pbad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    if (pbad == -40) tbad = -40;
    else if (pbad == -41) dma_fail = 1;
    if (tbad) { atomic_fetch_add(&c->gemv_bad, 1); return -40; }
    if (dma_fail) { atomic_fetch_add(&c->gemv_bad, 1); return -41; }
#ifdef SC3_P3_PROF
    uint64_t gp2 = HAP_perf_get_qtimer_count();
    c->prof[4] += (gp2 - gp1);
    c->prof[15] += (gp2 - gp1);
#endif
    /* 4. Invalidate all output buffers so CPU reads DMA-written DDR. */
    for (uint32_t i = 0; i < nsub; i++) {
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out[i],
                             (qurt_size_t)((uint64_t)hdr->desc[desc_idx[i]].R * 4ull),
                             QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }
#ifdef SC3_P3_PROF
    c->prof[5] += (HAP_perf_get_qtimer_count() - gp2);
#endif
    atomic_fetch_add(&c->gemv_calls, (unsigned long long)nsub);
    return 0;
}
#endif
#if defined(SC3_P3_W6) || defined(SC3_M5_PREFILL)
static int sc3_fused_rmsnorm_prep(struct sc3_ctx *c, const float *x, const float *gamma,
                                  float *norm_out, uint32_t n, float eps, uint32_t target_mode) {
#ifdef SC3_FMT_DESC
    const uint32_t fmt = SC3_FMT_DESC(target_mode);
    const uint32_t cls = fmt ? 30u : sc3_cls_of(target_mode);
    const struct sc3_qk_map map = fmt ? sc3_qk_map_of(target_mode, n) : (struct sc3_qk_map){ 0, 0, 0 };
    if (fmt && (map.need == 0u || map.need > c->vtcm_size)) return -42;
    const uint64_t nb = n / 256ull, ppb = fmt ? 0ull : gemv_kernels_ppb_for(target_mode);
    const uint64_t act_off_v = fmt ? map.act_off : sc3_align128((uint64_t)c->nth * (gemv_kernels_wbuf_bytes_for(target_mode, nb, 256u, ppb, 0, 0) + gemv_kernels_sbuf_bytes_for(target_mode, nb, 256u, ppb, 0, 0)));
    c->p3_job.prep_mode = target_mode;
    c->p3_job.prep_err = &c->pool_bad;
#else
    const uint64_t nb = n / 256ull;
    const uint64_t ppb = gemv_kernels_ppb_for(target_mode);
    const uint64_t wb = gemv_kernels_wbuf_bytes_for(target_mode, nb, 256u, ppb, 0, 0);
    const uint64_t sb = gemv_kernels_sbuf_bytes_for(target_mode, nb, 256u, ppb, 0, 0);
    const uint64_t act_off_v = sc3_align128((uint64_t)c->nth * (wb + sb));
    const uint32_t cls = sc3_cls_of(target_mode);
#endif
    if (sc3_main_hvx_enter(c) != 0) return -90;
    float inv = elem_rmsnorm_inv(x, n, eps);
    c->p3_job.job_kind = 7u;
    c->p3_job.rms_x = x;
    c->p3_job.rms_gamma = gamma;
    c->p3_job.rms_out = norm_out;
    c->p3_job.rms_inv = inv;
    c->p3_job.prep_in = norm_out;
    c->p3_job.prep_vtcm_dst = c->vtcm_base + act_off_v;
    c->p3_job.prep_K = n;
    c->p3_job.prep_cls = cls;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    sc3_p3_run_rmsnorm_prep_work(&c->p3_job, SC3_P3_NWORKERS);
    sc3_main_hvx_exit(c);
    uint64_t wt0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c)) {
        if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -90;
    }
    int pbad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    if (pbad != 0) return pbad;
    c->last_act_mode = target_mode;
    c->last_act_K = n;
    c->last_act_off_v = act_off_v;
    c->last_ascf = 0.0f;
    c->last_asc_bits = 0u;
    return 0;
}
#endif
static int sc3_locked_rmsnorm(const float *x, const float *gamma, float *out,
                              uint32_t n, float eps) {
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != 0) {
        FARF(ERROR, "sc3s2 hvx lock rmsnorm rc=%d", lrc);
        return -90;
    }
    elem_rmsnorm(x, gamma, out, n, eps);
    qurt_hvx_unlock();
    return 0;
}
static int sc3_locked_qknorm_rope(
#ifdef SC3_P3_W3
                                  struct sc3_ctx *c,
#endif
                                  const float *qpre, const float *kpre,
                                  const float *qgamma, const float *kgamma,
                                  float *qn, float *kn, float *q, float *k,
                                  const float *ct, const float *st, float eps) {
#ifdef SC3_P3_W3
    if (c->pool_created == SC3_P3_NWORKERS) {
        c->p3_job.job_kind = 4u;
        c->p3_job.qk_qpre = qpre; c->p3_job.qk_kpre = kpre;
        c->p3_job.qk_qgamma = qgamma; c->p3_job.qk_kgamma = kgamma;
        c->p3_job.qk_qn = qn; c->p3_job.qk_kn = kn;
        c->p3_job.qk_q = q; c->p3_job.qk_k = k;
        c->p3_job.qk_ct = ct; c->p3_job.qk_st = st;
        c->p3_job.qk_eps = eps;
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            sc3_p3_run_qknorm_work(&c->p3_job, SC3_P3_NWORKERS);
            sc3_main_hvx_exit(c);
        } else return -90;
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -90;
        }
        return atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }
#endif
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != 0) {
        FARF(ERROR, "sc3s2 hvx lock qknorm rc=%d", lrc);
        return -90;
    }
    for (uint32_t h = 0; h < SC3_N_HEAD; h++)
        elem_rmsnorm(qpre + h * SC3_HEAD_DIM, qgamma, qn + h * SC3_HEAD_DIM, SC3_HEAD_DIM, eps);
    for (uint32_t h = 0; h < SC3_N_KV_HEAD; h++)
        elem_rmsnorm(kpre + h * SC3_HEAD_DIM, kgamma, kn + h * SC3_HEAD_DIM, SC3_HEAD_DIM, eps);
    memcpy(q, qn, (size_t)SC3_D_MODEL * sizeof(float));
    memcpy(k, kn, (size_t)SC3_N_KV_HEAD * SC3_HEAD_DIM * sizeof(float));
    elem_rope_apply_table(q, SC3_N_HEAD, SC3_HEAD_DIM, ct, st);
    elem_rope_apply_table(k, SC3_N_KV_HEAD, SC3_HEAD_DIM, ct, st);
    qurt_hvx_unlock();
    return 0;
}
static int sc3_locked_kv_append_all(struct sc3_ctx *c, uint32_t layer, uint32_t pos,
                                    const float *k, const float *v) {
#ifdef SC3_P3_W4
    if (c->pool_created == SC3_P3_NWORKERS) {
        c->p3_job.job_kind = 5u;
        c->p3_job.kv_layer = layer;
        c->p3_job.kv_pos = pos;
        c->p3_job.kv_k = k;
        c->p3_job.kv_v = v;
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            sc3_p3_run_kv_append_work(c, &c->p3_job, SC3_P3_NWORKERS);
            sc3_main_hvx_exit(c);
        } else {
            atomic_store_explicit(&c->pool_bad, -90, memory_order_release);
        }
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -70;
        }
        int pbad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
        if (pbad != 0) return pbad;
        const struct sc3_header *hdr = c->hdr;
        struct sc3_kv_block *tab = (struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
        const uint32_t blk = pos / SC3_KV_BLOCK_TOKENS;
        const uint32_t bit = 1u << (pos - blk * SC3_KV_BLOCK_TOKENS);
        for (uint32_t kv = 0; kv < SC3_N_KV_HEAD; kv++) {
            uint32_t idx = (layer * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD + blk;
            tab[idx].bitmap |= bit;
#ifdef SC3_M6_KV_Q8
            qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)&tab[idx] & ~(uintptr_t)127), 128,
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
        }
#ifndef SC3_M6_KV_Q8
        uint32_t base_idx = (layer * SC3_N_KV_HEAD) * SC3_KV_BLOCKS_PER_HEAD;
        qurt_mem_cache_clean((qurt_addr_t)&tab[base_idx],
                             (qurt_size_t)(SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD * sizeof(struct sc3_kv_block)),
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
        return 0;
    }
#endif
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != 0) {
        FARF(ERROR, "sc3s2 hvx lock kvappend rc=%d", lrc);
        return -90;
    }
    int rc = 0;
    for (uint32_t kv = 0; kv < SC3_N_KV_HEAD; kv++) {
        rc = sc3_kv_append(c, layer, kv, pos, k + kv * SC3_HEAD_DIM, v + kv * SC3_HEAD_DIM);
        if (rc) break;
    }
    qurt_hvx_unlock();
    return rc;
}
#if defined(SC3_P3_PF_STAGE3_CONV_HVX)
/* Phase-1B pooled fused stage3 dispatch (prefill only; caller ensures
 * pool_created == SC3_P3_NWORKERS and the main HVX lock is held, as in
 * the kind-4/5 pooled paths). One kind-13 generation replaces the
 * kind-4 + kind-5 generations: workers widen their own Q/K/V head
 * slices, run the verbatim qknorm/rope bodies, and append KV with the
 * verbatim impl; the coordinator bitmap/clean tail below is the
 * verbatim pooled kind-5 tail. Serial fallback lives at the prefill
 * call site (original widen loops + locked kind-4/5 calls). */
static int sc3_locked_stage3_fused(struct sc3_ctx *c, uint32_t layer, uint32_t pos,
                                   const uint16_t *q_f16, const uint16_t *k_f16,
                                   const uint16_t *v_f16,
                                   const float *qgamma, const float *kgamma,
                                   float *qn, float *kn, float *q, float *k,
                                   const float *ct, const float *st, float eps) {
    c->p3_job.job_kind = 13u;
    c->p3_job.qk_qgamma = qgamma; c->p3_job.qk_kgamma = kgamma;
    c->p3_job.qk_qn = qn; c->p3_job.qk_kn = kn;
    c->p3_job.qk_q = q; c->p3_job.qk_k = k;
    c->p3_job.qk_ct = ct; c->p3_job.qk_st = st;
    c->p3_job.qk_eps = eps;
    c->p3_job.s3_q_f16 = q_f16; c->p3_job.s3_k_f16 = k_f16; c->p3_job.s3_v_f16 = v_f16;
    c->p3_job.s3_layer = layer; c->p3_job.s3_pos = pos;
    c->p3_job.s3_comp = c->pf_swiglu_comp;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    c->pf_s3_windows++;
    if (sc3_main_hvx_enter(c) == 0) {
        sc3_p3_run_pf_stage3_work(c, &c->p3_job, SC3_P3_NWORKERS);
        sc3_main_hvx_exit(c);
    } else {
        atomic_store_explicit(&c->pool_bad, -90, memory_order_release);
    }
    uint64_t wt0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c)) {
        if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -70;
    }
    int pbad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    if (pbad != 0) return pbad;
    const struct sc3_header *hdr = c->hdr;
    struct sc3_kv_block *tab = (struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
    const uint32_t blk = pos / SC3_KV_BLOCK_TOKENS;
    const uint32_t bit = 1u << (pos - blk * SC3_KV_BLOCK_TOKENS);
    for (uint32_t kv = 0; kv < SC3_N_KV_HEAD; kv++) {
        uint32_t idx = (layer * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD + blk;
        tab[idx].bitmap |= bit;
#ifdef SC3_M6_KV_Q8
        qurt_mem_cache_clean((qurt_addr_t)((uintptr_t)&tab[idx] & ~(uintptr_t)127), 128,
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
    }
#ifndef SC3_M6_KV_Q8
    uint32_t base_idx = (layer * SC3_N_KV_HEAD) * SC3_KV_BLOCKS_PER_HEAD;
    qurt_mem_cache_clean((qurt_addr_t)&tab[base_idx],
                         (qurt_size_t)(SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD * sizeof(struct sc3_kv_block)),
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
    return 0;
}
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH)
/* Phase-2 pooled M-batched stage3 dispatch (prefill only; caller ensures
 * pool_created == SC3_P3_NWORKERS, the main HVX lock is held and the
 * q-tile guard passed, as in the kind-13 path). One kind-14 generation
 * per layer replaces 2*M kind generations (1792 -> 28 per p32 packet in
 * the fused count: 896 kind-13 gens -> 28). Frozen failure tiers
 * (retained -90/-70 semantics of the validated kind-13 dispatcher):
 * tier A pre-dispatch guards never reach here (call-site fallback);
 * main-enter failure -> pool_bad=-90 (retained); mid-gen done-timeout
 * (384M-tick spin) -> -70 and pool_bad propagates, packet aborts after
 * the caller's unlock+quiesce proves workers stopped (quiesce-proof;
 * no recompute on live writers inside a caller-owned window).
 * Coordinator tail (ordered append-all -> clean -> attend): plane-block
 * RANGE cleans once per kv-head/plane over the touched blocks (128B-line
 * cleans only as the non-contiguous fallback), bitmap bits for all M
 * tokens set once per kv-head/block and the touched entry lines cleaned
 * once per kv-head. */
static int sc3_locked_stage3_mb(struct sc3_ctx *c, uint32_t layer, uint32_t pos0,
                                uint32_t M,
                                const uint16_t *q_f16, const uint16_t *k_f16,
                                const uint16_t *v_f16,
                                const float *qgamma, const float *kgamma,
                                float *qtile, float *k_tok,
                                const float *trig, float eps) {
    c->p3_job.job_kind = 14u;
    c->p3_job.qk_qgamma = qgamma; c->p3_job.qk_kgamma = kgamma;
    c->p3_job.qk_qn = NULL; c->p3_job.qk_kn = NULL;
    c->p3_job.qk_q = qtile; c->p3_job.qk_k = k_tok;
    c->p3_job.qk_ct = NULL; c->p3_job.qk_st = NULL;
    c->p3_job.qk_eps = eps;
    c->p3_job.s3_q_f16 = q_f16; c->p3_job.s3_k_f16 = k_f16; c->p3_job.s3_v_f16 = v_f16;
    c->p3_job.s3_layer = layer; c->p3_job.s3_pos = pos0;
    c->p3_job.s3_comp = c->pf_swiglu_comp;
    c->p3_job.mb_trig = trig;
    c->p3_job.mb_qtile = qtile;
    c->p3_job.mb_pos0 = pos0;
    c->p3_job.mb_m = M;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    c->pf_mb_windows++;
#if defined(SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT)
    /* NC-MB2 injection: abandon the done wait as if the 384M-tick spin
     * timed out mid-gen (workers may still be writing); tier B is the
     * -70 return here + the caller's unlock/quiesce stop-proof. */
    if (c->pf_mb_force_timeout != 0u) return -70;
#endif
    if (sc3_main_hvx_enter(c) == 0) {
        sc3_p3_run_pf_mb_work(c, &c->p3_job, SC3_P3_NWORKERS);
        sc3_main_hvx_exit(c);
    } else {
        atomic_store_explicit(&c->pool_bad, -90, memory_order_release);
    }
    uint64_t wt0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c)) {
        if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -70;
    }
    int pbad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    if (pbad != 0) return pbad;
    const struct sc3_header *hdr = c->hdr;
    struct sc3_kv_block *tab = (struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
    const uint32_t blk0 = pos0 / SC3_KV_BLOCK_TOKENS;
    const uint32_t blk1 = (pos0 + M - 1u) / SC3_KV_BLOCK_TOKENS;
    if (M == 0u || blk1 >= SC3_KV_BLOCKS_PER_HEAD) return -70;
    const uint32_t nb = blk1 - blk0 + 1u;
    for (uint32_t kv = 0; kv < SC3_N_KV_HEAD; kv++) {
        const uint32_t idx0 = (layer * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD + blk0;
        for (uint32_t b = 0; b < nb; b++) {
            const uint32_t blk = blk0 + b;
            const uint32_t lo = blk * SC3_KV_BLOCK_TOKENS;
            const uint32_t t_lo = (pos0 > lo) ? (pos0 - lo) : 0u;
            const uint32_t hi_pos = pos0 + M - 1u;
            const uint32_t t_hi = (hi_pos < lo + SC3_KV_BLOCK_TOKENS - 1u)
                                    ? (hi_pos - lo) : (SC3_KV_BLOCK_TOKENS - 1u);
            const uint32_t cnt = t_hi - t_lo + 1u;
            const uint32_t mask = ((cnt >= 32u) ? 0xFFFFFFFFu : ((1u << cnt) - 1u)) << t_lo;
            tab[idx0 + b].bitmap |= mask;
            if (tab[idx0 + b].layer != layer || tab[idx0 + b].kv_head != kv ||
                tab[idx0 + b].pos_lo != lo)
                return -70;
        }
        const uint64_t k0off = tab[idx0].k_plane_off;
        const uint64_t v0off = tab[idx0].v_plane_off;
        int kcont = 1, vcont = 1;
        for (uint32_t b = 0; b < nb; b++) {
            if (tab[idx0 + b].k_plane_off != k0off + (uint64_t)b * SC3_KV_BLOCK_BYTES) kcont = 0;
            if (tab[idx0 + b].v_plane_off != v0off + (uint64_t)b * SC3_KV_BLOCK_BYTES) vcont = 0;
        }
        if (kcont) {
            qurt_mem_cache_clean((qurt_addr_t)(SC3_S_PTR(c, k0off)),
                                 (qurt_size_t)((uint64_t)nb * SC3_KV_BLOCK_BYTES),
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        } else {
            for (uint32_t b = 0; b < nb; b++)
                qurt_mem_cache_clean((qurt_addr_t)(SC3_S_PTR(c, tab[idx0 + b].k_plane_off)),
                                     (qurt_size_t)SC3_KV_BLOCK_BYTES,
                                     QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        }
        if (vcont) {
            qurt_mem_cache_clean((qurt_addr_t)(SC3_S_PTR(c, v0off)),
                                 (qurt_size_t)((uint64_t)nb * SC3_KV_BLOCK_BYTES),
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        } else {
            for (uint32_t b = 0; b < nb; b++)
                qurt_mem_cache_clean((qurt_addr_t)(SC3_S_PTR(c, tab[idx0 + b].v_plane_off)),
                                     (qurt_size_t)SC3_KV_BLOCK_BYTES,
                                     QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        }
        {
            const uintptr_t ls = (uintptr_t)&tab[idx0] & ~(uintptr_t)127;
            const uintptr_t le = (uintptr_t)&tab[idx0 + nb - 1u] + sizeof(struct sc3_kv_block);
            qurt_mem_cache_clean((qurt_addr_t)ls,
                                 (qurt_size_t)(((le - ls) + 127u) & ~(uintptr_t)127),
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        }
    }
    return 0;
}
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH)
/* Phase-3 pooled shared-KV batched attention dispatch (prefill
 * only; caller ensures pool_created == SC3_P3_NWORKERS, the main
 * HVX lock is held, Phase-2 append-all + batched cleans have run,
 * and the single-superblock guard pos0+M<=64 passed). One kind-15
 * generation per layer replaces M kind-1 generations (896 -> 28
 * per p32 packet); each KV-head task pushes the resident
 * superblock once (DMA 49.5 -> 2.06 MB, pushes 14,336 -> 448
 * DERIVED). Frozen failure tiers mirror kind 14 (retained
 * -90/-70 semantics): tier A pre-dispatch guards never reach here
 * (call-site fallback); main-enter failure -> pool_bad=-90;
 * mid-gen done-timeout (384M-tick spin) -> -70, packet aborts
 * after the caller's unlock+quiesce stop-proof. */
static int sc3_locked_stage3_ab(struct sc3_ctx *c, uint32_t layer, uint32_t pos0,
                                uint32_t M, const float *qtile, float *attn_tile,
                                uint16_t *a_f16) {
    c->p3_job.job_kind = 15u;
    c->p3_job.ab_qtile = qtile;
    c->p3_job.ab_attn_tile = attn_tile;
#if defined(SC3_P3_PF_STAGE3_ABPACK)
    c->p3_job.ab_a_f16 = a_f16;
#else
    (void)a_f16;
#endif
    c->p3_job.ab_layer = layer;
    c->p3_job.ab_pos0 = pos0;
    c->p3_job.ab_m = M;
    atomic_store_explicit(&c->pool_next, 0, memory_order_release);
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    c->pf_ab_windows++;
#if defined(SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT)
    /* NC-AB2 injection: abandon the done wait as if the 384M-tick
     * spin timed out mid-gen (workers may still be writing);
     * tier B is the -70 return here + caller unlock/quiesce. */
    if (c->pf_ab_force_timeout != 0u) return -70;
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT)
    /* NC-PK2 injection (ABPACK tier-B twin of NC-AB2): abandon the
     * done wait as if the 384M-tick spin timed out mid-gen; tier B
     * is the -70 return here + caller unlock/quiesce. Separate flag
     * so the ABPACK-off mid flavor cannot trip it. */
    if (c->pf_abpack_force_timeout != 0u) return -70;
#endif
    if (sc3_main_hvx_enter(c) == 0) {
#ifdef SC3_M6_KV_Q8
        sc3_p3_run_pf_ab_work(c, &c->p3_job, c->ring,
                              c->vtcm_base + (uint64_t)SC3_P3_NWORKERS * 49152u);
#endif
        sc3_main_hvx_exit(c);
    } else {
        atomic_store_explicit(&c->pool_bad, -90, memory_order_release);
    }
    uint64_t wt0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c)) {
        if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -70;
    }
    int pbad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    if (pbad != 0) return pbad;
    c->last_act_mode = 0u;
    return 0;
}
#endif
static int sc3_locked_attention(struct sc3_ctx *c, uint32_t layer, uint32_t pos,
                                const float *q, float *attn) {
#ifdef SC3_P3_W2_ATTN
    if (c->pool_created == SC3_P3_NWORKERS) {
#ifdef SC3_M6_KV_Q8
        const uint64_t attn_scr_stride = 49152ull;
#elif defined(SC3_M6_ATTN)
        const uint64_t attn_scr_stride = 32768ull;
#else
        const uint64_t attn_scr_stride = 16384ull;
#endif
        if ((uint64_t)(SC3_P3_NWORKERS + 1u) * attn_scr_stride > (uint64_t)c->vtcm_size)
            return -61;
        c->p3_job.job_kind = 1u;
        c->p3_job.attn_layer = layer;
        c->p3_job.attn_pos = pos;
        c->p3_job.attn_q = q;
        c->p3_job.attn_out = attn;
        atomic_store_explicit(&c->pool_next, 0, memory_order_release);
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            sc3_p3_run_attn_work(c, &c->p3_job, c->ring,
                                 c->vtcm_base + (uint64_t)SC3_P3_NWORKERS * attn_scr_stride);
            sc3_main_hvx_exit(c);
        } else {
            atomic_store_explicit(&c->pool_bad, -90, memory_order_release);
        }
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -64;
        }
        c->last_act_mode = 0u;
        return atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }
#endif
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != 0) {
        FARF(ERROR, "sc3s2 hvx lock attention rc=%d", lrc);
        return -90;
    }
    int rc = sc3_attention_grouped(c, layer, pos, q, attn);
    qurt_hvx_unlock();
#ifdef SC3_P3_W2
    c->last_act_mode = 0u;
#endif
    return rc;
}
static int sc3_locked_swiglu(
#ifdef SC3_P3_W3
                             struct sc3_ctx *c,
#endif
                             const float *gate, const float *up, float *swi, uint32_t n) {
#ifdef SC3_P3_W3
    if (c->pool_created == SC3_P3_NWORKERS && (n % (SC3_P3_NTHREADS * 32u)) == 0u) {
        c->p3_job.job_kind = 3u;
        c->p3_job.swi_gate = gate; c->p3_job.swi_up = up;
        c->p3_job.swi_out = swi; c->p3_job.swi_n = n;
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            sc3_p3_run_swiglu_work(&c->p3_job, SC3_P3_NWORKERS);
            sc3_main_hvx_exit(c);
        } else return -90;
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -90;
        }
        return atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }
#endif
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != 0) {
        FARF(ERROR, "sc3s2 hvx lock swiglu rc=%d", lrc);
        return -90;
    }
    elem_swiglu(gate, up, swi, n);
    qurt_hvx_unlock();
    return 0;
}
static int sc3_compute_token(struct sc3_ctx *c, uint32_t token, uint32_t pos,
#ifdef SC3_P3_LIVE
                             int live_emb,
#endif
                             uint32_t *argmax_out, uint32_t *logits_off_out) {
    (void)token;
    const struct sc3_header *hdr = c->hdr;
    uint8_t *S = c->s_base;
    uint32_t eps_bits = hdr->eps_bits;
    float eps;
    memcpy(&eps, &eps_bits, 4);
    float *x = (float *)(SC3_S_AT(S, c, hdr->x_off));
    float *stage_emb = (float *)(SC3_S_AT(S, c, hdr->stage_emb_off));
    const float *zero_ptr = (const float *)(SC3_S_AT(S, c, hdr->zero_off));
    const float *zero6144 = (const float *)(SC3_S_AT(S, c, hdr->raw_act_f32_off));
    const float *trig = (const float *)(SC3_S_AT(S, c, hdr->trig_off));
#ifndef SC3_P3_OPT
    sc3_cache_flush_all();
#endif
#ifdef SC3_P3_POOL
    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
    for (uint32_t wi = 0; wi < c->pool_created; wi++)
        (void)qurt_sem_up(&c->pool_go[wi]);
#endif
#ifdef SC3_P3_W2
    c->last_act_mode = 0u;
    c->last_act_K = 0u;
    c->last_act_off_v = 0u;
#endif
#ifdef SC3_P3_PROF
    memset(c->prof, 0, sizeof(c->prof));
    uint64_t tot0 = HAP_perf_get_qtimer_count();
#endif
    int rc = 0;
#ifdef SC3_P3_W6
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) { rc = -90; goto p3_out; }
    c->main_hvx_locked = 1;
#endif
#ifdef SC3_P3_LIVE
    if (live_emb) {
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)stage_emb, 8192u,
                             QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        memcpy(x, stage_emb, 8192u);
    } else {
        memcpy(stage_emb, SC3_S_AT(S, c, hdr->rowcache_off + (size_t)pos * 8192u), 8192u);
        memcpy(x, SC3_S_AT(S, c, hdr->rowcache_off + (size_t)pos * 8192u), 8192u);
    }
#else
    memcpy(stage_emb, SC3_S_AT(S, c, hdr->rowcache_off + (size_t)pos * 8192u), 8192u);
    memcpy(x, SC3_S_AT(S, c, hdr->rowcache_off + (size_t)pos * 8192u), 8192u);
#endif
    const float *cur = x;
    for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
        uint8_t *base = SC3_S_AT(S, c, hdr->stage_off + (size_t)L * SC3_STAGE_LAYER_BYTES);
        float *xn   = (float *)(base + SC3_STG_XN);
        float *xn2  = (float *)(base + SC3_STG_XN2);
        float *x1   = (float *)(base + SC3_STG_X1);
        float *x2   = (float *)(base + SC3_STG_X2);
        float *q    = (float *)(base + SC3_STG_Q);
        float *k    = (float *)(base + SC3_STG_K);
        float *v    = (float *)(base + SC3_STG_V);
        float *attn = (float *)(base + SC3_STG_ATTN);
        float *gate = (float *)(base + SC3_STG_GATE);
        float *up   = (float *)(base + SC3_STG_UP);
        float *swi  = (float *)(base + SC3_STG_SWI);
        float *qpre = (float *)(base + SC3_STG_QPRE);
        float *qn   = (float *)(base + SC3_STG_QN);
        float *kpre = (float *)(base + SC3_STG_KPRE);
        float *kn   = (float *)(base + SC3_STG_KN);
        const float *attn_norm = (const float *)(c->w_base + hdr->attn_norm_off[L]);
        const float *ffn_norm  = (const float *)(c->w_base + hdr->ffn_norm_off[L]);
        const float *q_gamma   = (const float *)(c->w_base + hdr->q_norm_off[L]);
        const float *k_gamma   = (const float *)(c->w_base + hdr->k_norm_off[L]);
#ifdef SC3_P3_W6
#ifdef SC3_P3_PROF
        { uint64_t _p0 = HAP_perf_get_qtimer_count();
          rc = sc3_fused_rmsnorm_prep(c, cur, attn_norm, xn, SC3_D_MODEL, eps, SC3_PREP_MODE(hdr, SC3_DESC_L(L, SC3_DK_Q), SC3_MODE_Q40_ACTB));
          c->prof[7] += HAP_perf_get_qtimer_count() - _p0; }
#else
        rc = sc3_fused_rmsnorm_prep(c, cur, attn_norm, xn, SC3_D_MODEL, eps, SC3_PREP_MODE(hdr, SC3_DESC_L(L, SC3_DK_Q), SC3_MODE_Q40_ACTB));
#endif
        if (rc) goto p3_out;
        {
            const uint32_t qkv_d[3] = {
                SC3_DESC_L(L, SC3_DK_Q), SC3_DESC_L(L, SC3_DK_K), SC3_DESC_L(L, SC3_DK_V)
            };
            const float *const qkv_r[3] = { zero_ptr, zero_ptr, zero_ptr };
            float *const qkv_o[3] = { qpre, kpre, v };
            rc = sc3_gemv_fused_multi(c, 3u, qkv_d, xn, qkv_r, qkv_o, 1, 1);
            if (rc) goto p3_out;
        }
#else
#ifdef SC3_P3_PROF
        { uint64_t _p0 = HAP_perf_get_qtimer_count();
          rc = sc3_locked_rmsnorm(cur, attn_norm, xn, SC3_D_MODEL, eps);
          c->prof[7] += HAP_perf_get_qtimer_count() - _p0; }
#else
        rc = sc3_locked_rmsnorm(cur, attn_norm, xn, SC3_D_MODEL, eps);
#endif
        if (rc) goto p3_out;
#ifdef SC3_P3_W4
        {
            const uint32_t qkv_d[3] = {
                SC3_DESC_L(L, SC3_DK_Q), SC3_DESC_L(L, SC3_DK_K), SC3_DESC_L(L, SC3_DK_V)
            };
            const float *const qkv_r[3] = { zero_ptr, zero_ptr, zero_ptr };
            float *const qkv_o[3] = { qpre, kpre, v };
            rc = sc3_gemv_fused_multi(c, 3u, qkv_d, xn, qkv_r, qkv_o);
            if (rc) goto p3_out;
        }
#else
        rc = sc3_gemv_counted(c, SC3_DESC_L(L, SC3_DK_Q), xn, zero_ptr, qpre, 0);
        if (rc) goto p3_out;
        rc = sc3_gemv_counted(c, SC3_DESC_L(L, SC3_DK_K), xn, zero_ptr, kpre, 1);
        if (rc) goto p3_out;
        rc = sc3_gemv_counted(c, SC3_DESC_L(L, SC3_DK_V), xn, zero_ptr, v, 1);
        if (rc) goto p3_out;
#endif
#endif
#ifndef SC3_P3_OPT
        sc3_cache_flush_all();
#endif
        {
            const float *ct = trig + (size_t)pos * SC3_HEAD_DIM;
            const float *st = ct + SC3_HEAD_DIM / 2u;
#ifdef SC3_P3_PROF
            uint64_t _p0 = HAP_perf_get_qtimer_count();
            rc = sc3_locked_qknorm_rope(
#ifdef SC3_P3_W3
                c,
#endif
                qpre, kpre, q_gamma, k_gamma, qn, kn, q, k, ct, st, eps);
            c->prof[8] += HAP_perf_get_qtimer_count() - _p0;
#else
            rc = sc3_locked_qknorm_rope(
#ifdef SC3_P3_W3
                c,
#endif
                qpre, kpre, q_gamma, k_gamma, qn, kn, q, k, ct, st, eps);
#endif
            if (rc) goto p3_out;
        }
#ifndef SC3_P3_OPT
        sc3_cache_flush_all();
#endif
#ifdef SC3_P3_PROF
        { uint64_t _p0 = HAP_perf_get_qtimer_count();
          rc = sc3_locked_kv_append_all(c, L, pos, k, v);
          c->prof[9] += HAP_perf_get_qtimer_count() - _p0; }
#else
        rc = sc3_locked_kv_append_all(c, L, pos, k, v);
#endif
        if (rc) goto p3_out;
#ifndef SC3_P3_OPT
        sc3_cache_flush_all();
#endif
#ifdef SC3_P3_PROF
        { uint64_t _p0 = HAP_perf_get_qtimer_count();
          rc = sc3_locked_attention(c, L, pos, q, attn);
          c->prof[10] += HAP_perf_get_qtimer_count() - _p0; }
#else
        rc = sc3_locked_attention(c, L, pos, q, attn);
#endif
        if (rc) goto p3_out;
#ifndef SC3_P3_OPT
        sc3_cache_flush_all();
#endif
        rc = sc3_gemv_counted(c, SC3_DESC_L(L, SC3_DK_O), attn, cur, x1, 0);
        if (rc) goto p3_out;
#ifdef SC3_P3_W6
#ifdef SC3_P3_PROF
        { uint64_t _p0 = HAP_perf_get_qtimer_count();
          rc = sc3_fused_rmsnorm_prep(c, x1, ffn_norm, xn2, SC3_D_MODEL, eps, SC3_PREP_MODE(hdr, SC3_DESC_L(L, SC3_DK_GATE), SC3_MODE_Q40_ACTB));
          c->prof[7] += HAP_perf_get_qtimer_count() - _p0; }
#else
        rc = sc3_fused_rmsnorm_prep(c, x1, ffn_norm, xn2, SC3_D_MODEL, eps, SC3_PREP_MODE(hdr, SC3_DESC_L(L, SC3_DK_GATE), SC3_MODE_Q40_ACTB));
#endif
        if (rc) goto p3_out;
        {
            const uint32_t gu_d[3] = {
                SC3_DESC_L(L, SC3_DK_GATE), SC3_DESC_L(L, SC3_DK_UP), 0u
            };
            const float *const gu_r[3] = { zero6144, zero6144, NULL };
            float *const gu_o[3] = { gate, up, NULL };
            rc = sc3_gemv_fused_multi(c, 2u, gu_d, xn2, gu_r, gu_o, 1, 1);
            if (rc) goto p3_out;
        }
#else
#ifdef SC3_P3_PROF
        { uint64_t _p0 = HAP_perf_get_qtimer_count();
          rc = sc3_locked_rmsnorm(x1, ffn_norm, xn2, SC3_D_MODEL, eps);
          c->prof[7] += HAP_perf_get_qtimer_count() - _p0; }
#else
        rc = sc3_locked_rmsnorm(x1, ffn_norm, xn2, SC3_D_MODEL, eps);
#endif
        if (rc) goto p3_out;
#ifdef SC3_P3_W4
        {
            const uint32_t gu_d[3] = {
                SC3_DESC_L(L, SC3_DK_GATE), SC3_DESC_L(L, SC3_DK_UP), 0u
            };
            const float *const gu_r[3] = { zero6144, zero6144, NULL };
            float *const gu_o[3] = { gate, up, NULL };
            rc = sc3_gemv_fused_multi(c, 2u, gu_d, xn2, gu_r, gu_o);
            if (rc) goto p3_out;
        }
#else
        rc = sc3_gemv_counted(c, SC3_DESC_L(L, SC3_DK_GATE), xn2, zero6144, gate, 0);
        if (rc) goto p3_out;
        rc = sc3_gemv_counted(c, SC3_DESC_L(L, SC3_DK_UP), xn2, zero6144, up, 1);
        if (rc) goto p3_out;
#endif
#endif
#ifndef SC3_P3_OPT
        sc3_cache_flush_all();
#endif
#ifdef SC3_P3_W6
        {
#ifdef SC3_P3_PROF
            uint64_t _p0 = HAP_perf_get_qtimer_count();
#endif
            const uint32_t dmode = hdr->desc[SC3_DESC_L(L, SC3_DK_DOWN)].mode;
#ifdef SC3_FMT_DESC
            const uint32_t fmt = SC3_FMT_DESC(dmode), dcls = fmt ? 30u : sc3_cls_of(dmode);
            const struct sc3_qk_map map = fmt ? sc3_qk_map_of(dmode, SC3_FFN_DIM) : (struct sc3_qk_map){ 0, 0, 0 };
            if (fmt && (map.need == 0u || map.need > c->vtcm_size)) { rc = -42; goto p3_out; }
            const uint64_t nb = SC3_FFN_DIM / 256ull, ppb = fmt ? 0ull : gemv_kernels_ppb_for(dmode);
            const uint64_t act_off_v = fmt ? map.act_off : sc3_align128((uint64_t)c->nth * (gemv_kernels_wbuf_bytes_for(dmode, nb, 256u, ppb, 0, 0) + gemv_kernels_sbuf_bytes_for(dmode, nb, 256u, ppb, 0, 0)));
            c->p3_job.prep_mode = dmode;
            c->p3_job.prep_err = &c->pool_bad;
#else
            const uint32_t dcls = sc3_cls_of(dmode);
            const uint64_t nb = SC3_FFN_DIM / 256ull;
            const uint64_t ppb = gemv_kernels_ppb_for(dmode);
            const uint64_t wb = gemv_kernels_wbuf_bytes_for(dmode, nb, 256u, ppb, 0, 0);
            const uint64_t sb = gemv_kernels_sbuf_bytes_for(dmode, nb, 256u, ppb, 0, 0);
            const uint64_t act_off_v = sc3_align128((uint64_t)c->nth * (wb + sb));
#endif
            c->p3_job.job_kind = 8u;
            c->p3_job.swi_gate = gate; c->p3_job.swi_up = up;
            c->p3_job.swi_out = swi; c->p3_job.swi_n = SC3_FFN_DIM;
            c->p3_job.prep_in = swi;
            c->p3_job.prep_vtcm_dst = c->vtcm_base + act_off_v;
            c->p3_job.prep_K = SC3_FFN_DIM;
            c->p3_job.prep_cls = dcls;
            atomic_store_explicit(&c->pool_done, 0, memory_order_release);
            atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
            (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
            sc3_p3_run_swiglu_prep_work(&c->p3_job, SC3_P3_NWORKERS);
            uint64_t wt0 = HAP_perf_get_qtimer_count();
            while (SC3_POOL_WAITING(c)) {
                if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { rc = -90; goto p3_out; }
            }
            rc = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
            if (rc) goto p3_out;
            c->last_act_mode = dmode;
            c->last_act_K = SC3_FFN_DIM;
            c->last_act_off_v = act_off_v;
            c->last_ascf = 0.0f;
            c->last_asc_bits = 0u;
#ifdef SC3_P3_PROF
            c->prof[11] += HAP_perf_get_qtimer_count() - _p0;
#endif
        }
        rc = sc3_gemv_counted(c, SC3_DESC_L(L, SC3_DK_DOWN), swi, x1, x2, 1);
        if (rc) goto p3_out;
#else
#ifdef SC3_P3_PROF
        { uint64_t _p0 = HAP_perf_get_qtimer_count();
          rc = sc3_locked_swiglu(
#ifdef SC3_P3_W3
              c,
#endif
              gate, up, swi, SC3_FFN_DIM);
          c->prof[11] += HAP_perf_get_qtimer_count() - _p0; }
#else
        rc = sc3_locked_swiglu(
#ifdef SC3_P3_W3
            c,
#endif
            gate, up, swi, SC3_FFN_DIM);
#endif
        if (rc) goto p3_out;
        rc = sc3_gemv_counted(c, SC3_DESC_L(L, SC3_DK_DOWN), swi, x1, x2, 0);
        if (rc) goto p3_out;
#endif
        cur = x2;
    }
    {
        float *xfin = (float *)(SC3_S_AT(S, c, hdr->xfin_off));
        const float *out_norm = (const float *)(c->w_base + hdr->out_norm_off);
        uint32_t slot = pos & 1u;
        uint32_t loff = hdr->logits_off + slot * (SC3_VOCAB * 4u);
        float *logits = (float *)(SC3_S_AT(S, c, loff));
#ifdef SC3_P3_W6
#ifdef SC3_P3_PROF
        { uint64_t _p0 = HAP_perf_get_qtimer_count();
          rc = sc3_fused_rmsnorm_prep(c, cur, out_norm, xfin, SC3_D_MODEL, eps, SC3_PREP_MODE(c->hdr, SC3_DESC_HEAD_IDX, SC3_MODE_Q6K_ACTB));
          c->prof[7] += HAP_perf_get_qtimer_count() - _p0; }
#else
        rc = sc3_fused_rmsnorm_prep(c, cur, out_norm, xfin, SC3_D_MODEL, eps, SC3_PREP_MODE(c->hdr, SC3_DESC_HEAD_IDX, SC3_MODE_Q6K_ACTB));
#endif
        if (rc) goto p3_out;
        rc = sc3_gemv_counted(c, SC3_DESC_HEAD_IDX, xfin, NULL, logits, 1);
        if (rc) goto p3_out;
#else
#ifdef SC3_P3_PROF
        { uint64_t _p0 = HAP_perf_get_qtimer_count();
          rc = sc3_locked_rmsnorm(cur, out_norm, xfin, SC3_D_MODEL, eps);
          c->prof[7] += HAP_perf_get_qtimer_count() - _p0; }
#else
        rc = sc3_locked_rmsnorm(cur, out_norm, xfin, SC3_D_MODEL, eps);
#endif
        if (rc) goto p3_out;
        rc = sc3_gemv_counted(c, SC3_DESC_HEAD_IDX, xfin, NULL, logits, 0);
        if (rc) goto p3_out;
#endif
#ifdef SC3_P3_PROF
        uint64_t _am0 = HAP_perf_get_qtimer_count();
#endif
        uint32_t best = 0;
        float bestv = logits[0];
#ifdef SC3_P3_W2
        if (sc3_main_hvx_enter(c) == 0) {
            uint32_t init_i[32] __attribute__((aligned(128)));
            for (uint32_t k = 0; k < 32; k++) init_i[k] = k;
            HVX_Vector vmax = *(const HVX_Vector *)logits;
            HVX_Vector vidx = *(const HVX_Vector *)init_i;
            HVX_Vector vcur = vidx;
            HVX_Vector v32 = Q6_V_vsplat_R(32);
            const uint32_t nvec = SC3_VOCAB / 32u;
            for (uint32_t vi = 1; vi < nvec; vi++) {
                vcur = Q6_Vw_vadd_VwVw(vcur, v32);
                HVX_Vector v = *(const HVX_Vector *)(logits + vi * 32u);
                HVX_VectorPred gt = Q6_Q_vcmp_gt_VsfVsf(v, vmax);
                vmax = Q6_V_vmux_QVV(gt, v, vmax);
                vidx = Q6_V_vmux_QVV(gt, vcur, vidx);
            }
            float vals[32] __attribute__((aligned(128)));
            uint32_t idxs[32] __attribute__((aligned(128)));
            *(HVX_Vector *)vals = vmax;
            *(HVX_Vector *)idxs = vidx;
            sc3_main_hvx_exit(c);
            best = idxs[0]; bestv = vals[0];
            for (uint32_t k = 1; k < 32; k++) {
                if (vals[k] > bestv || (vals[k] == bestv && idxs[k] < best)) {
                    bestv = vals[k]; best = idxs[k];
                }
            }
        } else {
            for (uint32_t i = 1; i < SC3_VOCAB; i++) {
                if (logits[i] > bestv) { bestv = logits[i]; best = i; }
            }
        }
#else
        for (uint32_t i = 1; i < SC3_VOCAB; i++) {
            if (logits[i] > bestv) { bestv = logits[i]; best = i; }
        }
#endif
#ifdef SC3_P3_PROF
        c->prof[12] += HAP_perf_get_qtimer_count() - _am0;
#endif
        *argmax_out = best;
        *logits_off_out = loff;
    }
    rc = 0;
p3_out:
#ifdef SC3_P3_W6
    if (c->main_hvx_locked) {
        (void)qurt_hvx_unlock();
        c->main_hvx_locked = 0;
    }
#endif
#ifdef SC3_P3_PROF
    c->prof[13] = HAP_perf_get_qtimer_count() - tot0;
    memcpy(SC3_S_AT(S, c, hdr->raw_resid_off), c->prof, sizeof(c->prof));
#endif
#ifdef SC3_P3_POOL
    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
#endif
    return rc;
}

#ifdef SC3_M5_PREFILL
static inline uint16_t sc3_m5_f32_to_f16(float x) {
    union { __fp16 h; uint16_t u; } t;
    t.h = (__fp16)x;
    return t.u;
}
static inline float sc3_m5_fp16_to_f32(uint16_t u) {
    union { __fp16 h; uint16_t u; } t;
    t.u = u;
    return (float)t.h;
}
#if defined(SC3_P3_PF_SWIGLU_HVX)
/* Dev-only guarded prefill SwiGLU (default OFF). Scalar-indexed DDR FP32
 * sigmoid LUT built by the scalar elem_exp2_f32/elem_recip_f32 themselves,
 * inside the caller's slot-8 bracket on first use per packet; single
 * coordinator locked HVX widen/multiply/pack. NO vgather/vscatter anywhere
 * in this block (scalar fill carries an anti-vectorize pragma; the dev
 * gate also scans disassembly). Storage audit (pre-implementation):
 * stage planes end at attn_tok (stg+3710976+8192 = stg+3719168); the
 * 256 KiB table sits in the 638,976 B slack [stg+3719168, stg+4358144),
 * 128 B aligned at both ends, guarded at runtime against stage extent and
 * hdr->s_size, rebuilt per packet (decode reuses the range). */
#define SC3_PF_SIGTAB_OFF 3719168u
#define SC3_PF_SIGTAB_BYTES (65536u * 4u)
#define SC3_PF_SIGTAB_END_OFF (SC3_PF_SIGTAB_OFF + SC3_PF_SIGTAB_BYTES)
#define SC3_PF_SWIGLU_LOG2E 1.4426950408889634f
#ifndef SC3_PF_SWIGLU_COMP_DEFAULT
#define SC3_PF_SWIGLU_COMP_DEFAULT 0u
#endif
#define SC3_PF_FORCE_LOCK_FAIL 1u
#define SC3_PF_FORCE_TABLE_GUARD 2u
_Static_assert(SC3_PF_SIGTAB_END_OFF <= SC3_S_STAGE_BYTES, "sigtab must fit stage slack");
_Static_assert((SC3_PF_SIGTAB_OFF & 127u) == 0u, "sigtab 128B aligned");
_Static_assert((SC3_PF_SIGTAB_END_OFF & 127u) == 0u, "sigtab end 128B aligned");
__attribute__((noinline)) static uint16_t sc3_pf_swiglu_scalar1(uint16_t g, uint16_t u) {
    float gv = sc3_m5_fp16_to_f32(g);
    float uv = sc3_m5_fp16_to_f32(u);
    float sig = elem_recip_f32(1.0f + elem_exp2_f32(-gv * SC3_PF_SWIGLU_LOG2E));
    return sc3_m5_f32_to_f16(gv * sig * uv);
}
__attribute__((noinline)) static void sc3_pf_swiglu_scalar(const uint16_t *G, const uint16_t *U, uint16_t *A, uint32_t n) {
#pragma clang loop vectorize(disable)
    for (uint32_t i = 0; i < n; i++) A[i] = sc3_pf_swiglu_scalar1(G[i], U[i]);
}
__attribute__((noinline)) static void sc3_pf_swiglu_table_build(struct sc3_ctx *c, float *tab) {
#pragma clang loop vectorize(disable)
    for (uint32_t b = 0; b < 65536u; b++) {
        float gv = sc3_m5_fp16_to_f32((uint16_t)b);
        tab[b] = elem_recip_f32(1.0f + elem_exp2_f32(-gv * SC3_PF_SWIGLU_LOG2E));
    }
    c->pf_sig_built = 1u;
}
static float *sc3_pf_sigtab_ptr(struct sc3_ctx *c) {
    return (float *)(SC3_S_PTR(c, c->hdr->stage_off + SC3_PF_SIGTAB_OFF));
}
static inline void sc3_pf_barrier(void) { asm volatile("" ::: "memory"); }
/* Table range/offset/alignment guard evaluated BEFORE any table pointer
 * is formed by callers: returns 1 only if [stage_off+OFF, +BYTES) is
 * 128B-aligned, inside the stage region, and inside hdr/c->s_size. */
static int sc3_pf_sigtab_ok(struct sc3_ctx *c) {
    if (!c || !c->hdr || !c->s_base) return 0;
    uint64_t tab_off = (uint64_t)c->hdr->stage_off + SC3_PF_SIGTAB_OFF;
    uint64_t tab_end = tab_off + SC3_PF_SIGTAB_BYTES;
    uint64_t stage_end = (uint64_t)c->hdr->stage_off + SC3_S_STAGE_BYTES;
    if (tab_off < (uint64_t)c->hdr->stage_off) return 0;
    if ((tab_off & 127u) != 0u || (tab_end & 127u) != 0u) return 0;
    if (tab_end < tab_off || tab_end > stage_end) return 0;
    if (tab_end > (uint64_t)c->hdr->s_size || tab_end > c->s_size) return 0;
    return 1;
}
#if defined(SC3_P3_PF_STAGE3_MBATCH) || defined(SC3_P3_PF_STAGE3_AB_CHECK)
/* Phase-2 [M,.] q tile placement (entry-ticket audit, frozen): the
 * [32,2048] f32 tile (262,144 B) sits in the post-sigtab slack at
 * SC3_PF_SIGTAB_END_OFF (376,832 B free after the sigtab; 114,688 B
 * remain). No existing LAY/stage offset moves. Runtime guard evaluated
 * before any tile pointer is used by the batched path; guard failure
 * (incl. M>32) takes the verbatim per-token fallback (tier A). */
#define SC3_PF_MB_QTILE_OFF SC3_PF_SIGTAB_END_OFF
#define SC3_PF_MB_QTILE_MAXM 32u
#define SC3_PF_MB_QTILE_BYTES_MAX (SC3_PF_MB_QTILE_MAXM * SC3_D_MODEL * (uint32_t)sizeof(float))
_Static_assert(SC3_PF_MB_QTILE_BYTES_MAX == 262144u, "q tile must be [32,2048] f32");
_Static_assert((SC3_PF_MB_QTILE_OFF & 127u) == 0u, "q tile 128B aligned");
_Static_assert(SC3_PF_MB_QTILE_OFF + SC3_PF_MB_QTILE_BYTES_MAX <= SC3_S_STAGE_BYTES,
               "q tile must fit post-sigtab slack (no offset move allowed)");
static float *sc3_pf_mb_qtile_ptr(struct sc3_ctx *c) {
    return (float *)(SC3_S_PTR(c, c->hdr->stage_off + SC3_PF_MB_QTILE_OFF));
}
static int sc3_pf_mb_qtile_ok(struct sc3_ctx *c, uint32_t M) {
    if (!c || !c->hdr || !c->s_base) return 0;
    if (M == 0u || M > SC3_PF_MB_QTILE_MAXM) return 0;
    uint64_t tile_off = (uint64_t)c->hdr->stage_off + SC3_PF_MB_QTILE_OFF;
    uint64_t tile_end = tile_off + (uint64_t)M * SC3_D_MODEL * (uint64_t)sizeof(float);
    uint64_t stage_end = (uint64_t)c->hdr->stage_off + SC3_S_STAGE_BYTES;
    if ((tile_off & 127u) != 0u || (tile_end & 127u) != 0u) return 0;
    if (tile_end < tile_off || tile_end > stage_end) return 0;
    if (tile_end > (uint64_t)c->hdr->s_size || tile_end > c->s_size) return 0;
    return 1;
}
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) || defined(SC3_P3_PF_STAGE3_AB_CHECK)
/* Phase-3 attn tile placement (entry-ticket audit, frozen): the
 * [M,2048] f32 attn tile (262,144 B at M=32) reuses the A_f16 stage
 * plane (786,432 B at stage offset 524,288) as float storage. At
 * the batched-attention point the A_f16 QKV inputs have already
 * been consumed by the HMX Q/K/V projections and the kind-14
 * append; the coordinator packs tile rows back into A_f16[m]
 * in-place afterwards (scalar read-before-write per element:
 * dest byte 4096m+2i always trails src byte 8192m+4i, and dest
 * rows only overlap already-packed tile rows). No existing
 * LAY/stage offset moves; runtime guard before any tile pointer
 * is used (guard failure takes the verbatim per-query fallback). */
#define SC3_PF_AB_ATTN_TILE_OFF 524288u
#define SC3_PF_AB_ATTN_TILE_PLANE_BYTES 786432u
_Static_assert((SC3_PF_AB_ATTN_TILE_OFF & 127u) == 0u, "attn tile 128B aligned");
_Static_assert(SC3_PF_AB_ATTN_TILE_OFF + SC3_PF_AB_ATTN_TILE_PLANE_BYTES <= SC3_S_STAGE_BYTES,
               "attn tile plane must fit the stage (no offset move allowed)");
static float *sc3_pf_ab_attn_tile_ptr(struct sc3_ctx *c) {
    return (float *)(SC3_S_PTR(c, c->hdr->stage_off + SC3_PF_AB_ATTN_TILE_OFF));
}
static int sc3_pf_ab_attn_tile_ok(struct sc3_ctx *c, uint32_t M) {
    if (!c || !c->hdr || !c->s_base) return 0;
    if (M == 0u || M > 32u) return 0;
    uint64_t tile_off = (uint64_t)c->hdr->stage_off + SC3_PF_AB_ATTN_TILE_OFF;
    uint64_t tile_end = tile_off + (uint64_t)M * SC3_D_MODEL * (uint64_t)sizeof(float);
    uint64_t plane_end = tile_off + (uint64_t)SC3_PF_AB_ATTN_TILE_PLANE_BYTES;
    uint64_t stage_end = (uint64_t)c->hdr->stage_off + SC3_S_STAGE_BYTES;
    if ((tile_off & 127u) != 0u || (tile_end & 127u) != 0u) return 0;
    if (tile_end < tile_off || tile_end > plane_end || tile_end > stage_end) return 0;
    if (tile_end > (uint64_t)c->hdr->s_size || tile_end > c->s_size) return 0;
    return 1;
}
#endif
static inline void sc3_pf_widen64(HVX_Vector raw, HVX_Vector one16, uint32_t comp,
                                  HVX_Vector *o0, HVX_Vector *o1) {
    HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16); /* FP16 x1.0 widen */
    if (comp == 0u || comp == 2u) {
        HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4);
        if (comp == 0u) { *o0 = Q6_V_lo_W(sh); *o1 = Q6_V_hi_W(sh); }
        else { *o0 = Q6_V_hi_W(sh); *o1 = Q6_V_lo_W(sh); }
    } else if (comp == 1u) {
        *o0 = Q6_V_lo_W(pr); *o1 = Q6_V_hi_W(pr);
    } else {
        *o0 = Q6_V_hi_W(pr); *o1 = Q6_V_lo_W(pr);
    }
}
__attribute__((noinline)) static void sc3_pf_swiglu_hvx_core(const float *tab,
    const uint16_t *G, const uint16_t *U, uint16_t *A, uint32_t n, uint32_t comp) {
    const HVX_Vector one16 = Q6_Vh_vsplat_R(0x3C00);
    float sig0[32] __attribute__((aligned(128)));
    float sig1[32] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < n; i += 64u) {
        HVX_Vector g0, g1, u0, u1;
        sc3_pf_widen64(sc3_vload(G + i), one16, comp, &g0, &g1);
        sc3_pf_widen64(sc3_vload(U + i), one16, comp, &u0, &u1);
        const uint16_t *gr = G + i;
#pragma clang loop vectorize(disable)
        for (uint32_t k = 0; k < 32u; k++) sig0[k] = tab[gr[k]];
#pragma clang loop vectorize(disable)
        for (uint32_t k = 0; k < 32u; k++) sig1[k] = tab[gr[32u + k]];
        HVX_Vector sv0 = sc3_vload(sig0);
        HVX_Vector sv1 = sc3_vload(sig1);
        HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, sv0), u0);
        HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g1, sv1), u1);
        sc3_vstore(A + i, sc3_hvx_f32_to_f16(p0, p1));
    }
}
#if defined(SC3_P3_PF_STAGE3_CONV_HVX)
/* Phase-1B per-head widen: 128 fp16 -> 128 f32 as two verbatim
 * sc3_pf_widen64 calls (comp pinned by the sweep in dev).
 * Slice-local: output depends only on this head's own row. */
static inline void sc3_pf_s3_widen128(const uint16_t *src, uint32_t comp, float *dst) {
    const HVX_Vector one16 = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector o0, o1;
    sc3_pf_widen64(sc3_vload(src), one16, comp, &o0, &o1);
    sc3_vstore(dst, o0);
    sc3_vstore(dst + 32u, o1);
    sc3_pf_widen64(sc3_vload(src + 64u), one16, comp, &o0, &o1);
    sc3_vstore(dst + 64u, o0);
    sc3_vstore(dst + 96u, o1);
}
/* Phase-1B kind-13 slice: this thread's Q heads (widen -> rmsnorm ->
 * memcpy -> rope, verbatim kind-4 body per head), then this thread's
 * KV heads (widen K -> rmsnorm -> memcpy -> rope, widen V -> append
 * with the verbatim kind-5 body via sc3_kv_append_impl). Slice bounds
 * derive from SC3_P3_NTHREADS (never hardcoded): 8T q_per=2/k_per=1,
 * 4T q_per=4/k_per=2. Prefill-only: reachable only from
 * sc3_locked_stage3_fused; decode kinds 4/5 are untouched. */
__attribute__((noinline)) static void sc3_p3_run_pf_stage3_work(struct sc3_ctx *c, const struct sc3_p3_job *j, uint32_t tid) {
    const uint32_t q_per = SC3_N_HEAD / SC3_P3_NTHREADS;
    const uint32_t k_per = SC3_N_KV_HEAD / SC3_P3_NTHREADS;
    float buf[SC3_HEAD_DIM] __attribute__((aligned(128)));
    float vbuf[SC3_HEAD_DIM] __attribute__((aligned(128)));
    for (uint32_t h = tid * q_per; h < (tid + 1u) * q_per; h++) {
        sc3_pf_s3_widen128(j->s3_q_f16 + h * SC3_HEAD_DIM, j->s3_comp, buf);
        elem_rmsnorm(buf, j->qk_qgamma,
                     j->qk_qn + h * SC3_HEAD_DIM, SC3_HEAD_DIM, j->qk_eps);
        memcpy(j->qk_q + h * SC3_HEAD_DIM, j->qk_qn + h * SC3_HEAD_DIM,
               (size_t)SC3_HEAD_DIM * sizeof(float));
        elem_rope_apply_table(j->qk_q + h * SC3_HEAD_DIM, 1u, SC3_HEAD_DIM, j->qk_ct, j->qk_st);
    }
    for (uint32_t kv = tid * k_per; kv < (tid + 1u) * k_per; kv++) {
        int rc;
        sc3_pf_s3_widen128(j->s3_k_f16 + kv * SC3_HEAD_DIM, j->s3_comp, buf);
        elem_rmsnorm(buf, j->qk_kgamma,
                     j->qk_kn + kv * SC3_HEAD_DIM, SC3_HEAD_DIM, j->qk_eps);
        memcpy(j->qk_k + kv * SC3_HEAD_DIM, j->qk_kn + kv * SC3_HEAD_DIM,
               (size_t)SC3_HEAD_DIM * sizeof(float));
        elem_rope_apply_table(j->qk_k + kv * SC3_HEAD_DIM, 1u, SC3_HEAD_DIM, j->qk_ct, j->qk_st);
        sc3_pf_s3_widen128(j->s3_v_f16 + kv * SC3_HEAD_DIM, j->s3_comp, vbuf);
        rc = sc3_kv_append_impl(c, j->s3_layer, kv, j->s3_pos,
                                j->qk_k + kv * SC3_HEAD_DIM, vbuf, 0);
        if (rc != 0) {
            atomic_store_explicit(&c->pool_bad, rc, memory_order_release);
            break;
        }
    }
}
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH)
/* Phase-2 kind-14 slice: this thread loops m=0..mb_m-1; per token it
 * widens its Q head rows into the [M,.] q tile (rmsnorm dst fusion:
 * elem_rmsnorm writes q directly, no qn buffer, no memcpy), ropes in
 * place with trig (pos0+m) -- never a single ct/st -- then its KV
 * heads: widen K -> rmsnorm dst fusion into the single-token k_tok
 * row -> rope -> widen V -> no-clean append of the same KV head
 * (kind-4 head mapping <-> kind-5 head mapping align: same slice
 * bounds from SC3_P3_NTHREADS, never hardcoded 8). k_tok/vbuf are
 * reused per m by their owner thread only. Bit-exact by construction:
 * identical kernels per token/head as kind 13 (dst-fusion changes the
 * output pointer only). */
__attribute__((noinline)) static void sc3_p3_run_pf_mb_work(struct sc3_ctx *c, const struct sc3_p3_job *j, uint32_t tid) {
    const uint32_t q_per = SC3_N_HEAD / SC3_P3_NTHREADS;
    const uint32_t k_per = SC3_N_KV_HEAD / SC3_P3_NTHREADS;
    float buf[SC3_HEAD_DIM] __attribute__((aligned(128)));
    float vbuf[SC3_HEAD_DIM] __attribute__((aligned(128)));
    for (uint32_t m = 0; m < j->mb_m; m++) {
        const uint32_t pos = j->mb_pos0 + m;
        const float *ct = j->mb_trig + (size_t)pos * SC3_HEAD_DIM;
        const float *st = ct + 64u;
        float *qrow = j->mb_qtile + (size_t)m * SC3_D_MODEL;
        const uint16_t *qr = j->s3_q_f16 + (size_t)m * SC3_D_MODEL;
        const uint16_t *kr = j->s3_k_f16 + (size_t)m * (SC3_N_KV_HEAD * SC3_HEAD_DIM);
        const uint16_t *vr = j->s3_v_f16 + (size_t)m * (SC3_N_KV_HEAD * SC3_HEAD_DIM);
        for (uint32_t h = tid * q_per; h < (tid + 1u) * q_per; h++) {
            sc3_pf_s3_widen128(qr + h * SC3_HEAD_DIM, j->s3_comp, buf);
            elem_rmsnorm(buf, j->qk_qgamma,
                         qrow + h * SC3_HEAD_DIM, SC3_HEAD_DIM, j->qk_eps);
            elem_rope_apply_table(qrow + h * SC3_HEAD_DIM, 1u, SC3_HEAD_DIM, ct, st);
        }
        int bad = 0;
        for (uint32_t kv = tid * k_per; kv < (tid + 1u) * k_per; kv++) {
            int rc;
            sc3_pf_s3_widen128(kr + kv * SC3_HEAD_DIM, j->s3_comp, buf);
            elem_rmsnorm(buf, j->qk_kgamma,
                         j->qk_k + kv * SC3_HEAD_DIM, SC3_HEAD_DIM, j->qk_eps);
            elem_rope_apply_table(j->qk_k + kv * SC3_HEAD_DIM, 1u, SC3_HEAD_DIM, ct, st);
            sc3_pf_s3_widen128(vr + kv * SC3_HEAD_DIM, j->s3_comp, vbuf);
            rc = sc3_kv_append_impl_mb(c, j->s3_layer, kv, pos,
                                       j->qk_k + kv * SC3_HEAD_DIM, vbuf);
            if (rc != 0) {
                atomic_store_explicit(&c->pool_bad, rc, memory_order_release);
                bad = 1;
                break;
            }
        }
        if (bad) break;
    }
}
#endif
#if defined(SC3_P3_PF_SWIGLU_HVX)
/* Branch B kind-9 slice: static flat slice [tid*chunk,(tid+1)*chunk) with
 * chunk = pf_n / SC3_P3_NTHREADS (macro, never hardcoded). Reuses the
 * validated core body verbatim on the offset slice (256B sig0/sig1 stack
 * staging lives in hvx_core per invocation; zero VTCM/DMA ring). */
__attribute__((noinline)) static void sc3_p3_run_pf_swiglu_work(const struct sc3_p3_job *j, uint32_t tid) {
    uint32_t chunk = j->pf_n / SC3_P3_NTHREADS;
    uint32_t off = tid * chunk;
    sc3_pf_swiglu_hvx_core(j->pf_tab, j->pf_gate + off, j->pf_up + off, j->pf_out + off, chunk, j->pf_comp);
}
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD)
/* Branch B two-generation kind-11 slice: builds only this thread's
 * disjoint tab slice with the verbatim scalar table-build body
 * (donor sc3_pf_swiglu_table_build loop) over the macro-derived
 * range [tid*chunk,(tid+1)*chunk), chunk = pf_n/NTHREADS (8T: 8192,
 * 4T: 16384). Must never set pf_sig_built (coordinator only, after
 * the gen-1 barrier), touch counters, or read pf_gate/pf_up/pf_out/
 * pf_comp. Full-range table_build stays byte-identical for OFF,
 * single-thread and CHECK-reference paths (duplication deliberate). */
_Static_assert((65536u % SC3_P3_NTHREADS) == 0u, "sigtab partition must divide evenly across threads");
__attribute__((noinline)) static void sc3_p3_run_pf_tabbuild_work(
        const struct sc3_p3_job *j, uint32_t tid) {
    uint32_t chunk = j->pf_n / SC3_P3_NTHREADS;
    float *tab = j->pf_tab + tid * chunk;
#pragma clang loop vectorize(disable)
    for (uint32_t b = 0; b < chunk; b++) {
        float gv = sc3_m5_fp16_to_f32((uint16_t)(tid * chunk + b));
        tab[b] = elem_recip_f32(1.0f + elem_exp2_f32(-gv * SC3_PF_SWIGLU_LOG2E));
    }
}
#endif
/* Returns 1 if the verbatim scalar fallback ran, else 0. Guard failures
 * (misalign, n%64 tail, table range, pool busy, forced dev faults, lock
 * rc) never abort the packet: scalar runs and a fallback is counted. */
__attribute__((noinline)) static uint32_t sc3_pf_swiglu_run(struct sc3_ctx *c,
    const uint16_t *G, const uint16_t *U, uint16_t *A, uint32_t n,
    uint32_t comp, uint32_t force_mask) {
    if (n == 0u) return 0u;
    uint32_t fb = 0u;
    float *tab = NULL;
    if (!c || !c->hdr || !c->s_base || !G || !U || !A) {
        fb = 1u;
    } else {
        if ((((uintptr_t)G | (uintptr_t)U | (uintptr_t)A) & 127u) != 0u) fb = 1u;
        if ((n & 63u) != 0u) fb = 1u;
        if (!fb) {
            /* Guard (incl. forced dev fault through the same return path)
             * is evaluated BEFORE the table pointer is formed. */
            int tab_ok = sc3_pf_sigtab_ok(c);
            if ((force_mask & SC3_PF_FORCE_TABLE_GUARD) != 0u) tab_ok = 0;
            if (!tab_ok) fb = 1u;
            else tab = sc3_pf_sigtab_ptr(c);
        }
        if (!fb) {
            if (atomic_load_explicit(&c->pool_active, memory_order_acquire) != 0u) fb = 1u;
            else if (atomic_load_explicit(&c->pool_hvx_locked, memory_order_acquire) != 0u) fb = 1u;
            else if (c->main_hvx_locked) fb = 1u;
        }
    }
    if (fb) {
        if (G && U && A) sc3_pf_swiglu_scalar(G, U, A, n);
        if (c) c->pf_swiglu_fallbacks++;
        return 1u;
    }
    if (!c->pf_sig_built) sc3_pf_swiglu_table_build(c, tab);
    {
        /* Injected lock failure (dev force_mask) travels the identical
         * lock-rc return path as a real qurt_hvx_lock failure. */
        int lrc = ((force_mask & SC3_PF_FORCE_LOCK_FAIL) != 0u)
                      ? -1 : qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (lrc != 0) {
            sc3_pf_swiglu_scalar(G, U, A, n);
            c->pf_swiglu_fallbacks++;
            return 1u;
        }
    }
    c->main_hvx_locked = 1;
    sc3_pf_swiglu_hvx_core(tab, G, U, A, n, comp);
    c->main_hvx_locked = 0;
    (void)qurt_hvx_unlock();
    return 0u;
}
#if defined(SC3_P3_PF_SWIGLU_POOL)
/* Branch B pool fan-out (DEV, default OFF macro). Placement is at the
 * sc3_prefill_batch stage-7 call site; sc3_pf_swiglu_run above stays the
 * single-threaded CHECK-visible reference and the fallback for guard
 * builds (pool_created != NWORKERS) and for M below the adaptive
 * threshold. Option A table publication: coordinator builds the table
 * serially before activation, exactly as run() does today. Failure
 * semantics: (a) lock/guard failure before dispatch
 * => quiesce + scalar; (b) done-timeout/bad mid-gen => unlock+clear,
 * quiesce-spin (workers stopped), then scalar recompute (identical bits)
 * + fallback counter; (c) quiesce failure => -91 STOP, never DOWN with
 * live writers. Exit invariant == validated stage-7 exit (pool_active=0,
 * pool_hvx_locked=0 via quiesce, main_hvx_locked=0). */
static int sc3_m5_pool_quiesce(struct sc3_ctx *c);
#define SC3_PF_POOL_MIN_ELEMS (1u * 6144u) /* validated threshold_m=1 (pool-dev wake sweep: wake28=0.111ms, M=1 net +0.905ms DERIVED); M=5/32/64 behavior unchanged */
_Static_assert((SC3_PF_POOL_MIN_ELEMS % 64u) == 0u, "pool min slice is 64-block multiple");
_Static_assert(((6144u / SC3_P3_NTHREADS) % 64u) == 0u, "flat chunk per row is 64-aligned for NTHREADS");
__attribute__((noinline)) static int sc3_pf_pool_swiglu_run(struct sc3_ctx *c,
    uint16_t *G, uint16_t *U, uint16_t *A, uint32_t n, uint32_t comp) {
    if (c) c->pf_pool_last_n = (uint64_t)n;
    if (n == 0u) return 0;
    if (!c || !c->hdr || !c->s_base || !G || !U || !A) {
        if (G && U && A) sc3_pf_swiglu_scalar(G, U, A, n);
        if (c) { c->pf_swiglu_fallbacks++; c->pf_pool_fallbacks++; c->pf_pool_tier_a++; }
        return 0;
    }
    if (n < SC3_PF_POOL_MIN_ELEMS) {
        /* M-adaptive dispatch (validated frozen threshold_m=1; pool only
         * below one row is impossible since n>=6144 here): single-thread. */
        (void)sc3_pf_swiglu_run(c, G, U, A, n, comp, 0u);
        return 0;
    }
    if (c->pool_created != SC3_P3_NWORKERS) {
        /* Guard build rule: never partial fan-out. */
        (void)sc3_pf_swiglu_run(c, G, U, A, n, comp, 0u);
        return 0;
    }
    {
        float *tab = NULL;
        int fb = 0;
        if ((((uintptr_t)G | (uintptr_t)U | (uintptr_t)A) & 127u) != 0u) fb = 1;
        if ((n & 63u) != 0u) fb = 1;
        if ((n % (SC3_P3_NTHREADS * 64u)) != 0u) fb = 1;
        if (!fb) {
            if (!sc3_pf_sigtab_ok(c)) fb = 1;
            else tab = sc3_pf_sigtab_ptr(c);
        }
        if (!fb) {
            if (atomic_load_explicit(&c->pool_active, memory_order_acquire) != 0u) fb = 1;
            else if (atomic_load_explicit(&c->pool_hvx_locked, memory_order_acquire) != 0u) fb = 1;
            else if (c->main_hvx_locked) fb = 1;
        }
        if (fb) {
            sc3_pf_swiglu_scalar(G, U, A, n);
            c->pf_swiglu_fallbacks++; c->pf_pool_fallbacks++; c->pf_pool_tier_a++;
            return 0;
        }
#if !defined(SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD)
        if (!c->pf_sig_built) sc3_pf_swiglu_table_build(c, tab);
#endif
        atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
        for (uint32_t wi = 0; wi < c->pool_created; wi++)
            (void)qurt_sem_up(&c->pool_go[wi]);
        int lock_rc;
#if defined(SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL)
        /* NC-B1 runtime injection: volatile ctx flag (non-constant) keeps
         * hvx_core/table_build emitted; travels the identical lock-rc
         * return path as a real qurt_hvx_lock failure. */
        lock_rc = (c->pf_pool_force_lockfail != 0u) ? -1 : qurt_hvx_lock(QURT_HVX_MODE_128B);
#else
        lock_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
#endif
        if (lock_rc != 0) {
            int qrc = sc3_m5_pool_quiesce(c);
            if (qrc) return qrc;
            sc3_pf_swiglu_scalar(G, U, A, n);
            c->pf_swiglu_fallbacks++; c->pf_pool_fallbacks++; c->pf_pool_tier_a++;
            return 0;
        }
        c->main_hvx_locked = 1;
#if defined(SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD)
        /* Two-generation gen-1 (layer-0 table build in-window): only
         * while pf_sig_built is clear (per-packet reset at batch entry
         * makes this the first pooled call). Publish kind-11 over the
         * whole table domain (workers take macro-derived slices),
         * main builds its own slice, done-barrier on the validated
         * pool_done acq_rel chain; coordinator sets pf_sig_built only
         * after a successful barrier with pool_bad==0. Tier-b timeout
         * /bad leaves the flag clear (scalar recompute never reads the
         * table; next layer retries gen-1, every slice rewritten by
         * its owner). Falls through to the validated gen-2 kind-9
         * block below verbatim (done/bad reset again before publish:
         * no stale count may satisfy gen-2). */
        if (!c->pf_sig_built) {
            int gen1_timed_out = 0;
            c->p3_job.job_kind = 11u;
            c->p3_job.pf_gate = NULL; c->p3_job.pf_up = NULL; c->p3_job.pf_out = NULL;
            c->p3_job.pf_tab = tab; c->p3_job.pf_n = 65536u; c->p3_job.pf_comp = 0u;
            atomic_store_explicit(&c->pool_done, 0u, memory_order_release);
            atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
            (void)atomic_fetch_add_explicit(&c->pool_gen, 1u, memory_order_acq_rel);
#if defined(SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT)
            /* NC-B2g injection: abandon the gen-1 done wait before the
             * main slice+spin, as donor NC-B2 on gen-2 (artificial). */
            gen1_timed_out = (c->pf_pool_force_timeout != 0u) ? 1 : 0;
#endif
            if (!gen1_timed_out) {
                sc3_p3_run_pf_tabbuild_work(&c->p3_job, SC3_P3_NWORKERS);
                uint64_t gw0 = HAP_perf_get_qtimer_count();
                while (SC3_POOL_WAITING(c)) {
                    if (HAP_perf_get_qtimer_count() - gw0 > 384000000ull) { gen1_timed_out = 1; break; }
                }
                if (!gen1_timed_out && atomic_load_explicit(&c->pool_bad, memory_order_acquire) != 0) gen1_timed_out = 1;
            }
            if (gen1_timed_out) {
                if (c->main_hvx_locked) { (void)qurt_hvx_unlock(); c->main_hvx_locked = 0; }
                {
                    int qrc = sc3_m5_pool_quiesce(c);
                    if (qrc) return qrc;
                }
                sc3_pf_swiglu_scalar(G, U, A, n);
                c->pf_swiglu_fallbacks++; c->pf_pool_fallbacks++; c->pf_pool_tier_b++;
                return 0;
            }
            c->pf_sig_built = 1u;
        }
#endif
        c->p3_job.job_kind = 9u;
        c->p3_job.pf_gate = G; c->p3_job.pf_up = U; c->p3_job.pf_out = A;
        c->p3_job.pf_tab = tab; c->p3_job.pf_n = n; c->p3_job.pf_comp = comp;
        atomic_store_explicit(&c->pool_done, 0u, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1u, memory_order_acq_rel);
        int timed_out = 0;
#if defined(SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT)
        /* NC-B2 runtime injection: coordinator abandons the done wait as
         * if the 384M-tick spin timed out mid-gen (workers may still be
         * writing); tier (b) below proves stop via quiesce before reuse. */
        timed_out = (c->pf_pool_force_timeout != 0u) ? 1 : 0;
#endif
        if (!timed_out) {
            /* Main runs its own slice directly: enter/exit helpers are
             * no-ops while main_hvx_locked (manual lock above). */
            sc3_p3_run_pf_swiglu_work(&c->p3_job, SC3_P3_NWORKERS);
            uint64_t wt0 = HAP_perf_get_qtimer_count();
            while (SC3_POOL_WAITING(c)) {
                if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { timed_out = 1; break; }
            }
            if (!timed_out && atomic_load_explicit(&c->pool_bad, memory_order_acquire) != 0) timed_out = 1;
        }
        if (timed_out) {
            if (c->main_hvx_locked) { (void)qurt_hvx_unlock(); c->main_hvx_locked = 0; }
            {
                int qrc = sc3_m5_pool_quiesce(c);
                if (qrc) return qrc;
            }
            sc3_pf_swiglu_scalar(G, U, A, n);
            c->pf_swiglu_fallbacks++; c->pf_pool_fallbacks++; c->pf_pool_tier_b++;
            return 0;
        }
        c->pf_pool_windows++; c->pf_pool_elems += (uint64_t)n;
        if (c->main_hvx_locked) { (void)qurt_hvx_unlock(); c->main_hvx_locked = 0; }
        {
            int qrc = sc3_m5_pool_quiesce(c);
            if (qrc) return qrc;
        }
        return 0;
    }
}
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE)
__attribute__((noinline)) static int sc3_pf_pool_wake_loop(struct sc3_ctx *c) {
    if (!c || c->pool_created != SC3_P3_NWORKERS) return 0;
    for (uint32_t iter = 0u; iter < 28u; iter++) {
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
        for (uint32_t wi = 0; wi < c->pool_created; wi++)
            (void)qurt_sem_up(&c->pool_go[wi]);
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
            (void)sc3_m5_pool_quiesce(c);
            return -90;
        }
        c->main_hvx_locked = 1;
        c->p3_job.job_kind = 10u;
        c->p3_job.pf_gate = NULL; c->p3_job.pf_up = NULL; c->p3_job.pf_out = NULL;
        c->p3_job.pf_tab = NULL; c->p3_job.pf_n = 0u; c->p3_job.pf_comp = 0u;
        atomic_store_explicit(&c->pool_done, 0u, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1u, memory_order_acq_rel);
        sc3_p3_run_pool_wake_work(&c->p3_job, SC3_P3_NWORKERS);
        {
            uint64_t wt1 = HAP_perf_get_qtimer_count();
            int wbad = 0;
            while (SC3_POOL_WAITING(c)) {
                if (HAP_perf_get_qtimer_count() - wt1 > 384000000ull) { wbad = 1; break; }
            }
            if (c->main_hvx_locked) { (void)qurt_hvx_unlock(); c->main_hvx_locked = 0; }
            {
                int qrc = sc3_m5_pool_quiesce(c);
                if (qrc) return qrc;
            }
            if (wbad) return -90;
        }
        c->pf_wake_sum += HAP_perf_get_qtimer_count() - wt0;
        c->pf_wake_windows++;
    }
    return 0;
}
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE) || defined(SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL) || defined(SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT)
/* Dev-only publish (wake/NC builds): wholesale pfprof overwrite under
 * distinct magic 0x535749504F4F4C31 ("SWIGPOOL1"), mirroring the probe
 * mechanism exactly. Normal pool-timing builds never compile this and
 * keep the validated PFPROF publish. Slots: 0 magic; 1 wake_sum;
 * 2 wake_windows; 3 cal_sum; 4 cal_count; 5 pool_fallbacks; 6 tier_a;
 * 7 tier_b; 8 pool_windows; 9 pool_elems; 10 slot8_wall (pre-overwrite
 * pfprof[8]); 11 pf_swiglu_fallbacks; 12 last_n; 13 sig_built;
 * 14 pool_created; 15 reserved 0. */
static void sc3_pf_pool_publish_dev(struct sc3_ctx *c) {
    uint64_t wall = c->pfprof[8];
    uint64_t cal_sum = 0u;
    for (uint32_t i = 0u; i < 2000u; i++) {
        uint64_t t0 = HAP_perf_get_qtimer_count();
        uint64_t t1 = HAP_perf_get_qtimer_count();
        cal_sum += (t1 - t0);
    }
    c->pfprof[0] = 0x535749504F4F4C31ULL;
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE)
    c->pfprof[1] = c->pf_wake_sum;
    c->pfprof[2] = c->pf_wake_windows;
#else
    c->pfprof[1] = 0u;
    c->pfprof[2] = 0u;
#endif
    c->pfprof[3] = cal_sum;
    c->pfprof[4] = 2000u;
    c->pfprof[5] = c->pf_pool_fallbacks;
    c->pfprof[6] = c->pf_pool_tier_a;
    c->pfprof[7] = c->pf_pool_tier_b;
    c->pfprof[8] = c->pf_pool_windows;
    c->pfprof[9] = c->pf_pool_elems;
    c->pfprof[10] = wall;
    c->pfprof[11] = c->pf_swiglu_fallbacks;
    c->pfprof[12] = c->pf_pool_last_n;
    c->pfprof[13] = (uint64_t)(c->pf_sig_built ? 1u : 0u);
    c->pfprof[14] = (uint64_t)c->pool_created;
    c->pfprof[15] = 0u;
}
#endif
#endif
#ifdef SC3_P3_PF_SWIGLU_CHECK
static inline uint32_t sc3_pf_fp16_class(uint16_t b) {
    if (((b >> 10) & 31u) != 31u) return 0u;
    return (b & 1023u) ? 2u : 1u;
}
static inline uint32_t sc3_pf_fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float sc3_pf_frd32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t sc3_pf_rng_next(uint32_t *s) {
    uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x; return x;
}
/* Each data array is truly 128B-aligned (static-asserted offsets) and is
 * bracketed by full 128B guard blocks (checked word-by-word): a one-word
 * overflow of any array lands in a checked guard, never silently in the
 * next array's alignment padding. Array sizes (192*2=384B) are multiples
 * of 128B, so guard block + array + guard block keeps every offset at a
 * 128B boundary. */
struct sc3_pf_synth_buf {
    uint32_t pre[32];
    uint16_t g[192];
    uint32_t post_g[32];
    uint16_t u[192];
    uint32_t post_u[32];
    uint16_t out[192];
    uint32_t post_out[32];
    uint16_t expb[192];
    uint32_t post[32];
} __attribute__((aligned(128)));
_Static_assert((sizeof(struct sc3_pf_synth_buf) % 128u) == 0u, "synth buf 128B multiple");
_Static_assert((__builtin_offsetof(struct sc3_pf_synth_buf, g) % 128u) == 0u, "g 128B aligned");
_Static_assert((__builtin_offsetof(struct sc3_pf_synth_buf, u) % 128u) == 0u, "u 128B aligned");
_Static_assert((__builtin_offsetof(struct sc3_pf_synth_buf, out) % 128u) == 0u, "out 128B aligned");
_Static_assert((__builtin_offsetof(struct sc3_pf_synth_buf, expb) % 128u) == 0u, "expb 128B aligned");
static void sc3_pf_synth_guards_init(struct sc3_pf_synth_buf *B) {
    for (uint32_t i = 0; i < 32u; i++) {
        B->pre[i] = 0xC0FFEE00u + i;
        B->post_g[i] = 0x6A001D00u + i;
        B->post_u[i] = 0x60050000u + i;
        B->post_out[i] = 0x09C00000u + i;
        B->post[i] = 0xDEFACED0u + i;
    }
}
static int sc3_pf_synth_guards_ok(const struct sc3_pf_synth_buf *B) {
    /* Runtime alignment assertions (in addition to static asserts). */
    if (((uintptr_t)B->g & 127u) != 0u || ((uintptr_t)B->u & 127u) != 0u ||
        ((uintptr_t)B->out & 127u) != 0u || ((uintptr_t)B->expb & 127u) != 0u) return 0;
    for (uint32_t i = 0; i < 32u; i++) {
        if (B->pre[i] != 0xC0FFEE00u + i || B->post_g[i] != 0x6A001D00u + i ||
            B->post_u[i] != 0x60050000u + i || B->post_out[i] != 0x09C00000u + i ||
            B->post[i] != 0xDEFACED0u + i) return 0;
    }
    return 1;
}
static uint32_t sc3_pf_cmp_bits(const uint16_t *a, const uint16_t *b, uint32_t n,
                                uint32_t *first_out) {
    uint32_t cnt = 0u, first = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; i++) {
        if (a[i] != b[i]) { cnt++; if (first == 0xFFFFFFFFu) first = i; }
    }
    *first_out = first;
    return cnt;
}
/* Run candidate (poisoned dest) vs scalar oracle on B[0..n); returns
 * mismatch count vs oracle bits (or class count if class_only). */
static uint32_t sc3_pf_synth_chunk(struct sc3_ctx *c, struct sc3_pf_synth_buf *B,
                                   uint32_t n, uint32_t comp, uint32_t force_mask,
                                   int class_only, uint32_t *first_out) {
    for (uint32_t i = 0; i < 192u; i++) B->out[i] = 0xABAB;
    uint32_t fb = sc3_pf_swiglu_run(c, B->g, B->u, B->out, n, comp, force_mask);
    c->pf_chk_synth_fallbacks += fb;
    uint32_t cnt = 0u, first = 0xFFFFFFFFu;
#pragma clang loop vectorize(disable)
    for (uint32_t i = 0; i < n; i++) {
        B->expb[i] = sc3_pf_swiglu_scalar1(B->g[i], B->u[i]);
        int bad;
        if (class_only) {
            uint32_t ce = sc3_pf_fp16_class(B->expb[i]);
            uint32_t co = sc3_pf_fp16_class(B->out[i]);
            bad = (ce != co) || (ce == 1u && B->expb[i] != B->out[i]);
        } else {
            bad = (B->out[i] != B->expb[i]);
        }
        if (bad) { cnt++; if (first == 0xFFFFFFFFu) first = i; }
    }
    *first_out = first;
    return cnt;
}
static void sc3_pf_pack_batch_locked(struct sc3_ctx *c, const float *vf, uint16_t *po) {
    (void)c;
    HVX_Vector h = sc3_hvx_f32_to_f16(sc3_vload(vf), sc3_vload(vf + 32u));
    sc3_vstore(po, h);
    for (uint32_t k = 0; k < 64u; k++) {
        uint16_t e = sc3_m5_f32_to_f16(vf[k]);
        c->pf_chk_pack_checked++;
        if (po[k] != e) c->pf_chk_pack_mismatch++;
    }
}
static int sc3_pf_swiglu_synthetic(struct sc3_ctx *c) {
    struct sc3_pf_synth_buf B;
    sc3_pf_synth_guards_init(&B);
    if (!sc3_pf_sigtab_ok(c)) {
        c->pf_chk_synth_mismatch++;
        c->pf_chk_canary_fail++;
        return -93;
    }
    float *tab = sc3_pf_sigtab_ptr(c);
    /* Canary snapshot: 8 words immediately after the table (never written
     * by any prefill plane; read-only watch, no arena writes). */
    {
        const uint32_t *after = (const uint32_t *)(tab + 65536u);
        for (uint32_t i = 0; i < 8u; i++) c->pf_chk_canary_post[i] = after[i];
    }
    if (!c->pf_sig_built) sc3_pf_swiglu_table_build(c, tab);
    {
        const uint16_t probe[5] = {0x0000, 0x8000, 0x3C00, 0xBC00, 0x7BFF};
        for (uint32_t i = 0; i < 5u; i++) {
            float gv = sc3_m5_fp16_to_f32(probe[i]);
            float e = elem_recip_f32(1.0f + elem_exp2_f32(-gv * SC3_PF_SWIGLU_LOG2E));
            if (sc3_pf_fbits(tab[probe[i]]) != sc3_pf_fbits(e)) c->pf_chk_synth_mismatch++;
            c->pf_chk_synth_checked++;
        }
    }
    /* Widening sweep: all 65536 patterns x comps 0..3 (finite+Inf bits,
     * NaN class only). Pins the lane composition. */
    {
        float tmpf[64] __attribute__((aligned(128)));
        const HVX_Vector one16 = Q6_Vh_vsplat_R(0x3C00);
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
            c->pf_chk_widen_mismatch += 65536u;
            c->pf_chk_synth_mismatch++;
        } else {
            c->main_hvx_locked = 1;
            for (uint32_t comp = 0; comp < 4u; comp++) {
                uint32_t mm = 0u;
                for (uint32_t base = 0; base < 65536u; base += 64u) {
                    for (uint32_t k = 0; k < 64u; k++) B.g[k] = (uint16_t)(base + k);
                    HVX_Vector o0, o1;
                    sc3_pf_widen64(sc3_vload(B.g), one16, comp, &o0, &o1);
                    sc3_vstore(tmpf, o0);
                    sc3_vstore(tmpf + 32u, o1);
                    for (uint32_t k = 0; k < 64u; k++) {
                        uint16_t pat = B.g[k];
                        float e = sc3_m5_fp16_to_f32(pat);
                        uint32_t cls = sc3_pf_fp16_class(pat);
                        if (cls == 2u) {
                            /* NaN widening: BOTH expected and actual must be
                             * exp==255 AND mantissa nonzero (rev8). */
                            uint32_t eb = sc3_pf_fbits(e);
                            uint32_t rb = sc3_pf_fbits(tmpf[k]);
                            if (!(((eb >> 23) & 255u) == 255u && (eb & 0x7FFFFFu) != 0u &&
                                  ((rb >> 23) & 255u) == 255u && (rb & 0x7FFFFFu) != 0u)) mm++;
                        } else if (sc3_pf_fbits(tmpf[k]) != sc3_pf_fbits(e)) {
                            mm++;
                        }
                    }
                }
                if (mm == 0u) c->pf_chk_widen_mask |= (1u << comp);
                if (comp == 0u) c->pf_chk_widen_mismatch = mm;
            }
            c->main_hvx_locked = 0;
            (void)qurt_hvx_unlock();
        }
    }
    /* Full-kernel composition search on an identical fixed 4096-pair
     * dataset per comp: the RNG is reseeded to the same seed at the start
     * of every comp, so rejection sampling replays the exact same pairs
     * (no save/restore/advance arithmetic). Selection requires BOTH zero
     * mismatches AND zero fallbacks for that comp; per-comp fallback
     * counts are preserved (never reset) in pf_chk_comp_fb[]. */
    {
        for (uint32_t comp = 0; comp < 4u; comp++) {
            uint32_t rng = 0x12345678u;
            uint32_t mm = 0u;
            uint64_t fb_before = c->pf_swiglu_fallbacks;
            for (uint32_t chunk = 0; chunk < 32u; chunk++) {
                for (uint32_t k = 0; k < 128u; k++) {
                    uint32_t gv, uv;
                    do { gv = sc3_pf_rng_next(&rng) & 0xFFFFu; } while (((gv >> 10) & 31u) == 31u);
                    do { uv = sc3_pf_rng_next(&rng) & 0xFFFFu; } while (((uv >> 10) & 31u) == 31u);
                    B.g[k] = (uint16_t)gv; B.u[k] = (uint16_t)uv;
                }
                uint32_t first;
                mm += sc3_pf_synth_chunk(c, &B, 128u, comp, 0u, 0, &first);
            }
            c->pf_chk_comp_fb[comp] = (uint32_t)(c->pf_swiglu_fallbacks - fb_before);
            if (mm == 0u && c->pf_chk_comp_fb[comp] == 0u)
                c->pf_chk_comp_mask |= (1u << comp);
        }
        c->pf_chk_comp_proven = 0u;
        for (uint32_t comp = 0; comp < 4u; comp++) {
            if ((c->pf_chk_widen_mask & (1u << comp)) &&
                (c->pf_chk_comp_mask & (1u << comp)) &&
                c->pf_chk_comp_fb[comp] == 0u) {
                c->pf_swiglu_comp = comp;
                c->pf_chk_comp_proven = 1u;
                break;
            }
        }
        if (!c->pf_chk_comp_proven) c->pf_chk_synth_mismatch++;
    }
    uint32_t comp = c->pf_swiglu_comp;
    /* Exhaustive finite gates x uv set (63488*6, poisoned dest). */
    {
        const uint16_t uvset[6] = {0x3C00, 0xBC00, 0x3800, 0xB800, 0x7BFF, 0x0001};
        for (uint32_t ui = 0; ui < 6u; ui++) {
            uint32_t idx = 0u;
            for (uint32_t p = 0; p < 65536u; p++) {
                if (((p >> 10) & 31u) == 31u) continue;
                B.g[idx] = (uint16_t)p; B.u[idx] = uvset[ui]; idx++;
                if (idx == 128u) {
                    uint32_t first;
                    c->pf_chk_synth_mismatch += sc3_pf_synth_chunk(c, &B, 128u, comp, 0u, 0, &first);
                    c->pf_chk_synth_checked += 128u;
                    idx = 0u;
                }
            }
        }
    }
    /* 1048576 deterministic random finite pairs. */
    {
        uint32_t rng = 0x9E3779B9u;
        for (uint32_t done = 0; done < 1048576u; done += 128u) {
            for (uint32_t k = 0; k < 128u; k++) {
                uint32_t gv, uv;
                do { gv = sc3_pf_rng_next(&rng) & 0xFFFFu; } while (((gv >> 10) & 31u) == 31u);
                do { uv = sc3_pf_rng_next(&rng) & 0xFFFFu; } while (((uv >> 10) & 31u) == 31u);
                B.g[k] = (uint16_t)gv; B.u[k] = (uint16_t)uv;
            }
            uint32_t first;
            c->pf_chk_synth_mismatch += sc3_pf_synth_chunk(c, &B, 128u, comp, 0u, 0, &first);
            c->pf_chk_synth_checked += 128u;
        }
    }
    /* Nonfinite class sweep: every Inf/NaN gate pattern x ups, and every
     * Inf/NaN up pattern x gates. Class (and Inf bits) must match. */
    {
        const uint16_t ups[3] = {0x3C00, 0x0000, 0xBC00};
        for (uint32_t ui = 0; ui < 3u; ui++) {
            uint32_t idx = 0u;
            for (uint32_t p = 0; p < 65536u; p++) {
                if (((p >> 10) & 31u) != 31u) continue;
                B.g[idx] = (uint16_t)p; B.u[idx] = ups[ui]; idx++;
                if (idx == 128u) {
                    uint32_t first;
                    c->pf_chk_nonfinite_mismatch += sc3_pf_synth_chunk(c, &B, 128u, comp, 0u, 1, &first);
                    c->pf_chk_nonfinite_checked += 128u;
                    idx = 0u;
                }
            }
        }
        const uint16_t gates[4] = {0x3C00, 0xBC00, 0x0000, 0x0001};
        for (uint32_t gi = 0; gi < 4u; gi++) {
            uint32_t idx = 0u;
            for (uint32_t p = 0; p < 65536u; p++) {
                if (((p >> 10) & 31u) != 31u) continue;
                B.g[idx] = gates[gi]; B.u[idx] = (uint16_t)p; idx++;
                if (idx == 128u) {
                    uint32_t first;
                    c->pf_chk_nonfinite_mismatch += sc3_pf_synth_chunk(c, &B, 128u, comp, 0u, 1, &first);
                    c->pf_chk_nonfinite_checked += 128u;
                    idx = 0u;
                }
            }
        }
    }
    /* Pack sweep under one lock: exact FP16 values, midpoints +-1 FP32 ulp
     * (both signs), overflow boundary, 262144 random finite FP32. */
    {
        float vf[64] __attribute__((aligned(128)));
        uint16_t po[64] __attribute__((aligned(128)));
        uint32_t fill = 0u;
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
            c->pf_chk_pack_mismatch++;
        } else {
            c->main_hvx_locked = 1;
            for (uint32_t mag = 0; mag <= 0x7BFFu; mag++) {
                vf[fill++] = sc3_m5_fp16_to_f32((uint16_t)mag);
                if (fill == 64u) { sc3_pf_pack_batch_locked(c, vf, po); fill = 0u; }
                vf[fill++] = sc3_m5_fp16_to_f32((uint16_t)(mag | 0x8000u));
                if (fill == 64u) { sc3_pf_pack_batch_locked(c, vf, po); fill = 0u; }
            }
            for (uint32_t mag = 0; mag < 0x7BFFu; mag++) {
                float a = sc3_m5_fp16_to_f32((uint16_t)mag);
                float b = sc3_m5_fp16_to_f32((uint16_t)(mag + 1u));
                float mid = (a + b) * 0.5f;
                uint32_t mb = sc3_pf_fbits(mid);
                for (int32_t d = -1; d <= 1; d++) {
                    uint32_t pb = (uint32_t)((int32_t)mb + d);
                    vf[fill++] = sc3_pf_frd32(pb);
                    if (fill == 64u) { sc3_pf_pack_batch_locked(c, vf, po); fill = 0u; }
                    vf[fill++] = sc3_pf_frd32(pb | 0x80000000u);
                    if (fill == 64u) { sc3_pf_pack_batch_locked(c, vf, po); fill = 0u; }
                }
            }
            {
                const float man[8] = {0.0f, -0.0f, 65504.0f, 65519.0f, 65520.0f,
                                      65536.0f, 1.0e30f, -1.0e30f};
                for (uint32_t i = 0; i < 8u; i++) {
                    uint32_t mb = sc3_pf_fbits(man[i]);
                    for (int32_t d = -1; d <= 1; d++) {
                        uint32_t pb = (mb & 0x80000000u) |
                                      (uint32_t)((int32_t)(mb & 0x7FFFFFFFu) + d);
                        if ((mb & 0x7FFFFFFFu) == 0u && d < 0) continue;
                        vf[fill++] = sc3_pf_frd32(pb);
                        if (fill == 64u) { sc3_pf_pack_batch_locked(c, vf, po); fill = 0u; }
                    }
                }
            }
            {
                uint32_t rng = 0x85EBCA6Bu;
                for (uint32_t done = 0; done < 262144u; done++) {
                    uint32_t r;
                    do { r = sc3_pf_rng_next(&rng); } while (((r >> 23) & 255u) == 255u);
                    vf[fill++] = sc3_pf_frd32(r);
                    if (fill == 64u) { sc3_pf_pack_batch_locked(c, vf, po); fill = 0u; }
                }
            }
            while (fill != 0u) {
                vf[fill] = vf[0];
                if (fill == 63u) { sc3_pf_pack_batch_locked(c, vf, po); fill = 0u; }
                else fill++;
                if (fill == 64u) { sc3_pf_pack_batch_locked(c, vf, po); fill = 0u; }
            }
            c->main_hvx_locked = 0;
            (void)qurt_hvx_unlock();
        }
    }
    /* Tail shapes via the generic-length entry. */
    {
        const uint32_t tails[9] = {1u, 31u, 32u, 33u, 63u, 64u, 65u, 128u, 192u};
        for (uint32_t ti = 0; ti < 9u; ti++) {
            uint32_t n = tails[ti];
            for (uint32_t k = 0; k < n; k++) {
                B.g[k] = sc3_m5_f32_to_f16(((float)((int32_t)k - 64) + 0.5f) * 0.25f);
                B.u[k] = sc3_m5_f32_to_f16(((float)(64 - (int32_t)k) - 0.5f) * 0.125f + 3.0f);
            }
            uint32_t fb_before = (uint32_t)c->pf_swiglu_fallbacks;
            uint32_t first;
            uint32_t mm = sc3_pf_synth_chunk(c, &B, n, comp, 0u, 0, &first);
            uint32_t want_fb = ((n & 63u) != 0u) ? 1u : 0u;
            uint32_t got_fb = (uint32_t)c->pf_swiglu_fallbacks - fb_before;
            c->pf_chk_tail_mismatch += mm + ((got_fb != want_fb) ? 1u : 0u);
            c->pf_chk_tail_checked += n;
        }
    }
    /* Negative controls NC1..NC9 (device-side, expected-failure first). */
    {
        uint16_t rot[128] __attribute__((aligned(128)));
        uint16_t fg[128] __attribute__((aligned(128)));
        uint32_t first;
        uint32_t mm;
        for (uint32_t k = 0; k < 128u; k++) {
            B.g[k] = sc3_m5_f32_to_f16(((float)((int32_t)k - 64) + 0.5f) * 0.25f);
            B.u[k] = sc3_m5_f32_to_f16(((float)(64 - (int32_t)k) - 0.5f) * 0.125f + 3.0f);
        }
        /* NC1: 1-ulp flips at idx32 and idx127 must each count exactly 1. */
        (void)sc3_pf_synth_chunk(c, &B, 128u, comp, 0u, 0, &first);
        B.out[32] ^= 1u;
        mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
        uint32_t nc1a_ok = (mm == 1u && first == 32u) ? 1u : 0u;
        uint64_t nc1_obs = (uint64_t)(mm & 0xFFFFu);
        (void)sc3_pf_synth_chunk(c, &B, 128u, comp, 0u, 0, &first);
        B.out[127] ^= 1u;
        mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
        if (nc1a_ok && mm == 1u && first == 127u) c->pf_chk_nc_mask |= (1u << 0);
        c->pf_chk_nc_obs13 |= (uint64_t)(nc1_obs & 0xFFFFu);
        /* NC2: 32-rotate must fail loudly (>=100 mismatches). */
        (void)sc3_pf_synth_chunk(c, &B, 128u, comp, 0u, 0, &first);
        for (uint32_t k = 0; k < 128u; k++) rot[k] = B.out[(k + 32u) & 127u];
        mm = sc3_pf_cmp_bits(rot, B.expb, 128u, &first);
        if (mm >= 100u) c->pf_chk_nc_mask |= (1u << 1);
        c->pf_chk_nc_obs13 |= ((uint64_t)(mm & 0xFFFFu) << 16);
        /* NC3: zero-write poison 0xABAB must mismatch exactly oracle!=poison. */
        {
            uint32_t expect_cnt = 0u;
            for (uint32_t k = 0; k < 128u; k++) {
                B.out[k] = 0xABAB;
                if (B.expb[k] != 0xABAB) expect_cnt++;
            }
            mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
            if (mm == expect_cnt && expect_cnt >= 100u) c->pf_chk_nc_mask |= (1u << 2);
        }
        /* NC4: G/U swap on asymmetric data must fail (>=96). */
        for (uint32_t i = 0; i < 128u; i++) B.out[i] = 0xABAB;
        {
            uint32_t fb = sc3_pf_swiglu_run(c, B.u, B.g, B.out, 128u, comp, 0u);
            c->pf_chk_synth_fallbacks += fb;
        }
        mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
        if (mm >= 96u) c->pf_chk_nc_mask |= (1u << 3);
        c->pf_chk_nc_obs13 |= ((uint64_t)(mm & 0xFFFFu) << 48);
        /* NC5: gate sign flip must fail (>=96). */
        for (uint32_t k = 0; k < 128u; k++) fg[k] = (uint16_t)(B.g[k] ^ 0x8000u);
        for (uint32_t i = 0; i < 128u; i++) B.out[i] = 0xABAB;
        {
            uint32_t fb = sc3_pf_swiglu_run(c, fg, B.u, B.out, 128u, comp, 0u);
            c->pf_chk_synth_fallbacks += fb;
        }
        mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
        if (mm >= 96u) c->pf_chk_nc_mask |= (1u << 4);
        /* NC6: stale second half must fail in second half only. */
        (void)sc3_pf_synth_chunk(c, &B, 128u, comp, 0u, 0, &first);
        for (uint32_t k = 64u; k < 128u; k++) B.out[k] = B.out[k - 64u];
        mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
        if (first >= 64u && mm >= 32u) c->pf_chk_nc_mask |= (1u << 5);
        /* NC7: corrupt tab[0x3C00] (gate=1.0 at even idx); exactly 64 hits. */
        {
            for (uint32_t k = 0; k < 128u; k++) {
                B.g[k] = (k & 1u) ? 0x3800 : 0x3C00;
                B.u[k] = 0x3C00;
                B.expb[k] = sc3_pf_swiglu_scalar1(B.g[k], B.u[k]);
                B.out[k] = 0xABAB;
            }
            uint32_t tb_save, tb_bad;
            memcpy(&tb_save, &tab[0x3C00], 4);
            tb_bad = tb_save ^ 0x80000000u;
            memcpy(&tab[0x3C00], &tb_bad, 4);
            sc3_pf_barrier();
            uint32_t fb = sc3_pf_swiglu_run(c, B.g, B.u, B.out, 128u, comp, 0u);
            c->pf_chk_synth_fallbacks += fb;
            sc3_pf_barrier();
            memcpy(&tab[0x3C00], &tb_save, 4);
            sc3_pf_barrier();
            mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
            if (mm == 64u && first == 0u) c->pf_chk_nc_mask |= (1u << 6);
            c->pf_chk_nc_obs13 |= ((uint64_t)(mm & 0xFFFFu) << 32);
        }
        /* NC8: injected lock failure -> scalar fallback, bits equal. */
        {
            for (uint32_t k = 0; k < 128u; k++) {
                B.g[k] = sc3_m5_f32_to_f16(((float)((int32_t)k - 64) + 0.5f) * 0.25f);
                B.u[k] = sc3_m5_f32_to_f16(((float)(64 - (int32_t)k) - 0.5f) * 0.125f + 3.0f);
                B.expb[k] = sc3_pf_swiglu_scalar1(B.g[k], B.u[k]);
                B.out[k] = 0xABAB;
            }
            uint32_t fb = sc3_pf_swiglu_run(c, B.g, B.u, B.out, 128u, comp, SC3_PF_FORCE_LOCK_FAIL);
            c->pf_chk_synth_fallbacks += fb;
            mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
            if (fb == 1u && mm == 0u) c->pf_chk_nc_mask |= (1u << 7);
        }
        /* NC9: misaligned G base -> scalar fallback, bits equal.
         * gmis[k] = B.g[k+1] for k=0..127 reads B.g[1..128]; every one of
         * those elements (incl. B.g[128]) is explicitly initialised here. */
        {
            for (uint32_t k = 0; k <= 128u; k++)
                B.g[k] = sc3_m5_f32_to_f16(((float)((int32_t)k - 64) + 0.5f) * 0.25f);
            B.g[128] = 0x3C00;
            const uint16_t *gmis = (const uint16_t *)((const uint8_t *)B.g + 2u);
            for (uint32_t k = 0; k < 128u; k++) {
                B.expb[k] = sc3_pf_swiglu_scalar1(gmis[k], B.u[k]);
                B.out[k] = 0xABAB;
            }
            uint32_t fb = sc3_pf_swiglu_run(c, gmis, B.u, B.out, 128u, comp, 0u);
            c->pf_chk_synth_fallbacks += fb;
            mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
            if (fb == 1u && mm == 0u) c->pf_chk_nc_mask |= (1u << 8);
        }
        /* NC-TG (bit9): forced table guard -> scalar fallback through the
         * guard return path, bits equal, table untouched. */
        {
            for (uint32_t k = 0; k < 128u; k++) {
                B.g[k] = sc3_m5_f32_to_f16(((float)((int32_t)k - 64) + 0.5f) * 0.25f);
                B.u[k] = sc3_m5_f32_to_f16(((float)(64 - (int32_t)k) - 0.5f) * 0.125f + 3.0f);
                B.expb[k] = sc3_pf_swiglu_scalar1(B.g[k], B.u[k]);
                B.out[k] = 0xABAB;
            }
            uint32_t fb = sc3_pf_swiglu_run(c, B.g, B.u, B.out, 128u, comp,
                                            SC3_PF_FORCE_TABLE_GUARD);
            c->pf_chk_synth_fallbacks += fb;
            mm = sc3_pf_cmp_bits(B.out, B.expb, 128u, &first);
            if (fb == 1u && mm == 0u) c->pf_chk_nc_mask |= (1u << 9);
        }
    }
    if (!sc3_pf_synth_guards_ok(&B)) {
        c->pf_chk_synth_mismatch++;
        c->pf_chk_canary_fail++;
    }
    {
        const uint32_t *after = (const uint32_t *)(tab + 65536u);
        for (uint32_t i = 0; i < 8u; i++) {
            if (after[i] != c->pf_chk_canary_post[i]) c->pf_chk_canary_fail++;
        }
    }
    /* No proven composition => fail the prefill packet immediately; the
     * caller must not run real layers on an unproven lane mapping. */
    return c->pf_chk_comp_proven ? 0 : -94;
}
static void sc3_pf_swiglu_check_real(struct sc3_ctx *c, const uint16_t *G,
                                     const uint16_t *U, const uint16_t *A,
                                     uint32_t M, uint32_t layer) {
    uint32_t n = M * SC3_FFN_DIM;
    uint64_t base = (uint64_t)layer * n;
#pragma clang loop vectorize(disable)
    for (uint32_t i = 0; i < n; i++) {
        uint16_t e = sc3_pf_swiglu_scalar1(G[i], U[i]);
        if (A[i] != e) {
            c->pf_chk_real_mismatch++;
            if (c->pf_chk_real_first == UINT64_MAX) c->pf_chk_real_first = base + i;
        }
    }
    c->pf_chk_real_checked += n;
}
/* Telemetry s12 layout (non-overlapping; producer and host parser in
 * swigu_check.py must match exactly):
 *   bits 0..9   nc_mask      (bit0=NC1 .. bit8=NC9, bit9=NC-TG table guard)
 *   bits 10..13 widen_mask   (bit per comp 0..3)
 *   bits 14..17 comp_mask    (bit per comp 0..3; zero-fallback required)
 *   bits 18..25 selected_comp
 *   bits 26..33 comp_fb0 (8b)  bits 34..41 comp_fb1  bits 42..49 comp_fb2
 *   bits 50..57 comp_fb3      bit58 comp_proven      bits 59..63 reserved 0
 * s13 = nc1_obs | nc2_obs<<16 | nc7_obs<<32 | nc4_obs<<48 (16b each). */
static void sc3_pf_swiglu_publish_check(struct sc3_ctx *c) {
    if (sc3_pf_sigtab_ok(c)) {
        float *tab = sc3_pf_sigtab_ptr(c);
        const uint32_t *after = (const uint32_t *)(tab + 65536u);
        for (uint32_t i = 0; i < 8u; i++) {
            if (after[i] != c->pf_chk_canary_post[i]) c->pf_chk_canary_fail++;
        }
    }
    uint64_t real_fb = c->pf_swiglu_fallbacks - c->pf_chk_synth_fallbacks;
    c->pfprof[0] = 0x53574943484B3101ULL;
    c->pfprof[1] = c->pf_chk_real_mismatch;
    c->pfprof[2] = c->pf_chk_real_first;
    c->pfprof[3] = c->pf_chk_real_checked;
    c->pfprof[4] = c->pf_chk_synth_mismatch;
    c->pfprof[5] = c->pf_chk_synth_checked;
    c->pfprof[6] = c->pf_chk_nonfinite_mismatch;
    c->pfprof[7] = c->pf_chk_nonfinite_checked;
    c->pfprof[8] = c->pf_chk_pack_mismatch;
    c->pfprof[9] = c->pf_chk_pack_checked;
    c->pfprof[10] = c->pf_chk_tail_mismatch;
    c->pfprof[11] = c->pf_chk_tail_checked;
    c->pfprof[12] = (uint64_t)(c->pf_chk_nc_mask & 0x3FFu) |
                   ((uint64_t)(c->pf_chk_widen_mask & 0xFu) << 10) |
                   ((uint64_t)(c->pf_chk_comp_mask & 0xFu) << 14) |
                   ((uint64_t)(c->pf_swiglu_comp & 0xFFu) << 18) |
                   ((uint64_t)(c->pf_chk_comp_fb[0] & 0xFFu) << 26) |
                   ((uint64_t)(c->pf_chk_comp_fb[1] & 0xFFu) << 34) |
                   ((uint64_t)(c->pf_chk_comp_fb[2] & 0xFFu) << 42) |
                   ((uint64_t)(c->pf_chk_comp_fb[3] & 0xFFu) << 50) |
                   ((uint64_t)(c->pf_chk_comp_proven & 1u) << 58);
    c->pfprof[13] = (uint64_t)c->pf_chk_nc_obs13;
    c->pfprof[14] = (uint64_t)(uint32_t)c->pf_chk_widen_mismatch |
                   (c->pf_chk_synth_fallbacks << 32);
    c->pfprof[15] = (uint64_t)(uint32_t)real_fb |
                    (c->pf_chk_canary_fail << 32) |
                    ((uint64_t)(c->pf_sig_built ? 1u : 0u) << 48);
}
#endif /* SC3_P3_PF_SWIGLU_CHECK */
#endif /* SC3_P3_PF_SWIGLU_HVX */
static float sc3_m5_rsqrt_f32(float x) {
    if (x <= 0.0f) return 0.0f;
    uint32_t i;
    memcpy(&i, &x, 4);
    i = 0x5f375a86u - (i >> 1);
    float y;
    memcpy(&y, &i, 4);
    float xh = 0.5f * x;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return y;
}
#if defined(SC3_P3_PF_RMSNORM_POOL)
/* RMSNorm row-parallel pool fan-out (kind 12; kind 11 is the validated
 * twogen table-build kind in the stacked baseline). Per-row scalar
 * sequential ss + verbatim rsqrt (seed 0x5f375a86) are preserved, so
 * inv is bit-identical; only the apply+pack step is HVX per lane with
 * the validated association (x*inv)*gamma. Rows are never split across
 * threads (static contiguous partitions), so no rounding changes.
 * Mirrors the validated SwiGLU-pool window protocol exactly. */
static int sc3_m5_pool_quiesce(struct sc3_ctx *c);
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
static uint64_t pf_rms_chk_tid_rows[SC3_P3_NTHREADS];
#endif
/* Scalar-direct/fallback body: sequential ss + verbatim rsqrt (the
 * validated loops' semantics). The apply step uses the same explicit
 * HVX idiom as the row core under a short internal lock (scalar-cast
 * fallback when the lock is unavailable): the compiler's standalone
 * auto-vectorized apply in this function deviated from scalar
 * semantics in dev probes (95/10240 at p5 layer 0), while a fully
 * scalar apply is libcall-bound (~86 ms fallback wall). The ss loop
 * is pragma-forced scalar so no reassociation can occur. */
__attribute__((noinline)) static void sc3_pf_rmsnorm_scalar_rows(
        struct sc3_ctx *c, const float *xr0, uint16_t *ar0, const float *gamma,
        uint32_t M, float inv_d, float eps, uint32_t n) {
    for (uint32_t m = 0; m < M; m++) {
        const float *xr = xr0 + (uint64_t)m * n;
        uint16_t *ar = ar0 + (uint64_t)m * n;
        float ss = 0.0f;
#pragma clang loop vectorize(disable)
        for (uint32_t i = 0; i < n; i++) ss += xr[i] * xr[i];
        float inv = sc3_m5_rsqrt_f32(ss * inv_d + eps);
        int locked = 0;
        if (c && !c->main_hvx_locked) {
            if (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0) {
                locked = 1;
                c->main_hvx_locked = 1;
            }
        }
        if (locked) {
            const HVX_Vector iv = elem_splatf(inv);
            uint32_t i = 0;
            for (; i + 64u <= n; i += 64u) {
                HVX_Vector v0 = sc3_vload(xr + i);
                HVX_Vector v1 = sc3_vload(xr + i + 32u);
                HVX_Vector g0 = sc3_vload(gamma + i);
                HVX_Vector g1 = sc3_vload(gamma + i + 32u);
                HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, iv), g0);
                HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v1, iv), g1);
                sc3_vstore(ar + i, sc3_hvx_f32_to_f16(p0, p1));
            }
            for (; i < n; i++) ar[i] = sc3_m5_f32_to_f16(xr[i] * inv * gamma[i]);
            (void)qurt_hvx_unlock();
            c->main_hvx_locked = 0;
        } else {
#pragma clang loop vectorize(disable)
            for (uint32_t i = 0; i < n; i++) ar[i] = sc3_m5_f32_to_f16(xr[i] * inv * gamma[i]);
        }
    }
}
__attribute__((noinline)) static void sc3_pf_rmsnorm_row_core(
        const float *xr, const float *gamma, uint16_t *ar,
        float inv_d, float eps, uint32_t n) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += xr[i] * xr[i];
    float inv = sc3_m5_rsqrt_f32(ss * inv_d + eps);
    const HVX_Vector iv = elem_splatf(inv);
    for (uint32_t i = 0; i + 64u <= n; i += 64u) {
        HVX_Vector v0 = sc3_vload(xr + i);
        HVX_Vector v1 = sc3_vload(xr + i + 32u);
        HVX_Vector g0 = sc3_vload(gamma + i);
        HVX_Vector g1 = sc3_vload(gamma + i + 32u);
        HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, iv), g0);
        HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v1, iv), g1);
        sc3_vstore(ar + i, sc3_hvx_f32_to_f16(p0, p1));
    }
}
__attribute__((noinline)) static void sc3_p3_run_pf_rmsnorm_work(
        const struct sc3_p3_job *j, uint32_t tid) {
    uint32_t m0 = (j->pf_rms_m * tid) / SC3_P3_NTHREADS;
    uint32_t m1 = (j->pf_rms_m * (tid + 1u)) / SC3_P3_NTHREADS;
    for (uint32_t m = m0; m < m1; m++) {
        sc3_pf_rmsnorm_row_core(j->pf_rms_x + (uint64_t)m * j->pf_rms_n,
                                j->pf_rms_gamma,
                                j->pf_rms_out + (uint64_t)m * j->pf_rms_n,
                                j->pf_rms_inv_d, j->pf_rms_eps, j->pf_rms_n);
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
        pf_rms_chk_tid_rows[tid]++;
#endif
    }
}
__attribute__((noinline)) static int sc3_pf_pool_rmsnorm_run_n(
        struct sc3_ctx *c, const float *xr0, uint16_t *ar0,
        const float *gamma, uint32_t M, uint32_t n, float inv_d, float eps) {
    uint64_t seg_t0 = HAP_perf_get_qtimer_count();
    if (M == 0u) return 0;
    if (M < SC3_P3_NTHREADS || !c || c->pool_created != SC3_P3_NWORKERS) {
        if (xr0 && ar0 && gamma)
            sc3_pf_rmsnorm_scalar_rows(c, xr0, ar0, gamma, M, inv_d, eps, n);
        if (c) {
            uint64_t seg_t1 = HAP_perf_get_qtimer_count();
            c->pf_rms_seg_guard += seg_t1 - seg_t0;
        }
        return 0;
    }
    int fb = 0;
    if (!c->hdr || !c->s_base || !xr0 || !ar0 || !gamma) fb = 1;
    else {
        if ((((uintptr_t)xr0 | (uintptr_t)ar0) & 127u) != 0u) fb = 1;
        if ((n & 63u) != 0u) fb = 1;
        if (!fb) {
            if (atomic_load_explicit(&c->pool_active, memory_order_acquire) != 0u) fb = 1;
            else if (atomic_load_explicit(&c->pool_hvx_locked, memory_order_acquire) != 0u) fb = 1;
            else if (c->main_hvx_locked) fb = 1;
        }
    }
    {
        uint64_t seg_t1 = HAP_perf_get_qtimer_count();
        c->pf_rms_seg_guard += seg_t1 - seg_t0;
        seg_t0 = seg_t1;
    }
    if (fb) {
        sc3_pf_rmsnorm_scalar_rows(c, xr0, ar0, gamma, M, inv_d, eps, n);
        c->pf_rms_tier_a++;
        return 0;
    }
    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
    for (uint32_t wi = 0; wi < c->pool_created; wi++)
        (void)qurt_sem_up(&c->pool_go[wi]);
    int lock_rc;
#if defined(SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL)
    lock_rc = (c->pf_rms_force_lockfail != 0u) ? -1 : qurt_hvx_lock(QURT_HVX_MODE_128B);
#else
    lock_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
#endif
    {
        uint64_t seg_t1 = HAP_perf_get_qtimer_count();
        c->pf_rms_seg_dispatch += seg_t1 - seg_t0;
    }
    if (lock_rc != 0) {
        uint64_t q0 = HAP_perf_get_qtimer_count();
        int qrc = sc3_m5_pool_quiesce(c);
        c->pf_rms_seg_quiesce += HAP_perf_get_qtimer_count() - q0;
        if (qrc) return qrc;
        sc3_pf_rmsnorm_scalar_rows(c, xr0, ar0, gamma, M, inv_d, eps, n);
        c->pf_rms_tier_a++;
        return 0;
    }
    c->main_hvx_locked = 1;
    c->p3_job.job_kind = 12u;
    c->p3_job.pf_rms_x = xr0;
    c->p3_job.pf_rms_out = ar0;
    c->p3_job.pf_rms_gamma = gamma;
    c->p3_job.pf_rms_inv_d = inv_d;
    c->p3_job.pf_rms_eps = eps;
    c->p3_job.pf_rms_m = M;
    c->p3_job.pf_rms_n = n;
    atomic_store_explicit(&c->pool_done, 0u, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1u, memory_order_acq_rel);
    int timed_out = 0;
#if defined(SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT)
    timed_out = (c->pf_rms_force_timeout != 0u) ? 1 : 0;
#endif
    if (!timed_out) {
        uint64_t ms0 = HAP_perf_get_qtimer_count();
        sc3_p3_run_pf_rmsnorm_work(&c->p3_job, SC3_P3_NWORKERS);
        uint64_t ms1 = HAP_perf_get_qtimer_count();
        c->pf_rms_seg_mainslice += ms1 - ms0;
        uint64_t wt0 = ms1;
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { timed_out = 1; break; }
        }
        c->pf_rms_seg_donespin += HAP_perf_get_qtimer_count() - wt0;
        if (!timed_out && atomic_load_explicit(&c->pool_bad, memory_order_acquire) != 0)
            timed_out = 1;
    }
    if (timed_out) {
        uint64_t u0 = HAP_perf_get_qtimer_count();
        if (c->main_hvx_locked) { (void)qurt_hvx_unlock(); c->main_hvx_locked = 0; }
        c->pf_rms_seg_unlock += HAP_perf_get_qtimer_count() - u0;
        uint64_t q0 = HAP_perf_get_qtimer_count();
        int qrc = sc3_m5_pool_quiesce(c);
        c->pf_rms_seg_quiesce += HAP_perf_get_qtimer_count() - q0;
        if (qrc) return qrc;
        sc3_pf_rmsnorm_scalar_rows(c, xr0, ar0, gamma, M, inv_d, eps, n);
        c->pf_rms_tier_b++;
        return 0;
    }
    c->pf_rms_windows++;
    c->pf_rms_rows += (uint64_t)M;
    {
        uint64_t u0 = HAP_perf_get_qtimer_count();
        if (c->main_hvx_locked) { (void)qurt_hvx_unlock(); c->main_hvx_locked = 0; }
        c->pf_rms_seg_unlock += HAP_perf_get_qtimer_count() - u0;
    }
    {
        uint64_t q0 = HAP_perf_get_qtimer_count();
        int qrc = sc3_m5_pool_quiesce(c);
        c->pf_rms_seg_quiesce += HAP_perf_get_qtimer_count() - q0;
        if (qrc) return qrc;
    }
    return 0;
}
__attribute__((noinline)) static int sc3_pf_pool_rmsnorm_run(
        struct sc3_ctx *c, const float *xr0, uint16_t *ar0,
        const float *gamma, uint32_t M, float inv_d, float eps) {
    return sc3_pf_pool_rmsnorm_run_n(c, xr0, ar0, gamma, M, SC3_D_MODEL, inv_d, eps);
}
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
static inline uint32_t sc3_pf_rms_chk_fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float sc3_pf_rms_chk_frd32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t sc3_pf_rms_chk_rng(uint32_t *s) {
    uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x; return x;
}
static uint32_t sc3_pf_rms_chk_fp16_class(uint16_t b) {
    if (((b >> 10) & 31u) != 31u) return 0u;
    return (b & 1023u) ? 2u : 1u;
}
static float pf_rms_chk_xbuf[2048] __attribute__((aligned(128)));
static float pf_rms_chk_gbuf[2048 + 8u] __attribute__((aligned(128)));
static uint16_t pf_rms_chk_obuf[2048] __attribute__((aligned(128)));
static uint16_t pf_rms_chk_obuf2[2048] __attribute__((aligned(128)));
/* CHECK-only apply replica with the validated association (and a
 * wrong-association falsifier variant): same intrinsics sequence as
 * the row core apply loop, caller must hold the HVX lock. */
static void sc3_pf_rms_chk_apply(const float *x, const float *g, float inv,
                                 uint16_t *out, uint32_t n, int wrong_assoc) {
    const HVX_Vector iv = elem_splatf(inv);
    for (uint32_t i = 0; i + 64u <= n; i += 64u) {
        HVX_Vector v0 = sc3_vload(x + i);
        HVX_Vector v1 = sc3_vload(x + i + 32u);
        HVX_Vector g0 = sc3_vload(g + i);
        HVX_Vector g1 = sc3_vload(g + i + 32u);
        HVX_Vector p0, p1;
        if (wrong_assoc) {
            p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, g0), iv);
            p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v1, g1), iv);
        } else {
            p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, iv), g0);
            p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v1, iv), g1);
        }
        sc3_vstore(out + i, sc3_hvx_f32_to_f16(p0, p1));
    }
}
static int sc3_pf_rms_chk_prod_finite(float p) {
    return ((sc3_pf_rms_chk_fbits(p) >> 23) & 0xFFu) != 0xFFu;
}
static void sc3_pf_rms_chk_record(struct sc3_ctx *c, uint32_t section,
                                  uint32_t tc, uint32_t i, float prod) {
    c->pf_rms_chk_synth_mm++;
    if (section == 0u) c->pf_rms_chk_mm_row++;
    else if (section == 1u) c->pf_rms_chk_mm_direct++;
    else if (section == 2u) c->pf_rms_chk_mm_wrongoracle++;
    else if (section == 3u) c->pf_rms_chk_mm_offset++;
    else c->pf_rms_chk_mm_bnd++;
    if (c->pf_rms_chk_synth_first == 0xFFFFFFFFu) {
        c->pf_rms_chk_synth_first = section | (tc << 3) | (i << 11);
        c->pf_rms_chk_synth_first_prod = sc3_pf_rms_chk_fbits(prod);
    }
}
static void sc3_pf_rms_chk_class_cmp(struct sc3_ctx *c, uint16_t got, float prod) {
    uint16_t e = sc3_m5_f32_to_f16(prod);
    uint32_t ce = sc3_pf_rms_chk_fp16_class(e);
    uint32_t co = sc3_pf_rms_chk_fp16_class(got);
    c->pf_rms_chk_nonfin_checked++;
    if (ce != co || (ce == 1u && e != got)) c->pf_rms_chk_nonfin_mm++;
}
static uint64_t sc3_pf_rms_chk_sat12(uint64_t v) { return v > 4095u ? 4095u : v; }
static int sc3_pf_rmsnorm_synthetic(struct sc3_ctx *c, float inv_d, float eps) {
    static const uint32_t x_exp[8] = { 0u, 80u, 110u, 127u, 140u, 150u, 160u, 127u };
    static const uint32_t g_exp[5] = { 0u, 100u, 127u, 140u, 112u };
    uint32_t rng = 0x9E3779B9u;
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != 0) return -94;
    c->main_hvx_locked = 1;
    /* (a) finite row-core sweep: 128 rows x 2048 = 262144 elements. */
    for (uint32_t tc = 0; tc < 128u; tc++) {
        for (uint32_t i = 0; i < 2048u; i++) {
            uint32_t r = sc3_pf_rms_chk_rng(&rng);
            uint32_t xb, gb;
            if (tc == 0u) { xb = 0u; }
            else if (tc == 1u) { xb = 0x3F800000u; }
            else {
                uint32_t e = x_exp[(i + tc) & 7u];
                xb = ((r & 0x80000000u) ? 0x80000000u : 0u) | (e << 23) |
                     (e == 0u ? (r & 0x7FFFFFu) : (r & 0x7FFFFFu));
            }
            uint32_t r2 = sc3_pf_rms_chk_rng(&rng);
            if (tc == 1u) { gb = 0x3F800000u; }
            else {
                uint32_t e = g_exp[(i * 3u + tc) % 5u];
                gb = ((r2 & 0x80000000u) ? 0x80000000u : 0u) | (e << 23) | (r2 & 0x7FFFFFu);
            }
            if ((i & 255u) == 0u && tc >= 2u) gb = 0x3F800000u;
            pf_rms_chk_xbuf[i] = sc3_pf_rms_chk_frd32(xb);
            pf_rms_chk_gbuf[i] = sc3_pf_rms_chk_frd32(gb);
        }
        for (uint32_t i = 0; i < 2048u; i++) pf_rms_chk_obuf[i] = 0xABAB;
        sc3_pf_rmsnorm_row_core(pf_rms_chk_xbuf, pf_rms_chk_gbuf, pf_rms_chk_obuf,
                                inv_d, eps, 2048u);
        float ss = 0.0f;
#pragma clang loop vectorize(disable)
        for (uint32_t i = 0; i < 2048u; i++) ss += pf_rms_chk_xbuf[i] * pf_rms_chk_xbuf[i];
        float inv = sc3_m5_rsqrt_f32(ss * inv_d + eps);
        for (uint32_t i = 0; i < 2048u; i++) {
            float prod = pf_rms_chk_xbuf[i] * inv * pf_rms_chk_gbuf[i];
            if (!sc3_pf_rms_chk_prod_finite(prod)) {
                sc3_pf_rms_chk_class_cmp(c, pf_rms_chk_obuf[i], prod);
                continue;
            }
            uint16_t e = sc3_m5_f32_to_f16(prod);
            c->pf_rms_chk_synth_checked++;
            if (pf_rms_chk_obuf[i] != e)
                sc3_pf_rms_chk_record(c, 0u, tc, i, prod);
        }
    }
    /* (b) direct apply sweep over independent inv values, gamma byte
     * offsets 0,4,..,28, overflow boundary through the product, and
     * the wrong-association falsifier sharing the same data. */
    {
        static const float inv_set[8] = { 0.0f, 1.0f, -1.0f, 1e-6f, 1e6f,
                                          1e-30f, 1e30f, 12345.678f };
        static const float xvals[16] = {
            0.0f, -0.0f, 1.0f, -1.0f, 65504.0f, 65519.0f, 65520.0f, 65536.0f,
            5.9604645e-8f, -5.9604645e-8f, 1e-20f, 1e20f, 3.0f, -2.5f, 0.1f, 1234.5f };
        static const float gvals[6] = { 0.0f, 1.0f, -1.0f, 65504.0f, 1e-30f, 2.0f };
        for (uint32_t t = 0; t < 8u; t++) {
            float inv = (t == 7u) ? sc3_m5_rsqrt_f32(eps) : inv_set[t];
            for (uint32_t i = 0; i < 2048u; i++) {
                pf_rms_chk_xbuf[i] = xvals[(i + t) & 15u] *
                    (1.0f + 0.03125f * (float)(sc3_pf_rms_chk_rng(&rng) & 15u));
                pf_rms_chk_gbuf[i] = gvals[(i * 5u + t) % 6u];
                pf_rms_chk_obuf2[i] = 0xABAB;
            }
            sc3_pf_rms_chk_apply(pf_rms_chk_xbuf, pf_rms_chk_gbuf, inv,
                                 pf_rms_chk_obuf, 2048u, 0);
            sc3_pf_rms_chk_apply(pf_rms_chk_xbuf, pf_rms_chk_gbuf, inv,
                                 pf_rms_chk_obuf2, 2048u, 1);
            for (uint32_t i = 0; i < 2048u; i++) {
                float prod = pf_rms_chk_xbuf[i] * inv * pf_rms_chk_gbuf[i];
                /* wrong-association oracle: (x*g)*inv in scalar order */
                float wp = pf_rms_chk_xbuf[i] * pf_rms_chk_gbuf[i] * inv;
                if (!sc3_pf_rms_chk_prod_finite(prod) ||
                    !sc3_pf_rms_chk_prod_finite(wp)) {
                    sc3_pf_rms_chk_class_cmp(c, pf_rms_chk_obuf[i], prod);
                    continue;
                }
                uint16_t e = sc3_m5_f32_to_f16(prod);
                uint16_t we = sc3_m5_f32_to_f16(wp);
                c->pf_rms_chk_synth_checked++;
                if (pf_rms_chk_obuf[i] != e)
                    sc3_pf_rms_chk_record(c, 1u, t, i, prod);
                if ((pf_rms_chk_obuf2)[i] != we)
                    sc3_pf_rms_chk_record(c, 2u, t, i, wp);
                if ((pf_rms_chk_obuf2)[i] != e) c->pf_rms_chk_wrongassoc_mm++;
            }
            /* gamma byte offsets 0,4,..,28 (element offsets 0..7). */
            if (t < 8u) {
                for (uint32_t off = 0; off < 8u; off++) {
                    sc3_pf_rms_chk_apply(pf_rms_chk_xbuf, pf_rms_chk_gbuf + off, inv,
                                         pf_rms_chk_obuf, 64u, 0);
                    for (uint32_t i = 0; i < 64u; i++) {
                        float prod = pf_rms_chk_xbuf[i] * inv *
                                     pf_rms_chk_gbuf[off + i];
                        if (!sc3_pf_rms_chk_prod_finite(prod)) {
                            sc3_pf_rms_chk_class_cmp(c, pf_rms_chk_obuf[i], prod);
                            continue;
                        }
                        uint16_t e = sc3_m5_f32_to_f16(prod);
                        c->pf_rms_chk_synth_checked++;
                        if (pf_rms_chk_obuf[i] != e)
                            sc3_pf_rms_chk_record(c, 3u, t, i, prod);
                    }
                }
            }
        }
        /* overflow-boundary products with inv=1, gamma=1: x near the
         * FP16 overflow rounding boundary through the product. */
        for (uint32_t i = 0; i < 2048u; i++) {
            static const float bnd[8] = { 65504.0f, 65519.0f, 65520.0f, 65536.0f,
                                          65535.0f, 65521.0f, -65520.0f, -65536.0f };
            pf_rms_chk_xbuf[i] = bnd[i & 7u];
            pf_rms_chk_gbuf[i] = 1.0f;
        }
        sc3_pf_rms_chk_apply(pf_rms_chk_xbuf, pf_rms_chk_gbuf, 1.0f, pf_rms_chk_obuf, 2048u, 0);
        for (uint32_t i = 0; i < 2048u; i++) {
            float prod = pf_rms_chk_xbuf[i] * 1.0f * pf_rms_chk_gbuf[i];
            if (!sc3_pf_rms_chk_prod_finite(prod)) {
                sc3_pf_rms_chk_class_cmp(c, pf_rms_chk_obuf[i], prod);
                continue;
            }
            uint16_t e = sc3_m5_f32_to_f16(prod);
            c->pf_rms_chk_synth_checked++;
            if (pf_rms_chk_obuf[i] != e)
                sc3_pf_rms_chk_record(c, 4u, 0u, i, prod);
        }
    }
    /* (b2) mantissa-rich wrong-association falsifier sweep (NC-4):
     * random-mantissa x/gamma make (x*g)*inv differ from (x*inv)*g
     * after FP16 rounding on a nonzero fraction of elements. */
    {
        static const float fals_inv[4] = { 0.37f, 1.73f, 123.456f, 0.00123f };
        static const uint32_t f_exp[3] = { 110u, 127u, 140u };
        for (uint32_t tc = 0; tc < 32u; tc++) {
            float inv = fals_inv[tc & 3u];
            for (uint32_t i = 0; i < 2048u; i++) {
                uint32_t r = sc3_pf_rms_chk_rng(&rng);
                uint32_t r2 = sc3_pf_rms_chk_rng(&rng);
                uint32_t xe = f_exp[(i + tc) % 3u];
                uint32_t ge = f_exp[(i * 3u + tc) % 3u];
                pf_rms_chk_xbuf[i] = sc3_pf_rms_chk_frd32(
                    ((r & 0x80000000u) ? 0x80000000u : 0u) | (xe << 23) | (r & 0x7FFFFFu));
                pf_rms_chk_gbuf[i] = sc3_pf_rms_chk_frd32(
                    ((r2 & 0x80000000u) ? 0x80000000u : 0u) | (ge << 23) | (r2 & 0x7FFFFFu));
            }
            sc3_pf_rms_chk_apply(pf_rms_chk_xbuf, pf_rms_chk_gbuf, inv,
                                 pf_rms_chk_obuf, 2048u, 1);
            for (uint32_t i = 0; i < 2048u; i++) {
                float prod = pf_rms_chk_xbuf[i] * inv * pf_rms_chk_gbuf[i];
                if (!sc3_pf_rms_chk_prod_finite(prod)) {
                    sc3_pf_rms_chk_class_cmp(c, pf_rms_chk_obuf[i], prod);
                    continue;
                }
                uint16_t e = sc3_m5_f32_to_f16(prod);
                c->pf_rms_chk_synth_checked++;
                if (pf_rms_chk_obuf[i] != e) c->pf_rms_chk_wrongassoc_mm++;
            }
        }
    }
    /* (c) nonfinite class-only: Inf/NaN in x/gamma/inv via direct apply
     * and one row-core row. */
    {
        static const float nf_x[4] = { 1e30f, -1e30f, 0.0f, 1.0f };
        float infv = sc3_pf_rms_chk_frd32(0x7F800000u);
        float ninf = sc3_pf_rms_chk_frd32(0xFF800000u);
        float nanv = sc3_pf_rms_chk_frd32(0x7FC00000u);
        static const float nf_inv[4] = { 1.0f, 1e-30f, 1e30f, 0.0f };
        (void)nf_x;
        for (uint32_t t = 0; t < 4u; t++) {
            for (uint32_t i = 0; i < 2048u; i++) {
                pf_rms_chk_xbuf[i] = (i & 3u) == 0u ? infv :
                    (i & 3u) == 1u ? nanv : (i & 3u) == 2u ? ninf : 2.0f;
                pf_rms_chk_gbuf[i] = (i & 7u) == 0u ? nanv :
                    (i & 7u) == 1u ? infv : 1.5f;
            }
            sc3_pf_rms_chk_apply(pf_rms_chk_xbuf, pf_rms_chk_gbuf, nf_inv[t],
                                 pf_rms_chk_obuf, 2048u, 0);
            for (uint32_t i = 0; i < 2048u; i++) {
                uint16_t e = sc3_m5_f32_to_f16(pf_rms_chk_xbuf[i] * nf_inv[t] * pf_rms_chk_gbuf[i]);
                uint32_t ce = sc3_pf_rms_chk_fp16_class(e);
                uint32_t co = sc3_pf_rms_chk_fp16_class(pf_rms_chk_obuf[i]);
                c->pf_rms_chk_nonfin_checked++;
                if (ce != co || (ce == 1u && e != pf_rms_chk_obuf[i])) c->pf_rms_chk_nonfin_mm++;
            }
        }
        for (uint32_t i = 0; i < 2048u; i++) {
            pf_rms_chk_xbuf[i] = (i == 17u) ? infv : (i == 99u) ? nanv : 0.5f;
            pf_rms_chk_gbuf[i] = 1.25f;
        }
        sc3_pf_rmsnorm_row_core(pf_rms_chk_xbuf, pf_rms_chk_gbuf, pf_rms_chk_obuf,
                                inv_d, eps, 2048u);
        float ss = 0.0f;
#pragma clang loop vectorize(disable)
        for (uint32_t i = 0; i < 2048u; i++) ss += pf_rms_chk_xbuf[i] * pf_rms_chk_xbuf[i];
        float inv = sc3_m5_rsqrt_f32(ss * inv_d + eps);
        for (uint32_t i = 0; i < 2048u; i++) {
            uint16_t e = sc3_m5_f32_to_f16(pf_rms_chk_xbuf[i] * inv * pf_rms_chk_gbuf[i]);
            uint32_t ce = sc3_pf_rms_chk_fp16_class(e);
            uint32_t co = sc3_pf_rms_chk_fp16_class(pf_rms_chk_obuf[i]);
            c->pf_rms_chk_nonfin_checked++;
            if (ce != co || (ce == 1u && e != pf_rms_chk_obuf[i])) c->pf_rms_chk_nonfin_mm++;
        }
    }
    c->main_hvx_locked = 0;
    (void)qurt_hvx_unlock();
    if (c->pf_rms_chk_synth_mm != 0u || c->pf_rms_chk_nonfin_mm != 0u ||
        c->pf_rms_chk_wrongassoc_mm == 0u)
        return -94;
    return 0;
}
static int sc3_pf_rmsnorm_check_real(struct sc3_ctx *c, const float *xr0,
                                     const uint16_t *ar0, const float *gamma,
                                     uint32_t M, float inv_d, float eps,
                                     uint32_t layer, uint32_t slot) {
    for (uint32_t m = 0; m < M; m++) {
        const float *xr = xr0 + (uint64_t)m * SC3_D_MODEL;
        const uint16_t *ar = ar0 + (uint64_t)m * SC3_D_MODEL;
        float ss = 0.0f;
#pragma clang loop vectorize(disable)
        for (uint32_t i = 0; i < SC3_D_MODEL; i++) ss += xr[i] * xr[i];
        float inv = sc3_m5_rsqrt_f32(ss * inv_d + eps);
#pragma clang loop vectorize(disable)
        for (uint32_t i = 0; i < SC3_D_MODEL; i++) {
            uint16_t e = sc3_m5_f32_to_f16(xr[i] * inv * gamma[i]);
            c->pf_rms_chk_real_checked++;
            if (ar[i] != e) {
                c->pf_rms_chk_real_mm++;
                if (c->pf_rms_chk_real_first == 0xFFFFFFFFu)
                    c->pf_rms_chk_real_first = layer | (slot << 6) | (m << 7) | (i << 13);
            }
        }
    }
    if (c->pf_rms_chk_real_mm != 0u) return -95;
    return 0;
}
static void sc3_pf_rmsnorm_publish_check(struct sc3_ctx *c) {
    uint64_t wall = c->pfprof[1] + c->pfprof[6];
    c->pfprof[0] = 0x524D53504F4F4C32ULL;
    c->pfprof[1] = wall;
    c->pfprof[2] = (pf_rms_chk_tid_rows[0] & 0xFFFu) |
                   ((pf_rms_chk_tid_rows[1] & 0xFFFu) << 12) |
                   ((pf_rms_chk_tid_rows[2] & 0xFFFu) << 24) |
                   ((pf_rms_chk_tid_rows[3] & 0xFFFu) << 36) |
                   ((pf_rms_chk_tid_rows[4] & 0xFFFu) << 48);
    c->pfprof[3] = c->pf_rms_seg_guard;
    c->pfprof[4] = c->pf_rms_seg_dispatch;
    c->pfprof[5] = c->pf_rms_seg_mainslice;
    c->pfprof[6] = c->pf_rms_seg_donespin;
    c->pfprof[7] = c->pf_rms_seg_unlock;
    c->pfprof[8] = c->pf_rms_seg_quiesce;
    c->pfprof[9] = c->pf_rms_windows | (c->pf_rms_rows << 32);
    c->pfprof[10] = c->pf_rms_tier_a | (c->pf_rms_tier_b << 32);
    c->pfprof[11] = sc3_pf_rms_chk_sat12(c->pf_rms_chk_mm_row) |
                    (sc3_pf_rms_chk_sat12(c->pf_rms_chk_mm_direct) << 12) |
                    (sc3_pf_rms_chk_sat12(c->pf_rms_chk_mm_wrongoracle) << 24) |
                    (sc3_pf_rms_chk_sat12(c->pf_rms_chk_mm_offset) << 36) |
                    (sc3_pf_rms_chk_sat12(c->pf_rms_chk_mm_bnd) << 48);
    c->pfprof[12] = c->pf_rms_chk_real_mm | (c->pf_rms_chk_real_checked << 32);
    c->pfprof[13] = (uint64_t)c->pf_rms_chk_synth_first |
                    (c->pf_rms_chk_synth_checked << 22) |
                    ((c->pf_rms_chk_nonfin_checked & 0x3FFFu) << 42) |
                    ((c->pf_rms_chk_nonfin_mm > 255u ? 255u : c->pf_rms_chk_nonfin_mm) << 56);
    c->pfprof[14] = (uint64_t)c->pf_rms_chk_synth_first_prod |
                    (c->pf_rms_chk_wrongassoc_mm << 32);
    c->pfprof[15] = (pf_rms_chk_tid_rows[5] & 0xFFFu) |
                    ((pf_rms_chk_tid_rows[6] & 0xFFFu) << 12) |
                    ((pf_rms_chk_tid_rows[7] & 0xFFFu) << 24) |
                    (c->pf_rms_chk_fbshape << 48);
    if (c->pf_rms_chk_real_mm != 0u)
        c->pfprof[3] = (uint64_t)c->pf_rms_chk_real_first;
}
#endif /* SC3_P3_PF_RMSNORM_POOL_CHECK */
#if defined(SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL) || defined(SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT)
#ifdef SC3_P3_PFPROF
static void sc3_pf_rmsnorm_publish_force(struct sc3_ctx *c) {
    uint64_t wall = c->pfprof[1] + c->pfprof[6];
    c->pfprof[0] = 0x524D53504F4F4C31ULL;
    c->pfprof[1] = wall;
    c->pfprof[2] = c->pf_rms_windows;
    c->pfprof[3] = c->pf_rms_rows;
    c->pfprof[4] = c->pf_rms_tier_a;
    c->pfprof[5] = c->pf_rms_tier_b;
    c->pfprof[6] = c->pf_rms_seg_guard;
    c->pfprof[7] = c->pf_rms_seg_dispatch;
    c->pfprof[8] = c->pf_rms_seg_mainslice;
    c->pfprof[9] = c->pf_rms_seg_donespin;
    c->pfprof[10] = c->pf_rms_seg_unlock;
    c->pfprof[11] = c->pf_rms_seg_quiesce;
    for (uint32_t i = 12u; i < 16u; i++) c->pfprof[i] = 0u;
}
#endif
#endif
#endif /* SC3_P3_PF_RMSNORM_POOL */
static int sc3_m5_pool_quiesce(struct sc3_ctx *c) {
    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
    uint64_t t0 = HAP_perf_get_qtimer_count();
    while (atomic_load_explicit(&c->pool_hvx_locked, memory_order_acquire) != 0u) {
        if (HAP_perf_get_qtimer_count() - t0 > 384000000ull) return -91;
    }
    return 0;
}
static inline void sc3_m5_flush_inv(void *p, size_t n) {
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)p, (qurt_size_t)n,
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}
static inline void sc3_m5_inv(void *p, size_t n) {
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)p, (qurt_size_t)n,
                         QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
}
#ifdef SC3_HMX_LIFE_PROBE
/* Dev-only Stage-0 HMX lifecycle probe (requires SC3_P3_PFPROF; never in
 * validated builds). Per-projection-kind QTimer sums (ticks) of the gap
 * segments outside ticks_total, per-group discarded stage ticks, and
 * telemetry. Published at prefill end packed into the 128B PFPROF block
 * (see sc3_m5_life_probe_publish); layouts A (single) / B (batch). */
static uint64_t lp_flushA[SC3_DK_NKIND];
static uint64_t lp_flushC[SC3_DK_NKIND];
static uint64_t lp_outside[SC3_DK_NKIND]; /* gemm call wall - ticks_total/file exec span */
static uint64_t lp_invC[SC3_DK_NKIND];
static uint64_t lp_ticks[SC3_DK_NKIND];   /* per-kind ticks_total (or proj exec span) */
static uint64_t lp_stage[4][5];           /* per group: act_prep, dequant, hmx, out_pack, dma_wait */
static uint32_t lp_calls;                 /* gemm spawn cycles per chunk */
static int32_t lp_lock_rc;
static uint32_t lp_n_hvx;
static uint32_t lp_res_quiesce_bad;       /* resident wakes with pool/main HVX locked */

static uint32_t sc3_m5_lp_group(uint32_t kind) {
    if (kind <= SC3_DK_V) return 0u;          /* QKV */
    if (kind == SC3_DK_O) return 1u;
    if (kind <= SC3_DK_UP) return 2u;         /* GATE,UP */
    return 3u;                                /* DOWN */
}
static void sc3_m5_life_probe_reset(void) {
    memset(lp_flushA, 0, sizeof(lp_flushA));
    memset(lp_flushC, 0, sizeof(lp_flushC));
    memset(lp_outside, 0, sizeof(lp_outside));
    memset(lp_invC, 0, sizeof(lp_invC));
    memset(lp_ticks, 0, sizeof(lp_ticks));
    memset(lp_stage, 0, sizeof(lp_stage));
    lp_calls = 0u;
    lp_lock_rc = 0;
    lp_n_hvx = 0u;
    lp_res_quiesce_bad = 0u;
}
static void sc3_m5_life_probe_publish(struct sc3_ctx *c, uint32_t M) {
    uint32_t w[32];
    uint32_t hdr1 = M | (lp_n_hvx << 16) | (((uint32_t)c->vtcm_size >> 16) << 24);
    w[0] = 0u; w[1] = hdr1; w[2] = lp_calls; w[3] = (uint32_t)lp_lock_rc;
#if defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
    { /* pack C (0x484C5033): Stage-2 resident counters, dev only.
       w2=spawns w3=joins w4=wakes w5=lock_fail_hvx w6=lock_fail_hmx
       w7=wake_timeouts w8/w9=wake_ticks_total(lo/hi) w10=wake_median
       w11=wake_p95(sorted[(95*(n-1))/100]) w12=wake_max w13=wake_min
       w14=wake_n w15/w16=scales_ticks_total(lo/hi) w17=spawn_ticks
       w18=join_ticks w19=plan_ticks w20=setup_ticks w21=lp_calls
       w22=wake_quiesce_bad w23=hmx_lock_rc w24..w31=0. Ticks @19.2MHz. */
        sc3_hmx_life_probe_t mp;
        sc3_hmx_life_probe_get(&mp);
        uint64_t sorted[256];
        uint32_t n = mp.res_wake_n;
        if (n > 256u) n = 256u;
        for (uint32_t i = 0u; i < n; i++) sorted[i] = mp.res_wake_samples[i];
        for (uint32_t i = 1u; i < n; i++) {
            uint64_t v = sorted[i];
            uint32_t j = i;
            while (j > 0u && sorted[j - 1u] > v) { sorted[j] = sorted[j - 1u]; j--; }
            sorted[j] = v;
        }
        w[0] = 0x484C5033u;
        w[2] = mp.res_spawns;
        w[3] = mp.res_joins;
        w[4] = mp.res_wakes;
        w[5] = mp.res_lock_fail_hvx;
        w[6] = mp.res_lock_fail_hmx;
        w[7] = mp.res_wake_timeouts;
        w[8] = (uint32_t)mp.res_wake_ticks_total;
        w[9] = (uint32_t)(mp.res_wake_ticks_total >> 32);
        w[10] = n ? (uint32_t)sorted[n / 2u] : 0u;
        w[11] = n ? (uint32_t)sorted[(95u * (n - 1u)) / 100u] : 0u;
        w[12] = n ? (uint32_t)sorted[n - 1u] : 0u;
        w[13] = n ? (uint32_t)sorted[0] : 0u;
        w[14] = n;
        w[15] = (uint32_t)mp.res_scales_ticks_total;
        w[16] = (uint32_t)(mp.res_scales_ticks_total >> 32);
        w[17] = (uint32_t)mp.spawn_ticks;
        w[18] = (uint32_t)mp.join_ticks;
        w[19] = (uint32_t)mp.plan_ticks;
        w[20] = (uint32_t)mp.setup_ticks;
        w[21] = lp_calls;
        w[22] = lp_res_quiesce_bad;
        w[23] = (uint32_t)mp.res_wakes ? (uint32_t)lp_lock_rc : 0u;
        w[24] = w[25] = w[26] = w[27] = w[28] = 0u;
        for (uint32_t i = 29u; i < 32u; i++) w[i] = 0u;
#if defined(SC3_P3_PF_STAGE3_CONV_HVX)
        w[24] = (uint32_t)c->pf_s3_fallbacks;      /* stage3 fallbacks */
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL)
        w[25] = (uint32_t)c->pf_rms_tier_a;        /* rmsnorm tier A */
        w[26] = (uint32_t)c->pf_rms_tier_b;        /* rmsnorm tier B */
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL)
        w[27] = (uint32_t)c->pf_pool_fallbacks;    /* swiglu pool fallbacks */
#endif
#if defined(SC3_P3_PF_SWIGLU_HVX)
        w[28] = (uint32_t)c->pf_swiglu_fallbacks;  /* swiglu fallbacks */
#endif
    }
#elif defined(SC3_M5_HMX_BATCH)
    sc3_hmx_life_probe_t mp;
    sc3_hmx_life_probe_get(&mp);
    w[0] = 0x484C5032u; /* pack B: batch mode */
    for (uint32_t g = 0u; g < 4u; g++) {
        uint64_t gt = 0u;
        for (uint32_t k = 0u; k < SC3_DK_NKIND; k++)
            if (sc3_m5_lp_group(k) == g) gt += lp_ticks[k];
        w[4u + g] = (uint32_t)gt;
        for (uint32_t s = 0u; s < 5u; s++)
            w[8u + g * 5u + s] = (uint32_t)lp_stage[g][s];
    }
    w[28] = (uint32_t)mp.plan_ticks;
    w[29] = (uint32_t)mp.setup_ticks;
    w[30] = (uint32_t)mp.spawn_ticks;
    w[31] = (uint32_t)mp.join_ticks;
#else
    w[0] = 0x484C5031u; /* pack A: single-projection mode */
    for (uint32_t k = 0u; k < SC3_DK_NKIND; k++) {
        w[4u + k * 4u + 0u] = (uint32_t)lp_flushA[k];
        w[4u + k * 4u + 1u] = (uint32_t)lp_flushC[k];
        w[4u + k * 4u + 2u] = (uint32_t)lp_outside[k];
        w[4u + k * 4u + 3u] = (uint32_t)lp_invC[k];
    }
#endif
    for (uint32_t i = 0u; i < 16u; i++)
        c->pfprof[i] = (uint64_t)w[2u * i] | ((uint64_t)w[2u * i + 1u] << 32);
}
#endif /* SC3_HMX_LIFE_PROBE */
static int sc3_m5_hmx_proj(struct sc3_ctx *c, uint32_t desc_idx, uint32_t M,
                           const uint16_t *A_f16, uint16_t *C_f16) {
    const struct sc3_desc *d = &c->hdr->desc[desc_idx]; if (SC3_DESC_IS_EXT(c, d)) return -51;
#ifdef SC3_HMX_LIFE_PROBE
    const uint32_t lp_kind = desc_idx % SC3_DK_NKIND;
    uint64_t lp_t0 = HAP_perf_get_qtimer_count();
#endif
    sc3_m5_flush_inv((void *)A_f16, (size_t)M * d->K * 2u);
#ifdef SC3_HMX_LIFE_PROBE
    { uint64_t lp_t1 = HAP_perf_get_qtimer_count();
      lp_flushA[lp_kind] += lp_t1 - lp_t0; lp_t0 = lp_t1; }
#endif
    sc3_m5_flush_inv(C_f16, (size_t)M * d->R * 2u);
#ifdef SC3_HMX_LIFE_PROBE
    { uint64_t lp_t1 = HAP_perf_get_qtimer_count();
      lp_flushC[lp_kind] += lp_t1 - lp_t0; lp_t0 = lp_t1; }
#endif
    int rc;
#ifdef SC3_P3_PFPROF
    sc3_hmx_prefill_stats_t pfst;
    memset(&pfst, 0, sizeof(pfst));
#ifdef SC3_HMX_LIFE_PROBE
    uint64_t lp_c0 = HAP_perf_get_qtimer_count();
#if defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
    if (atomic_load_explicit(&c->pool_hvx_locked, memory_order_acquire) != 0u ||
        c->main_hvx_locked) lp_res_quiesce_bad++;
#endif
#endif
#if defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
    {
        sc3_hmx_prefill_proj_t one;
        sc3_hmx_prefill_stats_t one_pst, one_tst;
        if (d->mode == SC3_MODE_Q41_ACTB) one.mode = SC3_HMX_MODE_735;
#ifdef SC3_ALL_FORMATS
        else if (d->mode == SC3_HMX_MODE_754 || sc3_qk_tiles_ok(d->mode, d->K)) one.mode = d->mode;
#endif
        else if (d->mode == SC3_MODE_Q40_ACTB) one.mode = SC3_HMX_MODE_734;
        else return -51;
        one.N = d->R; one.K = d->K;
        one.W = sc3_w_ptr(c, d);
        one.A_f16 = A_f16; one.C_f16 = C_f16;
        memset(&one_pst, 0, sizeof(one_pst));
        memset(&one_tst, 0, sizeof(one_tst));
        rc = sc3_hmx_resident_wake(c->hmx_ctx, M, &one, 1u, &one_pst, &one_tst);
        if (rc == 0) pfst = one_tst;
    }
#else
    if (d->mode == SC3_MODE_Q41_ACTB) {
        rc = sc3_hmx_gemm_m735(c->hmx_ctx, M, d->R, d->K,
                               sc3_w_ptr(c, d), A_f16, C_f16, 1u, &pfst);
    } else if (d->mode == SC3_MODE_Q40_ACTB) {
        rc = sc3_hmx_gemm_m734(c->hmx_ctx, M, d->R, d->K,
                               sc3_w_ptr(c, d), A_f16, C_f16, 1u, &pfst);
    } else {
        return -51;
    }
#endif
    if (rc == 0) c->pfprof[14] += pfst.ticks_total;
#ifdef SC3_HMX_LIFE_PROBE
    if (rc == 0) {
        uint64_t lp_wall = HAP_perf_get_qtimer_count() - lp_c0;
        uint32_t lp_g = sc3_m5_lp_group(lp_kind);
        lp_calls++;
        lp_lock_rc = pfst.hmx_lock_rc;
        lp_n_hvx = pfst.n_hvx_threads;
        lp_ticks[lp_kind] += pfst.ticks_total;
        lp_outside[lp_kind] += (lp_wall >= pfst.ticks_total)
                               ? (lp_wall - pfst.ticks_total) : 0u;
        lp_stage[lp_g][0] += pfst.ticks_act_prep;
        lp_stage[lp_g][1] += pfst.ticks_dequant;
        lp_stage[lp_g][2] += pfst.ticks_hmx;
        lp_stage[lp_g][3] += pfst.ticks_out_pack;
        lp_stage[lp_g][4] += pfst.ticks_dma_wait;
    }
#endif
#else
#if defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
    {
        sc3_hmx_prefill_proj_t one;
        if (d->mode == SC3_MODE_Q41_ACTB) one.mode = SC3_HMX_MODE_735;
#ifdef SC3_ALL_FORMATS
        else if (d->mode == SC3_HMX_MODE_754 || sc3_qk_tiles_ok(d->mode, d->K)) one.mode = d->mode;
#endif
        else if (d->mode == SC3_MODE_Q40_ACTB) one.mode = SC3_HMX_MODE_734;
        else return -51;
        one.N = d->R; one.K = d->K;
        one.W = sc3_w_ptr(c, d);
        one.A_f16 = A_f16; one.C_f16 = C_f16;
        rc = sc3_hmx_resident_wake(c->hmx_ctx, M, &one, 1u, NULL, NULL);
    }
#else
    if (d->mode == SC3_MODE_Q41_ACTB) {
        rc = sc3_hmx_gemm_m735(c->hmx_ctx, M, d->R, d->K,
                               sc3_w_ptr(c, d), A_f16, C_f16, 1u, NULL);
    } else if (d->mode == SC3_MODE_Q40_ACTB) {
        rc = sc3_hmx_gemm_m734(c->hmx_ctx, M, d->R, d->K,
                               sc3_w_ptr(c, d), A_f16, C_f16, 1u, NULL);
    } else {
        return -51;
    }
#endif
#endif
#ifdef SC3_HMX_LIFE_PROBE
    { uint64_t lp_t1 = HAP_perf_get_qtimer_count();
      lp_t0 = lp_t1; }
#endif
    sc3_m5_inv(C_f16, (size_t)M * d->R * 2u);
#ifdef SC3_HMX_LIFE_PROBE
    lp_invC[lp_kind] += HAP_perf_get_qtimer_count() - lp_t0;
#endif
    return rc;
}
#ifdef SC3_M5_HMX_BATCH
/* Group batch wrapper (Stage-1 candidate): one spawn/join window for a
 * back-to-back independent projection group sharing one A (QKV or GU).
 * A flush once per group; C flush/inv per projection retained verbatim.
 * O/DOWN keep the single-projection path above, untouched. */
static int sc3_m5_hmx_batch(struct sc3_ctx *c, const uint32_t *desc_idx,
                            uint32_t n, uint32_t M, const uint16_t *A_f16,
                            uint16_t **C_f16) {
    if (n == 0u || n > 3u) return -51;
    sc3_hmx_prefill_proj_t projs[3];
    for (uint32_t j = 0u; j < n; j++) {
        const struct sc3_desc *d = &c->hdr->desc[desc_idx[j]];
        if (d->mode == SC3_MODE_Q41_ACTB) projs[j].mode = SC3_HMX_MODE_735;
#ifdef SC3_ALL_FORMATS
        else if (d->mode == SC3_HMX_MODE_754 || sc3_qk_tiles_ok(d->mode, d->K)) projs[j].mode = d->mode;
#endif
        else if (d->mode == SC3_MODE_Q40_ACTB) projs[j].mode = SC3_HMX_MODE_734;
        else return -51;
        if (j > 0u && d->K != projs[0].K) return -51;
        projs[j].N = d->R;
        projs[j].K = d->K;
        if (SC3_DESC_IS_EXT(c, d)) return -51; projs[j].W = sc3_w_ptr(c, d);
        projs[j].A_f16 = A_f16;
        projs[j].C_f16 = C_f16[j];
    }
    int rc;
#ifdef SC3_HMX_LIFE_PROBE
    uint64_t lp_t0 = HAP_perf_get_qtimer_count();
#endif
    sc3_m5_flush_inv((void *)A_f16, (size_t)M * projs[0].K * 2u);
#ifdef SC3_HMX_LIFE_PROBE
    { uint64_t lp_t1 = HAP_perf_get_qtimer_count();
      lp_flushA[desc_idx[0] % SC3_DK_NKIND] += lp_t1 - lp_t0; lp_t0 = lp_t1; }
#endif
    for (uint32_t j = 0u; j < n; j++) {
        sc3_m5_flush_inv(C_f16[j], (size_t)M * projs[j].N * 2u);
#ifdef SC3_HMX_LIFE_PROBE
        { uint64_t lp_t1 = HAP_perf_get_qtimer_count();
          lp_flushC[desc_idx[j] % SC3_DK_NKIND] += lp_t1 - lp_t0; lp_t0 = lp_t1; }
#endif
    }
#ifdef SC3_P3_PFPROF
    sc3_hmx_prefill_stats_t pst[3];
    sc3_hmx_prefill_stats_t tst;
    memset(pst, 0, sizeof(pst));
    memset(&tst, 0, sizeof(tst));
#ifdef SC3_HMX_LIFE_PROBE
    uint64_t lp_c0 = HAP_perf_get_qtimer_count();
#if defined(SC3_M5_HMX_RESIDENT)
    if (atomic_load_explicit(&c->pool_hvx_locked, memory_order_acquire) != 0u ||
        c->main_hvx_locked) lp_res_quiesce_bad++;
#endif
#endif
#if defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
    rc = sc3_hmx_resident_wake(c->hmx_ctx, M, projs, n, pst, &tst);
#else
    rc = sc3_hmx_prefill_multi_gemm(c->hmx_ctx, M, projs, n, 1u, pst, &tst);
#endif
    if (rc == 0) {
        uint64_t sum_ticks = 0u;
        for (uint32_t j = 0u; j < n; j++) sum_ticks += pst[j].ticks_total;
        c->pfprof[14] += sum_ticks;
#ifdef SC3_HMX_LIFE_PROBE
        uint64_t lp_wall = HAP_perf_get_qtimer_count() - lp_c0;
        uint64_t lp_out = (lp_wall >= sum_ticks) ? (lp_wall - sum_ticks) : 0u;
        lp_calls++;
        lp_lock_rc = tst.hmx_lock_rc;
        lp_n_hvx = tst.n_hvx_threads;
        for (uint32_t j = 0u; j < n; j++) {
            uint32_t lp_kind = desc_idx[j] % SC3_DK_NKIND;
            uint32_t lp_g = sc3_m5_lp_group(lp_kind);
            lp_ticks[lp_kind] += pst[j].ticks_total;
            lp_outside[lp_kind] += lp_out / n; /* equal split, DERIVED */
            lp_stage[lp_g][0] += pst[j].ticks_act_prep;
            lp_stage[lp_g][1] += pst[j].ticks_dequant;
            lp_stage[lp_g][2] += pst[j].ticks_hmx;
            lp_stage[lp_g][3] += pst[j].ticks_out_pack;
            lp_stage[lp_g][4] += pst[j].ticks_dma_wait;
        }
#endif
    }
#else
#if defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
    rc = sc3_hmx_resident_wake(c->hmx_ctx, M, projs, n, NULL, NULL);
#else
    rc = sc3_hmx_prefill_multi_gemm(c->hmx_ctx, M, projs, n, 1u, NULL, NULL);
#endif
#endif
    for (uint32_t j = 0u; j < n; j++) {
#ifdef SC3_HMX_LIFE_PROBE
        uint64_t lp_t1 = HAP_perf_get_qtimer_count(); lp_t0 = lp_t1;
#endif
        sc3_m5_inv(C_f16[j], (size_t)M * projs[j].N * 2u);
#ifdef SC3_HMX_LIFE_PROBE
        lp_invC[desc_idx[j] % SC3_DK_NKIND] += HAP_perf_get_qtimer_count() - lp_t0;
#endif
    }
    return rc;
}
#endif /* SC3_M5_HMX_BATCH */
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK)
/* Bit-proof vehicle (dev CHECK-exclusive builds only; synthetic runs
 * at packet start before the pool window, publish rides PFPROF last).
 * Widen: exhaustive 65536-pattern sweep per comp vs scalar
 * sc3_m5_fp16_to_f32 through the verbatim fused-slice idiom
 * (sc3_pf_widen64 via sc3_pf_s3_widen128 for slices); finite+subnormal
 * and Inf bits must match exactly, NaN class-only. Pack:
 * sc3_hvx_f32_to_f16 vs scalar sc3_m5_f32_to_f16 over edge + attn-like
 * + >=1M random finite inputs; finite mismatch must be 0, NaN
 * class-only. NC-S31/S32 planted defects must be detected. */
static inline uint32_t sc3_s3c_fbits(float x) {
    union { float f; uint32_t u; } t;
    t.f = x;
    return t.u;
}
static inline float sc3_s3c_frd32(uint32_t u) {
    union { float f; uint32_t u; } t;
    t.u = u;
    return t.f;
}
static inline uint32_t sc3_s3c_fp16_class(uint16_t u) {
    uint32_t exp = ((uint32_t)u >> 10) & 31u;
    uint32_t man = (uint32_t)u & 1023u;
    if (exp == 31u) return man ? 2u : 1u;
    return 0u;
}
static inline uint32_t sc3_s3c_rng_next(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}
static inline int sc3_s3c_widen_bad(float actual, uint16_t pat) {
    float e = sc3_m5_fp16_to_f32(pat);
    uint32_t cls = sc3_s3c_fp16_class(pat);
    uint32_t eb = sc3_s3c_fbits(e);
    uint32_t rb = sc3_s3c_fbits(actual);
    if (cls == 2u) {
        return !(((eb >> 23) & 255u) == 255u && (eb & 0x7FFFFFu) != 0u &&
                 ((rb >> 23) & 255u) == 255u && (rb & 0x7FFFFFu) != 0u);
    }
    return eb != rb;
}
static inline int sc3_s3c_pack_bad(float v, uint16_t o) {
    uint16_t e = sc3_m5_f32_to_f16(v);
    if (sc3_s3c_fp16_class(e) == 2u) return sc3_s3c_fp16_class(o) != 2u;
    return e != o;
}
static inline int sc3_s3c_is_nonfinite_f32(float v) {
    return ((sc3_s3c_fbits(v) >> 23) & 255u) == 255u;
}
static void sc3_s3c_pack_batch(struct sc3_ctx *c, const float *vf) {
    uint16_t po[64] __attribute__((aligned(128)));
    HVX_Vector h = sc3_hvx_f32_to_f16(sc3_vload(vf), sc3_vload(vf + 32u));
    sc3_vstore(po, h);
    for (uint32_t k = 0; k < 64u; k++) {
        int bad = sc3_s3c_pack_bad(vf[k], po[k]);
        if (sc3_s3c_is_nonfinite_f32(vf[k])) {
            c->pf_s3c_pack_nf_checked++;
            if (bad) c->pf_s3c_pack_nf_mm++;
        } else {
            c->pf_s3c_pack_fin_checked++;
            if (bad) c->pf_s3c_pack_fin_mm++;
        }
    }
}
static int sc3_pf_s3conv_synthetic(struct sc3_ctx *c) {
    uint16_t pats[64] __attribute__((aligned(128)));
    uint16_t pats128[128];
    float tmpf[64] __attribute__((aligned(128)));
    float buf128[128] __attribute__((aligned(128)));
    float vf[64] __attribute__((aligned(128)));
    const HVX_Vector one16 = Q6_Vh_vsplat_R(0x3C00);
    const uint32_t comp_used = SC3_PF_SWIGLU_COMP_DEFAULT;
    c->pf_s3c_comp_used = comp_used;
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
        c->pf_s3c_widen_fin_mm += 65536u;
        c->pf_s3c_pack_fin_mm += 1u;
        return -95;
    }
    c->main_hvx_locked = 1;
    /* Widen exhaustive sweep, comps 0..3 (pins the lane composition). */
    for (uint32_t comp = 0; comp < 4u; comp++) {
        uint32_t mm_fin = 0u, mm_nf = 0u, ck_fin = 0u, ck_nf = 0u;
        for (uint32_t base = 0; base < 65536u; base += 64u) {
            for (uint32_t k = 0; k < 64u; k++) pats[k] = (uint16_t)(base + k);
            HVX_Vector o0, o1;
            sc3_pf_widen64(sc3_vload(pats), one16, comp, &o0, &o1);
            sc3_vstore(tmpf, o0);
            sc3_vstore(tmpf + 32u, o1);
            for (uint32_t k = 0; k < 64u; k++) {
                int bad = sc3_s3c_widen_bad(tmpf[k], pats[k]);
                if (sc3_s3c_fp16_class(pats[k]) == 2u) { ck_nf++; mm_nf += (uint32_t)bad; }
                else { ck_fin++; mm_fin += (uint32_t)bad; }
            }
        }
        if (mm_fin == 0u && mm_nf == 0u) c->pf_s3c_comp_mask |= (1u << comp);
        if (comp == comp_used) {
            c->pf_s3c_widen_fin_mm = mm_fin;
            c->pf_s3c_widen_fin_checked = ck_fin;
            c->pf_s3c_widen_nf_mm = mm_nf;
            c->pf_s3c_widen_nf_checked = ck_nf;
        }
    }
    /* Fused-slice sweep: per-head 128-wide slices vs scalar oracle. */
    for (uint32_t h = 0; h < 16u; h++) {
        for (uint32_t k = 0; k < 128u; k++)
            pats128[k] = (uint16_t)(((h * 128u + k) * 40503u + 12345u) & 0xFFFFu);
        sc3_pf_s3_widen128(pats128, comp_used, buf128);
        for (uint32_t k = 0; k < 128u; k++) {
            c->pf_s3c_slice_checked++;
            if (sc3_s3c_widen_bad(buf128[k], pats128[k])) c->pf_s3c_slice_mm++;
        }
    }
    /* NC-S31: planted 1-element widen corruption must be detected. */
    {
        uint32_t mm = 0u;
        for (uint32_t k = 0; k < 128u; k++) pats128[k] = (uint16_t)(0x3800u + k);
        sc3_pf_s3_widen128(pats128, comp_used, buf128);
        buf128[17] += 1.0f;
        for (uint32_t k = 0; k < 128u; k++)
            if (sc3_s3c_widen_bad(buf128[k], pats128[k])) mm++;
        c->pf_s3c_nc31_mm = mm;
        if (mm == 1u) c->pf_s3c_nc_mask |= (1u << 0);
    }
    /* NC-S32: planted pack lane swap (halves) must be detected. */
    {
        uint16_t po[64], po2[64];
        uint32_t mm = 0u;
        for (uint32_t k = 0; k < 64u; k++) vf[k] = (float)k - 32.0f;
        {
            HVX_Vector hh = sc3_hvx_f32_to_f16(sc3_vload(vf), sc3_vload(vf + 32u));
            sc3_vstore(po, hh);
        }
        for (uint32_t k = 0; k < 64u; k++) po2[k] = po[(k + 32u) & 63u];
        for (uint32_t k = 0; k < 64u; k++)
            if (sc3_s3c_pack_bad(vf[k], po2[k])) mm++;
        c->pf_s3c_nc32_mm = mm;
        if (mm > 0u) c->pf_s3c_nc_mask |= (1u << 1);
    }
    /* NC-S32 widen lane swap (o0/o1 halves exchanged) must be detected. */
    {
        uint32_t mm = 0u;
        for (uint32_t k = 0; k < 128u; k++) pats128[k] = (uint16_t)(0x3800u + k);
        for (uint32_t half = 0; half < 2u; half++) {
            HVX_Vector o0, o1;
            sc3_pf_widen64(sc3_vload(pats128 + half * 64u), one16, comp_used, &o0, &o1);
            sc3_vstore(tmpf, o1);
            sc3_vstore(tmpf + 32u, o0);
            for (uint32_t k = 0; k < 64u; k++)
                if (sc3_s3c_widen_bad(tmpf[k], pats128[half * 64u + k])) mm++;
        }
        c->pf_s3c_nc32b_mm = mm;
        if (mm > 0u) c->pf_s3c_nc_mask |= (1u << 2);
    }
    /* Pack corpus: edges, fp16-exact sweep (incl subnormal edges),
     * attn-like bounded values, >=1M random finite bit patterns. */
    {
        const uint32_t edge_bits[16] = {
            0x00000000u, 0x80000000u, 0x00000001u, 0x007FFFFFu,
            0x3F800000u, 0xBF800000u, 0x46FF0000u, 0x47000000u,
            0x477FE000u, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u,
            0x7FC00000u, 0xFFC00000u, 0x358637BDu, 0xB58637BDul
        };
        uint32_t fill = 0u;
        for (uint32_t i = 0; i < 16u; i++) {
            vf[fill++] = sc3_s3c_frd32(edge_bits[i]);
            if (fill == 64u) { sc3_s3c_pack_batch(c, vf); fill = 0u; }
        }
        for (uint32_t mag = 0; mag <= 0x7BFFu; mag++) {
            vf[fill++] = sc3_m5_fp16_to_f32((uint16_t)mag);
            if (fill == 64u) { sc3_s3c_pack_batch(c, vf); fill = 0u; }
            vf[fill++] = sc3_m5_fp16_to_f32((uint16_t)(mag | 0x8000u));
            if (fill == 64u) { sc3_s3c_pack_batch(c, vf); fill = 0u; }
        }
        if (fill) {
            while (fill < 64u) vf[fill++] = 0.0f;
            sc3_s3c_pack_batch(c, vf);
            fill = 0u;
        }
    }
    {
        uint32_t rng = 0x9E3779B9u;
        for (uint32_t done = 0; done < 262144u; done += 64u) {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t r = sc3_s3c_rng_next(&rng);
                vf[k] = ((float)((r >> 8) % 16001u) - 8000.0f) * 0.001f;
            }
            sc3_s3c_pack_batch(c, vf);
        }
        for (uint32_t done = 0; done < 1048576u; done += 64u) {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t r = sc3_s3c_rng_next(&rng);
                if (((r >> 23) & 255u) == 255u)
                    r = (r & 0x807FFFFFu) | (254u << 23);
                vf[k] = sc3_s3c_frd32(r);
            }
            sc3_s3c_pack_batch(c, vf);
        }
    }
    c->main_hvx_locked = 0;
    (void)qurt_hvx_unlock();
    if (c->pf_s3c_widen_fin_mm != 0u || c->pf_s3c_widen_nf_mm != 0u ||
        c->pf_s3c_pack_fin_mm != 0u || c->pf_s3c_pack_nf_mm != 0u ||
        c->pf_s3c_slice_mm != 0u ||
        !(c->pf_s3c_comp_mask & (1u << comp_used)) ||
        (c->pf_s3c_nc_mask & 7u) != 7u) {
        return -95;
    }
    return 0;
}
static void sc3_pf_s3conv_publish_check(struct sc3_ctx *c) {
    uint64_t s13w = c->pfprof[13];
    c->pfprof[0] = 0x535443484B310101ULL;
    c->pfprof[1] = s13w;
    c->pfprof[2] = c->pf_s3c_widen_fin_checked;
    c->pfprof[3] = c->pf_s3c_widen_fin_mm;
    c->pfprof[4] = c->pf_s3c_widen_nf_checked;
    c->pfprof[5] = c->pf_s3c_widen_nf_mm;
    c->pfprof[6] = c->pf_s3c_pack_fin_checked;
    c->pfprof[7] = c->pf_s3c_pack_fin_mm;
    c->pfprof[8] = c->pf_s3c_pack_nf_checked;
    c->pfprof[9] = c->pf_s3c_pack_nf_mm;
    c->pfprof[10] = c->pf_s3c_pack_real_mm;
    c->pfprof[11] = c->pf_s3c_pack_real_checked;
    c->pfprof[12] = (c->pf_s3c_slice_mm & 0xFFFFFFFFull) |
                   ((c->pf_s3c_slice_checked & 0xFFFFFFFFull) << 32);
    c->pfprof[13] = (uint64_t)c->pf_s3c_nc_mask |
                   ((uint64_t)c->pf_s3c_comp_mask << 8) |
                   ((uint64_t)c->pf_s3c_comp_used << 16);
    c->pfprof[14] = (uint64_t)c->pf_s3c_nc31_mm |
                   ((uint64_t)c->pf_s3c_nc32_mm << 16);
    c->pfprof[15] = (uint64_t)c->pf_s3c_nc32b_mm |
                   ((uint64_t)(uint32_t)c->pf_s3_windows << 16);
}
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL)
static void sc3_pf_s3conv_publish_force(struct sc3_ctx *c) {
    uint64_t s13w = c->pfprof[13];
    c->pfprof[0] = 0x5353464C31010101ULL;
    c->pfprof[1] = s13w;
    c->pfprof[2] = c->pf_s3_fallbacks;
    c->pfprof[3] = c->pf_s3_windows;
    for (uint32_t i = 4u; i < 16u; i++) c->pfprof[i] = 0u;
}
#endif
static int sc3_prefill_batch(struct sc3_ctx *c, uint32_t pos0, uint32_t M,
                             uint32_t *argmax_out, uint32_t *logits_off_out) {
    if (!c->hmx_ctx || M == 0u || M > 64u || pos0 + M > SC3_SEQ_MAX) return -51;
#ifdef SC3_P3_PFPROF
    memset(c->pfprof, 0, 128);
#endif
#ifdef SC3_HMX_LIFE_PROBE
    sc3_m5_life_probe_reset();
    sc3_hmx_life_probe_reset();
#endif
#if defined(SC3_P3_PF_SWIGLU_HVX)
    c->pf_sig_built = 0u;
    c->pf_swiglu_comp = SC3_PF_SWIGLU_COMP_DEFAULT;
    c->pf_swiglu_fallbacks = 0u;
    c->main_hvx_locked = 0;
#if defined(SC3_P3_PF_SWIGLU_POOL)
    c->pf_pool_fallbacks = 0u;
    c->pf_pool_tier_a = 0u;
    c->pf_pool_tier_b = 0u;
    c->pf_pool_windows = 0u;
    c->pf_pool_elems = 0u;
    c->pf_pool_last_n = 0u;
#if defined(SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL)
    c->pf_pool_force_lockfail = 1u;
#else
    c->pf_pool_force_lockfail = 0u;
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT)
    c->pf_pool_force_timeout = 1u;
#else
    c->pf_pool_force_timeout = 0u;
#endif
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE)
    c->pf_wake_sum = 0u;
    c->pf_wake_windows = 0u;
#endif
#ifdef SC3_P3_PF_SWIGLU_CHECK
    c->pf_chk_real_mismatch = 0u;
    c->pf_chk_real_first = UINT64_MAX;
    c->pf_chk_real_checked = 0u;
    c->pf_chk_synth_mismatch = 0u;
    c->pf_chk_synth_checked = 0u;
    c->pf_chk_nonfinite_mismatch = 0u;
    c->pf_chk_nonfinite_checked = 0u;
    c->pf_chk_pack_mismatch = 0u;
    c->pf_chk_pack_checked = 0u;
    c->pf_chk_tail_mismatch = 0u;
    c->pf_chk_tail_checked = 0u;
    c->pf_chk_widen_mismatch = 0u;
    c->pf_chk_nc_mask = 0u;
    c->pf_chk_widen_mask = 0u;
    c->pf_chk_comp_mask = 0u;
    c->pf_chk_nc_obs13 = (uint64_t)0;
    c->pf_chk_canary_fail = 0u;
    c->pf_chk_synth_fallbacks = 0u;
    c->pf_chk_comp_fb[0] = 0u; c->pf_chk_comp_fb[1] = 0u;
    c->pf_chk_comp_fb[2] = 0u; c->pf_chk_comp_fb[3] = 0u;
    c->pf_chk_comp_proven = 0u;
    for (uint32_t ci = 0; ci < 8u; ci++) c->pf_chk_canary_post[ci] = 0u;
#endif
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL)
    c->pf_rms_windows = 0u;
    c->pf_rms_rows = 0u;
    c->pf_rms_tier_a = 0u;
    c->pf_rms_tier_b = 0u;
    c->pf_rms_seg_guard = 0u;
    c->pf_rms_seg_dispatch = 0u;
    c->pf_rms_seg_mainslice = 0u;
    c->pf_rms_seg_donespin = 0u;
    c->pf_rms_seg_unlock = 0u;
    c->pf_rms_seg_quiesce = 0u;
#if defined(SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL)
    c->pf_rms_force_lockfail = 1u;
#else
    c->pf_rms_force_lockfail = 0u;
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT)
    c->pf_rms_force_timeout = 1u;
#else
    c->pf_rms_force_timeout = 0u;
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
    c->pf_rms_chk_synth_mm = 0u;
    c->pf_rms_chk_synth_checked = 0u;
    c->pf_rms_chk_real_mm = 0u;
    c->pf_rms_chk_real_checked = 0u;
    c->pf_rms_chk_real_first = 0xFFFFFFFFu;
    c->pf_rms_chk_nonfin_mm = 0u;
    c->pf_rms_chk_nonfin_checked = 0u;
    c->pf_rms_chk_wrongassoc_mm = 0u;
    c->pf_rms_chk_fbshape = 0u;
    c->pf_rms_chk_mm_row = 0u;
    c->pf_rms_chk_mm_direct = 0u;
    c->pf_rms_chk_mm_wrongoracle = 0u;
    c->pf_rms_chk_mm_offset = 0u;
    c->pf_rms_chk_mm_bnd = 0u;
    c->pf_rms_chk_synth_first = 0xFFFFFFFFu;
    c->pf_rms_chk_synth_first_prod = 0u;
    for (uint32_t ti = 0; ti < SC3_P3_NTHREADS; ti++) pf_rms_chk_tid_rows[ti] = 0u;
#endif
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX)
    c->pf_s3_fallbacks = 0u;
    c->pf_s3_windows = 0u;
#if defined(SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL)
    c->pf_s3_force_lockfail = 1u;
#else
    c->pf_s3_force_lockfail = 0u;
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK)
    c->pf_s3c_widen_fin_mm = 0u; c->pf_s3c_widen_fin_checked = 0u;
    c->pf_s3c_widen_nf_mm = 0u; c->pf_s3c_widen_nf_checked = 0u;
    c->pf_s3c_pack_fin_mm = 0u; c->pf_s3c_pack_fin_checked = 0u;
    c->pf_s3c_pack_nf_mm = 0u; c->pf_s3c_pack_nf_checked = 0u;
    c->pf_s3c_pack_real_mm = 0u; c->pf_s3c_pack_real_checked = 0u;
    c->pf_s3c_slice_mm = 0u; c->pf_s3c_slice_checked = 0u;
    c->pf_s3c_nc_mask = 0u; c->pf_s3c_comp_mask = 0u; c->pf_s3c_comp_used = 0u;
    c->pf_s3c_nc31_mm = 0u; c->pf_s3c_nc32_mm = 0u; c->pf_s3c_nc32b_mm = 0u;
#endif
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH)
    c->pf_mb_fallbacks = 0u;
    c->pf_mb_windows = 0u;
#if defined(SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL)
    c->pf_mb_force_lockfail = 1u;
#else
    c->pf_mb_force_lockfail = 0u;
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT)
    c->pf_mb_force_timeout = 1u;
#else
    c->pf_mb_force_timeout = 0u;
#endif
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH)
    c->pf_ab_fallbacks = 0u;
    c->pf_ab_windows = 0u;
#if defined(SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL)
    c->pf_ab_force_lockfail = 1u;
#else
    c->pf_ab_force_lockfail = 0u;
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT)
    c->pf_ab_force_timeout = 1u;
#else
    c->pf_ab_force_timeout = 0u;
#endif
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK)
#if defined(SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL)
    c->pf_abpack_force_lockfail = 1u;
#else
    c->pf_abpack_force_lockfail = 0u;
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT)
    c->pf_abpack_force_timeout = 1u;
#else
    c->pf_abpack_force_timeout = 0u;
#endif
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK)
    c->pf_abc_mm = 0u;
    c->pf_abc_checked = 0u;
    c->pf_abc_first = 0xFFFFFFFFu;
#endif
    const struct sc3_header *hdr = c->hdr;
    uint8_t *S = c->s_base;
    uint8_t *stg = SC3_S_AT(S, c, hdr->stage_off);
    float    *X_f32 = (float    *)(stg + 0u);          /* 524,288 B */
    uint16_t *A_f16 = (uint16_t *)(stg + 524288u);     /* 786,432 B */
    uint16_t *Q_f16 = (uint16_t *)(stg + 1310720u);    /* 262,144 B */
    uint16_t *K_f16 = (uint16_t *)(stg + 1572864u);    /* 131,072 B */
    uint16_t *V_f16 = (uint16_t *)(stg + 1703936u);    /* 131,072 B */
    uint16_t *G_f16 = (uint16_t *)(stg + 1835008u);    /* 786,432 B */
    uint16_t *U_f16 = (uint16_t *)(stg + 2621440u);    /* 786,432 B */
    uint16_t *O_f16 = (uint16_t *)(stg + 3407872u);    /* 262,144 B */
    float *qpre     = (float *)(stg + 3670016u);       /*   8,192 B */
    float *qn       = (float *)(stg + 3678208u);       /*   8,192 B */
    float *q_tok    = (float *)(stg + 3686400u);       /*   8,192 B */
    float *kpre     = (float *)(stg + 3694592u);       /*   4,096 B */
    float *kn       = (float *)(stg + 3698688u);       /*   4,096 B */
    float *k_tok    = (float *)(stg + 3702784u);       /*   4,096 B */
    float *v_tok    = (float *)(stg + 3706880u);       /*   4,096 B */
    float *attn_tok = (float *)(stg + 3710976u);       /*   8,192 B */
#if defined(SC3_P3_PF_STAGE3_MBATCH)
    float *q_tile = (float *)(stg + SC3_PF_MB_QTILE_OFF); /* [M,2048] post-sigtab slack, guarded before use */
#endif
#if defined(SC3_P3_PF_STAGE3_ABATCH) || defined(SC3_P3_PF_STAGE3_AB_CHECK)
    float *ab_attn_tile = (float *)(stg + SC3_PF_AB_ATTN_TILE_OFF); /* [M,2048] f32 in A_f16 plane, guarded before use */
#endif
    float eps;
    uint32_t eps_bits = hdr->eps_bits;
    memcpy(&eps, &eps_bits, 4);
    const float *trig = (const float *)(SC3_S_AT(S, c, hdr->trig_off));
    const float log2e = 1.4426950408889634f;
    const float inv_d = 1.0f / (float)SC3_D_MODEL;
#ifdef SC3_P3_PFPROF
    uint64_t _pf_e0 = HAP_perf_get_qtimer_count();
#endif
    int rc = sc3_m5_pool_quiesce(c);
    if (rc) return rc;
    /* Copy M FP32 prompt embeddings staged by host in raw_out_off */
    memcpy(X_f32, SC3_S_AT(S, c, hdr->raw_out_off), (size_t)M * SC3_D_MODEL * sizeof(float));
#ifdef SC3_P3_PFPROF
    c->pfprof[0] += HAP_perf_get_qtimer_count() - _pf_e0;
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE)
    rc = sc3_pf_pool_wake_loop(c);
    if (rc) return rc;
#endif
#ifdef SC3_P3_PF_SWIGLU_CHECK
    rc = sc3_pf_swiglu_synthetic(c);
    if (rc) {
        /* Fail prefill immediately (no unproven real path): publish the
         * 128B telemetry slots, then return the error. */
        sc3_pf_swiglu_publish_check(c);
        memcpy(SC3_S_AT(S, c, hdr->raw_resid_off), c->pfprof, 128);
        return rc;
    }
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
    rc = sc3_pf_rmsnorm_synthetic(c, inv_d, eps);
    if (!rc) {
        uint64_t fb_before = c->pf_rms_tier_a;
        const float *g0 = (const float *)(c->w_base + hdr->attn_norm_off[0]);
        (void)sc3_pf_pool_rmsnorm_run_n(c, X_f32, A_f16 + 1, g0, 8u,
                                        SC3_D_MODEL, inv_d, eps);
        (void)sc3_pf_pool_rmsnorm_run_n(c, X_f32, A_f16, g0, 8u,
                                        SC3_D_MODEL - 1u, inv_d, eps);
        c->pf_rms_chk_fbshape = c->pf_rms_tier_a - fb_before;
        if (c->pf_rms_chk_fbshape != 2u) rc = -94;
    }
    if (rc) {
        sc3_pf_rmsnorm_publish_check(c);
        memcpy(SC3_S_AT(S, c, hdr->raw_resid_off), c->pfprof, 128);
        return rc;
    }
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK)
    rc = sc3_pf_s3conv_synthetic(c);
    if (rc) {
        sc3_pf_s3conv_publish_check(c);
        memcpy(SC3_S_AT(S, c, hdr->raw_resid_off), c->pfprof, 128);
        return rc;
    }
#endif
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
    rc = sc3_hmx_resident_begin(c->hmx_ctx);
    if (rc) return rc;
#endif
    for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
        const float *an = (const float *)(c->w_base + hdr->attn_norm_off[L]);
        const float *fn = (const float *)(c->w_base + hdr->ffn_norm_off[L]);
        const float *qg = (const float *)(c->w_base + hdr->q_norm_off[L]);
        const float *kg = (const float *)(c->w_base + hdr->k_norm_off[L]);
        /* 1. Batched attn RMSNorm -> A_f16 [M, 2048] */
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL)
        rc = sc3_pf_pool_rmsnorm_run(c, X_f32, A_f16, an, M, inv_d, eps);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
#else
        for (uint32_t m = 0; m < M; m++) {
            const float *xr = X_f32 + (size_t)m * SC3_D_MODEL;
            uint16_t *ar = A_f16 + (size_t)m * SC3_D_MODEL;
            float ss = 0.0f;
            for (uint32_t i = 0; i < SC3_D_MODEL; i++) ss += xr[i] * xr[i];
            float inv = sc3_m5_rsqrt_f32(ss * inv_d + eps);
            for (uint32_t i = 0; i < SC3_D_MODEL; i++) ar[i] = sc3_m5_f32_to_f16(xr[i] * inv * an[i]);
        }
#endif
#ifdef SC3_P3_PFPROF
          c->pfprof[1] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
        rc = sc3_pf_rmsnorm_check_real(c, X_f32, A_f16, an, M, inv_d, eps, L, 0u);
        if (rc) {
            sc3_pf_rmsnorm_publish_check(c);
            memcpy(SC3_S_AT(S, c, hdr->raw_resid_off), c->pfprof, 128);
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc;
        }
#endif
        /* 2. HMX Q, K, V */
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH)
        { const uint32_t descs_qkv[3] = { SC3_DESC_L(L, SC3_DK_Q), SC3_DESC_L(L, SC3_DK_K), SC3_DESC_L(L, SC3_DK_V) };
          uint16_t *cs_qkv[3] = { Q_f16, K_f16, V_f16 };
          rc = sc3_m5_hmx_batch(c, descs_qkv, 3u, M, A_f16, cs_qkv); }
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
#else
        rc = sc3_m5_hmx_proj(c, SC3_DESC_L(L, SC3_DK_Q), M, A_f16, Q_f16);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
        rc = sc3_m5_hmx_proj(c, SC3_DESC_L(L, SC3_DK_K), M, A_f16, K_f16);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
        rc = sc3_m5_hmx_proj(c, SC3_DESC_L(L, SC3_DK_V), M, A_f16, V_f16);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
#endif
#ifdef SC3_P3_PFPROF
          c->pfprof[2] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
        /* 3. Per-token QK-norm/RoPE, KV append (BF16 or Q8_0), causal M6 Flash-Decoding */
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
        atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
        for (uint32_t wi = 0; wi < c->pool_created; wi++)
            (void)qurt_sem_up(&c->pool_go[wi]);
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
            (void)sc3_m5_pool_quiesce(c);
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return -90;
        }
        c->main_hvx_locked = 1;
#if defined(SC3_P3_PF_STAGE3_AB_CHECK)
        /* CHECK-exclusive dump bit-equality vehicle (dev only,
         * POOL off): append all M tokens serially (verbatim locked
         * helpers), run the batched KV-head tasks serially over
         * the resident superblock IN PACK FORM (H6: the task's
         * epilogue HW-packs straight into the A_f16 plane buffer),
         * then recompute every query with the verbatim grouped
         * per-query attention over the same real Q rows and
         * bit-compare each fused fp16 element vs the scalar pack
         * of the reference row (exact uint16 equality, abs-diff
         * must be 0; checked = 28*M*2048). Proves the new pack call
         * site (lane order, addressing, disjointness) on real
         * rows. The normal per-token loop below then runs
         * unchanged (re-append is idempotent: identical
         * qknorm/quantize; A_f16 rows are rewritten by it). */
        if (M >= 1u && M <= 32u && pos0 + M <= 64u && sc3_pf_mb_qtile_ok(c, M)
            && sc3_pf_ab_attn_tile_ok(c, M)) {
            float *abc_qtile = (float *)(stg + SC3_PF_MB_QTILE_OFF);
            for (uint32_t m = 0; m < M; m++) {
                const uint16_t *qr = Q_f16 + (size_t)m * SC3_D_MODEL;
                const uint16_t *kr = K_f16 + (size_t)m * (SC3_N_KV_HEAD * SC3_HEAD_DIM);
                const uint16_t *vr = V_f16 + (size_t)m * (SC3_N_KV_HEAD * SC3_HEAD_DIM);
                const float *ct = trig + (pos0 + m) * SC3_HEAD_DIM;
                const float *st = ct + 64u;
                for (uint32_t i = 0; i < SC3_D_MODEL; i++) qpre[i] = sc3_m5_fp16_to_f32(qr[i]);
                for (uint32_t i = 0; i < SC3_N_KV_HEAD * SC3_HEAD_DIM; i++) {
                    kpre[i] = sc3_m5_fp16_to_f32(kr[i]);
                    v_tok[i] = sc3_m5_fp16_to_f32(vr[i]);
                }
                rc = sc3_locked_qknorm_rope(c, qpre, kpre, qg, kg, qn, kn,
                                            abc_qtile + (size_t)m * SC3_D_MODEL,
                                            k_tok, ct, st, eps);
                if (!rc) rc = sc3_locked_kv_append_all(c, L, pos0 + m, k_tok, v_tok);
                if (rc) break;
            }
            if (!rc) {
#ifdef SC3_M6_KV_Q8
                for (uint32_t kv = 0; kv < SC3_N_KV_HEAD && !rc; kv++)
                    rc = sc3_pf_ab_kv_head_task(c, L, pos0, M, kv, abc_qtile,
                                                ab_attn_tile, A_f16, c->ring, c->vtcm_base);
#endif
            }
            if (!rc) {
                for (uint32_t m = 0; m < M && !rc; m++) {
                    rc = sc3_attention_grouped(c, L, pos0 + m,
                                               abc_qtile + (size_t)m * SC3_D_MODEL,
                                               attn_tok);
                    if (rc) break;
                    const uint16_t *bat16 = A_f16 + (size_t)m * SC3_D_MODEL;
                    for (uint32_t i = 0; i < SC3_D_MODEL; i++) {
                        c->pf_abc_checked++;
                        if (sc3_m5_f32_to_f16(attn_tok[i]) != bat16[i]) {
                            c->pf_abc_mm++;
                            if (c->pf_abc_first == 0xFFFFFFFFu)
                                c->pf_abc_first = L * 65536u + m * 2048u + i;
                        }
                    }
                }
            }
            if (rc) {
                if (c->main_hvx_locked) { (void)qurt_hvx_unlock(); c->main_hvx_locked = 0; }
                (void)sc3_m5_pool_quiesce(c);
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
                return rc;
            }
        }
#endif
#if defined(SC3_P3_PF_STAGE3_MBATCH)
            /* Tier-A pre-dispatch guards (frozen): pool incomplete,
             * NC force flags, or q-tile guard fail (incl. M>32) never
             * dispatch kind 14; the verbatim per-token loop below runs
             * (kind-13 pooled, or coordinator widen + locked kind-4/5
             * serial-capable chain when the pool is incomplete). */
            int mb_on = 0;
            if (c->pool_created == SC3_P3_NWORKERS && !c->pf_mb_force_lockfail
                && !c->pf_s3_force_lockfail && sc3_pf_mb_qtile_ok(c, M))
                mb_on = 1;
            if (!mb_on) c->pf_mb_fallbacks++;
            if (mb_on) {
                /* Phase-2 batched path: one kind-14 gen appends all M
                 * tokens (coordinator range-cleans planes + bitmap in
                 * the dispatch tail), then per-token attention + pack
                 * with identical kernels and ordering. */
#ifdef SC3_P3_PFPROF
                uint64_t _pf_r = HAP_perf_get_qtimer_count();
#endif
                rc = sc3_locked_stage3_mb(c, L, pos0, M, Q_f16, K_f16, V_f16,
                                          qg, kg, q_tile, k_tok, trig, eps);
#ifdef SC3_P3_PFPROF
                if (!rc) c->pfprof[13] += HAP_perf_get_qtimer_count() - _pf_r;
#endif
                if (!rc) {
#if defined(SC3_P3_PF_STAGE3_ABATCH)
                    /* Tier-A pre-dispatch guards (frozen): BF16 KV
                     * (no superblock body; verbatim per-query path),
                     * multi-superblock positions (pos0+M>64; verbatim
                     * per-query path), attn-tile guard, or NC force
                     * flag never dispatch kind 15. */
                    int ab_on = 0;
#ifdef SC3_M6_KV_Q8
                    if (c->pool_created == SC3_P3_NWORKERS && !c->pf_ab_force_lockfail
#if defined(SC3_P3_PF_STAGE3_ABPACK)
                        && !c->pf_abpack_force_lockfail
#endif
                        && pos0 + M <= 64u && sc3_pf_ab_attn_tile_ok(c, M))
                        ab_on = 1;
#endif
                    if (!ab_on) c->pf_ab_fallbacks++;
                    if (ab_on) {
                        /* Phase-3 batched path: one kind-15 gen
                         * attends all M queries over resident
                         * superblocks (bit-exact per-query bodies).
                         * ABPACK on: workers HW-pack in-register
                         * straight to A_f16 inside the epilogue —
                         * the f32 tile pack + its s13 timer segment
                         * below are deleted (the +1.109 ms s13
                         * penalty measured in a recorded p3 run).
                         * ABPACK off: p3 path verbatim (tile +
                         * coordinator scalar pack + s13 timer). */
#ifdef SC3_P3_PFPROF
                        uint64_t _pf_ab = HAP_perf_get_qtimer_count();
#if !defined(SC3_P3_PF_STAGE3_ABPACK)
                        uint64_t _pf_abp = 0u;
#endif
#endif
#if defined(SC3_P3_PF_STAGE3_ABPACK)
                        rc = sc3_locked_stage3_ab(c, L, pos0, M, q_tile, ab_attn_tile, A_f16);
#else
                        rc = sc3_locked_stage3_ab(c, L, pos0, M, q_tile, ab_attn_tile, (uint16_t *)0);
#endif
#ifdef SC3_P3_PFPROF
                        if (!rc) { c->pfprof[12] += HAP_perf_get_qtimer_count() - _pf_ab;
#if !defined(SC3_P3_PF_STAGE3_ABPACK)
                                   _pf_abp = HAP_perf_get_qtimer_count();
#endif
                                 }
#endif
#if !defined(SC3_P3_PF_STAGE3_ABPACK)
                        if (!rc) {
                            for (uint32_t m = 0; m < M; m++) {
                                uint16_t *ar = A_f16 + (size_t)m * SC3_D_MODEL;
                                const float *trow = ab_attn_tile + (size_t)m * SC3_D_MODEL;
                                for (uint32_t i = 0; i < SC3_D_MODEL; i++) ar[i] = sc3_m5_f32_to_f16(trow[i]);
                            }
                        }
#ifdef SC3_P3_PFPROF
                        if (!rc) c->pfprof[13] += HAP_perf_get_qtimer_count() - _pf_abp;
#endif
#endif
                    } else
#endif
                    for (uint32_t m = 0; m < M; m++) {
#ifdef SC3_P3_PFPROF
                        uint64_t _pf_a = HAP_perf_get_qtimer_count();
                        uint64_t _pf_p = 0u;
#endif
                        rc = sc3_locked_attention(c, L, pos0 + m,
                                                   q_tile + (size_t)m * SC3_D_MODEL, attn_tok);
#ifdef SC3_P3_PFPROF
                        if (!rc) { c->pfprof[12] += HAP_perf_get_qtimer_count() - _pf_a; _pf_p = HAP_perf_get_qtimer_count(); }
#endif
                        if (rc) break;
                        {
                            uint16_t *ar = A_f16 + (size_t)m * SC3_D_MODEL;
                            for (uint32_t i = 0; i < SC3_D_MODEL; i++) ar[i] = sc3_m5_f32_to_f16(attn_tok[i]);
                        }
#ifdef SC3_P3_PFPROF
                        c->pfprof[13] += HAP_perf_get_qtimer_count() - _pf_p;
#endif
                    }
                }
            } else
#endif
        for (uint32_t m = 0; m < M; m++) {
            const uint16_t *qr = Q_f16 + (size_t)m * SC3_D_MODEL;
            const uint16_t *kr = K_f16 + (size_t)m * (SC3_N_KV_HEAD * SC3_HEAD_DIM);
            const uint16_t *vr = V_f16 + (size_t)m * (SC3_N_KV_HEAD * SC3_HEAD_DIM);
#ifdef SC3_P3_PFPROF
            uint64_t _pf_r = HAP_perf_get_qtimer_count();
            uint64_t _pf_a = 0u;
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_HVX)
            {
                const float *ct = trig + (pos0 + m) * SC3_HEAD_DIM;
                const float *st = ct + 64u;
                if (c->pool_created == SC3_P3_NWORKERS && !c->pf_s3_force_lockfail) {
                    /* Phase-1B pooled fused path: no coordinator widen;
                     * workers widen their own head slices (kind 13). */
                    rc = sc3_locked_stage3_fused(c, L, pos0 + m, qr, kr, vr,
                                                 qg, kg, qn, kn, q_tok, k_tok, ct, st, eps);
                } else {
                    /* Scalar fallback (retained verbatim): coordinator
                     * widen + locked kind-4/kind-5 calls. */
                    c->pf_s3_fallbacks++;
                    for (uint32_t i = 0; i < SC3_D_MODEL; i++) qpre[i] = sc3_m5_fp16_to_f32(qr[i]);
                    for (uint32_t i = 0; i < SC3_N_KV_HEAD * SC3_HEAD_DIM; i++) {
                        kpre[i] = sc3_m5_fp16_to_f32(kr[i]);
                        v_tok[i] = sc3_m5_fp16_to_f32(vr[i]);
                    }
                    rc = sc3_locked_qknorm_rope(c, qpre, kpre, qg, kg, qn, kn, q_tok, k_tok, ct, st, eps);
                    if (!rc) rc = sc3_locked_kv_append_all(c, L, pos0 + m, k_tok, v_tok);
                }
            }
#else
            for (uint32_t i = 0; i < SC3_D_MODEL; i++) qpre[i] = sc3_m5_fp16_to_f32(qr[i]);
            for (uint32_t i = 0; i < SC3_N_KV_HEAD * SC3_HEAD_DIM; i++) {
                kpre[i] = sc3_m5_fp16_to_f32(kr[i]);
                v_tok[i] = sc3_m5_fp16_to_f32(vr[i]);
            }
            const float *ct = trig + (pos0 + m) * SC3_HEAD_DIM;
            const float *st = ct + 64u;
            rc = sc3_locked_qknorm_rope(c, qpre, kpre, qg, kg, qn, kn, q_tok, k_tok, ct, st, eps);
            if (!rc) rc = sc3_locked_kv_append_all(c, L, pos0 + m, k_tok, v_tok);
#endif
#ifdef SC3_P3_PFPROF
            if (!rc) c->pfprof[13] += HAP_perf_get_qtimer_count() - _pf_r;
            if (!rc) _pf_a = HAP_perf_get_qtimer_count();
#endif
            if (!rc) rc = sc3_locked_attention(c, L, pos0 + m, q_tok, attn_tok);
#ifdef SC3_P3_PFPROF
            if (!rc) { c->pfprof[12] += HAP_perf_get_qtimer_count() - _pf_a; _pf_r = HAP_perf_get_qtimer_count(); }
#endif
            if (rc) break;
            uint16_t *ar = A_f16 + (size_t)m * SC3_D_MODEL;
            for (uint32_t i = 0; i < SC3_D_MODEL; i++) ar[i] = sc3_m5_f32_to_f16(attn_tok[i]);
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK)
            for (uint32_t i = 0; i < SC3_D_MODEL; i++) {
                c->pf_s3c_pack_real_checked++;
                if (ar[i] != sc3_m5_f32_to_f16(attn_tok[i])) c->pf_s3c_pack_real_mm++;
            }
#endif
#ifdef SC3_P3_PFPROF
            c->pfprof[13] += HAP_perf_get_qtimer_count() - _pf_r;
#endif
        }
        if (c->main_hvx_locked) { (void)qurt_hvx_unlock(); c->main_hvx_locked = 0; }
        int qrc = sc3_m5_pool_quiesce(c);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
        if (qrc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return qrc; }
#ifdef SC3_P3_PFPROF
        c->pfprof[3] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
        /* 4. HMX O + residual */
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
        rc = sc3_m5_hmx_proj(c, SC3_DESC_L(L, SC3_DK_O), M, A_f16, O_f16);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
#ifdef SC3_P3_PFPROF
          c->pfprof[4] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
        for (uint32_t m = 0; m < M; m++) {
            float *xr = X_f32 + (size_t)m * SC3_D_MODEL;
            const uint16_t *orow = O_f16 + (size_t)m * SC3_D_MODEL;
            for (uint32_t i = 0; i < SC3_D_MODEL; i++) xr[i] += sc3_m5_fp16_to_f32(orow[i]);
        }
#ifdef SC3_P3_PFPROF
          c->pfprof[5] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
        /* 5. Batched FFN RMSNorm -> A_f16 [M, 2048] */
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL)
        rc = sc3_pf_pool_rmsnorm_run(c, X_f32, A_f16, fn, M, inv_d, eps);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
#else
        for (uint32_t m = 0; m < M; m++) {
            const float *xr = X_f32 + (size_t)m * SC3_D_MODEL;
            uint16_t *ar = A_f16 + (size_t)m * SC3_D_MODEL;
            float ss = 0.0f;
            for (uint32_t i = 0; i < SC3_D_MODEL; i++) ss += xr[i] * xr[i];
            float inv = sc3_m5_rsqrt_f32(ss * inv_d + eps);
            for (uint32_t i = 0; i < SC3_D_MODEL; i++) ar[i] = sc3_m5_f32_to_f16(xr[i] * inv * fn[i]);
        }
#endif
#ifdef SC3_P3_PFPROF
          c->pfprof[6] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
        rc = sc3_pf_rmsnorm_check_real(c, X_f32, A_f16, fn, M, inv_d, eps, L, 1u);
        if (rc) {
            sc3_pf_rmsnorm_publish_check(c);
            memcpy(SC3_S_AT(S, c, hdr->raw_resid_off), c->pfprof, 128);
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc;
        }
#endif
        /* 6. HMX GATE, UP */
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH)
        { const uint32_t descs_gu[2] = { SC3_DESC_L(L, SC3_DK_GATE), SC3_DESC_L(L, SC3_DK_UP) };
          uint16_t *cs_gu[2] = { G_f16, U_f16 };
          rc = sc3_m5_hmx_batch(c, descs_gu, 2u, M, A_f16, cs_gu); }
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
#else
        rc = sc3_m5_hmx_proj(c, SC3_DESC_L(L, SC3_DK_GATE), M, A_f16, G_f16);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
        rc = sc3_m5_hmx_proj(c, SC3_DESC_L(L, SC3_DK_UP), M, A_f16, U_f16);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
#endif
#ifdef SC3_P3_PFPROF
          c->pfprof[7] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
        /* 7. Batched SwiGLU -> A_f16 [M, 6144] */
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
#ifdef SC3_P3_PF_SWIGLU_HVX
#if defined(SC3_P3_PF_SWIGLU_POOL)
        rc = sc3_pf_pool_swiglu_run(c, G_f16, U_f16, A_f16, M * SC3_FFN_DIM,
                                    c->pf_swiglu_comp);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
#else
        (void)sc3_pf_swiglu_run(c, G_f16, U_f16, A_f16, M * SC3_FFN_DIM,
                                c->pf_swiglu_comp, 0u);
#endif
#ifdef SC3_P3_PF_SWIGLU_CHECK
        sc3_pf_swiglu_check_real(c, G_f16, U_f16, A_f16, M, L);
#endif
#else
        for (uint32_t m = 0; m < M; m++) {
            const uint16_t *gr = G_f16 + (size_t)m * SC3_FFN_DIM;
            const uint16_t *ur = U_f16 + (size_t)m * SC3_FFN_DIM;
            uint16_t *ar = A_f16 + (size_t)m * SC3_FFN_DIM;
            for (uint32_t i = 0; i < SC3_FFN_DIM; i++) {
                float gv = sc3_m5_fp16_to_f32(gr[i]);
                float uv = sc3_m5_fp16_to_f32(ur[i]);
                float sig = elem_recip_f32(1.0f + elem_exp2_f32(-gv * log2e));
                ar[i] = sc3_m5_f32_to_f16(gv * sig * uv);
            }
        }
#endif
#ifdef SC3_P3_PFPROF
          c->pfprof[8] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
        /* 8. HMX DOWN (mode 735 on L=0..2, mode 734 on L=3..27) + residual */
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
        rc = sc3_m5_hmx_proj(c, SC3_DESC_L(L, SC3_DK_DOWN), M, A_f16, O_f16);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
#ifdef SC3_P3_PFPROF
          c->pfprof[9] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
#ifdef SC3_P3_PFPROF
        { uint64_t _pf_t0 = HAP_perf_get_qtimer_count();
#endif
        for (uint32_t m = 0; m < M; m++) {
            float *xr = X_f32 + (size_t)m * SC3_D_MODEL;
            const uint16_t *orow = O_f16 + (size_t)m * SC3_D_MODEL;
            for (uint32_t i = 0; i < SC3_D_MODEL; i++) xr[i] += sc3_m5_fp16_to_f32(orow[i]);
        }
#ifdef SC3_P3_PFPROF
          c->pfprof[10] += HAP_perf_get_qtimer_count() - _pf_t0; }
#endif
    }
#ifdef SC3_P3_PFPROF
    uint64_t _pf_ft0 = HAP_perf_get_qtimer_count();
#endif
    /* Final RMSNorm + LM Head + argmax for last prompt token (pos0 + M - 1) */
    {
        float *x = (float *)(SC3_S_AT(S, c, hdr->x_off));
        float *xfin = (float *)(SC3_S_AT(S, c, hdr->xfin_off));
        const float *out_norm = (const float *)(c->w_base + hdr->out_norm_off);
        uint32_t last_pos = pos0 + M - 1u;
        uint32_t loff = hdr->logits_off + (last_pos & 1u) * (SC3_VOCAB * 4u);
        float *logits = (float *)(SC3_S_AT(S, c, loff));
        memcpy(x, X_f32 + (size_t)(M - 1u) * SC3_D_MODEL, (size_t)SC3_D_MODEL * sizeof(float));
        atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
        for (uint32_t wi = 0; wi < c->pool_created; wi++)
            (void)qurt_sem_up(&c->pool_go[wi]);
        c->last_act_mode = 0u; c->last_act_K = 0u; c->last_act_off_v = 0u;
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
            (void)sc3_m5_pool_quiesce(c);
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return -90;
        }
        c->main_hvx_locked = 1;
        rc = sc3_fused_rmsnorm_prep(c, x, out_norm, xfin, SC3_D_MODEL, eps, SC3_PREP_MODE(c->hdr, SC3_DESC_HEAD_IDX, SC3_MODE_Q6K_ACTB));
        if (!rc) {
            uint32_t asc_bits = 0;
            rc = sess_gemv(c, SC3_DESC_HEAD_IDX, xfin, NULL, logits, &asc_bits, 0, 1);
        }
        uint32_t best = 0;
        float bestv = logits[0];
        if (!rc) {
            if (sc3_main_hvx_enter(c) == 0) {
                uint32_t init_i[32] __attribute__((aligned(128)));
                for (uint32_t k = 0; k < 32; k++) init_i[k] = k;
                HVX_Vector vmax = *(const HVX_Vector *)logits;
                HVX_Vector vidx = *(const HVX_Vector *)init_i;
                HVX_Vector vcur = vidx;
                HVX_Vector v32 = Q6_V_vsplat_R(32);
                const uint32_t nvec = SC3_VOCAB / 32u;
                for (uint32_t vi = 1; vi < nvec; vi++) {
                    vcur = Q6_Vw_vadd_VwVw(vcur, v32);
                    HVX_Vector v = *(const HVX_Vector *)(logits + vi * 32u);
                    HVX_VectorPred gt = Q6_Q_vcmp_gt_VsfVsf(v, vmax);
                    vmax = Q6_V_vmux_QVV(gt, v, vmax);
                    vidx = Q6_V_vmux_QVV(gt, vcur, vidx);
                }
                float vals[32] __attribute__((aligned(128)));
                uint32_t idxs[32] __attribute__((aligned(128)));
                *(HVX_Vector *)vals = vmax;
                *(HVX_Vector *)idxs = vidx;
                sc3_main_hvx_exit(c);
                best = idxs[0]; bestv = vals[0];
                for (uint32_t k = 1; k < 32; k++) {
                    if (vals[k] > bestv || (vals[k] == bestv && idxs[k] < best)) {
                        bestv = vals[k]; best = idxs[k];
                    }
                }
            } else {
                for (uint32_t i = 1; i < SC3_VOCAB; i++) {
                    if (logits[i] > bestv) { bestv = logits[i]; best = i; }
                }
            }
        }
        if (c->main_hvx_locked) { (void)qurt_hvx_unlock(); c->main_hvx_locked = 0; }
        (void)sc3_m5_pool_quiesce(c);
        if (rc) {
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
            return rc; }
        *argmax_out = best;
        *logits_off_out = loff;
#ifdef SC3_P3_PFPROF
        c->pfprof[11] += HAP_perf_get_qtimer_count() - _pf_ft0;
#endif
    }
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
#ifdef SC3_P3_PFPROF
    c->pfprof[15] = (c->pfprof[2] + c->pfprof[4] + c->pfprof[7] + c->pfprof[9]) - c->pfprof[14];
#ifdef SC3_P3_PF_SWIGLU_CHECK
    sc3_pf_swiglu_publish_check(c);
#endif
#if defined(SC3_P3_PF_RMSNORM_POOL_CHECK)
    sc3_pf_rmsnorm_publish_check(c);
#elif defined(SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL) || defined(SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT)
    sc3_pf_rmsnorm_publish_force(c);
#endif
#if defined(SC3_P3_PF_SWIGLU_POOL_WAKE) || defined(SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL) || defined(SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT)
    sc3_pf_pool_publish_dev(c);
#endif
#ifdef SC3_HMX_LIFE_PROBE
    sc3_m5_life_probe_publish(c, M);
#endif
#if defined(SC3_P3_PF_STAGE3_CONV_CHECK)
    sc3_pf_s3conv_publish_check(c);
#elif defined(SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL)
    sc3_pf_s3conv_publish_force(c);
#endif
#if defined(SC3_P3_PF_STAGE3_AB_CHECK)
    /* Wholesale publish overwrite (CHECK precedent): slot0 magic
     * "S3ABC1", slot1 mismatch count, slot2 checked count,
     * slot3 first mismatch ordinal (0xFFFFFFFF none), rest zero. */
    c->pfprof[0] = 0x5333414243313101ull;
    c->pfprof[1] = c->pf_abc_mm;
    c->pfprof[2] = c->pf_abc_checked;
    c->pfprof[3] = (uint64_t)c->pf_abc_first;
    for (uint32_t i = 4u; i < 16u; i++) c->pfprof[i] = 0u;
#endif
    memcpy(SC3_S_AT(S, c, hdr->raw_resid_off), c->pfprof, 128);
#endif
#if defined(SC3_M5_PREFILL) && defined(SC3_M5_HMX_BATCH) && defined(SC3_M5_HMX_RESIDENT)
        (void)sc3_hmx_resident_end(c->hmx_ctx);
#endif
    return 0; } /* Q2-1 rev6: joined line offsets #ifdef wrap below (net __LINE__ zero) */
#endif
#ifdef SC3_QWEN4_MOE
static int sc3_moe_block(struct sc3_ctx *c, uint32_t layer, uint32_t *gemv_count_out); static int sc3_moe_tokenloop(struct sc3_ctx *c, uint32_t layer, uint32_t pos0, uint32_t M, uint32_t per, uint32_t *gemv_count_out) __attribute__((unused)); /* Q2-1/Q2-3 fwd decl (net __LINE__ zero) */
#endif /* SC3_QWEN4_MOE; packet worker (callback shape) below */
#ifdef SC3_QWEN4_HC
/* Run one phase on all threads, then the caller-side finish under the same
 * HVX lock. The pool must be awake. */
static int sc3_hc_phase(struct sc3_ctx *c, uint32_t phase, float *inj_w) {
    struct sc3_hc_job *j = &c->hc_job;
    j->phase = phase;
    c->p3_job.job_kind = 29u;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    const int hvx = sc3_main_hvx_enter(c) == 0;
    int rc = hvx ? sc3_hc_share(c, c->ring, SC3_P3_NWORKERS) : -38;
    uint64_t wt0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c))
        if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { if (hvx) sc3_main_hvx_exit(c); return -38; }
    int bad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    if (bad) rc = bad;
    if (rc == 0) { if (phase == 0u) rc = SC3_HC_FINISH(j, inj_w); else sc3_hc_up_finish(j); }
    if (hvx) sc3_main_hvx_exit(c);
    return rc;
}
/* res -> block input x, and the scatter weights for the combine that follows. */
static int sc3_hc_mix(struct sc3_ctx *c, const struct sc3_hc_site *hs, const float *res, float *x) {
    const struct sc3_header *hdr = c->hdr;
    const uint8_t *w = c->arena_base[hs->arena];
    uint8_t *ws = (uint8_t *)(SC3_S_PTR(c, SC3_HC_WS_OFF(hdr)));
    struct sc3_hc_job *j = &c->hc_job;
    memset(j, 0, sizeof *j);
    j->down = w + hs->down_off; j->up = w + hs->up_off; j->gamma = (const float *)(w + hs->gamma_off);
    j->res = res; j->x = x; j->groups = hs->groups;
    j->lo = (float *)ws; j->part = (float *)(ws + 1024u); j->u = (float *)(ws + 10240u); j->gated = (float *)(ws + 43008u);
    memcpy(&j->eps, &hs->eps_bits, 4);
#ifdef SC3_QWEN4_QUASAR
    j->up8 = hs->reserved[0];
#endif
#ifdef SC3_P3_W2
    c->last_act_mode = 0; /* the weights overwrite staged activations */
#endif
#ifdef SC3_QWEN4_HC_EARLY
    j->y = c->hc_y; c->hc_y = NULL; j->inj = (float *)(SC3_S_PTR(c, SC3_HC_INJ_OFF(hdr)));
#ifdef SC3_QWEN4_AHEAD
    j->pre = c->ahead.have == SC3_AHEAD_MIX ? c->vtcm_base + SC3_AHEAD_MIX_AT : NULL;
    j->more = j->pre && c->ahead.had ? c->vtcm_base + SC3_AHEAD_MORE_AT : NULL; j->there = c->ahead.in; j->rest = j->more && c->ahead.had_first ? c->vtcm_base + SC3_AHEAD_REST_AT : NULL;
    j->then = c->ahead.want != SC3_AHEAD_NONE ? sc3_ahead_queue : NULL; j->then_arg = c; atomic_store_explicit(&j->read, 0u, memory_order_relaxed);
    j->over = !j->more ? 0u : c->ahead.want == SC3_AHEAD_EXPERTS ? SC3_HC_PRE + (j->rest ? SC3_HC_REST : 0u) + SC3_HC_MORE : c->ahead.want == SC3_AHEAD_GDN && j->rest ? SC3_HC_PRE + SC3_HC_REST : 0u;
#endif
    if ((uint64_t)c->vtcm_size >= SC3_HC_EARLY_VTCM) {
        uint8_t *v = c->vtcm_base + SC3_HC_EARLY_WS_OFF;
        j->u = (float *)v; j->gated = (float *)(v + 32768u); j->part = (float *)(v + 65536u);
        return sc3_hc_early_run(c);
    }
    if (j->y) { if (sc3_main_hvx_enter(c) != 0) return -38; sc3_hc_combine((float *)(uintptr_t)res, j->y, j->inj); sc3_main_hvx_exit(c); }
#endif
    int rc = sc3_hc_phase(c, 0u, (float *)(SC3_S_PTR(c, SC3_HC_INJ_OFF(hdr))));
    return rc ? rc : sc3_hc_phase(c, 1u, NULL);
}
#ifdef SC3_QWEN4_QUASAR
/* Output layer: the final mix is the model's output norm, then one multiply
 * gives a score per token. The pool is awake. -55 also for a score that is
 * not finite. */
static int sc3_head_run(struct sc3_ctx *c, uint32_t *token) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_hc_site *hs = (const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off) + hdr->head_site;
    float *x = (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
    int rc = SC3_STEPS_HEAD_OR(sc3_hc_mix(c, hs, (const float *)(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr))), x));
    if (rc) return rc;
#ifdef SC3_TWO_STAGE
    { const float *const in[1] = { x }; struct sc3_ts_out *u = (struct sc3_ts_out *)(SC3_S_PTR(c, SC3_HEAD_LOGITS_OFF(hdr))); rc = sc3_ts_go(c, in, 1u, u); if (rc < 0) return rc; if (rc == 0) { *token = u->top; c->ts_rows = 1u; return 0; } }
#endif
    rc = sess_gemv_qk(c, &hdr->desc[hdr->head_desc], x, (float *)(SC3_S_PTR(c, SC3_HEAD_LOGITS_OFF(hdr))), 0, c->qk_top);
    if (rc) return rc;
    uint32_t b = 0;
    for (uint32_t t = 0; t < SC3_QK_NT; t++) {
        uint32_t u; memcpy(&u, &c->qk_top[t].v, 4);
        if ((u & 0x7F800000u) == 0x7F800000u) return -55;
        if (c->qk_top[t].v > c->qk_top[b].v) b = t; /* shares are in row order */
    }
    *token = c->qk_top[b].row;
    return 0;
}
static void sc3_head_lean_out(struct sc3_ctx *c) {
    const struct sc3_header *hdr = c->hdr;
#ifdef SC3_TWO_STAGE
    if (c->ts_rows) { sc3_lean_out(SC3_S_PTR(c, SC3_HEAD_LOGITS_OFF(hdr)), c->ts_rows * sizeof(struct sc3_ts_out)); return; }
#endif
    sc3_lean_out(SC3_S_PTR(c, SC3_HEAD_LOGITS_OFF(hdr)), (size_t)hdr->vocab * 4u);
}
#endif
#endif
#ifdef SC3_QWEN4_PLE
/* Known here already, because late rows ask for it; what it stands for is included further down (sc3_chain_two.inc). Defined there only, the rows were left out of every library without SC3_TWINS, and nobody noticed */
#if defined(SC3_QWEN4_CHAIN) && defined(SC3_TWO_TOK) && defined(SC3_QWEN4_HC_OPT) && defined(SC3_QWEN4_LEAN_CACHE) && defined(SC3_QWEN4_QUASAR) && defined(SC3_QWEN4_FA) && defined(SC3_QWEN4_QSA)
#define SC3_CHAIN_PAIR 1
#endif
#if defined SC3_TWINS || defined SC3_CHAIN_PAIR
#define SC3_ROWS_WAIT
static uint32_t sc3_rows_tag; /* of the request at work: the rows come later (SC3_ROWS_OFF); 0: they are there */
static int sc3_rows_wait(struct sc3_ctx *c, const void *rows, size_t bytes) { /* 0, or an error: unreadable, or nothing after five seconds */
    const uint32_t tag = sc3_rows_tag; if (!tag) return 0;
    const void *const at = SC3_S_PTR(c, SC3_ROWS_OFF(c->hdr)); const uint64_t t0 = HAP_perf_get_qtimer_count(); sc3_rows_tag = 0u;
    for (;;) { sc3_lean_in(at, 128u); const uint32_t v = *(const volatile uint32_t *)at; if (v == tag) break; if (v == (tag | SC3_ROWS_BAD) || HAP_perf_get_qtimer_count() - t0 > 96000000ull) return -47; for (int i = 0; i < 64; i++) __asm__ __volatile__("nop"); }
    sc3_lean_in(rows, bytes); return 0; /* written before the number */
}
#endif
/* Engram step for one token. The pool is awake. On an error the residual and
 * the history are unchanged. */
static int sc3_ple_run(struct sc3_ctx *c) {
    const struct sc3_header *hdr = c->hdr;
#ifdef SC3_ROWS_WAIT
    { const int rw = sc3_rows_wait(c, SC3_S_PTR(c, SC3_PLE_IN_OFF(hdr)), 8192u); if (rw) return rw; }
#endif
    const struct sc3_ple *p = (const struct sc3_ple *)(c->w_base + hdr->ple_off);
    const float *emb = (const float *)(SC3_S_PTR(c, SC3_PLE_IN_OFF(hdr)));
    uint8_t *ws = (uint8_t *)(SC3_S_PTR(c, SC3_HC_WS_OFF(hdr))); /* free between mixes */
    float *key = (float *)(ws + 10240u), *val = (float *)(ws + 43008u);
    const uint8_t *w = c->arena_base[p->arena];
    uint32_t *seen = (uint32_t *)(c->arena_base[p->state_arena] + p->state_off), asc_bits = 0;
    int rc = sess_gemv(c, p->key_desc, emb, NULL, key, &asc_bits, 0, 0);
    if (rc == 0) rc = sess_gemv(c, p->value_desc, emb, NULL, val, &asc_bits, 0, 1);
    if (rc) return rc;
    struct sc3_ple_job j = {
        .key = key, .val = val, .nk = (const float *)(w + p->norm_key_off), .nq = (const float *)(w + p->norm_query_off),
        .nc = (const float *)(w + p->norm_conv_off), .conv = (const float *)(w + p->conv_off),
        .hist = (float *)((uint8_t *)seen + 128u), .res = (float *)(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr))), .slot = *seen % 9u };
    memcpy(&j.eps, &p->eps_bits, 4);
    if (sc3_main_hvx_enter(c) != 0) return -38;
    rc = sc3_ple_step(&j);
    sc3_main_hvx_exit(c);
    if (rc == 0) (*seen)++;
    return rc;
}
#endif
#ifdef SC3_QWEN4_GDN
#ifdef SC3_QWEN4_GDN_OPT
/* Run one phase (26 beta/alpha + gate, 27 conv + norm, 28 step + gated norm)
 * on all threads; the caller has filled the other job fields. */
static int sc3_gdn_opt_phase(struct sc3_ctx *c, uint32_t kind) {
    int rc = 0;
    c->p3_job.job_kind = kind;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    if (sc3_main_hvx_enter(c) == 0) {
#ifdef SC3_QWEN4_GDN_EARLY
#ifdef SC3_QWEN4_FA_EARLY
        if (kind == 44u || kind == 45u) rc = sc3_fa_early_share(c, kind, c->ring, SC3_P3_NWORKERS); else
#endif
        if (kind >= 40u) rc = sc3_gdn_early_share(c, &c->p3_job, c->ring, SC3_P3_NWORKERS); else
#endif
        rc = sc3_gdn_opt_share(c, &c->p3_job, c->ring, SC3_P3_NWORKERS);
        sc3_main_hvx_exit(c);
    } else rc = -38;
    uint64_t wt0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c))
        if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -38;
    int bad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    return bad ? bad : rc;
}
#ifdef SC3_QWEN4_GDN_EARLY
/* The checks of sess_gemv_qk_add for a matrix whose format has strips. 1: j is filled; 0: use the ordinary path. */
static int sc3_gdn_early_job(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, float *out, uint32_t R, uint32_t K, struct sc3_qk_job *j) {
    const uint32_t tb = sc3_qk_tile_bytes(d->mode); const uint8_t *Sva = c->s_base;
#ifdef SC3_QWEN4_FA_EARLY
    const int bf16 = d->mode == SC3_MODE_BF16_PROBE && R == 512u; /* key and value of the attention */
#else
    const int bf16 = 0;
#endif
    if (d->R != R || d->K != K || tb == 0u || (!SC3_QK_MODE(d->mode) && !bf16) || SC3_QK_ROW_SCALED(d->mode)) return 0;
    const uint64_t ext = (uint64_t)R / 32u * (K / 32u) * tb;
    if (d->arena_id >= SC3_N_W(c) || (uint64_t)d->blob_off > c->arena_size[d->arena_id] || ext > c->arena_size[d->arena_id] - (uint64_t)d->blob_off) return 0;
    if (!SC3_S_OK(c, Sva, x) || !SC3_S_OK(c, Sva, out)) return 0;
    const uint64_t xo = SC3_S_OFF(c, Sva, x), oo = SC3_S_OFF(c, Sva, out);
    if (((xo | oo) & 127ull) || xo > c->s_size || (uint64_t)K * 4ull > c->s_size - xo || oo > c->s_size || (uint64_t)R * 4ull > c->s_size - oo) return 0;
    *j = (struct sc3_qk_job){ .vtcm = c->vtcm_base, .w = SC3_W_PTR64(c, d), .x = x, .out = out, .mode = d->mode, .R = R, .K = K };
    return 1;
}
/* Counting builds: the three phases go to rows the one-phase MoE block leaves empty; the attention keeps its own. */
#if defined(SC3_QK_PROF) && defined(SC3_QWEN4_MOE_OPT)
#define SC3_GDN_MARK(slot) SC3_PF_MARK(slot)
#else
#define SC3_GDN_MARK(slot) ((void)0)
#endif
static int sc3_gdn_early_phase(struct sc3_ctx *c, uint32_t kind) {
    atomic_store_explicit(&c->qk_ready, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->qk_err, 0, memory_order_relaxed);
    const int rc = sc3_gdn_opt_phase(c, kind);
    if (rc != 0 && rc != -38 && kind != 43u) (void)sc3_gdn_opt_phase(c, 43u);
    return rc;
}
#ifdef SC3_QWEN4_GDN_LAZY
static void sc3_moe_pool_wake(struct sc3_ctx *c);
/* all lists as in a new session */
static void sc3_gdn_lazy_fresh(struct sc3_ctx *c) {
    const uint32_t n = c->hdr->gdn_n_layers;
#ifdef SC3_PP_SMALL
    memset(c->gdn_side, 0, sizeof c->gdn_side); for (uint32_t k = 0; k < n; k++) sc3_gdn_lazy_init(&c->gdn_lazy[n + k], k);
#endif
    for (uint32_t k = 0; k < n; k++) sc3_gdn_lazy_init(&c->gdn_lazy[k], k);
}
/* The layer's list of postponed state updates, or NULL when there is no memory for the lists: then every token stores its state. */
static struct sc3_gdn_lazy *sc3_gdn_lazy_of(struct sc3_ctx *c, const struct sc3_gdn_layer *gl) {
    const uint32_t n = c->hdr->gdn_n_layers, i = (uint32_t)(gl - (const struct sc3_gdn_layer *)(c->w_base + c->hdr->gdn_tab_off));
    if (!c->gdn_lazy && !c->gdn_lazy_none) {
#ifdef SC3_PP_SMALL
        c->gdn_lazy = memalign(128, 2u * (size_t)n * sizeof *c->gdn_lazy);
#else
        c->gdn_lazy = memalign(128, (size_t)n * sizeof *c->gdn_lazy);
#endif
        if (!c->gdn_lazy) c->gdn_lazy_none = 1u; else sc3_gdn_lazy_fresh(c);
    }
#ifdef SC3_PP_SMALL
    return c->gdn_lazy && i < n ? &c->gdn_lazy[i + n * c->gdn_side[i]] : NULL;
#else
    return c->gdn_lazy && i < n ? &c->gdn_lazy[i] : NULL;
#endif
}
/* Before anything else reads a layer's state in memory: its list goes into it. The threads are awake. */
static int sc3_gdn_lazy_settle(struct sc3_ctx *c, const struct sc3_gdn_layer *gl) {
    struct sc3_gdn_lazy *z = c->gdn_lazy ? sc3_gdn_lazy_of(c, gl) : NULL; if (!z || !z->n) return 0;
    c->p3_job.gdn_state = (float *)(c->arena_base[gl->state_arena] + gl->state_off); c->gdn_lz = z; c->last_act_mode = 0u;
    const int rc = sc3_gdn_opt_phase(c, 54u); c->gdn_lz = NULL; if (rc == 0) z->n = 0u; return rc;
}
static int __attribute__((unused)) sc3_gdn_lazy_settle_all(struct sc3_ctx *c) {
    const struct sc3_gdn_layer *t = (const struct sc3_gdn_layer *)(c->w_base + c->hdr->gdn_tab_off); int rc = 0;
    if (c->gdn_lazy) for (uint32_t i = 0; i < c->hdr->gdn_n_layers && rc == 0; i++) rc = sc3_gdn_lazy_settle(c, t + i);
    return rc;
}
#ifdef SC3_PP_SMALL
/* Before a single token: full lists go into the states. Not only in the request right after the check: the drafter may be asked in between, and then a ninth token was written behind the list, over
 * its own counter (a fault found on 2026-12-26: seven guesses all kept, then a single token; only in the session that has the drafter). */
static void sc3_draft_room(struct sc3_ctx *c, const struct sc3_req *req) {
    if (req->op == SC3_OP_QWEN4_CHAIN) { sc3_moe_pool_wake(c); if (sc3_gdn_lazy_settle_all(c)) FARF(ERROR, "sc3: updates of a draft failed"); atomic_store_explicit(&c->pool_active, 0u, memory_order_release); }
#ifdef SC3_DFLASH2
    if (req->op == SC3_OP_QWEN4_DRAFT) return;
#endif
    c->draft_full = 0u; /* every other request that moves the text on empties the lists itself */
}
/* The request after a checked draft: its position tells how many of the draft's tokens the text keeps; what the others left is taken back. Requests without a position in the draft keep all.
 * Rows of attention and indexer beyond the position are simply written again. */
static void sc3_draft_take(struct sc3_ctx *c, const struct sc3_req *req) {
#ifdef SC3_DFLASH2
    const uint32_t drafts = req->op == SC3_OP_QWEN4_DRAFT; if (drafts && !(req->token & 0xFFu)) return; /* the drafter's next proposal comes first: its known token stands where the target goes on. Context alone tells nothing */
#else
    const uint32_t drafts = 0u;
#endif
    const uint32_t M = c->draft.n, one = req->op == SC3_OP_QWEN4_CHAIN, sync = req->op == SC3_OP_QWEN4_STATE_SYNC && req->token == SC3_SYNC_AT, at = req->pos - c->draft.pos, keep = (one || drafts || sync || req->op == SC3_OP_QWEN4_CHAIN_BATCH) && req->pos >= c->draft.pos && at < M ? at : M; const struct sc3_header *hdr = c->hdr;
    c->draft.n = 0u;
    const struct sc3_gdn_layer *gl = (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off);
    for (uint32_t i = 0; c->gdn_lazy && i < hdr->gdn_n_layers; i++) sc3_gdn_lazy_take(sc3_gdn_lazy_of(c, gl + i), keep);
    c->draft_full = keep >= SC3_GDN_LAZY_T && c->gdn_lazy; /* a single token needs a free place in the list: sc3_draft_room */
    if (keep == M) return;
    if (sc3_main_hvx_enter(c) == 0) { for (uint32_t i = 0; i < hdr->gdn_n_layers; i++) sc3_ppl_keep_take((float *)(c->arena_base[gl[i].state_arena] + gl[i].ring_off), c->draft_conv + (size_t)i * 11u * 8192u, keep); sc3_main_hvx_exit(c); }
    else FARF(ERROR, "sc3: history of a draft not restored");
    const struct sc3_qsa_layer *ql = (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off);
    for (uint32_t i = 0; hdr->qsa_tab_off && i < hdr->fa_n_layers; i++) { struct sc3_qsa_state *st = (struct sc3_qsa_state *)(c->arena_base[ql[i].cache_arena] + ql[i].state_off); if (st->magic == SC3_QSA_STATE_MAGIC && st->valid == c->draft.pos + M) { st->valid = c->draft.pos + keep; st->pools = st->valid / 4u; } }
#ifdef SC3_QWEN4_PLE
    if ((hdr->ma_flags & SC3_MA_FLAG_PLE) && c->draft_eng) {
        const struct sc3_ple *p = (const struct sc3_ple *)(c->w_base + hdr->ple_off); uint32_t *seen = (uint32_t *)(c->arena_base[p->state_arena] + p->state_off); float *hist = (float *)((uint8_t *)seen + 128u); const uint32_t s0 = *seen - M;
        for (uint32_t t = keep; t < M; t++) memcpy(hist + (size_t)((s0 + t) % 9u) * 8192u, c->draft_eng + (size_t)t * 8192u, 32768u);
        *seen = s0 + keep;
    }
#endif
}
#endif
#endif
/* 1: the early path can take this layer; its matrix jobs are filled in. The same call gives the same jobs. */
static int sc3_gdn_early_plan(struct sc3_ctx *c, const struct sc3_gdn_layer *gl, const float *x_in, float *y_out) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_desc *dba = &hdr->desc[gl->ba_desc], *dq = &hdr->desc[gl->qkvz_desc];
    float *qkvz = (float *)(SC3_S_PTR(c, hdr->kv_k_off)), *gated = (float *)((uint8_t *)qkvz + 98560u);
    if ((uint64_t)c->vtcm_size < SC3_GDN_EARLY_VTCM || c->nth != SC3_P3_NTHREADS || c->nth != SC3_QK_NT || c->pool_created != SC3_P3_NWORKERS || dba->R != 64u || dba->K != 2048u) return 0;
    if (!sc3_gdn_early_job(c, dq, x_in, qkvz, 12288u, 2048u, &c->qk_job) || !sc3_gdn_early_job(c, &hdr->desc[gl->ssm_out_desc], gated, y_out, 2048u, 4096u, &c->gdn_out_job)) return 0;
    const struct sc3_qk_map m = sc3_qk_map_of(dq->mode, 2048u);
    if (m.need == 0u || m.need > SC3_GDN_EARLY_STATE || sc3_qk_ahead_depth(&c->gdn_out_job, &sc3_gdn_early_lay) < 2u
        || sc3_qk_act_bytes(c->gdn_out_job.mode, 4096u) > SC3_GDN_EARLY_STATE - sc3_gdn_early_lay.act_off) return 0;
#ifdef SC3_QWEN4_GDN_LATE_Z
    if (m.act_off != SC3_GDN_LATE_IN || sc3_qk_act_bytes(dq->mode, 2048u) > SC3_GDN_LATE_OUT - SC3_GDN_LATE_IN || sc3_qk_act_bytes(c->gdn_out_job.mode, 4096u) > SC3_GDN_LATE_Z - SC3_GDN_LATE_OUT
        || sc3_qk_run_slots(dq->mode, 2048u, SC3_GDN_LATE_Z_T) < 2u || sc3_qk_run_slots(c->gdn_out_job.mode, 4096u, SC3_GDN_LATE_T) < 2u) return 0;
    c->gdn_z_job = c->qk_job; c->qk_job.R = 8192u; c->gdn_z_job.R = 4096u;
    c->gdn_z_job.w += 256ull * 64u * sc3_qk_tile_bytes(dq->mode); c->gdn_z_job.out += 8192;
#ifdef SC3_TWINS
    c->qk_job.cut = c->gdn_out_job.cut = !(hdr->power_mode >> 25 & 1u); /* not z: its strips go with the heads */
#endif
#endif
    return 1;
}
/* 0: not for this layer, nothing done. 1: done, *rc is the result. Outputs and errors are those of the ordinary path. */
static int sc3_gdn_early_run(struct sc3_ctx *c, const struct sc3_gdn_layer *gl, const float *x_in, float *y_out, int *rc) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_desc *dba = &hdr->desc[gl->ba_desc];
    uint8_t *ws = (uint8_t *)(SC3_S_PTR(c, hdr->kv_k_off));
    float *qkvz = (float *)ws, *conv_out = (float *)(ws + 49408u), *gated = (float *)(ws + 98560u);
    struct sc3_p3_job *j = &c->p3_job;
    if (!sc3_gdn_early_plan(c, gl, x_in, y_out)) return 0;
    c->last_act_mode = 0u; /* staged inputs of other matrices are overwritten */
    j->gdn_w = sc3_w_ptr(c, dba); j->gdn_mode = dba->mode;
    j->gdn_x = x_in; j->gdn_y = (float *)(ws + 49152u);
    j->gdn_dt = (const float *)(c->w_base + gl->dt_bias_off);
    j->gdn_a = (const float *)(c->w_base + gl->ssm_a_off);
    j->gdn_g_out = (float *)(ws + 114944u); j->gdn_beta_out = (float *)(ws + 115072u);
    j->gdn_err = (int32_t *)(ws + 115200u);
    j->gdn_state = (float *)(c->arena_base[gl->state_arena] + gl->state_off);
    j->gdn_ring = (float *)(c->arena_base[gl->state_arena] + gl->ring_off);
    j->gdn_conv_w = (const float *)(c->arena_base[gl->conv1d_arena] + gl->conv1d_off);
#ifdef SC3_QWEN4_GDN_LAZY
    struct sc3_gdn_lazy *const lz = sc3_gdn_lazy_of(c, gl); c->gdn_lz = lz; if (lz && lz->n >= SC3_GDN_LAZY_T) { c->gdn_lz = NULL; *rc = -78; return 1; } /* no place: an error, never a write behind the list */ if (lz) lz->fold = lz->n + 1u >= lz->cap;
#endif
    if ((*rc = sc3_gdn_early_phase(c, 40u)) != 0) return 1;
    SC3_GDN_MARK(SC3_PF_ROUTER);
    for (uint32_t h = 0; h < 32u; h++) if (j->gdn_err[h] != 0) {
        const int drc = sc3_gdn_early_phase(c, 43u);
        *rc = drc ? drc : j->gdn_err[h]; return 1;
    }
    j->gdn_x = qkvz; j->gdn_conv_out = conv_out;
    memcpy(&j->gdn_eps, &gl->eps_bits, 4);
    if ((*rc = sc3_gdn_early_phase(c, 41u)) != 0) return 1;
    SC3_GDN_MARK(SC3_PF_SHARED);
    j->gdn_q = conv_out; j->gdn_k = conv_out + 2048u; j->gdn_v = conv_out + 4096u;
    j->gdn_g = j->gdn_g_out; j->gdn_beta = j->gdn_beta_out;
    j->gdn_step_out = (float *)(ws + 82176u);
    j->gdn_z = qkvz + 8192u; j->gdn_out = gated;
    j->gdn_norm = (const float *)(c->w_base + gl->ssm_norm_off);
    *rc = sc3_gdn_early_phase(c, 42u);
    if (*rc) for (uint32_t b = 0; b < 16u; b++) atomic_store_explicit(&g_gdn_pair[b], 0u, memory_order_relaxed); /* a block half done */
#ifdef SC3_QWEN4_GDN_LAZY
    c->gdn_lz = NULL; if (lz && *rc == 0) { if (lz->fold) { lz->n = 0u; lz->cap = SC3_GDN_LAZY_T; } else lz->n++; }
#endif
    SC3_GDN_MARK(SC3_PF_SWIGLU);
#if defined(SC3_QK_PROF) && defined(SC3_PF_GDN_STEPS)
    sc3_pf_steps(c, SC3_PF_FAE, sc3_gdn_pf);
#endif
    return 1;
}
#endif
static int sc3_gdn_run_one_token(struct sc3_ctx *c, const struct sc3_gdn_layer *gl,
                                 const float *x_in, float *y_out) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_desc *dba = &hdr->desc[gl->ba_desc];
    /* Same workspace layout as the original, plus the gate error codes */
    uint8_t *ws = (uint8_t *)(SC3_S_PTR(c, hdr->kv_k_off));
    float *qkvz = (float *)ws, *conv_out = (float *)(ws + 49408u), *gated = (float *)(ws + 98560u);
    struct sc3_p3_job *j = &c->p3_job;
    uint32_t asc_bits = 0;
#ifdef SC3_QWEN4_GDN_EARLY
    { int erc = 0; if (sc3_gdn_early_run(c, gl, x_in, y_out, &erc)) return erc; }
#ifdef SC3_QWEN4_GDN_LAZY
    { const int erc = sc3_gdn_lazy_settle(c, gl); if (erc) return erc; }
#endif
#endif
    if ((uint64_t)c->vtcm_size < (uint64_t)SC3_P3_NTHREADS * SC3_GDN_OPT_VTCM_T) return -42;
    if (c->nth != SC3_P3_NTHREADS || dba->R != 64u || dba->K != 2048u) return -77;

    int grc = sess_gemv(c, gl->qkvz_desc, x_in, NULL, qkvz, &asc_bits, 0, 0);
    if (grc != 0) return grc;

    j->gdn_w = sc3_w_ptr(c, dba); j->gdn_mode = dba->mode;
    j->gdn_x = x_in; j->gdn_y = (float *)(ws + 49152u);
    j->gdn_dt = (const float *)(c->w_base + gl->dt_bias_off);
    j->gdn_a = (const float *)(c->w_base + gl->ssm_a_off);
    j->gdn_g_out = (float *)(ws + 114944u); j->gdn_beta_out = (float *)(ws + 115072u);
    j->gdn_err = (int32_t *)(ws + 115200u);
#ifdef SC3_QWEN4_GDN_OPT2
    j->gdn_state = (float *)(c->arena_base[gl->state_arena] + gl->state_off);
    j->gdn_conv_w = (const float *)(c->arena_base[gl->conv1d_arena] + gl->conv1d_off);
#ifdef SC3_P3_W2
    c->last_act_mode = 0; /* the state loads start now and overwrite staged activations */
#endif
#endif
    if ((grc = sc3_gdn_opt_phase(c, 26u)) != 0) return grc;
    for (uint32_t h = 0; h < 32u; h++) if (j->gdn_err[h] != 0) {
#ifdef SC3_QWEN4_GDN_OPT2
        j->gdn_out = NULL;
        if ((grc = sc3_gdn_opt_phase(c, 28u)) != 0) return grc;
#endif
        return j->gdn_err[h];
    }

    j->gdn_ring = (float *)(c->arena_base[gl->state_arena] + gl->ring_off);
    j->gdn_x = qkvz; j->gdn_conv_out = conv_out;
    j->gdn_conv_w = (const float *)(c->arena_base[gl->conv1d_arena] + gl->conv1d_off);
    memcpy(&j->gdn_eps, &gl->eps_bits, 4);
    if ((grc = sc3_gdn_opt_phase(c, 27u)) != 0) return grc;

    j->gdn_state = (float *)(c->arena_base[gl->state_arena] + gl->state_off);
    j->gdn_q = conv_out; j->gdn_k = conv_out + 2048u; j->gdn_v = conv_out + 4096u;
    j->gdn_g = j->gdn_g_out; j->gdn_beta = j->gdn_beta_out;
    j->gdn_step_out = (float *)(ws + 82176u);
    j->gdn_z = qkvz + 8192u; j->gdn_out = gated;
    j->gdn_norm = (const float *)(c->w_base + gl->ssm_norm_off);
#ifdef SC3_P3_W2
    c->last_act_mode = 0; /* the state buffers overwrite staged activations */
#endif
    if ((grc = sc3_gdn_opt_phase(c, 28u)) != 0) return grc;

    return sess_gemv(c, gl->ssm_out_desc, gated, NULL, y_out, &asc_bits, 0, 0);
}
#ifdef SC3_TWO_TOK
/* Run a several-token job on all threads. */
#ifdef SC3_PP_PROF
/* t: the call, the hand-over, the main thread's vector unit locked, all threads done */
static void sc3_e_add(struct sc3_ctx *c, uint32_t kind, const uint64_t t[4]) {
    uint64_t *e = c->pp_edge[kind == 47u ? 0u : kind >= 49u && kind <= 53u ? kind - 48u : 6u], last = 0, far = 0;
    for (uint32_t i = 0; i < 8u; i++) { if (c->pp_e_out[i] > last) last = c->pp_e_out[i]; if (i < 7u) { const uint64_t d = c->pp_e_in[i] - t[1]; e[2] += d; if (d > far) far = d; } }
    for (uint32_t i = 0; i < 8u; i++) e[7] += last - c->pp_e_out[i];
    if (c->pp_e_end) for (uint32_t i = 0; i < SC3_PP_ALONE_N; i++) c->pp_alone[(e - c->pp_edge[0]) / SC3_PP_EDGE_N][i] += c->pp_e_m[i];
    memset(c->pp_e_m, 0, sizeof c->pp_e_m); c->pp_e_last = t[3];
    e[0]++; if (c->pp_e_end) e[1] += t[0] - c->pp_e_end; e[3] += far; e[4] += t[2] - t[1]; e[5] += c->pp_e_unit[0]; e[6] += c->pp_e_unit[1]; e[8] += t[3] - t[0]; e[9] += t[3] - last; c->pp_e_end = t[3];
}
#endif
static int sc3_tok_phase(struct sc3_ctx *c, uint32_t kind) {
    int rc = -38;
#ifdef SC3_PP_PROF
    uint64_t te[4]; te[0] = HAP_perf_get_qtimer_count(); c->pp_e_m[5] += (uint32_t)(te[0] - c->pp_e_last); c->pp_e_unit[0] = c->pp_e_unit[1] = 0u;
#endif
    c->p3_job.job_kind = kind;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
#ifdef SC3_PP_PROF
    te[1] = HAP_perf_get_qtimer_count();
#endif
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
    if (sc3_main_hvx_enter(c) == 0) {
#ifdef SC3_PP_PROF
        te[2] = HAP_perf_get_qtimer_count();
#endif
        rc = sc3_tok_share(c, kind, c->ring, SC3_P3_NWORKERS);
        sc3_main_hvx_exit(c);
    }
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c))
        if (HAP_perf_get_qtimer_count() - t0 > 384000000ull) return -38;
    const int bad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
#ifdef SC3_PP_PROF
    if (rc != -38) { te[3] = HAP_perf_get_qtimer_count(); sc3_e_add(c, kind, te); }
#endif
    return bad ? bad : rc;
}
#include "sc3_gdn_tokens.inc"
#ifdef SC3_QWEN4_HC_OPT
/* sc3_hc_mix for two tokens of one site: res[i] -> x[i], inj[i]; ws[i] is token i's workspace (SC3_HC_WS_BYTES).
 * Results equal two one-token mixes bit for bit. Integer loops only (the float ones have no two-token form). The pool is awake; the caller checked VTCM and threads as for sc3_hc_mix. */
static int sc3_hc_mix_pair(struct sc3_ctx *c, const struct sc3_hc_site *hs, const float *const *res, float *const *x,
                           float *const *inj, uint8_t *const *ws) {
    const uint8_t *w = c->arena_base[hs->arena];
    struct sc3_hc_job *const jj[2] = { &c->hc_job, &c->hc_job2 };
    for (int i = 0; i < 2; i++) { /* as in sc3_hc_mix */
        struct sc3_hc_job *j = jj[i];
        memset(j, 0, sizeof *j);
        j->down = w + hs->down_off; j->up = w + hs->up_off; j->gamma = (const float *)(w + hs->gamma_off);
        j->res = res[i]; j->x = x[i]; j->groups = hs->groups;
        j->lo = (float *)ws[i]; j->part = (float *)(ws[i] + 1024u); j->u = (float *)(ws[i] + 10240u); j->gated = (float *)(ws[i] + 43008u);
        memcpy(&j->eps, &hs->eps_bits, 4);
#ifdef SC3_QWEN4_QUASAR
        j->up8 = hs->reserved[0];
#endif
    }
#ifdef SC3_P3_W2
    c->last_act_mode = 0;
#endif
    for (uint32_t phase = 0; phase < 2u; phase++) {
        jj[0]->phase = phase;
        int rc = sc3_tok_phase(c, 34u);
        if (rc) return rc;
        if (sc3_main_hvx_enter(c) != 0) return -38;
        for (int i = 0; i < 2 && rc == 0; i++) { if (phase == 0u) rc = SC3_HC_FINISH(jj[i], inj[i]); else sc3_hc_up_finish(jj[i]); }
        sc3_main_hvx_exit(c);
        if (rc) return rc;
    }
    return 0;
}
#ifdef SC3_QWEN4_QUASAR
/* sc3_head_run for two tokens: the first from the usual residual, the second from the one at SC3_HC_TOK_OFF. Scores
 * go to SC3_HEAD_LOGITS_OFF and SC3_HEAD_TOK_OFF, token[i] is token i's first highest. A matrix whose format has no
 * two-token kernel runs once per token. The pool is awake; the caller checked that the second token's areas fit. */
static int sc3_head_run_pair(struct sc3_ctx *c, uint32_t *token) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_hc_site *hs = (const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off) + hdr->head_site;
    const struct sc3_desc *d = &hdr->desc[hdr->head_desc];
    uint8_t *t1 = (uint8_t *)(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr)));
    const float *res[2] = { (const float *)(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr))), (const float *)t1 };
    float *x[2] = { (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off)), (float *)(t1 + SC3_HC_TOK_X) };
    float *inj[2] = { (float *)(SC3_S_PTR(c, SC3_HC_INJ_OFF(hdr))), (float *)(t1 + SC3_HC_TOK_INJ) };
    uint8_t *ws[2] = { (uint8_t *)(SC3_S_PTR(c, SC3_HC_WS_OFF(hdr))), t1 + SC3_HC_TOK_WS };
    float *lg[2] = { (float *)(SC3_S_PTR(c, SC3_HEAD_LOGITS_OFF(hdr))), (float *)(SC3_S_PTR(c, SC3_HEAD_TOK_OFF(hdr))) };
    struct sc3_qk_top *top[2] = { c->qk_top, c->qk_top2 };
    int rc = sc3_hc_mix_pair(c, hs, res, x, inj, ws);
    if (rc) return rc;
    if (sc3_qk_two_ok(d->mode)) rc = sess_gemv_qk2(c, d, x[0], x[1], lg[0], lg[1], top[0], top[1]);
    else for (int i = 0; i < 2 && rc == 0; i++) rc = sess_gemv_qk(c, d, x[i], lg[i], 0, top[i]);
    if (rc) return rc;
    for (int i = 0; i < 2; i++) {
        uint32_t b = 0;
        for (uint32_t t = 0; t < SC3_QK_NT; t++) {
            uint32_t u; memcpy(&u, &top[i][t].v, 4);
            if ((u & 0x7F800000u) == 0x7F800000u) return -55;
            if (top[i][t].v > top[i][b].v) b = t; /* shares are in row order */
        }
        token[i] = top[i][b].row;
    }
    return 0;
}
#endif
#endif
#endif
#else
static int sc3_gdn_run_one_token(struct sc3_ctx *c, const struct sc3_gdn_layer *gl,
                                 const float *x_in, float *y_out) {
    const struct sc3_header *hdr = c->hdr;
    /* Scratch workspace in S-arena at kv_k_off (128B aligned; 115,200 B < 262,144 B) */
    uint8_t *ws = (uint8_t *)(SC3_S_PTR(c, hdr->kv_k_off));
    float *qkvz_buf  = (float *)(ws + 0u);       /* 49,152 B (12288 f32) */
    float *ba_buf    = (float *)(ws + 49152u);   /*    256 B (   64 f32) */
    float *conv_out  = (float *)(ws + 49408u);   /* 32,768 B ( 8192 f32) */
    float *step_out  = (float *)(ws + 82176u);   /* 16,384 B ( 4096 f32) */
    float *gated_out = (float *)(ws + 98560u);   /* 16,384 B ( 4096 f32) */
    float *g_buf     = (float *)(ws + 114944u);  /*    128 B (   32 f32) */
    float *beta_buf  = (float *)(ws + 115072u);  /*    128 B (   32 f32) */
    float *conv_ring = (float *)(c->arena_base[gl->state_arena] + gl->ring_off);
    float *rec_state = (float *)(c->arena_base[gl->state_arena] + gl->state_off);
    const float *conv_w   = (const float *)(c->arena_base[gl->conv1d_arena] + gl->conv1d_off);
    const float *dt_bias  = (const float *)(c->w_base + gl->dt_bias_off);
    const float *ssm_a    = (const float *)(c->w_base + gl->ssm_a_off);
    const float *ssm_norm = (const float *)(c->w_base + gl->ssm_norm_off);
    float eps_f; memcpy(&eps_f, &gl->eps_bits, 4);
    uint32_t asc_bits = 0;

    /* Op 1: qkvz GEMV (per-layer mode: 650 on 20gbfit) */
    int grc = sess_gemv(c, gl->qkvz_desc, x_in, NULL, qkvz_buf, &asc_bits, 0, 0);

    /* Op 2: beta_alpha GEMV (per-layer mode: 510 Q8_0 on 20gbfit, 701 BF16 on Quasar) */
    if (grc == 0) {
        const struct sc3_desc *dba = &hdr->desc[gl->ba_desc];
        const uint8_t *wba = sc3_w_ptr(c, dba);
        c->p3_job.job_kind = 16u;
        c->p3_job.gdn_w = wba; c->p3_job.gdn_x = x_in; c->p3_job.gdn_y = ba_buf;
        c->p3_job.gdn_R = dba->R; c->p3_job.gdn_K = dba->K; c->p3_job.gdn_mode = dba->mode;
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            if (dba->mode == SC3_MODE_BF16_PROBE)
                sc3_gdn_bf16_gemv_worker((const uint16_t *)wba, x_in, ba_buf, dba->R, dba->K, SC3_P3_NWORKERS, c->nth);
            else
                sc3_gdn_q80_gemv_worker(wba, x_in, ba_buf, dba->R, dba->K, SC3_P3_NWORKERS, c->nth);
            sc3_main_hvx_exit(c);
        } else { atomic_store_explicit(&c->pool_bad, -38, memory_order_release); }
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { grc = -38; break; }
        }
        if (grc == 0) grc = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }

    /* Op 3: Scalar gate-prep (32 V-heads; NaN/Inf + positive ssm_a loud refusal) */
    if (grc == 0) {
        grc = sc3_gdn_gate_prep_scalar(ba_buf, dt_bias, ssm_a, beta_buf, g_buf);
    }

    /* Op 4+5+6: Depthwise causal conv K=4 + Shared-SiLU + ring store-back */
    if (grc == 0) {
        c->p3_job.job_kind = 17u;
        c->p3_job.gdn_ring = conv_ring; c->p3_job.gdn_x = qkvz_buf;
        c->p3_job.gdn_conv_w = conv_w; c->p3_job.gdn_conv_out = conv_out;
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            sc3_gdn_conv_silu_worker(conv_ring, qkvz_buf, conv_w, conv_out, SC3_P3_NWORKERS, c->nth);
            sc3_main_hvx_exit(c);
        } else { atomic_store_explicit(&c->pool_bad, -38, memory_order_release); }
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { grc = -38; break; }
        }
        if (grc == 0) grc = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }

    /* Op 7+8: Split q/k/v + L2-norm q (16x128) and k (16x128) */
    if (grc == 0) {
        c->p3_job.job_kind = 18u;
        c->p3_job.gdn_conv_out = conv_out; c->p3_job.gdn_eps = eps_f;
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            sc3_gdn_l2norm_qk_worker(conv_out, conv_out + 2048u, eps_f, SC3_P3_NWORKERS, c->nth);
            sc3_main_hvx_exit(c);
        } else { atomic_store_explicit(&c->pool_bad, -38, memory_order_release); }
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { grc = -38; break; }
        }
        if (grc == 0) grc = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }

    /* Op 9: Scalar recurrent step (DMA-stage 576 KiB VTCM winner) */
    if (grc == 0) {
        c->p3_job.job_kind = 19u;
        c->p3_job.gdn_state = rec_state;
        c->p3_job.gdn_q = conv_out + 0u;
        c->p3_job.gdn_k = conv_out + 2048u;
        c->p3_job.gdn_v = conv_out + 4096u;
        c->p3_job.gdn_g = g_buf;
        c->p3_job.gdn_beta = beta_buf;
        c->p3_job.gdn_out = step_out;
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            int s_rc = sc3_gdn_step_dma_worker(c->ring, c->vtcm_base + (uint64_t)SC3_P3_NWORKERS * 73728ull,
                                               rec_state, conv_out, conv_out + 2048u, conv_out + 4096u,
                                               g_buf, beta_buf, step_out, SC3_P3_NWORKERS, c->nth);
            if (s_rc != 0) atomic_store_explicit(&c->pool_bad, s_rc, memory_order_release);
            sc3_main_hvx_exit(c);
        } else { atomic_store_explicit(&c->pool_bad, -38, memory_order_release); }
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { grc = -38; break; }
        }
        if (grc == 0) grc = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }

    /* Op 10: Gated RMSNorm with sigmoid(z) (NOT SiLU!) */
    if (grc == 0) {
        c->p3_job.job_kind = 20u;
        c->p3_job.gdn_x = step_out;
        c->p3_job.gdn_z = qkvz_buf + 8192u;
        c->p3_job.gdn_norm = ssm_norm;
        c->p3_job.gdn_out = gated_out;
        c->p3_job.gdn_eps = eps_f;
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            sc3_gdn_gated_rmsnorm_worker(step_out, qkvz_buf + 8192u, ssm_norm, gated_out, eps_f, SC3_P3_NWORKERS, c->nth);
            sc3_main_hvx_exit(c);
        } else { atomic_store_explicit(&c->pool_bad, -38, memory_order_release); }
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { grc = -38; break; }
        }
        if (grc == 0) grc = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }

    /* Op 11: ssm_out GEMV (per-layer mode: 736 frozen twin) */
    if (grc == 0) {
        grc = sess_gemv(c, gl->ssm_out_desc, gated_out, NULL, y_out, &asc_bits, 0, 0);
    }
    return grc;
}
#endif /* SC3_QWEN4_GDN_OPT */
#endif
#if defined(SC3_QWEN4_LEAN_CACHE) && defined(SC3_QWEN4_MOE)
/* Everything a MoE block writes in the S arena: x copy + gate/up/hid,
 * router logits/ids/weights/ticks, route scratch + down, moe_out. */
static void sc3_moe_lean_out(struct sc3_ctx *c) {
    const struct sc3_header *hdr = c->hdr;
#ifdef SC3_MOE_ANY
    if (c->moep_job.phase >= SC3_MOEA_PH_ROUTER0) sc3_lean_out(SC3_S_PTR(c, hdr->raw_out_off), SC3_MOEA_WIDTH * 4u);
#endif
    sc3_lean_out(SC3_S_PTR(c, hdr->raw_act_f32_off), 14336u);
    sc3_lean_out(SC3_S_PTR(c, hdr->logits_off), 8200u);
    sc3_lean_out(SC3_S_PTR(c, hdr->raw_resid_off), 8192u);
    sc3_lean_out(SC3_S_PTR(c, hdr->raw_out_off), 8192u);
}
#endif
#ifdef SC3_QWEN4_QSA_HVX
/* Run one indexer phase (23 projection, 24 scoring) on all threads. The
 * caller holds its HVX context and has set pool_active. */
static int sc3_qsa_pool_phase(struct sc3_ctx *c, uint32_t kind) {
    int rc = 0;
    c->p3_job.job_kind = kind;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
#ifdef SC3_QWEN4_QSA_OPT
    if (kind == 23u) rc = sc3_qsa_opt_proj_worker(&c->qsa_job, c->ring, SC3_P3_NWORKERS, c->nth);
#else
    if (kind == 23u) sc3_qsa_hvx_proj_worker(&c->qsa_job, SC3_P3_NWORKERS, c->nth);
#endif
#ifdef SC3_QWEN4_QSA_BLOCKS
    else rc = sc3_qsa_blk_score_worker(&c->qsa_job, c->ring, SC3_P3_NWORKERS, c->nth);
#else
    else rc = sc3_qsa_hvx_score_worker(&c->qsa_job, SC3_P3_NWORKERS, c->nth);
#endif
    uint64_t wt0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c))
        if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -38;
    int bad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    return bad ? bad : rc;
}
#ifdef SC3_QK_PROF
#define SC3_QSA_PF(s) do { const uint64_t now_ = sc3_pf_cycles(); c->pf[SC3_PF_QSA][s] += (uint32_t)((now_ - pf_at) >> 6); pf_at = now_; } while (0)
#else
#define SC3_QSA_PF(s) ((void)0)
#endif
#ifdef SC3_QWEN4_QSA_Q8
/* the pools that may be chosen, by all threads. A function of its own: shorter texts don't need it and should not have to fetch it */
static __attribute__((noinline)) int sc3_qsa_search(struct sc3_ctx *c) {
    struct sc3_qsa_job *j = &c->qsa_job; int rc = 0;
    for (uint32_t e; rc == 0 && (e = sc3_qsa_blk_look(j)) != 0u; j->exact = 0u) { j->exact = e; rc = sc3_qsa_pool_phase(c, 24u); }
    return rc;
}
#endif
static int sc3_qsa_decode_step_pool(struct sc3_ctx *c) {
#ifdef SC3_QK_PROF
    uint64_t pf_at = sc3_pf_cycles();
#endif
    struct sc3_qsa_job *j = &c->qsa_job;
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_P3_NWORKERS + 1u) return -38;
#ifdef SC3_QWEN4_QSA_OPT
    j->vtcm = c->vtcm_base;
#ifdef SC3_QWEN4_AHEAD
    if (c->ahead.want == SC3_AHEAD_QUERY) { j->vtcm += SC3_AHEAD_QSA_AT; j->then = sc3_ahead_queue; j->then_arg = c; j->ahead = c->vtcm_base + SC3_AHEAD_KEYS_AT; }
#endif
    c->last_act_mode = 0u; /* overwrites any staged act in VTCM */
    int rc = sc3_qsa_opt_start(j, !c->qsa_no_scores);
#else
    int rc = sc3_qsa_hvx_begin(j);
#endif
    if (rc) return rc;
    const int was_awake = atomic_load_explicit(&c->pool_active, memory_order_acquire) != 0u;
    if (!was_awake) {
        atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
        for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
    }
    SC3_QSA_PF(0);
    rc = sc3_qsa_pool_phase(c, 23u);
    SC3_QSA_PF(1);
    if (rc == 0) rc = sc3_qsa_hvx_commit(j);
#ifdef SC3_QWEN4_QSA_Q8
    if (j->n_pools <= SC3_QSA_SHARE) j->mark = NULL; /* known only now */
#endif
    SC3_QSA_PF(2);
#ifdef SC3_QWEN4_QSA_OPT
    if (rc == 0 && j->keys_only) ;
    else
#endif
#ifdef SC3_QWEN4_QSA_BLOCKS
    if (rc == 0 && j->n_pools < 32u) rc = sc3_qsa_blk_score_worker(j, c->ring, 0u, 1u);
#else
    if (rc == 0 && j->n_pools < 32u) rc = sc3_qsa_hvx_score_worker(j, 0u, 1u);
#endif
    else if (rc == 0) rc = sc3_qsa_pool_phase(c, 24u);
    SC3_QSA_PF(3);
#ifdef SC3_QWEN4_QSA_Q8
    if (j->mark && rc == 0) rc = sc3_qsa_search(c);
    if (rc == 0 && (rc = sc3_qsa_blk_list(j)) == 1) { j->exact = 1u; rc = sc3_qsa_pool_phase(c, 24u); j->exact = 0u; } /* exact scores by all threads */
#endif
    if (!was_awake) atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
#ifdef SC3_QWEN4_QSA_OPT
    SC3_QSA_PF(4);
    if (!rc) rc = sc3_qsa_opt_finish(j);
    SC3_QSA_PF(5);
    return rc;
#else
    return rc ? rc : sc3_qsa_hvx_finish(j);
#endif
}
static void sc3_qsa_cache(const void *p, uint64_t bytes, qurt_mem_cache_op_t op) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)127, e = ((uintptr_t)p + bytes + 127u) & ~(uintptr_t)127;
    if (bytes) qurt_mem_cache_clean((qurt_addr_t)a, (qurt_size_t)(e - a), op, QURT_MEM_DCACHE);
}
#endif
#ifdef SC3_QWEN4_FA
/* Q4a decode block for one token: x_in -> y_out, KV append at pos. The pool
 * is awake and x_in is finite; the caller owns the cache work around it. */
#ifdef SC3_QWEN4_FA_EARLY
/* The whole attention in one hand-off. 1 = done, *rc says how; 0 = not possible here, nothing touched. */
struct sc3_fa_early_in { const float *x; float *qg, *k, *v, *qn, *kn, *pg, *go; const float *q_norm, *k_norm, *rope; uint8_t *kc, *vc; float eps, scale; uint32_t pos, n; float *y; };
static int sc3_fa_early_run(struct sc3_ctx *c, const struct sc3_fa_layer *fl, const struct sc3_fa_early_in *a, int *rc) {
    const struct sc3_desc *d = c->hdr->desc, *dq = &d[fl->wq_desc], *dk = &d[fl->wk_desc], *dv = &d[fl->wv_desc], *dout = &d[fl->wo_desc];
    if ((uint64_t)c->vtcm_size < SC3_GDN_EARLY_VTCM || c->nth != SC3_QK_NT || c->pool_created != SC3_P3_NWORKERS || dk->mode != 701u || dv->mode != 701u) return 0;
    if (!sc3_gdn_early_job(c, dq, a->x, a->qg, 8192u, 2048u, &c->fa_job[0]) || !sc3_gdn_early_job(c, dk, a->x, a->k, 512u, 2048u, &c->fa_job[1])
        || !sc3_gdn_early_job(c, dv, a->x, a->v, 512u, 2048u, &c->fa_job[2]) || !sc3_gdn_early_job(c, dout, a->go, a->y, 2048u, 4096u, &c->fa_job[3])) return 0;
    if (dq->mode == 701u || dout->mode == 701u || sc3_qk_act_bytes(dq->mode, 2048u) > SC3_FAE_ACT_KV - SC3_FAE_ACT || sc3_qk_act_bytes(dout->mode, 4096u) > SC3_FAE_KV - SC3_FAE_ACT
        || sc3_qk_run_slots(dq->mode, 2048u, SC3_FAE_T) < 2u || sc3_qk_run_slots(dout->mode, 4096u, SC3_FAE_T) < 2u) return 0;
#ifdef SC3_TWINS
    c->fa_job[0].cut = c->fa_job[3].cut = !(c->hdr->power_mode >> 26 & 1u); /* as in sc3_ahead_attention */
#endif
    c->last_act_mode = 0u; /* staged inputs of other matrices are overwritten */
    c->fa_qgate = a->qg; c->fa_k_in = a->k; c->fa_v_in = a->v; c->fa_q_norm = a->q_norm; c->fa_k_norm = a->k_norm; c->fa_cos = a->rope; c->fa_sin = a->rope + 32u;
    c->fa_eps = a->eps; c->fa_q_out = a->qn; c->fa_k_out = a->kn; c->fa_k_dst = a->kc; c->fa_v_dst = a->vc; c->fa_pos = a->pos; c->fa_seq_max = fl->kv_seq_max;
    c->fa_kv = fl->kv_type; c->fa_q_normed = a->qn; c->fa_k_cache = a->kc; c->fa_v_cache = a->vc; c->fa_n_vis = a->n; c->fa_scale = a->scale; c->fa_pregate = a->pg; c->fa_gated = a->go;
#if defined(SC3_QWEN4_FA_ROWS) && defined(SC3_QWEN4_AHEAD)
    const uint32_t li = (uint32_t)(fl - (const struct sc3_fa_layer *)(c->w_base + c->hdr->fa_tab_off));
#ifdef SC3_QWEN4_FA_TILES
    struct sc3_fa_tiles *const T = c->fat = c->fa_mem ? sc3_fat_plan(c, li, a->pos, SC3_FAE_SEL, a->n, fl->kv_seq_max) : NULL;
#else
    void *const T = NULL;
#endif
    struct sc3_fa_keep *const K = c->fa_kept = c->fa_mem && !T && !c->fa_kv ? sc3_fak_plan(c, li, a->pos, SC3_FAE_SEL, a->n, fl->kv_seq_max) : NULL;
    if (K) SC3_FAE_SEL = K->sel;
#endif
    atomic_store_explicit(&c->qk_ready, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->qk_err, 0, memory_order_relaxed);
    *rc = sc3_gdn_opt_phase(c, 44u);
#if defined(SC3_QWEN4_FA_ROWS) && defined(SC3_QWEN4_AHEAD)
    if (K && *rc == 0) K->next = a->pos + 1u;
    c->fa_kept = NULL;
#ifdef SC3_QWEN4_FA_TILES
    if (T && *rc == 0) T->next = a->pos + 1u;
    c->fat = NULL;
#endif
#endif
    if (*rc != 0 && *rc != -38) (void)sc3_gdn_opt_phase(c, 45u);
#ifdef SC3_QK_PROF
#ifndef SC3_PF_GDN_STEPS /* which of the two has the rows: they fit only once */
    sc3_pf_steps(c, SC3_PF_FAE, sc3_fae_pf);
#endif
#endif
    return 1;
}
#endif
static int sc3_fa_run_token(struct sc3_ctx *c, const struct sc3_fa_layer *fl, uint32_t pos,
                            const float *x_in, float *y_out) {
    const struct sc3_header *hdr = c->hdr;
    uint8_t *ws = (uint8_t *)(SC3_S_PTR(c, hdr->kv_k_off));
    float *qgate_buf   = (float *)(ws + 0u);
    float *k_buf       = (float *)(ws + 32768u);
    float *v_buf       = (float *)(ws + 34816u);
    float *q_normed    = (float *)(ws + 36864u);
    float *k_normed    = (float *)(ws + 53248u);
    float *pregate_out = (float *)(ws + SC3_FA_WS_PREGATE_OFF);
    float *gated_out   = (float *)(ws + SC3_FA_WS_GATED_OFF);
    const float *q_norm = (const float *)(c->w_base + fl->q_norm_off);
    const float *k_norm = (const float *)(c->w_base + fl->k_norm_off);
    const float *rtab   = (const float *)(c->arena_base[fl->rope_arena] + fl->rope_tab_off) + (size_t)pos * 64u;
    uint8_t *k_cache    = c->arena_base[fl->kv_arena] + fl->k_cache_off;
    uint8_t *v_cache    = c->arena_base[fl->kv_arena] + fl->v_cache_off;
    float eps_f, scale_f;
    memcpy(&eps_f, &fl->eps_bits, 4);
    memcpy(&scale_f, &fl->scale_bits, 4);
    uint32_t asc_bits = 0;
    int frc = 0;
#ifdef SC3_QWEN4_QSA_ATTN
    /* The rows: the indexer's choice for this position. Without one, all rows are right only while the model would
     * select them all anyway; past that, refuse before anything is appended. */
    uint32_t n_att = pos + 1u;
    c->fa_sel = NULL;
    if (hdr->ma_flags & SC3_MA_FLAG_QSA) {
        const uint32_t li = (uint32_t)(fl - (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off));
        const struct sc3_qsa_layer *ql = (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off) + li;
        const uint8_t *cb = c->arena_base[ql->cache_arena];
        const int arc = sc3_qsa_attn_rows((const struct sc3_qsa_state *)(cb + ql->state_off), (const uint32_t *)(cb + ql->sel_off),
                                          li < SC3_QSA_ATTN_LAYERS ? c->qsa_sel_at[li] : 0u, pos, &c->fa_sel, &n_att);
        if (arc != 0) return arc; /* before anything is appended */
    }
#endif

#ifdef SC3_QWEN4_FA_EARLY
    { int erc = 0;
      if (sc3_fa_early_run(c, fl, &(struct sc3_fa_early_in){ x_in, qgate_buf, k_buf, v_buf, q_normed, k_normed, pregate_out, gated_out, q_norm, k_norm, rtab, k_cache, v_cache, eps_f, scale_f, pos,
#ifdef SC3_QWEN4_QSA_ATTN
                                                             n_att,
#else
                                                             pos + 1u,
#endif
                                                             y_out }, &erc)) return erc; }
#ifdef SC3_QWEN4_AHEAD
    if (c->ahead.have == SC3_AHEAD_QUERY) { (void)sc3_gdn_opt_phase(c, 43u); c->ahead.have = SC3_AHEAD_NONE; } /* the ordinary way: nothing may stay queued */
#endif
#endif
    c->fa_kv = fl->kv_type;
    /* Stage 1: wq [8192,2048], wk [512,2048], wv [512,2048] */
    frc = sess_gemv(c, fl->wq_desc, x_in, NULL, qgate_buf, &asc_bits, 0, 0);
    if (frc == 0) frc = sess_gemv(c, fl->wk_desc, x_in, NULL, k_buf, &asc_bits, 0, 0);
#ifdef SC3_QWEN4_QUASAR
    if (frc == 0) frc = sess_gemv(c, fl->wv_desc, x_in, NULL, v_buf, &asc_bits, 0, sc3_qk_tile_bytes(hdr->desc[fl->wv_desc].mode) != 0u);
#else
    if (frc == 0) frc = sess_gemv(c, fl->wv_desc, x_in, NULL, v_buf, &asc_bits, 0, 0);
#endif

    /* Stage 2: Per-head QK RMSNorm + NEOX partial IMRoPE (8T HVX) */
    if (frc == 0) {
        c->p3_job.job_kind = 21u;
        c->fa_qgate = qgate_buf; c->fa_k_in = k_buf;
        c->fa_q_norm = q_norm;   c->fa_k_norm = k_norm;
        c->fa_cos = rtab;        c->fa_sin = rtab + 32u;
        c->fa_eps = eps_f;
        c->fa_q_out = q_normed;  c->fa_k_out = k_normed;
#ifdef SC3_QWEN4_FA_OPT
        c->fa_v_in = v_buf; c->fa_k_dst = k_cache; c->fa_v_dst = v_cache; c->fa_pos = pos; c->fa_seq_max = fl->kv_seq_max;
#endif
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            sc3_fa_qk_norm_rope_worker(qgate_buf, k_buf, q_norm, k_norm, rtab, rtab + 32u,
                                       eps_f, q_normed, k_normed, SC3_P3_NWORKERS, c->nth);
            sc3_main_hvx_exit(c);
        } else { atomic_store_explicit(&c->pool_bad, -38, memory_order_release); }
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { frc = -38; break; }
        }
        if (frc == 0) frc = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }

    /* Stage 3: Blocked Q8_0 hd=256 KV append at pos (SC3_QWEN4_FA_OPT: threads 0 and 1 did it in stage 2) */
#ifndef SC3_QWEN4_FA_OPT
    if (frc == 0) {
        sc3_fa_kv_append_q80(k_normed, v_buf, k_cache, v_cache, pos, fl->kv_seq_max);
    }
#endif

    /* Stage 4+5: Dense hd=256 Flash-Decoding + Sigmoid output gate (8T HVX) */
    if (frc == 0) {
        c->p3_job.job_kind = 22u;
        c->fa_q_normed = q_normed; c->fa_qgate = qgate_buf;
        c->fa_k_cache = k_cache;   c->fa_v_cache = v_cache;
#ifdef SC3_QWEN4_QSA_ATTN
        c->fa_n_vis = n_att; c->fa_seq_max = fl->kv_seq_max;
#else
        c->fa_n_vis = pos + 1u; c->fa_seq_max = fl->kv_seq_max;
#endif
        c->fa_scale = scale_f;
        c->fa_pregate = pregate_out; c->fa_gated = gated_out;
        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
        if (sc3_main_hvx_enter(c) == 0) {
            int s_rc = SC3_FA_DECODE(q_normed, qgate_buf, k_cache, v_cache,
#ifdef SC3_QWEN4_QSA_ATTN
                                                  n_att, fl->kv_seq_max, scale_f,
#else
                                                  pos + 1u, fl->kv_seq_max, scale_f,
#endif
                                                  pregate_out, gated_out, SC3_P3_NWORKERS, c->nth);
            if (s_rc != 0) atomic_store_explicit(&c->pool_bad, s_rc, memory_order_release);
            sc3_main_hvx_exit(c);
        } else { atomic_store_explicit(&c->pool_bad, -38, memory_order_release); }
        uint64_t wt0 = HAP_perf_get_qtimer_count();
        while (SC3_POOL_WAITING(c)) {
            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { frc = -38; break; }
        }
        if (frc == 0) frc = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    }

    /* Stage 6: wo [2048,4096] GEMV */
    if (frc == 0) {
        frc = sess_gemv(c, fl->wo_desc, gated_out, NULL, y_out, &asc_bits, 0, 0);
    }
    return frc;
}
#endif
#if defined(SC3_QWEN4_FA) && defined(SC3_QWEN4_QSA)
/* Q4b indexer step for one token; normalized queries go to qnorm. The caller
 * owns the cache work around it. */
static int sc3_qsa_run_token(struct sc3_ctx *c, const struct sc3_qsa_layer *ql, uint32_t pos, int replace,
                             const float *x_in, float *qnorm) {
    const struct sc3_header *hdr = c->hdr;
    uint8_t *cb = c->arena_base[ql->cache_arena];
    struct sc3_qsa_state *st = (struct sc3_qsa_state *)(cb + ql->state_off);
    uint16_t *raw = (uint16_t *)(cb + ql->raw_off);
    uint16_t *pools = (uint16_t *)(cb + ql->pool_off);
    uint32_t *meta = (uint32_t *)(cb + ql->meta_off);
    float *scores = (float *)(cb + ql->score_off);
    uint32_t *sel = (uint32_t *)(cb + ql->sel_off);
    const struct sc3_desc *dq = &hdr->desc[ql->iq_desc];
    const struct sc3_desc *dk = &hdr->desc[ql->ik_desc];
    const uint16_t *wq = (const uint16_t *)(c->arena_base[dq->arena_id] + dq->blob_off);
    const uint16_t *wk = (const uint16_t *)(c->arena_base[dk->arena_id] + dk->blob_off);
    const float *q_norm = (const float *)(c->w_base + ql->q_norm_off);
    const float *k_norm = (const float *)(c->w_base + ql->k_norm_off);
    const float *rtab = (const float *)(c->arena_base[ql->rope_arena] + ql->rope_tab_off);
    float eps_f; memcpy(&eps_f, &ql->eps_bits, 4);
    if (st->magic == 0u) {
        memset(st, 0, sizeof(*st));
        st->magic = SC3_QSA_STATE_MAGIC;
        st->version = 1u;
    }
    int qrc = 0;
#ifdef SC3_QWEN4_QSA_ATTN
    const uint32_t li = (uint32_t)(ql - (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off));
#ifdef SC3_QWEN4_AHEAD
    if (li < SC3_QSA_ATTN_LAYERS && (pos == 0u || c->qsa_sel_at[li] != pos)) c->qsa_plain[li] = 0u; /* not the token after the last one: something else may have written rows */
#endif
    if (li < SC3_QSA_ATTN_LAYERS) c->qsa_sel_at[li] = 0u;
#ifdef SC3_FA_PAIR
    c->fa_sel0_at = 0u;
#endif
#endif
    if (st->magic != SC3_QSA_STATE_MAGIC || st->version != 1u) qrc = -60;
    if (qrc == 0) {
        if (sc3_main_hvx_enter(c) == 0) {
#ifdef SC3_QWEN4_QSA_HVX
            static float kproj[128] __attribute__((aligned(128)));
            static float q_deal[512] __attribute__((aligned(128)));
            c->qsa_job = (struct sc3_qsa_job){
                .wq = wq, .wk = wk, .q_norm = q_norm, .k_norm = k_norm,
                .x = x_in, .rope_tab = rtab, .eps = eps_f, .pos = pos,
                .capacity = ql->capacity, .replace = replace,
                .st = st, .raw = raw, .pools = pools, .meta = meta, .sel = sel,
                .scores = scores, .q_out = qnorm, .kproj = kproj, .q_deal = q_deal };
#if defined(SC3_QWEN4_AHEAD) && defined(SC3_QWEN4_QSA_ATTN)
            if (li < SC3_QSA_ATTN_LAYERS) c->qsa_job.plain = &c->qsa_plain[li];
#ifdef SC3_QWEN4_QSA_Q8
            static uint32_t mark[SC3_QSA_ATTN_LAYERS] __attribute__((aligned(128)));
            if (li < SC3_QSA_ATTN_LAYERS) c->qsa_job.mark = &mark[li];
#endif
#endif
            qrc = sc3_qsa_decode_step_pool(c);
#else
            qrc = sc3_qsa_decode_step(wq, wk, q_norm, k_norm, x_in, rtab,
                                      pos, eps_f, ql->capacity, replace,
                                      st, raw, pools, meta, scores, sel, qnorm);
#endif
            sc3_main_hvx_exit(c);
        } else qrc = -38;
    }
#ifdef SC3_QWEN4_QSA_ATTN
    if (qrc == 0 && li < SC3_QSA_ATTN_LAYERS) c->qsa_sel_at[li] = pos + 1u;
#endif
    return qrc;
}
#endif
#ifdef SC3_FA_PAIR
#include "sc3_fa_tokens.inc"
#endif
#if defined(SC3_TWO_TOK) && defined(SC3_QWEN4_PLE) && defined(SC3_QWEN4_LEAN_CACHE)
/* The engram step for two consecutive tokens: table rows in SC3_PLE_IN_OFF and SC3_PLE_IN2_OFF, residuals in SC3_HC_RES_OFF and SC3_HC_TOK_OFF.
 * On -55 neither the residuals nor the history changed. */
static int sc3_ple_run_pair(struct sc3_ctx *c) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_ple *p = (const struct sc3_ple *)(c->w_base + hdr->ple_off);
    uint8_t *t1 = (uint8_t *)(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr))), *ws[2] = { (uint8_t *)(SC3_S_PTR(c, SC3_HC_WS_OFF(hdr))), t1 + SC3_HC_TOK_WS }; /* free between mixes */
    const float *emb[2] = { (const float *)(SC3_S_PTR(c, SC3_PLE_IN_OFF(hdr))), (const float *)(SC3_S_PTR(c, SC3_PLE_IN2_OFF(hdr))) };
    float *key[2] = { (float *)(ws[0] + 10240u), (float *)(ws[1] + 10240u) }, *val[2] = { (float *)(ws[0] + 43008u), (float *)(ws[1] + 43008u) };
    float *res[2] = { (float *)(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr))), (float *)t1 };
    const uint8_t *w = c->arena_base[p->arena];
    uint32_t *seen = (uint32_t *)(c->arena_base[p->state_arena] + p->state_off);
    if (c->nth != 8u) return -77;
    int rc = sess_gemv_tokens(c, p->key_desc, 2u, emb, key);
    if (rc == 0) rc = sess_gemv_tokens(c, p->value_desc, 2u, emb, val);
    if (rc) return rc;
    for (uint32_t i = 0; i < 2u; i++) {
        c->ple2.j[i] = (struct sc3_ple_job){
            .key = key[i], .val = val[i], .nk = (const float *)(w + p->norm_key_off), .nq = (const float *)(w + p->norm_query_off),
            .nc = (const float *)(w + p->norm_conv_off), .conv = (const float *)(w + p->conv_off),
            .hist = (float *)((uint8_t *)seen + 128u), .res = res[i], .slot = (*seen + i) % 9u };
        memcpy(&c->ple2.j[i].eps, &p->eps_bits, 4);
    }
    c->ple2.phase = 0u;
    if ((rc = sc3_tok_phase(c, 36u)) != 0) return rc;
    for (int i = 0; i < 8; i++) if (c->ple2.rc[i]) return c->ple2.rc[i];
    c->ple2.phase = 1u;
    if ((rc = sc3_tok_phase(c, 36u)) != 0) return rc;
    *seen += 2u;
    return 0;
}
#endif
#ifdef SC3_QWEN4_CHAIN
/* Whole layers for one token: res -> res, see struct sc3_chain_layer.
 * Nothing is flushed between blocks. That is safe because every DMA write to
 * S goes through sess_gemv, which cleans its output range before and after,
 * with one exception: the pooled mode-650 qkvz output (workspace 0..49152)
 * skips the clean before, as only DMA writes there. FA scratch overlaps it
 * and is partly CPU-written, so it is cleaned after every FA block.
 * The pool is awake; indices and pos were checked by the caller. */
#ifdef SC3_QWEN4_AHEAD
static int sc3_moe_slice_va(struct sc3_ctx *c, const struct sc3_desc *d0, uint64_t extra, uint64_t *va);
/* What the block about to run queues for the one after it. Everything it takes is checked here: the next block must use what it finds. */
static void sc3_ahead_mix(struct sc3_ctx *c, const struct sc3_hc_site *hs) {
    struct sc3_ahead *a = &c->ahead; const uint8_t *w = c->arena_base[hs->arena];
    if ((uint64_t)c->vtcm_size < SC3_GDN_EARLY_VTCM || hs->groups > SC3_HC_MAXG) return;
    a->down = w + hs->down_off; a->gamma = (const float *)(w + hs->gamma_off); a->groups = hs->groups;
    a->want = SC3_AHEAD_MIX;
}
static void sc3_ahead_all(struct sc3_ctx *c) { if (c->ahead.want == SC3_AHEAD_MIX) { memset(c->ahead.in, 0, sizeof c->ahead.in); c->ahead.more = 1u; } } /* with the eight more */
static void sc3_ahead_experts(struct sc3_ctx *c, uint32_t layer) {
    const struct sc3_header *hdr = c->hdr; const struct sc3_moe_layer *ml = (const struct sc3_moe_layer *)(c->arena_base[0] + hdr->moe_tab_off) + layer;
    struct sc3_moep_job t; memset(&t, 0, sizeof t);
#ifdef SC3_MOE_ANY
    if (ml->layout_tag == 2u) return;
#endif
    if ((uint64_t)c->vtcm_size < SC3_GDN_EARLY_VTCM || ml->n_experts != 256u || ml->topk != SC3_MOEP_TOPK) return;
    const uint32_t di[7] = { ml->router_desc, ml->gate_desc, ml->up_desc, ml->down_desc, ml->shexp_gate_desc, ml->shexp_up_desc, ml->shexp_down_desc };
    for (uint32_t k = 0; k < 7u; k++) t.mode[k] = hdr->desc[di[k]].mode;
    t.q = SC3_QK_MODE(t.mode[SC3_MOEQ_GATE]);
    if (!sc3_moeo_stream_ok(&t, c->vtcm_size) || sc3_moe_slice_va(c, &hdr->desc[ml->router_desc], 0, &c->ahead.router) != 0) return;
    c->ahead.want = SC3_AHEAD_EXPERTS;
}
#if defined(SC3_QWEN4_FA_EARLY) && defined(SC3_QWEN4_QSA_OPT)
static void sc3_ahead_attention(struct sc3_ctx *c, const struct sc3_fa_layer *fl, const float *x) {
    const struct sc3_desc *d = &c->hdr->desc[fl->wq_desc];
    if ((uint64_t)c->vtcm_size < SC3_GDN_EARLY_VTCM || c->nth != SC3_QK_NT || d->mode == 701u || !sc3_gdn_early_job(c, d, x, (float *)(SC3_S_PTR(c, c->hdr->kv_k_off)), 8192u, 2048u, &c->fa_job[0])
        || sc3_qk_run_slots(d->mode, 2048u, SC3_AHEAD_FA_T) < 2u || sc3_qk_run_slots(d->mode, 2048u, SC3_AHEAD_FA_BT) == 0u) return;
#ifdef SC3_TWINS
    c->fa_job[0].cut = !(c->hdr->power_mode >> 26 & 1u); /* as in sc3_fa_early_run */
#endif
    c->ahead.want = SC3_AHEAD_QUERY;
}
#endif
static void sc3_ahead_gdn(struct sc3_ctx *c, const struct sc3_gdn_layer *gl, const float *x, float *y) {
    if (!sc3_gdn_early_plan(c, gl, x, y) || sc3_qk_run_slots(c->qk_job.mode, 2048u, SC3_AHEAD_GDN_T) == 0u) return;
    atomic_store_explicit(&c->ahead.used, 0u, memory_order_relaxed); c->ahead.want = SC3_AHEAD_GDN;
}
/* After a block: what its threads have queued belongs to the next one. If only some have, it is thrown away and the next block loads everything itself. */
static void sc3_ahead_next(struct sc3_ctx *c) {
    struct sc3_ahead *a = &c->ahead; const uint32_t w = a->want; uint32_t n = 0; for (uint32_t t = 0; t < 8u; t++) n += a->got[t];
    a->want = a->have = SC3_AHEAD_NONE; memset(a->got, 0, sizeof a->got); a->had = a->more; a->had_first = a->first; a->more = a->first = 0u;
    if (n == 8u) a->have = w; else if (n) (void)sc3_gdn_opt_phase(c, 43u);
}
/* What one token leaves for the next holds only between single tokens: any other request may write rows. */
static void sc3_ahead_forget(struct sc3_ctx *c, const struct sc3_req *req) {
    if (req->op == SC3_OP_QWEN4_CHAIN && req->mode != 2u) return;
#ifdef SC3_QWEN4_FA_EARLY
    c->fa_next = c->fa_mem = 0u;
#endif
    memset(c->qsa_plain, 0, sizeof c->qsa_plain);
}
#include "sc3_dflash2_tap.inc"
static int sc3_chain_blocks(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t *at);
static int sc3_chain_run(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t *at) {
    struct sc3_ahead *a = &c->ahead; a->want = a->have = SC3_AHEAD_NONE; a->more = a->had = a->first = a->had_first = 0u; memset(a->got, 0, sizeof a->got);
#ifdef SC3_QWEN4_FA_EARLY
    if (pos == 0u || pos != c->fa_next) { qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE); c->fa_mem = pos & ~31u;
#if defined(SC3_QWEN4_FA_ROWS) && defined(SC3_QWEN4_AHEAD)
        for (uint32_t i = 0; i < SC3_QSA_ATTN_LAYERS; i++) if (c->fa_keep[i]) c->fa_keep[i]->next = 0u; /* other requests may have replaced rows, even if this token has the expected position */
#ifdef SC3_QWEN4_FA_TILES
        for (uint32_t i = 0; i < SC3_QSA_ATTN_LAYERS; i++) if (c->fa_tiles[i]) c->fa_tiles[i]->next = 0u;
#endif
#endif
    }
    c->fa_next = 0u;
#endif
    const int rc = SC3_STEPS_OR(sc3_chain_blocks(c, first, n, pos, at));
#ifdef SC3_QWEN4_FA_EARLY
    if (rc == 0) { c->fa_next = pos + 1u; c->fa_mem = (pos + 1u) & ~31u; } else c->fa_mem = 0u;
#endif
    if (rc != 0 && rc != -38 && (a->want != SC3_AHEAD_NONE || a->have != SC3_AHEAD_NONE)) (void)sc3_gdn_opt_phase(c, 43u); /* nothing may stay queued */
    a->want = a->have = SC3_AHEAD_NONE; memset(a->got, 0, sizeof a->got);
    return rc;
}
static int sc3_chain_blocks(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t *at) {
#else
static int sc3_chain_run(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t *at) {
#endif
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_chain_layer *cl = (const struct sc3_chain_layer *)(c->w_base + hdr->chain_tab_off) + first;
    const struct sc3_hc_site *ht = (const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off);
    float *res = (float *)(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)));
    float *x = (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off)), *y = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
    const float *inj = (const float *)(SC3_S_PTR(c, SC3_HC_INJ_OFF(hdr)));
    uint32_t *tk = (uint32_t *)(SC3_S_PTR(c, SC3_CHAIN_TICKS_OFF(hdr)));
    SC3_PF_MARK(SC3_PF_SLOTS);
    for (uint32_t i = 0; i < n; i++, cl++, tk += SC3_CHAIN_STAGES) {
        uint64_t t0 = HAP_perf_get_qtimer_count(), t1;
        int rc;
        *at = first + i;
#define SC3_CHAIN_LAP(k) do { t1 = HAP_perf_get_qtimer_count(); tk[k] = (uint32_t)(t1 - t0); t0 = t1; } while (0)
#define SC3_CHAIN_COMBINE() do { \
        if (sc3_main_hvx_enter(c) != 0) return -38; \
        sc3_hc_combine(res, y, inj); sc3_main_hvx_exit(c); } while (0)
#ifdef SC3_QWEN4_PLE
        const int with_ple = cl->kind == SC3_CHAIN_GDN && (cl->flags & SC3_CHAIN_F_PLE);
        if (with_ple) {
            if ((rc = sc3_ple_run(c)) != 0) return rc;
            SC3_CHAIN_LAP(1);
            SC3_PF_MARK(SC3_PF_ENGRAM);
        }
#endif
#ifdef SC3_QWEN4_AHEAD
        const struct sc3_gdn_layer *const gl = cl->kind == SC3_CHAIN_GDN ? (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off) + cl->attn : NULL;
        if (gl) sc3_ahead_gdn(c, gl, x, y);
#endif
#ifdef SC3_ONE
        sc3_one_next(cl->kind == SC3_CHAIN_GDN ? SC3_ONE_GDN : SC3_ONE_ATT, i, NULL);
#endif
        if ((rc = sc3_hc_mix(c, &ht[cl->hc_attn], res, x)) != 0) return rc;
#ifdef SC3_ONE
        sc3_one_done();
#endif
#ifdef SC3_DFLASH2
        if (SC3_CHAIN_TAP(cl->flags) && (rc = sc3_df2_tap(c, SC3_CHAIN_TAP(cl->flags) - 1u, pos, x)) != 0) return rc;
#endif
#ifdef SC3_QWEN4_AHEAD
        sc3_ahead_next(c);
#endif
        SC3_CHAIN_LAP(0);
        SC3_PF_MARK(SC3_PF_MIX);
#ifdef SC3_QWEN4_PLE
        if (!with_ple)
#endif
        tk[1] = 0;
        if (cl->kind == SC3_CHAIN_GDN) {
#ifdef SC3_QWEN4_AHEAD
            const struct sc3_gdn_lazy *const lz = sc3_gdn_lazy_of(c, gl);
            if (lz && lz->n + 1u < lz->cap) { sc3_ahead_mix(c, &ht[cl->hc_ffn]); sc3_ahead_all(c); } /* not on a token that stores the states: they leave from where it would go */
#endif
            rc = sc3_gdn_run_one_token(c, (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off) + cl->attn, x, y);
        } else {
#ifdef SC3_QWEN4_QSA_OPT
            if (!(cl->flags & SC3_CHAIN_F_INDEXER)) /* the indexer makes the same check before it appends */
#endif
            for (uint32_t k = 0; k < 2048u; k++) { /* refuse before any append */
                uint32_t b; memcpy(&b, &x[k], 4);
                if ((b & 0x7F800000u) == 0x7F800000u) return -55;
            }
            if (cl->flags & SC3_CHAIN_F_INDEXER) {
#ifdef SC3_QWEN4_QSA_OPT
                c->qsa_no_scores = 1u;
#endif
#if defined(SC3_QWEN4_AHEAD) && defined(SC3_QWEN4_FA_EARLY) && defined(SC3_QWEN4_QSA_OPT)
                sc3_ahead_attention(c, (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + cl->attn, x);
#endif
                rc = sc3_qsa_run_token(c, (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off) + cl->attn, pos, 0, x,
                                       (float *)(SC3_S_PTR(c, hdr->raw_act_off)));
#ifdef SC3_QWEN4_QSA_OPT
                c->qsa_no_scores = 0u;
#endif
                if (rc) return rc;
#ifdef SC3_QWEN4_AHEAD
                sc3_ahead_next(c);
#endif
                SC3_CHAIN_LAP(1);
                SC3_PF_MARK(SC3_PF_INDEXER);
            }
#ifdef SC3_QWEN4_AHEAD
            sc3_ahead_mix(c, &ht[cl->hc_ffn]);
#endif
            rc = sc3_fa_run_token(c, (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + cl->attn, pos, x, y);
#ifndef SC3_QWEN4_AHEAD /* with it: the request's end cleans the whole workspace anyway, a failed one everything */
            sc3_lean_out(SC3_S_PTR(c, hdr->kv_k_off), SC3_FA_WS_GATED_OFF + 16384u);
#endif
        }
        if (rc) return rc;
#ifdef SC3_QWEN4_AHEAD
        sc3_ahead_next(c); sc3_ahead_experts(c, cl->moe);
#endif
        SC3_CHAIN_LAP(2);
        SC3_PF_MARK(cl->kind == SC3_CHAIN_GDN ? SC3_PF_GDN : SC3_PF_FA);
#ifdef SC3_QWEN4_HC_EARLY
        c->hc_y = y; /* the mix below does it */
#else
        SC3_CHAIN_COMBINE();
#endif
        SC3_CHAIN_LAP(3);
        SC3_PF_MARK(SC3_PF_COMBINE);
#ifdef SC3_ONE
        if (sc3_one.on) { const struct sc3_moe_layer *ml = (const struct sc3_moe_layer *)(c->arena_base[0] + hdr->moe_tab_off) + cl->moe;
            if (ml->layout_tag != 2u) sc3_one_next(SC3_ONE_EXP, i, (const uint32_t[3]){ hdr->desc[ml->gate_desc].mode, hdr->desc[ml->up_desc].mode, hdr->desc[ml->down_desc].mode }); }
#endif
        if ((rc = sc3_hc_mix(c, &ht[cl->hc_ffn], res, x)) != 0) return rc;
#ifdef SC3_ONE
        sc3_one_done();
#endif
        SC3_CHAIN_LAP(4);
        SC3_PF_MARK(SC3_PF_MIX);
        uint32_t ng = 0;
#ifdef SC3_QWEN4_AHEAD
        sc3_ahead_next(c);
        if (i + 1u < n
#ifdef SC3_QWEN4_PLE
            && !(cl[1].kind == SC3_CHAIN_GDN && (cl[1].flags & SC3_CHAIN_F_PLE)) /* the engram step comes in between */
#endif
            ) sc3_ahead_mix(c, &ht[cl[1].hc_attn]);
#endif
        if ((rc = sc3_moe_block(c, cl->moe, &ng)) != 0) return rc;
#ifdef SC3_QWEN4_AHEAD
        sc3_ahead_next(c);
#endif
        SC3_CHAIN_LAP(5);
        SC3_PF_MARK(SC3_PF_MOE_REST);
#ifdef SC3_QWEN4_HC_EARLY
        /* left to the next layer's first mix, unless something else needs the residual before */
        if (i + 1u < n
#ifdef SC3_QWEN4_PLE
            && !(cl[1].kind == SC3_CHAIN_GDN && (cl[1].flags & SC3_CHAIN_F_PLE))
#endif
            ) c->hc_y = y; else
#endif
        SC3_CHAIN_COMBINE();
        SC3_CHAIN_LAP(6);
        SC3_PF_MARK(SC3_PF_COMBINE);
        tk[7] = 0;
    }
    return 0;
}
/* 0, or the status for a chain request that must not start. */
static int32_t sc3_chain_check(const struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos) {
    const struct sc3_header *hdr = c->hdr; SC3_STEPS_RANGE
    if (n == 0u || first >= hdr->chain_n || n > hdr->chain_n - first) return SC3_ST_BAD_ARG;
    const struct sc3_chain_layer *cl = (const struct sc3_chain_layer *)(c->w_base + hdr->chain_tab_off) + first;
    for (uint32_t i = 0; i < n; i++) {
        if (cl[i].kind != SC3_CHAIN_FA) continue;
        const struct sc3_fa_layer *fl = (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off) + cl[i].attn;
        const struct sc3_qsa_layer *ql = (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off) + cl[i].attn;
        if (pos >= fl->rope_max_pos || pos >= fl->kv_seq_max) return SC3_ST_POS_RANGE;
        if ((cl[i].flags & SC3_CHAIN_F_INDEXER) && pos >= ql->capacity) return SC3_ST_POS_RANGE;
    }
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_HC_NT || (uint64_t)c->vtcm_size < (uint64_t)SC3_HC_NT * SC3_HC_VTCM_T) return SC3_ST_VTCM_NEED;
    return SC3_ST_OK;
}
#ifdef SC3_CHAIN_PAIR /* defined before the engram step */
#include "sc3_chain_two.inc"
#endif
#endif
#ifdef SC3_SESSION_YIELD
/* SC3_MA_FLAG_YIELD: the context keeps the same VTCM address; its contents do
 * not survive. Give comes before the reply, so a host that sends one request at
 * a time never makes two sessions compete. With SC3_EARLY_WAITS the next
 * session already waits in take while this one is at work. */
static int sc3_vtcm_take(struct sc3_ctx *c) {
    if (!c->vtcm_away) return 0;
    if (HAP_compute_res_acquire_cached(c->vtcm_rctx, 1000000u) != 0) return -1;
    c->vtcm_away = 0u;
#ifdef SC3_P3_W2
    c->last_act_mode = 0u; /* staged inputs are gone */
#endif
    return 0;
}
static int sc3_vtcm_give(struct sc3_ctx *c) {
    if (!(c->hdr->ma_flags & SC3_MA_FLAG_YIELD) || c->vtcm_away) return 0;
    if (HAP_compute_res_release_cached(c->vtcm_rctx) != 0) return -1;
    c->vtcm_away = 1u;
    atomic_store(&c->needs_release, 0u); /* whoever asked can have it now */
    return 0;
}
#endif
static uint32_t sc3_power_vote(void *c, uint32_t mode);
#if defined SC3_PP_SMALL
#define SC3_EARLY_ASKED(r, bit) (((r).K & (bit)) != 0u && (((r).op == SC3_OP_QWEN4_CHAIN && (r).mode == 0u) || ((r).op == SC3_OP_QWEN4_CHAIN_BATCH && SC3_PP_IS_DRAFT(&(r)))))
#else
#define SC3_EARLY_ASKED(r, bit) (((r).K & (bit)) != 0u && (r).op == SC3_OP_QWEN4_CHAIN && (r).mode == 0u)
#endif
#ifdef SC3_SESSION_YIELD
#define SC3_WANTED(c) (atomic_load(&(c)->needs_release) && !(c)->vtcm_away) /* the wish of a session that waits (SC3_EARLY_WAITS) can arrive just as this one gives the memory away: nothing is left to give then, and stopping here would leave the next request lying for ever */
#else
#define SC3_WANTED(c) atomic_load(&(c)->needs_release)
#endif
static void sc3_process(struct sc3_ctx *c) {
    dspqueue_t q = c->queue;
    uint32_t poll_count = 5;
    while (!atomic_load(&c->killed) && !SC3_WANTED(c)) {
        struct sc3_req req;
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
#ifdef SC3_QWEN4_QUASAR
        const uint64_t pc0 = HAP_perf_get_pcycles();
#endif
        struct sc3_rsp rsp;
        memset(&rsp, 0, sizeof(rsp));
        rsp.seq = req.seq; rsp.op = req.op;
        rsp.argmax = 0xFFFFFFFFu;
        int quit = 0;
        int touched_arena = 0;
        atomic_fetch_add(&c->packets_seen, 1);
        if (r_size < sizeof(req) || req.magic != SC3_MAGIC_PKT) {
            rsp.status = SC3_ST_BAD_MAGIC; rsp.aux = r_size; rsp.argmax = req.magic; /* what came instead */ atomic_fetch_add(&c->bad_packets, 1);
        } else {
            int seq_ok = (req.seq == c->expected_seq);
            c->expected_seq++; /* every valid-magic packet advances */
            atomic_store(&c->last_seq, req.seq);
#ifdef SC3_QK_SWITCH /* before anything of this request runs; the other threads are idle */
            sc3_qk_off = (req.op == SC3_OP_QWEN4_CHAIN_BATCH ? (req.mode >> 18 & 0xFFu) << 8 : req.op == SC3_OP_QWEN4_CHAIN ? req.R : 0u) & SC3_QK_P_ALL;
#endif
#ifdef SC3_IQ3_SCALAR
            sc3_qk_iq3s = req.op == SC3_OP_QWEN4_CHAIN_BATCH && (req.mode >> 26 << 24 & SC3_FEW_IQ3S) != 0u;
#endif
#ifdef SC3_ONE
#ifdef SC3_QWEN4_MOE_STREAM
            sc3_moeo_even = req.op == SC3_OP_QWEN4_CHAIN && req.mode == 0u && (req.R & SC3_ONE_EVEN) != 0u;
#endif
            sc3_one_begin(req.op == SC3_OP_QWEN4_CHAIN && req.mode == 0u && (req.R & SC3_ONE_CODE)); if (!SC3_EARLY_ASKED(req, SC3_EARLY_WAITS)) sc3_one_start(0u); /* before the fast memory is taken, which lasts 96 us; not half a millisecond ahead, while the other session needs the cache */
#endif
#ifdef SC3_QWEN4_AHEAD
            sc3_ahead_forget(c, &req);
#endif
#ifdef SC3_SESSION_YIELD
            const uint64_t tk0 = HAP_perf_get_qtimer_count();
#if defined SC3_TWINS && defined SC3_QWEN4_CHAIN
            const int away = req.op != SC3_OP_QUIT && (sc3_vtcm_take(c) != 0 || (seq_ok && (req.op == SC3_OP_QWEN4_CHAIN || req.op == SC3_OP_QWEN4_CHAIN_BATCH) && sc3_share_fit(c, req.op == SC3_OP_QWEN4_CHAIN || (req.mode & 0xFFFFu) <= 8u) != 0));
#else
            const int away = req.op != SC3_OP_QUIT && sc3_vtcm_take(c) != 0;
#endif
            const int soon = !away && seq_ok && c->hdr && SC3_EARLY_ASKED(req, SC3_EARLY_WAITS) && *(const volatile uint32_t *)SC3_S_PTR(c, SC3_EARLY_OFF(c->hdr)) != SC3_EARLY_OF(req.op == SC3_OP_QWEN4_CHAIN_BATCH, req.K, req.pos); /* it was here before the session whose work it needs */
            rsp.reserved[1] = HAP_perf_get_qtimer_count() - tk0; /* part of dsp_ticks */
#ifdef SC3_ONE
            if (!away && !soon) { if (SC3_EARLY_ASKED(req, SC3_EARLY_WAITS)) sc3_one_start(0u); sc3_one_start(1u); }
#endif
#if defined SC3_PP_SMALL && defined SC3_QWEN4_GDN_LAZY
            if (c->draft.n && !away && !soon && seq_ok && req.op != SC3_OP_QUIT) sc3_draft_take(c, &req);
            if (c->draft_full && !away && !soon && seq_ok && req.op != SC3_OP_QUIT) sc3_draft_room(c, &req); /* with VTCM */
#endif
            if (away) {
                rsp.status = SC3_ST_VTCM_NEED; atomic_fetch_add(&c->bad_packets, 1);
            } else if (soon) {
                rsp.status = SC3_ST_NOT_READY; rsp.reserved[4] = SC3_EARLY_DID;
            } else
#endif
            if (SC3_MA_PACKET_REFUSE(c, req)) {
                rsp.status = SC3_MA_PACKET_STATUS(c, req); atomic_fetch_add(&c->guard_refusals, SC3_MA_GUARD_INC(c, req)); atomic_fetch_add(&c->bad_packets, SC3_MA_GUARD_INC(c, req)); atomic_fetch_add(&c->fault_packets, SC3_MA_FAULT_INC(c, req));
            } else if (!seq_ok) {
                rsp.status = SC3_ST_SEQ; atomic_fetch_add(&c->bad_packets, 1);
            } else if (req.op == SC3_OP_QUIT) {
                rsp.status = SC3_ST_OK; quit = 1;
            } else if (req.op == SC3_OP_POWER) {
                rsp.status = SC3_ST_OK; rsp.aux = sc3_power_vote(c, req.token);
            } else if (req.op == SC3_OP_FAULT_INJECT) {
                c->fault_terminal = 1; atomic_fetch_add(&c->fault_packets, 1);
                rsp.status = SC3_ST_FAULT_TERMINAL;
#ifdef SC3_M5_PREFILL
            } else if (req.op == SC3_OP_PREFILL_BATCH) {
                uint32_t M = req.token;
                if (c->hdr->cache_mode == 0u) {
                    rsp.status = SC3_ST_NOT_READY;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.flags != SC3_FLAG_LIVE_EMB || M == 0u || M > 64u ||
                           req.pos != (uint32_t)atomic_load(&c->tokens_computed) ||
                           req.pos + M > SC3_SEQ_MAX) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    touched_arena = 1;
                    uint32_t amax_out = 0xFFFFFFFFu, loff_out = 0;
                    int prc = sc3_prefill_batch(c, req.pos, M, &amax_out, &loff_out);
                    if (prc == 0) {
                        atomic_fetch_add(&c->tokens_computed, (uint64_t)M);
                        atomic_fetch_add(&c->gemv_calls, (uint64_t)(197u * M));
                        rsp.status = SC3_ST_OK;
                        rsp.argmax = amax_out;
                        rsp.logits_off = loff_out;
                        rsp.aux = 0;
                    } else {
                        c->fault_terminal = 1;
                        atomic_fetch_add(&c->bad_packets, 1);
                        atomic_fetch_add(&c->fault_packets, 1);
                        rsp.status = SC3_ST_GEMV_BAD;
                        rsp.aux = (uint32_t)(-prc);
                    }
                }
#endif
            } else if (req.op == SC3_OP_SUBMIT_TOKEN) {
                if (req.token >= SC3_VOCAB) {
                    rsp.status = SC3_ST_TOKEN_RANGE;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.pos >= SC3_SEQ_MAX) {
                    rsp.status = SC3_ST_POS_RANGE;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.flags == SC3_FLAG_TRANSPORT_ONLY) {
                    /* transport proof only: zero inference of any kind */
                    atomic_fetch_add(&c->transport_tokens, 1);
                    rsp.status = SC3_ST_OK;
                    rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                } else if (req.flags == 0) {
                    if (c->hdr->cache_mode == 0u) {
                        /* S1 refusal preserved in mode 0. */
                        rsp.status = SC3_ST_NOT_READY;
                        atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else if (req.pos != (uint32_t)atomic_load(&c->tokens_computed)) {
                        rsp.status = SC3_ST_BAD_ARG;
                        atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else if (req.pos >= SC3_ROWCACHE_SLOTS || req.token != c->hdr->rowcache_ids_hdr[req.pos]) {
                        rsp.status = SC3_ST_BAD_ARG;
                        atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else {
                        touched_arena = 1;
                        uint32_t amax_out = 0xFFFFFFFFu, loff_out = 0;
                        int crc = sc3_compute_token(c, req.token, req.pos,
#ifdef SC3_P3_LIVE
                                                    0,
#endif
                                                    &amax_out, &loff_out);
                        if (crc == 0) {
                            atomic_fetch_add(&c->tokens_computed, 1);
                            rsp.status = SC3_ST_OK;
                            rsp.argmax = amax_out;
                            rsp.logits_off = loff_out;
                            rsp.aux = 0;
                        } else {
                            c->fault_terminal = 1;
                            atomic_fetch_add(&c->bad_packets, 1);
                            atomic_fetch_add(&c->fault_packets, 1);
                            rsp.status = SC3_ST_GEMV_BAD;
                            rsp.aux = (uint32_t)(-crc);
                        }
                    }
#ifdef SC3_P3_LIVE
                } else if (req.flags == SC3_FLAG_LIVE_EMB) {
                    if (c->hdr->cache_mode == 0u) {
                        rsp.status = SC3_ST_NOT_READY;
                        atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else if (req.pos != (uint32_t)atomic_load(&c->tokens_computed)) {
                        rsp.status = SC3_ST_BAD_ARG;
                        atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else {
                        touched_arena = 1;
                        uint32_t amax_out = 0xFFFFFFFFu, loff_out = 0;
                        int crc = sc3_compute_token(c, req.token, req.pos, 1, &amax_out, &loff_out);
                        if (crc == 0) {
                            atomic_fetch_add(&c->tokens_computed, 1);
                            rsp.status = SC3_ST_OK;
                            rsp.argmax = amax_out;
                            rsp.logits_off = loff_out;
                            rsp.aux = 0;
                        } else {
                            c->fault_terminal = 1;
                            atomic_fetch_add(&c->bad_packets, 1);
                            atomic_fetch_add(&c->fault_packets, 1);
                            rsp.status = SC3_ST_GEMV_BAD;
                            rsp.aux = (uint32_t)(-crc);
                        }
                    }
#endif
                } else {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                }
            } else if (req.op == SC3_OP_SESSION_GEMV) {
                const struct sc3_header *hdr = c->hdr;
                if (hdr->cache_mode == 1u) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.flags != 0) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.token >= SC3_DESC_SLOTS) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.mode != hdr->desc[req.token].mode) {
                    rsp.status = SC3_ST_MODE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.R != hdr->desc[req.token].R || req.K != hdr->desc[req.token].K) {
                    rsp.status = SC3_ST_SHAPE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if ((hdr->desc[req.token].mode == 628
#ifdef SC3_ACTB_B
                            || hdr->desc[req.token].mode == 734
#endif
                           ) && hdr->desc[req.token].R > 2048u) {
                    /* S1 handler resid source is the 2048-wide zero page;
                     * larger 628/734 resid sites are refused here (S2 calls
                     * the helper directly with site pointers). */
                    rsp.status = SC3_ST_SHAPE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if ((uint64_t)hdr->desc[req.token].R * 4ull > (uint64_t)SC3_VOCAB * 4ull && !SC3_PROBE_S_GEMV_OK(hdr, hdr->desc[req.token].R)) {
                    rsp.status = SC3_ST_SHAPE_GUARD;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    const struct sc3_desc *d = &hdr->desc[req.token];
                    const float *act = (const float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
                    const float *resid = NULL;
                    if (d->mode == 628
#ifdef SC3_ACTB_B
                        || d->mode == 734
#endif
                       ) resid = (const float *)(SC3_S_PTR(c, hdr->zero_off));
                    else if (d->mode == 731
#ifdef SC3_ACTB_B
                             || d->mode == 735
#endif
                            ) resid = (const float *)(SC3_S_PTR(c, hdr->raw_resid_off));
                    float *out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
                    uint32_t asc_bits = 0;
                    int rc = sess_gemv(c, req.token, act, resid, out, &asc_bits, 1, 0);
                    touched_arena = 1;
                    if (rc == 0) {
                        atomic_fetch_add(&c->gemv_calls, 1);
                        rsp.status = SC3_ST_OK;
                        rsp.aux = asc_bits;
                        rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                    } else {
                        atomic_fetch_add(&c->gemv_bad, 1);
                        atomic_fetch_add(&c->bad_packets, 1);
                        rsp.status = SC3_ST_GEMV_BAD;
                        rsp.aux = (uint32_t)(-rc);
                    }
                }
#ifdef SC3_QWEN4_MOE
#ifdef SC3_PP_BATCH
            } else if (req.op == SC3_OP_QWEN4_MOE_BATCH) {
                const struct sc3_header *hdr = c->hdr;
                if (!(hdr->ma_flags & SC3_MA_FLAG_MOE)) { rsp.status = SC3_ST_BAD_OP; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
                else if (req.token >= hdr->moe_n_layers || req.flags != 0u || req.R > SC3_PP_MAX_M || req.pos == 0u || req.pos > req.R ||
                         SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(req.R, hdr->ma_flags) > c->s_size) { rsp.status = SC3_ST_BAD_ARG; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
                else {
                    touched_arena = 1;
                    sc3_lean_in(SC3_S_PTR(c, SC3_PP_X_OFF(hdr)), (size_t)req.pos * 4096u);
                    SC3_PP_VEC_SET(req.pos <= 8u);
                    const int rc = sc3_pp_moe_run(c, req.token, req.pos, req.R);
                    sc3_lean_out(SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, req.R, req.pos)), (size_t)req.pos * 4096u);
                    sc3_lean_out(SC3_S_PTR(c, SC3_PP_IDS_OFF(hdr, req.R)), (size_t)(SC3_PP_WORK_OFF(hdr, req.R) - SC3_PP_IDS_OFF(hdr, req.R)));
                    if (rc == 0) { atomic_fetch_add(&c->gemv_calls, 1); rsp.status = SC3_ST_OK; rsp.aux = 0; rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0; }
                    else { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); rsp.status = SC3_ST_GEMV_BAD; rsp.aux = (uint32_t)(-rc); }
                }
#ifdef SC3_CHAIN_PAIR
            } else if (req.op == SC3_OP_QWEN4_CHAIN_BATCH) {
                touched_arena = 1;
#ifdef SC3_QWEN4_GDN_LAZY
#ifdef SC3_PP_SMALL
                if (c->gdn_lazy && !SC3_PP_IS_DRAFT(&req)) {
#else
                if (c->gdn_lazy) {
#endif
                    sc3_moe_pool_wake(c); const int lrc = sc3_gdn_lazy_settle_all(c); atomic_store_explicit(&c->pool_active, 0u, memory_order_release); if (lrc) FARF(ERROR, "sc3: postponed state updates failed %d", lrc); }
#endif
                SC3_STEPS_BATCH sc3_pp_chain_request(c, &req, &rsp);
#ifdef SC3_DFLASH2
            } else if (req.op == SC3_OP_QWEN4_DRAFT) {
                touched_arena = 1; sc3_df2_request(c, &req, &rsp);
#endif
#endif
#ifdef SC3_QWEN4_GDN_OPT2
            } else if (req.op == SC3_OP_QWEN4_GDN_BATCH) {
                const struct sc3_header *hdr = c->hdr;
                if (!(hdr->ma_flags & SC3_MA_FLAG_GDN)) { rsp.status = SC3_ST_BAD_OP; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
                else if (req.token >= hdr->gdn_n_layers || req.flags != 0u || req.R > SC3_PP_MAX_M || req.pos == 0u || req.pos > req.R ||
                         SC3_PP_X_OFF(hdr) + SC3_PP_BYTES(req.R, hdr->ma_flags) > c->s_size) { rsp.status = SC3_ST_BAD_ARG; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
                else {
                    touched_arena = 1;
                    sc3_lean_in(SC3_S_PTR(c, SC3_PP_X_OFF(hdr)), (size_t)req.pos * 4096u);
#ifdef SC3_QWEN4_GDN_LAZY
                    if (c->gdn_lazy) { sc3_moe_pool_wake(c); (void)sc3_gdn_lazy_settle_all(c); atomic_store_explicit(&c->pool_active, 0u, memory_order_release); }
#endif
                    SC3_PP_VEC_SET(req.pos <= 8u);
                    const int rc = sc3_pp_gdn_run(c, req.token, req.pos, req.R);
                    sc3_lean_out(SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, req.R, req.pos)), (size_t)req.pos * 4096u);
                    sc3_lean_out(SC3_S_PTR(c, SC3_PP_TICKS_OFF(hdr, req.R)), 4096u);
                    if (rc == 0) { atomic_fetch_add(&c->gemv_calls, 1); rsp.status = SC3_ST_OK; rsp.aux = 0; rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0; }
                    else { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); rsp.status = SC3_ST_GEMV_BAD; rsp.aux = (uint32_t)(-rc); }
                }
#endif
#endif
            } else if (req.op == SC3_OP_QWEN4_MOE) {
                const struct sc3_header *hdr = c->hdr;
                if (!(hdr->ma_flags & SC3_MA_FLAG_MOE)) { rsp.status = SC3_ST_BAD_OP; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
                else if (req.pos != 0 || req.flags != 0) { rsp.status = SC3_ST_BAD_ARG; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
                else if (req.token >= hdr->moe_n_layers) { rsp.status = SC3_ST_BAD_ARG; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
                else {
                    touched_arena = 1; uint32_t mgemv = 0;
#ifdef SC3_QWEN4_LEAN_CACHE
#ifdef SC3_MOE_ANY
                    sc3_lean_in(SC3_S_PTR(c, hdr->raw_act_f32_off), SC3_MOEA_WIDTH * 4u);
#else
                    sc3_lean_in(SC3_S_PTR(c, hdr->raw_act_f32_off), 8192u);
#endif
#endif
                    int rc = sc3_moe_block(c, req.token, &mgemv);
#ifdef SC3_QWEN4_LEAN_CACHE
                    sc3_moe_lean_out(c);
#endif
                    if (rc == 0) { atomic_fetch_add(&c->gemv_calls, (uint64_t)mgemv); rsp.status = SC3_ST_OK; rsp.aux = 0; rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0; }
                    else { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); rsp.status = SC3_ST_GEMV_BAD; rsp.aux = (uint32_t)(-rc); }
                }
#ifdef SC3_QWEN4_MOE_TOKENLOOP
            } else if (req.op == SC3_OP_QWEN4_MOE_TOKENLOOP) {
                const struct sc3_header *hdr = c->hdr;
                if (!(hdr->ma_flags & SC3_MA_FLAG_MOE)) { rsp.status = SC3_ST_BAD_OP; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
                else if (req.token >= hdr->moe_n_layers) { rsp.status = SC3_ST_BAD_ARG; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1); }
                else if (req.pos == 0u || req.pos > SC3_MOE_TL_MAX_M || req.flags >= SC3_MOE_TL_MAX_M || req.flags + req.pos > SC3_MOE_TL_MAX_M) {
                    rsp.status = SC3_ST_BAD_ARG; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#ifdef SC3_TWO_TOK
                } else if (req.mode > 2u) {
                    rsp.status = SC3_ST_BAD_ARG; atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#endif
                } else {
                    touched_arena = 1; uint32_t mgemv = 0;
#ifdef SC3_QWEN4_LEAN_CACHE
                    sc3_lean_in((const uint8_t *)SC3_S_PTR(c, SC3_MOE_TL_ACT_OFF(hdr)) + (size_t)req.flags * 8192u, (size_t)req.pos * 8192u);
#endif
                    int rc = sc3_moe_tokenloop(c, req.token, req.flags, req.pos, req.mode, &mgemv);
#ifdef SC3_QWEN4_LEAN_CACHE
                    sc3_moe_lean_out(c);
                    {
                        const size_t p0 = req.flags, m = req.pos;
                        sc3_lean_out((uint8_t *)SC3_S_PTR(c, SC3_MOE_TL_OUT_OFF(hdr)) + p0 * 8192u, m * 8192u);
                        sc3_lean_out((uint8_t *)SC3_S_PTR(c, SC3_MOE_TL_IDS_OFF(hdr)) + p0 * 32u, m * 32u);
                        sc3_lean_out((uint8_t *)SC3_S_PTR(c, SC3_MOE_TL_WGT_OFF(hdr)) + p0 * 32u, m * 32u);
                        sc3_lean_out((uint8_t *)SC3_S_PTR(c, SC3_MOE_TL_LOGITS_OFF(hdr)) + p0 * 1024u, m * 1024u);
                        sc3_lean_out((uint8_t *)SC3_S_PTR(c, SC3_MOE_TL_RTICKS_OFF(hdr)) + p0 * 8u, m * 8u);
                        sc3_lean_out((uint8_t *)SC3_S_PTR(c, SC3_MOE_TL_TICKS_OFF(hdr)) + p0 * 8u, m * 8u);
                    }
#endif
                    if (rc == 0) { atomic_fetch_add(&c->gemv_calls, (uint64_t)mgemv); rsp.status = SC3_ST_OK; rsp.aux = 0; rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0; }
                    else { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); rsp.status = SC3_ST_GEMV_BAD; rsp.aux = (uint32_t)(-rc); }
                }
#endif
#endif
#ifdef SC3_QWEN4_GDN
            } else if (req.op == SC3_OP_QWEN4_GDN_DECODE) {
                const struct sc3_header *hdr = c->hdr;
                if (!(hdr->ma_flags & SC3_MA_FLAG_GDN)) {
                    rsp.status = SC3_ST_BAD_OP;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.pos != 0u || (req.flags != 0u && req.flags != 1u)) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.flags == 0u && req.token >= hdr->gdn_n_layers) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (c->pool_created != SC3_P3_NWORKERS || (uint64_t)c->vtcm_size < 8ull * 73728ull) {
                    rsp.status = SC3_ST_VTCM_NEED;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.flags == 1u) {
                    /* Dev unit-test sub-op: token=0 -> softplus+sigmoid sweep (64 floats in -> 128 out);
                     * token=1 -> gated RMSNorm (out[4096], z[4096], gamma[128] at kv_k_off -> raw_out_off). */
                    touched_arena = 1;
                    if (req.token == 0u) {
                        const float *in = (const float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
                        float *out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
                        for (uint32_t i = 0; i < 64u; i++) {
                            out[i] = sc3_gdn_softplus_f32(in[i]);
                            out[64u + i] = elem_sigmoid_f32(in[i]);
                        }
                        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, 512u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
                        rsp.status = SC3_ST_OK; rsp.aux = 0; rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                    } else if (req.token == 1u) {
                        const float *ws = (const float *)(SC3_S_PTR(c, hdr->kv_k_off));
                        float *out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
                        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)ws, 33280u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
                        const struct sc3_gdn_layer *gl0 = (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off);
                        float eps_f; memcpy(&eps_f, &gl0->eps_bits, 4);
                        atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                        for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
                        c->p3_job.job_kind = 20u;
                        c->p3_job.gdn_x = ws;
                        c->p3_job.gdn_z = ws + 4096u;
                        c->p3_job.gdn_norm = ws + 8192u;
                        c->p3_job.gdn_out = out;
                        c->p3_job.gdn_eps = eps_f;
                        atomic_store_explicit(&c->pool_done, 0, memory_order_release);
                        atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
                        (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
                        if (sc3_main_hvx_enter(c) == 0) {
                            sc3_gdn_gated_rmsnorm_worker(ws, ws + 4096u, ws + 8192u, out, eps_f, SC3_P3_NWORKERS, c->nth);
                            sc3_main_hvx_exit(c);
                        } else { atomic_store_explicit(&c->pool_bad, -38, memory_order_release); }
                        uint64_t wt0 = HAP_perf_get_qtimer_count();
                        int grc = 0;
                        while (SC3_POOL_WAITING(c)) {
                            if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) { grc = -38; break; }
                        }
                        if (grc == 0) grc = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
                        atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
                        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, 16384u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
                        rsp.status = (grc == 0) ? SC3_ST_OK : SC3_ST_GEMV_BAD;
                        rsp.aux = (grc == 0) ? 0u : (uint32_t)(-grc);
                        rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                    } else {
                        rsp.status = SC3_ST_BAD_ARG;
                        atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    }
                } else {
                    /* Full 11-op Gated DeltaNet decode block (Contract §5.2) */
                    touched_arena = 1;
                    const struct sc3_gdn_layer *gl = &((const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off))[req.token];
                    const float *x_in = (const float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
                    float *y_out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
#ifndef SC3_QWEN4_LEAN_CACHE
                    float *conv_ring = (float *)(c->arena_base[gl->state_arena] + gl->ring_off);
#endif
#ifndef SC3_QWEN4_GDN_OPT
                    float *rec_state = (float *)(c->arena_base[gl->state_arena] + gl->state_off);
#endif

                    /* Invalidate kind=3 state+ring before reading (coherent with any host restore) */
#ifdef SC3_QWEN4_LEAN_CACHE
                    sc3_lean_in(x_in, 8192u); /* the ring stays cached */
#else
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)conv_ring, 98304u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#endif
                    /* No clear needed with GDN_OPT: DMA moves the state and bypasses the cache,
                     * and no DSP code touches it after the session-init zeroing. */
#ifndef SC3_QWEN4_GDN_OPT
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)rec_state, 2097152u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#endif

                    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);

                    int grc = sc3_gdn_run_one_token(c, gl, x_in, y_out);

                    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);

                    /* Flush ring + output; invalidate DMA-written recurrent state */
#ifdef SC3_QWEN4_LEAN_CACHE
#ifdef SC3_QWEN4_QUASAR
                    sc3_lean_out((uint8_t *)SC3_S_PTR(c, hdr->kv_k_off), 115328u); /* qkvz may be written through the cache */
#else
                    sc3_lean_out((uint8_t *)SC3_S_PTR(c, hdr->kv_k_off) + 49152u, 66176u); /* scratch after the DMA-only qkvz */
#endif
#else
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)conv_ring, 98304u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
#ifndef SC3_QWEN4_GDN_OPT
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)rec_state, 2097152u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#endif
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)y_out, 8192u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);

                    if (grc == 0) {
                        atomic_fetch_add(&c->gemv_calls, 3);
                        rsp.status = SC3_ST_OK; rsp.aux = 0; rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                    } else {
                        atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1);
                        rsp.status = SC3_ST_GEMV_BAD; rsp.aux = (uint32_t)(-grc);
                    }
                }
#ifdef SC3_QWEN4_GDN_TOKENLOOP
            } else if (req.op == SC3_OP_QWEN4_GDN_TOKENLOOP) {
                const struct sc3_header *hdr = c->hdr;
                const uint32_t M = req.pos;
                const uint32_t pos0 = req.flags;
                if (!(hdr->ma_flags & SC3_MA_FLAG_GDN)) {
                    rsp.status = SC3_ST_BAD_OP;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (M == 0u || M > SC3_GDN_TL_MAX_M || pos0 > SC3_GDN_TL_MAX_M - M || req.token >= hdr->gdn_n_layers) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (c->pool_created != SC3_P3_NWORKERS || (uint64_t)c->vtcm_size < 8ull * 73728ull) {
                    rsp.status = SC3_ST_VTCM_NEED;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    touched_arena = 1;
                    const struct sc3_gdn_layer *gl = &((const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off))[req.token];
                    const float *x_batch = (const float *)(SC3_S_PTR(c, SC3_GDN_TL_ACT_OFF(hdr)));
                    float *y_batch = (float *)(SC3_S_PTR(c, SC3_GDN_TL_OUT_OFF(hdr)));
#ifndef SC3_QWEN4_LEAN_CACHE
                    float *conv_ring = (float *)(c->arena_base[gl->state_arena] + gl->ring_off);
#endif
#ifndef SC3_QWEN4_GDN_OPT
                    float *rec_state = (float *)(c->arena_base[gl->state_arena] + gl->state_off);
#endif

                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(x_batch + (size_t)pos0 * 2048u), (size_t)M * 8192u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#ifndef SC3_QWEN4_LEAN_CACHE
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)conv_ring, 98304u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#endif
#ifndef SC3_QWEN4_GDN_OPT
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)rec_state, 2097152u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#endif

                    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);

                    int grc = 0;
#ifdef SC3_TWO_TOK
                    if (req.mode > 1u) grc = sc3_gdn_run_loop(c, gl, x_batch + (size_t)pos0 * 2048u, y_batch + (size_t)pos0 * 2048u, M, req.mode, req.R);
                    else
#endif
                    for (uint32_t m = 0u; m < M && grc == 0; m++) {
                        grc = sc3_gdn_run_one_token(c, gl,
                                                    x_batch + (size_t)(pos0 + m) * 2048u,
                                                    y_batch + (size_t)(pos0 + m) * 2048u);
                    }

                    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);

#ifdef SC3_QWEN4_LEAN_CACHE
#ifdef SC3_QWEN4_QUASAR
                    sc3_lean_out((uint8_t *)SC3_S_PTR(c, hdr->kv_k_off), 115328u); /* qkvz may be written through the cache */
#else
                    sc3_lean_out((uint8_t *)SC3_S_PTR(c, hdr->kv_k_off) + 49152u, 66176u); /* scratch after the DMA-only qkvz */
#endif
#else
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)conv_ring, 98304u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
#ifndef SC3_QWEN4_GDN_OPT
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)rec_state, 2097152u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#endif
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(y_batch + (size_t)pos0 * 2048u), (size_t)M * 8192u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);

                    if (grc == 0) {
                        atomic_fetch_add(&c->gemv_calls, (uint64_t)M * 3ull);
                        rsp.status = SC3_ST_OK; rsp.aux = 0; rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                    } else {
                        atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1);
                        rsp.status = SC3_ST_GEMV_BAD; rsp.aux = (uint32_t)(-grc);
                    }
                }
#endif
#endif
#ifdef SC3_QWEN4_FA
            } else if (req.op == SC3_OP_QWEN4_FA_DECODE) {
                const struct sc3_header *hdr = c->hdr;
                if (!(hdr->ma_flags & SC3_MA_FLAG_FA)) {
                    rsp.status = SC3_ST_BAD_OP;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if ((req.flags != 0u && req.flags != 1u) || req.token >= hdr->fa_n_layers) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#ifdef SC3_FA_PAIR
                } else if (req.mode > 2u || (req.mode == 2u && (req.flags != 0u || SC3_HC_TOK_OFF(hdr) + SC3_HC_TOK_BYTES > hdr->x_off))) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.mode == 2u) { /* tokens at pos and pos + 1, the second one's buffers in SC3_FA_TOK_* */
                    sc3_fa_pair_request(c, &req, &rsp, 0); touched_arena = 1;
#endif
                } else if (c->pool_created != SC3_P3_NWORKERS) {
                    rsp.status = SC3_ST_VTCM_NEED;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    const struct sc3_fa_layer *fl = &((const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off))[req.token];
                    if (req.pos >= fl->rope_max_pos || (req.flags == 0u && req.pos >= fl->kv_seq_max)) {
                        rsp.status = SC3_ST_POS_RANGE;
                        atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else if (req.flags == 1u) {
                        /* Unit test: NEOX partial IMRoPE (hd=256, n_rot=64) on raw_act_f32_off -> raw_out_off */
                        touched_arena = 1;
                        const float *in = (const float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
                        float *out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
                        const float *rtab = (const float *)(c->arena_base[fl->rope_arena] + fl->rope_tab_off) + (size_t)req.pos * 64u;
                        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)in, 1024u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
                        int frc = 0;
                        if (sc3_main_hvx_enter(c) == 0) {
                            sc3_fa_rope_head256(in, rtab, rtab + 32u, out);
                            sc3_main_hvx_exit(c);
                        } else { frc = -38; }
                        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, 1024u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
                        rsp.status = (frc == 0) ? SC3_ST_OK : SC3_ST_GEMV_BAD;
                        rsp.aux = (frc == 0) ? 0u : (uint32_t)(-frc);
                        rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                    } else {
                        /* Full 6-stage Q4a dense hd=256 decode block */
                        touched_arena = 1;
                        const float *x_in = (const float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
                        float *y_out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
                        uint8_t *ws = (uint8_t *)(SC3_S_PTR(c, hdr->kv_k_off));
#ifndef SC3_QWEN4_LEAN_CACHE
                        float *pregate_out = (float *)(ws + SC3_FA_WS_PREGATE_OFF);
                        uint8_t *k_cache    = c->arena_base[fl->kv_arena] + fl->k_cache_off;
                        uint8_t *v_cache    = c->arena_base[fl->kv_arena] + fl->v_cache_off;
#endif
                        int frc = 0;

                        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)x_in, 8192u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);

                        /* Check input for NaN/Inf loudly before any append (Contract §5.3) */
                        for (uint32_t i = 0; i < 2048u; i++) {
                            uint32_t xb; memcpy(&xb, &x_in[i], 4);
                            if ((xb & 0x7F800000u) == 0x7F800000u) { frc = -55; break; }
                        }

                        if (frc == 0) {
                            atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                            for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);

                            frc = sc3_fa_run_token(c, fl, req.pos, x_in, y_out);

                            atomic_store_explicit(&c->pool_active, 0u, memory_order_release);

                            /* Flush pregate_out, gated_out, y_out, and appended KV rows */
#ifdef SC3_QWEN4_LEAN_CACHE
                            sc3_lean_out(ws, SC3_FA_WS_GATED_OFF + 16384u); /* all scratch, pregate included; KV stays cached */
                            sc3_lean_out(y_out, 8192u);
#else
                            qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)pregate_out, 32768u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
                            qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)y_out, 8192u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
                            for (uint32_t kv = 0; kv < 2u; kv++) {
                                for (uint32_t m = 0; m < 2u; m++) { const uint32_t t = m ? SC3_KV_V(fl->kv_type) : SC3_KV_K(fl->kv_type); /* the row's group */
                                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)((m ? v_cache : k_cache) + kv * (size_t)sc3_kv_plane(t, fl->kv_seq_max) + (size_t)(req.pos / 4u) * sc3_kv_group(t)), sc3_kv_group(t), QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); }
                            }
#endif
                        }

                        if (frc == 0) {
                            atomic_fetch_add(&c->gemv_calls, 4);
                            rsp.status = SC3_ST_OK; rsp.aux = c->fa_peak; rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                        } else {
                            atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1);
                            rsp.status = SC3_ST_GEMV_BAD; rsp.aux = (uint32_t)(-frc);
                        }
                    }
                }
#endif
#if defined(SC3_QWEN4_FA) && defined(SC3_QWEN4_QSA)
            } else if (req.op == SC3_OP_QWEN4_QSA_DECODE) {
                const struct sc3_header *hdr = c->hdr;
                if (!(hdr->ma_flags & SC3_MA_FLAG_QSA) || !(hdr->ma_flags & SC3_MA_FLAG_FA)) {
                    rsp.status = SC3_ST_BAD_OP;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if ((req.flags != 0u && req.flags != 1u) || req.token >= hdr->fa_n_layers) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#ifdef SC3_FA_PAIR
                } else if (req.mode > 2u || (req.mode == 2u && (req.flags != 0u || c->pool_created != SC3_P3_NWORKERS || SC3_HC_TOK_OFF(hdr) + SC3_HC_TOK_BYTES > hdr->x_off))) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.mode == 2u) { /* tokens at pos and pos + 1, the second one's buffers in SC3_FA_TOK_* */
                    sc3_fa_pair_request(c, &req, &rsp, 1); touched_arena = 1;
#endif
                } else {
                    const struct sc3_fa_layer *fl = &((const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off))[req.token];
                    const struct sc3_qsa_layer *ql = &((const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off))[req.token];
                    if (req.pos >= ql->capacity || req.pos >= fl->rope_max_pos) {
                        rsp.status = SC3_ST_POS_RANGE;
                        atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                    } else {
                        touched_arena = 1;
                        const float *x_in = (const float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
                        float *y_out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
                        float *qnorm = (float *)(SC3_S_PTR(c, hdr->raw_act_off));
                        uint8_t *cb = c->arena_base[ql->cache_arena];
                        struct sc3_qsa_state *st = (struct sc3_qsa_state *)(cb + ql->state_off);
#if defined(SC3_QWEN4_QSA_HVX) && !defined(SC3_QWEN4_LEAN_CACHE)
                        uint16_t *raw = (uint16_t *)(cb + ql->raw_off);
                        uint16_t *pools = (uint16_t *)(cb + ql->pool_off);
                        uint32_t *meta = (uint32_t *)(cb + ql->meta_off);
                        float *scores = (float *)(cb + ql->score_off);
                        uint32_t *sel = (uint32_t *)(cb + ql->sel_off);
#endif
#ifndef SC3_QWEN4_QSA_HVX
                        uint64_t lo = ql->state_off, hi = ql->state_off + sizeof(struct sc3_qsa_state);
                        uint64_t cand[5][2] = {
                            { ql->raw_off, (uint64_t)ql->capacity * 256ull },
                            { ql->pool_off, (uint64_t)(ql->capacity / 4u) * 256ull },
                            { ql->meta_off, (uint64_t)ql->capacity * 8ull },
                            { ql->score_off, (uint64_t)(ql->capacity / 4u) * 4ull },
                            { ql->sel_off, (uint64_t)SC3_QSA_MAX_SEL * 4ull } };
                        for (uint32_t ci = 0; ci < 5u; ci++) {
                            if (cand[ci][0] < lo) lo = cand[ci][0];
                            if (cand[ci][0] + cand[ci][1] > hi) hi = cand[ci][0] + cand[ci][1];
                        }
                        uint64_t qlen = ((hi - lo) + 127ull) & ~127ull;
                        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)x_in, 8192u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
                        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(cb + lo), (qurt_size_t)qlen,
                                             QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#else
                        /* The previous packet ended with a full flush, so nothing here is
                         * dirty. Drop only what this step reads. */
#ifndef SC3_QWEN4_LEAN_CACHE
                        const uint32_t row4 = req.pos & ~3u;
#endif
                        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)x_in, 8192u, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#ifndef SC3_QWEN4_LEAN_CACHE
                        sc3_qsa_cache(st, sizeof(*st), QURT_MEM_CACHE_INVALIDATE);
                        sc3_qsa_cache(raw + (uint64_t)row4 * 128u, 1024u, QURT_MEM_CACHE_INVALIDATE);
                        sc3_qsa_cache(pools, (uint64_t)((req.pos + 1u) / 4u) * 256u, QURT_MEM_CACHE_INVALIDATE);
                        sc3_qsa_cache(meta, (uint64_t)(req.pos + 1u) * 8u, QURT_MEM_CACHE_INVALIDATE);
#endif
#endif
                        int qrc = sc3_qsa_run_token(c, ql, req.pos, req.flags == 1u, x_in, qnorm);
                        if (qrc == 0) {
                            memcpy(y_out, qnorm, 2048u);
                            qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)y_out, 2048u,
                                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#ifndef SC3_QWEN4_QSA_HVX
                            qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(cb + lo), (qurt_size_t)qlen,
                                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#else
#ifdef SC3_QWEN4_LEAN_CACHE
                            sc3_lean_out(qnorm, 2048u); /* indexer state stays cached */
#else
                            sc3_qsa_cache(st, sizeof(*st), QURT_MEM_CACHE_FLUSH_INVALIDATE);
                            sc3_qsa_cache(raw + (uint64_t)req.pos * 128u, 256u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
                            sc3_qsa_cache(meta + (uint64_t)req.pos * 2u, 8u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
                            if (st->pools && (st->valid & 3u) == 0u)
                                sc3_qsa_cache(pools + (uint64_t)(st->pools - 1u) * 128u, 256u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
                            sc3_qsa_cache(scores, (uint64_t)st->pools * 4u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
                            sc3_qsa_cache(sel, (uint64_t)st->sel_count * 4u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
#endif
#endif
                            atomic_fetch_add(&c->gemv_calls, 2);
                            rsp.status = SC3_ST_OK; rsp.aux = st->sel_count;
                            rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                        } else {
                            atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1);
                            rsp.status = (qrc == -62 || qrc == -61) ? SC3_ST_POS_RANGE : SC3_ST_GEMV_BAD;
                            rsp.aux = (uint32_t)(-qrc);
                        }
                    }
                }
#endif
#ifdef SC3_QWEN4_LEAN_CACHE
#ifdef SC3_QWEN4_HC
            } else if (req.op == SC3_OP_QWEN4_HC) {
                const struct sc3_header *hdr = c->hdr;
                const struct sc3_hc_site *hs = (const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off) + req.token;
                if (!(hdr->ma_flags & SC3_MA_FLAG_HC)) {
                    rsp.status = SC3_ST_BAD_OP;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.token >= hdr->hc_n_sites || req.flags > 1u || req.pos != 0u || (req.flags == 1u && hs->groups != 9u)) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_HC_NT || (uint64_t)c->vtcm_size < (uint64_t)SC3_HC_NT * SC3_HC_VTCM_T) {
                    rsp.status = SC3_ST_VTCM_NEED;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#if defined(SC3_TWO_TOK) && defined(SC3_QWEN4_HC_OPT)
                } else if (req.mode > 2u || (req.mode == 2u && (req.flags != 0u || SC3_HC_TOK_OFF(hdr) + SC3_HC_TOK_BYTES > hdr->x_off))) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.mode == 2u) { /* mix two tokens: the first in the usual buffers, the second at SC3_HC_TOK_OFF */
                    uint8_t *t1 = (uint8_t *)(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr)));
                    const float *res[2] = { (const float *)(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr))), (const float *)t1 };
                    float *x[2] = { (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off)), (float *)(t1 + SC3_HC_TOK_X) };
                    float *inj[2] = { (float *)(SC3_S_PTR(c, SC3_HC_INJ_OFF(hdr))), (float *)(t1 + SC3_HC_TOK_INJ) };
                    uint8_t *ws[2] = { (uint8_t *)(SC3_S_PTR(c, SC3_HC_WS_OFF(hdr))), t1 + SC3_HC_TOK_WS };
                    touched_arena = 1;
                    for (int i = 0; i < 2; i++) sc3_lean_in(res[i], 32768u);
                    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
                    const int hrc = sc3_hc_mix_pair(c, hs, res, x, inj, ws);
                    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
                    for (int i = 0; i < 2; i++) sc3_lean_out(x[i], 8192u);
                    sc3_lean_out(inj[0], 128u + SC3_HC_WS_BYTES);
                    sc3_lean_out(inj[1], 128u + SC3_HC_WS_BYTES);
                    rsp.status = hrc ? SC3_ST_GEMV_BAD : SC3_ST_OK; rsp.aux = (uint32_t)(-hrc); rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                    if (hrc) { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); }
#elif defined(SC3_TWO_TOK)
                } else if (req.mode > 1u) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#endif
                } else {
                    float *res = (float *)(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)));
                    float *x = (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
                    const float *y = (const float *)(SC3_S_PTR(c, hdr->raw_out_off));
                    const float *inj = (const float *)(SC3_S_PTR(c, SC3_HC_INJ_OFF(hdr)));
                    int hrc = 0;
                    touched_arena = 1;
                    sc3_lean_in(res, 32768u);
                    if (req.flags == 0u) {
                        atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                        for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
                        hrc = sc3_hc_mix(c, hs, res, x);
                        atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
                        sc3_lean_out(x, 8192u);
                        sc3_lean_out(inj, 128u + SC3_HC_WS_BYTES); /* weights, then the workspace after them */
                    } else {
                        sc3_lean_in(y, 8192u);
                        sc3_lean_in(inj, 128u);
                        if (sc3_main_hvx_enter(c) == 0) { sc3_hc_combine(res, y, inj); sc3_main_hvx_exit(c); }
                        else hrc = -38;
                        sc3_lean_out(res, 32768u);
                    }
                    rsp.status = hrc ? SC3_ST_GEMV_BAD : SC3_ST_OK; rsp.aux = (uint32_t)(-hrc); rsp.argmax = 0xFFFFFFFFu; rsp.logits_off = 0;
                    if (hrc) { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); }
                }
#endif
#ifdef SC3_QWEN4_CHAIN
#ifdef SC3_TWO_STAGE
            } else if (req.op == SC3_OP_QWEN4_TWO_STAGE) {
                touched_arena = 1; sc3_ts_request(c, &req, &rsp);
#endif
            } else if (req.op == SC3_OP_QWEN4_CHAIN) {
#ifdef SC3_TWO_STAGE
                c->ts_rows = 0u;
#endif
                const struct sc3_header *hdr = c->hdr;
                #ifdef SC3_QWEN4_QUASAR
                const uint32_t with_head = req.flags & SC3_CHAIN_HEAD, count = req.flags & ~SC3_CHAIN_HEAD;
#else
                const uint32_t count = req.flags;
#endif
                rsp.status = (hdr->ma_flags & SC3_MA_FLAG_CHAIN) ? sc3_chain_check(c, req.token, count, req.pos) : SC3_ST_BAD_OP;
#ifdef SC3_QWEN4_QUASAR
                if (rsp.status == SC3_ST_OK && with_head && !(hdr->ma_flags & SC3_MA_FLAG_HEAD)) rsp.status = SC3_ST_BAD_ARG;
#endif
#ifdef SC3_CHAIN_PAIR
                const uint32_t pair = req.mode == 2u; /* two consecutive tokens, at pos and pos + 1 */
                if (rsp.status == SC3_ST_OK && req.mode > SC3_STEPS_PER(hdr)) rsp.status = SC3_ST_BAD_ARG;
                if (rsp.status == SC3_ST_OK && pair) rsp.status = sc3_chain_check_pair(c, &req, count, with_head);
#elif defined(SC3_TWO_TOK)
                if (rsp.status == SC3_ST_OK && req.mode > 1u) rsp.status = SC3_ST_BAD_ARG;
#endif
                if (rsp.status != SC3_ST_OK) {
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else {
                    uint32_t at = req.token;
                    touched_arena = 1;
                    sc3_lean_in(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)), 32768u);
#ifdef SC3_QWEN4_PLE
                    if (hdr->ma_flags & SC3_MA_FLAG_PLE) sc3_lean_in(SC3_S_PTR(c, SC3_PLE_IN_OFF(hdr)), 8192u);
#endif
#ifdef SC3_CHAIN_PAIR
                    if (pair) {
                        sc3_lean_in(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr)), 32768u);
#ifdef SC3_QWEN4_PLE
                        if (hdr->ma_flags & SC3_MA_FLAG_PLE) sc3_lean_in(SC3_S_PTR(c, SC3_PLE_IN2_OFF(hdr)), 8192u);
#endif
                    }
#endif
#ifdef SC3_ONE
                    sc3_one_start(2u);
#endif
                    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
#ifdef SC3_CHAIN_PAIR
#ifdef SC3_ROWS_WAIT
                    sc3_rows_tag = pair ? 0u : req.resid_scale_bits;
#endif
                    int crc = pair ? sc3_chain_run_pair(c, req.token, count, req.pos, &at) : sc3_chain_run(c, req.token, count, req.pos, &at);
#else
                    int crc = sc3_chain_run(c, req.token, count, req.pos, &at);
#endif
#ifdef SC3_ROWS_WAIT
                    sc3_rows_tag = 0u; rsp.reserved[5] = SC3_ROWS_DID;
#endif
#ifdef SC3_QWEN4_QUASAR
                    uint32_t best = 0xFFFFFFFFu;
#ifdef SC3_CHAIN_PAIR
                    uint32_t best2[2] = { 0xFFFFFFFFu, 0xFFFFFFFFu };
#endif
                    if (crc == 0 && with_head) {
                        const uint64_t th = HAP_perf_get_qtimer_count();
                        at = req.token + count; /* an error in the output layer */
#ifdef SC3_CHAIN_PAIR
                        if (pair) { crc = sc3_head_run_pair(c, best2); best = best2[0]; } else
#endif
                        crc = sc3_head_run(c, &best);
                        ((uint32_t *)(SC3_S_PTR(c, SC3_CHAIN_TICKS_OFF(hdr))))[count * SC3_CHAIN_STAGES - 1u] = (uint32_t)(HAP_perf_get_qtimer_count() - th);
                        SC3_PF_MARK(SC3_PF_HEAD);
                    }
#endif
#ifdef SC3_QK_PROF
                    if (count <= SC3_PF_LAYERS) { memcpy(SC3_S_PTR(c, SC3_PF_OFF(hdr)), c->pf, sizeof c->pf); sc3_lean_out(SC3_S_PTR(c, SC3_PF_OFF(hdr)), sizeof c->pf); }
#endif
                    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
                    if (crc == 0) { /* everything the blocks left in S; a failed packet gets the full flush */
                        sc3_lean_out(SC3_S_PTR(c, hdr->kv_k_off), SC3_CHAIN_TICKS_OFF(hdr) - hdr->kv_k_off + (uint64_t)count * SC3_CHAIN_STAGES * 4u);
                        sc3_moe_lean_out(c);
                        sc3_lean_out(SC3_S_PTR(c, hdr->raw_act_off), 2048u); /* indexer queries */
                        rsp.argmax = 0xFFFFFFFFu;
#ifdef SC3_CHAIN_PAIR
                        if (pair) { sc3_chain_pair_out(c, with_head); if (with_head) rsp.aux = best2[1]; }
#endif
#ifdef SC3_QWEN4_QUASAR
                        if (with_head) { sc3_head_lean_out(c); rsp.argmax = best; rsp.logits_off = (uint32_t)SC3_HEAD_LOGITS_OFF(hdr); }
#endif
#ifdef SC3_TWO_STAGE
                        if (with_head) rsp.reserved0 = c->ts_rows;
#endif
                    } else {
                        rsp.status = SC3_ST_GEMV_BAD; rsp.aux = (uint32_t)(-crc); rsp.argmax = at;
                        atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1);
                    }
                }
#endif
#ifdef SC3_QWEN4_PLE
            } else if (req.op == SC3_OP_QWEN4_PLE) {
                const struct sc3_header *hdr = c->hdr;
                if (!(hdr->ma_flags & SC3_MA_FLAG_PLE) || req.token || req.flags || req.pos) {
                    rsp.status = (hdr->ma_flags & SC3_MA_FLAG_PLE) ? SC3_ST_BAD_ARG : SC3_ST_BAD_OP;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#ifdef SC3_TWO_TOK
                } else if (req.mode > 2u || (req.mode == 2u && (c->pool_created != SC3_P3_NWORKERS || SC3_PLE_IN2_OFF(hdr) + 8192u > hdr->stage_off || SC3_HC_TOK_OFF(hdr) + SC3_HC_TOK_BYTES > hdr->x_off))) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.mode == 2u) { /* two consecutive tokens */
                    uint8_t *t1 = (uint8_t *)(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr)));
                    touched_arena = 1;
                    sc3_lean_in(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)), 32768u); sc3_lean_in(t1, 32768u);
                    sc3_lean_in(SC3_S_PTR(c, SC3_PLE_IN_OFF(hdr)), 8192u); sc3_lean_in(SC3_S_PTR(c, SC3_PLE_IN2_OFF(hdr)), 8192u);
                    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
                    const int prc = sc3_ple_run_pair(c);
                    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
                    sc3_lean_out(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)), 32768u); sc3_lean_out(t1, 32768u);
                    sc3_lean_out(SC3_S_PTR(c, SC3_HC_WS_OFF(hdr)), SC3_HC_WS_BYTES); sc3_lean_out(t1 + SC3_HC_TOK_WS, SC3_HC_WS_BYTES);
                    if (prc) { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); }
                    rsp.status = prc ? SC3_ST_GEMV_BAD : SC3_ST_OK; rsp.aux = (uint32_t)(-prc);
#endif
                } else {
                    touched_arena = 1;
                    sc3_lean_in(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)), 32768u);
                    sc3_lean_in(SC3_S_PTR(c, SC3_PLE_IN_OFF(hdr)), 8192u);
                    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
                    const int prc = sc3_ple_run(c);
                    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
                    if (prc == 0) {
                        sc3_lean_out(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)), 32768u);
                        sc3_lean_out(SC3_S_PTR(c, SC3_HC_WS_OFF(hdr)), SC3_HC_WS_BYTES);
                    } else { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); }
                    rsp.status = prc ? SC3_ST_GEMV_BAD : SC3_ST_OK; rsp.aux = (uint32_t)(-prc);
                }
#endif
#ifdef SC3_QWEN4_QUASAR
            } else if (req.op == SC3_OP_QWEN4_HEAD) {
#ifdef SC3_TWO_STAGE
                c->ts_rows = 0u;
#endif
                const struct sc3_header *hdr = c->hdr;
                if (!(hdr->ma_flags & SC3_MA_FLAG_HEAD) || req.token || req.flags || req.pos) {
                    rsp.status = (hdr->ma_flags & SC3_MA_FLAG_HEAD) ? SC3_ST_BAD_ARG : SC3_ST_BAD_OP;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_HC_NT || (uint64_t)c->vtcm_size < (uint64_t)SC3_HC_NT * SC3_HC_VTCM_T) {
                    rsp.status = SC3_ST_VTCM_NEED;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#if defined(SC3_TWO_TOK) && defined(SC3_QWEN4_HC_OPT)
                } else if (req.mode > SC3_STEPS_PER(hdr) || (req.mode == 2u && SC3_HEAD_TOK_OFF(hdr) + (((uint64_t)hdr->vocab + 31u) & ~31ull) * 4u > hdr->x_off)) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
                } else if (req.mode == 2u) { /* two tokens: rsp.argmax is the first one's top, rsp.aux the second one's */
                    uint32_t best[2] = { 0xFFFFFFFFu, 0xFFFFFFFFu };
                    uint8_t *t1 = (uint8_t *)(SC3_S_PTR(c, SC3_HC_TOK_OFF(hdr)));
                    touched_arena = 1;
                    sc3_lean_in(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)), 32768u);
                    sc3_lean_in(t1, 32768u);
                    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
                    const int hrc = sc3_head_run_pair(c, best);
                    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
                    if (hrc == 0) {
                        sc3_lean_out(SC3_S_PTR(c, hdr->raw_act_f32_off), 8192u);
                        sc3_lean_out(SC3_S_PTR(c, SC3_HC_INJ_OFF(hdr)), 128u + SC3_HC_WS_BYTES);
                        sc3_lean_out(t1 + SC3_HC_TOK_X, SC3_HC_TOK_BYTES - SC3_HC_TOK_X);
                        sc3_head_lean_out(c);
                        sc3_lean_out(SC3_S_PTR(c, SC3_HEAD_TOK_OFF(hdr)), (size_t)hdr->vocab * 4u);
                        rsp.logits_off = (uint32_t)SC3_HEAD_LOGITS_OFF(hdr);
#ifdef SC3_TWO_STAGE
                        rsp.reserved0 = c->ts_rows;
#endif
                    } else { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); }
                    rsp.status = hrc ? SC3_ST_GEMV_BAD : SC3_ST_OK; rsp.aux = hrc ? (uint32_t)(-hrc) : best[1]; rsp.argmax = best[0];
#elif defined(SC3_TWO_TOK)
                } else if (req.mode > 1u) {
                    rsp.status = SC3_ST_BAD_ARG;
                    atomic_fetch_add(&c->guard_refusals, 1); atomic_fetch_add(&c->bad_packets, 1);
#endif
                } else {
                    uint32_t best = 0xFFFFFFFFu;
                    touched_arena = 1;
                    sc3_lean_in(SC3_S_PTR(c, SC3_HC_RES_OFF(hdr)), 32768u);
                    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
                    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
                    const int hrc = sc3_head_run(c, &best);
                    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
                    if (hrc == 0) {
                        sc3_lean_out(SC3_S_PTR(c, hdr->raw_act_f32_off), 8192u);
                        sc3_lean_out(SC3_S_PTR(c, SC3_HC_INJ_OFF(hdr)), 128u + SC3_HC_WS_BYTES);
                        sc3_head_lean_out(c);
                        rsp.logits_off = (uint32_t)SC3_HEAD_LOGITS_OFF(hdr);
                    } else { atomic_fetch_add(&c->gemv_bad, 1); atomic_fetch_add(&c->bad_packets, 1); }
                    rsp.status = hrc ? SC3_ST_GEMV_BAD : SC3_ST_OK; rsp.aux = (uint32_t)(-hrc); rsp.argmax = best;
                }
#endif
            } else if (req.op == SC3_OP_QWEN4_STATE_SYNC) {
                touched_arena = 1; /* the full flush below is the sync */
                rsp.status = SC3_ST_OK; rsp.aux = SC3_SYNC_SETTLED;
#ifdef SC3_QWEN4_GDN_LAZY
                if (c->gdn_lazy) { sc3_moe_pool_wake(c); const int lrc = sc3_gdn_lazy_settle_all(c); atomic_store_explicit(&c->pool_active, 0u, memory_order_release); if (lrc) { rsp.status = SC3_ST_GEMV_BAD; rsp.aux = (uint32_t)(-lrc); }
                    else sc3_gdn_lazy_fresh(c); } /* the turns of the layers begin anew, as in a session that gets this state from a file: same rounding */
#endif
#endif
            } else {
                rsp.status = SC3_ST_BAD_OP; atomic_fetch_add(&c->bad_packets, 1);
            }
        }
        {
            const uint64_t t_leg = HAP_perf_get_qtimer_count();
            rsp.dsp_ticks = t_leg - t0 + 1;
#ifdef SC3_QWEN4_QUASAR
            SC3_STEPS_BEGAN rsp.reserved[0] = HAP_perf_get_pcycles() - pc0; /* with dsp_ticks: the core clock during the request */
#ifdef SC3_ONE
            rsp.reserved[3] = sc3_one_report();
#endif
#endif
            rsp.tokens_done = atomic_load(&c->tokens_computed);
            rsp.transport_tokens = atomic_load(&c->transport_tokens);
            rsp.gemv_calls = atomic_load(&c->gemv_calls);
            rsp.fault_latched = c->fault_terminal;
#ifdef SC3_QWEN4_LEAN_CACHE
            /* Unit sub-ops, failed packets and every other op keep the full flush;
             * QUIT needs one too, since the host unmaps the arenas next. */
            const int unit = (req.op == SC3_OP_QWEN4_GDN_DECODE || req.op == SC3_OP_QWEN4_FA_DECODE) && req.flags == 1u;
            const int lean = ((req.op >= SC3_OP_QWEN4_MOE && req.op <= SC3_OP_QWEN4_QSA_DECODE && !unit)
#ifdef SC3_QWEN4_QUASAR
                              || req.op == SC3_OP_QWEN4_HEAD
#ifdef SC3_QWEN4_PLE
                              || req.op == SC3_OP_QWEN4_PLE
#endif
#endif
#ifdef SC3_QWEN4_HC
                              || req.op == SC3_OP_QWEN4_HC
#endif
#ifdef SC3_QWEN4_CHAIN
                              || req.op == SC3_OP_QWEN4_CHAIN
#ifdef SC3_DFLASH2
                              || req.op == SC3_OP_QWEN4_DRAFT /* writes back its results itself */
#endif
#endif
                             SC3_STEPS_LEAN) && rsp.status == SC3_ST_OK;
            if ((touched_arena && !lean) || quit) sc3_cache_flush_all();
            SC3_MA_MARK_DISPATCHED(c, touched_arena);
#else
            if (touched_arena) sc3_cache_flush_all(); SC3_MA_MARK_DISPATCHED(c, touched_arena);
#endif
        }
#ifdef SC3_SESSION_YIELD
        if (rsp.status == SC3_ST_OK && SC3_EARLY_ASKED(req, SC3_EARLY_PASS)) { /* before the fast memory goes to the next one, which looks here first */
            uint32_t *const tag = (uint32_t *)SC3_S_PTR(c, SC3_EARLY_OFF(c->hdr)); *(volatile uint32_t *)tag = SC3_EARLY_OF(req.op == SC3_OP_QWEN4_CHAIN_BATCH, req.K, req.pos) + 1u; sc3_lean_out(tag, 4u); }
        if (req.op == SC3_OP_QWEN4_CHAIN || req.op == SC3_OP_QWEN4_CHAIN_BATCH) rsp.reserved[4] = SC3_EARLY_DID; /* always, so that the program knows before its first draft */
        {
            const uint64_t tg0 = HAP_perf_get_qtimer_count();
            if (sc3_vtcm_give(c) != 0) { rsp.status = SC3_ST_VTCM_NEED; atomic_fetch_add(&c->bad_packets, 1); }
            rsp.reserved[2] = HAP_perf_get_qtimer_count() - tg0; /* after dsp_ticks */
        }
#endif
#ifdef SC3_UNIVERSAL
        if (c->hdr->version == SC3_VERSION) memset(rsp.reserved, 0, sizeof(rsp.reserved)); /* Qwen3's program refuses a reply whose spare words are not zero */
#endif
        struct dspqueue_buffer wbuf;
        memset(&wbuf, 0, sizeof(wbuf));
        err = dspqueue_write(q, 0, 0, &wbuf, sizeof(rsp), (const uint8_t *)&rsp,
                             DSPQUEUE_TIMEOUT_NONE);
        if (err != 0) { c->last_err = (uint32_t)err; break; }
        if (quit) { atomic_store(&c->exited, 1); atomic_store(&c->killed, 1); break; }
    }
}
static void sc3_packet_cb(dspqueue_t q, int error, void *context) {
    (void)q; (void)error;
    struct sc3_ctx *c = (struct sc3_ctx *)context;
#ifdef SC3_TWIN_SESSION
    if (c && c->queue && c->sess_on) { (void)qurt_sem_up(&c->sess_go); return; } /* its own thread reads the queue (sc3_twin.inc) */
#endif
    if (c && c->queue) sc3_process(c);
}
static void sc3_error_cb(dspqueue_t q, int error, void *context) {
    (void)q;
    struct sc3_ctx *c = (struct sc3_ctx *)context;
    if (c) c->last_err = (uint32_t)error;
    FARF(ERROR, "sc3: dspqueue error callback 0x%08x", (unsigned)error);
}
AEEResult engine_iface_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    struct sc3_handle *h = (struct sc3_handle *)calloc(1, sizeof(*h));
    if (!h) return AEE_ENOMEMORY;
    *handle = (remote_handle64)h;
    FARF(ALWAYS, "sc3: open");
    return AEE_SUCCESS;
}
AEEResult engine_iface_ping(remote_handle64 handle, uint32_t x, uint32_t *y) {
    if (!handle || !y) return AEE_EBADPARM;
    *y = x * 2654435761u + 1u;
    return AEE_SUCCESS;
}
/* The session's power requests at a level of sc3_power.h; returns a bit per request that was refused. Below burst the DSP may move its clock itself between two corners and stays awake; the
 * corners are those of llama.cpp's modes of the same names. A number nobody knows counts as burst. */
#ifdef SC3_TWINS
#define SC3_POWER_OF(h) ((h)->power_mode & 0xFFu) /* the rest: sc3_twin.inc */
#else
#define SC3_POWER_OF(h) ((h)->power_mode)
#endif
static uint32_t sc3_power_vote(void *c, uint32_t mode) {
    static const struct { uint32_t lo, hi, hmx; } t[SC3_POWER_N] = {
        [SC3_POWER_BURST] = { HAP_DCVS_VCORNER_MAX, HAP_DCVS_VCORNER_MAX, HAP_DCVS_EXP_VCORNER_MAX },
        [SC3_POWER_SUSTAINED] = { HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_EXP_VCORNER_TUR_L2 },
        [SC3_POWER_HIGH] = { HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_EXP_VCORNER_TUR_L2 },
        [SC3_POWER_BALANCED] = { HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_EXP_VCORNER_NOM_L1 },
        [SC3_POWER_LOW_BALANCED] = { HAP_DCVS_VCORNER_NOM, HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_EXP_VCORNER_NOM },
        [SC3_POWER_HIGH_SAVER] = { HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_VCORNER_NOM, HAP_DCVS_EXP_VCORNER_SVS_L2 },
        [SC3_POWER_SAVER] = { HAP_DCVS_VCORNER_SVS, HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_EXP_VCORNER_SVS },
        [SC3_POWER_LOW_SAVER] = { HAP_DCVS_VCORNER_SVS2, HAP_DCVS_VCORNER_SVS2, HAP_DCVS_EXP_VCORNER_MIN_SVS } };
    if (mode >= SC3_POWER_N) mode = SC3_POWER_BURST;
    const uint32_t lo = t[mode].lo, hi = t[mode].hi, hmx = t[mode].hmx; const int burst = mode == SC3_POWER_BURST; uint32_t pw = 0; HAP_power_request_t rq;
    memset(&rq, 0, sizeof rq); rq.type = HAP_power_set_apptype; rq.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS; pw |= (uint32_t)(HAP_power_set(c, &rq) != 0);
    memset(&rq, 0, sizeof rq); rq.type = HAP_power_set_DCVS_v3; rq.dcvs_v3.set_dcvs_enable = TRUE; rq.dcvs_v3.dcvs_enable = burst ? FALSE : TRUE;
    rq.dcvs_v3.set_bus_params = TRUE; rq.dcvs_v3.bus_params.min_corner = lo; rq.dcvs_v3.bus_params.max_corner = hi; rq.dcvs_v3.bus_params.target_corner = hi;
    rq.dcvs_v3.set_core_params = TRUE; rq.dcvs_v3.core_params.min_corner = lo; rq.dcvs_v3.core_params.max_corner = hi; rq.dcvs_v3.core_params.target_corner = hi;
    rq.dcvs_v3.set_sleep_disable = TRUE; rq.dcvs_v3.sleep_disable = TRUE;
#if (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&rq, 1); if (mode <= SC3_POWER_HIGH) HAP_set_ddr_perf_mode(&rq, 1);
#endif
    pw |= (uint32_t)(HAP_power_set(c, &rq) != 0) << 1;
    memset(&rq, 0, sizeof rq); rq.type = HAP_power_set_HVX; rq.hvx.power_up = TRUE; pw |= (uint32_t)(HAP_power_set(c, &rq) != 0) << 2;
    memset(&rq, 0, sizeof rq); rq.type = HAP_power_set_HMX_v2; rq.hmx_v2.set_power = TRUE; rq.hmx_v2.power_up = TRUE; rq.hmx_v2.set_clock = TRUE; rq.hmx_v2.target_corner = hmx; rq.hmx_v2.max_corner = hmx;
    if (!burst) rq.hmx_v2.min_corner = hmx; /* burst: as it has always been */
    rq.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
#if __HVX_ARCH__ < 79
    /* HMX without a clock of its own (Snapdragon X, first generation): a request for a corner is refused (HAP_power.h). Then HMX is only switched on, the older way (the newer one refuses even that there), and its clock follows the core's, voted above */
    if (HAP_power_set(c, &rq) != 0) { memset(&rq, 0, sizeof rq); rq.type = HAP_power_set_HMX; rq.hmx.power_up = TRUE; pw |= (uint32_t)(HAP_power_set(c, &rq) != 0) << 3; }
#else
    pw |= (uint32_t)(HAP_power_set(c, &rq) != 0) << 3;
#endif
    return pw;
}
AEEResult engine_iface_session_init(remote_handle64 handle, uint64_t queue_id,
                                    uint32_t nth,
                                    uint32_t w_fd, uint64_t w_size,
                                    uint32_t s_fd, uint64_t s_size,
                                    int32_t *stage, uint32_t *import_rc,
                                    uint32_t *power_rc, uint32_t *vtcm_rc,
                                    uint32_t *arena_rc, uint32_t *worker_tid,
                                    uint64_t *vtcm_base, uint32_t *vtcm_size,
                                    uint64_t *w_va, uint64_t *s_va)
{
    struct sc3_handle *h = (struct sc3_handle *)handle;
    *stage = 0; *import_rc = 0; *power_rc = 0; *vtcm_rc = 0; *arena_rc = 0;
    *worker_tid = 0; *vtcm_base = 0; *vtcm_size = 0; *w_va = 0; *s_va = 0;
    if (!h) return AEE_EBADPARM;
    if (h->ctx) { *stage = SC3_STAGE_BUSY; return AEE_EITEMBUSY; }
    if (nth != SC3_NTH) { *stage = SC3_STAGE_NTH; return AEE_SUCCESS; }
    if (w_size == 0 || w_size >= (2ull << 30) || s_size == 0 || s_size >= (2ull << 30)) {
        *stage = SC3_STAGE_SIZE; return AEE_SUCCESS;
    }

    struct sc3_ctx *c = (struct sc3_ctx *)calloc(1, sizeof(*c));
    if (!c) return AEE_ENOMEMORY;
    h->ctx = c;
    atomic_init(&c->killed, 0); atomic_init(&c->exited, 0); atomic_init(&c->needs_release, 0);
    atomic_init(&c->packets_seen, 0); atomic_init(&c->last_seq, 0);
    atomic_init(&c->bad_packets, 0); atomic_init(&c->guard_refusals, 0);
    atomic_init(&c->fault_packets, 0); atomic_init(&c->tokens_computed, 0);
    atomic_init(&c->transport_tokens, 0); atomic_init(&c->gemv_calls, 0);
    atomic_init(&c->gemv_bad, 0);
    c->nth = SC3_POOL_THREADS < nth ? SC3_POOL_THREADS : nth; c->w_size = w_size; c->s_size = s_size;
    uint32_t pw = 0;
    int32_t fail_stage = 0;
    /* init_fail frees everything acquired and clears h->ctx, leaving
     * the handle reusable behind a fresh queue (shipped shape). */
    #define SC3_INIT_FAIL(st_) do { fail_stage = (st_); goto init_fail; } while (0)
    /* W map (mode 0), then S map (mode 0) */
    {
        void *va = HAP_mmap2(NULL, (size_t)w_size,
                             HAP_PROT_READ | HAP_PROT_WRITE, 0, (int)w_fd, 0);
        if (va == (void *)-1 || !va) { *arena_rc = 1001; SC3_INIT_FAIL(SC3_STAGE_MAP); }
        c->w_base = (uint8_t *)va;
#ifdef SC3_UNIVERSAL
        c->arena_base[0] = c->w_base; c->arena_va64[0] = (uint64_t)(uintptr_t)va; c->arena_size[0] = w_size; c->arena_kind[0] = SC3_ARENA_KIND_W_NORMAL;
#endif
        *w_va = (uint64_t)(uintptr_t)va;
    }
    {
        void *va = HAP_mmap2(NULL, (size_t)s_size,
                             HAP_PROT_READ | HAP_PROT_WRITE, 0, (int)s_fd, 0);
        if (va == (void *)-1 || !va) { *arena_rc = 1002; SC3_INIT_FAIL(SC3_STAGE_MAP); }
        c->s_base = (uint8_t *)va;
        *s_va = (uint64_t)(uintptr_t)va;
    }
    /* stage 45: header identity/dims/header==init-args */
    {
        const struct sc3_header *hdr = (const struct sc3_header *)c->w_base;
        if (hdr->magic != SC3_MAGIC_ARENA || hdr->version != SC3_VERSION ||
            hdr->nth != nth ||
            (uint64_t)hdr->w_size != w_size || (uint64_t)hdr->s_size != s_size ||
            hdr->header_bytes != sizeof(struct sc3_header) ||
            hdr->header_bytes > 131072u ||
            hdr->n_layer != SC3_N_LAYER || hdr->n_desc != SC3_N_DESC ||
            hdr->d_model != SC3_D_MODEL || hdr->n_head != SC3_N_HEAD ||
            hdr->n_kv_head != SC3_N_KV_HEAD || hdr->head_dim != SC3_HEAD_DIM ||
            hdr->ffn_dim != SC3_FFN_DIM || hdr->vocab != SC3_VOCAB ||
            hdr->seq_max != SC3_SEQ_MAX ||
            hdr->eps_bits != SC3_EPS_BITS || hdr->theta_bits != SC3_THETA_BITS ||
            hdr->kv_blocks != SC3_KV_NBLOCKS ||
            hdr->kv_layout != SC3_KV_LAYOUT_STAGED || hdr->kv_type != SC3_KV_TYPE_ACTIVE ||
            hdr->cache_mode > 1u) {
            *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
        }
        c->hdr = hdr;
    }
    /* stage 46: per-descriptor validation + norm offsets */
    {
        const struct sc3_header *hdr = c->hdr;
        uint32_t cnt628 = 0, cnt731 = 0, cnt670 = 0;
#ifdef SC3_ACTB_B
        uint32_t cnt734 = 0, cnt735 = 0, cnt736 = 0;
#ifdef SC3_FMT_DESC
        uint32_t cntfmt = 0;
#endif
#endif
        for (uint32_t i = 0; i < hdr->n_desc; i++) {
            uint32_t eR = 0, eK = 0;
            sc3_expect_shape(i, &eR, &eK);
            const struct sc3_desc *d = &hdr->desc[i];
            uint32_t mode = d->mode;
            if (mode == SC3_MODE_Q40_STAT) cnt628++;
            else if (mode == SC3_MODE_Q41_STAT) cnt731++;
            else if (mode == SC3_MODE_Q6K) cnt670++;
#ifdef SC3_ACTB_B
            else if (mode == SC3_MODE_Q40_ACTB) cnt734++;
            else if (mode == SC3_MODE_Q41_ACTB) cnt735++;
            else if (mode == SC3_MODE_Q6K_ACTB) cnt736++;
#endif
            const uint64_t rows_per_e = (uint64_t)eR / (uint64_t)nth;
#ifdef SC3_ACTB_B
            int mode_ok = (mode == 628 || mode == 731 || mode == 670 || mode == 734 || mode == 735 || mode == 736);
#else
            int mode_ok = (mode == 628 || mode == 731 || mode == 670);
#endif
#ifdef SC3_FMT_DESC
            const uint32_t fmt = SC3_FMT_DESC(mode); cntfmt += fmt; mode_ok |= (int)fmt;
            const uint64_t ext_e = fmt ? SC3_FMT_EXT(mode, eR, eK) : (uint64_t)nth *
#else
            const uint64_t ext_e = (uint64_t)nth *
#endif
                (((rows_per_e + 31ull) / 32ull) * (uint64_t)(eK / 32u) *
                 (mode_ok ? gemv_kernels_tiled_tile_bytes(mode) : 576ull));
            int placement_ok = 1;
            if (mode == SC3_MODE_Q41_STAT
#ifdef SC3_ACTB_B
                || mode == SC3_MODE_Q41_ACTB
#endif
               ) {
                uint32_t L = i / SC3_DK_NKIND, k = i % SC3_DK_NKIND;
                placement_ok = (k == SC3_DK_DOWN && L <= 2u);
            } else if (mode == SC3_MODE_Q6K
#ifdef SC3_ACTB_B
                       || mode == SC3_MODE_Q6K_ACTB
#endif
                      ) {
                placement_ok = (i == SC3_DESC_HEAD_IDX);
            }
            if (d->R != eR || d->K != eK || d->arena_id != 0 ||
                !mode_ok || !placement_ok ||
                d->blob_off < 131072u || (d->blob_off & 127u) != 0 ||
                (uint64_t)d->blob_off >= w_size ||
                (uint64_t)d->blob_off + ext_e > w_size) {
                *arena_rc = 1046u + i; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
        }
#ifdef SC3_ACTB_B
        {
            int g_ok = (cnt628 == 193u && cnt731 == 3u && cnt670 == 1u && cnt734 == 0u && cnt735 == 0u && cnt736 == 0u);
            int b_ok = (cnt734 == 193u && cnt735 == 3u && cnt736 == 1u && cnt628 == 0u && cnt731 == 0u && cnt670 == 0u);
#ifdef SC3_FMT_DESC /* any mix, Q4_0 in its fused form */
            if (cntfmt != 0u && cntfmt + cnt734 == 197u) b_ok = 1;
#endif
            if (!g_ok && !b_ok) {
                *arena_rc = 2046; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
        }
#else
        if (cnt628 != 193u || cnt731 != 3u || cnt670 != 1u) {
            *arena_rc = 2046; SC3_INIT_FAIL(SC3_STAGE_DESC);
        }
#endif
        for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
            const uint32_t offs8[2] = { hdr->attn_norm_off[L], hdr->ffn_norm_off[L] };
            const uint32_t offs5[2] = { hdr->q_norm_off[L], hdr->k_norm_off[L] };
            for (int j = 0; j < 2; j++) {
                if (offs8[j] < 131072u || (uint64_t)offs8[j] + 8192ull > w_size) {
                    *arena_rc = 3000u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                if (offs5[j] < 131072u || (uint64_t)offs5[j] + 512ull > w_size) {
                    *arena_rc = 3100u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
            }
        }
        if (hdr->out_norm_off < 131072u || (uint64_t)hdr->out_norm_off + 8192ull > w_size) {
            *arena_rc = 3200; SC3_INIT_FAIL(SC3_STAGE_DESC);
        }
    }
    /* stage 48: canonical S layout + KV table + cache ids */
    {
        const struct sc3_header *hdr = c->hdr;
        SC3_REGS_STORAGE struct { uint32_t hdr_off; uint32_t canon; uint32_t bytes; const char *name; } regs[16] = {
            { 0, SC3_S_KV_TABLE_OFF, SC3_S_KV_TABLE_BYTES, "kv_table" },
            { 0, SC3_S_KV_K_OFF, SC3_KV_PLANE_BYTES, "kv_k" },
            { 0, SC3_S_KV_V_OFF, SC3_KV_PLANE_BYTES, "kv_v" },
            { 0, SC3_S_STAGE_OFF, SC3_S_STAGE_BYTES, "stage" },
            { 0, SC3_S_TRIG_OFF, SC3_S_TRIG_BYTES, "trig" },
            { 0, SC3_S_X_OFF, 8192u, "x" },
            { 0, SC3_S_STAGE_EMB_OFF, 8192u, "stage_emb" },
            { 0, SC3_S_XFIN_OFF, 8192u, "xfin" },
            { 0, SC3_S_LOGITS_OFF, SC3_S_LOGITS_BYTES, "logits" },
            { 0, SC3_S_ZERO_OFF, 8192u, "zero" },
            { 0, SC3_S_ROWCACHE_OFF, 262144u, "rowcache" },
            { 0, SC3_S_ROWCACHE_IDS_OFF, 512u, "rowcache_ids" },
            { 0, SC3_S_RAW_ACT_F32_OFF, 24576u, "raw_act_f32" },
            { 0, SC3_S_RAW_ACT_OFF, SC3_S_RAW_ACT_BYTES, "raw_act" },
            { 0, SC3_S_RAW_OUT_OFF, SC3_S_RAW_OUT_BYTES, "raw_out" },
            { 0, SC3_S_RAW_RESID_OFF, 8192u, "raw_resid" },
        };
        const uint32_t hdr_bases[16] = {
            hdr->kv_table_off, hdr->kv_k_off, hdr->kv_v_off, hdr->stage_off,
            hdr->trig_off, hdr->x_off, hdr->stage_emb_off, hdr->xfin_off,
            hdr->logits_off, hdr->zero_off, hdr->rowcache_off, hdr->rowcache_ids_off,
            hdr->raw_act_f32_off, hdr->raw_act_off, hdr->raw_out_off, hdr->raw_resid_off,
        };
        uint32_t ps_total = SC3_S_TOTAL_BYTES; SC3_PROBE_S_FILL_REGS(hdr, regs, &ps_total); (void)regs; (void)ps_total;
        if (s_size != (uint64_t)SC3_S48_EXPECTED_TOTAL(hdr, regs, ps_total)) { *arena_rc = 2000; SC3_INIT_FAIL(SC3_STAGE_KV); }
        for (uint32_t i = 0; i < 16; i++) {
            if (hdr_bases[i] != regs[i].canon) {
                *arena_rc = 2001u + i; SC3_INIT_FAIL(SC3_STAGE_KV);
            }
            if ((uint64_t)hdr_bases[i] + regs[i].bytes > s_size) {
                *arena_rc = 2100u + i; SC3_INIT_FAIL(SC3_STAGE_KV);
            }
        }
        /* non-overlap over the (canonical) spans, checked explicitly */
        {
            uint32_t sorted_b[16], sorted_e[16];
            for (uint32_t i = 0; i < 16; i++) { sorted_b[i] = hdr_bases[i]; sorted_e[i] = hdr_bases[i] + regs[i].bytes; }
            for (uint32_t i = 0; i < 16; i++)
                for (uint32_t j = i + 1; j < 16; j++)
                    if (sorted_b[j] < sorted_b[i]) {
                        uint32_t tb = sorted_b[i]; sorted_b[i] = sorted_b[j]; sorted_b[j] = tb;
                        uint32_t te = sorted_e[i]; sorted_e[i] = sorted_e[j]; sorted_e[j] = te;
                    }
            for (uint32_t i = 1; i < 16; i++)
                if (sorted_b[i] < sorted_e[i - 1]) { *arena_rc = 2200; SC3_INIT_FAIL(SC3_STAGE_KV); }
        }
        /* KV block decomposition (exact, bitmaps 0, BF16, planes) */
        {
            const struct sc3_kv_block *tab =
                (const struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
            for (uint32_t i = 0; i < hdr->kv_blocks; i++) {
                uint32_t eL = i / (SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD);
                uint32_t ekv = (i / SC3_KV_BLOCKS_PER_HEAD) % SC3_N_KV_HEAD;
                uint32_t epos = (i % SC3_KV_BLOCKS_PER_HEAD) * SC3_KV_BLOCK_TOKENS;
                if (tab[i].layer != eL || tab[i].kv_head != ekv || tab[i].pos_lo != epos ||
                    tab[i].bitmap != 0 ||
                    tab[i].type_k != SC3_KV_TYPE_ACTIVE || tab[i].type_v != SC3_KV_TYPE_ACTIVE ||
                    tab[i].k_plane_off != hdr->kv_k_off + i * SC3_KV_BLOCK_BYTES ||
                    tab[i].v_plane_off != hdr->kv_v_off + i * SC3_KV_BLOCK_BYTES) {
                    *arena_rc = 3000u + i; SC3_INIT_FAIL(SC3_STAGE_KV);
                }
            }
        }
        /* cache consistency: mode 0 accepts only the all-sentinel
         * state; mode 1 requires hdr ids == S ids with a non-sentinel
         * prefix (each < vocab), sentinel suffix, plus all-zero
         * zero_off (8192 B) and raw_act_f32 zero-6144 (24576 B). */
        if (hdr->cache_mode == 0u) {
            const uint32_t *ids = (const uint32_t *)(SC3_S_PTR(c, hdr->rowcache_ids_off));
            for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) {
                if (ids[i] != 0xFFFFFFFFu || hdr->rowcache_ids_hdr[i] != 0xFFFFFFFFu) {
                    *arena_rc = 4100u + i; SC3_INIT_FAIL(SC3_STAGE_KV);
                }
            }
        } else {
            const uint32_t *ids = (const uint32_t *)(SC3_S_PTR(c, hdr->rowcache_ids_off));
            uint32_t prefix = 0;
            int seen_sentinel = 0;
            for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) {
                uint32_t hv = hdr->rowcache_ids_hdr[i];
                if (hv == 0xFFFFFFFFu) {
                    seen_sentinel = 1;
                } else if (seen_sentinel) {
                    *arena_rc = 4200u + i; SC3_INIT_FAIL(SC3_STAGE_KV);
                } else if (hv >= SC3_VOCAB) {
                    *arena_rc = 4300u + i; SC3_INIT_FAIL(SC3_STAGE_KV);
                } else {
                    prefix++;
                }
                if (ids[i] != hv) { *arena_rc = 4100u + i; SC3_INIT_FAIL(SC3_STAGE_KV); }
            }
            if (prefix == 0) { *arena_rc = 4001; SC3_INIT_FAIL(SC3_STAGE_KV); }
            {
                const uint8_t *zp = SC3_S_PTR(c, hdr->zero_off);
                for (uint32_t i = 0; i < 8192u; i++)
                    if (zp[i] != 0) { *arena_rc = 4400; SC3_INIT_FAIL(SC3_STAGE_KV); }
                const uint8_t *rp = SC3_S_PTR(c, hdr->raw_act_f32_off);
                for (uint32_t i = 0; i < 24576u; i++)
                    if (rp[i] != 0) { *arena_rc = 4500; SC3_INIT_FAIL(SC3_STAGE_KV); }
            }
        }
    }
    /* stage 42: VTCM-need guard before acquiring */
    uint64_t need_computed = sc3_vtcm_need(c->hdr);
    uint64_t need_eff = need_computed;
    {
        unsigned int qtotal0 = 8388608, qavail0 = 0;
        compute_res_vtcm_page_t ql1, ql2; memset(&ql1,0,sizeof(ql1)); memset(&ql2,0,sizeof(ql2));
        HAP_compute_res_query_VTCM(0, &qtotal0, &ql1, &qavail0, &ql2);
        uint32_t forced = c->hdr->vtcm_need_force;
        if (forced) need_eff = forced;
        FARF(ALWAYS, "sc3: vtcm need=%llu computed=%llu total=%u forced=%u host=%u",
             (unsigned long long)need_eff, (unsigned long long)need_computed,
             qtotal0, forced, c->hdr->vtcm_need_host);
        if (need_eff > (qtotal0 ? qtotal0 : 8388608)) { *vtcm_rc = 4001; SC3_INIT_FAIL(SC3_STAGE_VTCM_NEED); }
    }
    /* power votes (burst set proven in earlier probes) */
    pw = sc3_power_vote(c, SC3_POWER_OF(c->hdr));
    *power_rc = pw;
    /* VTCM acquire cacheable, hold for the whole session */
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
        HAP_compute_res_attr_set_release_callback(&attr, sc3_vtcm_release_cb, c);
        uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000);
        if (!rctx) { *vtcm_rc = 1001; SC3_INIT_FAIL(SC3_STAGE_VTCM_ACQ); }
        void *ptr = NULL; unsigned int psz = 0;
        if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &psz) != 0 || !ptr) {
            HAP_compute_res_release(rctx); *vtcm_rc = 1002; SC3_INIT_FAIL(SC3_STAGE_VTCM_ACQ);
        }
        int arc = HAP_compute_res_acquire_cached(rctx, 10000000);
        if (arc != 0) { *vtcm_rc = (uint32_t)(arc + 2000); HAP_compute_res_release(rctx); SC3_INIT_FAIL(SC3_STAGE_VTCM_ACQ); }
        if (need_eff > (uint64_t)psz) {
            *vtcm_rc = 4002; HAP_compute_res_release_cached(rctx);
            HAP_compute_res_release(rctx); SC3_INIT_FAIL(SC3_STAGE_VTCM_NEED);
        }
        c->vtcm_rctx = rctx; c->vtcm_base = (uint8_t *)ptr; c->vtcm_size = psz;
        *vtcm_base = (uint64_t)(uintptr_t)ptr; *vtcm_size = psz;
    }
    c->ringmem = memalign(128, gg_ring_sizeof(256));
    if (!c->ringmem) SC3_INIT_FAIL(SC3_STAGE_RINGMEM);
#ifdef SC3_P3_OPT
    c->ring = gg_ring_init(c->ringmem, 256);
#endif
#ifdef SC3_P3_POOL
    if (sc3_p3_pool_init(c) != 0) SC3_INIT_FAIL(SC3_STAGE_RINGMEM);
#endif
#ifdef SC3_M5_PREFILL
    {
        sc3_hmx_prefill_cfg_t hcfg;
        memset(&hcfg, 0, sizeof(hcfg));
        hcfg.rctx = c->vtcm_rctx;
        hcfg.vtcm_base = c->vtcm_base;
        hcfg.vtcm_size = c->vtcm_size;
        hcfg.n_hvx_threads = 6u;
        hcfg.manage_power = 0;
        if (sc3_hmx_prefill_init(&c->hmx_ctx, &hcfg) != 0 || !c->hmx_ctx) {
            *vtcm_rc = 4010;
            SC3_INIT_FAIL(SC3_STAGE_VTCM_ACQ);
        }
    }
#endif
    /* With the callback: nothing else here looks at the queue. The system of the X2 refuses a queue without one, the one of the 8 Elite takes it, and then no request was ever answered (2026-12-26) */
    int err = dspqueue_import(queue_id, sc3_packet_cb, sc3_error_cb, c, &c->queue);
    c->use_callbacks = 1;
    *import_rc = (uint32_t)err;
    if (err != 0) SC3_INIT_FAIL(SC3_STAGE_IMPORT);
    c->worker_tid32 = (uint32_t)qurt_thread_get_id();
    *worker_tid = c->worker_tid32;
    *stage = (pw == 0) ? SC3_STAGE_OK : SC3_STAGE_DEGRADED;
    FARF(ALWAYS, "sc3: init ok stage=%d import_rc=%u power_mask=0x%x vtcm=%p/%u worker=%u cb=%d w=%p/%llu s=%p/%llu need=%llu",
         *stage, *import_rc, pw, c->vtcm_base, c->vtcm_size, c->worker_tid32,
         c->use_callbacks, c->w_base, (unsigned long long)c->w_size,
         c->s_base, (unsigned long long)c->s_size, (unsigned long long)need_eff);
    return AEE_SUCCESS;
init_fail:
    *stage = fail_stage;
    FARF(ERROR, "sc3: init FAIL stage=%d import_rc=%u vtcm_rc=%u arena_rc=%u (cleaning up)",
         fail_stage, *import_rc, *vtcm_rc, *arena_rc);
    if (c->queue) { dspqueue_close(c->queue); c->queue = NULL; }
#ifdef SC3_M5_PREFILL
    if (c->hmx_ctx) { sc3_hmx_prefill_fini(c->hmx_ctx); c->hmx_ctx = NULL; }
#endif
#ifdef SC3_P3_POOL
    sc3_p3_pool_stop(c);
#endif
#ifdef SC3_PP_SMALL
    for (uint32_t i = 0; i < SC3_PP_KEEP_N; i++) { free(c->hc_keep[i]); c->hc_keep[i] = NULL; }
    for (uint32_t i = 0; i < sizeof c->tops / sizeof c->tops[0]; i++) { free(c->tops[i].at); c->tops[i].at = NULL; c->tops[i].ok = 0u; }
#endif
#ifdef SC3_QWEN4_GDN_LAZY
    if (c->gdn_lazy) { free(c->gdn_lazy); c->gdn_lazy = NULL; }
#ifdef SC3_PP_SMALL
    if (c->draft_eng) { free(c->draft_eng); c->draft_eng = NULL; }
    if (c->draft_conv) { free(c->draft_conv); c->draft_conv = NULL; }
    c->draft.n = 0u;
#endif
#ifdef SC3_DFLASH2
    if (c->df2) { free(c->df2); c->df2 = NULL; }
#endif
#ifdef SC3_TWO_STAGE
    if (c->ts) { free(c->ts); c->ts = NULL; } c->ts_k = 0u;
#endif
#if defined(SC3_QWEN4_FA_ROWS) && defined(SC3_QWEN4_AHEAD)
    sc3_fak_free(c);
#ifdef SC3_QWEN4_FA_TILES
    for (uint32_t i = 0; i < SC3_QSA_ATTN_LAYERS; i++) sc3_fat_free(c, i);
#endif
#endif
#endif
    if (c->ringmem) { free(c->ringmem); c->ringmem = NULL; }
    if (c->vtcm_rctx) {
#ifdef SC3_SESSION_YIELD
        if (!c->vtcm_away)
#endif
        HAP_compute_res_release_cached(c->vtcm_rctx);
        HAP_compute_res_release(c->vtcm_rctx);
        c->vtcm_rctx = 0;
    }
    if (c->s_base) { HAP_munmap2(c->s_base, (size_t)c->s_size); c->s_base = NULL; }
#ifdef SC3_MULTI_ARENA
    if (c->n_w_arenas > 1u) {
        for (uint32_t ai = 0; ai < c->n_w_arenas; ai++) {
            if (c->arena_base[ai]) { HAP_munmap2(c->arena_base[ai], (size_t)c->arena_size[ai]); c->arena_base[ai] = NULL; }
        }
        c->w_base = NULL;
    } else if (c->w_base) { HAP_munmap2(c->w_base, (size_t)c->w_size); c->w_base = NULL; }
#else
    if (c->w_base) { HAP_munmap2(c->w_base, (size_t)c->w_size); c->w_base = NULL; }
#endif
#if (__HEXAGON_ARCH__ >= 79)
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_DCVS_v3; rq.dcvs_v3.set_dcvs_enable=TRUE; rq.dcvs_v3.dcvs_enable=TRUE; HAP_power_set((void*)c,&rq); }
#endif
    free(c);
    h->ctx = NULL;
    return AEE_SUCCESS;
    #undef SC3_INIT_FAIL
}


#ifdef SC3_MULTI_ARENA
#ifdef SC3_MULTI_ARENA
/* Q1-4 split-S resolver (n_s==1 fast path is the legacy pointer;
 * split selects the FD holding the logical offset; every accessed
 * object lies within one region, hence within one FD). */
__attribute__((visibility("hidden"))) uint8_t *sc3_s_ptr(const struct sc3_ctx *c, uint64_t off) {
    if (c->n_s_arenas <= 1u) return c->s_base + off;
    uint64_t base = 0;
    for (uint32_t i = 0; i < c->n_s_arenas; i++) {
        if (off < base + c->s_sizes[i]) return c->s_bases[i] + (off - base);
        base += c->s_sizes[i];
    }
    return c->s_bases[c->n_s_arenas - 1u] + (off - base);
}
__attribute__((visibility("hidden"))) uint64_t sc3_s_fd_off(const struct sc3_ctx *c, uint64_t off) {
    if (c->n_s_arenas <= 1u) return 0;
    uint64_t base = 0;
    for (uint32_t i = 0; i < c->n_s_arenas; i++) {
        if (off < base + c->s_sizes[i]) return base;
        base += c->s_sizes[i];
    }
    return base - (c->n_s_arenas ? c->s_sizes[c->n_s_arenas - 1u] : 0);
}
__attribute__((visibility("hidden"))) uint8_t *sc3_s_fd_base(const struct sc3_ctx *c, uint64_t off) { return sc3_s_ptr(c, sc3_s_fd_off(c, off)); }
__attribute__((visibility("hidden"))) uint64_t sc3_s_fd_size(const struct sc3_ctx *c, uint64_t off) {
    if (c->n_s_arenas <= 1u) return c->s_size;
    uint64_t base = 0;
    for (uint32_t i = 0; i < c->n_s_arenas; i++) {
        if (off < base + c->s_sizes[i]) return c->s_sizes[i];
        base += c->s_sizes[i];
    }
    return c->s_sizes[c->n_s_arenas - 1u];
}
__attribute__((visibility("hidden"))) int sc3_s_ok(const struct sc3_ctx *c, const void *p) {
    const uint8_t *pp = (const uint8_t *)p;
    if (c->n_s_arenas <= 1u) return !(pp < c->s_base || pp > c->s_base + c->s_size);
    for (uint32_t i = 0; i < c->n_s_arenas; i++)
        if (pp >= c->s_bases[i] && pp <= c->s_bases[i] + c->s_sizes[i]) return 1;
    return 0;
}
__attribute__((visibility("hidden"))) uint64_t sc3_s_off(const struct sc3_ctx *c, const void *p) {
    const uint8_t *pp = (const uint8_t *)p;
    if (c->n_s_arenas <= 1u) return (uint64_t)(pp - c->s_base);
    uint64_t base = 0;
    for (uint32_t i = 0; i < c->n_s_arenas; i++) {
        if (pp >= c->s_bases[i] && pp <= c->s_bases[i] + c->s_sizes[i]) return base + (uint64_t)(pp - c->s_bases[i]);
        base += c->s_sizes[i];
    }
    return (uint64_t)(pp - c->s_base);
}
__attribute__((visibility("hidden"))) uint64_t sc3_w_ptr64(const struct sc3_ctx *c, const struct sc3_desc *d) {
#ifdef SC3_MULTI_PD_EXTVA
    return c->arena_va64[d->arena_id] + d->blob_off;
#else
    return (uint64_t)(uintptr_t)sc3_w_ptr(c, d);
#endif
}
#endif

/* Q1-3 probe-S stage-48 formula (shared by legacy/MA stage-48 blocks
 * via SC3_PROBE_S_FILL_REGS; inert unless bit2 is set). Recomputes the
 * same region order as the canonical layout with vocab-sized logits /
 * raw_out and a raw_act region sized to the largest probe desc. */
void sc3_probe_s_fill_regs(const struct sc3_header *hdr, void *regs_v, uint32_t *total_out) {
    struct sc3_s48_reg { uint32_t hdr_off; uint32_t canon; uint32_t bytes; const char *name; };
    struct sc3_s48_reg *regs = (struct sc3_s48_reg *)regs_v;
    if (!(hdr->ma_flags & SC3_MA_FLAG_PROBE_S)) return;
    uint64_t max_prep = 0;
    for (uint32_t i = 0; i < hdr->n_desc && i < SC3_DESC_SLOTS; i++) {
        if (SC3_QK_MODE(hdr->desc[i].mode)) continue; /* staged in VTCM */
        uint64_t p = gemv_kernels_tiled_act_bytes(hdr->desc[i].mode, hdr->desc[i].K);
        if (p > max_prep) max_prep = p;
    }
    uint64_t need = sc3_align128(sc3_align128(max_prep) + 8ull);
    uint64_t raw_act = need > (uint64_t)SC3_S_RAW_ACT_BYTES ? need : (uint64_t)SC3_S_RAW_ACT_BYTES;
    uint32_t vocab = hdr->vocab;
    uint32_t logits_bytes = 2u * vocab * 4u;
    uint32_t zero_off = SC3_S_LOGITS_OFF - SC3_S_CUT(hdr) + logits_bytes; SC3_S_LEAN_REGS(hdr, regs)
    uint32_t trig_off = zero_off + 8192u;
    uint32_t rowcache_off = trig_off + SC3_S_TRIG_BYTES;
    uint32_t rowcache_ids_off = rowcache_off + 262144u;
    uint32_t raw_act_f32_off = rowcache_ids_off + 512u;
    uint32_t raw_act_off = raw_act_f32_off + 24576u;
    uint32_t raw_out_off = raw_act_off + (uint32_t)raw_act;
    uint32_t raw_out_bytes = vocab * 4u + 4096u;
    uint32_t raw_resid_off = raw_out_off + raw_out_bytes;
    regs[4].canon = trig_off;
    regs[8].bytes = logits_bytes;
    regs[9].canon = zero_off;
    regs[10].canon = rowcache_off;
    regs[11].canon = rowcache_ids_off;
    regs[12].canon = raw_act_f32_off;
    regs[13].canon = raw_act_off;
    regs[13].bytes = (uint32_t)raw_act;
    regs[14].canon = raw_out_off;
    regs[14].bytes = raw_out_bytes;
    regs[15].canon = raw_resid_off;
    *total_out = raw_resid_off + 8192u;
}

/* Q1-4 per-kind map (table entry idx); stores va64/base/kind/size.
 * kind1: HAP_mem_request EXTENDED_MAP RW NON_SHARED offset 0 (W11
 * precedent); returns 0 or stage-44 subcode (1001+idx W / 1002+j S). */
static uint32_t sc3_ma_map_entry(struct sc3_ctx *c, const struct sc3_arena *tab,
                                 uint32_t idx, uint32_t fd, uint64_t size, uint32_t n_w) {
    uint32_t kind = tab[idx].kind;
    c->arena_kind[idx] = kind; c->arena_size[idx] = size;
#ifdef SC3_PP_SMALL
    c->arena_gen++;
#endif
    if (kind == SC3_ARENA_KIND_W_EXT) {
#ifdef SC3_MULTI_PD_EXTVA
        HAP_mem_req_payload_t p;
        memset(&p, 0, sizeof(p));
        p.request_id = HAP_MEM_MAP;
        p.mmap.addr = 0; p.mmap.len = size; p.mmap.fd = (int)fd; p.mmap.dsp_pa = 0;
        p.mmap.prot = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ | HAP_PROT_WRITE;
        p.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
        if (!HAP_mem_request) return 1001u + idx; /* the shell has none: no extended arenas here */
        int rc = HAP_mem_request(&p);
        if (rc != 0 || p.mmap.dsp_va == 0) return 1001u + idx;
        c->arena_va64[idx] = p.mmap.dsp_va;
        c->arena_base[idx] = (uint8_t *)(uintptr_t)(uint32_t)p.mmap.dsp_va;
        return 0;
#else
        return 9001u + idx;
#endif
    }
    void *va = HAP_mmap2(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, (int)fd, 0);
    if (va == (void *)-1 || !va) return idx < n_w ? 1001u + idx : 1002u + (idx - n_w);
    c->arena_base[idx] = (uint8_t *)va;
    c->arena_va64[idx] = (uint64_t)(uintptr_t)va;
    return 0;
}
static void sc3_ma_unmap_entry(struct sc3_ctx *c, uint32_t idx) {
    if (!c->arena_va64[idx] && !c->arena_base[idx]) return;
#ifdef SC3_PP_SMALL
    c->arena_gen++;
#endif
    if (c->arena_kind[idx] == SC3_ARENA_KIND_W_EXT) {
#ifdef SC3_MULTI_PD_EXTVA
        HAP_mem_req_payload_t p;
        memset(&p, 0, sizeof(p));
        p.request_id = HAP_MEM_UNMAP;
        p.munmap.dsp_va = c->arena_va64[idx];
        p.munmap.len = c->arena_size[idx];
        if (HAP_mem_request) (void)HAP_mem_request(&p);
#endif
    } else if (c->arena_base[idx]) {
        HAP_munmap2(c->arena_base[idx], (size_t)c->arena_size[idx]);
    }
    c->arena_base[idx] = NULL; c->arena_va64[idx] = 0;
}
/* Q1-4 stage 48 (extracted; called at init when complete-at-init, else
 * by the completing session_add_arenas call). logical_s = hdr->s_size. */
static int32_t sc3_ma_stage48(struct sc3_ctx *c, uint64_t logical_s, uint32_t *arc_out) {
    const struct sc3_header *hdr = c->hdr;
    SC3_REGS_STORAGE struct { uint32_t hdr_off; uint32_t canon; uint32_t bytes; const char *name; } regs[16] = {
        { 0, SC3_S_KV_TABLE_OFF, SC3_S_KV_TABLE_BYTES, "kv_table" },
        { 0, SC3_S_KV_K_OFF, SC3_KV_PLANE_BYTES, "kv_k" },
        { 0, SC3_S_KV_V_OFF, SC3_KV_PLANE_BYTES, "kv_v" },
        { 0, SC3_S_STAGE_OFF, SC3_S_STAGE_BYTES, "stage" },
        { 0, SC3_S_TRIG_OFF, SC3_S_TRIG_BYTES, "trig" },
        { 0, SC3_S_X_OFF, 8192u, "x" },
        { 0, SC3_S_STAGE_EMB_OFF, 8192u, "stage_emb" },
        { 0, SC3_S_XFIN_OFF, 8192u, "xfin" },
        { 0, SC3_S_LOGITS_OFF, SC3_S_LOGITS_BYTES, "logits" },
        { 0, SC3_S_ZERO_OFF, 8192u, "zero" },
        { 0, SC3_S_ROWCACHE_OFF, 262144u, "rowcache" },
        { 0, SC3_S_ROWCACHE_IDS_OFF, 512u, "rowcache_ids" },
        { 0, SC3_S_RAW_ACT_F32_OFF, 24576u, "raw_act_f32" },
        { 0, SC3_S_RAW_ACT_OFF, SC3_S_RAW_ACT_BYTES, "raw_act" },
        { 0, SC3_S_RAW_OUT_OFF, SC3_S_RAW_OUT_BYTES, "raw_out" },
        { 0, SC3_S_RAW_RESID_OFF, 8192u, "raw_resid" },
    };
    const uint32_t hdr_bases[16] = {
        hdr->kv_table_off, hdr->kv_k_off, hdr->kv_v_off, hdr->stage_off,
        hdr->trig_off, hdr->x_off, hdr->stage_emb_off, hdr->xfin_off,
        hdr->logits_off, hdr->zero_off, hdr->rowcache_off, hdr->rowcache_ids_off,
        hdr->raw_act_f32_off, hdr->raw_act_off, hdr->raw_out_off, hdr->raw_resid_off,
    };
    uint32_t ps_total = SC3_S_TOTAL_BYTES; SC3_PROBE_S_FILL_REGS(hdr, regs, &ps_total); (void)regs; (void)ps_total;
    { uint64_t ssum = 0; for (uint32_t sj = 0; sj < c->n_s_arenas; sj++) ssum += c->s_sizes[sj];
      if (ssum != (uint64_t)hdr->s_size) { *arc_out = 2300; return SC3_STAGE_KV; } }
    /* r2 fix1: interior cumulative cuts must land on a region boundary
     * (hdr base fields = region starts; 2301 = mid-region cut). */
    { uint64_t cum = 0;
      for (uint32_t sj = 0; sj + 1u < c->n_s_arenas; sj++) {
        cum += c->s_sizes[sj];
        int ok = 0;
        for (uint32_t i = 0; i < 16; i++) if (cum == (uint64_t)hdr_bases[i]) ok = 1;
        if (!ok) { *arc_out = 2301; return SC3_STAGE_KV; }
      } }
#ifdef SC3_DFLASH2 /* the drafter's memory lies behind everything else, in one piece with it */
    if (SC3_DF2_OWN_BAD(c)) { *arc_out = 2000; return SC3_STAGE_KV; } if (SC3_DF2_TAIL(hdr->ma_flags)) { if (logical_s <= SC3_DF2_AREA || (logical_s & 4095u) || c->n_s_arenas != 1u) { *arc_out = 2000; return SC3_STAGE_KV; } logical_s -= SC3_DF2_AREA; }
#endif
#ifdef SC3_PP_BATCH
    if (logical_s != (uint64_t)SC3_S48_EXPECTED_TOTAL(hdr, regs, ps_total) && !sc3_pp_size_ok(logical_s, (uint64_t)SC3_S48_EXPECTED_TOTAL(hdr, regs, ps_total), hdr->ma_flags)) { *arc_out = 2000; return SC3_STAGE_KV; }
#else
    if (logical_s != (uint64_t)SC3_S48_EXPECTED_TOTAL(hdr, regs, ps_total)) { *arc_out = 2000; return SC3_STAGE_KV; }
#endif
    for (uint32_t i = 0; i < 16; i++) {
        if (hdr_bases[i] != regs[i].canon) { *arc_out = 2001u + i; return SC3_STAGE_KV; }
        if ((uint64_t)hdr_bases[i] + regs[i].bytes > logical_s) { *arc_out = 2100u + i; return SC3_STAGE_KV; }
    }
    {
        uint32_t sorted_b[16], sorted_e[16];
        for (uint32_t i = 0; i < 16; i++) { sorted_b[i] = hdr_bases[i]; sorted_e[i] = hdr_bases[i] + regs[i].bytes; }
        for (uint32_t i = 0; i < 16; i++)
            for (uint32_t j = i + 1; j < 16; j++)
                if (sorted_b[j] < sorted_b[i]) {
                    uint32_t tb = sorted_b[i]; sorted_b[i] = sorted_b[j]; sorted_b[j] = tb;
                    uint32_t te = sorted_e[i]; sorted_e[i] = sorted_e[j]; sorted_e[j] = te;
                }
        for (uint32_t i = 1; i < 16; i++)
            if (sorted_b[i] < sorted_e[i - 1]) { *arc_out = 2200; return SC3_STAGE_KV; }
    }
    {
        const struct sc3_kv_block *tab =
            (const struct sc3_kv_block *)(SC3_S_PTR(c, hdr->kv_table_off));
        for (uint32_t i = 0; i < hdr->kv_blocks; i++) {
            uint32_t eL = i / (SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD);
            uint32_t ekv = (i / SC3_KV_BLOCKS_PER_HEAD) % SC3_N_KV_HEAD;
            uint32_t epos = (i % SC3_KV_BLOCKS_PER_HEAD) * SC3_KV_BLOCK_TOKENS;
            if (tab[i].layer != eL || tab[i].kv_head != ekv || tab[i].pos_lo != epos ||
                tab[i].bitmap != 0 ||
                tab[i].type_k != SC3_KV_TYPE_ACTIVE || tab[i].type_v != SC3_KV_TYPE_ACTIVE ||
                tab[i].k_plane_off != hdr->kv_k_off + i * SC3_KV_BLOCK_BYTES ||
                tab[i].v_plane_off != hdr->kv_v_off + i * SC3_KV_BLOCK_BYTES) {
                *arc_out = 3000u + i; return SC3_STAGE_KV;
            }
        }
    }
    if (hdr->cache_mode == 0u) {
        const uint32_t *ids = (const uint32_t *)(SC3_S_PTR(c, hdr->rowcache_ids_off));
        for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) {
            if (ids[i] != 0xFFFFFFFFu || hdr->rowcache_ids_hdr[i] != 0xFFFFFFFFu) {
                *arc_out = 4100u + i; return SC3_STAGE_KV;
            }
        }
    } else {
        const uint32_t *ids = (const uint32_t *)(SC3_S_PTR(c, hdr->rowcache_ids_off));
        uint32_t prefix = 0;
        int seen_sentinel = 0;
        for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) {
            uint32_t hv = hdr->rowcache_ids_hdr[i];
            if (hv == 0xFFFFFFFFu) {
                seen_sentinel = 1;
            } else if (seen_sentinel) {
                *arc_out = 4200u + i; return SC3_STAGE_KV;
            } else if (hv >= SC3_VOCAB) {
                *arc_out = 4300u + i; return SC3_STAGE_KV;
            } else {
                prefix++;
            }
            if (ids[i] != hv) { *arc_out = 4100u + i; return SC3_STAGE_KV; }
        }
        if (prefix == 0) { *arc_out = 4001; return SC3_STAGE_KV; }
        {
            const uint8_t *zp = SC3_S_PTR(c, hdr->zero_off);
            for (uint32_t i = 0; i < 8192u; i++)
                if (zp[i] != 0) { *arc_out = 4400; return SC3_STAGE_KV; }
            const uint8_t *rp = SC3_S_PTR(c, hdr->raw_act_f32_off);
            for (uint32_t i = 0; i < 24576u; i++)
                if (rp[i] != 0) { *arc_out = 4500; return SC3_STAGE_KV; }
        }
    }
    return 0;
}

#ifdef SC3_QWEN4_MOE
#ifndef SC3_QWEN4_MOE_POOL
/* ================= Q2-1 MoE slice GEMV + FFN block =================
 * Slice helper: sess_gemv-shaped (act-prep -> staged DMA -> sequential
 * strips -> cleans) but addressing a slice of a whole-tensor desc via
 * an explicit blob_extra offset (tensor-major). Standalone
 * semantics always: 702 router uses cls5 f32 prep; 647 returns W@qa
 * (caller rescales by asc); 670 post-epilogue rescales internally.
 * Returns 0 or a negative internal code (sess_gemv numbering). */
static int sess_gemv_slice(struct sc3_ctx *c, const struct sc3_desc *d0,
                           uint64_t blob_extra, const float *act_f32,
                           float *out, uint32_t *asc_bits_out) {
    const struct sc3_header *hdr = c->hdr;
    struct sc3_desc dl = *d0;
    const uint32_t mode = dl.mode, R = dl.R, K = dl.K;
    const uint32_t nth = c->nth;
    const uint64_t rows_per = R / nth;
    const uint64_t ntiles = (rows_per + 31ull) / 32ull;
    const uint64_t tb = gemv_kernels_tiled_tile_bytes(mode);
    const uint64_t extent = (uint64_t)nth * ntiles * (K / 32ull) * tb;
    if (mode != 647u && mode != 670u && mode != 702u) return -51;
    if (K == 0 || (K % 256u) != 0 || (R % nth) != 0) return -51;
    if ((uint64_t)d0->blob_off + blob_extra > 0xFFFFFFFFull) return -77;
    dl.blob_off = (uint32_t)((uint64_t)d0->blob_off + blob_extra);
    const struct sc3_desc *d = &dl;
    if (d->arena_id >= SC3_N_W(c) || (uint64_t)d->blob_off > c->arena_size[d->arena_id] || extent > c->arena_size[d->arena_id] - (uint64_t)d->blob_off) return -77;
    const uint8_t *Sva = c->s_base;
    if (!SC3_S_OK(c, Sva, act_f32)) return -77;
    {
        uint64_t in_off = SC3_S_OFF(c, Sva, act_f32);
        if ((in_off & 127ull) != 0 || in_off > c->s_size || (uint64_t)K * 4ull > c->s_size - in_off) return -77;
    }
    if (!SC3_S_OK(c, Sva, out)) return -77;
    {
        uint64_t out_off = SC3_S_OFF(c, Sva, out);
        if (out_off > c->s_size || (uint64_t)R * 4ull > c->s_size - out_off) return -77;
    }
    const uint64_t nb = K / 256ull;
    const uint64_t ppb = gemv_kernels_ppb_for(mode);
    const uint64_t wb = gemv_kernels_wbuf_bytes_for(mode, nb, (uint32_t)rows_per, ppb, 0, 0);
    const uint64_t sb = gemv_kernels_sbuf_bytes_for(mode, nb, (uint32_t)rows_per, ppb, 0, 0);
    const uint64_t act_off_v = sc3_align128((uint64_t)nth * (wb + sb));
    const uint64_t act_bytes_v = gemv_kernels_tiled_act_bytes(mode, K);
    const uint64_t scr_base = sc3_align128(act_off_v + act_bytes_v);
    const uint64_t scr_bytes = sc3_align128(1024ull + 4ull * rows_per);
    const uint64_t need = scr_base + (uint64_t)nth * scr_bytes + 4096ull;
    if (need > (uint64_t)c->vtcm_size) return -42;
    const uint32_t cls = (mode == 702u) ? 5u : sc3_cls_of(mode);
    const uint64_t in_off = SC3_S_OFF(c, Sva, act_f32);
    const uint64_t stage_off = hdr->raw_act_off;
#ifdef SC3_ACTB_B
    const uint64_t prep_out_bytes = gemv_kernels_tiled_act_bytes(mode, K);
#else
    const uint64_t prep_out_bytes = (K / 32ull) * (cls == 0 ? 1152ull : 1024ull);
#endif
    const uint64_t stage_extent = sc3_align128(prep_out_bytes) + 8ull;
    if (stage_off > c->s_size || stage_extent > c->s_size - stage_off) return -77;
    float ascf = 0.0f;
    {
        uint64_t o0 = 0, o1 = 0, o2 = 0;
        int32_t prc;
#ifdef SC3_ACTB_B
        if (cls >= 6u) {
            prc = w2_actprep_b(SC3_S_AP_BASE(c, stage_off), SC3_S_AP_SIZE(c, stage_off),
                               (uint64_t)cls | (1ull << 8), K,
                               (in_off - SC3_S_FD_OFF(c, stage_off)) | ((stage_off - SC3_S_FD_OFF(c, stage_off)) << 32), &o0, &o1, &o2);
            if (prc != 6 || (uint32_t)o2 != 0) return -38;
        } else {
            prc = w2_actprep_mode732(SC3_S_AP_BASE(c, stage_off), SC3_S_AP_SIZE(c, stage_off),
                                     (uint64_t)cls | (1ull << 8), K,
                                     (in_off - SC3_S_FD_OFF(c, stage_off)) | ((stage_off - SC3_S_FD_OFF(c, stage_off)) << 32), &o0, &o1, &o2);
            if (prc != 6) return -38;
        }
#else
        prc = w2_actprep_mode732(SC3_S_AP_BASE(c, stage_off), SC3_S_AP_SIZE(c, stage_off),
                                 (uint64_t)cls | (1ull << 8), K,
                                 (in_off - SC3_S_FD_OFF(c, stage_off)) | ((stage_off - SC3_S_FD_OFF(c, stage_off)) << 32), &o0, &o1, &o2);
        if (prc != 6) return -38;
#endif
        { uint32_t b = (uint32_t)o2; memcpy(&ascf, &b, 4); }
        *asc_bits_out = (uint32_t)o2;
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(SC3_S_AT(Sva, c, stage_off)),
                             (qurt_size_t)stage_extent,
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#ifdef SC3_P3_OPT
        dma_ring *r0 = c->ring;
#else
        dma_ring *r0 = gg_ring_init(c->ringmem, 256);
#endif
        if (!gg_push(r0, (dma_addr_t)(uintptr_t)(c->vtcm_base + act_off_v),
                     (dma_addr_t)(uintptr_t)(SC3_S_AT(Sva, c, stage_off)), (size_t)act_bytes_v)
            || gg_pop_timeout(r0, 20000000ull) < 0) return -41;
    }
#ifdef SC3_P3_OPT
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, (qurt_size_t)((uint64_t)R * 4ull),
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
    int tbad = 0, dma_fail = 0;
    {
#ifdef SC3_P3_OPT
        dma_ring *r = c->ring;
#else
        dma_ring *r = gg_ring_init(c->ringmem, 256);
#endif
        struct gemv_params w;
        memset(&w, 0, sizeof(w));
        w.vtcm = c->vtcm_base; SC3_W_DDR_ASSIGN(w, c, d);
        w.R = R; w.K = K; w.mode = mode; w.nth = nth; w.reps = 1; w.cfg = 0;
        (void)qurt_hvx_lock(QURT_HVX_MODE_128B);
        for (uint32_t t = 0; t < nth; t++) {
#ifdef SC3_P3_W4_DEPTH4
            uint8_t *myW = c->vtcm_base;
            uint8_t *scr = c->vtcm_base + scr_base;
#else
            uint8_t *myW = c->vtcm_base + (uint64_t)t * wb;
            uint8_t *scr = c->vtcm_base + scr_base + (uint64_t)t * scr_bytes;
#endif
            uint8_t *vtmp = scr + 256;
            float *oV = (float *)(scr + 1024);
            w.rows0 = (uint32_t)((uint64_t)t * rows_per);
            w.rows1 = (uint32_t)(((uint64_t)t + 1ull) * rows_per);
            w.tidx = t; w.bad = 0;
            int tbv = gemv_kernels_run_tiled(&w, r, myW, c->vtcm_base + act_off_v, oV, vtmp,
                                             (uint32_t)rows_per);
            if (tbv != 0 || w.bad) { tbad = tbv ? tbv : (int)w.bad; break; }
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(out + (uint64_t)t * rows_per),
                         (dma_addr_t)(uintptr_t)oV, (size_t)(rows_per * 4ull))
                || gg_pop_timeout(r, 20000000ull) < 0) { dma_fail = 1; break; }
        }
        (void)qurt_hvx_unlock();
    }
    if (tbad) return -40;
    if (dma_fail) return -41;
#ifdef SC3_P3_OPT
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, (qurt_size_t)((uint64_t)R * 4ull),
                         QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
#endif
    if (mode == 670u) {
        for (uint32_t i = 0; i < R; i++) out[i] = ascf * out[i];
    }
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)out, (qurt_size_t)((uint64_t)R * 4ull),
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(SC3_S_AT(Sva, c, stage_off)),
                         (qurt_size_t)stage_extent,
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    return 0;
}

static float sc3_moe_ascf_of(uint32_t asc_bits) {
    float f; memcpy(&f, &asc_bits, 4); return f;
}

/* Q2-1 decode FFN block for one layer. Buffers are
 * S-region (zero incremental VTCM): x/gate/up/hid in the raw_act_f32
 * region; logits/ids/weights in the logits region; down/probs share
 * the raw_resid region sequentially; moe_out at raw_out_off. */
static int sc3_moe_block(struct sc3_ctx *c, uint32_t layer, uint32_t *gemv_count_out) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_moe_layer *tab =
        (const struct sc3_moe_layer *)(c->arena_base[0] + hdr->moe_tab_off);
    const struct sc3_moe_layer *ml = &tab[layer];
    float *x = (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
    float *gate_buf = x + 2048;
    float *up_buf = x + 2560;
    float *hid_buf = x + 3072;
    float *logits = (float *)(SC3_S_PTR(c, hdr->logits_off));
    uint32_t *ids = (uint32_t *)((uint8_t *)logits + 2048);
    float *weights = (float *)((uint8_t *)logits + 4096);
    float *probs = (float *)(SC3_S_PTR(c, hdr->raw_resid_off));
    float *moe_out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
    float *down_buf = probs; /* reused after routing completes */
    uint32_t ascb = 0;
    int rc;
    *gemv_count_out = 0;
    { /* Q2-1 rev1 router+route latency: qtimer bracket over router GEMV +
       * scalar route only. Ticks stored as u64 at logits_off+8192 (S word
       * disjoint from logits[0..1024B), ids@+2048 (32B), weights@+4096 (32B);
       * triple-agreement: impl.c here, sc3_session_main.c MOE_PKT dump,
       * launcher moeblock-measure gate). */
      uint64_t rt0 = HAP_perf_get_qtimer_count();
      rc = sess_gemv_slice(c, &hdr->desc[ml->router_desc], 0, x, logits, &ascb);
      if (rc == 0) rc = sc3_moe_route_row(logits, ml->n_experts, ml->topk, ids, weights, probs);
      *(uint64_t *)((uint8_t *)logits + 8192u) = HAP_perf_get_qtimer_count() - rt0 + 1;
      if (rc) return rc;
    }
    *gemv_count_out += 1;
    for (uint32_t i = 0; i < 2048u; i++) moe_out[i] = 0.0f;
    for (uint32_t s = 0; s < ml->topk; s++) {
        uint32_t e = ids[s];
        float wgt = weights[s];
        rc = sess_gemv_slice(c, &hdr->desc[ml->gate_desc], (uint64_t)e * ml->stride_gate, x, gate_buf, &ascb);
        if (rc) return rc;
        { float a = sc3_moe_ascf_of(ascb); for (uint32_t i = 0; i < 512u; i++) gate_buf[i] *= a; }
        rc = sess_gemv_slice(c, &hdr->desc[ml->up_desc], (uint64_t)e * ml->stride_up, x, up_buf, &ascb);
        if (rc) return rc;
        { float a = sc3_moe_ascf_of(ascb); for (uint32_t i = 0; i < 512u; i++) up_buf[i] *= a; }
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)gate_buf, 2048u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)up_buf, 2048u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0) {
            elem_swiglu(gate_buf, up_buf, hid_buf, 512u);
            (void)qurt_hvx_unlock();
        } else {
            rc = -53; return rc;
        }
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)hid_buf, 2048u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        rc = sess_gemv_slice(c, &hdr->desc[ml->down_desc], (uint64_t)e * ml->stride_down, hid_buf, down_buf, &ascb);
        if (rc) return rc;
        { float a = sc3_moe_ascf_of(ascb); for (uint32_t i = 0; i < 2048u; i++) moe_out[i] += wgt * (down_buf[i] * a); }
        *gemv_count_out += 3;
    }
    rc = sess_gemv_slice(c, &hdr->desc[ml->shexp_gate_desc], 0, x, gate_buf, &ascb);
    if (rc) return rc;
    rc = sess_gemv_slice(c, &hdr->desc[ml->shexp_up_desc], 0, x, up_buf, &ascb);
    if (rc) return rc;
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)gate_buf, 2048u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)up_buf, 2048u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0) {
        elem_swiglu(gate_buf, up_buf, hid_buf, 512u);
        (void)qurt_hvx_unlock();
    } else {
        return -53;
    }
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)hid_buf, 2048u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    rc = sess_gemv_slice(c, &hdr->desc[ml->shexp_down_desc], 0, hid_buf, down_buf, &ascb);
    if (rc) return rc;
    *gemv_count_out += 3;
    {
        const float *vec = (const float *)(c->arena_base[0] + ml->shexp_gate_vec_off);
        float dot = 0.0f;
        for (uint32_t i = 0; i < 2048u; i++) dot += vec[i] * x[i];
        float g = elem_sigmoid_f32(dot);
        for (uint32_t i = 0; i < 2048u; i++) moe_out[i] += g * down_buf[i];
    }
    return 0;
}
#else /* SC3_QWEN4_MOE_POOL */
static void sc3_moe_pool_wake(struct sc3_ctx *c) {
    atomic_store_explicit(&c->pool_active, 1u, memory_order_release);
    for (uint32_t wi = 0; wi < SC3_P3_NWORKERS; wi++) qurt_sem_up(&c->pool_go[wi]);
}
static void sc3_moe_pool_start(struct sc3_ctx *c, uint32_t phase) {
    c->moep_job.phase = phase;
    atomic_store_explicit(&c->moep_job.next, 0u, memory_order_relaxed);
    c->p3_job.job_kind = 25u;
    atomic_store_explicit(&c->pool_done, 0, memory_order_release);
    atomic_store_explicit(&c->pool_bad, 0, memory_order_release);
    (void)atomic_fetch_add_explicit(&c->pool_gen, 1, memory_order_acq_rel);
}
#ifdef SC3_MOE_ANY
static void sc3_moe_any_start(struct sc3_ctx *c, uint32_t phase) {
    c->moea.phase = phase;
    atomic_store_explicit(&c->moea.next, 0u, memory_order_relaxed);
    sc3_moe_pool_start(c, phase);
}
#endif
/* Caller's own share, then wait for every worker (also on error, so no
 * worker is still using the job when the block returns). */
static int sc3_moe_pool_join(struct sc3_ctx *c) {
#ifdef SC3_MOE_ANY
    int rc = sc3_moe_share(c, c->ring, SC3_P3_NWORKERS);
#elif defined(SC3_QWEN4_MOE_OPT)
    int rc = c->moep_job.phase == SC3_MOEP_ALL ? sc3_moeo_run(&c->moeo, c->ring, SC3_P3_NWORKERS) : sc3_moep_worker(&c->moep_job, c->ring, SC3_P3_NWORKERS);
#else
    int rc = sc3_moep_worker(&c->moep_job, c->ring, SC3_P3_NWORKERS);
#endif
    uint64_t wt0 = HAP_perf_get_qtimer_count();
    while (SC3_POOL_WAITING(c))
        if (HAP_perf_get_qtimer_count() - wt0 > 384000000ull) return -38;
    int bad = atomic_load_explicit(&c->pool_bad, memory_order_acquire);
    return bad ? bad : rc;
}
static int sc3_moe_slice_va(struct sc3_ctx *c, const struct sc3_desc *d0, uint64_t extra, uint64_t *va) {
    struct sc3_desc d = *d0;
    const uint64_t off = (uint64_t)d0->blob_off + extra;
    const uint64_t extent = (uint64_t)(d.R / 32u) * (d.K / 32u) * sc3_tile_bytes(d.mode);
    if (off > 0xFFFFFFFFull || d.arena_id >= c->n_w_arenas || off > c->arena_size[d.arena_id] ||
        extent > c->arena_size[d.arena_id] - off) return -77;
    d.blob_off = (uint32_t)off;
    *va = SC3_W_PTR64(c, &d);
    return 0;
}
#ifdef SC3_QWEN4_MOE_OPT
struct sc3_moeo_route { struct sc3_ctx *c; const struct sc3_moe_layer *ml; uint64_t t0; };
/* The one-phase block's route, on the caller's thread: the same ids, weights, addresses and router ticks as below. */
static int sc3_moeo_route_cb(void *p) {
    const struct sc3_moeo_route *a = p;
    struct sc3_ctx *c = a->c;
    struct sc3_moep_job *j = &c->moep_job;
    uint32_t *ids = (uint32_t *)((uint8_t *)j->logits + 2048);
    float *weights = (float *)((uint8_t *)j->logits + 4096);
#ifdef SC3_QWEN4_MOE_LEAN
    int rc = sc3_moeo_pick(j->logits, ids, weights);
#else
    int rc = sc3_moeo_select(c->moeo.probs, ids, weights);
#endif
    if (rc) return rc;
    for (uint32_t s = 0; s < SC3_MOEP_TOPK; s++) {
        const uint64_t e = ids[s];
        j->wgt[s] = weights[s];
        if ((rc = sc3_moe_slice_va(c, &c->hdr->desc[a->ml->gate_desc], e * a->ml->stride_gate, &j->gate[s])) != 0 ||
            (rc = sc3_moe_slice_va(c, &c->hdr->desc[a->ml->up_desc], e * a->ml->stride_up, &j->up[s])) != 0 ||
            (rc = sc3_moe_slice_va(c, &c->hdr->desc[a->ml->down_desc], e * a->ml->stride_down, &j->down[s])) != 0) return rc;
    }
    *(uint64_t *)((uint8_t *)j->logits + 8192u) = HAP_perf_get_qtimer_count() - a->t0 + 1;
    return 0;
}
#endif
static int sc3_moe_block_phases(struct sc3_ctx *c, const struct sc3_moe_layer *ml) {
    const struct sc3_header *hdr = c->hdr;
    struct sc3_moep_job *j = &c->moep_job;
    uint32_t *ids = (uint32_t *)((uint8_t *)j->logits + 2048);
    float *weights = (float *)((uint8_t *)j->logits + 4096);
    /* Router ticks (u64 at logits_off+8192) keep their meaning: router
     * act-prep + router GEMV + route. The x int8 prep is inside too. */
    const uint64_t rt0 = HAP_perf_get_qtimer_count();
#ifdef SC3_QWEN4_MOE_OPT
    if (ml->n_experts == 256u && ml->topk == SC3_MOEP_TOPK && sc3_moeo_ok(j, c->vtcm_size)) {
        struct sc3_moeo_route a = { .c = c, .ml = ml, .t0 = rt0 };
        c->moeo.j = j; c->moeo.probs = j->down_out; c->moeo.route = sc3_moeo_route_cb; c->moeo.ctx = &a;
        sc3_moeo_reset(&c->moeo);
#ifdef SC3_QWEN4_AHEAD
        j->router_at = c->ahead.have == SC3_AHEAD_EXPERTS ? c->vtcm_base + SC3_AHEAD_RT_AT : NULL; j->router_t = SC3_AHEAD_RT_T;
        c->moeo.then = c->ahead.want != SC3_AHEAD_NONE ? sc3_ahead_queue : NULL; c->moeo.then_arg = c;
        c->ahead.first = c->ahead.want == SC3_AHEAD_MIX && sc3_moeo_stream_ok(j, c->vtcm_size); if (c->ahead.first) sc3_ahead_all(c);
        c->moeo.first = c->ahead.first ? sc3_ahead_first : NULL; c->moeo.more = c->ahead.first ? sc3_ahead_more : NULL;
#endif
        sc3_moe_pool_start(c, SC3_MOEP_ALL);
        int arc = sc3_moe_pool_join(c);
#ifdef SC3_QWEN4_AHEAD
        j->router_at = NULL; c->moeo.then = NULL; c->moeo.more = NULL; c->moeo.first = NULL;
#endif
        SC3_PF_MARK(SC3_PF_EXPERT_GU); /* the whole block */
#ifdef SC3_QK_PROF
        sc3_pf_steps(c, SC3_PF_MOEO, sc3_moeo_pf);
#endif
        return arc;
    }
#endif
    int rc = sc3_moep_begin(j);
    if (rc) return rc;
    sc3_moe_pool_start(c, SC3_MOEP_ROUTER);
    if ((rc = sc3_moe_pool_join(c)) != 0) return rc;
    SC3_PF_MARK(SC3_PF_ROUTER);
    /* The shared expert does not depend on the route: workers run it while
     * this thread does the scalar route, then helps finish. */
    sc3_moe_pool_start(c, SC3_MOEP_SHARED_GU);
    int route_rc = sc3_moe_route_row(j->logits, ml->n_experts, ml->topk, ids, weights, j->down_out);
    *(uint64_t *)((uint8_t *)j->logits + 8192u) = HAP_perf_get_qtimer_count() - rt0 + 1;
    rc = sc3_moe_pool_join(c);
    if (route_rc) return route_rc;
    if (rc) return rc;
    SC3_PF_MARK(SC3_PF_SHARED);
    for (uint32_t s = 0; s < SC3_MOEP_TOPK; s++) {
        const uint64_t e = ids[s];
        if (e >= ml->n_experts) return -77;
        j->wgt[s] = weights[s];
        if ((rc = sc3_moe_slice_va(c, &hdr->desc[ml->gate_desc], e * ml->stride_gate, &j->gate[s])) != 0 ||
            (rc = sc3_moe_slice_va(c, &hdr->desc[ml->up_desc], e * ml->stride_up, &j->up[s])) != 0 ||
            (rc = sc3_moe_slice_va(c, &hdr->desc[ml->down_desc], e * ml->stride_down, &j->down[s])) != 0) return rc;
    }
    j->g = elem_sigmoid_f32(j->dot);
    for (uint32_t ph = SC3_MOEP_EXPERT_GU; ph <= SC3_MOEP_DOWN; ph++) {
        sc3_moe_pool_start(c, ph);
        if ((rc = sc3_moe_pool_join(c)) != 0) return rc;
        SC3_PF_MARK(ph == SC3_MOEP_EXPERT_GU ? SC3_PF_EXPERT_GU : ph == SC3_MOEP_SWIGLU ? SC3_PF_SWIGLU : SC3_PF_DOWN);
    }
    return 0;
}
#ifdef SC3_MOE_ANY
/* The sizes of a layer whose table entry has layout_tag 2: from its matrices. A layer without a shared expert has no
 * descriptors for it (SC3_MOE_NONE), and a shared expert without a gate vector has no offset. */
static struct sc3_moea_size sc3_moea_size_of(const struct sc3_header *hdr, const struct sc3_moe_layer *ml) {
    const uint32_t di[7] = { ml->router_desc, ml->gate_desc, ml->up_desc, ml->down_desc, ml->shexp_gate_desc, ml->shexp_up_desc, ml->shexp_down_desc };
    const int sh = ml->shexp_gate_desc != SC3_MOE_NONE;
    struct sc3_moea_size z = { .n_experts = ml->n_experts, .topk = ml->topk, .D = hdr->desc[ml->router_desc].K,
                               .FF = hdr->desc[ml->gate_desc].R, .SH = sh ? hdr->desc[ml->shexp_gate_desc].R : 0u };
    for (uint32_t k = 0; k < (sh ? 7u : 4u); k++) z.mode[k] = hdr->desc[di[k]].mode;
    return z;
}
static int sc3_moe_block_any(struct sc3_ctx *c, const struct sc3_moe_layer *ml, uint32_t *gemv_count_out) {
    const struct sc3_header *hdr = c->hdr;
    struct sc3_moea *j = &c->moea;
    int rc;
    const uint64_t rt0 = HAP_perf_get_qtimer_count();
    j->z = sc3_moea_size_of(hdr, ml);
    if (sc3_moea_plan(&j->z, c->vtcm_size, &j->m) != SC3_MOEA_OK) return -42; /* session init planned the same layer */
    j->vtcm = c->vtcm_base;
    j->x = (const float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
    j->logits = (float *)(SC3_S_PTR(c, hdr->logits_off));
    j->out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
    j->gate_vec = j->z.SH && ml->shexp_gate_vec_off != SC3_MOE_NONE ? (const float *)(c->arena_base[ml->shexp_gate_arena] + ml->shexp_gate_vec_off) : NULL;
    float *probs = (float *)(SC3_S_PTR(c, hdr->raw_resid_off));
    if ((((uintptr_t)j->x | (uintptr_t)j->logits | (uintptr_t)j->out) & 127u) != 0) return -77;
    uint32_t *ids = (uint32_t *)((uint8_t *)j->logits + 2048);
    float *weights = (float *)((uint8_t *)j->logits + 4096);
    if ((rc = sc3_moe_slice_va(c, &hdr->desc[ml->router_desc], 0, &j->router)) != 0) return rc;
    if (j->z.SH && ((rc = sc3_moe_slice_va(c, &hdr->desc[ml->shexp_gate_desc], 0, &j->sh_gate)) != 0 ||
                    (rc = sc3_moe_slice_va(c, &hdr->desc[ml->shexp_up_desc], 0, &j->sh_up)) != 0 ||
                    (rc = sc3_moe_slice_va(c, &hdr->desc[ml->shexp_down_desc], 0, &j->sh_down)) != 0)) return rc;
#define SC3_MOEA_PHASE(p) (sc3_moe_any_start(c, p), sc3_moe_pool_join(c))
    if ((rc = SC3_MOEA_PHASE(SC3_MOEA_PH_ROUTER0)) != 0) { (void)SC3_MOEA_PHASE(SC3_MOEA_PH_CANCEL); return rc; }
    if ((rc = SC3_MOEA_PHASE(SC3_MOEA_PH_ROUTER)) != 0) return rc;
    sc3_moe_any_start(c, SC3_MOEA_PH_STAGE);
    const int route_rc = sc3_moe_route_row(j->logits, j->z.n_experts, j->z.topk, ids, weights, probs);
    *(uint64_t *)((uint8_t *)j->logits + 8192u) = HAP_perf_get_qtimer_count() - rt0 + 1;
    rc = sc3_moe_pool_join(c);
    if (route_rc) return route_rc;
    if (rc) return rc;
    for (uint32_t s = 0; s < j->z.topk; s++) {
        const uint64_t e = ids[s];
        if (e >= j->z.n_experts) return -77;
        j->wgt[s] = weights[s];
        if ((rc = sc3_moe_slice_va(c, &hdr->desc[ml->gate_desc], e * ml->stride_gate, &j->gate[s])) != 0 ||
            (rc = sc3_moe_slice_va(c, &hdr->desc[ml->up_desc], e * ml->stride_up, &j->up[s])) != 0 ||
            (rc = sc3_moe_slice_va(c, &hdr->desc[ml->down_desc], e * ml->stride_down, &j->down[s])) != 0) return rc;
    }
    if ((rc = SC3_MOEA_PHASE(SC3_MOEA_PH_GU)) != 0 || (rc = SC3_MOEA_PHASE(SC3_MOEA_PH_SWIGLU)) != 0) return rc;
    j->g = j->gate_vec ? elem_sigmoid_f32(j->dot) : 1.0f;
    if ((rc = SC3_MOEA_PHASE(SC3_MOEA_PH_DOWN)) != 0) return rc;
#undef SC3_MOEA_PHASE
    SC3_PF_MARK(SC3_PF_EXPERT_GU); /* the whole block */
    *gemv_count_out = 1u + 3u * j->z.topk + (j->z.SH ? 3u : 0u);
    return 0;
}
#endif
/* Threaded decode FFN block: same buffers and results as the scalar-
 * dispatch block above. The packet handler's full flush publishes them. */
static int sc3_moe_block(struct sc3_ctx *c, uint32_t layer, uint32_t *gemv_count_out) {
    const struct sc3_header *hdr = c->hdr;
    const struct sc3_moe_layer *ml = (const struct sc3_moe_layer *)(c->arena_base[0] + hdr->moe_tab_off) + layer;
    struct sc3_moep_job *j = &c->moep_job;
    float *x = (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
    int rc;
    *gemv_count_out = 0;
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_MOEP_NTH || SC3_P3_NWORKERS + 1u != SC3_MOEP_NTH) return -38;
#ifdef SC3_MOE_ANY
    if (ml->layout_tag == 2u) {
        const int awake = atomic_load_explicit(&c->pool_active, memory_order_acquire) != 0u;
        if (!awake) sc3_moe_pool_wake(c);
        if (sc3_main_hvx_enter(c) == 0) { rc = sc3_moe_block_any(c, ml, gemv_count_out); sc3_main_hvx_exit(c); } else rc = -53;
        if (!awake) atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
        c->last_act_mode = 0u;
        return rc;
    }
#endif
    if (SC3_MOEP_VTCM_BYTES > c->vtcm_size) return -42;
    j->vtcm = c->vtcm_base;
    j->x = x; j->gate_out = x + 2048; j->up_out = x + 2560; j->hid_out = x + 3072;
    j->logits = (float *)(SC3_S_PTR(c, hdr->logits_off));
    j->down_out = (float *)(SC3_S_PTR(c, hdr->raw_resid_off)); /* route scratch first */
    j->moe_out = (float *)(SC3_S_PTR(c, hdr->raw_out_off));
#ifdef SC3_QWEN4_QUASAR
    j->gate_vec = (const float *)(c->arena_base[ml->shexp_gate_arena] + ml->shexp_gate_vec_off);
    {
        const uint32_t di[7] = { ml->router_desc, ml->gate_desc, ml->up_desc, ml->down_desc, ml->shexp_gate_desc, ml->shexp_up_desc, ml->shexp_down_desc };
        for (uint32_t k = 0; k < 7u; k++) j->mode[k] = hdr->desc[di[k]].mode;
        j->q = SC3_QK_MODE(j->mode[SC3_MOEQ_GATE]); /* session init allows all seven roles in one family only */
        if (j->q && SC3_MOEQ_VTCM_BYTES > c->vtcm_size) return -42;
    }
#else
    j->gate_vec = (const float *)(c->arena_base[0] + ml->shexp_gate_vec_off);
#endif
    if ((((uintptr_t)j->x | (uintptr_t)j->logits | (uintptr_t)j->down_out | (uintptr_t)j->moe_out) & 127u) != 0) return -77;
    if ((rc = sc3_moe_slice_va(c, &hdr->desc[ml->router_desc], 0, &j->router)) != 0 ||
        (rc = sc3_moe_slice_va(c, &hdr->desc[ml->shexp_gate_desc], 0, &j->sh_gate)) != 0 ||
        (rc = sc3_moe_slice_va(c, &hdr->desc[ml->shexp_up_desc], 0, &j->sh_up)) != 0 ||
        (rc = sc3_moe_slice_va(c, &hdr->desc[ml->shexp_down_desc], 0, &j->sh_down)) != 0) return rc;
    const int was_awake = atomic_load_explicit(&c->pool_active, memory_order_acquire) != 0u;
    if (!was_awake) sc3_moe_pool_wake(c);
    if (sc3_main_hvx_enter(c) == 0) {
        rc = sc3_moe_block_phases(c, ml);
        sc3_main_hvx_exit(c);
    } else rc = -53;
    if (!was_awake) atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
    c->last_act_mode = 0u; /* the block overwrote any staged act in VTCM */
    if (rc == 0) *gemv_count_out = 28u; /* router + 8x3 + shared 3 */
    return rc;
}
#ifdef SC3_MOE_ANY
/* Is descriptor i the router of a layer with layout_tag 2? Asked before the MoE table itself is checked. */
static int sc3_moe_any_router(const struct sc3_ctx *c, uint32_t i) {
    const struct sc3_header *hdr = c->hdr;
    if (!(hdr->ma_flags & SC3_MA_FLAG_MOE) || hdr->moe_n_layers > SC3_MOE_MAX_LAYERS || (hdr->moe_tab_off & 127u) ||
        (uint64_t)hdr->moe_tab_off + (uint64_t)hdr->moe_n_layers * sizeof(struct sc3_moe_layer) > 131072u) return 0;
    const struct sc3_moe_layer *t = (const struct sc3_moe_layer *)(c->w_base + hdr->moe_tab_off);
    for (uint32_t l = 0; l < hdr->moe_n_layers; l++) if (t[l].layout_tag == 2u && t[l].router_desc == i) return 1;
    return 0;
}
/* A layer whose sizes come from its matrices, d0 its first descriptor. 0, or 6400 + 16 * layer + the reason: 1..8 are
 * SC3_MOEA_E_* (sizes, formats, memory), 9 order, 10 shapes, 11 arena, 12 stride, 13 extent, 14 gate vector, 15 scale. */
static uint32_t sc3_moe_any_check(const struct sc3_ctx *c, const struct sc3_moe_layer *ml, uint32_t d0, uint32_t n_w, uint32_t L) {
    const struct sc3_header *hdr = c->hdr;
    const uint32_t E = 6400u + 16u * L;
    const uint32_t di[7] = { ml->router_desc, ml->gate_desc, ml->up_desc, ml->down_desc, ml->shexp_gate_desc, ml->shexp_up_desc, ml->shexp_down_desc };
    const int sh = ml->shexp_gate_desc != SC3_MOE_NONE;
    if (!sh && (ml->shexp_up_desc != SC3_MOE_NONE || ml->shexp_down_desc != SC3_MOE_NONE || ml->shexp_gate_vec_off != SC3_MOE_NONE)) return E + 9u;
    for (uint32_t r = 0; r < (sh ? 7u : 4u); r++) if (di[r] != d0 + r) return E + 9u; /* the caller counted n_desc */
    const struct sc3_moea_size z = sc3_moea_size_of(hdr, ml);
    struct sc3_moea_map m;
    const int why = sc3_moea_plan(&z, SC3_MOEA_VTCM, &m); /* the block plans again with the memory it got */
    if (why) return E + (uint32_t)why;
    if (ml->w_scale_bits != 0u && ml->w_scale_bits != 0x3F800000u) return E + 15u;
    for (uint32_t r = 0; r < (sh ? 7u : 4u); r++) {
        const struct sc3_desc *d = &hdr->desc[di[r]];
        const uint32_t ff = r > 3u ? z.SH : z.FF, is_down = r == 3u || r == 6u;
        if (d->R != (r == 0u ? z.n_experts : is_down ? z.D : ff) || d->K != (is_down ? ff : z.D)) return E + 10u;
        if (d->arena_id >= n_w || (c->arena_kind[d->arena_id] != SC3_ARENA_KIND_W_NORMAL &&
            !((hdr->ma_flags & SC3_MA_FLAG_EXTVA) && c->arena_kind[d->arena_id] == SC3_ARENA_KIND_W_EXT))) return E + 11u;
        if (r == 0u || r > 3u) continue;
        const uint64_t one = (uint64_t)(d->R / 32u) * (d->K / 32u) * sc3_tile_bytes(d->mode);
        if ((r == 1u ? ml->stride_gate : r == 2u ? ml->stride_up : ml->stride_down) != one) return E + 12u;
        if ((uint64_t)d->blob_off + (uint64_t)z.n_experts * one > c->arena_size[d->arena_id]) return E + 13u;
    }
    if (sh && ml->shexp_gate_vec_off != SC3_MOE_NONE &&
        (ml->shexp_gate_arena >= n_w || c->arena_kind[ml->shexp_gate_arena] != SC3_ARENA_KIND_W_NORMAL || (ml->shexp_gate_vec_off & 127u) ||
         (ml->shexp_gate_arena == 0u && ml->shexp_gate_vec_off < 131072u) ||
         (uint64_t)ml->shexp_gate_vec_off + z.D * 4ull > c->arena_size[ml->shexp_gate_arena])) return E + 14u;
    return 0;
}
#endif
#endif /* SC3_QWEN4_MOE_POOL */
#ifdef SC3_QWEN4_MOE_TOKENLOOP
/* Q2-3 prefill token-loop (token-loop, not HMX): replays sc3_moe_block verbatim per token t in [pos0, pos0+M) using S-region kv_k_off staging
 * (zero incremental VTCM, zero new arena kinds). */
#ifdef SC3_TWO_TOK
#include "sc3_moe_tokens.inc"
#ifdef SC3_PP_BATCH
/* The steps of batches take the matrix unit through these two. Thread 7, which runs the request, too, is the only one that does. With SC3_FEW_UNIT_ONCE the first step that needs the unit keeps it: later
 * steps find it held, and sc3_unit_end gives it back, on every way out of the request. Nobody else in this process wants it meanwhile, and power and clocks do not depend on it (set once at the start). */
#ifdef SC3_PP_PROF
#define SC3_UNIT_TAKE(c) sc3_e_lock(c, (c)->vtcm_rctx)
#define SC3_UNIT_GIVE(c) sc3_e_unlock(c, (c)->vtcm_rctx)
#else
#define SC3_E_MARK(c, k) ((void)0)
#define SC3_UNIT_TAKE(c) HAP_compute_res_hmx_lock((c)->vtcm_rctx)
#define SC3_UNIT_GIVE(c) (void)HAP_compute_res_hmx_unlock((c)->vtcm_rctx)
#endif
#ifdef SC3_PP_SMALL
static int sc3_unit_lock(struct sc3_ctx *c) { if (c->unit_held) return 0; const int rc = SC3_UNIT_TAKE(c); c->unit_takes++; if (rc == 0) c->unit_held = c->unit_keep; return rc; }
static void sc3_unit_unlock(struct sc3_ctx *c) { if (!c->unit_held) SC3_UNIT_GIVE(c); }
static void sc3_unit_end(struct sc3_ctx *c) { c->unit_keep = 0u; if (c->unit_held) { c->unit_held = 0u; SC3_UNIT_GIVE(c); } }
#else
#define sc3_unit_lock(c) SC3_UNIT_TAKE(c)
#define sc3_unit_unlock(c) SC3_UNIT_GIVE(c)
#endif
#define HAP_compute_res_hmx_lock(r) sc3_unit_lock(c)
#define HAP_compute_res_hmx_unlock(r) sc3_unit_unlock(c)
#ifdef SC3_PP_SMALL
#include "sc3_pp_tops.inc"
#endif
#include "sc3_pp_code.inc"
#if defined SC3_PP_FIVE && defined SC3_PP_SMALL
unsigned sc3_pp_vec_now = SC3_PP_VEC_MOST; /* sc3_pp_vec.h */
#endif
#include "sc3_pp_session.inc"
#include "sc3_pp_ie.inc"
#ifdef SC3_PP_SMALL
#include "sc3_pp_head.inc"
#endif
#undef HAP_compute_res_hmx_lock
#undef HAP_compute_res_hmx_unlock
#ifdef SC3_CHAIN_PAIR
#include "sc3_pp_chain.inc"
#include "sc3_dflash2_req.inc"
#include "sc3_twostage_req.inc"
#endif
#include "sc3_steps.inc"
#endif
#endif
static int sc3_moe_tokenloop(struct sc3_ctx *c, uint32_t layer, uint32_t pos0,
                             uint32_t M, uint32_t per, uint32_t *gemv_count_out) {
    const struct sc3_header *hdr = c->hdr;
    *gemv_count_out = 0;
#ifdef SC3_MOE_ANY
    if (((const struct sc3_moe_layer *)(c->arena_base[0] + hdr->moe_tab_off))[layer].layout_tag != 1u) return -77; /* its buffers have Quasar's sizes */
#endif
    if (hdr->stage_off < hdr->kv_k_off || (hdr->stage_off - hdr->kv_k_off) < SC3_MOE_TL_BYTES)
        return -47;
    const float *tl_act = (const float *)(SC3_S_PTR(c, SC3_MOE_TL_ACT_OFF(hdr)));
    float *tl_out = (float *)(SC3_S_PTR(c, SC3_MOE_TL_OUT_OFF(hdr)));
    uint32_t *tl_ids = (uint32_t *)(SC3_S_PTR(c, SC3_MOE_TL_IDS_OFF(hdr)));
    float *tl_wgt = (float *)(SC3_S_PTR(c, SC3_MOE_TL_WGT_OFF(hdr)));
    float *tl_logits = (float *)(SC3_S_PTR(c, SC3_MOE_TL_LOGITS_OFF(hdr)));
    uint64_t *tl_rticks = (uint64_t *)(SC3_S_PTR(c, SC3_MOE_TL_RTICKS_OFF(hdr)));
    uint64_t *tl_ticks = (uint64_t *)(SC3_S_PTR(c, SC3_MOE_TL_TICKS_OFF(hdr)));
    float *x_slot = (float *)(SC3_S_PTR(c, hdr->raw_act_f32_off));
    const float *moe_out_slot = (const float *)(SC3_S_PTR(c, hdr->raw_out_off));
    const uint8_t *logits_slot = (const uint8_t *)(SC3_S_PTR(c, hdr->logits_off));
#ifdef SC3_QWEN4_MOE_POOL
    sc3_moe_pool_wake(c); /* stay awake across tokens */
#endif
#ifdef SC3_TWO_TOK
    const struct sc3_moe_layer *ml2 = (const struct sc3_moe_layer *)(c->arena_base[0] + hdr->moe_tab_off) + layer;
    const int two = per == 2u && sc3_moe_pair_ok(c, ml2); /* a layer that cannot goes one token at a time */
#else
    (void)per;
#endif
    for (uint32_t m = 0; m < M; m++) {
        uint32_t t = pos0 + m;
#ifdef SC3_TWO_TOK
        if (two && m + 1u < M) {
            const int prc = sc3_moe_loop_pair(c, ml2, t);
            if (prc) { atomic_store_explicit(&c->pool_active, 0u, memory_order_release); return prc; }
            *gemv_count_out += 56u; m++;
            continue;
        }
#endif
        memcpy(x_slot, tl_act + (size_t)t * 2048u, 8192u);
#ifndef SC3_QWEN4_LEAN_CACHE /* only DSP threads read the copy */
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)x_slot, 8192u,
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
        uint32_t lg = 0;
        uint64_t tt0 = HAP_perf_get_qtimer_count();
        int rc = sc3_moe_block(c, layer, &lg);
        uint64_t tt1 = HAP_perf_get_qtimer_count();
#ifdef SC3_QWEN4_MOE_POOL
        if (rc) atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
#endif
        if (rc) return rc;
        *gemv_count_out += lg;
        memcpy(tl_out + (size_t)t * 2048u, moe_out_slot, 8192u);
        memcpy(tl_ids + (size_t)t * 8u, logits_slot + 2048u, 32u);
        memcpy(tl_wgt + (size_t)t * 8u, logits_slot + 4096u, 32u);
        memcpy(tl_logits + (size_t)t * 256u, logits_slot, 1024u);
        memcpy(&tl_rticks[t], logits_slot + 8192u, 8u);
        tl_ticks[t] = tt1 - tt0 + 1;
    }
#ifdef SC3_QWEN4_MOE_POOL
    atomic_store_explicit(&c->pool_active, 0u, memory_order_release);
#endif
    return 0;
}
#endif /* SC3_QWEN4_MOE_TOKENLOOP */
#endif /* SC3_QWEN4_MOE */
#if defined(SC3_QWEN4_MOE_TOKENLOOP) && !defined(SC3_QWEN4_MOE)
#error "SC3_QWEN4_MOE_TOKENLOOP requires SC3_QWEN4_MOE"
#endif

AEEResult engine_iface_session_init_ma(remote_handle64 handle, uint64_t queue_id,
                                    uint32_t nth,
                                    uint32_t w0_fd, uint64_t w0_size,
                                    uint32_t w1_fd, uint64_t w1_size,
                                    uint32_t w2_fd, uint64_t w2_size,
                                    uint32_t w3_fd, uint64_t w3_size,
                                    uint32_t w4_fd, uint64_t w4_size,
                                    uint32_t w5_fd, uint64_t w5_size,
                                    uint32_t w6_fd, uint64_t w6_size,
                                    uint32_t w7_fd, uint64_t w7_size,
                                    uint32_t s_fd, uint64_t s_size,
                                    int32_t *stage, uint32_t *import_rc,
                                    uint32_t *power_rc, uint32_t *vtcm_rc,
                                    uint32_t *arena_rc, uint32_t *worker_tid,
                                    uint64_t *vtcm_base, uint32_t *vtcm_size,
                                    uint64_t *w_va, uint64_t *s_va)
{
    struct sc3_handle *h = (struct sc3_handle *)handle;
    *stage = 0; *import_rc = 0; *power_rc = 0; *vtcm_rc = 0; *arena_rc = 0;
    *worker_tid = 0; *vtcm_base = 0; *vtcm_size = 0; *w_va = 0; *s_va = 0;
    if (!h) return AEE_EBADPARM;
    if (h->ctx) { *stage = SC3_STAGE_BUSY; return AEE_EITEMBUSY; }
    if (nth != SC3_NTH) { *stage = SC3_STAGE_NTH; return AEE_SUCCESS; }
    if (w0_size == 0 || w0_size >= (2ull << 30) || s_size >= (2ull << 30) ||
        (w1_size && w1_size >= (2ull << 30)) || (w2_size && w2_size >= (2ull << 30)) ||
        (w3_size && w3_size >= (2ull << 30)) || (w4_size && w4_size >= (2ull << 30)) ||
        (w5_size && w5_size >= (2ull << 30)) || (w6_size && w6_size >= (2ull << 30)) ||
        (w7_size && w7_size >= (2ull << 30))) {
        *stage = SC3_STAGE_SIZE; return AEE_SUCCESS;
    }

    struct sc3_ctx *c = (struct sc3_ctx *)calloc(1, sizeof(*c));
    if (!c) return AEE_ENOMEMORY;
    h->ctx = c;
    atomic_init(&c->killed, 0); atomic_init(&c->exited, 0); atomic_init(&c->needs_release, 0);
    atomic_init(&c->packets_seen, 0); atomic_init(&c->last_seq, 0);
    atomic_init(&c->bad_packets, 0); atomic_init(&c->guard_refusals, 0);
    atomic_init(&c->fault_packets, 0); atomic_init(&c->tokens_computed, 0);
    atomic_init(&c->transport_tokens, 0); atomic_init(&c->gemv_calls, 0);
    atomic_init(&c->gemv_bad, 0);
    atomic_init(&c->ma_complete, 0); atomic_init(&c->ma_dispatched, 0);
    c->nth = SC3_POOL_THREADS < nth ? SC3_POOL_THREADS : nth; c->w_size = w0_size; c->s_size = s_size;
    c->arena_size[0] = w0_size;
    uint32_t pw = 0;
    int32_t fail_stage = 0;
    /* init_fail frees everything acquired and clears h->ctx, leaving
     * the handle reusable behind a fresh queue (shipped shape). */
    #define SC3_INIT_FAIL(st_) do { fail_stage = (st_); goto init_fail; } while (0)
    /* MA map: arena0 first (header lives there), learn n_w from the
     * v2 tail, then map remaining slots (mode 0 each, <2GiB per FD). */
    uint64_t ma_exts[SC3_DESC_SLOTS];
    const uint32_t slot_fds[8] = { w0_fd, w1_fd, w2_fd, w3_fd, w4_fd, w5_fd, w6_fd, w7_fd };
    const uint64_t slot_sizes[8] = { w0_size, w1_size, w2_size, w3_size, w4_size, w5_size, w6_size, w7_size };
    uint32_t n_w = 0, n_s = 1, n_tot = 0;
    int ma_complete_at_init = 0;
    {
        void *va = HAP_mmap2(NULL, (size_t)w0_size,
                             HAP_PROT_READ | HAP_PROT_WRITE, 0, (int)w0_fd, 0);
        if (va == (void *)-1 || !va) { *arena_rc = 1001; SC3_INIT_FAIL(SC3_STAGE_MAP); }
        c->w_base = (uint8_t *)va;
        c->arena_base[0] = (uint8_t *)va;
        c->arena_va64[0] = (uint64_t)(uintptr_t)va;
        c->arena_kind[0] = SC3_ARENA_KIND_W_NORMAL;
        *w_va = (uint64_t)(uintptr_t)va;
    }
    {
        const struct sc3_header *pre = (const struct sc3_header *)c->w_base;
        uint32_t n_s_raw = pre->ma_n_s_arenas;
        n_s = n_s_raw ? n_s_raw : 1u;
        n_tot = pre->ma_n_arenas_total;
        if (pre->magic != SC3_MAGIC_ARENA || pre->version != SC3_VERSION_MA ||
            pre->ma_n_weight_arenas == 0 || pre->ma_n_weight_arenas > SC3_MA_MAX_W_ARENAS ||
            n_s == 0 || n_s > SC3_MA_MAX_S_ARENAS ||
            n_tot != pre->ma_n_weight_arenas + n_s ||
            pre->ma_arena_table_off < sizeof(struct sc3_header) ||
            (uint64_t)pre->ma_arena_table_off + (uint64_t)n_tot * sizeof(struct sc3_arena) > 131072u ||
            (uint64_t)pre->w_size != w0_size) {
            *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
        }
        n_w = pre->ma_n_weight_arenas;
        /* r2 fix2: header/table kind+bit3+size validation BEFORE any
         * deferred/ext map (arena0 kind right after its map above).
         * Mirrors the stage-45cont checks so a kind1/bit3 or size
         * mismatch refuses at stage45/1045 with NO W1.. map made. */
        {
            const struct sc3_arena *tabp = (const struct sc3_arena *)(c->w_base + pre->ma_arena_table_off);
            int bit3_pre = (pre->ma_flags & SC3_MA_FLAG_EXTVA) != 0;
            if (tabp[0].kind != SC3_ARENA_KIND_W_NORMAL || tabp[0].id != 0 ||
                tabp[0].size != w0_size) {
                *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
            }
            for (uint32_t ai = 1; ai < n_w; ai++) {
                int kind1_ok = 0;
#ifdef SC3_MULTI_PD_EXTVA
                kind1_ok = bit3_pre && tabp[ai].kind == SC3_ARENA_KIND_W_EXT;
#endif
                int kind_ok = tabp[ai].kind == SC3_ARENA_KIND_W_NORMAL || kind1_ok;
#if defined(SC3_QWEN4_GDN) || defined(SC3_QWEN4_FA)
                if (tabp[ai].kind == SC3_ARENA_KIND_STATE_NORMAL) kind_ok = 1;
#endif
                if (tabp[ai].id != ai || !kind_ok ||
                    tabp[ai].size == 0 || tabp[ai].size >= (2ull << 30) ||
                    (ai < SC3_MA_N_SLOTS_W && tabp[ai].size != slot_sizes[ai])) {
                    *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
                }
            }
            if (n_w <= SC3_MA_N_SLOTS_W && pre->s_size != 0 && tabp[n_w].size != s_size) {
                *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
            }
            for (uint32_t sj = 0; sj < n_s; sj++) {
                uint32_t idx = n_w + sj;
                if (tabp[idx].id != idx || tabp[idx].kind != SC3_ARENA_KIND_S_NORMAL ||
                    tabp[idx].size == 0 || tabp[idx].size >= (2ull << 30)) {
                    *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
                }
            }
        }
    }
    c->n_w_arenas = n_w; c->n_s_arenas = n_s;
    {
        /* Arm B: init maps W0..min(n_w,8) plus S0 iff
         * n_w<=8; otherwise defer-S (s_fd/s_size must be 0) and the
         * adder maps the rest in table order. Complete-at-init iff
         * every table entry is mapped here. */
        const struct sc3_arena *tab0 = (const struct sc3_arena *)(c->w_base + ((const struct sc3_header *)c->w_base)->ma_arena_table_off);
        uint32_t n_init_w = n_w < SC3_MA_N_SLOTS_W ? n_w : SC3_MA_N_SLOTS_W;
        for (uint32_t ai = 1; ai < n_init_w; ai++) {
            if (slot_fds[ai] == 0 || slot_sizes[ai] == 0) { *arena_rc = 1043; SC3_INIT_FAIL(SC3_STAGE_SIZE); }
            uint32_t sub = sc3_ma_map_entry(c, tab0, ai, slot_fds[ai], slot_sizes[ai], n_w);
            if (sub) { *arena_rc = sub; SC3_INIT_FAIL(SC3_STAGE_MAP); }
        }
        for (uint32_t ai = n_init_w; ai < SC3_MA_N_SLOTS_W; ai++) {
            if (slot_fds[ai] != 0 || slot_sizes[ai] != 0) { *arena_rc = 1043; SC3_INIT_FAIL(SC3_STAGE_SIZE); }
        }
        if (n_w <= SC3_MA_N_SLOTS_W) {
            if (s_fd == 0 || s_size == 0) { *arena_rc = 1043; SC3_INIT_FAIL(SC3_STAGE_SIZE); }
            uint32_t sub = sc3_ma_map_entry(c, tab0, n_w, s_fd, s_size, n_w);
            if (sub) { *arena_rc = sub; SC3_INIT_FAIL(SC3_STAGE_MAP); }
            c->s_base = c->arena_base[n_w];
            c->s_bases[0] = c->s_base; c->s_sizes[0] = s_size;
            *s_va = c->arena_va64[n_w];
            c->n_mapped = n_w + 1u;
        } else {
            if (s_fd != 0 || s_size != 0) { *arena_rc = 1043; SC3_INIT_FAIL(SC3_STAGE_SIZE); }
            c->n_mapped = SC3_MA_N_SLOTS_W;
        }
        ma_complete_at_init = (c->n_mapped >= n_tot);
    }
    /* stage 45: header identity/dims/header==init-args */
    {
        const struct sc3_header *hdr = (const struct sc3_header *)c->w_base;
        int probe = (hdr->ma_flags & SC3_MA_FLAG_PROBE) != 0; int probe_s = (hdr->ma_flags & SC3_MA_FLAG_PROBE_S) != 0; int extva_hdr = (hdr->ma_flags & SC3_MA_FLAG_EXTVA) != 0;
#ifdef SC3_MULTI_PD_EXTVA
        int flags_ok = ((hdr->ma_flags & ~7u) == 0u) || (extva_hdr && ((hdr->ma_flags & ~15u) == 0u));
#else
        int flags_ok = ((hdr->ma_flags & ~7u) == 0u);
#endif
#ifdef SC3_QWEN4_MOE
        /* Q2-1/Q2-2a: bit4 plans are exactly table|probe|probe-S|moe (23),
         * or 31 (plus extva bit3) iff SC3_MULTI_PD_EXTVA compiled in;
         * without the macro 31 refuses here (fail-closed). MOE-OFF builds
         * keep the flags_ok above, which refuses bit4 at stage 45. */
        if (hdr->ma_flags & SC3_MA_FLAG_MOE)
#ifdef SC3_MULTI_PD_EXTVA
            flags_ok = (hdr->ma_flags == (SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | 1u | SC3_MA_FLAG_MOE) ||
                        hdr->ma_flags == (SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | 1u | SC3_MA_FLAG_MOE | SC3_MA_FLAG_EXTVA));
#else
            flags_ok = (hdr->ma_flags == (SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | 1u | SC3_MA_FLAG_MOE));
#endif
#endif
#ifdef SC3_QWEN4_GDN
        if (hdr->ma_flags & SC3_MA_FLAG_GDN)
            flags_ok = (hdr->ma_flags == (SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | 1u | SC3_MA_FLAG_GDN));
#endif
#ifdef SC3_QWEN4_FA
        if (hdr->ma_flags & SC3_MA_FLAG_FA)
            flags_ok = (hdr->ma_flags == (SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | 1u | SC3_MA_FLAG_FA));
#endif
#if defined(SC3_QWEN4_FA) && defined(SC3_QWEN4_QSA)
        if ((hdr->ma_flags & SC3_MA_FLAG_FA) && (hdr->ma_flags & SC3_MA_FLAG_QSA))
            flags_ok = (hdr->ma_flags == (SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | 1u | SC3_MA_FLAG_FA | SC3_MA_FLAG_QSA));
#endif
#ifdef SC3_QWEN4_MIXED
        /* Several Qwen4 block types in one session (MoE table and descs first). */
        {
#ifdef SC3_QWEN4_HC
            const uint32_t blk = SC3_MA_FLAG_MOE | SC3_MA_FLAG_GDN | SC3_MA_FLAG_FA | SC3_MA_FLAG_QSA | SC3_MA_FLAG_HC
#ifdef SC3_QWEN4_CHAIN
                | SC3_MA_FLAG_CHAIN SC3_S_LEAN_BLK SC3_STEPS_BLK
#endif
#ifdef SC3_QWEN4_QUASAR
                | SC3_MA_FLAG_HEAD
#ifdef SC3_QWEN4_PLE
                | SC3_MA_FLAG_PLE
#endif
#ifdef SC3_DFLASH2
                | SC3_MA_FLAG_DF2 SC3_DF2_OWN_BLK
#endif
#endif
                ;
#else
            const uint32_t blk = SC3_MA_FLAG_MOE | SC3_MA_FLAG_GDN | SC3_MA_FLAG_FA | SC3_MA_FLAG_QSA;
#endif
#ifdef SC3_SESSION_YIELD
            if ((hdr->ma_flags & blk) && (hdr->ma_flags & ~(blk | SC3_MA_FLAG_EXTVA | SC3_MA_FLAG_YIELD)) == (SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | 1u)) flags_ok = 1;
#else
            if ((hdr->ma_flags & blk) && (hdr->ma_flags & ~blk) == (SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | 1u)) flags_ok = 1;
#endif
        }
#endif
        int vocab_ok = flags_ok && (probe_s ? (probe && (hdr->vocab == 151936u || hdr->vocab == 248320u SC3_STEPS_VOCAB)) : (hdr->vocab == SC3_VOCAB));
        if (hdr->magic != SC3_MAGIC_ARENA || hdr->version != SC3_VERSION_MA ||
            hdr->nth != nth ||
            (uint64_t)hdr->w_size != w0_size ||
            (n_w <= SC3_MA_N_SLOTS_W && (uint64_t)hdr->s_size < s_size) ||
            hdr->header_bytes != sizeof(struct sc3_header) ||
            hdr->header_bytes > 131072u ||
            hdr->n_layer != SC3_N_LAYER ||
            (probe ? (hdr->n_desc == 0 || hdr->n_desc > SC3_DESC_SLOTS - 1u) : (hdr->n_desc != SC3_N_DESC)) ||
            hdr->d_model != SC3_D_MODEL || hdr->n_head != SC3_N_HEAD ||
            hdr->n_kv_head != SC3_N_KV_HEAD || hdr->head_dim != SC3_HEAD_DIM ||
            hdr->ffn_dim != SC3_FFN_DIM || !vocab_ok ||
            hdr->seq_max != SC3_SEQ_MAX ||
            hdr->eps_bits != SC3_EPS_BITS || hdr->theta_bits != SC3_THETA_BITS ||
            hdr->kv_blocks != SC3_KV_NBLOCKS ||
            hdr->kv_layout != SC3_KV_LAYOUT_STAGED || hdr->kv_type != SC3_KV_TYPE_ACTIVE ||
            hdr->cache_mode > 1u || (probe && hdr->cache_mode != 0u)) {
            *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
        }
        c->hdr = hdr;
        c->s_size = hdr->s_size; /* logical total (split-S aware) */
    }
    /* stage 45 cont: arena table vs init args; DSP fills va fields */
    {
        const struct sc3_header *hdr = c->hdr;
        struct sc3_arena *tab = (struct sc3_arena *)(c->w_base + hdr->ma_arena_table_off);
        uint64_t tot = 0, s_sum = 0;
        int bit3 = (hdr->ma_flags & SC3_MA_FLAG_EXTVA) != 0;
        if (hdr->ma_arena_table_off < sizeof(struct sc3_header) ||
            (uint64_t)hdr->ma_arena_table_off + (uint64_t)hdr->ma_n_arenas_total * sizeof(struct sc3_arena) > 131072u ||
            hdr->ma_n_arenas_total != n_w + n_s || !(hdr->ma_flags & 1u)) {
            *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
        }
        for (uint32_t ai = 0; ai < n_w; ai++) {
            int kind1_ok = 0;
#ifdef SC3_MULTI_PD_EXTVA
            kind1_ok = bit3 && tab[ai].kind == SC3_ARENA_KIND_W_EXT && ai > 0;
#endif
            int kind_ok = tab[ai].kind == SC3_ARENA_KIND_W_NORMAL || kind1_ok;
#if defined(SC3_QWEN4_GDN) || defined(SC3_QWEN4_FA)
            if (ai > 0 && tab[ai].kind == SC3_ARENA_KIND_STATE_NORMAL) kind_ok = 1;
#endif
            if (ai == 0) kind_ok = tab[ai].kind == SC3_ARENA_KIND_W_NORMAL;
            if (tab[ai].id != ai || !kind_ok ||
                tab[ai].size == 0 || tab[ai].size >= (2ull << 30) ||
                (ai < SC3_MA_N_SLOTS_W && tab[ai].size != slot_sizes[ai])) {
                *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
            }
            c->arena_kind[ai] = tab[ai].kind;
            c->arena_size[ai] = tab[ai].size;
            tot += tab[ai].size;
        }
        for (uint32_t sj = 0; sj < n_s; sj++) {
            uint32_t idx = n_w + sj;
            if (tab[idx].id != idx || tab[idx].kind != SC3_ARENA_KIND_S_NORMAL ||
                tab[idx].size == 0 || tab[idx].size >= (2ull << 30)) {
                *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
            }
            c->arena_kind[idx] = SC3_ARENA_KIND_S_NORMAL;
            c->arena_size[idx] = tab[idx].size;
            c->s_sizes[sj] = tab[idx].size;
            if (sj == 0 && n_w <= SC3_MA_N_SLOTS_W) c->s_sizes[0] = tab[idx].size;
            s_sum += tab[idx].size;
        }
        (void)s_sum; /* Q1-4: table-sum vs logical s_size checked in stage48 */
        if (n_w <= SC3_MA_N_SLOTS_W && s_size != tab[n_w].size) {
            *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
        }
        if (tot != (((uint64_t)hdr->ma_total_hi << 32) | hdr->ma_total_lo)) {
            *arena_rc = 1045; SC3_INIT_FAIL(SC3_STAGE_HEADER);
        }
        for (uint32_t ai = 0; ai < c->n_mapped; ai++)
            tab[ai].va = c->arena_va64[ai];
    }
    /* stage 46: per-descriptor validation + norm offsets */
    if (!(c->hdr->ma_flags & SC3_MA_FLAG_PROBE)) {
        const struct sc3_header *hdr = c->hdr;
        uint32_t cnt628 = 0, cnt731 = 0, cnt670 = 0;
#ifdef SC3_ACTB_B
        uint32_t cnt734 = 0, cnt735 = 0, cnt736 = 0;
#ifdef SC3_FMT_DESC
        uint32_t cntfmt = 0;
#endif
#endif
        for (uint32_t i = 0; i < hdr->n_desc; i++) {
            uint32_t eR = 0, eK = 0;
            sc3_expect_shape(i, &eR, &eK);
            const struct sc3_desc *d = &hdr->desc[i];
            uint32_t mode = d->mode;
            if (mode == SC3_MODE_Q40_STAT) cnt628++;
            else if (mode == SC3_MODE_Q41_STAT) cnt731++;
            else if (mode == SC3_MODE_Q6K) cnt670++;
#ifdef SC3_ACTB_B
            else if (mode == SC3_MODE_Q40_ACTB) cnt734++;
            else if (mode == SC3_MODE_Q41_ACTB) cnt735++;
            else if (mode == SC3_MODE_Q6K_ACTB) cnt736++;
#endif
            const uint64_t rows_per_e = (uint64_t)eR / (uint64_t)nth;
#ifdef SC3_ACTB_B
            int mode_ok = (mode == 628 || mode == 731 || mode == 670 || mode == 734 || mode == 735 || mode == 736);
#else
            int mode_ok = (mode == 628 || mode == 731 || mode == 670);
#endif
#ifdef SC3_FMT_DESC
            const uint32_t fmt = SC3_FMT_DESC(mode); cntfmt += fmt; mode_ok |= (int)fmt;
            const uint64_t ext_e = fmt ? SC3_FMT_EXT(mode, eR, eK) : (uint64_t)nth *
#else
            const uint64_t ext_e = (uint64_t)nth *
#endif
                (((rows_per_e + 31ull) / 32ull) * (uint64_t)(eK / 32u) *
                 (mode_ok ? gemv_kernels_tiled_tile_bytes(mode) : 576ull));
            ma_exts[i] = ext_e;
            int placement_ok = 1;
            if (mode == SC3_MODE_Q41_STAT
#ifdef SC3_ACTB_B
                || mode == SC3_MODE_Q41_ACTB
#endif
               ) {
                uint32_t L = i / SC3_DK_NKIND, k = i % SC3_DK_NKIND;
                placement_ok = (k == SC3_DK_DOWN && L <= 2u);
            } else if (mode == SC3_MODE_Q6K
#ifdef SC3_ACTB_B
                       || mode == SC3_MODE_Q6K_ACTB
#endif
                      ) {
                placement_ok = (i == SC3_DESC_HEAD_IDX);
            }
            if (d->R != eR || d->K != eK || d->arena_id >= n_w ||
                (d->arena_id < n_w && c->arena_kind[d->arena_id] == SC3_ARENA_KIND_W_EXT) ||
                !mode_ok || !placement_ok ||
                (d->blob_off & 127u) != 0 ||
                (d->arena_id == 0 && d->blob_off < 131072u) ||
                (uint64_t)d->blob_off >= c->arena_size[d->arena_id] ||
                (uint64_t)d->blob_off + ext_e > c->arena_size[d->arena_id]) {
                *arena_rc = 1046u + i; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
        }
#ifdef SC3_ACTB_B
        {
            int g_ok = (cnt628 == 193u && cnt731 == 3u && cnt670 == 1u && cnt734 == 0u && cnt735 == 0u && cnt736 == 0u);
            int b_ok = (cnt734 == 193u && cnt735 == 3u && cnt736 == 1u && cnt628 == 0u && cnt731 == 0u && cnt670 == 0u);
#ifdef SC3_FMT_DESC /* any mix, Q4_0 in its fused form */
            if (cntfmt != 0u && cntfmt + cnt734 == 197u) b_ok = 1;
#endif
            if (!g_ok && !b_ok) {
                *arena_rc = 2046; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
        }
#else
        if (cnt628 != 193u || cnt731 != 3u || cnt670 != 1u) {
            *arena_rc = 2046; SC3_INIT_FAIL(SC3_STAGE_DESC);
        }
#endif
        for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
            const uint32_t offs8[2] = { hdr->attn_norm_off[L], hdr->ffn_norm_off[L] };
            const uint32_t offs5[2] = { hdr->q_norm_off[L], hdr->k_norm_off[L] };
            for (int j = 0; j < 2; j++) {
                if (offs8[j] < 131072u || (uint64_t)offs8[j] + 8192ull > w0_size) {
                    *arena_rc = 3000u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                if (offs5[j] < 131072u || (uint64_t)offs5[j] + 512ull > w0_size) {
                    *arena_rc = 3100u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
            }
        }
        if (hdr->out_norm_off < 131072u || (uint64_t)hdr->out_norm_off + 8192ull > w0_size) {
            *arena_rc = 3200; SC3_INIT_FAIL(SC3_STAGE_DESC);
        }
    } else {
        /* Q1-2 probe stage 46 (P1-P5): no graph census, no norms.
         * Fills ma_exts[] for the overlap cont-block below. */
        const struct sc3_header *hdr = c->hdr;
        for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
            if (hdr->attn_norm_off[L] || hdr->ffn_norm_off[L] ||
                hdr->q_norm_off[L] || hdr->k_norm_off[L]) {
                *arena_rc = 1046; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
        }
        if (hdr->out_norm_off) { *arena_rc = 1046; SC3_INIT_FAIL(SC3_STAGE_DESC); }
        for (uint32_t i = 0; i < hdr->n_desc; i++) {
            const struct sc3_desc *d = &hdr->desc[i];
            uint32_t mode = d->mode;
#ifdef SC3_MOE_ANY
            const int router_any = sc3_moe_any_router(c, i) SC3_STEPS_ROUTER(i);
#endif
            int mode_ok = (mode == 628 || mode == 731 || mode == 670 || mode == 647 || (((hdr)->ma_flags & SC3_MA_FLAG_PROBE_S) && (mode == 650 || mode == 701 || mode == 702))
#ifdef SC3_ACTB_B
                           || mode == 734 || mode == 735 || mode == 736
#endif
#ifdef SC3_QWEN4_GDN
                           || mode == SC3_MODE_Q80_GDN
#endif
#if defined(SC3_QWEN4_FA) && defined(SC3_QWEN4_QSA)
                           || (((hdr)->ma_flags & SC3_MA_FLAG_QSA) && mode == SC3_MODE_BF16_QSA)
#endif
#ifdef SC3_MOE_ANY
                           || (SC3_QK_MODE(mode) && (hdr->ma_flags & SC3_MA_FLAG_PROBE_S) && (router_any || d->R % 256u == 0u) && d->K % 256u == 0u && d->K <= SC3_STEPS_KMAX)
#else
                           || (SC3_QK_MODE(mode) && (hdr->ma_flags & SC3_MA_FLAG_PROBE_S) && (d->R % 256u == 0u SC3_STEPS_ROUTER(i)) && (d->K % 512u == 0u SC3_STEPS_K256(d->K)) && d->K <= SC3_STEPS_KMAX)
#endif
                           );
#ifdef SC3_MOE_ANY
            if (!mode_ok || d->R == 0 || d->K == 0 || (!router_any && d->R % 8u) || (d->K % 32u)) {
#else
            if (!mode_ok || d->R == 0 || d->K == 0 || (d->R % 8u) || (d->K % 32u)) {
#endif
                *arena_rc = 1046u + i; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
            uint64_t ext_p = 0;
            uint64_t act_need_p = 0; SC3_STEPS_ROUTER_EXT(i, d, ext_p)
#ifdef SC3_MOE_ANY
            if (router_any) { /* strips back to back, one row per expert, the last strip filled up */
                ext_p = ((uint64_t)d->R + 31ull) / 32ull * (uint64_t)(d->K / 32u) * sc3_tile_bytes(mode);
            } else
#endif
#if defined(SC3_QWEN4_FA) && defined(SC3_QWEN4_QSA)
            if (mode == SC3_MODE_BF16_QSA) {
                if (!(hdr->ma_flags & SC3_MA_FLAG_QSA) ||
                    !((d->R == 512u && d->K == 2048u) || (d->R == 128u && d->K == 2048u))) {
                    *arena_rc = 1046u + i; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                ext_p = (uint64_t)d->R * (uint64_t)d->K * 2ull;
                act_need_p = (uint64_t)d->K * 4ull;
            } else
#endif
#ifdef SC3_QWEN4_GDN
            if (mode == SC3_MODE_Q80_GDN) {
                ext_p = (uint64_t)d->R * (uint64_t)(d->K / 32u) * 34ull;
                act_need_p = (uint64_t)d->K * 4ull;
            } else if (mode == SC3_MODE_BF16_PROBE && (hdr->ma_flags & SC3_MA_FLAG_GDN) && d->R <= 256u) {
                ext_p = (uint64_t)d->R * (uint64_t)d->K * 2ull;
                act_need_p = (uint64_t)d->K * 4ull;
            } else
#endif
            {
                uint64_t tb = sc3_tile_bytes(mode);
                if (!tb) { *arena_rc = 1046u + i; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                uint64_t rows_per_p = (uint64_t)d->R / (uint64_t)nth;
                ext_p = (uint64_t)nth *
                    (((rows_per_p + 31ull) / 32ull) * (uint64_t)(d->K / 32u) * tb);
                act_need_p = SC3_QK_MODE(mode) ? 0ull : sc3_align128(gemv_kernels_tiled_act_bytes(mode, d->K)) + 8ull;
            }
            ma_exts[i] = ext_p;
            if (d->arena_id >= n_w || (d->blob_off & 127u) ||
                (d->arena_id == 0 && d->blob_off < 131072u) ||
                (uint64_t)d->blob_off >= c->arena_size[d->arena_id] ||
                (uint64_t)d->blob_off + ext_p > c->arena_size[d->arena_id] || (uint64_t)d->R * 4ull + 4096ull > (((hdr)->ma_flags & SC3_MA_FLAG_PROBE_S) ? (uint64_t)hdr->vocab * 4ull + 4096ull : (uint64_t)SC3_S_RAW_OUT_BYTES) || act_need_p > (((hdr)->ma_flags & SC3_MA_FLAG_PROBE_S) ? (uint64_t)(hdr->raw_out_off - hdr->raw_act_off) : (uint64_t)SC3_S_RAW_ACT_BYTES)) {
                *arena_rc = 1046u + i; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
        }
        for (uint32_t i = hdr->n_desc; i < SC3_DESC_SLOTS; i++) {
            const struct sc3_desc *d = &hdr->desc[i];
            if (d->mode || d->R || d->K || d->blob_off || d->arena_id) {
                *arena_rc = 1046u + i; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
        }
#ifdef SC3_QWEN4_CHAIN
        SC3_STEPS_INIT if (hdr->ma_flags & SC3_MA_FLAG_CHAIN) {
            if (!(hdr->ma_flags & SC3_MA_FLAG_HC) || !(hdr->ma_flags & SC3_MA_FLAG_MOE) || hdr->chain_n == 0u || hdr->chain_n > SC3_CHAIN_MAX ||
                (hdr->chain_tab_off & 127u) || hdr->chain_tab_off < sizeof(struct sc3_header) ||
                (uint64_t)hdr->chain_tab_off + (uint64_t)hdr->chain_n * sizeof(struct sc3_chain_layer) > 131072u ||
                hdr->stage_off < hdr->kv_k_off || SC3_CHAIN_TICKS_OFF(hdr) + SC3_CHAIN_MAX * SC3_CHAIN_STAGES * 4ull > hdr->stage_off) {
                *arena_rc = 8300u; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
            const struct sc3_chain_layer *ct = (const struct sc3_chain_layer *)(c->w_base + hdr->chain_tab_off);
            for (uint32_t i = 0; i < hdr->chain_n; i++) {
                const struct sc3_chain_layer *cl = &ct[i];
                const struct sc3_hc_site *hs = (const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off);
                const int gdn_ok = cl->kind == SC3_CHAIN_GDN && (hdr->ma_flags & SC3_MA_FLAG_GDN) && cl->attn < hdr->gdn_n_layers &&
#ifdef SC3_QWEN4_PLE
                    SC3_CHAIN_TAP_OK(cl->flags, hdr->ma_flags) && (SC3_CHAIN_REST(cl->flags) == 0u || (SC3_CHAIN_REST(cl->flags) == SC3_CHAIN_F_PLE && (hdr->ma_flags & SC3_MA_FLAG_PLE)));
#else
                    cl->flags == 0u;
#endif
                const int fa_ok = cl->kind == SC3_CHAIN_FA && (hdr->ma_flags & SC3_MA_FLAG_FA) && cl->attn < hdr->fa_n_layers &&
                    (cl->flags == 0u || (cl->flags == SC3_CHAIN_F_INDEXER && (hdr->ma_flags & SC3_MA_FLAG_QSA)));
#ifdef SC3_MOE_ANY
                if (cl->moe < hdr->moe_n_layers) { /* the parts around the block are 2048 wide */
                    const struct sc3_moe_layer *cm = (const struct sc3_moe_layer *)(c->w_base + hdr->moe_tab_off) + cl->moe;
                    if (cm->layout_tag == 2u && hdr->desc[cm->router_desc].K != 2048u) { *arena_rc = 8400u + i; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                }
#endif
                if (!(gdn_ok || fa_ok) || cl->moe >= hdr->moe_n_layers || cl->hc_attn >= hdr->hc_n_sites || cl->hc_ffn >= hdr->hc_n_sites ||
                    hs[cl->hc_attn].groups != 9u || hs[cl->hc_ffn].groups != 9u || cl->reserved[0] || cl->reserved[1]) {
                    *arena_rc = 8400u + i; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
            }
        }
#endif
#ifdef SC3_QWEN4_PLE
        if (hdr->ma_flags & SC3_MA_FLAG_PLE) { /* GDN: its setup zeroes the state arenas; every matrix was checked above */
            const struct sc3_ple *pl = (const struct sc3_ple *)(c->w_base + hdr->ple_off);
            const struct sc3_arena *at = (const struct sc3_arena *)(c->w_base + hdr->ma_arena_table_off);
            if (!(hdr->ma_flags & SC3_MA_FLAG_HC) || !(hdr->ma_flags & SC3_MA_FLAG_GDN) || (hdr->ple_off & 127u) || hdr->ple_off < sizeof(struct sc3_header) || hdr->ple_off > 131072u - sizeof *pl ||
                hdr->stage_off < hdr->kv_k_off || SC3_PLE_IN_OFF(hdr) + 8192u > hdr->stage_off) { *arena_rc = 8600u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
            if (pl->key_desc >= hdr->n_desc || pl->value_desc >= hdr->n_desc || pl->eps_bits == 0u || pl->reserved[0] || pl->reserved[1] || pl->reserved[2] || pl->reserved[3] || pl->reserved[4] || pl->reserved[5]) { *arena_rc = 8601u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
            const struct sc3_desc *kd = &hdr->desc[pl->key_desc], *vd = &hdr->desc[pl->value_desc];
            if (!sc3_qk_tile_bytes(kd->mode) || !sc3_qk_tile_bytes(vd->mode) || kd->R != 8192u || kd->K != 2048u || vd->R != 2048u || vd->K != 2048u) { *arena_rc = 8602u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
            if (pl->arena >= n_w || at[pl->arena].kind != SC3_ARENA_KIND_W_NORMAL || pl->state_arena >= n_w || at[pl->state_arena].kind != SC3_ARENA_KIND_STATE_NORMAL ||
                (pl->state_off & 127u) || (uint64_t)pl->state_off + SC3_PLE_STATE_BYTES > at[pl->state_arena].size) { *arena_rc = 8603u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
            const uint32_t po[4][2] = { { pl->norm_key_off, 32768u }, { pl->norm_query_off, 32768u }, { pl->norm_conv_off, 32768u }, { pl->conv_off, 131072u } };
            for (int k = 0; k < 4; k++)
                if ((po[k][0] & 127u) || (pl->arena == 0u && po[k][0] < 131072u) || (uint64_t)po[k][0] + po[k][1] > at[pl->arena].size) { *arena_rc = 8604u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
        } else if (hdr->ple_off) { *arena_rc = 8605u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#endif
#ifdef SC3_QWEN4_QUASAR
        SC3_STEPS_SKIP if (hdr->ma_flags & SC3_MA_FLAG_HEAD) { /* the site itself is checked below; every matrix was checked above */
            const struct sc3_desc *hd = &hdr->desc[hdr->head_desc < hdr->n_desc ? hdr->head_desc : 0u];
            if (!(hdr->ma_flags & SC3_MA_FLAG_HC) || hdr->head_desc >= hdr->n_desc || hdr->head_site >= hdr->hc_n_sites || hdr->hc_n_sites > 81u ||
                !SC3_QK_MODE(hd->mode) || hd->K != 2048u || hd->R != hdr->vocab ||
                (hdr->hc_tab_off & 127u) || hdr->hc_tab_off < sizeof(struct sc3_header) ||
                (uint64_t)hdr->hc_tab_off + (uint64_t)hdr->hc_n_sites * sizeof(struct sc3_hc_site) > 131072u ||
                ((const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off))[hdr->head_site].groups != 8u) {
                *arena_rc = 8500u; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
        } else if (hdr->head_desc || hdr->head_site) { *arena_rc = 8501u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#endif
#ifdef SC3_QWEN4_HC
        if (hdr->ma_flags & SC3_MA_FLAG_HC) {
            if (hdr->hc_n_sites == 0u || hdr->hc_n_sites > 81u || (hdr->hc_tab_off & 127u) || hdr->hc_tab_off < sizeof(struct sc3_header) ||
                (uint64_t)hdr->hc_tab_off + (uint64_t)hdr->hc_n_sites * sizeof(struct sc3_hc_site) > 131072u ||
                hdr->stage_off < hdr->kv_k_off || SC3_HC_WS_OFF(hdr) + SC3_HC_WS_BYTES > hdr->stage_off) {
                *arena_rc = 8000u; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
            const struct sc3_hc_site *ht = (const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off);
            for (uint32_t i = 0; i < hdr->hc_n_sites; i++) {
                const struct sc3_hc_site *hs = &ht[i];
                const struct sc3_arena *at = (const struct sc3_arena *)(c->w_base + hdr->ma_arena_table_off);
                if (hs->arena >= n_w || at[hs->arena].kind != SC3_ARENA_KIND_W_NORMAL || (hs->groups != 8u && hs->groups != 9u) ||
#ifdef SC3_QWEN4_QUASAR
                    (hs->reserved[0] != 0u && hs->reserved[0] != 753u) || hs->eps_bits == 0u || hs->reserved[1]) {
#else
                    hs->eps_bits == 0u || hs->reserved[0] || hs->reserved[1]) {
#endif
                    *arena_rc = 8100u + i; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                const uint64_t need[3][2] = { { hs->gamma_off, 32768u }, { hs->down_off, hs->groups * 256ull * 1152ull }, { hs->up_off, hs->reserved[0] ? SC3_HC_UP8_BYTES : SC3_HC_UP_BYTES } };
                for (int k = 0; k < 3; k++)
                    if ((need[k][0] & 127u) || (hs->arena == 0u && need[k][0] < 131072u) || need[k][0] + need[k][1] > at[hs->arena].size) {
                        *arena_rc = 8200u + i; SC3_INIT_FAIL(SC3_STAGE_DESC);
                    }
            }
        }
#endif
#ifdef SC3_QWEN4_GDN
        if (hdr->ma_flags & SC3_MA_FLAG_GDN) {
            if (hdr->gdn_n_layers == 0 || hdr->gdn_n_layers > 30u ||
                (hdr->gdn_tab_off & 127u) || hdr->gdn_tab_off < sizeof(struct sc3_header) ||
                (uint64_t)hdr->gdn_tab_off + (uint64_t)hdr->gdn_n_layers * sizeof(struct sc3_gdn_layer) > 131072u) {
                *arena_rc = 5100u; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
            const struct sc3_gdn_layer *gt = (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off);
            for (uint32_t L = 0; L < hdr->gdn_n_layers; L++) {
                const struct sc3_gdn_layer *gl = &gt[L];
#ifdef SC3_TWO_TOK
                if ((gl->flags & 3u) != 0u || (gl->reserved == 0u) != (SC3_GDN_SPARE(gl) == 0u) || (gl->reserved & 127u) || (gl->reserved && gl->reserved < 98304u + 2097152u)) { *arena_rc = 5200u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#else
                if ((gl->flags & 3u) != 0u || gl->reserved != 0u) { *arena_rc = 5200u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#endif
                if (gl->d_conv != 4u || gl->s_v != 128u || gl->eps_bits == 0u) { *arena_rc = 5300u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                if (gl->qkvz_desc >= hdr->n_desc || gl->ba_desc >= hdr->n_desc || gl->ssm_out_desc >= hdr->n_desc) {
                    *arena_rc = 5400u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                if (gl->conv1d_arena >= n_w || (gl->conv1d_off & 127u) ||
                    (uint64_t)gl->conv1d_off + 131072ull > c->arena_size[gl->conv1d_arena]) {
                    *arena_rc = 5500u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                if (gl->dt_bias_off < 131072u || (uint64_t)gl->dt_bias_off + 128ull > w0_size ||
                    gl->ssm_a_off < 131072u || (uint64_t)gl->ssm_a_off + 128ull > w0_size ||
                    gl->ssm_norm_off < 131072u || (uint64_t)gl->ssm_norm_off + 512ull > w0_size) {
                    *arena_rc = 5600u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                if (gl->state_arena >= n_w || c->arena_kind[gl->state_arena] != SC3_ARENA_KIND_STATE_NORMAL ||
                    (gl->ring_off & 127u) || (gl->state_off & 127u) ||
                    (uint64_t)gl->ring_off + 98304ull > c->arena_size[gl->state_arena] ||
                    (uint64_t)gl->state_off + 2097152ull > c->arena_size[gl->state_arena]) {
                    *arena_rc = 5700u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
#ifdef SC3_TWO_TOK
                const uint64_t spare = (uint64_t)SC3_GDN_SPARE(gl) * gl->reserved;
                if ((uint64_t)gl->ring_off + spare + 98304ull > c->arena_size[gl->state_arena] || (uint64_t)gl->state_off + spare + 2097152ull > c->arena_size[gl->state_arena]) {
                    *arena_rc = 5700u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
#endif
            }
            /* Mandatory explicit zero-init of all kind=3 state arenas at session init (Contract §5.3) */
            for (uint32_t ai = 1; ai < n_w; ai++) {
                if (c->arena_kind[ai] == SC3_ARENA_KIND_STATE_NORMAL) {
                    memset(c->arena_base[ai], 0, (size_t)c->arena_size[ai]);
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)c->arena_base[ai],
                                         (qurt_size_t)c->arena_size[ai],
                                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
                }
            }
        }
#endif
#ifdef SC3_QWEN4_FA
#if defined(SC3_QWEN4_QSA)
        if ((hdr->ma_flags & SC3_MA_FLAG_QSA) && !(hdr->ma_flags & SC3_MA_FLAG_FA)) {
            *arena_rc = 7050u; SC3_INIT_FAIL(SC3_STAGE_DESC);
        }
#endif
        if (hdr->ma_flags & SC3_MA_FLAG_FA) {
            if (hdr->fa_n_layers == 0 || hdr->fa_n_layers > 10u ||
                (hdr->fa_tab_off & 127u) || hdr->fa_tab_off < sizeof(struct sc3_header) ||
                (uint64_t)hdr->fa_tab_off + (uint64_t)hdr->fa_n_layers * sizeof(struct sc3_fa_layer) > 131072u) {
                *arena_rc = 7100u; SC3_INIT_FAIL(SC3_STAGE_DESC);
            }
            const struct sc3_fa_layer *ft = (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off);
            for (uint32_t L = 0; L < hdr->fa_n_layers; L++) {
                const struct sc3_fa_layer *fl = &ft[L];
                if (fl->head_dim != 256u || fl->n_head != 16u || fl->n_kv_head != 2u || fl->n_rot != 64u) {
                    *arena_rc = 7200u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
#if defined(SC3_QWEN4_FA_OPT) && (!defined(SC3_QWEN4_FA_ROWS) || defined(SC3_QWEN4_AHEAD))
                if (SC3_KV_K(fl->kv_type) >= SC3_KV_N || SC3_KV_V(fl->kv_type) >= SC3_KV_N) {
#else
                if (fl->kv_type != 0u) { /* this build reads rows in 8 bits only */
#endif
                    *arena_rc = 7300u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                if (fl->eps_bits == 0u || fl->scale_bits == 0u ||
                    fl->kv_seq_max == 0u || (fl->kv_seq_max & 15u) != 0u || fl->rope_max_pos == 0u) {
                    *arena_rc = 7300u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                if (fl->wq_desc >= hdr->n_desc || fl->wk_desc >= hdr->n_desc ||
                    fl->wv_desc >= hdr->n_desc || fl->wo_desc >= hdr->n_desc) {
                    *arena_rc = 7400u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                const struct sc3_desc *wo = &hdr->desc[fl->wo_desc];
                if ((wo->mode != SC3_MODE_Q6K_ACTB && !SC3_QK_MODE(wo->mode)) || wo->K != 4096u || wo->R != 2048u) {
                    *arena_rc = 7450u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                if (fl->q_norm_off < 131072u || (uint64_t)fl->q_norm_off + 1024ull > w0_size ||
                    fl->k_norm_off < 131072u || (uint64_t)fl->k_norm_off + 1024ull > w0_size) {
                    *arena_rc = 7500u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                const uint64_t k_bytes = 2u * sc3_kv_plane(SC3_KV_K(fl->kv_type), fl->kv_seq_max), v_bytes = 2u * sc3_kv_plane(SC3_KV_V(fl->kv_type), fl->kv_seq_max);
                if (fl->kv_arena >= n_w || c->arena_kind[fl->kv_arena] != SC3_ARENA_KIND_STATE_NORMAL ||
                    (fl->k_cache_off & 127u) || (fl->v_cache_off & 127u) ||
                    (uint64_t)fl->k_cache_off + k_bytes > c->arena_size[fl->kv_arena] ||
                    (uint64_t)fl->v_cache_off + v_bytes > c->arena_size[fl->kv_arena]) {
                    *arena_rc = 7600u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                uint64_t rope_bytes = (uint64_t)fl->rope_max_pos * 256ull;
                if (fl->rope_arena >= n_w || (fl->rope_tab_off & 127u) ||
                    (uint64_t)fl->rope_tab_off + rope_bytes > c->arena_size[fl->rope_arena]) {
                    *arena_rc = 7700u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
            }
#if defined(SC3_QWEN4_QSA)
            if (hdr->ma_flags & SC3_MA_FLAG_QSA) {
                if ((hdr->qsa_tab_off & 127u) || hdr->qsa_tab_off < sizeof(struct sc3_header) ||
                    (uint64_t)hdr->qsa_tab_off + (uint64_t)hdr->fa_n_layers * sizeof(struct sc3_qsa_layer) > 131072u) {
                    *arena_rc = 7800u; SC3_INIT_FAIL(SC3_STAGE_DESC);
                }
                const struct sc3_qsa_layer *qt = (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off);
                for (uint32_t L = 0; L < hdr->fa_n_layers; L++) {
                    const struct sc3_qsa_layer *ql = &qt[L];
                    if (ql->flags != 0u || ql->eps_bits == 0u || ql->capacity < 4u ||
                        (ql->capacity & 3u) != 0u) {
                        *arena_rc = 7810u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                    }
                    if (ql->iq_desc >= hdr->n_desc || ql->ik_desc >= hdr->n_desc) {
                        *arena_rc = 7820u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                    }
                    const struct sc3_desc *iq = &hdr->desc[ql->iq_desc];
                    const struct sc3_desc *ik = &hdr->desc[ql->ik_desc];
                    if (iq->mode != SC3_MODE_BF16_QSA || iq->R != 512u || iq->K != 2048u ||
                        ik->mode != SC3_MODE_BF16_QSA || ik->R != 128u || ik->K != 2048u) {
                        *arena_rc = 7830u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                    }
                    if (ql->q_norm_off < 131072u || (uint64_t)ql->q_norm_off + 512ull > w0_size ||
                        ql->k_norm_off < 131072u || (uint64_t)ql->k_norm_off + 512ull > w0_size) {
                        *arena_rc = 7840u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                    }
                    uint64_t raw_b = (uint64_t)ql->capacity * 256ull;
#ifdef SC3_QWEN4_QSA_Q8
                    uint64_t pool_b = SC3_QSA8_POOL_BYTES(ql->capacity); /* rows, then 8-bit blocks */
#elif defined(SC3_QWEN4_QSA_BLOCKS)
                    uint64_t pool_b = (uint64_t)((ql->capacity / 4u + 31u) / 32u) * 8192ull; /* whole blocks */
#else
                    uint64_t pool_b = (uint64_t)(ql->capacity / 4u) * 256ull;
#endif
                    uint64_t meta_b = (uint64_t)ql->capacity * 8ull;
                    uint64_t score_b = (uint64_t)(ql->capacity / 4u) * 4ull;
                    uint64_t sel_b = (uint64_t)SC3_QSA_MAX_SEL * 4ull;
                    if (ql->cache_arena >= n_w || c->arena_kind[ql->cache_arena] != SC3_ARENA_KIND_STATE_NORMAL ||
                        (ql->state_off & 127u) || (ql->raw_off & 127u) || (ql->pool_off & 127u) ||
                        (ql->meta_off & 127u) || (ql->score_off & 127u) || (ql->sel_off & 127u) ||
                        ql->state_off + sizeof(struct sc3_qsa_state) > c->arena_size[ql->cache_arena] ||
                        (uint64_t)ql->raw_off + raw_b > c->arena_size[ql->cache_arena] ||
                        (uint64_t)ql->pool_off + pool_b > c->arena_size[ql->cache_arena] ||
                        (uint64_t)ql->meta_off + meta_b > c->arena_size[ql->cache_arena] ||
                        (uint64_t)ql->score_off + score_b > c->arena_size[ql->cache_arena] ||
                        (uint64_t)ql->sel_off + sel_b > c->arena_size[ql->cache_arena]) {
                        *arena_rc = 7850u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                    }
                    uint64_t rope_bytes = (uint64_t)ft[L].rope_max_pos * 256ull;
                    if (ql->rope_arena >= n_w || (ql->rope_tab_off & 127u) ||
                        (uint64_t)ql->rope_tab_off + rope_bytes > c->arena_size[ql->rope_arena]) {
                        *arena_rc = 7860u + L; SC3_INIT_FAIL(SC3_STAGE_DESC);
                    }
                }
            }
#endif
            for (uint32_t ai = 1; ai < n_w; ai++) {
                if (c->arena_kind[ai] == SC3_ARENA_KIND_STATE_NORMAL) {
                    memset(c->arena_base[ai], 0, (size_t)c->arena_size[ai]);
                    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)c->arena_base[ai],
                                         (qurt_size_t)c->arena_size[ai],
                                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
                }
            }
        }
#endif
    }
#ifdef SC3_QWEN4_MOE
    /* Q2-1/Q2-2a stage 46 MoE table validation (arena_rc 60xx family,
     * dev-pinned): placement recomputed exactly as the planner;
     * per-layer desc order/modes/R/K, strides vs checked sizing,
     * slice bounds in u64; kind rule: W_NORMAL always, W_EXT iff
     * bit3 set (arena0-kind1 already refused pre-map/stage45). */
    if (c->hdr->ma_flags & SC3_MA_FLAG_PROBE) {
        const struct sc3_header *hdr = c->hdr;
        if (hdr->ma_flags & SC3_MA_FLAG_MOE) {
            uint64_t tab_expected = sc3_align128((uint64_t)hdr->ma_arena_table_off +
                                                 (uint64_t)hdr->ma_n_arenas_total * sizeof(struct sc3_arena));
            uint64_t vecs_expected = sc3_align128((uint64_t)hdr->moe_tab_off +
                                                  (uint64_t)hdr->moe_n_layers * sizeof(struct sc3_moe_layer));
            if (hdr->moe_n_layers == 0 || hdr->moe_n_layers > SC3_MOE_MAX_LAYERS) { *arena_rc = 6001; SC3_INIT_FAIL(SC3_STAGE_DESC); }
            if ((uint64_t)hdr->moe_tab_off != tab_expected) { *arena_rc = 6002; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#ifdef SC3_QWEN4_QUASAR
            if (vecs_expected > 131072ull) { /* each gate vector is checked with its layer */
#else
            if (vecs_expected + (uint64_t)hdr->moe_n_layers * 8192ull > 131072ull) {
#endif
                *arena_rc = 6003; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#ifdef SC3_QWEN4_MIXED
#ifdef SC3_MOE_ANY
            uint32_t need_desc = 0;
            for (uint32_t L = 0; L < hdr->moe_n_layers; L++) {
                const struct sc3_moe_layer *ml = (const struct sc3_moe_layer *)(c->w_base + hdr->moe_tab_off) + L;
                need_desc += ml->layout_tag == 2u && ml->shexp_gate_desc == SC3_MOE_NONE ? 4u : 7u;
            }
            if (hdr->n_desc < need_desc) { *arena_rc = 6004; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#else
            if (hdr->n_desc < 7u * hdr->moe_n_layers) { *arena_rc = 6004; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#endif
#else
            if (hdr->n_desc != 7u * hdr->moe_n_layers) { *arena_rc = 6004; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#endif
            {
                const struct sc3_moe_layer *tab =
                    (const struct sc3_moe_layer *)(c->w_base + hdr->moe_tab_off);
                static const struct { uint32_t mode, R, K; } role[7] = {
                    {702u, 256u, 2048u}, {647u, 512u, 2048u}, {647u, 512u, 2048u},
                    {647u, 2048u, 512u}, {670u, 512u, 2048u}, {670u, 512u, 2048u},
                    {670u, 2048u, 512u}};
#ifdef SC3_MOE_ANY
                uint32_t next_desc = 0;
#endif
                for (uint32_t L = 0; L < hdr->moe_n_layers; L++) {
                    const struct sc3_moe_layer *ml = &tab[L];
                    const uint32_t didx[7] = { ml->router_desc, ml->gate_desc, ml->up_desc,
                        ml->down_desc, ml->shexp_gate_desc, ml->shexp_up_desc, ml->shexp_down_desc };
                    const uint32_t mstride[3] = { ml->stride_gate, ml->stride_up, ml->stride_down };
#ifdef SC3_MOE_ANY
                    const uint32_t d0 = next_desc;
                    if (ml->layout_tag == 2u) {
                        const uint32_t arc = sc3_moe_any_check(c, ml, d0, n_w, L);
                        if (arc) { *arena_rc = arc; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                        next_desc += ml->shexp_gate_desc == SC3_MOE_NONE ? 4u : 7u;
                        continue;
                    }
                    next_desc += 7u;
#else
                    const uint32_t d0 = L * 7u;
#endif
                    if (ml->layout_tag != 1u) { *arena_rc = 6010u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                    if (ml->n_experts != 256u) { *arena_rc = 6020u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                    if (ml->topk != 8u) { *arena_rc = 6030u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                    if (ml->w_scale_bits != 0u && ml->w_scale_bits != 0x3F800000u) { *arena_rc = 6040u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#ifdef SC3_QWEN4_QUASAR
                    if (ml->shexp_gate_arena >= n_w || c->arena_kind[ml->shexp_gate_arena] != SC3_ARENA_KIND_W_NORMAL) { *arena_rc = 6050u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                    if ((ml->shexp_gate_vec_off & 127u) || (uint64_t)ml->shexp_gate_vec_off + 8192ull > c->arena_size[ml->shexp_gate_arena] ||
                        (ml->shexp_gate_arena == 0u && ml->shexp_gate_vec_off < 131072u && (uint64_t)ml->shexp_gate_vec_off != vecs_expected + (uint64_t)L * 8192ull)) {
#else
                    if (ml->shexp_gate_arena != 0u) { *arena_rc = 6050u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                    if ((uint64_t)ml->shexp_gate_vec_off != vecs_expected + (uint64_t)L * 8192ull) {
#endif
                        *arena_rc = 6060u + L; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                    for (uint32_t r = 0; r < 7u; r++) {
                        uint32_t di = d0 + r;
                        const struct sc3_desc *d;
                        if (didx[r] != di) { *arena_rc = 6100u + di; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                        d = &hdr->desc[di];
#ifdef SC3_QWEN4_QUASAR
                        /* a layer is either all in the original formats, or every role but the router is in a loader format */
                        const int lq = SC3_QK_MODE(hdr->desc[d0 + 1u].mode);
                        const int role_ok = r == 0u ? (d->mode == role[0].mode || (lq && d->mode == SC3_MODE_BF16_PROBE)) : lq ? SC3_QK_MODE(d->mode) : d->mode == role[r].mode;
                        if (!role_ok || d->R != role[r].R || d->K != role[r].K) {
#else
                        if (d->mode != role[r].mode || d->R != role[r].R || d->K != role[r].K) {
#endif
                            *arena_rc = 6100u + di; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                        if (d->arena_id >= n_w || (c->arena_kind[d->arena_id] != SC3_ARENA_KIND_W_NORMAL && !((hdr->ma_flags & SC3_MA_FLAG_EXTVA) && c->arena_kind[d->arena_id] == SC3_ARENA_KIND_W_EXT))) { *arena_rc = 6150u + di; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                    }
                    for (uint32_t r = 0; r < 3u; r++) {
                        uint32_t di = d0 + 1u + r;
                        const struct sc3_desc *d = &hdr->desc[di];
                        uint64_t tb = sc3_tile_bytes(d->mode);
                        uint64_t rows_per = (uint64_t)d->R / (uint64_t)nth;
                        uint64_t want_ext = (uint64_t)nth * (((rows_per + 31ull) / 32ull) * (uint64_t)(d->K / 32u) * tb);
                        uint64_t send;
                        if ((uint64_t)mstride[r] != want_ext) { *arena_rc = 6200u + di; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                        send = (uint64_t)d->blob_off + 255ull * (uint64_t)mstride[r] + (uint64_t)mstride[r];
                        if (send > c->arena_size[d->arena_id]) { *arena_rc = 6300u + di; SC3_INIT_FAIL(SC3_STAGE_DESC); }
                    }
                }
            }
        } else {
            /* bit4-clear plans: MoE tail words must be zero */
            if (hdr->moe_tab_off || hdr->moe_n_layers) { *arena_rc = 6005; SC3_INIT_FAIL(SC3_STAGE_DESC); }
        }
    }
#endif
    /* stage 46 cont: per-arena extent overlap (descs + arena0 norms) */
    {
        const struct sc3_header *hdr = c->hdr;
        for (uint32_t i = 0; i < hdr->n_desc; i++) {
            const struct sc3_desc *di = &hdr->desc[i];
            for (uint32_t j = i + 1; j < hdr->n_desc; j++) {
                const struct sc3_desc *dj = &hdr->desc[j];
                uint64_t bi, ei, bj, ej;
                if (di->arena_id != dj->arena_id) continue;
                bi = di->blob_off; ei = bi + ma_exts[i];
                bj = dj->blob_off; ej = bj + ma_exts[j];
                if (bi < ej && bj < ei) { *arena_rc = 5000u + i; SC3_INIT_FAIL(SC3_STAGE_DESC); }
            }
        }
        if (!(hdr->ma_flags & SC3_MA_FLAG_PROBE)) {
            uint32_t noff[113]; uint32_t nlen[113]; uint32_t nn = 0;
            for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
                noff[nn] = hdr->attn_norm_off[L]; nlen[nn++] = 8192u;
                noff[nn] = hdr->ffn_norm_off[L]; nlen[nn++] = 8192u;
                noff[nn] = hdr->q_norm_off[L]; nlen[nn++] = 512u;
                noff[nn] = hdr->k_norm_off[L]; nlen[nn++] = 512u;
            }
            noff[nn] = hdr->out_norm_off; nlen[nn++] = 8192u;
            for (uint32_t a = 0; a < nn; a++) {
                for (uint32_t b = a + 1; b < nn; b++)
                    if (noff[a] < noff[b] + nlen[b] && noff[b] < noff[a] + nlen[a]) {
                        *arena_rc = 5100u + a; SC3_INIT_FAIL(SC3_STAGE_DESC);
                    }
                for (uint32_t i = 0; i < hdr->n_desc; i++) {
                    const struct sc3_desc *di = &hdr->desc[i];
                    uint64_t bi, ei;
                    if (di->arena_id != 0) continue;
                    bi = di->blob_off; ei = bi + ma_exts[i];
                    if ((uint64_t)noff[a] < ei && bi < (uint64_t)noff[a] + nlen[a]) {
                        *arena_rc = 5200u + a; SC3_INIT_FAIL(SC3_STAGE_DESC);
                    }
                }
            }
        }
    }
    /* stage 48 (Q1-4 extracted; deferred to adder when incomplete) */
    if (ma_complete_at_init) {
        uint32_t arc48 = 0;
        int32_t st48 = sc3_ma_stage48(c, (uint64_t)c->hdr->s_size, &arc48);
        if (st48) { *arena_rc = arc48; SC3_INIT_FAIL(st48); }
    }
#ifdef SC3_SESSION_YIELD
    /* Only expert matrices may sit in extended memory: they are read by DMA
     * through 64-bit addresses. Everything else is reached through 32-bit
     * pointers somewhere, which would silently point at other memory. */
    if (c->hdr->ma_flags & SC3_MA_FLAG_EXTVA) {
        const struct sc3_header *hdr = c->hdr;
#define SC3_NEAR(a) ((a) < c->n_w_arenas && c->arena_kind[(a)] != SC3_ARENA_KIND_W_EXT)
        const struct sc3_moe_layer *xm = (const struct sc3_moe_layer *)(c->w_base + hdr->moe_tab_off);
        const uint32_t nm = (hdr->ma_flags & SC3_MA_FLAG_MOE) ? hdr->moe_n_layers : 0u;
        for (uint32_t i = 0; i < hdr->n_desc; i++) {
            int expert = 0;
            for (uint32_t l = 0; l < nm; l++) expert |= i == xm[l].gate_desc || i == xm[l].up_desc || i == xm[l].down_desc;
            if (!expert SC3_STEPS_NEAR(i) && !SC3_NEAR(hdr->desc[i].arena_id)) { *arena_rc = 8700u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
        }
        for (uint32_t l = 0; l < nm; l++) if (!SC3_NEAR(xm[l].shexp_gate_arena)) { *arena_rc = 8701u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
        const struct sc3_hc_site *xh = (const struct sc3_hc_site *)(c->w_base + hdr->hc_tab_off);
        for (uint32_t l = 0; (hdr->ma_flags & SC3_MA_FLAG_HC) && l < hdr->hc_n_sites; l++) if (!SC3_NEAR(xh[l].arena)) { *arena_rc = 8702u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
        const struct sc3_gdn_layer *xg = (const struct sc3_gdn_layer *)(c->w_base + hdr->gdn_tab_off);
        for (uint32_t l = 0; (hdr->ma_flags & SC3_MA_FLAG_GDN) && l < hdr->gdn_n_layers; l++) if (!SC3_NEAR(xg[l].conv1d_arena)) { *arena_rc = 8703u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
        const struct sc3_fa_layer *xf = (const struct sc3_fa_layer *)(c->w_base + hdr->fa_tab_off);
        const struct sc3_qsa_layer *xq = (const struct sc3_qsa_layer *)(c->w_base + hdr->qsa_tab_off);
        for (uint32_t l = 0; (hdr->ma_flags & SC3_MA_FLAG_FA) && l < hdr->fa_n_layers; l++)
            if (!SC3_NEAR(xf[l].rope_arena) || !SC3_NEAR(xf[l].kv_arena) ||
                ((hdr->ma_flags & SC3_MA_FLAG_QSA) && (!SC3_NEAR(xq[l].rope_arena) || !SC3_NEAR(xq[l].cache_arena)))) { *arena_rc = 8704u; SC3_INIT_FAIL(SC3_STAGE_DESC); }
#undef SC3_NEAR
    }
#endif
    /* stage 42: VTCM-need guard before acquiring */
    uint64_t need_computed;
    if (c->hdr->ma_flags & SC3_MA_FLAG_PROBE) {
        uint64_t worst_p = 0;
        for (uint32_t i = 0; i < c->hdr->n_desc; i++) {
            uint64_t ndp = sc3_gemv_need_for(c->hdr->desc[i].mode, c->hdr->desc[i].R, c->hdr->desc[i].K);
            if (ndp > worst_p) worst_p = ndp;
        }
        need_computed = worst_p > 96ull * 1024 ? worst_p : 96ull * 1024;
        if (need_computed < 2ull * 128 * 1024) need_computed = 2ull * 128 * 1024;
    } else {
        need_computed = sc3_vtcm_need(c->hdr);
    }
    uint64_t need_eff = need_computed;
    {
        unsigned int qtotal0 = 8388608, qavail0 = 0;
        compute_res_vtcm_page_t ql1, ql2; memset(&ql1,0,sizeof(ql1)); memset(&ql2,0,sizeof(ql2));
        HAP_compute_res_query_VTCM(0, &qtotal0, &ql1, &qavail0, &ql2);
        uint32_t forced = c->hdr->vtcm_need_force;
        if (forced) need_eff = forced;
        FARF(ALWAYS, "sc3: vtcm need=%llu computed=%llu total=%u forced=%u host=%u",
             (unsigned long long)need_eff, (unsigned long long)need_computed,
             qtotal0, forced, c->hdr->vtcm_need_host);
        if (need_eff > (qtotal0 ? qtotal0 : 8388608)) { *vtcm_rc = 4001; SC3_INIT_FAIL(SC3_STAGE_VTCM_NEED); }
    }
    /* power votes (burst set proven in earlier probes) */
    pw = sc3_power_vote(c, SC3_POWER_OF(c->hdr));
    *power_rc = pw;
    /* VTCM acquire cacheable, hold for the whole session */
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
        HAP_compute_res_attr_set_release_callback(&attr, sc3_vtcm_release_cb, c);
        uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000);
        if (!rctx) { *vtcm_rc = 1001; SC3_INIT_FAIL(SC3_STAGE_VTCM_ACQ); }
        void *ptr = NULL; unsigned int psz = 0;
        if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &psz) != 0 || !ptr) {
            HAP_compute_res_release(rctx); *vtcm_rc = 1002; SC3_INIT_FAIL(SC3_STAGE_VTCM_ACQ);
        }
        int arc = HAP_compute_res_acquire_cached(rctx, 10000000);
        if (arc != 0) { *vtcm_rc = (uint32_t)(arc + 2000); HAP_compute_res_release(rctx); SC3_INIT_FAIL(SC3_STAGE_VTCM_ACQ); }
        if (need_eff > (uint64_t)psz) {
            *vtcm_rc = 4002; HAP_compute_res_release_cached(rctx);
            HAP_compute_res_release(rctx); SC3_INIT_FAIL(SC3_STAGE_VTCM_NEED);
        }
        c->vtcm_rctx = rctx; c->vtcm_base = (uint8_t *)ptr; c->vtcm_size = psz;
        *vtcm_base = (uint64_t)(uintptr_t)ptr; *vtcm_size = psz;
    }
    c->ringmem = memalign(128, gg_ring_sizeof(256));
    if (!c->ringmem) SC3_INIT_FAIL(SC3_STAGE_RINGMEM);
#ifdef SC3_P3_OPT
    c->ring = gg_ring_init(c->ringmem, 256);
#endif
#ifdef SC3_P3_POOL
    if (sc3_p3_pool_init(c) != 0) SC3_INIT_FAIL(SC3_STAGE_RINGMEM);
#endif
#ifdef SC3_M5_PREFILL
    {
        sc3_hmx_prefill_cfg_t hcfg;
        memset(&hcfg, 0, sizeof(hcfg));
        hcfg.rctx = c->vtcm_rctx;
        hcfg.vtcm_base = c->vtcm_base;
        hcfg.vtcm_size = c->vtcm_size;
        hcfg.n_hvx_threads = 6u;
        hcfg.manage_power = 0;
        if (sc3_hmx_prefill_init(&c->hmx_ctx, &hcfg) != 0 || !c->hmx_ctx) {
            *vtcm_rc = 4010;
            SC3_INIT_FAIL(SC3_STAGE_VTCM_ACQ);
        }
    }
#endif
    /* With the callback: nothing else here looks at the queue. The system of the X2 refuses a queue without one, the one of the 8 Elite takes it, and then no request was ever answered (2026-12-26) */
    int err = dspqueue_import(queue_id, sc3_packet_cb, sc3_error_cb, c, &c->queue);
    c->use_callbacks = 1;
    *import_rc = (uint32_t)err;
    if (err != 0) SC3_INIT_FAIL(SC3_STAGE_IMPORT);
    c->worker_tid32 = (uint32_t)qurt_thread_get_id();
    *worker_tid = c->worker_tid32;
    if (ma_complete_at_init) {
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(c->w_base + c->hdr->ma_arena_table_off),
                             (qurt_size_t)((c->n_w_arenas + c->n_s_arenas) * sizeof(struct sc3_arena)),
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
#ifdef SC3_SESSION_YIELD
    if (sc3_vtcm_give(c) != 0) { *vtcm_rc = 4020; SC3_INIT_FAIL(SC3_STAGE_VTCM_ACQ); }
#endif
    atomic_store(&c->ma_complete, ma_complete_at_init ? 1u : 0u);
    c->ma_power_rc = pw;
    *stage = ma_complete_at_init ? ((pw == 0) ? SC3_STAGE_OK : SC3_STAGE_DEGRADED) : SC3_STAGE_INCOMPLETE;
    FARF(ALWAYS, "sc3: init ok stage=%d import_rc=%u power_mask=0x%x vtcm=%p/%u worker=%u cb=%d w=%p/%llu s=%p/%llu need=%llu",
         *stage, *import_rc, pw, c->vtcm_base, c->vtcm_size, c->worker_tid32,
         c->use_callbacks, c->w_base, (unsigned long long)c->w_size,
         c->s_base, (unsigned long long)c->s_size, (unsigned long long)need_eff);
    return AEE_SUCCESS;
init_fail:
    *stage = fail_stage;
    FARF(ERROR, "sc3: init FAIL stage=%d import_rc=%u vtcm_rc=%u arena_rc=%u (cleaning up)",
         fail_stage, *import_rc, *vtcm_rc, *arena_rc);
    if (c->queue) { dspqueue_close(c->queue); c->queue = NULL; }
#ifdef SC3_M5_PREFILL
    if (c->hmx_ctx) { sc3_hmx_prefill_fini(c->hmx_ctx); c->hmx_ctx = NULL; }
#endif
#ifdef SC3_P3_POOL
    sc3_p3_pool_stop(c);
#endif
#ifdef SC3_PP_SMALL
    for (uint32_t i = 0; i < SC3_PP_KEEP_N; i++) { free(c->hc_keep[i]); c->hc_keep[i] = NULL; }
    for (uint32_t i = 0; i < sizeof c->tops / sizeof c->tops[0]; i++) { free(c->tops[i].at); c->tops[i].at = NULL; c->tops[i].ok = 0u; }
#endif
#ifdef SC3_QWEN4_GDN_LAZY
    if (c->gdn_lazy) { free(c->gdn_lazy); c->gdn_lazy = NULL; }
#ifdef SC3_PP_SMALL
    if (c->draft_eng) { free(c->draft_eng); c->draft_eng = NULL; }
    if (c->draft_conv) { free(c->draft_conv); c->draft_conv = NULL; }
    c->draft.n = 0u;
#endif
#ifdef SC3_DFLASH2
    if (c->df2) { free(c->df2); c->df2 = NULL; }
#endif
#ifdef SC3_TWO_STAGE
    if (c->ts) { free(c->ts); c->ts = NULL; } c->ts_k = 0u;
#endif
#if defined(SC3_QWEN4_FA_ROWS) && defined(SC3_QWEN4_AHEAD)
    sc3_fak_free(c);
#ifdef SC3_QWEN4_FA_TILES
    for (uint32_t i = 0; i < SC3_QSA_ATTN_LAYERS; i++) sc3_fat_free(c, i);
#endif
#endif
#endif
    if (c->ringmem) { free(c->ringmem); c->ringmem = NULL; }
    if (c->vtcm_rctx) {
#ifdef SC3_SESSION_YIELD
        if (!c->vtcm_away)
#endif
        HAP_compute_res_release_cached(c->vtcm_rctx);
        HAP_compute_res_release(c->vtcm_rctx);
        c->vtcm_rctx = 0;
    }
    for (uint32_t ai = 0; ai < c->n_w_arenas + c->n_s_arenas; ai++) sc3_ma_unmap_entry(c, ai);
    c->s_base = NULL; c->w_base = NULL;
    c->w_base = NULL;
#if (__HEXAGON_ARCH__ >= 79)
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_DCVS_v3; rq.dcvs_v3.set_dcvs_enable=TRUE; rq.dcvs_v3.dcvs_enable=TRUE; HAP_power_set((void*)c,&rq); }
#endif
    free(c);
    h->ctx = NULL;
    return AEE_SUCCESS;
    #undef SC3_INIT_FAIL
}

#else
AEEResult engine_iface_session_init_ma(remote_handle64 handle, uint64_t queue_id,
                                    uint32_t nth,
                                    uint32_t w0_fd, uint64_t w0_size,
                                    uint32_t w1_fd, uint64_t w1_size,
                                    uint32_t w2_fd, uint64_t w2_size,
                                    uint32_t w3_fd, uint64_t w3_size,
                                    uint32_t w4_fd, uint64_t w4_size,
                                    uint32_t w5_fd, uint64_t w5_size,
                                    uint32_t w6_fd, uint64_t w6_size,
                                    uint32_t w7_fd, uint64_t w7_size,
                                    uint32_t s_fd, uint64_t s_size,
                                    int32_t *stage, uint32_t *import_rc,
                                    uint32_t *power_rc, uint32_t *vtcm_rc,
                                    uint32_t *arena_rc, uint32_t *worker_tid,
                                    uint64_t *vtcm_base, uint32_t *vtcm_size,
                                    uint64_t *w_va, uint64_t *s_va)
{
    (void)handle; (void)queue_id; (void)nth;
    (void)w0_fd; (void)w0_size; (void)w1_fd; (void)w1_size;
    (void)w2_fd; (void)w2_size; (void)w3_fd; (void)w3_size;
    (void)w4_fd; (void)w4_size; (void)w5_fd; (void)w5_size;
    (void)w6_fd; (void)w6_size; (void)w7_fd; (void)w7_size;
    (void)s_fd; (void)s_size;
    *stage = SC3_STAGE_SIZE; *import_rc = 0; *power_rc = 0; *vtcm_rc = 0;
    *arena_rc = 9001; *worker_tid = 0; *vtcm_base = 0; *vtcm_size = 0;
    *w_va = 0; *s_va = 0;
    return AEE_EFAILED;
}
#endif


AEEResult engine_iface_session_add_arenas(remote_handle64 handle,
                                          uint32_t first_tab_idx, uint32_t n_batch,
                                          uint32_t a0_fd, uint64_t a0_size,
                                          uint32_t a1_fd, uint64_t a1_size,
                                          uint32_t a2_fd, uint64_t a2_size,
                                          uint32_t a3_fd, uint64_t a3_size,
                                          uint32_t a4_fd, uint64_t a4_size,
                                          uint32_t a5_fd, uint64_t a5_size,
                                          uint32_t a6_fd, uint64_t a6_size,
                                          uint32_t a7_fd, uint64_t a7_size,
                                          int32_t *stage, uint32_t *arena_rc,
                                          uint64_t *va_first)
{
#if defined(SC3_MULTI_ARENA) && defined(SC3_MULTI_PD_EXTVA)
    struct sc3_handle *h = (struct sc3_handle *)handle;
    *stage = 0; *arena_rc = 0; *va_first = 0;
    if (!h || !h->ctx) return AEE_EBADPARM;
    struct sc3_ctx *c = h->ctx;
    const uint32_t fds[8] = { a0_fd, a1_fd, a2_fd, a3_fd, a4_fd, a5_fd, a6_fd, a7_fd };
    const uint64_t szs[8] = { a0_size, a1_size, a2_size, a3_size, a4_size, a5_size, a6_size, a7_size };
    uint32_t n_tot = c->n_w_arenas + c->n_s_arenas;
    if (atomic_load(&c->ma_complete)) { *stage = SC3_STAGE_SIZE; *arena_rc = 9102; return AEE_SUCCESS; }
    if (atomic_load(&c->ma_dispatched)) { *stage = SC3_STAGE_SIZE; *arena_rc = 9103; return AEE_SUCCESS; }
    if (n_batch == 0 || n_batch > 8u) { *stage = SC3_STAGE_SIZE; *arena_rc = 9104; return AEE_SUCCESS; }
    if (first_tab_idx != c->n_mapped) { *stage = SC3_STAGE_SIZE; *arena_rc = 9105; return AEE_SUCCESS; }
    struct sc3_arena *tab = (struct sc3_arena *)(c->w_base + c->hdr->ma_arena_table_off);
    for (uint32_t k = 0; k < n_batch; k++) {
        uint32_t idx = first_tab_idx + k;
        if (idx >= n_tot) { *stage = SC3_STAGE_SIZE; *arena_rc = 9106; return AEE_SUCCESS; }
        if (fds[k] == 0 || szs[k] == 0 || szs[k] != tab[idx].size) {
            *stage = SC3_STAGE_SIZE; *arena_rc = 9107u + idx; return AEE_SUCCESS;
        }
        uint32_t sub = sc3_ma_map_entry(c, tab, idx, fds[k], szs[k], c->n_w_arenas);
        if (sub) { *stage = SC3_STAGE_MAP; *arena_rc = sub; return AEE_SUCCESS; }
        tab[idx].va = c->arena_va64[idx];
        if (idx >= c->n_w_arenas) {
            uint32_t sj = idx - c->n_w_arenas;
            c->s_bases[sj] = c->arena_base[idx];
            if (!sj) c->s_base = c->arena_base[idx];
        }
        c->n_mapped++;
        if (!k) *va_first = c->arena_va64[idx];
    }
    if (c->n_mapped >= n_tot) {
        uint32_t arc = 0;
        int32_t st = sc3_ma_stage48(c, (uint64_t)c->hdr->s_size, &arc);
        if (st) { *stage = st; *arena_rc = arc; return AEE_SUCCESS; }
        /* r2 fix5: flush DSP-filled VA table in arena0 so the host
         * reads it immediately (no stale-cache zeros). */
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(c->w_base + c->hdr->ma_arena_table_off),
                             (qurt_size_t)(n_tot * sizeof(struct sc3_arena)),
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        atomic_store(&c->ma_complete, 1);
        *stage = c->ma_power_rc ? SC3_STAGE_DEGRADED : SC3_STAGE_OK;
    } else {
        *stage = SC3_STAGE_INCOMPLETE;
    }
    return AEE_SUCCESS;
#else
    (void)handle; (void)first_tab_idx; (void)n_batch;
    (void)a0_fd; (void)a0_size; (void)a1_fd; (void)a1_size;
    (void)a2_fd; (void)a2_size; (void)a3_fd; (void)a3_size;
    (void)a4_fd; (void)a4_size; (void)a5_fd; (void)a5_size;
    (void)a6_fd; (void)a6_size; (void)a7_fd; (void)a7_size;
    *stage = SC3_STAGE_SIZE; *arena_rc = 9101; *va_first = 0;
    return AEE_EFAILED;
#endif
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
    struct sc3_handle *h = (struct sc3_handle *)handle;
    if (!h || !h->ctx) return AEE_EBADPARM;
    struct sc3_ctx *c = h->ctx;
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

AEEResult engine_iface_session_stop(remote_handle64 handle, int32_t *stop_rc,
                                    uint32_t *close_rc, uint32_t *join_rc,
                                    uint64_t *packets_seen)
{
    struct sc3_handle *h = (struct sc3_handle *)handle;
    int32_t st = 0; uint32_t crc = 0, jrc = 0;
    *stop_rc = 0; *close_rc = 0; *join_rc = 0; *packets_seen = 0;
    if (!h || !h->ctx) return AEE_EBADPARM;
    struct sc3_ctx *c = h->ctx;
    atomic_store(&c->killed, 1);
    /* callback mode: wait bounded for the quit-driven drain exit */
    for (int i = 0; i < 20000 && !atomic_load(&c->exited); i++) qurt_sleep(100);
    if (!atomic_load(&c->exited)) {
        /* skip ALL frees: ctx retained wedged-safe */
        *packets_seen = atomic_load(&c->packets_seen);
        FARF(ERROR, "sc3: stop st31 packet_exited=0 (SKIP all frees)");
        *stop_rc = 31; *close_rc = crc; *join_rc = jrc;
        return AEE_SUCCESS;
    }
    if (c->queue) { crc = (uint32_t)dspqueue_close(c->queue); c->queue = NULL; }
#ifdef SC3_M5_PREFILL
    if (c->hmx_ctx) { sc3_hmx_prefill_fini(c->hmx_ctx); c->hmx_ctx = NULL; }
#endif
#ifdef SC3_P3_POOL
    sc3_p3_pool_stop(c);
#endif
#ifdef SC3_PP_SMALL
    for (uint32_t i = 0; i < SC3_PP_KEEP_N; i++) { free(c->hc_keep[i]); c->hc_keep[i] = NULL; }
    for (uint32_t i = 0; i < sizeof c->tops / sizeof c->tops[0]; i++) { free(c->tops[i].at); c->tops[i].at = NULL; c->tops[i].ok = 0u; }
#endif
#ifdef SC3_QWEN4_GDN_LAZY
    if (c->gdn_lazy) { free(c->gdn_lazy); c->gdn_lazy = NULL; }
#ifdef SC3_PP_SMALL
    if (c->draft_eng) { free(c->draft_eng); c->draft_eng = NULL; }
    if (c->draft_conv) { free(c->draft_conv); c->draft_conv = NULL; }
    c->draft.n = 0u;
#endif
#ifdef SC3_DFLASH2
    if (c->df2) { free(c->df2); c->df2 = NULL; }
#endif
#ifdef SC3_TWO_STAGE
    if (c->ts) { free(c->ts); c->ts = NULL; } c->ts_k = 0u;
#endif
#if defined(SC3_QWEN4_FA_ROWS) && defined(SC3_QWEN4_AHEAD)
    sc3_fak_free(c);
#ifdef SC3_QWEN4_FA_TILES
    for (uint32_t i = 0; i < SC3_QSA_ATTN_LAYERS; i++) sc3_fat_free(c, i);
#endif
#endif
#endif
    if (c->ringmem) { free(c->ringmem); c->ringmem = NULL; }
#ifdef SC3_MULTI_ARENA
    if (c->n_w_arenas + c->n_s_arenas) {
        for (uint32_t ai = 0; ai < c->n_w_arenas + c->n_s_arenas; ai++) sc3_ma_unmap_entry(c, ai);
        c->s_base = NULL; c->w_base = NULL;
    } else {
        if (c->s_base) { HAP_munmap2(c->s_base, (size_t)c->s_size); c->s_base = NULL; }
        if (c->w_base) { HAP_munmap2(c->w_base, (size_t)c->w_size); c->w_base = NULL; }
    }
#else
    if (c->s_base) { HAP_munmap2(c->s_base, (size_t)c->s_size); c->s_base = NULL; }
    if (c->w_base) { HAP_munmap2(c->w_base, (size_t)c->w_size); c->w_base = NULL; }
#endif
    if (c->vtcm_rctx) {
#ifdef SC3_SESSION_YIELD
        if (!c->vtcm_away)
#endif
        HAP_compute_res_release_cached(c->vtcm_rctx);
        HAP_compute_res_release(c->vtcm_rctx);
        c->vtcm_rctx = 0;
    }
#if (__HEXAGON_ARCH__ >= 79)
    { HAP_power_request_t rq; memset(&rq,0,sizeof(rq)); rq.type=HAP_power_set_DCVS_v3; rq.dcvs_v3.set_dcvs_enable=TRUE; rq.dcvs_v3.dcvs_enable=TRUE; HAP_power_set((void*)c,&rq); }
#endif
    *packets_seen = atomic_load(&c->packets_seen);
    FARF(ALWAYS, "sc3: stop rc=%d close=%u join=%u packets=%llu tokens=%llu bad=%llu guard=%llu fault=%llu",
         st, crc, jrc, (unsigned long long)atomic_load(&c->packets_seen),
         (unsigned long long)atomic_load(&c->tokens_computed), (unsigned long long)atomic_load(&c->bad_packets),
         (unsigned long long)atomic_load(&c->guard_refusals), (unsigned long long)atomic_load(&c->fault_packets));
    free(c);
    h->ctx = NULL;
    *stop_rc = st; *close_rc = crc; *join_rc = jrc;
    return AEE_SUCCESS;
}

AEEResult engine_iface_close(remote_handle64 handle) {
    struct sc3_handle *h = (struct sc3_handle *)handle;
    if (!h) return AEE_EBADPARM;
    if (h->ctx) {
        struct sc3_ctx *c = h->ctx;
        FARF(ERROR, "sc3: close with live ctx (session_stop skipped)");
        atomic_store(&c->killed, 1);
        for (int i = 0; i < 20000 && !atomic_load(&c->exited); i++) qurt_sleep(100);
        if (!atomic_load(&c->exited)) {
            FARF(ERROR, "sc3: close packet_exited=0 (ctx NOT freed)");
            return AEE_EFAILED;
        }
        if (c->queue) { dspqueue_close(c->queue); c->queue = NULL; }
        if (c->ringmem) { free(c->ringmem); c->ringmem = NULL; }
    #ifdef SC3_MULTI_ARENA
    if (c->n_w_arenas + c->n_s_arenas) {
        for (uint32_t ai = 0; ai < c->n_w_arenas + c->n_s_arenas; ai++) sc3_ma_unmap_entry(c, ai);
        c->s_base = NULL; c->w_base = NULL;
    } else {
        if (c->s_base) { HAP_munmap2(c->s_base, (size_t)c->s_size); c->s_base = NULL; }
        if (c->w_base) { HAP_munmap2(c->w_base, (size_t)c->w_size); c->w_base = NULL; }
    }
#else
        if (c->s_base) { HAP_munmap2(c->s_base, (size_t)c->s_size); c->s_base = NULL; }
        if (c->w_base) { HAP_munmap2(c->w_base, (size_t)c->w_size); c->w_base = NULL; }
#endif
        if (c->vtcm_rctx) {
#ifdef SC3_SESSION_YIELD
            if (!c->vtcm_away)
#endif
            HAP_compute_res_release_cached(c->vtcm_rctx);
            HAP_compute_res_release(c->vtcm_rctx);
            c->vtcm_rctx = 0;
        }
        free(c); h->ctx = NULL;
    }
    free(h);
    return AEE_SUCCESS;
}
