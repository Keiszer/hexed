#ifndef SC3_PP_KIND0
#define SC3_PP_KIND0 48u
#endif
/* What the engine's code around the batched MoE block needs, for engine.sh. */
#include <semaphore.h>
#include <time.h>
#include <errno.h>
#include "sc3_session_layout.h"
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_P3_NWORKERS
#define SC3_P3_NWORKERS 7u
#define QURT_HVX_MODE_128B 0
struct sc3_p3_job { uint32_t job_kind; }; struct sc3_ctx; struct sc3_p3_worker { struct sc3_ctx *c; uint32_t idx; dma_ring *ring; };
struct sc3_ctx { struct sc3_ppm ppm; uint64_t pp_ticks[8][SC3_PPM_T_N]; struct sc3_header *hdr; uint32_t pp_awake, pp_opt; uint8_t *s_base, *w_base, *arena_base[4], *vtcm_base; uint64_t s_size; uint32_t vtcm_size, vtcm_rctx, nth, pool_created, last_act_mode; dma_ring *ring; struct sc3_p3_job p3_job;
    atomic_uint pool_done, pool_gen, pool_active, pool_abort, pool_exited, pool_hvx_locked, guard_refusals, bad_packets, gemv_calls, gemv_bad; atomic_int pool_bad; sem_t pool_go[7]; struct sc3_p3_worker pool_workers[7]; };
static struct sc3_ctx ctx;
static atomic_int flushed; /* the data cache since the last block */
typedef uintptr_t qurt_addr_t; enum { QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL = 1, QURT_MEM_DCACHE };
static int qurt_mem_cache_clean(qurt_addr_t a, uint32_t n, int op, int type) { if (op == QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL && type == QURT_MEM_DCACHE) atomic_store(&flushed, 1); return 0; }
