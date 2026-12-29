#ifndef SC3_QWEN4_MOE_OPT_H
#define SC3_QWEN4_MOE_OPT_H
/* The MoE block of a layer in the loader's formats as one phase (SC3_QWEN4_MOE_OPT, default OFF).
 *
 * sc3_qwen4_moe_pool.c runs router, shared expert, experts, SwiGLU and down as five phases; at the end of each one all
 * threads stop and every transfer queue runs empty. Here each thread's queue stays filled: the shared expert's weights load
 * behind the router's, the chosen experts' as soon as the route is known, and the first down strips during SwiGLU. The
 * softmax is split over the threads. Every sum keeps its order, so results are bit-identical.
 *
 * sc3_qwen4_moe_opt.c is built with -fno-lto, like sc3_quasar_kern.c. */
#include "sc3_qwen4_moe_pool.h"
#define SC3_MOEO_ACT_R    ((SC3_MOEQ_VTCM_BYTES + 0xFFFu) & ~0xFFFu) /* the router's staged input, 256 KiB */
#define SC3_MOEO_SH       (SC3_MOEO_ACT_R + 0x40000u)                /* shared gate and up strips, 4 per thread */
#define SC3_MOEO_SH_SLOT  0x11000u
#define SC3_MOEO_VTCM     (SC3_MOEO_SH + 8u * 4u * SC3_MOEO_SH_SLOT)
enum { SC3_MOEO_STAGE = 0, SC3_MOEO_ROUTER, SC3_MOEO_EXP, SC3_MOEO_GU, SC3_MOEO_SWIGLU, SC3_MOEO_DOWN, SC3_MOEO_NSTEP };
#if defined SC3_TWINS && defined SC3_QWEN4_AHEAD /* shares by work (sc3_moeo_by_work): only where threads carry two shares. In a library for eight threads it would be code that never runs and moves the rest (v81: sc3_moeo_step 6.6 -> 9.3 KB) */
#define SC3_MOEO_BY_WORK
#define SC3_MOEO_ITEMS 56u /* pieces of one share, at most */
#else
#define SC3_MOEO_ITEMS (3u * SC3_MOEP_TOPK + 3u)
#endif
#ifdef SC3_QWEN4_MOE_STREAM
extern uint32_t sc3_moeo_even; /* see sc3_qwen4_moe_opt.c */
#endif
struct sc3_moeo {
    struct sc3_moep_job *j;
    float *probs;                      /* [256] scratch, 128-aligned */
    int (*route)(void *ctx);           /* thread 7, after EXP: picks the experts and fills j->wgt, gate, up, down */
    void *ctx;
    atomic_int err;                    /* the first error */
    atomic_uint routed;                /* 1 done, 2 failed */
    atomic_uint arrived[SC3_MOEO_NSTEP], open[SC3_MOEO_NSTEP];
    int stop[SC3_MOEO_NSTEP];          /* err as the last thread to arrive saw it: the same answer for all */
#ifdef SC3_QWEN4_MOE_STREAM
    /* Whole shares instead of strips (SC3_QWEN4_MOE_STREAM, default OFF, needs SC3_QWEN4_MOE_LEAN): a thread's two strips of a matrix come in one transfer, up to
     * eight are under way as its slots allow, and nobody stops between the experts' gate and up and their down: each thread takes its own 64 rows through SwiGLU, the last of
     * a block's four threads rounds the block, and down waits only for the expert it is about to read. Same bits as without. */
    atomic_uint rows[SC3_MOEP_TOPK + 1u][2], ready[SC3_MOEP_TOPK + 1u]; /* threads done with a block of 256 rows; blocks rounded */
#endif
#ifdef SC3_QWEN4_AHEAD
    int (*then)(void *arg, dma_ring *r, uint32_t tid); /* called by every thread when its last share is queued, or NULL. 0 or an error */
    void *then_arg;
    int (*first)(void *arg, dma_ring *r, uint32_t tid); /* with then: queues the first pieces of what comes next, behind the shared expert's shares, for the time until the route is known; or NULL. How many, or below 0 */
    int (*more)(void *arg, dma_ring *r, uint32_t tid); /* with then: queues one piece of what comes next, or NULL. 1; 0 when there is none left; below 0 an error. Called behind an own share when the
                                                        * transfers before it had all arrived: the calculation is the slower side then, and memory would stand still */
    uint8_t extra[SC3_MOEP_NTH][SC3_MOEO_ITEMS + 1u]; /* pieces of it that a thread has queued before its share i */
#endif
};
int sc3_moeo_ok(const struct sc3_moep_job *j, uint32_t vtcm_size);
#if defined(SC3_QWEN4_MOE_STREAM) && defined(SC3_MOEO_BY_WORK)
/* Eight equal shares on five or six threads (SC3_TWINS): some threads carry two, and all wait for those. Here the pieces are dealt out so that every THREAD has the same work: 64 rows of an expert's gate and up go to
 * whoever has the least so far, and the rows of down are cut in proportion. Each row is still summed in the same order, so the bits stay. thread: which thread carries each share; NULL: equal shares, as before.
 * AYN Odin 3 Portal (v79, IQ2_XXS, 2026-12-27), 300 tokens after 9,371, four starts each in turns: 45.2 -> 43.5 ms a token on five threads, 43.9 on six; scores of 40 tokens byte-equal.
 * Only while nobody works. 0, or -1 if it does not go up (then equal shares) */
int sc3_moeo_by_work(const uint8_t *thread);
#endif
void sc3_moeo_reset(struct sc3_moeo *o); /* before the threads start */
/* One thread's whole share. Caller holds HVX. 0 or the first error of any thread; the ring is empty afterwards. */
int sc3_moeo_run(struct sc3_moeo *o, dma_ring *r, uint32_t tid);
/* One step, for tests that run the threads one after another; every thread finishes a step before any starts the next. */
int sc3_moeo_step(struct sc3_moeo *o, dma_ring *r, uint32_t tid, uint32_t step);
int sc3_moeo_drain(dma_ring *r);
#ifdef SC3_QWEN4_AHEAD
int sc3_moeo_stream_ok(const struct sc3_moep_job *j, uint32_t vtcm_size); /* these formats go by whole shares: only then router_at and then are used */
#endif
#ifdef SC3_QK_PROF
extern uint64_t sc3_moeo_pf[8][8][4]; /* [thread][step]: cycles of work, of that waiting for transfers, waiting for the others, of the work in weight kernels */
#endif
/* sc3_moe_route_row for n = 256, k = 8 from the probabilities EXP left: same ids, weights and result code. */
int sc3_moeo_select(const float *probs, uint32_t *ids, float *weights);
#ifdef SC3_QWEN4_MOE_LEAN
/* The route from the 256 logits (128-aligned) in one go, with vectors: the eight largest, equal ones by index, and their softmax over the eight, which is what
 * sc3_moe_route_row's weights come to. Same ids unless two logits round to the same probability; weights equal to a few units in the last place.
 * It replaces the step EXP. */
int sc3_moeo_pick(const float *logits, uint32_t *ids, float *weights);
#endif
#endif
