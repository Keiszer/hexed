#ifndef SC3_MOE_ANY_H
#define SC3_MOE_ANY_H
/* A mixture-of-experts block of any size that fits (SC3_MOE_ANY, default OFF).
 *
 * sc3_qwen4_moe_pool.c and sc3_qwen4_moe_opt.c are written for Quasar's sizes (256 experts, 8 used, widths 2048 and 512).
 * Here every size comes from the layer's matrices and its table entry, and the memory map is laid out for them:
 *   experts 1..512, used 1..32, model width and expert width multiples of 256 up to 4096,
 *   a shared expert of its own width, with or without a gate vector, or none.
 * Weights are in the loader's formats, 32-row strips back to back. The expert weights are a softmax over all experts,
 * renormalized over the ones used, as in sc3_moe_route.h.
 *
 * With Quasar's sizes the sums are the ones of sc3_qwen4_moe_pool.c, in the same order.
 * sc3_moe_any.c is built with -fno-lto, like sc3_quasar_kern.c. */
#include <stdatomic.h>
#include <stdint.h>
#include "gemv_kernels.h"
#include "sc3_quasar_kern.h"

#define SC3_MOEA_TOPK   32u
#define SC3_MOEA_NEXP   512u /* the answer area holds the ids 2048 bytes after the logits */
#define SC3_MOEA_WIDTH  4096u
#ifdef SC3_STEPS
#define SC3_MOEA_FFN    8192u /* the most an expert may be wide */
#define SC3_MOEA_STREAM 8192u /* and the residual */
#else
#define SC3_MOEA_FFN    SC3_MOEA_WIDTH
#define SC3_MOEA_STREAM SC3_MOEA_WIDTH
#endif
#define SC3_MOEA_VTCM   0x800000u /* what a session acquires; startup checks run before it has it */
/* matrices of a layer, in the order of struct sc3_moe_layer */
enum { SC3_MOEA_ROUTER = 0, SC3_MOEA_GATE, SC3_MOEA_UP, SC3_MOEA_DOWN, SC3_MOEA_SH_GATE, SC3_MOEA_SH_UP, SC3_MOEA_SH_DOWN };
/* phases; every thread finishes one before any starts the next */
enum { SC3_MOEA_PH_ROUTER0 = 16, SC3_MOEA_PH_ROUTER, SC3_MOEA_PH_STAGE, SC3_MOEA_PH_GU, SC3_MOEA_PH_SWIGLU, SC3_MOEA_PH_DOWN, SC3_MOEA_PH_CANCEL, SC3_MOEA_PH_ALL };
/* PH_ALL (SC3_STEPS): STAGE to DOWN in one go, without a shared expert. The first weights load while the inputs are staged, down's while the products are formed; the threads meet three times inside. The same results. Before it: sc3_moea_all */
/* why a layer is refused */
enum { SC3_MOEA_OK = 0, SC3_MOEA_E_EXPERTS, SC3_MOEA_E_USED, SC3_MOEA_E_WIDTH, SC3_MOEA_E_FFN, SC3_MOEA_E_SHARED, SC3_MOEA_E_FORMAT, SC3_MOEA_E_ROUTER, SC3_MOEA_E_FIT };

struct sc3_moea_size { uint32_t n_experts, topk, D, FF, SH; uint32_t mode[7]; }; /* SH 0: no shared expert */
struct sc3_moea_map {
    uint32_t slot_t, slot, depth;   /* per thread; bytes of one slot; slots per thread */
    uint32_t act_x[7];              /* staged x of each role that reads it; equal formats share one */
    uint32_t act_h, act_h_step, act_sh; /* staged hidden values */
    uint32_t gu, need;              /* gate then up, FF floats each, per used expert; then the shared ones */
};
#ifdef SC3_STEPS
/* The choice of experts as the beginning of SC3_MOEA_PH_ALL: the router times its input, shared by all threads, then one of them calls pick, which fills gate, up, down and wgt of the job */
#define SC3_MOEA_SCORES(n) ((n) + 32u * SC3_QK_NT * SC3_QK_NT) /* floats at `scores`: pieces of rows stand there before they are added up */
struct sc3_moea_choice {
    int (*pick)(void *u); void *u;       /* pick NULL: they are filled already. 0 or negative; on whichever thread is the last */
    uint64_t w; uint32_t mode, n;        /* the router: n rows, a multiple of 32, [D] */
    const __fp16 *xh; float *x, *scores; /* its input in halves, which the threads widen to x [D]; xh NULL: x is the job's. scores [SC3_MOEA_SCORES(n)]. All 128-byte aligned */
    uint32_t cut, at, room, unit;        /* sc3_moea_choice_plan: the pieces a strip is cut into; in VTCM the staged input at 0, thread t's pieces from at + t room on, unit bytes apart */
};
#endif
struct sc3_moea {
    uint32_t phase;
    atomic_uint next;
    struct sc3_moea_size z;
    struct sc3_moea_map m;
    uint8_t *vtcm;
    uint64_t router, sh_gate, sh_up, sh_down;                                    /* 64-bit weight addresses */
    uint64_t gate[SC3_MOEA_TOPK], up[SC3_MOEA_TOPK], down[SC3_MOEA_TOPK];
    float wgt[SC3_MOEA_TOPK];
    const float *x, *gate_vec;      /* [D]; gate_vec NULL: the shared expert counts fully */
    float *logits, *out;            /* [n_experts rounded up to 32], [D]; 128-byte aligned */
#ifdef SC3_STEPS
    uint32_t act; /* of the gate, SC3_ACT_*; 0: SiLU */
#ifdef SC3_STEPS_MULTI
    uint32_t bare;      /* 1: no gates, only up and down; act 3 (SC3_ACT_RELU2) of up x by itself. gate and mode[SC3_MOEA_GATE] are those of up. Only with sc3_moea_all */
#endif
    atomic_int err; atomic_uint met[5]; uint64_t t[6]; /* the first error; threads that arrived at each meeting; when the last thread was through STAGE, GU, SWIGLU, DOWN, and the router's matrix and the choice, in ticks */
    uint32_t single;    /* 1, for tests: strips that end inside a vector one a transfer, as before */
    uint32_t own;       /* rows of gate and up that are not padding, a multiple of 32; 0: all. The others are zeros, which nobody loads */
    const __fp16 *xh;   /* NULL, or x in halves: the threads widen it to x */
    struct sc3_moea_choice ch;
#endif
    float dot, g;                   /* g: set by the caller between GU and DOWN */
};
/* 0 and the map, or SC3_MOEA_E_*. */
int sc3_moea_plan(const struct sc3_moea_size *z, uint32_t vtcm_size, struct sc3_moea_map *m);
/* One thread's share of j->phase. Caller holds HVX. 0 or negative; the thread's transfers are finished either way, except
 * after ROUTER0: once all threads returned 0 from it they run ROUTER, otherwise CANCEL. */
int sc3_moea_worker(struct sc3_moea *j, dma_ring *r, uint32_t tid);
#ifdef SC3_STEPS
static inline void sc3_moea_all(struct sc3_moea *j) { j->phase = SC3_MOEA_PH_ALL; atomic_store(&j->next, 0u); atomic_store(&j->err, 0); for (int i = 0; i < 5; i++) atomic_store(&j->met[i], 0u); }
int sc3_moea_choice_plan(struct sc3_moea *j); /* after sc3_moea_plan, with w, mode and n of j->ch: 0, or -77: the choice cannot be made in there */
/* Up to SC3_MATS matrices times the same x in one go (queries, keys, values and gates): the threads stream all their strips one after another instead of meeting after every matrix. The same results as sc3_qk_start and sc3_qk_finish */
#define SC3_MATS 6u
struct sc3_mats {
    uint8_t *vtcm; const float *x; uint32_t K, n;                                       /* the caller's; x [K] and every out 128-byte aligned */
    struct { uint64_t w; float *out; uint32_t mode, R, act; } m[SC3_MATS];              /* R a multiple of 32; act: the plan's, the staged x, one for equal formats */
    uint32_t slot, depth, slot_t; atomic_uint met; atomic_int err;
#ifdef SC3_STEPS_AHEAD
    struct { uint32_t sent, at; } early[SC3_POOL_THREADS]; /* sc3_mats_ahead: transfers a thread has queued before the job, and one; its queue's end then. The plan clears both */
#endif
};
int sc3_mats_plan(struct sc3_mats *o, uint32_t vtcm_size); /* 0, or -77: not in one go. Before every use */
#ifdef SC3_STEPS_AHEAD
/* Queues a thread's first weights of a planned job, once however often it is called; x need not be there yet. Until the thread runs sc3_mats_worker for that job, what else uses its queue takes its own transfers
 * and these out again, all of them, or uses none; and nobody writes to the job's memory. If the job is not to run after all, every thread empties its queue. Without HVX */
void sc3_mats_ahead(struct sc3_mats *o, dma_ring *r, uint32_t tid);
#endif
int sc3_mats_worker(struct sc3_mats *o, dma_ring *r, uint32_t tid); /* as sc3_moea_worker */
#endif
#endif
