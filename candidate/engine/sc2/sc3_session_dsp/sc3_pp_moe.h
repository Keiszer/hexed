#ifndef SC3_PP_MOE_H
#define SC3_PP_MOE_H
/* The MoE block for a whole batch of prompt tokens on the matrix unit (SC3_PP_BATCH, default OFF).
 *
 * All tokens are routed first and sorted by expert. Then every expert's weights are loaded and decoded once and multiplied with all of its
 * tokens, up to 256 rows a pass; the shared expert runs through the same path as one more expert that every token chose. Results are kept
 * in expert order and added up per token at the end, in the order of the token's ranks, so they do not depend on the order of the experts.
 *
 * Threads 0 to 6 (HVX, one DMA ring each) work through one fixed list of tasks, each its own share of every task; thread 7 only drives HMX.
 * A task waits for a number of finished tasks or multiplications, always of earlier ones, so the threads cannot block each other.
 * Inputs come by DMA straight into the activation buffer, up to two passes ahead, and are turned into tiles in place; results go out and come
 * back for the sum by DMA too. The caller must have written back and dropped the cached x and rows before (sc3_pp_moe_run flushes the cache).
 * Weights pass through VTCM in 512 KiB chunks of fp16 tiles; decoding runs ahead of the matrix unit. Results are fp16: close to, not equal
 * to, one token at a time. */
#include <stdatomic.h>
#include "sc3_quasar_kern.h"
#include "sc3_pp_vec.h"
#define SC3_PPM_HVX   SC3_PP_VEC
#define SC3_PPM_ROWS  256u  /* tokens per pass */
#define SC3_PPM_TOPK  8u
#define SC3_PPM_K     2048u
#define SC3_PPM_H     512u
#define SC3_PPM_MAX_M 16384u
#define SC3_PPM_MAX_E 256u
#define SC3_PPM_ENT   (SC3_PPM_TOPK + 1u) /* results per token: the experts by rank, then the shared expert */
#define SC3_PPM_NF    6u    /* decoded chunks */
#define SC3_PPM_NRAW  4u    /* stored chunks */
/* VTCM */
#define SC3_PPM_ACT   0u
#define SC3_PPM_ACT_B 0x100000u
#define SC3_PPM_G     0x200000u
#define SC3_PPM_U     0x240000u
#define SC3_PPM_HID   0x280000u
#define SC3_PPM_OUT   0x2C0000u /* 4 parts of the down result */
#define SC3_PPM_OUT_B 0x40000u
#define SC3_PPM_F16   0x3C0000u
#define SC3_PPM_F16_B 0x80000u
#define SC3_PPM_RAW   (SC3_PPM_F16 + SC3_PPM_NF * SC3_PPM_F16_B)
#define SC3_PPM_RAW_B 278528u   /* 256 tiles of the widest format, Q8_0 */
#define SC3_PPM_SCL   (SC3_PPM_RAW + SC3_PPM_NRAW * SC3_PPM_RAW_B)
#define SC3_PPM_TAB   (SC3_PPM_SCL + 256u)  /* the gate table */
#define SC3_PPM_SLOT  (SC3_PPM_SCL + 1024u) /* 2 a thread: rows of a quarter of a result, on their way out */
#define SC3_PPM_SLOTS 2u
#define SC3_PPM_SLOT_R 12u     /* rows, even: a thread's share of up to 84 tokens, so one transfer is enough for most passes */
#define SC3_PPM_SLOT_B (SC3_PPM_SLOT_R * 1024u)
#define SC3_PPM_VTCM  (SC3_PPM_SLOT + 7u * SC3_PPM_SLOTS * SC3_PPM_SLOT_B)
#define SC3_PPM_SUMS  8u       /* while adding up, from the start of the map: tokens of a group; a thread has room for two groups */
#define SC3_PPM_SUM_B 36864u
/* while routing, behind the activations: the router decoded, stored, and two passes of scores */
#define SC3_PPM_RW    0x200000u
#define SC3_PPM_RWRAW 0x300000u
#define SC3_PPM_LOG   0x400000u
#define SC3_PPM_LOG_B 0x20000u
#define SC3_PPM_GV    0x440000u /* a copy of the shared expert's gate a thread, 4 KiB each */
#ifdef SC3_PP_INT /* a layer in integers (sc3_pp_moe_int.inc) has other things in the decoded chunks' place, and the inputs in 16 bits on their way out while routing */
#define SC3_PPM_NFI   12u     /* all of an expert, so that its next pass finds its weights unpacked */
#ifndef SC3_PPM_ROWSI /* tests take fewer, for more passes an expert */
#define SC3_PPM_ROWSI 224u    /* tokens a pass: the rest of the second activation buffer holds scales and banks */
#endif
#define SC3_PPM_INT_B 0x40000u  /* a decoded chunk */
#define SC3_PPM_SW    (SC3_PPM_ACT_B + SC3_PPM_ROWSI * 4096u) /* the outputs' scales of the last experts, 96 strips each */
#define SC3_PPM_KEEP  4u       /* so many: unpacking is never further ahead of storing results */
#define SC3_PPM_BK    (SC3_PPM_SW + SC3_PPM_KEEP * 12288u) /* bias banks, 256 bytes a strip, 16 strips a chunk */
#define SC3_PPM_XQ    0x480000u /* 2 x 4 rows a thread */
_Static_assert(SC3_PPM_ROWSI % 32u == 0u && SC3_PPM_BK + SC3_PPM_NFI * 4096u <= 2u * SC3_PPM_ACT_B && SC3_PPM_F16 + SC3_PPM_NFI * SC3_PPM_INT_B <= SC3_PPM_RAW && SC3_PPM_XQ + 14u * 16384u <= SC3_PPM_RAW, "batched MoE map, integers");
#endif
_Static_assert(SC3_PPM_VTCM <= 0x800000u && 7u * 2u * SC3_PPM_SUMS * SC3_PPM_SUM_B <= SC3_PPM_VTCM && SC3_PPM_LOG + 2u * SC3_PPM_LOG_B <= SC3_PPM_GV && (SC3_PPM_RAW_B & 127u) == 0u, "batched MoE map");
/* A thread's transfers end in the order they were asked for, so a few rows of results wait for the stored chunk before them, and with 2 slots the thread waits, too. With integers a pass
 * has at most 224 tokens, which leaves the last 8 KB of every 64 KB of G, U, HID and OUT empty: 28 pieces. With them (deep) a thread has SC3_PPM_DEEP slots of 8 rows */
#ifdef SC3_PP_INT
#define SC3_PPM_DEEP   7u
#define SC3_PPM_DEEP_R 8u
_Static_assert(SC3_PPM_ROWSI <= 224u && SC3_PPM_U == SC3_PPM_G + 0x40000u && SC3_PPM_HID == SC3_PPM_U + 0x40000u && SC3_PPM_OUT == SC3_PPM_HID + 0x40000u && SC3_PPM_OUT_B == 0x40000u && 3u * SC3_PPM_DEEP_R <= SC3_PPM_SLOTS * SC3_PPM_SLOT_R, "slots in the gaps");
#else
#define SC3_PPM_DEEP   SC3_PPM_SLOTS
#endif
enum { SC3_PPM_GATE, SC3_PPM_UP, SC3_PPM_DOWN };
#define SC3_PPM_PROBS_B(M) ((M) > 4096u ? 2u * (M) : 8192u)
struct sc3_ppm_pass { uint32_t e, first, n, set; }; /* set: experts begun before this pass; passes of the same one follow each other */
struct sc3_ppm_ctr { _Alignas(128) atomic_uint v; };
struct sc3_ppm {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm;
    uint32_t M, n_exp;                    /* tokens, experts */
    uint32_t lean;                        /* 1: the shared expert's results replace x */
    uint32_t deep;                        /* 1: see SC3_PP_DEEP */
    uint32_t mode[2][3], router_mode;     /* [0] experts, [1] shared expert */
    uint64_t base[2][3], stride[3], router; /* addresses of the weights; stride: from one expert to the next */
    const float *gate_vec;                /* [2048], the shared expert's gate */
    const __fp16 *x;                      /* [M][2048]; SC3_PP_INT: used up */
    __fp16 *y;                            /* [M][2048] */
    __fp16 *rows;                         /* scratch [9 M][2048] */
    uint32_t *list, *where;               /* scratch [9 M] each */
    uint32_t *ids; float *wgt;            /* [M][8] each: the choice, for the caller too */
    float *shw;                           /* scratch [M] */
    float *probs;                         /* scratch, SC3_PPM_PROBS_B(M) bytes: [7][256]; with SC3_PP_INT afterwards the tokens' factors, u16[M] */
    struct sc3_ppm_pass *pass;            /* scratch [SC3_PPM_MAX_PASS(M)] */
    /* state */
#ifdef SC3_PP_INT
    uint32_t ints, ord[2], nf; uint16_t *xs, hs[SC3_PPM_KEEP][SC3_PPM_ROWS]; /* set by reset; xs [M], in probs: with ints x is overwritten */
#endif
    uint32_t np;
    struct { dma_ring *r; uint32_t k; } load[SC3_PPM_NRAW]; /* the transfer of the chunk that ask names: any thread may look whether it is done */
    atomic_int err;
    struct sc3_ppm_ctr prog[SC3_PP_VEC_MOST], hmx, raw[SC3_PPM_NRAW], ask[SC3_PPM_NRAW], rw, land[2], sort[3]; /* sort: threads that have counted their tokens, the plan is there, threads that have placed theirs; land: threads whose inputs are there, over all passes of a buffer */
    struct { _Alignas(128) uint32_t seq, sub, pushed, popped, in[2], wq, slot, out[SC3_PPM_DEEP];
#ifdef SC3_PP_PROF
        uint32_t why; uint64_t dma; /* why a decoding step waits: SC3_PPM_WHY_*; ticks spent waiting for transfers inside steps */
#endif
    } th[SC3_PP_VEC_MOST + 1u]; /* transfers are counted; in, wq, out: up to which one an input, a chunk, a slot is done */
};
#ifdef SC3_PP_INT
#define SC3_PPM_MAX_PASS(M) (SC3_PPM_MAX_E + 1u + (M) * SC3_PPM_ENT / SC3_PPM_ROWSI + 1u)
#else
#define SC3_PPM_MAX_PASS(M) (SC3_PPM_MAX_E + 1u + (M) * SC3_PPM_ENT / SC3_PPM_ROWS + 1u)
#endif
int sc3_ppm_ok(const struct sc3_ppm *o, uint32_t vtcm_size);
void sc3_ppm_reset(struct sc3_ppm *o);  /* before the threads start */
/* One step of thread tid: 0 waiting, 1 advanced, 2 finished, negative: the first error of any thread (its ring may still hold transfers).
 * Threads 0 to 6 hold HVX, thread 7 holds HMX. */
int sc3_ppm_poll(struct sc3_ppm *o, dma_ring *r, uint32_t tid);
void sc3_ppm_fail(struct sc3_ppm *o, int rc); /* stops every thread at its next step, unless one failed before */
/* what the thread's next step does, for timing */
enum { SC3_PPM_T_ROUTER, SC3_PPM_T_ACT, SC3_PPM_T_ROUTE, SC3_PPM_T_SORT, SC3_PPM_T_DEC, SC3_PPM_T_OUT, SC3_PPM_T_HID, SC3_PPM_T_SUM, SC3_PPM_T_HMX_ROUTE, SC3_PPM_T_HMX_UP, SC3_PPM_T_HMX_DOWN, SC3_PPM_T_WAIT, SC3_PPM_T_N };
uint32_t sc3_ppm_kind(const struct sc3_ppm *o, uint32_t tid);
#ifdef SC3_PP_PROF
/* times of one layer's block, u64 each in 19.2 MHz ticks, summed over threads 0 to 6 unless they are thread 7's */
enum { SC3_PPM_WHY_SLOT, SC3_PPM_WHY_LOAD, SC3_PPM_WHY_HMX }; /* the stored chunk's slot is still being decoded; its transfer is not finished; the matrix unit has not freed a decoded slot */
enum { SC3_PPM_D_WORK = 0,  /* [11] steps by SC3_PPM_T_*, transfer waits inside them included */
       SC3_PPM_D_WAIT = 11, /* [11] waiting before a step, by its kind */
       SC3_PPM_D_DMA = 22,  /* [11] waiting for transfers inside a step */
       SC3_PPM_D_WHY = 33,  /* [3] of the waiting before decoding */
       SC3_PPM_D_ALL = 36, SC3_PPM_D_FLUSH, SC3_PPM_D_PASSES, SC3_PPM_D_ROWS, SC3_PPM_D_TILED, SC3_PPM_D_MODES, SC3_PPM_D_TOP, /* the block; its cache flush; passes; their rows; rows filled up to 32; formats of gate, up, down, 10 bits each; most work of a thread */
       SC3_PPM_D_N = 48 };
#endif
#endif
