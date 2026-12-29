#ifndef SC3_PP_IE_H
#define SC3_PP_IE_H
/* The engram step and the indexer's keys for a batch of prompt tokens (SC3_PP_BATCH, default OFF): the vector work, in phases that all
 * eight threads finish before the next one starts (one hand-off each, sc3_pp_ie.inc). No DMA, no waiting inside a phase.
 *   ENG_IN     table rows to half precision; the two matrices follow as batches on HMX (sc3_pp_mat.h)
 *   ENG_GATE   gate and norm factor of every token and stream, as sc3_ple_step. Nothing is changed before all of them are known
 *   ENG_APPLY  the convolution and the sum into the residuals; a thread has half a stream, for all tokens in order
 *   With fast both keep to the DSP's own number format between loads and stores and take the totals of a token's streams together: the same formulas, other last digits
 *   IDX_W      the key matrix to VTCM     IDX_KEY  keys, with the sums of sc3_qsa_opt_proj_worker: the same bytes
 *   IDX_POOL   pools of four keys. While every row is visible that is all
 * With SC3_QWEN4_QSA_BLOCKS also the choice of rows past that, for every token t >= t0 with the sums of the one-token step, so the lists are the same:
 *   IDX_QW     the query matrix to VTCM   IDX_QRY  queries, normed and turned
 *   then for one portion of the pooled keys after the other
 *   IDX_PW     its keys to VTCM           IDX_PICK scores of those a token may see; the best 512 of these and of its best so far, as pool numbers in order.
 *              Ties go to the lower pool as in the one-token step: the best so far come first and are in order */
#include <stdatomic.h>
#include "gemv_kernels.h"
#include <stdint.h>
#ifdef SC3_QWEN4_QSA_Q8
#include "sc3_qsa_q8.h"
#endif
#define SC3_PPE_NT     8u
#define SC3_PPE_ENG_T  0xE000u   /* VTCM a thread: 9 rows of history, 4 taps and a norm, 32 vectors each */
#define SC3_PPE_IDX_X  0x80000u  /* after the key matrix: 8 KB a thread */
#define SC3_PPE_VTCM   0x90000u
#define SC3_PPE_WORK(M) ((uint64_t)(M) * 24576u + 4096u + (uint64_t)(M) * 128u) /* rows, values, keys, factors */
enum { SC3_PPE_ENG_IN, SC3_PPE_ENG_GATE, SC3_PPE_ENG_APPLY, SC3_PPE_IDX_W, SC3_PPE_IDX_KEY, SC3_PPE_IDX_POOL, SC3_PPE_IDX_QW, SC3_PPE_IDX_QRY, SC3_PPE_IDX_PW, SC3_PPE_IDX_PICK, SC3_PPE_IDX_HK, SC3_PPE_IDX_HSCORE, SC3_PPE_IDX_HW, SC3_PPE_IDX_HMAT };
#define SC3_PPE_IDX_WQ     0x100000u /* the query matrix, 2 MB */
#if defined(SC3_QWEN4_QSA_Q8) && !defined(SC3_PPE_PICK_POOLS)
#define SC3_PPE_PICK_POOLS 32768u    /* in 8 bits: those of 131,072 tokens */
#endif
#ifndef SC3_PPE_PICK_POOLS
#define SC3_PPE_PICK_POOLS 20480u    /* a portion: pooled keys that fit below the threads' parts, those of 81,920 tokens. Whole blocks */
#endif
#define SC3_PPE_MOST_POOLS 262144u   /* 1,048,576 tokens */
#define SC3_PPE_PICK_T     0x500000u /* a thread: prepared query, scores (the best so far, then the portion), what was picked */
#ifdef SC3_QWEN4_QSA_Q8
#define SC3_PPE_PICK_T_B   0x30000u  /* prepared query, room for the choice, scores */
#define SC3_PPE_PICK_VTCM  0x680000u
#else
#define SC3_PPE_PICK_T_B   0x20000u
#define SC3_PPE_PICK_VTCM  0x600000u
#endif
#if !defined(SC3_PPE_PICK_HMX) && defined(SC3_QWEN4_QSA_Q8)
#define SC3_PPE_PICK_HMX 1           /* scores from HMX, sc3_pp_pick.inc; the ways above where its candidates do not fit, and with 0 */
#endif
#if SC3_PPE_PICK_HMX
#ifndef SC3_PPE_MAX_M
#define SC3_PPE_MAX_M     16384u     /* tokens a batch */
#endif
#ifndef SC3_PPE_HP_POOLS
#define SC3_PPE_HP_POOLS  6144u      /* a portion, those of 24,576 tokens */
#endif
#define SC3_PPE_HP_HEAD   (SC3_PPE_HP_POOLS / 32u * 2048u) /* a unit's scores for one head */
#define SC3_PPE_HP_UNIT   (SC3_PPE_HP_POOLS / 32u * 8192u) /* after the keys: the ring of units */
#define SC3_PPE_HP_RING   4u
#define SC3_PPE_HP_BIAS   0x7A0000u
#define SC3_PPE_HM_UNIT   0x280000u  /* IDX_HMAT: [4 and 16 strips][64] tiles of the key and query matrices, then a ring of units: 64 tiles of inputs, 20 of results */
#define SC3_PPE_HM_UNIT_B 0x30000u
#ifndef SC3_PPE_HP_GOT
#define SC3_PPE_HP_GOT    0x7A0100u  /* a thread: scores of new candidates, gathered; vgather needs both in one page of memory, and the DSP's VTCM is one */
#endif
#define SC3_PPE_HP_GOT_B  0x1C00u
#ifndef SC3_PPE_HP_ROWS
#define SC3_PPE_HP_ROWS   0x7AE100u  /* a thread: rows for the exact scores of a pair of tokens */
#endif
#define SC3_PPE_HP_ROWS_N 64u        /* a token; more come through the cache */
#define SC3_PPE_HP_VTCM   0x7E6100u
#define SC3_PPE_HP_CAND   2560u      /* candidates of a token, with their pools */
#define SC3_PPE_HP_CAND_B 15488u
#define SC3_PPE_LV_WAYS   11u        /* portions the choice by levels can take: all pools with a number of 16 bits, prompts up to 262,144 tokens */
#define SC3_PPE_HP_AT(M)  ((uint64_t)(M) * 4096u) /* the candidates, in the work area behind q */
#ifndef SC3_PPE_HP_AIM
#define SC3_PPE_HP_AIM    900u       /* pools the first limit should let through, when it comes from one portion of several */
#endif
#ifndef SC3_PPE_HP_BAND
#define SC3_PPE_HP_BAND   0.02f      /* of the score, and 0.25% of the limit: scored exactly */
#endif
#endif
#define SC3_PPE_LIST_AT(M, lean) ((uint64_t)(M) * ((lean) ? 26624ull : 34816ull)) /* in the work area, after what attention uses: u32[M][512], until attention has run */
#define SC3_PPE_LIST_END(M, lean) (SC3_PPE_LIST_AT(M, lean) + (uint64_t)(M) * 2048ull)
_Static_assert(4096u + SC3_PPE_HP_CAND_B <= 26624u, "the candidates end before the lists");
struct sc3_ppe {
    uint8_t *vtcm; uint32_t phase, M; float eps; _Alignas(128) atomic_uint next; _Alignas(128) atomic_int err;
    /* engram step */
    uint32_t emb16; /* emb is BF16 */
    uint32_t fast;  /* see above */
    const float *emb; __fp16 *row, *val, *key; /* [M][2048] twice, [M][2048], [M][8192] */
    float *fac;                                /* [M][32]: gate[4], norm[4] */
    const float *nk, *nq, *nc, *conv; float *hist, *res; uint32_t seen;
    /* indexer */
    const uint16_t *wk; const __fp16 *x; uint16_t *raw, *pools; const uint32_t *meta; const float *k_norm, *rope; uint32_t pos;
    const uint16_t *wq; const float *q_norm; float *q; uint32_t *list, t0, base; uint8_t *k8 /* SC3_QWEN4_QSA_Q8: the 8-bit blocks; pools then has the rows */; /* q: [M][512], and [M][512] scores of the list after it; base: the portion's first pool */
#if SC3_PPE_PICK_HMX
    uint8_t (*cand)[SC3_PPE_HP_CAND_B]; struct { _Alignas(128) atomic_uint at, done, in; } hp[SC3_PPE_HP_RING]; struct { _Alignas(128) uint32_t have, k; } hth[SC3_PPE_NT]; _Alignas(128) atomic_uint scored;
    uint32_t levels; /* 1: see SC3_PP_LEVELS */ uint8_t *lv_a, *lv_b; uint32_t lv_in; /* sc3_ppe_lv_room: a pair of tokens has its limits and lv_in portions at lv_a, the others at lv_b */
    uint32_t ints; float key_unit; /* 1: see SC3_PP_PICK_INT, in round 0 only; what one step of an 8-bit key is worth in the products, for a step of 1 */
    uint32_t quick; /* 1: see SC3_PP_QUICK */ uint32_t ways, round; atomic_uint again; uint8_t lost[SC3_PPE_MAX_M]; /* IDX_HSCORE: portions; 1: only the tokens in lost, again of them, whose first limit was too high */
#endif
};
#if SC3_PPE_PICK_HMX
#if (defined(SC3_PP_INT) || defined(SC3_PPM_SOFT_HMX)) && !defined(SC3_PPE_INTS)
#define SC3_PPE_INTS 1 /* the code for o->ints */
#endif
#if SC3_PPE_INTS
/* The unit of the products for a layer's k_norm, 0 if there is none (then o->ints must be 0). And token t's query as whole numbers behind all queries: 0, or -55 */
float sc3_ppe_key_unit(const float *k_norm);
int sc3_ppe_query16(const struct sc3_ppe *o, uint32_t t);
#endif
/* Room for the levels of all pairs of o->M tokens with o->ways portions: first in a bytes at pa, what does not fit there in b bytes at pb. 1, or 0: too little, or too many pools */
int sc3_ppe_lv_room(struct sc3_ppe *o, uint8_t *pa, uint64_t a, uint8_t *pb, uint64_t b);
void sc3_ppe_score_reset(struct sc3_ppe *o);              /* before IDX_HSCORE and IDX_HMAT */
int sc3_ppe_score_poll(struct sc3_ppe *o, dma_ring *r, uint32_t tid);  /* IDX_HSCORE, step by step: 1, 0 waiting, 2 done; -65: the candidates of a token do not fit */
int sc3_ppe_mat_poll(struct sc3_ppe *o, uint32_t tid);    /* IDX_HMAT, the same: raw keys of all tokens, and from t0 on (list set) queries, normed and turned; -55 */
#endif
int sc3_ppe_share(struct sc3_ppe *o, uint32_t tid); /* the thread's part of o->phase: 0, or -55: a value is not finite */
#endif
