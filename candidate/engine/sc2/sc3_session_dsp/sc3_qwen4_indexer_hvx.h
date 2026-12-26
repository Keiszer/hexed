#ifndef SC3_QWEN4_INDEXER_HVX_H
#define SC3_QWEN4_INDEXER_HVX_H

#include <stdint.h>
#include "sc3_session_layout.h"
#ifdef SC3_QWEN4_AHEAD
#include "gemv_kernels.h"
#endif

/* Threaded HVX form of sc3_qsa_decode_step (same state layout, same
 * selection rule, same return codes). The caller runs, in order:
 *   begin -> proj_worker on every tid -> commit -> score_worker on every tid
 *   -> finish.
 * The job is read-only for workers while a phase is running. */
struct sc3_qsa_job {
    const uint16_t *wq, *wk;       /* BF16 [512,2048], [128,2048] */
    const float *q_norm, *k_norm, *x, *rope_tab;
    float eps;
    uint32_t pos, capacity, replace, n_pools;
    struct sc3_qsa_state *st;
    uint16_t *raw, *pools;
    uint32_t *meta, *sel;
    float *scores, *q_out;         /* q_out: f32[512], normed + rotated */
    float *kproj;                  /* f32[128], 128-byte aligned */
    float *q_deal;                 /* f32[4][128], 128-byte aligned, even/odd dealt */
#if defined(SC3_QWEN4_QSA_OPT) || defined(SC3_QSA_OLD_LAYOUT)
    uint8_t *vtcm;                 /* SC3_QSA_OPT_VTCM bytes; the block's from begin to finish */
    uint32_t keys_only;            /* see sc3_qsa_opt_start */
    uint32_t had;                  /* rows in the state before this token */
#ifdef SC3_QWEN4_AHEAD
    int (*then)(void *, dma_ring *, uint32_t); /* if not NULL: called by every thread behind its last transfer; it may queue transfers, which stay queued */
    void *then_arg;
    uint8_t *ahead;                /* with then: SC3_QSA_AHEAD_T bytes a thread for full blocks of keys, queued behind the matrices; the query is not needed for that */
    uint32_t n_ahead;              /* so many blocks, shared out evenly; sc3_qsa_opt_start sets it. 0: they do not fit, the scores load them and call then */
    uint32_t *plain;               /* if not NULL: so many leading rows are known to have their own number as cell; brought up to date */
#endif
#ifdef SC3_QWEN4_QSA_Q8
    uint32_t exact;                /* the score phase again: 1 for the exact scores near the limit; 2, 3: what sc3_qsa_blk_look asks for */
    uint32_t *mark;                /* if not NULL, for more than SC3_QSA_SHARE pools: bits of about the limit of this layer's last choice, 0: not known; brought up to date. Only the time depends on it */
#endif
#endif
};

int  sc3_qsa_hvx_begin(const struct sc3_qsa_job *j);
void sc3_qsa_hvx_proj_worker(const struct sc3_qsa_job *j, uint32_t tid, uint32_t nth);
int  sc3_qsa_hvx_commit(struct sc3_qsa_job *j);
int  sc3_qsa_hvx_score_worker(const struct sc3_qsa_job *j, uint32_t tid, uint32_t nth);
int  sc3_qsa_hvx_finish(const struct sc3_qsa_job *j);

#ifdef SC3_QWEN4_QSA_OPT
/* The same steps with the weights moved by DMA, and only the work that can change the result. Up to 512 pools the
 * selection is every row, whatever the scores: then only the key is projected and stored (keys_only), and q_out, q_deal and
 * scores are left alone. Nothing is lost by that, since scoring always starts again from the stored pools.
 * Order: start -> opt_proj_worker on every tid -> commit -> [score_worker, unless keys_only] -> opt_finish. */
#include "gemv_kernels.h"
#define SC3_QSA_OPT_SLOT 16384u /* four rows */
#define SC3_QSA_AHEAD_T 65536u
#ifdef SC3_QWEN4_QSA_BLOCKS /* pooled keys in blocks of 32 (sc3_qsa_blocks.h), full blocks by DMA; the prepared query follows the slots */
#define SC3_QSA_BLK_Q (8192u + 8u * 4u * SC3_QSA_OPT_SLOT)
#define SC3_QSA_OPT_VTCM (SC3_QSA_BLK_Q + 32768u)
int  sc3_qsa_blk_score_worker(const struct sc3_qsa_job *j, dma_ring *r, uint32_t tid, uint32_t nth); /* in place of sc3_qsa_hvx_score_worker */
#ifdef SC3_QWEN4_QSA_Q8
#ifndef SC3_QSA_SHARE /* above so many pools set j->mark: the shared search makes up for its two hand-offs more; with 2,048 the step got 20 us a token slower on the DSP */
#define SC3_QSA_SHARE 4096u
#endif
uint32_t sc3_qsa_blk_look(const struct sc3_qsa_job *j); /* only with j->mark, after the scores and before sc3_qsa_blk_list, until it returns 0. Else: set exact to that, run sc3_qsa_blk_score_worker on every thread again, clear it */
int  sc3_qsa_blk_list(const struct sc3_qsa_job *j); /* optional, after the scores. 1: set exact, run sc3_qsa_blk_score_worker on every thread again, clear it; 0: not needed; below 0: failed */
#endif
void sc3_qsa_blk_clean(const uint16_t *pools, uint32_t p0, uint32_t p1); /* after pools p0 to p1 - 1 were written: blocks they filled go to memory */
#else
#define SC3_QSA_OPT_VTCM (8192u + 8u * 4u * SC3_QSA_OPT_SLOT)
#endif
int  sc3_qsa_opt_start(struct sc3_qsa_job *j, uint32_t want_scores);
int  sc3_qsa_opt_proj_worker(const struct sc3_qsa_job *j, dma_ring *r, uint32_t tid, uint32_t nth);
int  sc3_qsa_opt_finish(const struct sc3_qsa_job *j);
void sc3_qsa_opt_f32_to_f16(const float *in, uint16_t *out); /* 128 values */
void sc3_qsa_opt_mean4(const uint16_t *raw, float *mean);     /* four rows of 128 */
#ifdef SC3_PP_BATCH /* for sc3_pp_ie.c, any thread */
int  sc3_qsa_pp_key(const uint16_t *wk, const float *x, uint16_t *row); /* the key of one token; both inputs in VTCM. -55: not finite */
uint32_t sc3_qsa_pp_best(const float *scores, uint32_t n, uint32_t *at); /* with SC3_QWEN4_QSA_BLOCKS */
void sc3_qsa_pp_norm(float *q, const float *q_norm, float eps, const float *rope_row); /* [4][128] results of the query matrix: normed and turned */
void sc3_qsa_pp_query(const uint16_t *wq, const float *x, const float *q_norm, float eps, const float *rope_row, float *q); /* the four queries of one token, as sc3_qsa_hvx_commit leaves them; wq and x in VTCM */
void sc3_qsa_pp_pool(uint32_t pool, const uint16_t *raw, const uint32_t *meta, const float *k_norm, float eps, const float *rope_tab, uint16_t *pools);
#endif
#endif

#endif /* SC3_QWEN4_INDEXER_HVX_H */
