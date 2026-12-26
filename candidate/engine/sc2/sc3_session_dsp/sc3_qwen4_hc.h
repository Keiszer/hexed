#ifndef SC3_QWEN4_HC_H
#define SC3_QWEN4_HC_H
/* Qwen4 hyper-connections (SC3_QWEN4_HC, default OFF). llama.cpp qwen4exp
 * build_hc_mix / build_hc_combine for one token:
 *   xn[s]  = rmsnorm(res[s]) * gamma[s]            4 streams of 2048
 *   lo,inj = down_inject(xn) / 4                   256 + 4 values
 *   gate   = up(silu(lo))                          8192 values
 *   x      = mean_s(xn[s] * sigmoid(gate[s]))
 *   res[s] += 2 * sigmoid(inj[s]) * block_out
 * A stream's norm scale is a common factor, so down runs on u = res * gamma
 * and the scale is applied to the per-thread sums: one parallel step. The
 * second step is up, sigmoid and gate; thread t owns half of stream t / 2.
 *
 * up takes f32 inputs. With 8-bit inputs (sess_gemv, and llama.cpp's CPU code)
 * x is up to 5e-2 off on blk.0, because sigmoid sees gates of +-50.
 *
 * sc3_qwen4_hc.c is built with -fno-lto, like sc3_gdn_opt.c. */
#include <stdint.h>
#include <stdatomic.h>
#include "gemv_kernels.h"
#include "sc3_hc_pack.h"

#define SC3_HC_NT      8u
#define SC3_HC_MAXG    9u
#define SC3_HC_VTCM_T  0x51000u /* per thread: 32 tile columns x 9 groups */

struct sc3_hc_job {
    const uint8_t *down;   /* packed down (or down_inject), DMA source */
    const float *gamma;    /* [8192] */
    const float *res;      /* [4][2048] */
    float *u;              /* [8192] res * gamma */
    float *part;           /* [8][9][32] per-thread partial sums */
    const uint8_t *up;     /* mode-670/736 blob, R 8192, K 256, nth 8; DMA source */
    float *lo;             /* [256] silu(down / 4) */
    float *gated;          /* [8192] scale * u * sigmoid(gate) / 4 */
    float *gate;           /* [8192] raw gate, or NULL */
    float *x;              /* [2048] block input */
    float ss[SC3_HC_NT];   /* sum of res^2 over the thread's half stream */
    float scale[4];        /* 1 / sqrt(mean(res[s]^2) + eps) */
    float eps;
    uint32_t groups;       /* 9 with inject rows, 8 for the head */
    uint32_t phase;        /* 0 down, 1 up + gate */
#ifdef SC3_QWEN4_QUASAR
    uint32_t up8;          /* up is a mode-753 (Q8_0) blob */
#endif
#ifdef SC3_QWEN4_HC_EARLY
    const float *y;        /* [2048] block output still to be added to res, or NULL */
    float *inj;            /* [4] its weights; then this mix's own */
#ifdef SC3_QWEN4_AHEAD
    const uint8_t *pre;    /* gamma and the first SC3_HC_PRE chunks are already queued, SC3_HC_PRE_T bytes apart by thread; or NULL */
    const uint8_t *rest;   /* the next SC3_HC_REST too, SC3_HC_REST_T bytes apart; or NULL. Then each thread has seen gamma, pre and there[tid] more arrive before the mix */
    const uint8_t *more;   /* and the SC3_HC_MORE after these, SC3_HC_MORE_T bytes apart; or NULL */
    const uint8_t *there;  /* [8] */
    int (*then)(void *arg, dma_ring *r, uint32_t tid); /* called by every thread when its own transfers are queued, or NULL. 0 or an error */
    uint32_t over;         /* then writes over chunks before this one: called when all threads have read them (read), at the latest after the first meeting point. 0: nothing */
    atomic_uint read;
    void *then_arg;
#endif
#ifdef SC3_QK_PROF
    uint64_t pf_at[SC3_HC_NT][16]; /* when the thread had queued its transfers, had the inputs, and had rounded them */
#endif
#endif
};
/* All arrays 128-byte aligned; HVX held by the caller. tid 0..7. */
int  sc3_hc_down_worker(struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid); /* 0 or -41 */
/* After all down workers: j->lo, and inj_w = 2 * sigmoid(inject / 4) [4]
 * (zeros for the head). 0, or -55 for a non-finite value. */
int  sc3_hc_down_finish(struct sc3_hc_job *j, float *inj_w);
int  sc3_hc_up_worker(const struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid); /* 0 or -41 */
#ifdef SC3_QWEN4_HC_OPT
/* The same two steps with integer math (sc3_qwen4_hc_opt.c); results differ in the last bits. */
int  sc3_hc_opt_down_worker(struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid);
int  sc3_hc_opt_up_worker(const struct sc3_hc_job *j, dma_ring *r, uint8_t *vtcm, uint32_t tid);
int  sc3_hc_opt_down_finish(struct sc3_hc_job *j, float *inj_w);
#ifdef SC3_QWEN4_HC_EARLY
/* The mix in one hand-off (sc3_hc_early.inc); the caller lets all threads meet between the calls. */
#define SC3_HC_EARLY_WS   0x13000u /* shared, behind all of these: u, gated and part, which only the threads of this mix read */
#define SC3_HC_EARLY_UP_T 0x45000u /* per thread: 32 strips of the up matrix, then 4 KiB of gamma */
#ifdef SC3_QWEN4_AHEAD
#define SC3_HC_CHUNK 2u       /* tile columns a transfer */
#define SC3_HC_PRE   4u       /* chunks of the down matrix that the block before the mix queues, behind gamma */
#define SC3_HC_PRE_T 0x15800u /* a thread's memory for them */
#define SC3_HC_REST   4u      /* and the last twelve, which the experts queue whenever their own transfers have run dry; after GDN only the first eight of them, all in more */
#define SC3_HC_REST_T 0x14400u
#define SC3_HC_MORE   8u
#define SC3_HC_MORE_T 0x28800u
_Static_assert(4096u + SC3_HC_PRE * SC3_HC_CHUNK * SC3_HC_MAXG * SC3_HC_TILE <= SC3_HC_PRE_T && SC3_HC_MORE * SC3_HC_CHUNK * SC3_HC_MAXG * SC3_HC_TILE <= SC3_HC_MORE_T && SC3_HC_REST * SC3_HC_CHUNK * SC3_HC_MAXG * SC3_HC_TILE <= SC3_HC_REST_T && SC3_HC_PRE + SC3_HC_REST + SC3_HC_MORE == 32u / SC3_HC_CHUNK, "early part of a mix");
#endif
int  sc3_hc_early_down(struct sc3_hc_job *j, dma_ring *r, uint8_t *down, uint8_t *up, uint32_t tid); /* 0 or -41 */
int  sc3_hc_early_up(struct sc3_hc_job *j, dma_ring *r, uint8_t *up, uint32_t tid); /* 0, -41, or -55 on every thread */
void sc3_hc_early_sum(const struct sc3_hc_job *j, uint32_t tid);
#endif
#ifdef SC3_TWO_TOK
/* The same for two jobs of one site, reading the weights once (sc3_qwen4_hc_two.inc). */
int  sc3_hc_opt_down2_worker(struct sc3_hc_job *const *j, dma_ring *r, uint8_t *vtcm, uint32_t tid);
int  sc3_hc_opt_up2_worker(struct sc3_hc_job *const *j, dma_ring *r, uint8_t *vtcm, uint32_t tid);
#endif
#endif
void sc3_hc_up_finish(const struct sc3_hc_job *j); /* x = sum of the four gated streams */
void sc3_hc_combine(float *res, const float *y, const float *inj_w);
#endif
