#ifndef SC3_PP_MAT_H
#define SC3_PP_MAT_H
/* One stored matrix times a batch of prompt tokens on the matrix unit (SC3_PP_BATCH, default OFF): y[t] = W x[t] in half precision.
 *
 * The batch goes through in passes of as many tokens as fit half of the activation area (512 at 2,048 inputs). In every pass the weights
 * run through VTCM once, in chunks of up to 256 tiles: DMA, unpacking to fp16 tiles, the product, and the results back to memory.
 * Threads 0 to 6 (HVX, one DMA ring each) go through one fixed list of tasks, each with its share of every task; thread 7 only drives HMX.
 * A task waits only for earlier ones, so the threads cannot block each other. Two activation buffers let the next pass load during the last;
 * with dma its inputs are on their way, a few with every chunk, as soon as the buffer is free. Or, after sc3_ppx_long, one buffer for twice as
 * many tokens a pass, so that the weights are loaded and unpacked half as often. Then a pass can load only when the last one is multiplied: its
 * first two chunks are unpacked before that, and the inputs come while the results of the last chunk are stored. */
#include <stdatomic.h>
#include <stdint.h>
#ifndef SC3_PPX_CTL
#include "sc3_quasar_kern.h"
#endif
#include "sc3_pp_vec.h"
#define SC3_PPX_HVX   SC3_PP_VEC
#define SC3_PPX_MAX_M 16384u
#define SC3_PPX_MAX_P 512u      /* tokens a pass */
#define SC3_PPX_NF    3u        /* unpacked chunks */
#define SC3_PPX_NRAW  4u        /* stored chunks */
#define SC3_PPX_NO    3u        /* result chunks */
#define SC3_PPX_LAG   2u        /* results are fetched this many chunks behind the unpacking */
/* VTCM */
#ifndef SC3_PPX_ACT_B /* smaller for tests: shorter passes */
#define SC3_PPX_ACT_B 0x200000u
#endif
#define SC3_PPX_OUT   0x400000u
#define SC3_PPX_OUT_B 0x40000u
#define SC3_PPX_F16   0x4C0000u
#define SC3_PPX_F16_B 0x80000u
#define SC3_PPX_RAW   0x640000u
#define SC3_PPX_RAW_B 278528u   /* 256 tiles of Q8_0; of wider formats a chunk has fewer */
#define SC3_PPX_SCL   (SC3_PPX_RAW + SC3_PPX_NRAW * SC3_PPX_RAW_B)
#define SC3_PPX_VTCM  (SC3_PPX_SCL + 256u)
#define SC3_PPX_FREE(k) (SC3_PPX_F16 + (k) * SC3_PPX_F16_B + 0x48000u) /* k 0 to 2: 0x38000 bytes nobody uses with ints */
#ifdef SC3_PP_INT /* a matrix in integers (sc3_pp_int.h) leaves the second half of every unpacked chunk's place free */
#define SC3_PPX_BK(c) (SC3_PPX_F16 + (c) % SC3_PPX_NF * SC3_PPX_F16_B + 0x40000u) /* bias banks, 256 bytes a strip */
#define SC3_PPX_KF(p) ((p) & 3u) /* with a single chunk a pass, results of two earlier passes are still to come when the next inputs are written */
#define SC3_PPX_KEEP  8u  /* chunks whose outputs' scales stay: unpacking runs at most five ahead of the slowest thread's results */
#define SC3_PPX_SW(c) (SC3_PPX_F16 + 0x41000u + (c) % SC3_PPX_KEEP * 1024u) /* 128 bytes a strip */
#endif
#if defined SC3_STEPS && defined SC3_PP_INT /* a matrix of more than 4,096 inputs in integers: a chunk is a pair of strips, whose bytes fill SC3_PPX_F16_B; more room for stored chunks, and behind them all banks, then all scales */
#define SC3_PPX_WBK   0x7F8000u
#define SC3_PPX_WSW   (SC3_PPX_WBK + SC3_PPX_NF * 512u)
#define SC3_PPX_WEND  (SC3_PPX_WSW + SC3_PPX_KEEP * 256u)
#define SC3_PPX_WRAW_B ((SC3_PPX_WBK - SC3_PPX_RAW) / SC3_PPX_NRAW & ~2047u)
_Static_assert(SC3_PPX_WEND <= 0x800000u && SC3_PPX_F16_B >= 2u * 256u * 1024u, "wide matrices");
#endif
_Static_assert(SC3_PPX_VTCM <= 0x800000u && SC3_PPX_NO == SC3_PPX_LAG + 1u && SC3_PPX_NF == SC3_PPX_LAG + 1u, "batched matrix map");
struct sc3_ppx_ctr { _Alignas(128) atomic_uint v; };
struct sc3_ppx {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm;
    uint32_t M, K, R, mode;     /* tokens, inputs (256 to 8,192, a power of two), outputs (whole strips of 32), stored layout */
    uint32_t check;             /* 1: refuse infinities and NaN in x with -55. HMX does not hand them on, so its results cannot tell */
    uint64_t w;                 /* address of the weights */
    const __fp16 *x; uint32_t xs; /* [M][xs], xs >= K */
    __fp16 *y; uint32_t ys;     /* [M][ys], ys >= R; both a multiple of 64 */
    void (*out)(const struct sc3_ppx *o, uint32_t c, uint32_t tid); uint32_t nout; const void *arg; /* takes the results of the first nout chunks of a pass from VTCM instead of storing them in y; or NULL. Set after reset, which clears it */
    /* set after reset, too, which clears both */
    uint32_t dma;               /* 1: x comes by DMA; it must be in memory and not in the cache */
    const uint8_t *w2; uint8_t *out2; __fp16 *y2; uint32_t ys2; /* or NULL: a second matrix with 64 outputs for the same inputs, 2 K / 32 tiles of fp16 in VTCM; room there for 64 outputs of a pass; its results [M][ys2]. Needs nc >= 3 */
#ifdef SC3_PP_INT
    const uint8_t *bank2, *scale2; /* with ints: the second matrix is 2 strips of bytes in pairs (sc3_qk_bytes), its bias banks and scales */
    const uint8_t *w3; uint8_t *out3; /* or NULL: what rounding left of the second matrix, as bytes again, behind its banks and scales two more of each; the results are added */
    uint32_t ints, ord;         /* by reset: sc3_ppx_ints, and the order of the inputs */
    uint16_t kf[4][2u * SC3_PPX_MAX_P]; /* the tokens' factors, SC3_PPX_KF(pass) */
#endif
#if defined SC3_STEPS && defined SC3_PP_INT
    uint32_t half;              /* before reset, for tests: 1: in half precision after all */
    uint32_t odd;               /* before reset, for tests: 1: an odd number of strips a chunk stays, which means half precision, too, and of strips over 64 KiB with a gap one a chunk */
    uint32_t wide;              /* by reset: SC3_PPX_WBK and so on */
#endif
    /* set by reset */
    uint32_t one;               /* one activation buffer: see sc3_ppx_long */
    uint32_t P, np, nt, nc, tb, feed; /* tokens a pass, passes, strips a chunk, chunks a pass, bytes a tile, pairs of tokens a thread asks for a chunk */
    atomic_int err;
    struct sc3_ppx_ctr prog[SC3_PP_VEC_MOST], hmx, raw[SC3_PPX_NRAW];
    struct { _Alignas(128) uint32_t seq, sub, pushed, popped, next[2], in[2], wq[SC3_PPX_NRAW]; } th[SC3_PP_VEC_MOST + 1u]; /* next: pair of the pass in that buffer to ask for; in, wq: the transfer that finishes its inputs or a stored chunk */
};
#ifdef SC3_PP_INT
int sc3_ppx_ints(uint32_t mode, uint32_t K, uint32_t R); /* will this matrix run in integers? Results then are as exact as weights of 8 bits an output allow */
#endif
int sc3_ppx_reset(struct sc3_ppx *o, uint32_t vtcm_size); /* before the threads start; 0, or -77: cannot run this way */
void sc3_ppx_long(struct sc3_ppx *o); /* after reset: passes of up to twice as many tokens, if the results of a chunk have room and there are three chunks or more */
/* One step of thread tid: 0 waiting, 1 advanced, 2 finished, negative: the first error of any thread (its ring may still hold transfers). */
#ifndef SC3_PPX_CTL
int sc3_ppx_poll(struct sc3_ppx *o, dma_ring *r, uint32_t tid);
#endif
void sc3_ppx_fail(struct sc3_ppx *o, int rc);
#include "sc3_pp_mat_few.h"
/* what the thread's next step does, for timing */
enum { SC3_PPX_T_ACT, SC3_PPX_T_DEC, SC3_PPX_T_OUT, SC3_PPX_T_HMX, SC3_PPX_T_WAIT, SC3_PPX_T_N };
uint32_t sc3_ppx_kind(const struct sc3_ppx *o, uint32_t tid);
#endif
