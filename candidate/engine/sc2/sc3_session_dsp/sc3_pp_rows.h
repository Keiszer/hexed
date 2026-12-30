#ifndef SC3_PP_ROWS_H
#define SC3_PP_ROWS_H
/* Which earlier positions a token's attention reads (SC3_STEPS_MULTI, struct sc3_att_more): the `top` best by a small attention of their own, of any number of heads and any length. For a batch of tokens at pos, pos + 1, ...
 *   key = LayerNorm(k), kept for every position; score(row) = sum over heads of wt[head] max(q[head] . key[row], 0); a token chooses among the rows up to its own, of equal scores the lower rows; with no more rows than `top`: all
 * Keys lie as attention's do in half precision (sc3_pp_att.h): blocks of 32 positions, d / 32 tiles each. The matrices before go through sc3_pp_mat.h. The result: a bit a row for every token, struct sc3_ppt's keep.
 * Each of these is a run of all threads of its own; thread 7 has nothing to do:
 *   SC3_PPR_INPUT  y = LayerNorm(x), what the query matrix reads; wt = proj x; and with keep the bits of the tokens that see no more than `top` rows
 *   SC3_PPR_KEYS   the batch's keys, normalized, into their blocks, which are then written back: SCORE reads them by DMA
 *   SC3_PPR_SCORE  scores of tokens t0 to t0 + T - 1 with all rows     SC3_PPR_PICK  their bits; the scores are overwritten
 * -557: a value is not finite. */
#include "sc3_pp_vec.h"
#include <stdatomic.h>
#include <stdint.h>
#define SC3_PPR_D     4u        /* pieces a thread has on their way */
#define SC3_PPR_B     0x10000u  /* a piece of keys */
#define SC3_PPR_VTCM  (SC3_PP_VEC_MOST * SC3_PPR_D * SC3_PPR_B)
#define SC3_PPR_MAX_H 32u
#define SC3_PPR_WORDS(end) ((((uint32_t)(end) + 31u) / 32u + 31u) & ~31u)    /* of bits for one token that sees rows up to end */
#define SC3_PPR_ROWS(end)  (((uint32_t)(end) + 31u) & ~31u)                  /* scores of one token, floats */
enum { SC3_PPR_INPUT = 1, SC3_PPR_KEYS, SC3_PPR_SCORE, SC3_PPR_PICK };
struct sc3_ppr {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t vtcm_size, what, M, pos, W, H, d, top; /* tokens, the first one's position; width, heads, their length: multiples of 64 */
    const __fp16 *x; __fp16 *y;                 /* [M][W] */
    const float *norm, *bias, *proj; float eps; /* INPUT: f32[W] twice, f32[H][W]; KEYS: f32[d] twice */
    float *wt;                                  /* [M][32] */
    __fp16 *k; uint8_t *kc;                     /* [M][d], overwritten; the cache */
    const __fp16 *q;                            /* [M][H d] */
    uint32_t t0, T; float *scores;              /* [T][SC3_PPR_ROWS(pos + M)] */
    uint32_t *keep;                             /* [M][SC3_PPR_WORDS(pos + M)]; INPUT: may be NULL */
    /* state */
    atomic_int err; _Alignas(128) atomic_uint next;
    struct { _Alignas(128) uint32_t in, out, piece[SC3_PPR_D]; } th[SC3_PP_VEC_MOST + 1u];
};
int  sc3_ppr_reset(struct sc3_ppr *o);          /* before the threads start: 0, or -77 */
#ifndef SC3_PPT_CTL
#include "sc3_quasar_kern.h"
int  sc3_ppr_poll(struct sc3_ppr *o, dma_ring *r, uint32_t tid); /* 1 advanced, 2 finished, negative: the first error of any thread (its ring may still hold transfers) */
#endif
#endif
