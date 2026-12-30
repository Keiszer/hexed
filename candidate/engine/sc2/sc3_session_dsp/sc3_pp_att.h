#ifndef SC3_PP_ATT_H
#define SC3_PP_ATT_H
/* Attention over all earlier positions, or over a window of them, for any number of heads and any length (SC3_STEPS, sc3_steps.h), for a batch of prompt tokens at pos, pos + 1, ...
 * The four matrices go through sc3_pp_mat.h before and after; this is what lies between: norms and positions of q and k, the cache, scores, softmax, weighted sums, gate.
 *
 * Cache: keys and values as the matrix unit's weight tiles in half precision, a block of 32 positions after the other, one plane a key/value head:
 *   keys    [block][head / 32] tiles: values of a head as inputs, positions as outputs      values  [block][head / 32] tiles: positions as inputs, values of a head as outputs
 * Or packed in 8, 5 or 4 bits (kinds, sc3_kv_tiles.h): the same tiles, each of them smaller. A packed tile is loaded to the end of its own place in VTCM and unpacked there, so all that follows is the same. Every row is
 * rounded once, whoever stores it. The token's own packed tiles go back to memory from a place of their own (SC3_PPT_BACK), as those they came to are unpacked meanwhile.
 * They go through VTCM in chunks of up to 32 blocks. A unit is 32 tokens of one query head; for every chunk it keeps the largest score, the sum of its weights and the weighted sum so far, rescaled when a
 * later chunk has a larger score, so any number of chunks gives one softmax.
 * One token: its row is put into its block in VTCM, where the block is needed anyway, and goes back to memory from there by DMA; no STORE. Batches store through the cache and drop the lines, so none is left of them there.
 * Phases, each finished by all threads before the next: NORM; STORE the new rows; then for each key/value head and chunk LOAD and RUN; END divides by the sums and applies the gate.
 * In RUN a unit goes through its place in a ring: queries (HVX), scores (HMX), softmax (HVX), sums (HMX), added up (HVX). -551 to -556: a value is not finite (NOT_FINITE in sc3_pp_att.c). The rows of the batch are then to be written again. */
#include "sc3_pp_vec.h"
#include <stdatomic.h>
#include <stdint.h>
#include "sc3_kv_rows.h"
#ifndef SC3_PPT_CTL
#include "sc3_quasar_kern.h"
#endif
#define SC3_PPT_HVX    SC3_PP_VEC
#ifndef SC3_PPT_BLK
#define SC3_PPT_BLK    32u        /* blocks of 32 positions a chunk; the test has smaller ones */
#endif
#define SC3_PPT_RING   16u
#define SC3_PPT_MAX_HD 512u
#define SC3_PPT_Q      0u         /* in a unit's place: up to 16 tiles of queries, 32 of scores and then weights, 16 of sums, and for each token its largest score and the sum of its weights */
#define SC3_PPT_S      0x8000u
#define SC3_PPT_O      0x18000u
#define SC3_PPT_META   0x20000u   /* f32[2][32] */
#define SC3_PPT_UNIT_B 0x20800u
#define SC3_PPT_BIAS   0x0u
#define SC3_PPT_UNITS  0x1000u
#define SC3_PPT_KV     (SC3_PPT_UNITS + SC3_PPT_RING * SC3_PPT_UNIT_B + 0x7000u) /* 0x210000: keys, then values */
#define SC3_PPT_KV_B(hd) (SC3_PPT_BLK * ((hd) / 32u) * 2048u)
#define SC3_PPT_VTCM(hd) (SC3_PPT_KV + 2u * SC3_PPT_KV_B(hd))
#define SC3_PPT_PLANE(rows, hd, kind) ((uint64_t)((rows) + 31u) / 32u * ((hd) / 32u) * SC3_KV_TILE(kind)) /* bytes of keys or of values of one key/value head */
/* scratch: per token the sums so far f32[H][hd], their largest score and weight f32[2][H], in units of 32 tokens; the gates f32[M][32] */
#define SC3_PPT_WORK(M, H, hd) (((uint64_t)((M) + 31u) / 32u) * 32u * ((uint64_t)(H) * (hd) * 4u + (H) * 8u) + (uint64_t)(M) * 128u + 4096u)
/* one token, with this much VTCM and work space: by the vector threads alone (sc3_pp_att_one.inc); otherwise as a batch */
#define SC3_PPT_ONE_D  4u         /* pieces a thread has on their way */
#define SC3_PPT_ONE_B  0x20000u   /* a piece: keys, then values */
#define SC3_PPT_ONE_AT 0xC000u    /* a multiple of 16 KB: slots elsewhere may load slower (sc3_moea_plan) */
#define SC3_PPT_ONE_VTCM (SC3_PPT_ONE_AT + SC3_PP_VEC_MOST * SC3_PPT_ONE_D * SC3_PPT_ONE_B)
#define SC3_PPT_ONE_WORK(pos, H, hd) (((uint64_t)(pos) * (hd) / 32768u + 2u) * (H) * ((hd) + 32u) * 4u + 4096u)
/* one token whose key/value heads each serve SC3_PPT_FEW query heads or more: a unit is these query heads, so the matrix unit reads the cache once for all of them. While a chunk is at work the next one is loaded */
#ifndef SC3_PPT_FEW
#define SC3_PPT_FEW    4u
#endif
#define SC3_PPT_FEW_VTCM(hd) (SC3_PPT_KV + 4u * SC3_PPT_KV_B(hd))
#define SC3_PPT_BACK_B(hd) ((hd) / 32u * 1088u + 128u) /* one token's own tiles, packed: keys, then values, of each key/value head; behind the VTCM of its way */
#define SC3_PPT_BACK(G, hd) (2u * (G) * SC3_PPT_BACK_B(hd))
enum { SC3_PPT_GATE_NONE, SC3_PPT_GATE_VALUE, SC3_PPT_GATE_HEAD };
enum { SC3_PPT_NORM, SC3_PPT_STORE, SC3_PPT_LOAD, SC3_PPT_RUN, SC3_PPT_END, SC3_PPT_DONE, SC3_PPT_ONE };
struct sc3_ppt_at { _Alignas(128) atomic_uint v; };
struct sc3_ppt {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t vtcm_size, M, pos, H, G, hd, rot, window, gate, seq_max, wrap; /* wrap: the cache has room for so many positions (a multiple of 32) and starts again from its beginning, 0: for seq_max; heads, key/value heads, size of a head (64, 128, 256, 512), rotated values of it; positions seen, the token's own included, 0: all; SC3_PPT_GATE_* */
    __fp16 *q, *k, *v;             /* [M][H hd], [M][G hd] twice; q and k are overwritten, q with the results */
    const __fp16 *z; uint32_t qs;  /* GATE_VALUE: a gate for every value of the result, rows like those of q; qs: values from a row of q, and of z, to the next, 0: H hd */
    uint32_t apart;  /* 1: one token by the vector threads alone in any case */
    uint32_t few_from; /* query heads a key/value head from which on the matrix unit takes one token; 0: SC3_PPT_FEW */
    uint32_t late;   /* 1: one token's row is stored in a phase of its own, as a batch's, and only what it does not change is on its way from the beginning; for tests */
    uint32_t reads;  /* 1: k and v are not there; the cache holds the rows of these tokens already */
    uint32_t v_norm; /* 1: values are normalized, too, by their own size alone */
    const float *q_norm, *k_norm;  /* [hd]; NULL: queries and keys stay as they are, only turned */
    const float *rope;             /* [M][rot]: rot / 2 cosines, then as many sines, from pos on; value i turns with value i + rot / 2 */
    const __fp16 *x; const float *gate_w; uint32_t W; /* GATE_HEAD: the layer's input [M][W] and the gate matrix [H][W] */
    float eps, scale; uint8_t *kc, *vc; uint8_t *work; uint64_t work_size; /* 0: SC3_PPT_WORK, and no more is known */ /* planes of all key/value heads, SC3_PPT_PLANE(wrap or seq_max, hd, kind) each; SC3_PPT_WORK */ uint32_t plain; /* 1: packed keys are not spread first */ uint32_t kinds; /* of the cache: SC3_KV_TYPES(keys, values), SC3_KV_HALF or SC3_KV_TILE* */
#ifdef SC3_STEPS_MULTI
    const uint32_t *keep; uint32_t kw; /* a bit a row, kw words a token, a multiple of 32: only these rows count, all of them rows the token may see (sc3_pp_rows.h); not with a window. NULL: all */
#endif
    /* state */
    float *acc, *best, *gates; uint32_t first, chunks, last, kv, c0, nb, r0, units; /* first position seen by any token, a multiple of 32; the chunk at work: its first position, blocks, first unit row, units */
    atomic_int err; struct sc3_ppt_at phase, here, next, prep, soft, add, take /* pieces given out, one token */, ring[SC3_PPT_RING];
    uint32_t kind[2], tile[2], back; /* keys, values: kind, bytes a tile; where SC3_PPT_BACK begins */ float even; /* 1 / sqrt(hd) if the keys are packed and not plain: queries and keys are spread first, spread() in sc3_pp_att.c */
    uint32_t one, own;             /* one token by the vector threads; its own row goes back to memory from VTCM */
    uint32_t few, each, rows, rs, hs, heads; /* one token by units of query heads; units of a key/value head for 32 rows, rows, halves from a row to the next and from a head to the next, heads of a row */
    uint32_t score, sum;           /* thread 7's own */
    struct { _Alignas(128) uint32_t phase, there, sent, ahead /* the phase whose chunk is on its way */, gone /* transfers that have landed; sent: those that have not */, in, out, piece[SC3_PPT_ONE_D], upto[SC3_PPT_ONE_D], back[SC3_PPT_ONE_D] /* a piece is there, its place is free again, when so many have landed */, wait /* one token: 19.2 MHz ticks this thread stood still for its next piece */; } th[SC3_PP_VEC_MOST + 1u];
};
int  sc3_ppt_reset(struct sc3_ppt *o);                               /* before the threads start: 0, or -77 */
#ifndef SC3_PPT_CTL
int  sc3_ppt_poll(struct sc3_ppt *o, dma_ring *r, uint32_t tid);     /* one step: 0 waiting, 1 advanced, 2 finished, negative: the first error of any thread (its ring may still hold transfers). Thread 7 holds HMX */
#endif
void sc3_ppt_fail(struct sc3_ppt *o, int rc);
#endif
