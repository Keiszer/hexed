#ifndef SC3_PP_GDN_ROWS_H
#define SC3_PP_GDN_ROWS_H
/* The recurrent step of DeltaProduct for one token, up to 4 updates of the state, by blocks of 32 rows (SC3_STEPS_MULTI). A row of the state never meets another one: with S0 the state before the token,
 *   S0 k_t and S0 q in one pass over the block's rows, the changes c_t = b_t (v_t - S_t-1 k_t) solved for these 32 rows alone, then S = D S0 + sum of c_t D(t, end) k_t^T in a second pass and straight back to memory.
 * So all blocks are alike, head 0's first; the threads, the main one too, share them out and never wait for each other or for the matrix unit. sc3_pp_gdn.c does the same for more tokens, with the unit. Single precision throughout.
 * States move by DMA past the cache, which must not hold them; k, q, v and the result go through it. */
#include <stdatomic.h>
#include <stdint.h>
#include "sc3_pp_vec.h"
#define SC3_DPB_THREADS (SC3_PP_VEC_MOST + 1u) /* room for so many; at work are the vector shares and the main thread, SC3_PP_VEC + 1 */
#define SC3_DPB_MOST 4u      /* updates */
#define SC3_DPB_BLOCK 16384u /* bytes: 32 rows of 128 floats */
#define SC3_DPB_OWN 8192u    /* fast memory a thread, for the products of its block, its keys and q */
#define SC3_DPB_VTCM(heads, vt) ((heads) * (vt) * SC3_DPB_BLOCK + SC3_DPB_THREADS * SC3_DPB_OWN)
struct sc3_dpb {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t n, heads, vt;    /* updates; heads, 1 to 32; 32 vt values a head: 2, no other size has a caller or a test yet */
    float *state;                            /* [heads][32 vt][128], updated */
    const __fp16 *q, *k, *v; uint32_t qs;    /* k and v: a row of qs numbers an update, [heads][128] and [heads][32 vt]; q: one row, [heads][128] */
    const float *beta, *d;                   /* [heads][32]: a head's updates side by side */
    __fp16 *out;                             /* [heads][32 vt]: S q */
    /* state */
    struct { _Alignas(128) uint32_t next; } th[SC3_DPB_THREADS]; /* 0: nothing asked for yet; 1 + blocks done */
};
int sc3_dpb_reset(struct sc3_dpb *o, uint32_t vtcm_size);              /* 0 or -77 */
int sc3_dpb_poll(struct sc3_dpb *o, void *r, uint32_t tid); /* r: the thread's dma_ring, which programs that read this through sc3_steps.h do not know, empty at first and in the end: 1 advanced, 2 finished, -41 a transfer failed */
#endif
