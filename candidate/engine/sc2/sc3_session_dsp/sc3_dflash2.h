#ifndef SC3_DFLASH2_H
#define SC3_DFLASH2_H
/* The DFlash2 drafter on the matrix unit (SC3_DFLASH2, default OFF; needs SC3_PP_INT): five dense layers that propose up to 7 tokens at once from what the target's layers 20, 24, 28, 32
 * and 36 had as inputs of their attention steps. Reference: sim-test/df2/ref.cpp. Weights: sc3_dflash2_file.h.
 *
 * One request does two things in one pass: n tokens that the target has read since the last request become keys and values of the drafter (its context), and M positions, the token that is
 * known but not read and M - 1 masks, go through the layers. The results are, for every mask, the 16 best tokens with the target's own scores and the selector's 256 numbers; walking through
 * them with the selector's codebooks is the caller's. M = 0: only context. Nothing has to be undone: tokens that were refused never became context.
 *
 * Eight threads: 0 to 6 vectors, one DMA queue each, 7 the matrix unit. A step is a list of phases (SC3_DF2P_*): the seven share the work on vectors, then thread 7 multiplies. While a
 * thread has nothing to do, and between phases, it keeps the weights coming: they are one stream of 64 KB blocks in the order of use, 64 of them are in fast memory, every thread fetches
 * every seventh. Positions are divided by rows, so no two threads write the same vector: token r is row 2 r of its activation tiles (its own vector), row 2 r + 1 is not used.
 * Weights are bytes and inputs have 16 bits (sc3_pp_int.h), but for the attention: scores and sums are products of half-precision tiles, keys and values are stored as such weights.
 *
 * Scores of 248,320 tokens: the short matrix gives rough ones, the SC3_DF2_CAND best of every row are scored with the target's output matrix, and with them the 31 tokens of the same strip. */
#include <stdatomic.h>
#include <stdint.h>
#include "sc3_dflash2_file.h"
#include "sc3_quasar_kern.h"
#define SC3_DF2_HVX   7u
#define SC3_DF2_MAX_M 8u
#define SC3_DF2_ROWS  16u   /* n + M at most */
#define SC3_DF2_CAND  64u
#define SC3_DF2_CAP   256u  /* rough candidates of a row before the worst are thrown out */
#define SC3_DF2_KV_LAYER 2097152ull /* bytes of the ring a layer: keys [2 heads][64 groups of 32 places][4 tiles], values [2][4][64 tiles]. Must be zero at first, and is moved by DMA only */
#define SC3_DF2_VTCM  0x7F1100u
/* phases; all but the first and the last eight once a layer */
enum { SC3_DF2P_INIT, SC3_DF2P_NORM, SC3_DF2P_CONV, SC3_DF2P_HEADS, SC3_DF2P_SOFT, SC3_DF2P_SUMS, SC3_DF2P_NORM2, SC3_DF2P_CONV2, SC3_DF2P_GLU, /* then */
       SC3_DF2P_LAST, SC3_DF2P_SHORT, SC3_DF2P_SELECT, SC3_DF2P_MERGE, SC3_DF2P_STRIPS, SC3_DF2P_EXACT, SC3_DF2P_OUT, SC3_DF2P_N };
struct sc3_df2_ctr { _Alignas(128) atomic_uint v; };
struct sc3_df2_top { float v[SC3_DF2_TOPK]; uint32_t id[SC3_DF2_TOPK], n; };
struct sc3_df2 {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t vtcm_size;
    const struct sc3_df2_file *f; uint64_t w; /* the header; where the file lies, for DMA */
    uint32_t base;                 /* what pos counts from: only the rows of taps lie by the text's own positions */
    uint32_t n, M, pos;            /* context: positions pos - n .. pos - 1; the block: pos .. pos + M - 1. M = 0 or 2 to 8, n + M <= 16 */
    const __fp16 *taps;            /* [2048][5][2048], the row of position p at p % 2048 */
    const float *cs;               /* [n + M][2][64]: cos and sin of position pos - n + i times 10^(-7 j / 64) */
    const float *emb;              /* [2][2048]: the known token's embedding, the mask's */
    uint64_t kv;                   /* the ring, 5 SC3_DF2_KV_LAYER */
    uint64_t head; uint32_t head_mode; /* the target's output matrix, vocab x 2,048 */
    uint32_t *ids; float *score, *gate; /* [M][16], [M][16] falling, [M][256]; row 0 stays as it is */
    /* set by sc3_df2_reset */
    uint32_t mt, ng, kt, ku, vu, nk, nv, pieces, tg[2], ntg, gl[64]; /* rows of tiles of queries; groups of the ring in use and, with the block's own, columns; transfers of keys and values; groups that get new tokens */
    uint32_t nseq, nrg, rg[8][2];  /* the stream: ranges of blocks */
    uint32_t nph; uint8_t ph[64][2];
    uint32_t pb, sb, nb, act_b;    /* A: pairs and strips a block, blocks; bytes of a staged input of the output matrix */
    uint16_t kf[8][SC3_DF2_ROWS];  /* factors of the inputs, by what they are for */
    uint32_t lim[65][2];           /* valid columns of a group: below [0], but not [1] */
    atomic_int err; struct sc3_df2_ctr prog[SC3_DF2_HVX], hmx, freed, secs, kvgo, landed[64], par_in[SC3_DF2_NSEC], kv_in[SC3_DF2_NL], anext[SC3_DF2_HVX], adone;
    struct { _Alignas(128) uint32_t s, sub, mat, par, kv, blk, in, out, store; uint32_t tag[256]; } th[SC3_DF2_HVX + 1u];
    uint32_t thr[SC3_DF2_MAX_M], nc[SC3_DF2_MAX_M]; uint16_t cv[SC3_DF2_MAX_M][SC3_DF2_CAP]; uint32_t ci[SC3_DF2_MAX_M][SC3_DF2_CAP]; /* by row: rough scores up to here cannot be among the best any more; the list */
    uint32_t best[SC3_DF2_MAX_M][SC3_DF2_CAND]; uint32_t nitem; struct { uint16_t strip; uint8_t rows, pad; } item[SC3_DF2_MAX_M * SC3_DF2_CAND]; uint16_t *at; /* [vocab / 32] scratch, or NULL: strips are then not shared */
    struct sc3_df2_top top[SC3_DF2_HVX][SC3_DF2_MAX_M];
};
int sc3_df2_file_ok(const struct sc3_df2_file *f, uint64_t bytes); /* 1 if the header is one of ours and the file as long as it says */
int sc3_df2_reset(struct sc3_df2 *o); /* before the threads start; 0, or -77: cannot run this way */
int sc3_df2_poll(struct sc3_df2 *o, dma_ring *r, uint32_t tid); /* one step of a thread: 0 waiting, 1 advanced, 2 finished, negative: the first error of any thread (its queue may still hold transfers). Thread 7 holds HMX */
void sc3_df2_fail(struct sc3_df2 *o, int rc);
void sc3_df2_copy(__fp16 *y, const __fp16 *x); /* 2,048 halves; asks for the next row, too */
#endif
