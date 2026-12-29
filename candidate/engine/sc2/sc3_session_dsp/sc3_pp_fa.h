#ifndef SC3_PP_FA_H
#define SC3_PP_FA_H
/* An attention layer (16 query heads, 2 key/value heads of 256) for a batch of prompt tokens at pos, pos + 1, ... (SC3_PP_BATCH, default OFF).
 * All rows up to pos + M must be visible, at most 2,048: the indexer selects nothing away until then.
 *
 * Phases, each finished by all threads before the next:
 *   Q, K, V  the input matrices                         NORM  norms and positions of q and k; keys and values into the 8-bit cache
 *   TILES    all cached keys and values as weight tiles, so the result does not depend on how the prompt was cut into batches
 *   ATT      scores on HMX, softmax on HVX, weighted sums on HMX, gate; in units of 32 tokens of one head     OUT  the output matrix
 * In ATT the HVX threads take tasks from one list per unit u: inputs of u, softmax of u - LAG in 16 parts, results of u - 2 LAG. HMX does the
 * scores of u, then the sums of u - LAG. A task only waits for tasks taken earlier, so the threads cannot block each other.
 * -55: a value is not finite. After an error past K the cache rows from pos on are to be written again. */
#include <stdatomic.h>
#include <stdint.h>
#ifndef SC3_PPA_CTL
#include "sc3_pp_mat.h"
#include "sc3_kv_rows.h"
#endif
#include "sc3_pp_vec.h"
#define SC3_PPA_HVX   SC3_PP_VEC
#define SC3_PPA_POS   2048u
#define SC3_PPA_HEADS 16u
#define SC3_PPA_LAG   3u
#define SC3_PPA_RING  16u
#define SC3_PPA_TASKS 18u
/* VTCM in ATT */
#define SC3_PPA_KT    0u         /* [2][64][8] tiles: heads, 32 positions as outputs, dimensions as inputs */
#define SC3_PPA_VT    0x200000u  /* [2][8][64] tiles: heads, dimensions as outputs, positions as inputs */
#define SC3_PPA_KV_B  0x100000u
#define SC3_PPA_UNIT  0x400000u  /* ring of units: 8 tiles of queries, 64 of scores, then weights, 8 of sums */
#define SC3_PPA_UNIT_B 0x28000u
#define SC3_PPA_S     0x4000u
#define SC3_PPA_O     0x24000u
#define SC3_PPA_BIAS  0x680000u
#define SC3_PPA_FAC   0x680100u  /* f32[ring][32] */
#define SC3_PPA_GATE  0x680900u  /* sc3_pp_gate.h */
#ifdef SC3_QWEN4_QSA_BLOCKS
#define SC3_PPA_VTCM  0x7FF680u  /* over lists; 0x680A80 without */
#else
#define SC3_PPA_VTCM  0x680A80u
#endif
#define SC3_PPA_NEAR_B 32768u /* a thread's own scratch in cached memory: a vector for every tile of a block */
#define SC3_PPA_WORK(cap, lean) ((uint64_t)(cap) * ((lean) ? 26624ull : 34816ull)) /* bytes of scratch; the indexer's lists lie right behind it (SC3_PPE_LIST_AT) */
enum { SC3_PPA_Q, SC3_PPA_K, SC3_PPA_V, SC3_PPA_NORM, SC3_PPA_TILES, SC3_PPA_ATT, SC3_PPA_OUT, SC3_PPA_N };
/* Times of a layer with SC3_PP_PROF, ticks of 19.2 MHz: 0 the whole layer. For the ten steps below the seven vector threads summed: from 1 work, from 11 waiting inside the step
 * (for HMX or a matrix's weights), from 21 waiting for the other threads at its end; from 31 the work of HMX. 41 and 42 waiting for rows in KEYS and VALUES, part of their work;
 * 43 tokens, 44 blocks, 45 pools arranged in all blocks, 46 tiles of all blocks, 47 is 1: attention. Without lists KEYS is the tiles and SOFT all of ATT. */
enum { SC3_PPA_P_Q, SC3_PPA_P_K, SC3_PPA_P_V, SC3_PPA_P_NORM, SC3_PPA_P_PLAN, SC3_PPA_P_KEYS, SC3_PPA_P_SOFT, SC3_PPA_P_VALUES, SC3_PPA_P_GATE, SC3_PPA_P_OUT, SC3_PPA_P_N };
enum { SC3_PPA_D_ALL, SC3_PPA_D_WORK, SC3_PPA_D_WAIT = 11, SC3_PPA_D_END = 21, SC3_PPA_D_HMX = 31, SC3_PPA_D_ROWS = 41, SC3_PPA_D_M = 43, SC3_PPA_D_BLOCKS, SC3_PPA_D_SLOTS, SC3_PPA_D_WORDS, SC3_PPA_D_IS };
struct sc3_ppa_at { _Alignas(128) atomic_uint v; };
struct sc3_ppa {
    /* set by the caller; pointers 128-aligned except the norms */
    uint8_t *vtcm; uint32_t vtcm_size, M, pos, seq_max;
    const __fp16 *x; __fp16 *y;                     /* [M][2048] */
    uint64_t w[4]; uint32_t mode[4];                /* q with gate, k, v, output */
    const float *q_norm, *k_norm, *rope;            /* [256], [256]; [M][64]: 32 cosines and 32 sines from pos on */
    float eps, scale; uint8_t *k_cache, *v_cache; uint32_t kinds; /* of both, sc3_kv_rows.h */ uint32_t lean, qs, qh; /* lean, by the caller: qn lies in qg; from one token, one head of qn to the next */ uint8_t *work; uint8_t *near; /* near: SC3_PPA_NEAR_B a thread, in cached memory, not in work */
    uint32_t only_kv; /* 1: the layer ends when keys and values are in the cache, for any position and without a list: Q, attention and OUT are left out, y is not written */
    uint32_t direct;  /* 1: see SC3_PP_DIRECT */
    uint32_t table;   /* 1: see SC3_PP_KV_TABLE */
    uint32_t two;     /* 1: see SC3_PP_SOFT_TWO */
    uint32_t help;    /* 1: the thread of the matrix unit does norms, and parts of the softmax and gate, while it would only wait */
    /* state */
    __fp16 *qg, *k, *v, *qn, *gated;                /* [M][16][512], [M][2][256] twice, [M][16][256] twice */
    uint32_t blocks, units;
    atomic_int err; struct sc3_ppa_at phase, here, next, scored, summed, in[SC3_PPA_RING], soft[SC3_PPA_RING], out[SC3_PPA_RING];
    struct { _Alignas(128) uint32_t phase, there, have, q, seen;
#ifdef SC3_QWEN4_QSA_BLOCKS
        uint32_t held, cur, end, tile[4], sent[4]; /* rows on their way to this thread: tiles in slots cur, cur + 1, ... and their transfers */
#endif
#ifdef SC3_PP_PROF
        uint32_t step; uint64_t dma; /* what this thread did last, SC3_PPA_P_*; its time waiting for rows */
#endif
    } th[SC3_PP_VEC_MOST + 1u];
#ifndef SC3_PPA_CTL
    struct sc3_ppx mat;
#ifdef SC3_PXF
    struct sc3_pxf few; uint32_t few_on; /* the matrix in work goes through sc3_pp_mat_few.h: a small batch, SC3_FEW_ATT */
#endif
#endif
#ifdef SC3_QWEN4_QSA_BLOCKS
#ifdef SC3_PP_INT
    uint32_t ints; /* by reset: keys and values stay bytes, sc3_pp_fa_int.inc */
#endif
    const uint32_t *list; uint32_t kind, bt, kv; /* [M][512]; the phase, the block's first token, the head */
#ifdef SC3_PP_PROF
    uint32_t nblocks, nnews, nwords; /* for the times */
#endif
#endif
};
#ifdef SC3_QWEN4_QSA_BLOCKS
/* Attention over the rows the indexer picked (o->list set), for any position. Q, K, V, NORM and OUT as above; between them, for each key/value head all blocks of up to 32 tokens:
 * A pool the tokens of a block read has a slot in the key and value tiles and keeps it for as long as the blocks that follow leave it there; only new pools are loaded and arranged.
 * The rows of a tile come by DMA to the thread that arranges them, SC3_PPL_LD tiles under way at a time; the batch's own rows are written back to memory in PLAN, older ones
 * were by the caller (sc3_pp_hc_run writes everything back). Scattered l2fetches in a row do not load them all.
 *   PLAN  segments of blocks, each by one thread: tokens join a block until their pools do not fit. New pools take the lowest slots the block does not read. Every segment starts with empty slots
 *   then for each block   ROWS its queries, new keys and new values   HEADS for each query head h: scores on HMX, softmax, sums on HMX, gate; a ring of SC3_PPL_RING heads of scores
 * A token sees its listed pools and the rows of the pool that was open; one without a list (up to SC3_PPA_ALL pools) every row up to its own.
 * Results depend a little (rounding) on the order of the slots, so on how the prompt was cut into batches.
 * The plans lie at y until the output matrix writes it: the plan of a block from token t on at y + 2048 t: struct plan; u32 news[], slot << 18 | pool, slots going up, bit 31: only
 * zeros for a slot without a pool; at p->bits u32 [tokens][words], a bit for every row of the slots. */
#ifndef SC3_PPA_ALL
#define SC3_PPA_ALL   512u    /* pools in a list */
#define SC3_PPA_SLOTS 1536u   /* pools a block may read together */
#ifdef SC3_PP_INT
#define SC3_PPA_SLOTS_I 2048u /* with integers, whose tiles are smaller */
#endif
#endif
#ifndef SC3_PPA_SLOTS_I
#define SC3_PPA_SLOTS_I SC3_PPA_SLOTS
#endif
#define SC3_PPA_POOLS 262144u /* 1,048,576 tokens */
#define SC3_PPL_ST    192u    /* tiles of 32 rows, 8 slots */
#define SC3_PPL_ST_I  (SC3_PPA_SLOTS_I > 1536u ? 256u : 192u) /* with integers */
#define SC3_PPL_ST_B  0x60000u
#define SC3_PPL_KEY   0u        /* [192][8] tiles */
#define SC3_PPL_VAL   0x300000u /* [8][192] tiles */
#define SC3_PPL_SC    0x600000u /* [4][192] tiles: scores, then weights */
#define SC3_PPL_RING  4u
#define SC3_PPL_LAG   3u        /* sums of head h - 3 after the scores of head h */
#define SC3_PPL_QT    0x780000u /* [8][8] tiles */
#define SC3_PPL_OT    0x7A0000u /* [8][8] tiles */
#define SC3_PPL_LD    4u
#define SC3_PPL_LDS   0x7C0000u /* [7][4] rows of 8 pools */
#define SC3_PPL_LDS_B 9216u
#define SC3_PPL_BIAS  0x7FF000u
#define SC3_PPL_FAC   0x7FF100u /* f32[8][32] */
#define SC3_PPL_GATE_T 0x7FF500u /* sc3_pp_gate.h */
#define SC3_PPL_TAB_B 0x82000u  /* PLAN: a segment's table, when the segment has too few tokens for it at o->gated */
#define SC3_PPL_SEGS  14u
#define SC3_PPA_OPEN  320u      /* pools a segment's tokens may have open, PLAN */
_Static_assert(SC3_PPL_LDS + SC3_PP_VEC_MOST * SC3_PPL_LD * SC3_PPL_LDS_B <= SC3_PPL_BIAS && SC3_PPL_FAC + 1024u <= SC3_PPL_GATE_T && SC3_PPL_GATE_T + 384u <= SC3_PPA_VTCM && SC3_PPA_VTCM <= 0x800000u && SC3_PPL_SEGS * SC3_PPL_TAB_B <= SC3_PPL_BIAS, "attention over lists");
_Static_assert(SC3_PPL_RING > SC3_PPL_LAG && SC3_PPA_SLOTS <= SC3_PPL_ST * 8u && SC3_PPA_SLOTS % 8u == 0u && SC3_PPA_ALL < SC3_PPA_SLOTS && SC3_PPA_SLOTS_I >= SC3_PPA_SLOTS && SC3_PPA_SLOTS_I <= SC3_PPL_ST_I * 8u && SC3_PPA_SLOTS_I <= 2048u && SC3_PPA_SLOTS_I % 8u == 0u && SC3_PPA_SLOTS_I * 4u + SC3_PPA_POOLS * 2u <= SC3_PPL_TAB_B, "attention over lists");
enum { SC3_PPL_PLAN = 16, SC3_PPL_ROWS, SC3_PPL_HEADS };
#ifndef SC3_PPA_CTL
int sc3_ppa_poll_lists(struct sc3_ppa *o, dma_ring *r, uint32_t tid); /* what sc3_ppa_poll does with a list */
#endif
#endif
int sc3_ppa_reset(struct sc3_ppa *o); /* before the threads start: 0, or -77 */
#ifndef SC3_PPA_CTL
int sc3_ppa_poll(struct sc3_ppa *o, dma_ring *r, uint32_t tid); /* as sc3_ppx_poll */
#endif
void sc3_ppa_fail(struct sc3_ppa *o, int rc);
#endif
