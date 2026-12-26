/* The cached rows of the 16-query, 2-key/value attention for one token on the matrix unit (SC3_QWEN4_FA_TILES, default off).
 * A layer keeps the rows a token sees as tiles of halves, ready for HMX, in ordinary memory: a table of keys and one of values for each key/value head, 64 blocks of 32 rows,
 * a block 8 tiles for 256 values. The rows stay where they are from token to token; blocks come by transfer, one after another, and only new groups of four rows are arranged
 * from the 8-bit cache. HMX multiplies: scores = keys x 8 queries, sums = 8 lists of weights x values, a few blocks at a time; the threads only turn scores into weights.
 * Halves: a score of 16 to 32 is rounded to 1/64, so a weight to about 0.8 % (as in the prompt batches). The order of the rows changes the last bits.
 * A tile is 32 x 32: vector r / 2, half word 2 c + (r & 1) = row r, column c. */
#ifndef SC3_QWEN4_FA_TILES_H
#define SC3_QWEN4_FA_TILES_H
#include <stdint.h>
#include <hexagon_types.h>
#define SC3_FAT_BLOCKS 64u                          /* 512 groups of four rows; up to three single rows are a block of their own, never kept */
#define SC3_FAT_BLOCK  16384u
#define SC3_FAT_TAB    (SC3_FAT_BLOCKS * SC3_FAT_BLOCK)
/* four rows of the cache at r (n of them, the rest zero; r a multiple of 128) of 288 bytes each -> their place in the block at t: group g of 8 */
void sc3_fat_arrange(const uint8_t *r, uint32_t n, uint32_t g, uint8_t *t);
/* 64 of the 256 values (j: 0 to 3) of 8 queries times scale -> two of the 8 tiles at t. 0: one is not finite */
int sc3_fat_query(const float *q, float scale, uint32_t j, uint8_t *t);
/* HMX, by the thread that holds it. scl: 256 bytes, filled by sc3_fat_scl(scl, e): results times 2^-e */
void sc3_fat_scl(uint8_t *scl, uint32_t e);
void sc3_fat_scores(uint8_t *const *s, const uint8_t *const *keys, const uint8_t *q, const uint8_t *scl, uint32_t n);          /* s[i]: a tile for the block keys[i] */
void sc3_fat_sums(uint8_t *o, const uint8_t *const *w, const uint8_t *const *values, const uint8_t *scl, uint32_t n);        /* o: 8 tiles, the sum over n blocks */
/* a block's scores, its first n rows count: put together in place (four vectors); *top: the largest so far of every query, in lanes that belong to it (word 8 i + q, both halves) */
void sc3_fat_top(uint8_t *s, uint32_t n, HVX_Vector *top);
#define SC3_FAT_NONE 0xF400F400                      /* *top to begin with, and the score of a row that does not count: -16384 */
HVX_Vector sc3_fat_best(const HVX_Vector *top, uint32_t n); /* of n such vectors: in all lanes of a query */
/* the same block, with the largest of all: exp(score - best) as rows of a weight list, in place; *sum += them: 32 floats, lanes 8 i + q for query q */
void sc3_fat_soft(uint8_t *s, HVX_Vector best, HVX_Vector *sum);
/* query q of 8: its row of the n sums at o (8 tiles each) added up, times f -> pregate; times the sigmoid of gate -> gated; 256 floats each. 0: one is not finite */
int sc3_fat_out(const uint8_t *o, uint32_t n, uint32_t q, float f, const float *gate, float *pregate, float *gated);
#endif
