#ifndef SC3_QSA_BLOCKS_H
#define SC3_QSA_BLOCKS_H
/* Pooled keys in blocks of 32 (SC3_QWEN4_QSA_BLOCKS): one vector serves 32 pools, and a block is also four HMX weight tiles.
 * Block: 64 vectors; word i of vector k = values 2k (low half) and 2k + 1 of pool i. Unused pools of the last block hold zeros or
 * an earlier use; their scores are to be ignored. Blocks are 128-byte aligned. */
#include <stdint.h>
#define SC3_QSAB_BYTES 8192u
#define SC3_QSAB_Q     32768u /* bytes of a prepared query */
#define SC3_QSAB_AREA(pools) ((((uint64_t)(pools) + 31u) / 32u) * SC3_QSAB_BYTES)
void sc3_qsab_put(uint16_t *blocks, uint32_t pool, const uint16_t *row);   /* one pool's 128 halves */
void sc3_qsab_get(const uint16_t *blocks, uint32_t pool, uint16_t *row);
void sc3_qsab_query(const float *q, uint8_t *out);                          /* [4][128], normed and turned; rounded to halves */
/* n blocks -> 32 n scores, the sum of the four heads' positive products over sqrt(128). -55: one of the first `pools` is not finite */
int sc3_qsab_score(const uint8_t *blocks, uint32_t n, uint32_t pools, const uint8_t *query, float *scores);
#endif
