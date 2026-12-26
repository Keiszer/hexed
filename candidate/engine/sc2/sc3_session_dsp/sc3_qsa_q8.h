#ifndef SC3_QSA_Q8_H
#define SC3_QSA_Q8_H
/* The indexer's choice with pooled keys in 8 bits first: approximate scores for all pools, exact ones (16-bit keys, 32-bit query) only for
 * those within SC3_QSA8_BAND of the limit. On real inputs (ten layers, 2,000 queries, 2026-12-24) the approximation was off by at most 0.16
 * and a band of 0.1 to 0.2 gave the exact choice; skipping blocks by bounds saved nothing.
 * Block of 32 pools, 4,224 bytes: 32 vectors, word i of vector k = values 4k .. 4k + 3 of pool i; then 32 floats, the pools' steps. */
#include <stdint.h>
#define SC3_QSA8_BYTES 4224u
#define SC3_QSA8_Q     16512u /* bytes of a prepared query, 128-byte aligned */
#define SC3_QSA8_BAND  0.2f
int  sc3_qsa8_put(uint8_t *blocks, uint32_t pool, const uint16_t *row); /* one pool's 128 halves; -55: not finite */
int  sc3_qsa8_query(const float *q, uint8_t *out);                      /* [4][128], normed and turned; -55: not finite */
void sc3_qsa8_score(const uint8_t *blocks, uint32_t n, const uint8_t *query, float *scores); /* n blocks -> 32 n scores */
/* The best 512 of n candidates by exact score, rising (all, if there are no more); ties go to the lower one. Candidate i is pool map[i] below had, else
 * i - had + base; rows: [pools][128] halves. scores: from sc3_qsa8_score, aligned, whole vectors. near: SC3_QSA8_WORK words, aligned, in cached memory: it is used word by word, which is slow in VTCM. *exact: scored exactly.
 * More than SC3_QSA8_NEAR candidates near the limit: all are scored exactly, and scores then holds those. Returns the count, or below 0 */
#ifndef SC3_QSA8_NEAR
#define SC3_QSA8_NEAR 4096u
#endif
#define SC3_QSA8_WORK (3u * (SC3_QSA8_NEAR + 32u)) /* the candidates; exact scores; which candidates get one */
#define SC3_QSA8_ROOM (SC3_QSA8_WORK + 1024u) /* and 1,024 words for the caller: threads have little stack */
extern uint32_t sc3_qsa8_room[8][SC3_QSA8_ROOM]; /* one a thread */
int  sc3_qsa8_pick(float *scores, uint32_t n, const uint16_t *rows, const uint32_t *map, uint32_t had, uint32_t base, const float *q, uint32_t *near, uint32_t *at, uint32_t *exact);
/* the same in three parts, for more than 512 candidates: list; exact scores of candidates from .. to of c->k (from: a multiple of 4), by any threads; end */
struct sc3_qsa8_choice { uint32_t np, n, sure, k, all; };
int  sc3_qsa8_list(const float *scores, uint32_t n, uint32_t *near, struct sc3_qsa8_choice *c); /* 0, or below 0 */
void sc3_qsa8_exact_rows(const uint16_t *rows, uint32_t n, const float *q, float *x); /* of n rows side by side; x has room for three more */
void sc3_qsa8_exact(const struct sc3_qsa8_choice *c, const uint16_t *rows, const uint32_t *map, uint32_t had, uint32_t base, const float *q, uint32_t *near, uint32_t from, uint32_t to);
uint32_t sc3_qsa8_rank(const float *x, uint32_t n, uint32_t want, uint32_t *ties); /* bits of the score of rank want among n exact ones (aligned, >= +0); *ties: how many of its equals belong to the best */
int  sc3_qsa8_end(const struct sc3_qsa8_choice *c, float *scores, const uint16_t *rows, const uint32_t *map, uint32_t had, uint32_t base, const float *q, const uint32_t *near, uint32_t *at, uint32_t *exact);
/* the layout with SC3_QWEN4_QSA_Q8: the rows, whole blocks of 32 pools, then their 8-bit blocks */
#define SC3_QSA8_BLOCKS(capacity) (((capacity) / 4u + 31u) / 32u)
#define SC3_QSA8_OF(rows, capacity) ((uint8_t *)(rows) + (size_t)SC3_QSA8_BLOCKS(capacity) * 8192u)
#define SC3_QSA8_POOL_BYTES(capacity) ((uint64_t)SC3_QSA8_BLOCKS(capacity) * (8192u + SC3_QSA8_BYTES))
#endif
