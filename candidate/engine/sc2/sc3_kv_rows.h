#ifndef SC3_KV_ROWS_H
#define SC3_KV_ROWS_H
/* The attention's cached rows (256 numbers, keys or values of one head) in 8, 5 or 4 bits. Every reader of the engine takes groups of four rows as they are in 8 bits: four times 256 int8 and
 * 8 scales in f32, 1,152 bytes. The smaller ones are only how a group lies in memory; it becomes such a group again when it is fetched, without any loss of its own.
 *   Q8  as above
 *   Q4  4 x 128 bytes: number i in the low half of byte i, number 128 + i in the high half; then 4 x 8 scales in f16.                      576 bytes, like ggml's Q4_0
 *   Q5  the same, and between them 4 x 32 bytes with the fifth bits: bit b of byte j is that of number 32 b + j.                            704 bytes, like ggml's Q5_0
 * One scale for 32 numbers: the one of largest magnitude, divided by -8 (-16). A code c is c - 8 (c - 16) times the scale. Unpacked, the scale is positive and
 * the codes reach 120 (112), as the readers expect it. */
#include <stdint.h>
enum { SC3_KV_Q8, SC3_KV_Q5, SC3_KV_Q4, SC3_KV_N };
#define SC3_KV_TYPES(k, v) ((uint32_t)(k) | (uint32_t)(v) << 16) /* sc3_fa_layer.kv_type */
#define SC3_KV_K(t) ((t) & 0xFFFFu)
#define SC3_KV_V(t) ((t) >> 16)
#define SC3_KV_NAMES "q8_0", "q5_0", "q4_0"
#define SC3_KV_FULL 1152u
static inline uint32_t sc3_kv_group(uint32_t type) { return type == SC3_KV_Q4 ? 576u : type == SC3_KV_Q5 ? 704u : SC3_KV_FULL; } /* bytes of four rows */
static inline uint64_t sc3_kv_plane(uint32_t type, uint32_t rows) { return (uint64_t)(rows / 4u) * sc3_kv_group(type); }       /* of one head; rows: a multiple of 4 */
/* The same three for the general steps, whose heads have 64 to 512 numbers: tiles of 32 positions and 32 numbers of a head (sc3_session_dsp/sc3_kv_tiles.h), keys and values each in a kind of its own,
 * SC3_KV_TYPES(k, v). SC3_KV_HALF: the matrix unit's own tile, in half precision */
enum { SC3_KV_HALF, SC3_KV_TILE8, SC3_KV_TILE5, SC3_KV_TILE4, SC3_KV_TILES };
#define SC3_KV_TILE(t) ((t) == SC3_KV_TILE8 ? 1088u : (t) == SC3_KV_TILE5 ? 704u : (t) == SC3_KV_TILE4 ? 576u : 2048u) /* bytes */
#define SC3_KV_TILE_NAMES "f16", SC3_KV_NAMES
#ifdef __hexagon__
void sc3_kv_store(uint32_t type, const float *x, uint8_t *plane, uint32_t row);      /* Q5 and Q4: 256 numbers -> row `row` of a head; other rows of its group stay as they are */
void sc3_kv_full(uint32_t type, const uint8_t *group, uint8_t *full, uint32_t n);    /* n groups, one after the other -> 1,152 bytes each. n = 1: full may be group itself */
/* threads 0 and 1: this token's key and value rows of head kv (0 or 1) in a cache of any kind */
void sc3_fa_kv_append(const float *k_normed, const float *v_buf, uint8_t *k_cache, uint8_t *v_cache, uint32_t pos, uint32_t seq_max, uint32_t kv, uint32_t types);
/* sc3_fa_opt_decode_worker over a cache of any kind; sel consists of whole groups of four, the last may be unfinished. Slower: every row is unpacked for every token */
int sc3_fa_kv_decode_worker(const float *q_normed, const float *qgate_buf, const uint8_t *k_cache, const uint8_t *v_cache, uint32_t n_vis, uint32_t seq_max, float kq_scale, float *pregate_out, float *gated_out,
                            const uint32_t *sel, uint32_t types, uint32_t ti);
#endif
#endif
