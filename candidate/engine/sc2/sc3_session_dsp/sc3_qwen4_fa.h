#ifndef SC3_QWEN4_FA_H
#define SC3_QWEN4_FA_H

#include <stdint.h>

/* Q4a: Per-head QK RMSNorm (hd=256, eps) + NEOX partial IMRoPE (n_rot=64,
 * host-built fp64 cos/sin[32], dims 64..255 bit-untouched).
 * Worker ti in 0..nth-1 (nth=8):
 *   - Q heads: h = 2*ti, 2*ti+1 from qgate_buf + h*512 -> q_normed + h*256
 *   - K heads: ti < 2 handles kv = ti from k_buf + kv*256 -> k_normed + kv*256 */
void sc3_fa_qk_norm_rope_worker(const float *qgate_buf, const float *k_buf,
                                const float *q_norm, const float *k_norm,
                                const float *rope_cos, const float *rope_sin,
                                float eps,
                                float *q_normed, float *k_normed,
                                uint32_t ti, uint32_t nth);

/* Q4a: Blocked Q8_0 hd=256 KV append at position pos (288 B/row: 256 int8 + 8 fp32 scales,
 * 16 tokens per block, 2 KV heads). */
void sc3_fa_kv_append_q80(const float *k_normed, const float *v_buf,
                          uint8_t *k_cache, uint8_t *v_cache,
                          uint32_t pos, uint32_t kv_seq_max);

/* Q4a: Dense hd=256 Flash-Decoding (16 Q / 2 KV, G=8) + sigmoid output gate.
 * Worker ti in 0..nth-1 (nth=8) handles Q heads h = 2*ti, 2*ti+1 (kv = ti / 4).
 * Writes pre-gate attention output to pregate_out[16*256] AND post-gate output
 * (pregate * sigmoid(gate)) to gated_out[16*256] (separate reporting per Contract §7.2.3).
 * Returns 0 on success, -55 on NaN/Inf score/logit. */
int sc3_fa_dense_decode_worker(const float *q_normed, const float *qgate_buf,
                               const uint8_t *k_cache, const uint8_t *v_cache,
                               uint32_t n_vis, uint32_t kv_seq_max, float kq_scale,
                               float *pregate_out, float *gated_out,
                               uint32_t ti, uint32_t nth);

#ifdef SC3_QWEN4_FA_OPT
/* Faster forms of the two steps above (sc3_qwen4_fa_opt.c). The cache bytes are the same; the decode sums run in
 * another order, so its last bits differ. append handles one key/value head, right after that head is normalized. */
void sc3_fa_opt_append(const float *k_normed, const float *v_buf, uint8_t *k_cache, uint8_t *v_cache,
                       uint32_t pos, uint32_t kv_seq_max, uint32_t kv);
void sc3_fa_opt_row(const float *src, uint8_t *dst); /* one row in 8 bits */
/* n (at most 16) rows from `first` on, or those of r: *k and *v get their 288 bytes each, one after the other */
typedef int (*sc3_fa_rows_fn)(void *arg, const uint32_t *r, uint32_t first, uint32_t n, const uint8_t **k, const uint8_t **v);
int sc3_fa_opt_decode_by(const float *q_normed, const float *qgate_buf, uint32_t n_vis, float kq_scale, float *pregate_out, float *gated_out, const uint32_t *sel, sc3_fa_rows_fn rows, void *arg, uint32_t ti, void *work);
#define SC3_FA_BY_WORK 4096u
int sc3_fa_opt_decode_worker(const float *q_normed, const float *qgate_buf,
                             const uint8_t *k_cache, const uint8_t *v_cache,
                             uint32_t n_vis, uint32_t kv_seq_max, float kq_scale,
                             float *pregate_out, float *gated_out,
#ifdef SC3_QWEN4_QSA_ATTN
                             /* The n_vis rows to attend to, ascending, as the indexer selects them; NULL: rows 0 .. n_vis-1.
                              * With rows 0 .. n_vis-1 listed, the result has the same bits as with NULL. */
                             const uint32_t *sel,
#endif
                             uint32_t ti, uint32_t nth);
#endif

#ifdef SC3_QWEN4_FA_ROWS
#include <stddef.h>
/* The same decode with the rows shared out among the threads instead of the queries (sc3_qwen4_fa_rows.c): every thread runs worker with its own part, and
 * when all are done merge. sel: the rows to attend to, ascending, or NULL for 0 .. n_vis-1. part: 128-aligned, stride bytes from thread to thread.
 * 0, or -55 when a score is not finite. */
struct sc3_fa_part { /* for the eight queries of one key/value head */
    float acc[8][256] __attribute__((aligned(128))), top[32], sum[32]; /* a query's sums of values; the best scores, and the sums of weights, of all eight in one vector */
    float s[8][32], y[8][32], z[8][32]; int16_t q[8][256], k[32][256], v[32][256]; /* a block's scores and weights; the queries, and 32 rows unpacked, as whole numbers; v two rows side by side */
    uint8_t spread[8][128], room[8][4 * 288]; /* how scales are spread; rows that are not four neighbours */
    int32_t most[32]; float unit[8][32]; /* the largest scales so far, as bits; the scores' units by query, in every lane */
};
int sc3_fa_rows_worker(const float *q_normed, const uint8_t *k_cache, const uint8_t *v_cache, uint32_t n_vis, uint32_t kv_seq_max, float kq_scale,
                       const uint32_t *sel, struct sc3_fa_part *part, uint32_t ti, uint32_t nth);
/* the worker in steps, for a caller that brings the rows itself: begin (0 or -55), then its blocks of up to 32 rows, then end (0 or -55). k, v: the key/value head's cache; the rows are
 * r[0 .. n-1], or first .. first + n - 1 when r is NULL. at_k, at_v: NULL, or where the eight groups of four rows are, 128-aligned (1,152 bytes each); NULL in them: read from the cache */
int sc3_fa_rows_begin(const float *q_normed, float kq_scale, struct sc3_fa_part *part, uint32_t kv);
void sc3_fa_rows_block(struct sc3_fa_part *part, const uint8_t *k, const uint8_t *v, const uint32_t *r, uint32_t first, uint32_t n, const uint8_t *const *at_k, const uint8_t *const *at_v);
int sc3_fa_rows_end(const struct sc3_fa_part *part);
/* thread ti's blocks of nb, for the key/value head it serves */
static inline void sc3_fa_rows_share(uint32_t nb, uint32_t ti, uint32_t nth, uint32_t *kv, uint32_t *from, uint32_t *to) { const uint32_t half = nth / 2u, me = ti % half; *kv = ti / half; *from = nb * me / half; *to = nb * (me + 1u) / half; }
int sc3_fa_rows_merge(const struct sc3_fa_part *part, size_t stride, const float *qgate_buf, float *pregate_out, float *gated_out, uint32_t ti, uint32_t nth);
#endif

/* Unit-test helper: single-head NEOX partial IMRoPE (hd=256, n_rot=64) */
void sc3_fa_rope_head256(const float *in, const float *rope_cos, const float *rope_sin, float *out);

#endif /* SC3_QWEN4_FA_H */
