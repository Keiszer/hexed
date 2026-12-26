#ifndef SC3_QWEN4_PLE_H
#define SC3_QWEN4_PLE_H
/* Qwen4 engram ("PLE") step after its two matrix multiplies. DSP-only, one thread.
 *   key[s], q[s] = rmsnorm(key[s]) * nk[s], rmsnorm(res[s]) * nq[s]      4 streams of 2048
 *   d = dot(key[s], q[s]) / sqrt(2048);  g[s] = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
 *   x[s]  = rmsnorm(val * g[s]) * nc[s]
 *   y     = conv0 * x[t-9] + conv1 * x[t-6] + conv2 * x[t-3] + conv3 * x[t]
 *   res[s] += val * g[s] + silu(y)
 * hist holds x of the last 9 tokens; row `slot` = t % 9 is the oldest and is replaced. */
#include <stdint.h>
struct sc3_ple_job {
    const float *key;           /* [8192] */
    const float *val;           /* [2048] */
    const float *nk, *nq, *nc;  /* [8192] */
    const float *conv;          /* [4][8192] */
    float *hist;                /* [9][8192] */
    float *res;                 /* [8192] */
    float eps;
    uint32_t slot;
};
/* All pointers 128-byte aligned. 0, or -55 (not finite) with hist and res untouched. */
int sc3_ple_step(const struct sc3_ple_job *j);
#ifdef SC3_TWO_TOK
/* Two consecutive tokens on 8 threads, each with one stream of one token: the same operations as two calls of sc3_ple_step, so the same bits.
 * j[1].slot = (j[0].slot + 1) % 9. The second token reads the rows of 9, 6 and 3 tokens ago, never the one the first token writes.
 * Phase 0 only reads and leaves 0 or -55 in rc[]; phase 1, to be run when all are 0, changes hist and res. */
struct sc3_ple2 { struct sc3_ple_job j[2]; float gate[8], norm[8]; int rc[8]; uint32_t phase; };
void sc3_ple2_share(struct sc3_ple2 *p, uint32_t tid);
#endif
#endif
