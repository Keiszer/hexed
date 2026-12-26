#ifndef SC3_GDN_TOKENS_H
#define SC3_GDN_TOKENS_H
/* GDN for several tokens in one pass (SC3_TWO_TOK, default OFF; needs SC3_ALL_FORMATS and SC3_QWEN4_GDN_OPT2).
 * Outputs, history and state equal those of the same tokens run one at a time, bit for bit.
 *
 * state[0] and ring[0] hold the past on entry. After the pass state[i], ring[i] hold it as it is after token i, so
 * a rejected draft only means going on from an earlier one. NULL for i > 0 keeps no copy: that token then updates
 * the last one before it in place (prompts, where no token is ever taken back). */
#include <stdint.h>
#include "sc3_gdn_opt.h"
#define SC3_TOK_MAX 4u             /* tokens per pass: 1 + the longest draft */
#define SC3_GDN_TOK_WS 115328u     /* workspace per token, laid out as for one token */
struct sc3_gdn_tokens {
    uint32_t n, phase;             /* phase 0 beta/alpha + gate, 1 conv + norm, 2 step + gated norm, 3 drop the queued loads */
    const float *x[SC3_TOK_MAX];
    uint8_t *ws[SC3_TOK_MAX];
    float *state[SC3_TOK_MAX], *ring[SC3_TOK_MAX];
    const uint8_t *ba_w; uint32_t bf16;
    const float *conv_w, *dt, *a, *norm; float eps;
};
/* parts of a token's workspace */
#define SC3_GT_QKVZ(w)  ((float *)(w))
#define SC3_GT_BA(w)    ((float *)((w) + 49152u))
#define SC3_GT_CONV(w)  ((float *)((w) + 49408u))
#define SC3_GT_STEP(w)  ((float *)((w) + 82176u))
#define SC3_GT_GATED(w) ((float *)((w) + 98560u))
#define SC3_GT_G(w)     ((float *)((w) + 114944u))
#define SC3_GT_BETA(w)  ((float *)((w) + 115072u))
#define SC3_GT_ERR(w)   ((int32_t *)((w) + 115200u))
/* one thread's share of the phase; 0 or -41 */
int sc3_gdn_tokens_share(const struct sc3_gdn_tokens *t, dma_ring *r, uint8_t *vtcm, uint32_t tid, uint32_t nth);
#endif
