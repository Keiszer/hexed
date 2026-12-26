#ifndef SC3_QWEN4_INDEXER_H
#define SC3_QWEN4_INDEXER_H

#include <stdint.h>
#include "sc3_session_layout.h"

/* Q4b session-local QSA indexer step (scalar correctness implementation).
 * Returns 0 on success, -55 on non-finite input/score. */
int sc3_qsa_decode_step(const uint16_t *wq_bf16, const uint16_t *wk_bf16,
                        const float *q_norm, const float *k_norm,
                        const float *x, const float *rope_tab, uint32_t pos,
                        float eps, uint32_t capacity, uint32_t replace,
                        struct sc3_qsa_state *st,
                        uint16_t *raw, uint16_t *pools, uint32_t *meta,
                        float *scores, uint32_t *sel, float *q_normed_out);

#endif /* SC3_QWEN4_INDEXER_H */
