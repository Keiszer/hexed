/* Q2-1 scalar MoE router (pure scalar, host-compilable).
 * Oracle-literal form: full softmax over n logits -> top-k on probs
 * (largest first, ties -> lower index) -> renorm by clamped selected
 * sum. No w_scale multiply (frozen w_scale=0 semantics; table
 * validation accepts only 0.0f/1.0f bit patterns). */
#ifndef ENGINE_SC2_SC3_MOE_ROUTE_H
#define ENGINE_SC2_SC3_MOE_ROUTE_H

#include <stdint.h>

#define SC3_MOE_ROUTE_OK 0
#define SC3_MOE_ROUTE_EARG (-46) /* k>n, k>32, n>1024, null, k==0 */
#define SC3_MOE_ROUTE_ENAN (-45) /* NaN/Inf logit present */

/* clamp(sum, 6.103515625e-5, inf): llama-graph route renorm floor (eps=0 arm). */
float sc3_moe_clamp_sel_sum(float sel_sum);
int sc3_moe_route_row(const float *logits, uint32_t n, uint32_t k,
                      uint32_t *ids, float *weights, float *probs_scratch);

#endif
