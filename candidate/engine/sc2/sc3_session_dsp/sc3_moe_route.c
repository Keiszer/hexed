/* Q2-1 scalar MoE router: see sc3_moe_route.h. */
#include "sc3_moe_route.h"

#include <math.h>
#include <stddef.h>

float sc3_moe_clamp_sel_sum(float sel_sum) {
    return sel_sum < 6.103515625e-5f ? 6.103515625e-5f : sel_sum;
}

int sc3_moe_route_row(const float *logits, uint32_t n, uint32_t k,
                      uint32_t *ids, float *weights, float *probs_scratch) {
    if (!logits || !ids || !weights || !probs_scratch) return SC3_MOE_ROUTE_EARG;
    if (n == 0 || n > 1024u || k == 0 || k > 32u || k > n) return SC3_MOE_ROUTE_EARG;
    float mx = logits[0];
    for (uint32_t i = 0; i < n; i++) {
        float v = logits[i];
        if (isnan(v) || isinf(v)) return SC3_MOE_ROUTE_ENAN;
        if (v > mx) mx = v;
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float p = expf(logits[i] - mx);
        probs_scratch[i] = p;
        sum += p;
    }
    /* sum > 0 always (max term contributes expf(0)=1). */
    for (uint32_t i = 0; i < n; i++) probs_scratch[i] /= sum;
    float sel_sum = 0.0f;
    for (uint32_t s = 0; s < k; s++) {
        uint32_t best = 0;
        float bestp = probs_scratch[0];
        for (uint32_t i = 1; i < n; i++) {
            if (probs_scratch[i] > bestp) { /* strict: ties keep lower index */
                bestp = probs_scratch[i];
                best = i;
            }
        }
        ids[s] = best;
        weights[s] = bestp; /* provisional; renorm below */
        sel_sum += bestp;
        probs_scratch[best] = -1.0f; /* mask taken (probs are >= 0) */
    }
    float denom = sc3_moe_clamp_sel_sum(sel_sum);
    for (uint32_t s = 0; s < k; s++) weights[s] /= denom;
    return SC3_MOE_ROUTE_OK;
}
