// The sampler for engines written in C.
#include "engine_protocol.h"
#include "sampler.h"
extern "C" {
void * hx_sampler_new(const hx_generate * g, const uint32_t * prompt) {
    hexed::Sampling s; s.temp = g->temp; s.top_p = g->top_p; s.min_p = g->min_p; s.repeat_penalty = g->repeat_penalty; s.presence_penalty = g->presence_penalty; s.top_k = g->top_k; s.repeat_last_n = g->repeat_last_n; s.seed = g->seed;
    auto * z = new hexed::Sampler(s); const uint32_t k = g->repeat_last_n > 0 ? (uint32_t) g->repeat_last_n : 0u;
    for (uint32_t i = g->tokens > k ? g->tokens - k : 0u; i < g->tokens; i++) z->accept(prompt[i]);
    return z;
}
int64_t hx_sampler_pick(void * s, float * row, uint32_t n, const float * highest) { return static_cast<hexed::Sampler *>(s)->pick(row, n, highest); }
int64_t hx_sampler_judge(void * s, float * row, uint32_t n, const uint32_t * ids, const float * q, uint32_t nq, uint32_t x, const float * highest) { return static_cast<hexed::Sampler *>(s)->judge(row, n, ids, q, nq, x, highest); }
int64_t hx_sampler_judge_all(void * s, float * const * rows, uint32_t n, const float * const * highest, const void * const * offers, const uint32_t * sizes, const uint32_t * d, uint32_t k, uint32_t * kept) { return static_cast<hexed::Sampler *>(s)->judge_all(rows, n, highest, reinterpret_cast<const hexed::Sampler::Offer * const *>(offers), sizes, d, k, *kept); }
void hx_sampler_kept(void * s, double * v) { const auto * z = static_cast<hexed::Sampler *>(s); v[0] = z->expected[0]; v[1] = z->expected[1]; }
void hx_sampler_accept(void * s, uint32_t id) { static_cast<hexed::Sampler *>(s)->accept(id); }
void hx_sampler_free(void * s) { delete static_cast<hexed::Sampler *>(s); }
}
