// sampler_test: hexed's sampler against llama.cpp's own chain on random scores: the same tokens to choose from, with the same probabilities.
#include "../sampler.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
using namespace hexed;
static std::vector<float> blocks(const std::vector<float> & row) { // as he_row.h makes them
    std::vector<float> h((row.size() + 63) / 64, -INFINITY); for (size_t i = 0; i < row.size(); i++) { float & x = h[i / 64]; if (!std::isfinite(row[i])) x = NAN; else if (x == x) x = std::max(x, row[i]); } return h;
}
int main() {
    std::mt19937 g(5); int bad = 0, done = 0; const auto check = [&](bool ok, const char * what, int t) { done++; if (!ok && bad++ < 10) printf("FAIL %s, case %d\n", what, t); };
    for (int t = 0; t < 600; t++) {
        const uint32_t n = t % 3 ? 500 : 20000; std::vector<float> row(n); std::normal_distribution<float> d(0, t % 5 ? 3.f : 0.5f); for (auto & x : row) x = d(g); if (t % 7 == 0) for (int i = 0; i < 5; i++) row[g() % n] = 12;
        const auto one = [&](std::initializer_list<double> l) { return *(l.begin() + (std::ptrdiff_t) (g() % l.size())); };
        Sampling s; s.temp = one({ 0.3, 0.7, 1, 1.5 }); s.top_k = (int) one({ 0, 1, 5, 20, 100, 100000 }); s.top_p = one({ 0.1, 0.5, 0.8, 0.95, 1 }); s.min_p = one({ 0, 0, 0.05, 0.3 }); s.repeat_penalty = one({ 1, 1, 1.1, 1.8 }); s.presence_penalty = one({ 0, 0, 1.5, -1 }); s.repeat_last_n = (int) one({ 0, 3, 64 }); s.seed = g();
        if (s.top_k == 0 && s.top_p == 1 && s.min_p == 0 && n > 500) s.top_p = 0.99;
        llama_sampler * c = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(c, llama_sampler_init_penalties((int32_t) n, s.repeat_last_n, (float) s.repeat_penalty, 0, (float) s.presence_penalty)); llama_sampler_chain_add(c, llama_sampler_init_top_k(s.top_k)); llama_sampler_chain_add(c, llama_sampler_init_top_p((float) s.top_p, 1)); llama_sampler_chain_add(c, llama_sampler_init_min_p((float) s.min_p, 1)); llama_sampler_chain_add(c, llama_sampler_init_temp((float) s.temp)); llama_sampler_chain_add(c, llama_sampler_init_dist(1));
        Sampler m(s); for (int i = 0; i < 90; i++) { const uint32_t id = i % 4 ? g() % n : (uint32_t) (std::max_element(row.begin(), row.end()) - row.begin()); m.accept(id); llama_sampler_accept(c, (llama_token) id); }
        std::vector<llama_token_data> a(n); for (uint32_t i = 0; i < n; i++) a[i] = { (llama_token) i, row[i], 0 }; llama_token_data_array arr = { a.data(), n, -1, false }; llama_sampler_apply(c, &arr); llama_sampler_free(c);
        const auto copy = row; Sampler known(m); const int64_t id = m.pick(row.data(), n); check(copy == row, "the row is put back", t);
        const auto high = blocks(row); const int64_t also = known.pick(row.data(), n, high.data()); bool same = also == id && copy == row && known.candidates().size() == m.candidates().size();
        for (size_t i = 0; same && i < m.candidates().size(); i++) same = known.candidates()[i].id == m.candidates()[i].id && known.candidates()[i].p == m.candidates()[i].p;
        check(same, "the same with the highest of every block", t);
        std::vector<double> p(n), q(n); size_t kept = 0; for (size_t i = 0; i < arr.size; i++) if (arr.data[i].p > 0) { p[(size_t) arr.data[i].id] = arr.data[i].p; kept++; } double off = 0; for (const auto & x : m.candidates()) q[x.id] = x.p; for (uint32_t i = 0; i < n; i++) off += std::fabs(p[i] - q[i]);
        /* a sum of floats can fall on the other side of top-p by one last token; equal scores may be cut in another order */
        const double last = m.candidates().back().p; check(off < 1e-3 || (std::llabs((long long) kept - (long long) m.candidates().size()) <= 1 && off < 2.5 * last + 1e-3) || t % 7 == 0, "same candidates and probabilities", t); check(id >= 0 && q[(size_t) id] > 0, "the pick is a candidate", t);
    }
    // picks follow the probabilities, are repeatable, and change with the seed
    std::vector<float> row = { 0, std::log(2.f), std::log(3.f), -INFINITY }; row[3] = -50; Sampling s; s.seed = 7; Sampler a(s), b(s); s.seed = 8; Sampler c(s); int hits[4] = {}, differ = 0; for (int i = 0; i < 60000; i++) { const auto x = a.pick(row.data(), 4); hits[x]++; if (x != b.pick(row.data(), 4)) differ = 100000; differ += x != c.pick(row.data(), 4); }
    check(std::abs(hits[0] - 10000) < 450 && std::abs(hits[1] - 20000) < 600 && std::abs(hits[2] - 30000) < 650 && !hits[3], "shares", hits[0]); check(differ > 1000 && differ < 60000, "seeds", differ);
    for (const float x : { NAN, INFINITY, -INFINITY }) { row[1] = x; check(a.pick(row.data(), 4) == -1, "unusable number", 0); check(a.pick(row.data(), 4, blocks(row).data()) == -1, "unusable number, by its block", 0); } s.temp = 0; Sampler z(s); row = { 1, 5, 5, 2 }; check(z.pick(row.data(), 4) == 1, "greedy takes the first", 0);
    std::vector<float> big(248320); std::normal_distribution<float> d(0, 2); for (auto & x : big) x = d(g); big[7] = 14; big[99] = 13;
    for (int k : { 20, 0 }) { Sampling q; q.top_k = k; q.top_p = 0.95; Sampler m(q); m.pick(big.data(), 248320); const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 50; i++) m.pick(big.data(), 248320); printf("top-k %d: %.3f ms a token\n", k, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50); const auto h = blocks(big); const auto t1 = std::chrono::steady_clock::now(); for (int i = 0; i < 50; i++) m.pick(big.data(), 248320, h.data()); printf("  with the highest of every block: %.3f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 50); }
    printf("%d of %d checks pass\n", done - bad, done); return bad != 0;
}
