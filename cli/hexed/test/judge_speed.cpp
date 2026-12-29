// judge_speed.cpp: how long the program takes to judge a draft of 3 and of 7 tokens (rows as the NPU leaves them, 248,320 scores), one by one and as a whole: medians. Between two steps the NPU waits for this. mode 1: rows of the output layer in two stages
#include "sampler.h"
#include "../quasar/he_row.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
int main() {
    const uint32_t V = 248320; std::mt19937_64 g(3); std::normal_distribution<float> z(-4, 2.2f); std::vector<std::vector<float>> row(8, std::vector<float>(V)), high(8, std::vector<float>(HE_BLOCKS(V)));
    for (int mode = 0; mode < 2; mode++) for (uint32_t k : { 3u, 7u }) {
        for (auto & r : row) { for (auto & x : r) x = z(g); if (mode) { std::vector<float> f(V, -1e9f); for (int i = 0; i < 200; i++) { const uint32_t s = (uint32_t)(g() % (V / 32)); std::copy(r.begin() + s * 32, r.begin() + s * 32 + 32, f.begin() + s * 32); } r = f; } for (int i = 0; i < 12; i++) r[mode ? (size_t) (std::max_element(r.begin(), r.end()) - r.begin()) / 32 * 32 + (size_t) i : g() % V] = 14.f - .7f * (float) i; }
        for (int i = 0; i < 8; i++) he_row_full(row[i].data(), row[i].data(), V, high[i].data());
        hexed::Sampling s; s.top_k = 20; s.top_p = .95; s.seed = 5; hexed::Sampler m(s); std::vector<double> one, all; float * rows[8]; const float * hi[8]; const hexed::Sampler::Offer * of[8]; uint32_t nq[8], d[8]; std::vector<hexed::Sampler::Offer> q[8];
        for (uint32_t i = 0; i < 8; i++) { m.pick(row[i].data(), V, high[i].data()); for (const auto & c : m.candidates()) q[i].push_back({ c.id, (float) c.p }); rows[i] = row[i].data(); hi[i] = high[i].data(); of[i] = q[i].data(); nq[i] = (uint32_t) q[i].size(); d[i] = q[i][0].id; }
        for (int r = 0; r < 300; r++) { auto t = std::chrono::steady_clock::now(); const auto us = [&] { const auto n = std::chrono::steady_clock::now(); const double x = std::chrono::duration<double, std::micro>(n - t).count(); t = n; return x; }; uint32_t kept;
            us(); for (uint32_t i = 0; i < k; i++) { uint32_t id[20]; float p[20]; for (uint32_t j = 0; j < nq[i]; j++) { id[j] = q[i][j].id; p[j] = q[i][j].p; } m.judge(rows[i], V, id, p, nq[i], d[i], hi[i]); } m.pick(rows[k], V, hi[k]); one.push_back(us()); m.judge_all(rows, V, hi, of, nq, d, k, kept); all.push_back(us()); }
        std::sort(one.begin(), one.end()); std::sort(all.begin(), all.end()); printf("%s, %u drafted: one by one %.0f us, as a whole %.0f us\n", mode ? "two stages" : "whole matrix", k, one[150], all[150]); }
}
