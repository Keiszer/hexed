// block_hx.cpp: Sampler::judge_all of hexed against its own pick, token after token: the first three tokens of many answers are distributed alike, penalties included; rows come back unchanged; greedy is refused. FAULT=1: the odds of place 0 for all; 2: offers in the wrong order
#include "sampler.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
int main() {
    const int fault = getenv("FAULT") ? atoi(getenv("FAULT")) : 0; std::mt19937_64 g(5); std::normal_distribution<double> z; std::uniform_real_distribution<double> u; const int N = 60000; const uint32_t V = 128; int bad = 0; double worst = 0; long kept_all = 0, kept_one = 0;
    for (int c = 0; c < 12; c++) {
        hexed::Sampling s; s.top_p = c % 4 == 3 ? 1 : .95; s.top_k = 20; s.min_p = c % 6 == 5 ? .05 : 0; s.temp = c % 3 == 2 ? .7 : 1; s.repeat_penalty = c % 2 ? 1.3 : 1; s.presence_penalty = c % 5 == 4 ? .6 : 0; s.repeat_last_n = c % 4 == 1 ? 3 : 64; s.seed = 40 + c;
        const uint32_t k = 2 + c % 2; std::vector<std::vector<float>> row(4, std::vector<float>(V)); for (auto & r : row) for (auto & x : r) x = (float) (2.6 * z(g)); const auto was = row;
        std::vector<std::vector<hexed::Sampler::Offer>> q(k); for (uint32_t i = 0; i < k; i++) { hexed::Sampler a(s); a.pick(row[i].data(), V); double t = 0; for (uint32_t j = 0; j < 8 && j < a.candidates().size(); j++) { q[i].push_back({ a.candidates()[j].id, (float) (a.candidates()[j].p * std::exp(.8 * z(g))) }); t += q[i].back().p; } for (auto & x : q[i]) x.p = (float) (x.p / t); }
        std::map<uint32_t, double> a, b; const auto start = [&](hexed::Sampler & m) { for (uint32_t i = 0; i < 9; i++) m.accept((i * 31 + 5) % V); }; s.seed = 900 + c; hexed::Sampler one(s), all(s);
        const auto key = [&](const uint32_t * t) { return t[0] << 14 | t[1] << 7 | t[2]; };
        for (int r = 0; r < N; r++) {
            uint32_t t[8], d[4], n = 0, kept = 0; { hexed::Sampling w = s; w.seed = g(); hexed::Sampler m(w); start(m); for (; n < 3; n++) { t[n] = (uint32_t) m.pick(row[n].data(), V); m.accept(t[n]); } } a[key(t)]++;
            hexed::Sampling w = s; w.seed = g(); hexed::Sampler m(w); start(m); n = 0; for (uint32_t i = 0; i < k; i++) { double x = u(g); size_t j = 0; for (; j + 1 < q[i].size(); j++) if ((x -= q[i][j].p) < 0) break; d[i] = q[i][j].id; }
            float * rows[4]; const hexed::Sampler::Offer * of[4]; uint32_t nq[4]; for (uint32_t i = 0; i <= k; i++) { rows[i] = row[fault == 1 ? 0 : i].data(); if (i < k) { of[i] = q[fault == 2 ? k - 1 - i : i].data(); nq[i] = (uint32_t) q[fault == 2 ? k - 1 - i : i].size(); } }
            const int64_t x = m.judge_all(rows, V, nullptr, of, nq, d, k, kept); if (x < 0) { puts("FAIL: refused"); return 1; } for (; n < kept; n++) m.accept(t[n] = d[n]); m.accept(t[n++] = (uint32_t) x); for (; n < 3; n++) { t[n] = (uint32_t) m.pick(row[n].data(), V); m.accept(t[n]); } b[key(t)]++; kept_all += kept; (void) kept_one; }
        double x2 = 0; int df = -1; double ra = 0, rb = 0; for (auto & [t, n] : a) if (n + b[t] >= 20) { df++; x2 += (n - b[t]) * (n - b[t]) / (n + b[t]); } else { ra += n; rb += b[t]; } for (auto & [t, n] : b) if (!a.count(t)) rb += n; if (ra + rb > 20) { df++; x2 += (ra - rb) * (ra - rb) / (ra + rb); }
        const double dev = df > 0 ? (x2 - df) / std::sqrt(2.0 * df) : 0; worst = std::max(worst, dev); bad += dev > 4.5; bad += row != was;
        s.temp = 0; hexed::Sampler m(s); uint32_t d[4] = { 1, 2, 3, 4 }, kept, nq[4] = { 1, 1, 1, 1 }; float * rows[4]; const hexed::Sampler::Offer * of[4]; for (uint32_t i = 0; i < 4; i++) { rows[i] = row[i].data(); of[i] = q[0].data(); } bad += m.judge_all(rows, V, nullptr, of, nq, d, 2, kept) != -2;
    }
    printf("%s: 12 cases, %d answers each, largest deviation %.1f sigma\n", bad ? "FAIL" : "PASS", N, worst); return bad != 0;
}
