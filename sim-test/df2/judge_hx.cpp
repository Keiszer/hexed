// judge_hx.cpp: Sampler::judge of hexed: over all draws from q the result has pick's probabilities, with top-k, top-p, min-p, temperature and penalties; greedy: pick's token. A guess may also be one fixed token. FAULT=1..3 plants errors
#include "sampler.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
int main() {
    const int fault = getenv("FAULT") ? atoi(getenv("FAULT")) : 0; std::mt19937_64 g(7); std::normal_distribution<double> z; std::uniform_real_distribution<double> u; const int N = 300000; int bad = 0; double worst = 0; long kept = 0;
    for (int c = 0; c < 24; c++) { /* from 16 on: a guess that is one fixed token (drafts from the text itself), likely, unlikely or impossible */
        hexed::Sampling s; s.temp = c % 3 == 2 ? .6 : 1; s.top_p = c % 4 == 3 ? 1 : .95; s.top_k = c % 5 == 4 ? 0 : 20; s.min_p = c % 6 == 5 ? .05 : 0; s.repeat_penalty = c % 2 ? 1.2 : 1; s.presence_penalty = c % 7 == 6 ? .5 : 0; s.seed = 100 + c;
        std::vector<float> row(256); for (auto & x : row) x = (float) ((c % 2 ? 4 : 2.5) * z(g)); const std::vector<float> was = row;
        hexed::Sampler a(s); for (uint32_t i = 0; i < 20; i++) a.accept(i * 7 % 256);
        if (a.pick(row.data(), 256) < 0) return 2;
        std::vector<double> p(256); for (const auto & x : a.candidates()) p[x.id] = x.p;
        std::vector<uint32_t> id; std::vector<float> q; double sum = 0; const auto cand = a.candidates();
        for (uint32_t i = 0; i < 16; i++) { uint32_t t = i < 9 && i < cand.size() ? cand[i].id : (uint32_t) (u(g) * 256); for (size_t j = 0; j < id.size(); j++) if (id[j] == t) { t = (t + 1) % 256; j = (size_t) -1; } id.push_back(t); q.push_back((float) std::exp(2 * u(g))); sum += q.back(); }
        if (c >= 16) { const uint32_t t = c % 4 == 3 ? 255u : cand[c % 4 == 2 ? cand.size() - 1 : (size_t) (c % 4)].id; id.assign(1, t); q.assign(1, 1.f); sum = 1; }
        for (auto & x : q) x = (float) (x / sum);
        std::vector<long> h(256);
        for (int k = 0; k < N; k++) { double r = u(g); size_t i = 0; for (; i + 1 < q.size(); i++) if ((r -= q[i]) < 0) break;
            std::vector<float> w = q; if (fault == 1) for (auto & x : w) x = 1; if (fault == 2) w[0] = 0;
            const int64_t t = fault == 3 ? (p[id[i]] > 0 ? (int64_t) id[i] : a.pick(row.data(), 256)) : a.judge(row.data(), 256, id.data(), w.data(), (uint32_t) id.size(), id[i]); h[(size_t) t]++; kept += t == (int64_t) id[i]; }
        double x2 = 0; int df = -1; for (int i = 0; i < 256; i++) { const double e = p[(size_t) i] * N; if (e < 1e-9) { if (h[(size_t) i]) x2 += 1e9; continue; } if (e < 5) continue; df++; x2 += (h[(size_t) i] - e) * (h[(size_t) i] - e) / e; }
        const double d = df > 0 ? (x2 - df) / std::sqrt(2.0 * df) : 0; worst = std::max(worst, d); bad += d > 4.5; bad += row != was;
        s.temp = 0; hexed::Sampler b(s); const int64_t best = b.pick(row.data(), 256); for (uint32_t i = 0; i < 16; i++) bad += b.judge(row.data(), 256, id.data(), q.data(), 16, id[i]) != best;
    }
    printf("%s: 24 cases, %d draws each, largest deviation %.1f sigma; %.0f%% kept\n", bad ? "FAIL" : "PASS", N, worst, 100. * kept / N / 24); return bad != 0;
}
