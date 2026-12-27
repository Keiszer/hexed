#include "sampler.h"
#include <algorithm>
#include <cmath>
#include <functional>

namespace hexed {

Sampler::Sampler(const Sampling & x) : s(x) {
    uint64_t z = s.seed;
    for (uint64_t & w : state) { // splitmix64
        uint64_t t = (z += 0x9e3779b97f4a7c15ull);
        t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9ull; t = (t ^ (t >> 27)) * 0x94d049bb133111ebull; w = t ^ (t >> 31);
    }
}

double Sampler::chance() { // xoshiro256**, 53 bits below 1
    const uint64_t x = state[1] * 5u, r = ((x << 7) | (x >> 57)) * 9u, t = state[1] << 17;
    state[2] ^= state[0]; state[3] ^= state[1]; state[1] ^= state[2]; state[0] ^= state[3]; state[2] ^= t; state[3] = (state[3] << 45) | (state[3] >> 19);
    return (double) (r >> 11) * 0x1p-53;
}

void Sampler::accept(uint32_t id) {
    if (s.repeat_last_n <= 0 || (s.repeat_penalty == 1 && s.presence_penalty == 0)) return;
    last.push_back(id); times[id]++;
    if (last.size() > (size_t) s.repeat_last_n) {
        const auto i = times.find(last.front());
        if (--i->second == 0) times.erase(i);
        last.pop_front();
    }
}

static bool before(const Sampler::Candidate & a, const Sampler::Candidate & b) { return a.score != b.score ? a.score > b.score : a.id < b.id; }

// The highest score of up to 64; odd becomes NaN if any of them is infinite or not a number. In lanes, so that the compiler can use vectors.
static float block_most(const float * x, uint32_t n, float & odd) {
    float m[8], z[8] = {};
    if (n < 8) { float a = x[0]; for (uint32_t i = 0; i < n; i++) { odd += x[i] * 0.f; a = x[i] > a ? x[i] : a; } return a; }
    for (int j = 0; j < 8; j++) m[j] = x[j];
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) for (int j = 0; j < 8; j++) { z[j] += x[i + (uint32_t) j] * 0.f; m[j] = x[i + (uint32_t) j] > m[j] ? x[i + (uint32_t) j] : m[j]; }
    for (; i < n; i++) { odd += x[i] * 0.f; m[0] = x[i] > m[0] ? x[i] : m[0]; }
    float a = m[0];
    for (int j = 0; j < 8; j++) { odd += z[j]; a = m[j] > a ? m[j] : a; }
    return a;
}

int64_t Sampler::pick(float * row, uint32_t n, const float * highest) {
    list.clear();
    if (!n) return -1;
    std::vector<float> high((n + 63) / 64); float most = row[0], odd = 0;
    const auto look = [&](uint32_t b) { return high[b] = block_most(row + b * 64, std::min(64u, n - b * 64), odd); };
    for (uint32_t b = 0; b < high.size(); b++) {
        if (highest) { high[b] = highest[b]; odd += highest[b] * 0.f; } else look(b);
        most = std::max(most, high[b]);
    }
    if (odd != 0) return -1;

    std::vector<std::pair<uint32_t, float>> old;
    for (const auto & [id, count] : times) if (id < n) {
        (void) count; float & x = row[id]; old.emplace_back(id, x);
        x = x <= 0 ? x * (float) s.repeat_penalty : x / (float) s.repeat_penalty;
        x -= (float) s.presence_penalty;
    }
    struct Restore { float * r; const std::vector<std::pair<uint32_t, float>> & o; ~Restore() { for (const auto & [id, x] : o) r[id] = x; } } const restore{ row, old };
    for (const auto & [id, x] : old) { (void) x; look(id / 64); }
    if (!old.empty()) most = *std::max_element(high.begin(), high.end());
    if (odd != 0) return -1;

    // Greedy: the first of the highest scores.
    const size_t k = s.temp <= 0 ? 1 : s.top_k > 0 && (uint32_t) s.top_k < n ? (size_t) s.top_k : n;
    double sum = 0; bool complete = true;
    if (k < n) {
        // The k best, kept as a heap with the weakest on top. Most tokens fail the first comparison.
        // k blocks reach the k-th highest of the blocks' best, so nothing below it can be among the k best.
        float floor = -INFINITY;
        if (k < high.size()) { std::vector<float> h(high); std::nth_element(h.begin(), h.begin() + (long) k - 1, h.end(), std::greater<float>()); floor = h[k - 1]; }
        for (uint32_t i = 0; i < n; i++) {
            if (i % 64 == 0 && (high[i / 64] < floor || (list.size() == k && high[i / 64] <= list[0].score))) { i += 63; continue; }
            if (list.size() == k && row[i] <= list[0].score) continue; // on a tie the lower number stays
            if (list.size() == k) { std::pop_heap(list.begin(), list.end(), before); list.pop_back(); }
            list.push_back({ i, row[i], 0 }); std::push_heap(list.begin(), list.end(), before);
        }
        for (auto & c : list) sum += c.p = std::exp((double) c.score - most);
    } else {
        // All tokens count, but only the likeliest can be inside top-p, so take just enough of them to sort.
        for (uint32_t i = 0; i < n; i++) sum += (double) std::exp(row[i] - most);
        for (float below = 5;; below *= 2) {
            list.clear(); double got = 0;
            for (uint32_t i = 0; i < n; i++) if (row[i] - most >= -below) { list.push_back({ i, row[i], std::exp((double) row[i] - most) }); got += list.back().p; }
            complete = list.size() == n;
            if (complete || got >= s.top_p * sum * (1 + 1e-6) || below > 200) break;
        }
    }
    std::sort(list.begin(), list.end(), before);
    if (s.temp <= 0) { list.resize(1); list[0].p = 1; return list[0].id; }

    if (s.top_p < 1) {
        double got = 0; size_t keep = 0;
        while (keep < list.size()) { got += list[keep++].p; if (got >= s.top_p * sum) break; }
        list.resize(keep);
    }
    if (s.min_p > 0) {
        size_t keep = 1;
        while (keep < list.size() && list[keep].score >= list[0].score + std::log(s.min_p)) keep++;
        list.resize(keep);
    }
    sum = 0;
    for (auto & c : list) sum += c.p = std::exp(((double) c.score - list[0].score) / s.temp);
    for (auto & c : list) c.p /= sum;
    double r = chance(); size_t i = 0;
    for (; i + 1 < list.size(); i++) if ((r -= list[i].p) < 0) break;
    return list[i].id;
}

int64_t Sampler::judge(float * row, uint32_t n, const uint32_t * ids, const float * q, uint32_t nq, uint32_t x, const float * highest) {
    const int64_t own = pick(row, n, highest);
    if (own < 0 || s.temp <= 0) return own;
    const auto of = [&](uint32_t id) { for (uint32_t i = 0; i < nq; i++) if (ids[i] == id) return (double) q[i]; return 0.0; };
    double p = 0, sum = 0;
    for (const auto & c : list) if (c.id == x) p = c.p;
    if (chance() * of(x) < p) return x;
    // What pick would choose more often than the draft offered it.
    for (auto & c : list) sum += c.p = std::max(0.0, c.p - of(c.id));
    if (!(sum > 0)) return own;
    double r = chance() * sum; size_t i = 0;
    for (; i + 1 < list.size(); i++) if ((r -= list[i].p) < 0) break;
    return list[i].id;
}

} // namespace hexed
