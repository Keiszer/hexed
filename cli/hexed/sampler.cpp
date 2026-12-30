#include "sampler.h"
#include "block.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <functional>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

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

#ifdef __ARM_NEON
// Of 16 at once, because for a draft the NPU waits while up to eight rows are looked through.
static float most_of_16(const float * x) { return vmaxvq_f32(vmaxq_f32(vmaxq_f32(vld1q_f32(x), vld1q_f32(x + 4)), vmaxq_f32(vld1q_f32(x + 8), vld1q_f32(x + 12)))); }
#else
static float most_of_16(const float * x) { return *std::max_element(x, x + 16); }
#endif
// The highest of n numbers; NaN if one of them is infinite or not a number.
static float most_of(const float * x, uint32_t n) {
    float m = x[0], odd = 0; uint32_t i = 0;
#ifdef __ARM_NEON
    if (n >= 16) {
        float32x4_t a[4], z[4]; for (int j = 0; j < 4; j++) a[j] = z[j] = vld1q_f32(x + 4 * j);
        for (int j = 0; j < 4; j++) z[j] = vabsq_f32(z[j]);
        for (i = 16; i + 16 <= n; i += 16) for (int j = 0; j < 4; j++) { const float32x4_t v = vld1q_f32(x + i + (uint32_t) (4 * j)); a[j] = vmaxq_f32(a[j], v); z[j] = vmaxq_f32(z[j], vabsq_f32(v)); }
        const float far = vmaxvq_f32(vmaxq_f32(vmaxq_f32(z[0], z[1]), vmaxq_f32(z[2], z[3]))); // a NaN stays one
        if (!(far <= FLT_MAX)) return NAN;
        m = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a[0], a[1]), vmaxq_f32(a[2], a[3])));
    }
#endif
    for (; i < n; i++) { odd += x[i] * 0.f; m = std::max(m, x[i]); }
    return odd != 0 ? NAN : m;
}
// The k-th highest of n numbers, 0 < k < n.
static float kth_of(const float * x, uint32_t n, uint32_t k) {
    if (k > 128) { std::vector<float> h(x, x + n); std::nth_element(h.begin(), h.begin() + (long) k - 1, h.end(), std::greater<float>()); return h[k - 1]; }
    float best[128]; uint32_t have = 0; // falling
    const auto put = [&](float v) { if (have == k && v <= best[k - 1]) return; uint32_t j = have < k ? have++ : k - 1; for (; j && best[j - 1] < v; j--) best[j] = best[j - 1]; best[j] = v; };
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) if (have < k || most_of_16(x + i) > best[k - 1]) for (uint32_t j = 0; j < 16; j++) put(x[i + j]);
    for (; i < n; i++) put(x[i]);
    return best[k - 1];
}

int64_t Sampler::pick(float * row, uint32_t n, const float * highest) {
    list.clear();
    if (!n) return -1;
    const uint32_t blocks = (n + 63) / 64; const bool mine = !highest || !times.empty(); float odd = 0;
    if (mine) { // a copy, to change where there are penalties
        tops.resize(blocks);
        if (highest) std::copy(highest, highest + blocks, tops.begin()); else for (uint32_t b = 0; b < blocks; b++) tops[b] = block_most(row + b * 64, std::min(64u, n - b * 64), odd);
    }
    const float * const high = mine ? tops.data() : highest; float most = odd != 0 ? NAN : most_of(high, blocks);
    const auto look = [&](uint32_t b) { tops[b] = block_most(row + b * 64, std::min(64u, n - b * 64), odd); };
    if (most != most) return -1;

    std::vector<std::pair<uint32_t, float>> old;
    for (const auto & [id, count] : times) if (id < n) {
        (void) count; float & x = row[id]; old.emplace_back(id, x);
        x = x <= 0 ? x * (float) s.repeat_penalty : x / (float) s.repeat_penalty;
        x -= (float) s.presence_penalty;
    }
    struct Restore { float * r; const std::vector<std::pair<uint32_t, float>> & o; ~Restore() { for (const auto & [id, x] : o) r[id] = x; } } const restore{ row, old };
    for (const auto & [id, x] : old) { (void) x; look(id / 64); }
    if (!old.empty()) most = most_of(high, blocks);
    if (odd != 0 || most != most) return -1;

    // Greedy: the first of the highest scores.
    const size_t k = s.temp <= 0 ? 1 : s.top_k > 0 && (uint32_t) s.top_k < n ? (size_t) s.top_k : n;
    double sum = 0; bool complete = true;
    if (k < n) {
        // The k best, kept as a heap with the weakest on top. Most tokens fail the first comparison.
        // k blocks reach the k-th highest of the blocks' best, so nothing below it can be among the k best.
        float floor = -INFINITY;
        if (k < blocks) floor = kth_of(high, blocks, (uint32_t) k);
        for (uint32_t i = 0; i < n; i++) {
            if (i % 1024 == 0 && i + 1024 <= n && most_of_16(high + i / 64) < floor) { i += 1023; continue; }
            if (i % 64 == 0 && (high[i / 64] < floor || (list.size() == k && high[i / 64] <= list[0].score))) { i += 63; continue; }
            if (list.size() == k && row[i] <= list[0].score) continue; // on a tie the lower number stays
            if (list.size() == k) { std::pop_heap(list.begin(), list.end(), before); list.pop_back(); }
            list.push_back({ i, row[i], 0 }); std::push_heap(list.begin(), list.end(), before);
        }
        for (auto & c : list) sum += c.p = std::exp((double) c.score - most);
    } else if (s.top_p >= 1 && s.min_p > 0) {
        // Only min-p cuts, so what is below its limit need not be collected and sorted: that took 18 ms with 262,144 tokens.
        const double floor = most + std::min(0.0, std::log(s.min_p));
        for (uint32_t b = 0; b < blocks; b++) if (high[b] >= floor) for (uint32_t i = b * 64; i < std::min(n, b * 64 + 64); i++) if (row[i] >= floor) list.push_back({ i, row[i], 0 });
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

int64_t Sampler::judge_all(float * const * rows, uint32_t n, const float * const * highest, const Offer * const * offers, const uint32_t * sizes, const uint32_t * d, uint32_t k, uint32_t & kept) {
    kept = 0; if (s.temp <= 0 || k < 2 || ((s.top_k <= 0 || s.top_k > 256) && s.top_p >= 1)) return -2;
    const auto last0 = last; const auto times0 = times; uint64_t state0[4]; std::copy(state, state + 4, state0);
    std::vector<block::Row> P(k), Q(k); int64_t bad = 0;
    for (uint32_t i = 0; i < k && !bad; i++) { // the penalties for place i count the drafted tokens before it
        if (pick(rows[i], n, highest ? highest[i] : nullptr) < 0) bad = -1; else if (list.size() > 1024) bad = -2;
        else { for (const auto & c : list) P[i].push_back({ c.id, c.p }); double q = 0; for (uint32_t j = 0; j < sizes[i]; j++) q += offers[i][j].p; for (uint32_t j = 0; j < sizes[i]; j++) Q[i].push_back({ offers[i][j].id, offers[i][j].p / q }); accept(d[i]); }
    }
    last = last0; times = times0;
    if (bad) { std::copy(state0, state0 + 4, state); return bad; }
    const block::Odds o = block::odds(P, Q, d); expected[0] += block::kept_whole(o); expected[1] += block::kept_single(P, Q, d);
    for (uint32_t i = 1; i <= k; i++) if (chance() < o.stop[i]) kept = i;
    if (kept == k) { // the row behind the last one is an ordinary choice, with the penalties as they are then
        for (uint32_t i = 0; i < k; i++) accept(d[i]);
        const int64_t t = pick(rows[k], n, highest ? highest[k] : nullptr); last = last0; times = times0; return t;
    }
    block::Row r = block::rest(o.w[kept], P[kept], Q[kept]); if (r.empty()) r = P[kept]; // only by rounding
    double x = chance() * block::sum(r); size_t i = 0;
    for (; i + 1 < r.size(); i++) if ((x -= r[i].p) < 0) break;
    return r[i].id;
}

} // namespace hexed
