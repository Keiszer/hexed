// A whole draft judged at once (block verification, Sun et al. 2024, arXiv 2403.10444): the text has the target's own probabilities, as when every token is judged alone, but at least as many tokens stay.
// P[i], Q[i]: what the target and the draft say about place i behind the drafted tokens before it. Place i's token was drawn from Q[i]; whether there is a place i may depend on the tokens before it, not on the one at i.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace hexed::block {

struct Chance { uint32_t id; double p; };
using Row = std::vector<Chance>;

inline double of(const Row & r, uint32_t id) { for (const auto & c : r) if (c.id == id) return c.p; return 0; }
// What the target still has to give after a kept beginning of weight w, once the draft has offered Q. Not divided by its sum.
inline Row rest(double w, const Row & P, const Row & Q) { Row r; for (const auto & c : P) { const double x = w * c.p - of(Q, c.id); if (x > 0) r.push_back({ c.id, x }); } return r; }
inline double sum(const Row & r) { double s = 0; for (const auto & c : r) s += c.p; return s; }

struct Odds { std::vector<double> w, stop; }; // w[i]: weight of the first i tokens; stop[i]: the chance to keep the first i, if a chance for each is drawn and the longest success counts
inline Odds odds(const std::vector<Row> & P, const std::vector<Row> & Q, const uint32_t * d) {
    const size_t k = P.size(); Odds o{ std::vector<double>(k + 1, 0), std::vector<double>(k + 1, 0) }; o.w[0] = 1; o.stop[0] = 1;
    for (size_t i = 0; i < k && o.w[i] > 0; i++) {
        const double q = of(Q[i], d[i]); const double w = q > 0 ? std::min(1.0, o.w[i] * of(P[i], d[i]) / q) : 0; o.w[i + 1] = w;
        if (i + 1 == k) o.stop[k] = w;
        else if (w > 0) { const double a = sum(rest(w, P[i + 1], Q[i + 1])); o.stop[i + 1] = a > 1e-9 ? a / (a + 1 - w) : 0; } // a = 0: the draft offers just what the target wants, so what comes after decides
    }
    return o;
}

// Expected tokens kept of this draft: judged as a whole, and one by one.
inline double kept_whole(const Odds & o) { double left = 1, s = 0; for (size_t i = o.stop.size(); i-- > 1;) { s += left * o.stop[i] * (double) i; left *= 1 - o.stop[i]; } return s; }
inline double kept_single(const std::vector<Row> & P, const std::vector<Row> & Q, const uint32_t * d) { double one = 1, s = 0; for (size_t i = 0; i < P.size(); i++) { const double q = of(Q[i], d[i]); s += one *= q > 0 ? std::min(1.0, of(P[i], d[i]) / q) : 0; } return s; }

} // namespace hexed::block
