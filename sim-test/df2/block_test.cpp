// block_test.cpp: cli/hexed/block.h by calculation, no chance: small random targets and drafts over 4 tokens, 1 to 4 places, every row depending on all tokens before it, drafts that end earlier behind some beginnings.
// For every text of k + 1 tokens: the chance that a draft, its judgement and the target's own tokens after it make just this text = the target's chance. And never fewer tokens kept than one by one. FAULT=1..4 plants errors
#include "block.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
using namespace hexed::block; using Text = std::vector<uint32_t>;
int main() {
    const int fault = getenv("FAULT") ? atoi(getenv("FAULT")) : 0; std::mt19937_64 g(11); std::uniform_real_distribution<double> u; double worst = 0, more = 0, less = 0; int longer = 0; const uint32_t V = 4;
    for (int c = 0; c < 400; c++) {
        const uint32_t k = 1u + (uint32_t) c % 4u; std::map<Text, Row> P, Q; std::map<Text, bool> end;
        const auto row = [&](double sharp, bool holes) { Row r; double s = 0; for (uint32_t i = 0; i < V; i++) { const double x = holes && u(g) < .3 ? 0 : std::exp(sharp * u(g)); if (x > 0) { r.push_back({ i, x }); s += x; } } if (r.empty()) { r.push_back({ (uint32_t) (u(g) * V), 1 }); s = 1; } for (auto & x : r) x.p /= s; return r; };
        const auto p = [&](const Text & t) -> const Row & { auto i = P.find(t); return i != P.end() ? i->second : P[t] = row(4, c % 3 == 0); };
        const auto q = [&](const Text & t) -> const Row & { auto i = Q.find(t); if (i != Q.end()) return i->second; if (c % 5 == 4) return Q[t] = p(t); if (c % 7 == 6) return Q[t] = Row{ { (uint32_t) (u(g) * V), 1.0 } }; Row a = row(3, c % 2), b = p(t); for (uint32_t j = 0; j < a.size(); j++) a[j].p = .4 * a[j].p + .6 * of(b, a[j].id); const double s = sum(a); for (auto & x : a) x.p /= s; return Q[t] = a; };
        const auto stops = [&](const Text & t) { if (t.size() == k) return true; if (t.empty()) return false; auto i = end.find(t); return i != end.end() ? i->second : end[t] = u(g) < .25; };
        std::map<Text, double> got; double keep = 0, single = 0, whole = 0;
        const auto grow = [&](auto && self, Text t, double w) -> void { if (!(w > 0)) return; if (t.size() == k + 1u) { got[t] += w; return; } for (const auto & x : Row(p(t))) { Text n = t; n.push_back(x.id); self(self, n, w * x.p); } }; // the target's own tokens up to k + 1
        const auto draft = [&](auto && self, Text d, double w) -> void {
            if (!(w > 0)) return;
            if (!stops(d)) { for (const auto & x : Row(q(d))) { Text n = d; n.push_back(x.id); self(self, n, w * x.p); } return; }
            const size_t m = d.size(); std::vector<Row> A, B; for (size_t i = 0; i < m; i++) { const Text t(d.begin(), d.begin() + (long) i); A.push_back(p(t)); B.push_back(q(t)); }
            Odds o = odds(A, B, d.data()); if (fault == 1) for (size_t i = 1; i < m; i++) o.stop[i] = o.w[i]; if (fault == 2) o.stop[m] = 1;
            single += w * kept_single(A, B, d.data()); whole += w * kept_whole(o);
            double left = 1; for (size_t i = m + 1; i-- > 0;) { const double here = i ? left * o.stop[i] : left; left -= here; if (!(here > 0)) continue; keep += w * here * (double) i; const Text t(d.begin(), d.begin() + (long) i);
                if (i == m) { grow(grow, t, w * here); continue; }
                Row r = fault == 3 ? A[i] : rest(fault == 4 ? 1.0 : o.w[i], A[i], B[i]); if (r.empty()) r = A[i]; const double s = sum(r); for (const auto & x : r) { Text n = t; n.push_back(x.id); grow(grow, n, w * here * x.p / s); } } };
        draft(draft, {}, 1);
        std::map<Text, double> want; const auto own = [&](auto && self, Text t, double w) -> void { if (t.size() == k + 1u) { want[t] = w; return; } for (const auto & x : Row(p(t))) { Text n = t; n.push_back(x.id); self(self, n, w * x.p); } }; own(own, {}, 1);
        for (const auto & [t, w] : want) worst = std::max(worst, std::fabs(w - got[t])); for (const auto & [t, w] : got) if (!want.count(t)) worst = std::max(worst, w);
        more = std::max(more, keep - single); less = std::max(less, single - keep); longer += keep > single + 1e-6; worst = std::max(worst, std::fabs(keep - whole));
    }
    const bool bad = worst > 1e-9 || less > 1e-9 || longer < 50; printf("%s: 400 cases, largest difference of a text's chance %.1e; more tokens kept than one by one in %d cases (up to %.3f), fewer by at most %.1e\n", bad ? "FAIL" : "PASS", worst, longer, more, less); return bad;
}
