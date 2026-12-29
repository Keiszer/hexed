// twostage_rows CASE: hexed's sampler on recorded rows (CASE from sim-test/head2/make.py: exact and rough scores of the real model): from the scores of an output layer in two stages, 128 finalists by rough
// score, it has to choose from the same tokens with the same probabilities as from all scores, for every sampling the two stages are used for (top-k 1 to 20). g++ -std=c++17 -O2 -I cli/quasar twostage_rows.cpp ../sampler.cpp
#include "../sampler.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include "../../quasar/he_row.h"
#include "../../../candidate/engine/sc2/sc3_session_dsp/sc3_twostage_file.h"
#define TS_ROW_ONLY
#include "../../quasar/he_twostage.h"
using namespace hexed;
int main(int ac, char ** av) {
    const uint32_t N = 248320; FILE * f = ac > 1 ? fopen(av[1], "rb") : nullptr; uint32_t h[32]; if (!f || fread(h, 128, 1, f) != 1) return 2;
    int bad = 0, n = 0, missing = 0; std::vector<float> x(2048), ex(N), ro(N), v(N), hf(HE_BLOCKS(N)), ht(HE_BLOCKS(N)); std::vector<uint32_t> id(N); static sc3_ts_out o;
    for (uint32_t r = 0; r < h[0]; r++) {
        if (fread(x.data(), 4, 2048, f) != 2048 || fread(ex.data(), 4, N, f) != N || fread(ro.data(), 4, N, f) != N) return 2;
        std::iota(id.begin(), id.end(), 0u); std::partial_sort(id.begin(), id.begin() + 128, id.end(), [&](uint32_t a, uint32_t b) { return ro[a] > ro[b]; });
        memset(&o, 0, sizeof o); o.certain = 1; std::vector<char> in(N / 32); for (int k = 0; k < 128; k++) { const uint32_t s = id[k] / 32; if (in[s]) continue; in[s] = 1; o.strip[o.n] = (uint16_t) s; memcpy(o.v[o.n++], &ex[s * 32], 128); }
        he_row_full(ex.data(), ex.data(), N, hf.data()); if (ts_row(v.data(), &o, N, ht.data())) return 3;
        for (int k : { 1, 5, 20 }) for (double p : { 1., .95, .5 }) for (double m : { 0., .05 }) for (double t : { 0., .6, 1., 1.5 }) for (uint64_t seed = 1; seed < 6; seed++) {
            Sampling s; s.temp = t; s.top_p = p; s.min_p = m; s.top_k = k; s.seed = seed; s.repeat_last_n = 0; Sampler a(s), b(s); const int64_t i = a.pick(ex.data(), N, hf.data()), j = b.pick(v.data(), N, ht.data());
            const auto & c = a.candidates(), & d = b.candidates(); bool same = i == j && i >= 0 && c.size() == d.size(); for (size_t q = 0; same && q < c.size(); q++) same = c[q].id == d[q].id && c[q].score == d[q].score && c[q].p == d[q].p; bad += !same; n++; }
        std::partial_sort(id.begin(), id.begin() + 20, id.end(), [&](uint32_t a, uint32_t b) { return ex[a] > ex[b]; }); for (int k = 0; k < 20; k++) missing += !in[id[k] / 32]; }
    printf("%s: %d of %d choices differ, %d tokens of the best 20 of %u rows were not scored\n", bad ? "FAIL" : "PASS", bad, n, missing, h[0]); return bad != 0;
}
