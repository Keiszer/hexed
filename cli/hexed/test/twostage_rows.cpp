// twostage_rows CASE...: hexed's sampler on recorded rows (CASE from sim-test/head2/case.py or make.py: exact and rough scores of a real model): from the scores of a short output layer it has to choose from the
// same tokens with the same probabilities as from all scores, for every sampling ts_place lets through, also with penalties whose window holds the best tokens. As many candidates as the program asks for (ts_set); rows that the
// guard of the engine finds uncertain are left out and counted. FAULT=1: a place and candidates too few for the penalties; has to FAIL. g++ -std=c++17 -O2 -I cli/quasar twostage_rows.cpp ../sampler.cpp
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
#define _Static_assert static_assert
#include "../../quasar/he_twostage.h"
using namespace hexed;
int main(int ac, char ** av) {
    int bad = 0, n = 0, unsure = 0, pen = 0, bad_cut = 0, cuts = 0, far_off = 0; const bool fault = getenv("FAULT") != nullptr;
    for (int file = 1; file < ac; file++) {
        FILE * f = fopen(av[file], "rb"); uint32_t h[32]; if (!f || fread(h, 128, 1, f) != 1) return 2; const uint32_t W = h[1] ? h[1] : 2048, N = h[2] ? h[2] : 248320; // the first files had only the number of rows
        std::vector<float> x(W), ex(N), ro(N), v(N), hf(HE_BLOCKS(N)), ht(HE_BLOCKS(N)); std::vector<uint32_t> id(N), best(N); static sc3_ts_out o; static ts_was was; was.n = 0;
        for (uint32_t r = 0; r < h[0]; r++) {
            if (fread(x.data(), 4, W, f) != W || fread(ex.data(), 4, N, f) != N || fread(ro.data(), 4, N, f) != N) return 2;
            std::iota(id.begin(), id.end(), 0u); best = id; std::partial_sort(id.begin(), id.begin() + 513, id.end(), [&](uint32_t a, uint32_t b) { return ro[a] > ro[b]; }); std::partial_sort(best.begin(), best.begin() + 600, best.end(), [&](uint32_t a, uint32_t b) { return ex[a] > ex[b]; }); he_row_full(ex.data(), ex.data(), N, hf.data());
            for (int k : { 1, 20, 40, 64, 128 }) for (int back : { 0, 64, 192 }) for (double t : { 0., .8 }) {
                Sampling s; s.temp = t; s.top_p = .95; s.min_p = .02; s.top_k = k; s.repeat_last_n = back; s.repeat_penalty = back ? 1.15 : 1; s.presence_penalty = back ? .5 : 0;
                uint32_t place = ts_place(t, k, back, s.repeat_penalty, s.presence_penalty); if (!place) continue; if (fault && back) place = 20;
                const uint32_t K = fault && back ? 64u : ts_cands(place); memset(&o, 0, sizeof o); o.certain = 1; std::vector<char> in(N / 32); for (uint32_t i = 0; i < K; i++) { const uint32_t q = id[i] / 32; if (in[q]) continue; in[q] = 1; o.strip[o.n] = (uint16_t) q; memcpy(o.v[o.n++], &ex[q * 32], 128); }
                double e = 0; for (uint32_t i = 0; i < K; i++) { const double d = ex[id[i]] - ro[id[i]]; e += d * d; } const double least = ro[id[K]] + ts_far(place) * std::sqrt(e / K); uint32_t above = 0; for (uint32_t i = 0; i < o.n; i++) for (int j = 0; j < 32; j++) above += o.v[i][j] > least; if (above < place) { unsure++; continue; }
                if (ts_row(v.data(), &o, N, ht.data(), &was)) return 3;
                for (uint64_t seed = 1; seed < 4; seed++) { s.seed = seed; Sampler a(s), b(s); for (int i = 0; i < back; i++) { a.accept(best[(size_t) i]); b.accept(best[(size_t) i]); } const int64_t i = a.pick(ex.data(), N, hf.data()), j = b.pick(v.data(), N, ht.data());
                    const auto & c = a.candidates(), & d = b.candidates(); bool same = i == j && i >= 0 && c.size() == d.size(); for (size_t q = 0; same && q < c.size(); q++) same = c[q].id == d[q].id && c[q].score == d[q].score && c[q].p == d[q].p; bad += !same; n++; pen += back > 0; } }
            // only min-p cuts: what the engine is told is a distance from the best score (ts_need)
            for (double cut : { .005, .02, .1, .5, 1. }) for (int k : { 0, 300, 5000 }) for (double t : { .7, 1.6 }) {
                Sampling s; s.temp = t; s.top_p = 1; s.min_p = cut; s.top_k = k; s.repeat_last_n = 64; const uint32_t need = ts_need(t, k, 1, cut, 64, 1, 0, 1, 0), K = 256; if (!(need & TS_SPAN)) return 4;
                const double span = fault ? 0 : (need & 0x7fff) / 1024.; memset(&o, 0, sizeof o); o.certain = 1; std::vector<char> in(N / 32); for (uint32_t i = 0; i < (fault ? 2u : K); i++) { const uint32_t q = id[i] / 32; if (in[q]) continue; in[q] = 1; o.strip[o.n] = (uint16_t) q; memcpy(o.v[o.n++], &ex[q * 32], 128); }
                double e = 0; for (uint32_t i = 0; i < K; i++) { const double d = ex[id[i]] - ro[id[i]]; e += d * d; } float top = o.v[0][0]; for (uint32_t i = 0; i < o.n; i++) for (int j = 0; j < 32; j++) top = std::max(top, o.v[i][j]);
                if (!(top - span > ro[id[K]] + ts_far(need) * std::sqrt(e / K))) { far_off++; continue; } if (ts_row(v.data(), &o, N, ht.data(), &was)) return 3;
                for (uint64_t seed = 1; seed < 4; seed++) { s.seed = seed; Sampler a(s), b(s); const int64_t i = a.pick(ex.data(), N, hf.data()), j = b.pick(v.data(), N, ht.data());
                    const auto & c = a.candidates(), & d = b.candidates(); bool same = i == j && i >= 0 && c.size() == d.size(); for (size_t q = 0; same && q < c.size(); q++) same = c[q].id == d[q].id && c[q].score == d[q].score && c[q].p == d[q].p; bad_cut += !same; cuts++; } } }
        fclose(f); }
    const bool whole = !ts_place(.8, 0, 0, 1, 0) && !ts_place(.8, 257, 0, 1, 0) && !ts_place(.8, 64, 200, 1.1, 0) && !ts_place(.8, 20, 64, .9, 0) && !ts_place(.8, 20, 64, 1.1, -.1) && ts_place(0, 0, 0, 1, 0) == 20 && ts_place(.8, 64, 64, 1.1, 0) == 128 && !ts_place(.8, 65, 64, 1.1, 0) && ts_place(.8, 40, 64, 1, 0) == 40;
    // no distance for: a penalty, top-p, min-p off or odd, greedy, a soft limit, a distance too long to write; scores that are doubled later: half of it
    const bool told = !ts_need(1, 0, 1, .005, 64, 1.1, 0, 1, 0) && !ts_need(1, 0, 1, .005, 64, 1, .1, 1, 0) && !ts_need(1, 0, .9, .005, 0, 1, 0, 1, 0) && !ts_need(1, 0, 1, 0, 0, 1, 0, 1, 0) && !ts_need(1, 0, 1, 1.5, 0, 1, 0, 1, 0) && !ts_need(1, 0, 1, .005, 0, 1, 0, 1, 30) && !ts_need(1, 0, 1, 1e-300, 0, 1, 0, 1, 0)
        && ts_need(0, 0, 1, .005, 0, 1, 0, 1, 0) == 20 && ts_need(1, 40, 1, .005, 0, 1, 0, 1, 0) == 40 && ts_need(1, 0, 1, .005, 0, 1, 0, 1, 0) == (TS_SPAN | 5427u) && ts_need(1, 0, 1, .005, 0, 1, 0, 2, 0) == (TS_SPAN | 2714u);
    printf("%s min-p alone: %d of %d choices differ; %d rows were not certain; distances %s\n", bad_cut || !cuts || !told ? "FAIL" : "PASS", bad_cut, cuts, far_off, told ? "right" : "wrong");
    printf("%s: %d of %d choices differ, %d of them with penalties; %d rows were not certain; places %s\n", bad || !n || !whole ? "FAIL" : "PASS", bad, n, pen, unsure, whole ? "right" : "wrong"); return bad || !n || !whole || bad_cut || !cuts || !told;
}
