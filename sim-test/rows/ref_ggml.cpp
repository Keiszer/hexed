// ref_ggml: rows_ref.h against ggml's own norm, lightning indexer and top k, numbers at random. ggml leaves open which of several equal scores it takes (a row whose products are all negative has exactly 0): a row chosen by one side only must have the score of the last one chosen
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <cstdio>
#include <vector>
#include <random>
#include "rows_ref.h"
int main(int argc, char ** argv) {
    ggml_backend_load_all_from_path(argv[1]); ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr); if (!be) { puts("no processor backend"); return 1; }
    const int W = 192, d = 128, H = 4, N = 5000, M = 7, top = 2048; std::mt19937 g(5); std::normal_distribution<float> z; int bad = 0, tied = 0;
    auto rnd = [&](size_t n, float s) { std::vector<float> v(n); for (auto & x : v) x = z(g) * s; return v; };
    auto x = rnd(M * W, 1.f), nw = rnd(W, 1.f), nb = rnd(W, .3f), Q = rnd((size_t) W * H * d, .1f), k0 = rnd((size_t) N * d, 1.f), kw = rnd(d, 1.f), kb = rnd(d, .3f), w = rnd(M * H, 1.f / sqrtf(512.f));
    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true }; ggml_context * c = ggml_init(ip); auto T = [&](int64_t a, int64_t b, int64_t e, ggml_type t = GGML_TYPE_F32) { return ggml_new_tensor_3d(c, t, a, b, e); };
    auto * tx = T(W, M, 1), * tnw = T(W, 1, 1), * tnb = T(W, 1, 1), * tQ = T(W, H * d, 1), * tk = T(d, N, 1), * tkw = T(d, 1, 1), * tkb = T(d, 1, 1), * tw = T(H, M, 1), * tm = T(N, M, 1, GGML_TYPE_F16); const float eps = 1e-6f;
    auto norm = [&](ggml_tensor * a, ggml_tensor * m, ggml_tensor * b) { return ggml_add(c, ggml_mul(c, ggml_norm(c, a, eps), m), b); };
    auto * key = ggml_reshape_3d(c, norm(tk, tkw, tkb), d, 1, N); auto * q = ggml_reshape_3d(c, ggml_mul_mat(c, tQ, norm(tx, tnw, tnb)), d, H, M);
    auto * s = ggml_lightning_indexer(c, q, key, tw, tm); auto * p = ggml_top_k(c, s, top); auto * gf = ggml_new_graph(c); ggml_build_forward_expand(gf, p); auto * buf = ggml_backend_alloc_ctx_tensors(c, be);
    auto put = [&](ggml_tensor * t, const std::vector<float> & v) { ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); }; put(tx, x); put(tnw, nw); put(tnb, nb); put(tQ, Q); put(tk, k0); put(tkw, kw); put(tkb, kb); put(tw, w);
    std::vector<ggml_fp16_t> m((size_t) N * M); for (int t = 0; t < M; t++) for (int i = 0; i < N; i++) m[t * N + i] = ggml_fp32_to_fp16(i <= N - M + t ? 0.f : -INFINITY); ggml_backend_tensor_set(tm, m.data(), 0, m.size() * 2);
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { puts("graph failed"); return 1; }
    std::vector<float> gs((size_t) N * M), keys((size_t) N * d); std::vector<int32_t> gp((size_t) top * M); ggml_backend_tensor_get(s, gs.data(), 0, gs.size() * 4); ggml_backend_tensor_get(p, gp.data(), 0, gp.size() * 4);
    for (int i = 0; i < N; i++) ref_norm(&k0[i * d], kw.data(), kb.data(), d, eps, &keys[i * d]);
    double off = 0, size = 0; for (int t = 0; t < M; t++) { const uint32_t n = N - M + t + 1; std::vector<float> xn(W), qv(H * d), rs(N); ref_norm(&x[t * W], nw.data(), nb.data(), W, eps, xn.data());
        for (int i = 0; i < H * d; i++) { double a = 0; for (int j = 0; j < W; j++) a += (double) Q[(size_t) i * W + j] * xn[j]; qv[i] = (float) a; }
        ref_scores(qv.data(), keys.data(), &w[t * H], H, d, n, rs.data()); for (uint32_t i = 0; i < n; i++) { off = fmax(off, fabs(rs[i] - gs[t * N + i])); size = fmax(size, fabs(rs[i])); }
        std::vector<uint32_t> b((N + 31) / 32), a(b.size()); const float last = ref_pick(rs.data(), n, top, b.data(), b.size()); for (int i = 0; i < top; i++) a[gp[t * top + i] / 32] |= 1u << gp[t * top + i] % 32; for (uint32_t i = 0; i < n; i++) if ((a[i / 32] ^ b[i / 32]) >> i % 32 & 1) { if (fabsf(rs[i] - last) <= 1e-5f) tied++; else bad++; } }
    printf("%s largest score %.3f, off by %.2e at most, %d chosen rows differ, %d more only among equal scores\n", off < 1e-4 * size && !bad ? "PASS" : "FAIL", size, off, bad, tied); ggml_backend_buffer_free(buf); return 0;
}
