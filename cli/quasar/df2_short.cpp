/* df2_short MODEL.gguf OUT RANK REG [INPUTS ...]: the short output matrix of the DFlash2 drafter. scores of all tokens = W x (W: the target's output layer) is approximated by A (P' x)
 * with RANK numbers in between; P and A leave the smallest squared error for inputs x with the covariance of the rows in INPUTS (2,048 floats each: what sim-test/df2/ref.cpp writes with
 * XD=FILE, the drafter's last values). REG: share of the identity in that covariance. Without INPUTS: all directions alike, which needs far more than 512 numbers.
 * The numbers in between are ordered by weight, so that a reader may take the first ones only, and scaled so that A's columns are alike in size.
 * OUT: i32 RANK, i32 2048, P[2048][RANK], A[tokens][RANK] in floats, for df2_pack. About a minute and 5 GB of memory with 5 threads.
 * g++ -O3 -march=native -ffast-math -fopenmp -IGGML/include -o df2_short cli/quasar/df2_short.cpp -lggml-cpu -lggml-base -lggml */
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
typedef std::vector<double> M; const int N = 2048; const int NV = 248320;
static void eig(M & a, std::vector<double> & d) { // rows of a become eigenvectors; Householder + QL (tred2, tqli), a symmetric
    const int n = N; std::vector<double> e(n); d.assign(n, 0);
    for (int i = n - 1; i > 0; i--) { int l = i - 1; double h = 0, sc = 0; double * ai = &a[(size_t) i * n];
        if (l > 0) { for (int k = 0; k <= l; k++) sc += fabs(ai[k]);
            if (sc == 0) e[i] = ai[l]; else { for (int k = 0; k <= l; k++) { ai[k] /= sc; h += ai[k] * ai[k]; } double f = ai[l], g = f >= 0 ? -sqrt(h) : sqrt(h); e[i] = sc * g; h -= f * g; ai[l] = f - g; f = 0;
                std::vector<double> p(l + 1, 0.0); // p = A v
                #pragma omp parallel
                { std::vector<double> q(l + 1, 0.0);
                  #pragma omp for schedule(static, 16)
                  for (int j = 0; j <= l; j++) { const double * aj = &a[(size_t) j * n]; double s = 0, v = ai[j]; for (int k = 0; k < j; k++) { s += aj[k] * ai[k]; q[k] += aj[k] * v; } q[j] += s + aj[j] * v; }
                  #pragma omp critical
                  for (int j = 0; j <= l; j++) p[j] += q[j]; }
                for (int j = 0; j <= l; j++) { a[(size_t) j * n + i] = ai[j] / h; e[j] = p[j] / h; f += e[j] * ai[j]; }
                double hh = f / (h + h); for (int j = 0; j <= l; j++) e[j] -= hh * ai[j];
                #pragma omp parallel for schedule(static, 16)
                for (int j = 0; j <= l; j++) { double f = ai[j], g = e[j]; double * aj = &a[(size_t) j * n]; for (int k = 0; k <= j; k++) aj[k] -= f * e[k] + g * ai[k]; } } }
        else e[i] = ai[l]; d[i] = h; }
    d[0] = 0; e[0] = 0;
    for (int i = 0; i < n; i++) { int l = i - 1; if (d[i] != 0) { std::vector<double> g(l + 1, 0.0); const double * ai = &a[(size_t) i * n];
            for (int k = 0; k <= l; k++) { const double v = ai[k]; const double * ak = &a[(size_t) k * n]; for (int j = 0; j <= l; j++) g[j] += v * ak[j]; }
            #pragma omp parallel for schedule(static)
            for (int k = 0; k <= l; k++) { const double v = a[(size_t) k * n + i]; double * ak = &a[(size_t) k * n]; for (int j = 0; j <= l; j++) ak[j] -= g[j] * v; } }
        d[i] = a[(size_t) i * n + i]; a[(size_t) i * n + i] = 1; for (int j = 0; j <= l; j++) a[(size_t) j * n + i] = a[(size_t) i * n + j] = 0; }
    M z((size_t) n * n); for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) z[(size_t) j * n + i] = a[(size_t) i * n + j]; // z rows: vectors
    for (int i = 1; i < n; i++) e[i - 1] = e[i]; e[n - 1] = 0;
    for (int l = 0; l < n; l++) { int m, it = 0; do { for (m = l; m < n - 1; m++) { double dd = fabs(d[m]) + fabs(d[m + 1]); if (fabs(e[m]) <= 1e-15 * dd) break; }
            if (m != l) { if (it++ > 60) { puts("no convergence"); exit(1); } double g = (d[l + 1] - d[l]) / (2 * e[l]), r = hypot(g, 1.0); g = d[m] - d[l] + e[l] / (g + (g >= 0 ? fabs(r) : -fabs(r))); double s = 1, c = 1, p = 0; int i;
                for (i = m - 1; i >= l; i--) { double f = s * e[i], b = c * e[i]; e[i + 1] = r = hypot(f, g); if (r == 0) { d[i + 1] -= p; e[m] = 0; break; } s = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * s + 2 * c * b; d[i + 1] = g + (p = s * r); g = c * r - b;
                    double * z1 = &z[(size_t) (i + 1) * n], * z0 = &z[(size_t) i * n]; for (int k = 0; k < n; k++) { double f = z1[k]; z1[k] = s * z0[k] + c * f; z0[k] = c * z0[k] - s * f; } }
                if (r == 0 && i >= l) continue; d[l] -= p; e[l] = g; e[m] = 0; } } while (m != l); }
    a.swap(z); }
int main(int c, char ** v) {
    if (c < 5) { fprintf(stderr, "df2_short MODEL.gguf OUT RANK REG [INPUTS ...]\n"); return 2; }
    gguf_init_params gp = { true, nullptr }; ggml_context * gc = nullptr; gp.ctx = &gc; gguf_context * g = gguf_init_from_file(v[1], gp); int fd = open(v[1], O_RDONLY); struct stat s; fstat(fd, &s); const uint8_t * m = (const uint8_t *) mmap(nullptr, s.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ggml_tensor * t = ggml_get_tensor(gc, "output.weight"); const uint8_t * od = m + gguf_get_data_offset(g) + gguf_get_tensor_offset(g, gguf_find_tensor(g, "output.weight")); const auto f = ggml_get_type_traits(t->type)->to_float; const size_t rb = ggml_row_size(t->type, N);
    std::vector<float> W((size_t) NV * N);
    #pragma omp parallel for
    for (int i = 0; i < NV; i++) f(od + (size_t) i * rb, &W[(size_t) i * N], N);
    const int R = atoi(v[3]); const double reg = atof(v[4]); std::vector<float> X; for (int k = 5; k < c; k++) { FILE * q = fopen(v[k], "rb"); fseek(q, 0, SEEK_END); long z = ftell(q) / 4; rewind(q); size_t o = X.size(); X.resize(o + z); if (fread(&X[o], 4, z, q) != (size_t) z) return 2; fclose(q); }
    const long nx = X.size() / N; fprintf(stderr, "%ld inputs\n", nx);
    const auto gram = [](const float * a, long rows) { M C((size_t) N * N, 0.0); std::vector<float> acc((size_t) N * N, 0.f);
        #pragma omp parallel
        { std::vector<float> l((size_t) N * N, 0.f);
          #pragma omp for schedule(static)
          for (long r = 0; r < rows / 8; r++) { const float * x = a + r * 8 * N; for (int i = 0; i < N; i++) { float * li = &l[(size_t) i * N]; const float a0 = x[i], a1 = x[N + i], a2 = x[2 * N + i], a3 = x[3 * N + i], a4 = x[4 * N + i], a5 = x[5 * N + i], a6 = x[6 * N + i], a7 = x[7 * N + i]; for (int j = 0; j <= i; j++) li[j] += a0 * x[j] + a1 * x[N + j] + a2 * x[2 * N + j] + a3 * x[3 * N + j] + a4 * x[4 * N + j] + a5 * x[5 * N + j] + a6 * x[6 * N + j] + a7 * x[7 * N + j]; } }
          #pragma omp critical
          for (size_t i = 0; i < l.size(); i++) C[i] += l[i]; }
        for (int i = 0; i < N; i++) for (int j = i + 1; j < N; j++) C[(size_t) i * N + j] = C[(size_t) j * N + i]; return C; };
    M L((size_t) N * N, 0.0); if (nx) { L = gram(X.data(), nx); double tr = 0; for (int i = 0; i < N; i++) tr += L[(size_t) i * N + i]; for (auto & q : L) q *= (1 - reg) / tr * N; for (int i = 0; i < N; i++) L[(size_t) i * N + i] += reg; } else for (int i = 0; i < N; i++) L[(size_t) i * N + i] = 1;
    for (int j = 0; j < N; j++) { double * lj = &L[(size_t) j * N]; double q = lj[j]; for (int k = 0; k < j; k++) q -= lj[k] * lj[k]; lj[j] = sqrt(q);
        #pragma omp parallel for schedule(static)
        for (int i = j + 1; i < N; i++) { double * li = &L[(size_t) i * N]; double q = li[j]; for (int k = 0; k < j; k++) q -= li[k] * lj[k]; li[j] = q / lj[j]; } for (int k = j + 1; k < N; k++) lj[k] = 0; }
    M K = gram(W.data(), NV), T((size_t) N * N), Q((size_t) N * N); // Q = L' K L
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < N; i++) for (int k = 0; k < N; k++) { const double q = K[(size_t) i * N + k]; for (int j = 0; j <= k; j++) T[(size_t) i * N + j] += q * L[(size_t) k * N + j]; }
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < N; i++) for (int k = i; k < N; k++) { const double q = L[(size_t) k * N + i]; for (int j = 0; j < N; j++) Q[(size_t) i * N + j] += q * T[(size_t) k * N + j]; }
    for (int i = 0; i < N; i++) for (int j = 0; j < i; j++) Q[(size_t) i * N + j] = Q[(size_t) j * N + i] = .5 * (Q[(size_t) i * N + j] + Q[(size_t) j * N + i]);
    std::vector<double> d; eig(Q, d); std::vector<int> o(N); for (int i = 0; i < N; i++) o[i] = i; std::sort(o.begin(), o.end(), [&](int a, int b) { return d[a] > d[b]; });
    double all = 0; for (double q : d) all += q; for (int r : { 64, 128, 256, 384, 512, 768, 1024 }) { double q = 0; for (int i = 0; i < r; i++) q += d[o[i]]; fprintf(stderr, "%d: %.4f of the variance\n", r, q / all); }
    std::vector<float> P((size_t) N * R), B((size_t) N * R); // P = L^-T V S, B = L V / S
    #pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < R; r++) { const double * vv = &Q[(size_t) o[r] * N]; const double sg = sqrt(std::max(d[o[r]], 1e-30) / NV); std::vector<double> y(vv, vv + N); for (int i = N - 1; i >= 0; i--) { double q = y[i]; for (int k = i + 1; k < N; k++) q -= L[(size_t) k * N + i] * y[k]; y[i] = q / L[(size_t) i * N + i]; } for (int i = 0; i < N; i++) { P[(size_t) i * R + r] = (float) (y[i] * sg); double q = 0; for (int k = 0; k <= i; k++) q += L[(size_t) i * N + k] * vv[k]; B[(size_t) i * R + r] = (float) (q / sg); } }
    FILE * q = fopen(v[2], "wb"); const int h[2] = { R, N }; fwrite(h, 4, 2, q); fwrite(P.data(), 4, P.size(), q); std::vector<float> A((size_t) NV * R, 0.f);
    #pragma omp parallel for
    for (int i = 0; i < NV; i++) { float * a = &A[(size_t) i * R]; const float * w = &W[(size_t) i * N]; for (int k = 0; k < N; k++) { const float x = w[k]; const float * b = &B[(size_t) k * R]; for (int r = 0; r < R; r++) a[r] += x * b[r]; } }
    fwrite(A.data(), 4, A.size(), q); return fclose(q); }
