// "hexed brew MODEL.gguf --two-stage": the small matrix with which the engine finds the tokens that can matter, so that it reads only their part of the output layer (sc3_twostage.h, docs/two-stage.md).
// Everything else comes from the model file: the output matrix W; g: how large its inputs usually are.
//   How large each input of W usually is comes from a short run of the model over the built-in sample texts, by llama.cpp on the processor; the strengths of the last norm alone are not enough (in Gemma 4 one input gets 40 times as large as they say).
//   score of all tokens = W x = (W g)(x / g). The inputs x / g are about equally large, so W g shows which directions matter: the 64 strongest get 8 bits a weight. All others are mixed evenly by a
//   cosine matrix, after which no weight and no input stands out, and get 2 bits. Both turns are orthogonal; only the rounding loses something. Study: sim-test/head2/anyrow.py ("r64-0-1984").
#include "brew_head.h"
#include "brew_samples.h"
#include "llama.h"
#include "ggml.h"
#include "gguf.h"
#include "../../candidate/engine/sc2/sc3_session_dsp/sc3_twostage_file.h"
extern "C" {
#include "../quasar/ts_tag.h"
}
#include <chrono>
#include <cmath>
#include <csignal>
#include <linux/fs.h>
#include <memory>
#include <omp.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>

namespace hexed {
namespace {

constexpr int64_t STRONG = 64, STRIP = 32;
typedef std::vector<float> Floats;
[[noreturn]] void refuse(const std::string & s, int code = REFUSED) { throw Refusal(s, code); }
std::string num(int64_t n) { return std::to_string(n); }
volatile sig_atomic_t stopped = 0;
void on_stop(int) { stopped = 1; }

struct Matrix { // a tensor of the model, mapped
    std::string name; ggml_type type = GGML_TYPE_COUNT; int64_t cols = 0, rows = 0, wide = 0; // wide: with zeros behind the columns, a multiple of 32
    const uint8_t * p = nullptr; size_t row_bytes = 0;
    void read(int64_t r, float * to) const { std::fill(to + cols, to + wide, 0.f); const uint8_t * q = p + (size_t) r * row_bytes; if (type == GGML_TYPE_F32) memcpy(to, q, (size_t) cols * 4); else ggml_get_type_traits(type)->to_float(q, to, cols); }
};
struct Model {
    std::vector<std::pair<void *, size_t>> maps; std::map<std::string, Matrix> all;
    explicit Model(const std::vector<std::string> & parts) {
        for (const auto & path : parts) {
            ggml_context * meta = nullptr; gguf_init_params gp = { true, &meta }; std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_from_file(path.c_str(), gp), gguf_free); std::unique_ptr<ggml_context, decltype(&ggml_free)> m(meta, ggml_free); if (!g) refuse("cannot read " + printable(path));
            const int f = open(path.c_str(), O_RDONLY | O_CLOEXEC); struct stat s; if (f < 0 || fstat(f, &s)) { const int e = errno; if (f >= 0) close(f); refuse("cannot open " + printable(path) + ": " + strerror(e)); }
            void * at = mmap(nullptr, (size_t) s.st_size, PROT_READ, MAP_PRIVATE, f, 0); close(f); if (at == MAP_FAILED) refuse("cannot map " + printable(path)); maps.push_back({ at, (size_t) s.st_size });
            for (const char * n : { "output.weight", "token_embd.weight", "output_norm.weight", "token_embd_norm.weight", "output_hc_norm.weight" }) {
                const ggml_tensor * t = ggml_get_tensor(m.get(), n); const int64_t i = gguf_find_tensor(g.get(), n); if (!t || i < 0) continue;
                Matrix x; x.name = n; x.type = t->type; x.cols = t->ne[0]; x.rows = t->ne[1] * t->ne[2] * t->ne[3]; x.row_bytes = ggml_row_size(t->type, t->ne[0]); x.wide = (x.cols + 31) / 32 * 32; const size_t off = gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), i);
                if (off > (size_t) s.st_size || (size_t) x.rows * x.row_bytes > (size_t) s.st_size - off) refuse(printable(path) + " ends before its " + n); if (x.type != GGML_TYPE_F32 && !ggml_get_type_traits(x.type)->to_float) refuse(std::string("cannot read ") + n + " in the format " + ggml_type_name(x.type), UNSUPPORTED);
                x.p = (const uint8_t *) at + off; all.emplace(n, x); } }
    }
    ~Model() { for (auto & m : maps) munmap(m.first, m.second); }
    Model(const Model &) = delete; Model & operator=(const Model &) = delete;
    const Matrix * find(std::initializer_list<const char *> names) const { for (const char * n : names) { const auto i = all.find(n); if (i != all.end()) return &i->second; } return nullptr; }
};

typedef float v4 __attribute__((vector_size(16), aligned(4)));
inline v4 load(const float * p) { v4 v; memcpy(&v, p, 16); return v; }
inline float sum(v4 a) { return a[0] + a[1] + a[2] + a[3]; }
// y[i][j] = a[i] . b[j], n numbers each, n a multiple of 4; four by four, so that each number is fetched once for four products
void products(const float * a, int64_t na, const float * b, int64_t nb, int64_t n, float * y) {
    for (int64_t j = 0; j < nb; j += 4) for (int64_t i = 0; i < na; i += 4) {
        const int64_t p = std::min<int64_t>(4, na - i), q = std::min<int64_t>(4, nb - j); v4 s[4][4] = {};
        if (p == 4 && q == 4) for (int64_t k = 0; k < n; k += 4) { const v4 b0 = load(b + j * n + k), b1 = load(b + (j + 1) * n + k), b2 = load(b + (j + 2) * n + k), b3 = load(b + (j + 3) * n + k); for (int r = 0; r < 4; r++) { const v4 v = load(a + (i + r) * n + k); s[r][0] += v * b0; s[r][1] += v * b1; s[r][2] += v * b2; s[r][3] += v * b3; } }
        else for (int64_t r = 0; r < p; r++) for (int64_t c = 0; c < q; c++) for (int64_t k = 0; k < n; k += 4) s[r][c] += load(a + (i + r) * n + k) * load(b + (j + c) * n + k);
        for (int64_t r = 0; r < p; r++) for (int64_t c = 0; c < q; c++) y[(i + r) * nb + j + c] = sum(s[r][c]); }
}
void orthonormal(Floats & x, int64_t m, int64_t n) { // rows of n; twice, for the rounding
    for (int64_t i = 0; i < m; i++) { float * a = &x[(size_t) (i * n)]; for (int turn = 0; turn < 2; turn++) for (int64_t j = 0; j < i; j++) { const float * b = &x[(size_t) (j * n)]; double d = 0; for (int64_t k = 0; k < n; k++) d += (double) a[k] * b[k]; for (int64_t k = 0; k < n; k++) a[k] -= (float) d * b[k]; }
        double l = 0; for (int64_t k = 0; k < n; k++) l += (double) a[k] * a[k]; if (!(l > 1e-30)) refuse("the output matrix has too few independent directions", UNSUPPORTED); const float f = (float) (1 / std::sqrt(l)); for (int64_t k = 0; k < n; k++) a[k] *= f; }
}
// the directions, a row each, orthonormal: first the strongest of (W g)' (W g), then all others, mixed evenly
Floats directions(const Matrix & w, const Floats & g) {
    const int64_t K = w.wide, every = std::max<int64_t>(1, w.rows / 32768), rows = w.rows / every; Floats G((size_t) (K * K), 0.f);
    const int most = (int) std::max<int64_t>(1, std::min<int64_t>(omp_get_max_threads(), 2000000000 / (K * K * 4))); // each has a sum of its own, 268 MB at 8,192
    #pragma omp parallel num_threads(most)
    { constexpr int64_t B = 256; Floats a((size_t) (B * K)), t((size_t) (K * B)), own((size_t) (K * K), 0.f), y((size_t) (64 * K));
      #pragma omp for schedule(dynamic, 1)
      for (int64_t b = 0; b < rows / B; b++) { if (stopped) continue; for (int64_t i = 0; i < B; i++) { w.read((b * B + i) * every, &a[(size_t) (i * K)]); for (int64_t k = 0; k < K; k++) t[(size_t) (k * B + i)] = a[(size_t) (i * K + k)] * g[(size_t) k]; }
          for (int64_t i = 0; i < K; i += 64) { const int64_t m = std::min<int64_t>(64, K - i), from = i; products(&t[(size_t) (i * B)], m, &t[(size_t) (from * B)], K - from, B, y.data()); for (int64_t r = 0; r < m; r++) for (int64_t c = 0; c < K - from; c++) own[(size_t) ((i + r) * K + from + c)] += y[(size_t) (r * (K - from) + c)]; } }
      #pragma omp critical
      for (size_t i = 0; i < G.size(); i++) G[i] += own[i]; }
    if (stopped) return {};
    for (int64_t i = 0; i < K; i++) for (int64_t j = 0; j < i; j++) G[(size_t) (i * K + j)] = G[(size_t) (j * K + i)];
    double top = 0; for (int64_t i = 0; i < K; i++) top = std::max(top, (double) G[(size_t) (i * K + i)]); if (!(top > 0) || !std::isfinite(top)) refuse("the output matrix is empty or damaged"); for (float & v : G) v = (float) (v / top);
    Floats x((size_t) (STRONG * K)), y(x.size()); uint64_t seed = 88172645463325252ull; for (float & v : x) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; v = (float) (int64_t) seed * 1e-19f; } orthonormal(x, STRONG, K);
    for (int turn = 0; turn < 60 && !stopped; turn++) { // the space of the strongest is enough: all 64 get the same bits
        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < STRONG; r += 4) products(&x[(size_t) (r * K)], std::min<int64_t>(4, STRONG - r), G.data(), K, K, &y[(size_t) (r * K)]);
        x.swap(y); orthonormal(x, STRONG, K); }
    // reflections that turn the first 64 axes into x; the other axes then become the rest of the space
    std::vector<double> q((size_t) (STRONG * K)); for (size_t i = 0; i < q.size(); i++) q[i] = x[i]; std::vector<std::vector<double>> mirror;
    for (int64_t i = 0; i < STRONG; i++) { double * a = &q[(size_t) (i * K)]; double l = 0; for (int64_t k = i; k < K; k++) l += a[k] * a[k]; l = std::sqrt(l); std::vector<double> v((size_t) K, 0.); for (int64_t k = i; k < K; k++) v[(size_t) k] = a[k]; v[(size_t) i] += a[i] < 0 ? -l : l; double z = 0; for (double e : v) z += e * e; z = std::sqrt(z); for (double & e : v) e /= z;
        for (int64_t j = i; j < STRONG; j++) { double * b = &q[(size_t) (j * K)], d = 0; for (int64_t k = i; k < K; k++) d += b[k] * v[(size_t) k]; for (int64_t k = i; k < K; k++) b[k] -= 2 * d * v[(size_t) k]; } mirror.push_back(std::move(v)); }
    Floats u((size_t) (K * K)); const int64_t R = K - STRONG; memcpy(u.data(), x.data(), x.size() * 4);
    #pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < R; j++) { std::vector<double> v((size_t) K, 0.); // row j of the cosine matrix on the other axes, then through the mirrors
        for (int64_t k = 0; k < R; k++) v[(size_t) (STRONG + k)] = j ? std::sqrt(2. / (double) R) * std::cos(M_PI * ((double) k + .5) * (double) j / (double) R) : std::sqrt(1. / (double) R);
        for (int64_t i = STRONG - 1; i >= 0; i--) { const auto & m = mirror[(size_t) i]; double d = 0; for (int64_t k = i; k < K; k++) d += v[(size_t) k] * m[(size_t) k]; for (int64_t k = i; k < K; k++) v[(size_t) k] -= 2 * d * m[(size_t) k]; }
        for (int64_t k = 0; k < K; k++) u[(size_t) ((STRONG + j) * K + k)] = (float) v[(size_t) k]; }
    return u;
}
// whole numbers for a row, and what one of them is worth. bits 8: v + 128; 2: 0 to 3 for -1.5 to 1.5
float rounded(const float * x, int64_t n, int bits, uint8_t * to) {
    float top = 0; double sq = 0; for (int64_t i = 0; i < n; i++) { top = std::max(top, std::fabs(x[i])); sq += (double) x[i] * x[i]; } if (!(top < INFINITY)) refuse("the output matrix holds something that is not a number");
    if (bits == 8) { const float s = std::max(top, 1e-20f) / 127.f, f = 1 / s; for (int64_t i = 0; i < n; i++) to[i] = (uint8_t) (std::lrint(x[i] * f) + 128); return s; }
    const float sigma = std::max((float) std::sqrt(sq / (double) n), 1e-20f); float best = 0, err = INFINITY;
    for (const float t : { .85f, .925f, 1.f, 1.075f }) { const float s = sigma * t, f = 1 / s; float e = 0; for (int64_t i = 0; i < n; i++) { const float d = (std::min(std::max(std::floor(x[i] * f), -2.f), 1.f) + .5f) * s - x[i]; e += d * d; } if (e < err) { err = e; best = s; } }
    const float f = 1 / best; for (int64_t i = 0; i < n; i++) to[i] = (uint8_t) ((int) std::min(std::max(std::floor(x[i] * f), -2.f), 1.f) + 2); return best;
}

// how large each input of the output layer is over the sample texts: mean squares, every text counting the same. Empty: llama.cpp cannot run this model, why says so
// llama.cpp's threads wait for each other all the time: on cores of two kinds together it is many times slower than on the fast ones alone
int fast_cores(cpu_set_t * fast) { cpu_set_t may; CPU_ZERO(fast); if (sched_getaffinity(0, sizeof may, &may)) return 0; long most = 0; for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &may)) { long c = 0; if (FILE * f = fopen(("/sys/devices/system/cpu/cpu" + num(i) + "/cpu_capacity").c_str(), "r")) { if (fscanf(f, "%ld", &c) != 1) c = 0; fclose(f); } if (c > most) { most = c; CPU_ZERO(fast); } if (c == most) CPU_SET(i, fast); } return CPU_COUNT(fast); }
struct Last { Floats v; bool other = false; };
bool on_node(ggml_tensor * t, bool ask, void * user) { if (strcmp(t->name, "result_norm")) return !ask; if (ask) return true; Last & l = *(Last *) user; if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { l.other = true; return true; } l.v.resize((size_t) ggml_nelements(t)); ggml_backend_tensor_get(t, l.v.data(), 0, l.v.size() * 4); return true; }
std::string llama_error;
std::vector<double> measured(const std::vector<std::string> & files, int64_t K, int threads, std::string & why) {
    constexpr int LEN = 96, SKIP = 4; // the first tokens of a text have values unlike all others
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR && llama_error.size() < 400) llama_error += t; }, nullptr); llama_backend_init();
    ggml_backend_dev_t none[1] = { nullptr }; llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.devices = none; mp.use_extra_bufts = false; std::vector<const char *> names; for (const auto & f : files) names.push_back(f.c_str());
    const auto no = [&](const char * what) { why = std::string(what) + (llama_error.empty() ? "" : ": " + printable(llama_error)); return std::vector<double>(); };
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(names.size() == 1 ? llama_model_load_from_file(names[0], mp) : llama_model_load_from_splits(names.data(), names.size(), mp), llama_model_free); if (!m) return no("llama.cpp cannot load it"); if (llama_model_n_embd(m.get()) != (int) K) return no("its width is another");
    Last last; llama_context_params cp = llama_context_default_params(); cp.n_ctx = cp.n_batch = cp.n_ubatch = LEN; cp.n_seq_max = 1; cp.n_threads = cp.n_threads_batch = threads; cp.offload_kqv = false; cp.op_offload = false; cp.cb_eval = on_node; cp.cb_eval_user_data = &last; cp.abort_callback = [](void *) { return stopped != 0; };
    std::unique_ptr<llama_context, decltype(&llama_free)> x(llama_init_from_model(m.get(), cp), llama_free); if (!x) return no("llama.cpp cannot run it"); std::vector<double> all((size_t) K, 0.); int texts = 0;
    for (const auto & t : built_in_samples()) { std::vector<llama_token> id(t.size() + 16); const int n = std::min(LEN, llama_tokenize(llama_model_get_vocab(m.get()), t.data(), (int32_t) t.size(), id.data(), (int32_t) id.size(), true, false)); if (n < 2 * SKIP) continue; llama_memory_clear(llama_get_memory(x.get()), true); last.v.clear();
        llama_batch b = llama_batch_init(n, 0, 1); b.n_tokens = n; for (int i = 0; i < n; i++) { b.token[i] = id[(size_t) i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; } const int bad = llama_decode(x.get(), b); llama_batch_free(b);
        if (stopped) return {}; if (bad) return no("llama.cpp stopped with an error"); if (last.other || last.v.size() != (size_t) n * (size_t) K) return no("llama.cpp does not show its last values");
        for (int i = SKIP; i < n; i++) for (int64_t k = 0; k < K; k++) { const double v = last.v[(size_t) (i * K + k)]; if (!std::isfinite(v)) return no("a value is not a number"); all[(size_t) k] += v * v / (n - SKIP); } texts++; }
    if (!texts) return no("the sample texts cannot be split into tokens"); for (double & v : all) v /= texts; return all;
}

struct Unfinished { std::string path; ~Unfinished() { if (!path.empty()) unlink(path.c_str()); } };

} // namespace

int brew_head(const HeadJob & job) {
    const Model m(job.parts); const Matrix * w = m.find({ "output.weight", "token_embd.weight" }), * norm = m.find({ "output_norm.weight", "token_embd_norm.weight", "output_hc_norm.weight" });
    if (!w) refuse("this model has no output matrix that hexed knows", UNSUPPORTED); if (norm && norm->cols * norm->rows % w->cols) norm = nullptr;
    // The engine fills a width up to a multiple of 256 with zeros, so P takes as many inputs. Directions: only as many as the model has, in steps of 32
    const int64_t K = w->wide, N = w->rows, own = w->cols; const uint32_t inputs = (uint32_t) ((own + 255) / 256 * 256);
    if (N % STRIP || N / STRIP > 65535 || own > (int64_t) SC3_TS_WIDE) refuse("hexed runs models of up to " + num(SC3_TS_WIDE) + " numbers a token and 2,097,120 tokens in steps of 32; this model has " + num(own) + " and " + num(N), UNSUPPORTED);
    if ((uint64_t) N * 4 < sizeof(sc3_ts_out) || K < STRONG + STRIP) refuse("the output layer of this model is so small that a short one would save nothing: this model has " + num(own) + " and " + num(N) + " tokens", UNSUPPORTED);
    const uint32_t n8 = (uint32_t) STRONG, n2 = (uint32_t) (K - STRONG), ps = SC3_TS_P_STRIP(inputs), as = SC3_TS_A_STRIP(n8, 0u, n2); const auto page = [](uint64_t n) { return (n + 4095) / 4096 * 4096; };
    const uint64_t po = 4096, ao = page(po + (uint64_t) (K / STRIP) * ps), bytes = page(ao + (uint64_t) (N / STRIP) * as);
    printf("output layer: %lld tokens x %lld, %s (%s)\n  %s: %s, read for every token instead of the whole matrix, and up to 512 of its %lld strips\n", (long long) N, (long long) own, gigabytes((uint64_t) N * w->row_bytes).c_str(), ggml_type_name(w->type), printable(job.out).c_str(), gigabytes(bytes).c_str(), (long long) (N / STRIP)); fflush(stdout); if (job.dry) return OK;
    struct stat st; if (lstat(job.out.c_str(), &st) == 0) refuse(printable(job.out) + " is there already; it was not changed. Name another with --out");
    const std::string dir = job.out.find('/') == std::string::npos ? "." : job.out.substr(0, job.out.rfind('/') + 1); struct statvfs vf; if (statvfs(dir.c_str(), &vf)) refuse("cannot use the folder " + printable(dir) + ": " + strerror(errno)); const uint64_t room = (uint64_t) vf.f_bavail * vf.f_frsize, need = bytes + 5000000000ull; if (room < need) refuse("not enough room: " + gigabytes(need) + " needed, 5 GB of it to stay free; " + gigabytes(room) + " are free");
    struct sigaction sa = {}; sa.sa_handler = on_stop; sigaction(SIGINT, &sa, nullptr); sigaction(SIGTERM, &sa, nullptr); omp_set_num_threads(job.threads); const auto t0 = std::chrono::steady_clock::now(); const auto check = [] { if (stopped) refuse("stopped; nothing was kept", INTERRUPTED); };

    // no input so small that dividing by it blows up what is rounded
    Floats g((size_t) K, 0.f); { std::string why; cpu_set_t may, fast; const bool known = !sched_getaffinity(0, sizeof may, &may); const int n = fast_cores(&fast); if (known && n > 1) sched_setaffinity(0, sizeof fast, &fast);
        std::vector<double> q = measured(job.parts, own, n > 1 ? std::min(n, job.threads) : job.threads, why); if (known) sched_setaffinity(0, sizeof may, &may); check();
        if (q.empty()) { fprintf(stderr, "hexed: this model cannot be run for a moment to see how large its last values are (%s). The strengths of its last norm are used instead: every answer stays right, but the short output layer may help less\n", why.c_str());
            q.assign((size_t) own, norm ? 0. : 1.);
            if (norm) { Floats r((size_t) norm->wide); int64_t at = 0; for (int64_t i = 0; i < norm->rows; i++) { norm->read(i, r.data()); for (int64_t k = 0; k < norm->cols; k++) q[(size_t) (at++ % own)] += (double) r[(size_t) k] * r[(size_t) k]; } for (double & v : q) v /= (double) (at / own); } }
        q.resize((size_t) K, 0.);
        double all = 0; for (double v : q) all += v; if (!(all > 0) || !std::isfinite(all)) refuse("the model's last values are empty or damaged"); const double least = .05 * std::sqrt(all / (double) K); for (int64_t k = 0; k < K; k++) g[(size_t) k] = (float) std::max(std::sqrt(q[(size_t) k]), least); }
    const Floats u = directions(*w, g); check();
    Floats in(u.size()), of(u.size()); for (int64_t j = 0; j < K; j++) for (int64_t k = 0; k < K; k++) { in[(size_t) (j * K + k)] = u[(size_t) (j * K + k)] / g[(size_t) k]; of[(size_t) (j * K + k)] = u[(size_t) (j * K + k)] * g[(size_t) k]; }

    Unfinished part; part.path = job.out + ".part"; if (lstat(part.path.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) { const std::string p = part.path; part.path.clear(); refuse(printable(p) + " is in the way"); }
    const int f = open(part.path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0644); if (f < 0) { const int e = errno; const std::string p = part.path; part.path.clear(); refuse("cannot write " + printable(p) + ": " + strerror(e)); }
    if (const int e = posix_fallocate(f, 0, (off_t) bytes)) { close(f); refuse(std::string("no room for the result: ") + strerror(e)); }
    uint8_t * const o = (uint8_t *) mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0); if (o == MAP_FAILED) { close(f); refuse("cannot map the result"); }
    std::string wrong; // an exception must not leave a parallel part
    #pragma omp parallel
    { Floats a((size_t) (STRIP * K)), y((size_t) (STRIP * K)); std::vector<uint8_t> q((size_t) (STRIP * K));
      #pragma omp for schedule(static)
      for (int64_t s = 0; s < K / STRIP; s++) { uint8_t * to = o + po + (uint64_t) s * ps; for (int64_t i = 0; i < STRIP; i++) { const float v = rounded(&in[(size_t) ((s * STRIP + i) * K)], K, 8, &q[(size_t) (i * K)]); memcpy(to + 4 * i, &v, 4); for (int64_t k = 0; k < (int64_t) inputs; k++) to[128 + k / 4 * 128 + i * 4 + k % 4] = k < K ? q[(size_t) (i * K + k)] : 128; } }
      #pragma omp for schedule(dynamic, 8)
      for (int64_t s = 0; s < N / STRIP; s++) { if (stopped) continue; try { uint8_t * to = o + ao + (uint64_t) s * as; memset(to, 0, as);
          for (int64_t i = 0; i < STRIP; i++) w->read(s * STRIP + i, &a[(size_t) (i * K)]); products(a.data(), STRIP, of.data(), K, K, y.data());
          for (int64_t i = 0; i < STRIP; i++) { const float * r = &y[(size_t) (i * K)]; const float v8 = rounded(r, n8, 8, q.data()), v2 = rounded(r + n8, n2, 2, q.data() + n8); memcpy(to + 4 * i, &v8, 4); memcpy(to + 256 + 4 * i, &v2, 4); // the 4-bit part between them is empty
              uint8_t * e = to + 384, * t = e + n8 * 32; for (uint32_t k = 0; k < n8; k++) e[k / 4 * 128 + (uint32_t) i * 4 + k % 4] = q[k]; for (uint32_t k = 0; k < n2; k++) t[k / 16 * 128 + (uint32_t) i * 4 + k % 4] |= (uint8_t) (q[n8 + k] << (k / 4 % 4 * 2)); }
      } catch (const std::exception & x) {
          #pragma omp critical
          wrong = x.what(); } } }
    sc3_ts_file h = {}; h.magic = SC3_TS_MAGIC; h.version = 1; h.vocab = (uint32_t) N; h.K = inputs; h.cols = (uint32_t) K; h.n8 = n8; h.n2 = n2; h.bytes = bytes; h.p_off = po; h.a_off = ao; h.p_strip = ps; h.a_strip = as; const uint64_t tag = ts_model_tag(job.model.c_str()); static_assert(sizeof h <= TS_TAG_AT, "the fingerprint lies behind the header"); memcpy(o, &h, sizeof h); memcpy(o + TS_TAG_AT, &tag, 8);
    const bool bad = msync(o, bytes, MS_SYNC) != 0; munmap(o, bytes); const bool bad2 = fsync(f) != 0; close(f); check(); if (!wrong.empty()) refuse(wrong); if (bad || bad2) refuse("cannot write the result to the disk"); if (!tag) refuse("cannot read " + printable(job.model) + " for its fingerprint");
    if (syscall(SYS_renameat2, AT_FDCWD, part.path.c_str(), AT_FDCWD, job.out.c_str(), RENAME_NOREPLACE)) refuse("cannot finish " + printable(job.out) + ": " + strerror(errno)); part.path.clear();
    const auto folder = [](const std::string & p) { char b[PATH_MAX]; const size_t e = p.rfind('/'); const std::string f = e == std::string::npos ? "." : p.substr(0, e + 1); return std::string(realpath(f.c_str(), b) ? b : f.c_str()); }; const bool beside = folder(job.out) == folder(job.model);
    printf("wrote %s in %.0f s\n", printable(job.out).c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (beside) printf("hexed finds it there by itself, as long as it lies beside the model: hexed here -m %s\n", printable(job.model).c_str()); else printf("Use it: hexed here -m %s --two-stage %s\n", printable(job.model).c_str(), printable(job.out).c_str());
    return OK;
}

} // namespace hexed
