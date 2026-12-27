/* taps MODEL TABLE OUT THREADS PROMPT ANSWER [PROMPT ANSWER ...] [-- PROMPT ANSWER ...]: like feat, but keeps every value a drafter could have been trained on, in one load of the model;
 * every group (between --) is one pass. PROMPT may be a text or NAME.pids (numbers with commas); ANSWER a text that holds its prompt, or NAME.ids (numbers of prompt and answer).
 * OUT.G.head: per text u32 tokens, first of the answer; the tokens. OUT.G.NAME: a row a token: float scale, then halves (value = half x scale). Names:
 *   mixA-L, mixB-L  output of the first and second hyper-connection mix of layer L (in front of attention or GDN, in front of the experts), L = id, id+1, id+2 of the ids 19, 23, 27, 31, 35
 *   res-L           the four streams after layer L (4 x 2,048), L = id;  res-L also for id-1 and id+1 as their mean only (mean-L)
 * PROBS=G:FILE: for group G as feat's PROBS (needs 1 MB a token of the group's padded length). STOPFILE: ends when that file exists. pick makes the drafter's input of these files. */
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>
typedef std::vector<llama_token> Tk; static const int ID[5] = { 19, 23, 27, 31, 35 };
static int n_all, L; static std::vector<Tk> T; static std::string pre; static std::map<std::string, int> seen; static float top = 0;
static bool near(int il, int lo, int hi) { for (int i : ID) if (il >= i + lo && il <= i + hi) return true; return false; }
static void put(const std::string & n, const float * v, int w) { FILE * f = fopen((pre + n).c_str(), "wb"); if (!f) { perror(n.c_str()); exit(1); } std::vector<ggml_fp16_t> h((size_t) w); std::vector<float> t((size_t) w);
    for (size_t s = 0; s < T.size(); s++) for (size_t j = 0; j < T[s].size(); j++) { const float * x = v + (s * (size_t) L + j) * (size_t) w; float m = 0; for (int i = 0; i < w; i++) m = std::max(m, std::fabs(x[i])); top = std::max(top, m); const float sc = m > 0 ? m / 32768.f : 1.f; for (int i = 0; i < w; i++) t[(size_t) i] = x[i] / sc; ggml_fp32_to_fp16_row(t.data(), h.data(), w); if (fwrite(&sc, 4, 1, f) != 1 || fwrite(h.data(), 2, (size_t) w, f) != (size_t) w) exit(1); }
    if (fclose(f)) exit(1); }
static bool cb(ggml_tensor * t, bool ask, void *) {
    int il; const bool mx = sscanf(t->name, "hc_mixed-%d", &il) == 1, rs = !mx && sscanf(t->name, "l_last-%d", &il) == 1;
    if ((mx || rs) && t->name != (mx ? "hc_mixed-" : "l_last-") + std::to_string(il)) return !ask; /* views carry the name with an addition */
    if (!(mx && near(il, 0, 2)) && !(rs && near(il, -1, 1))) return !ask;
    if (ask) return true;
    if (const char * q = getenv("STOPFILE")) if (!access(q, F_OK)) { fprintf(stderr, "stopped by %s\n", q); _exit(9); }
    const int64_t rows = mx ? t->ne[1] : t->ne[2]; if (t->type != GGML_TYPE_F32 || t->ne[0] != 2048 || rows != n_all || (rs && t->ne[1] != 4)) { fprintf(stderr, "%s: %lld %lld %lld\n", t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]); exit(3); }
    std::vector<float> v((size_t) ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); const std::string l = std::to_string(il);
    if (mx) { put(std::string(seen["m" + l]++ ? "mixB-" : "mixA-") + l, v.data(), 2048); return true; }
    if (near(il, 0, 0)) put("res-" + l, v.data(), 8192);
    std::vector<float> m((size_t) n_all * 2048); for (size_t j = 0; j < (size_t) n_all; j++) for (size_t i = 0; i < 2048; i++) { const float * x = v.data() + j * 8192 + i; m[j * 2048 + i] = (x[0] + x[2048] + x[4096] + x[6144]) * .25f; } put("mean-" + l, m.data(), 2048); seen["r" + l]++; return true;
}
static std::string file(const std::string & p) { std::ifstream f(p); if (!f) { perror(p.c_str()); exit(2); } std::stringstream s; s << f.rdbuf(); return s.str(); }
static bool ends(const std::string & a, const char * e) { const size_t n = strlen(e); return a.size() > n && a.substr(a.size() - n) == e; }
static Tk nums(std::string s) { for (char & c : s) if (c == ',') c = ' '; std::stringstream f(s); Tk t; for (int z; f >> z;) t.push_back(z); return t; }
int main(int c, char ** a) {
    if (c < 7) return 2;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); llama_backend_init();
    ggml_backend_dev_t none[1] = { nullptr }; auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.devices = none; mp.use_extra_bufts = false;
    const char * two[2] = { a[1], a[2] }; llama_model * m = llama_model_load_from_splits(two, 2, mp); if (!m) return 1; const llama_vocab * v = llama_model_get_vocab(m); const int th = atoi(a[4]);
    const auto tok = [&](const std::string & s) { Tk t(s.size() + 8); const int n = llama_tokenize(v, s.data(), (int) s.size(), t.data(), (int) t.size(), true, true); if (n < 0) exit(2); t.resize((size_t) n); return t; };
    for (int i = 5, g = 0; i < c; i++, g++) {
        T.clear(); seen.clear(); L = 0; top = 0; std::vector<int> first; pre = std::string(a[3]) + "." + std::to_string(g) + ".";
        for (; i + 1 < c && strcmp(a[i], "--"); i += 2) { const std::string pn = a[i], an = a[i + 1]; std::string p = file(pn); if (!p.empty() && p.back() == '\n') p.pop_back(); const Tk h = ends(pn, ".pids") ? nums(p) : tok(p); Tk q;
            if (ends(an, ".ids")) q = nums(file(an)); else { std::string t = file(an); const size_t k = t.find(p); if (k == std::string::npos) { fprintf(stderr, "%s does not hold its prompt\n", an.c_str()); return 2; } t = t.substr(k); while (!t.empty() && t.back() == '\n') t.pop_back(); q = tok(t); }
            if (q.size() <= h.size() || !std::equal(h.begin(), h.end(), q.begin())) { fprintf(stderr, "%s does not begin with its prompt\n", an.c_str()); return 2; }
            T.push_back(q); first.push_back((int) h.size()); L = std::max(L, (int) q.size()); printf("group %d: %s, %zu tokens, answer from %zu\n", g, an.c_str(), q.size(), h.size()); }
        const int S = (int) T.size(); if (!S) return 2; n_all = S * L; const char * pr = getenv("PROBS"); const bool pb = pr && atoi(pr) == g; pr = pb ? strchr(pr, ':') + 1 : nullptr;
        auto cp = llama_context_default_params(); cp.n_ctx = (uint32_t) (S * ((L + 255) / 256 * 256)); cp.n_batch = cp.n_ubatch = (uint32_t) n_all; cp.n_seq_max = (uint32_t) S; cp.n_threads = cp.n_threads_batch = th; cp.offload_kqv = false; cp.op_offload = false; cp.cb_eval = cb;
        llama_context * x = llama_init_from_model(m, cp); if (!x) return 1;
        llama_batch q = llama_batch_init(n_all, 0, 1); q.n_tokens = n_all; for (int s = 0, k = 0; s < S; s++) for (int j = 0; j < L; j++, k++) { q.token[k] = j < (int) T[s].size() ? T[s][j] : 198; q.pos[k] = j; q.n_seq_id[k] = 1; q.seq_id[k][0] = s; q.logits[k] = (pb && j >= first[s] - 1 && j + 1 < (int) T[s].size()) || j == L - 1; }
        const auto t0 = ggml_time_us(); if (llama_decode(x, q)) return 1;
        int nm = 0, nr = 0; for (const auto & e : seen) (e.first[0] == 'm' ? nm : nr) += e.second; if (nm != 30 || nr != 15) { fprintf(stderr, "%d mixes, %d residuals\n", nm, nr); return 3; }
        if (pb) { FILE * o = fopen(pr, "w"); if (!o) return 1; const int nv = llama_vocab_n_tokens(v);
            for (int s = 0; s < S; s++) for (int j = first[s] - 1; j + 1 < (int) T[s].size(); j++) { const float * l = llama_get_logits_ith(x, s * L + j); std::vector<int> ix(nv); for (int k = 0; k < nv; k++) ix[k] = k; std::partial_sort(ix.begin(), ix.begin() + 20, ix.end(), [l](int p, int r) { return l[p] > l[r]; });
                double w[20], sum = 0, got = 0; for (int k = 0; k < 20; k++) sum += w[k] = exp((double) l[ix[k]] - l[ix[0]]); int keep = 0; while (keep < 20 && got < .95 * sum) got += w[keep++]; double mine = 0; for (int k = 0; k < keep; k++) if (ix[k] == T[s][j + 1]) mine = w[k] / got; fprintf(o, "%d %d %.6f %.6f\n", s, j + 1, mine, w[0] / got); }
            fclose(o); }
        FILE * f = fopen((pre + "head").c_str(), "wb"); if (!f) return 1; for (int s = 0; s < S; s++) { const unsigned h[2] = { (unsigned) T[s].size(), (unsigned) first[s] }; fwrite(h, 4, 2, f); fwrite(T[s].data(), 4, h[0], f); } if (fclose(f)) return 1;
        printf("group %d: %d tokens in one pass, %.1f s; largest value %.0f\n", g, n_all, (double) (ggml_time_us() - t0) / 1e6, top); fflush(stdout); llama_batch_free(q); llama_free(x);
    }
    return 0;
}
