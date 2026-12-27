/* feat MODEL TABLE OUT THREADS PROMPT ANSWER [PROMPT ANSWER ...]: what the DFlash2 drafter reads from the target, for texts that exist already. llama.cpp on the processor, model mapped, not copied:
 * all texts in ONE pass, so that every layer is read from the file once. Taps: the mix in front of the attention of layers 20, 24, 28, 32, 36 (the drafter's "target layers" 19 ... 35 count layer outputs).
 * An ANSWER file NAME.ids holds token numbers instead, prompt and answer together, as the engine wrote them.
 * PROBS=FILE: for every place the probability with which the target draws the token that follows, after top-k 20, temperature 1 and top-p 0.95 (hexed's order), and that of its likeliest token.
 * OUT: per text u32 tokens, first token of the answer; the tokens; tokens x 5 x 2,048 floats. */
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
static const int TAP[5] = { 20, 24, 28, 32, 36 }; static std::vector<float> got[5]; static int n_all, passes;
static bool cb(ggml_tensor * t, bool ask, void *) {
    int il; if (sscanf(t->name, "hc_mixed-%d", &il) != 1) return !ask;
    int k = 0; while (k < 5 && TAP[k] != il) k++;
    if (k == 5 || !got[k].empty()) return !ask; /* the second of a layer is the experts' */
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != 2048 || t->ne[1] != n_all) { fprintf(stderr, "tap %s: %lld x %lld\n", t->name, (long long) t->ne[0], (long long) t->ne[1]); exit(3); }
    got[k].resize((size_t) n_all * 2048); ggml_backend_tensor_get(t, got[k].data(), 0, got[k].size() * 4); passes++; return true;
}
static std::string file(const char * p) { std::ifstream f(p); if (!f) { perror(p); exit(2); } std::stringstream s; s << f.rdbuf(); return s.str(); }
int main(int c, char ** a) {
    if (c < 7 || (c - 5) % 2) return 2;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); llama_backend_init();
    ggml_backend_dev_t none[1] = { nullptr }; auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.devices = none; mp.use_extra_bufts = false;
    const char * two[2] = { a[1], a[2] }; llama_model * m = llama_model_load_from_splits(two, 2, mp); if (!m) return 1; const llama_vocab * v = llama_model_get_vocab(m);
    const auto tok = [&](const std::string & s) { std::vector<llama_token> t(s.size() + 8); const int n = llama_tokenize(v, s.data(), (int) s.size(), t.data(), (int) t.size(), true, true); if (n < 0) exit(2); t.resize((size_t) n); return t; };
    const int S = (c - 5) / 2, th = atoi(a[4]); std::vector<std::vector<llama_token>> T; std::vector<int> first; int L = 0;
    for (int s = 0; s < S; s++) {
        std::string p = file(a[5 + 2 * s]); if (!p.empty() && p.back() == '\n') p.pop_back(); /* as -f of llama.cpp */
        const std::string an = a[6 + 2 * s]; if (an.size() > 4 && an.substr(an.size() - 4) == ".ids") { std::ifstream f(an); std::vector<llama_token> q; for (int z; f >> z;) q.push_back(z); const auto h = tok(p); if (q.size() <= h.size() || !std::equal(h.begin(), h.end(), q.begin())) { fprintf(stderr, "%s does not begin with its prompt\n", an.c_str()); return 2; } T.push_back(q); first.push_back((int) h.size()); L = std::max(L, (int) q.size()); continue; }
        std::string t = file(a[6 + 2 * s]); const size_t i = t.find(p); if (i == std::string::npos) { fprintf(stderr, "%s does not hold its prompt\n", a[6 + 2 * s]); return 2; }
        t = t.substr(i); while (!t.empty() && t.back() == '\n') t.pop_back();
        T.push_back(tok(t)); first.push_back((int) tok(p).size()); L = std::max(L, (int) T.back().size()); }
    n_all = S * L; auto cp = llama_context_default_params(); cp.n_ctx = (uint32_t) (S * ((L + 255) / 256 * 256)); cp.n_batch = cp.n_ubatch = (uint32_t) n_all; cp.n_seq_max = (uint32_t) S; cp.n_threads = cp.n_threads_batch = th; cp.offload_kqv = false; cp.op_offload = false; cp.cb_eval = cb;
    llama_context * x = llama_init_from_model(m, cp); if (!x) return 1;
    llama_batch q = llama_batch_init(n_all, 0, 1); q.n_tokens = n_all; for (int s = 0, k = 0; s < S; s++) for (int j = 0; j < L; j++, k++) { q.token[k] = j < (int) T[s].size() ? T[s][j] : 198; q.pos[k] = j; q.n_seq_id[k] = 1; q.seq_id[k][0] = s; q.logits[k] = getenv("PROBS") ? 1 : j == L - 1; }
    const auto t0 = ggml_time_us(); if (llama_decode(x, q)) return 1;
    if (passes != 5) { fprintf(stderr, "%d of 5 taps\n", passes); return 3; }
    if (const char * pn = getenv("PROBS")) { FILE * o = fopen(pn, "w"); if (!o) return 1; const int nv = llama_vocab_n_tokens(v);
        for (int s = 0; s < S; s++) for (int j = first[s] - 1; j + 1 < (int) T[s].size(); j++) { const float * l = llama_get_logits_ith(x, s * L + j); std::vector<int> ix(nv); for (int i = 0; i < nv; i++) ix[i] = i; std::partial_sort(ix.begin(), ix.begin() + 20, ix.end(), [l](int p, int q) { return l[p] > l[q]; });
            double pr[20], sum = 0, got = 0; for (int i = 0; i < 20; i++) sum += pr[i] = exp((double) l[ix[i]] - l[ix[0]]); int keep = 0; while (keep < 20 && got < .95 * sum) got += pr[keep++]; double mine = 0; for (int i = 0; i < keep; i++) if (ix[i] == T[s][j + 1]) mine = pr[i] / got; fprintf(o, "%d %d %.6f %.6f\n", s, j + 1, mine, pr[0] / got); }
        fclose(o); }
    FILE * f = fopen(a[3], "wb"); if (!f) return 1;
    for (int s = 0; s < S; s++) { const unsigned h[2] = { (unsigned) T[s].size(), (unsigned) first[s] }; fwrite(h, 4, 2, f); fwrite(T[s].data(), 4, h[0], f); for (unsigned j = 0; j < h[0]; j++) for (int k = 0; k < 5; k++) fwrite(got[k].data() + ((size_t) s * L + j) * 2048, 4, 2048, f); printf("%s: %u tokens, answer from %u\n", a[6 + 2 * s], h[0], h[1]); }
    printf("%d tokens in one pass, %.1f s\n", n_all, (double) (ggml_time_us() - t0) / 1e6); return fclose(f);
}
