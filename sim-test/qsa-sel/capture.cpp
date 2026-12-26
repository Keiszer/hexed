/* llama.cpp on the CPU, one token at a time: for every attention layer, the indexer's input at every position (x-L.bin, float[2048]
 * per position) and the rows it then lets attention read (sel-L.bin, per position: count, then the positions). Also rope.bin, the
 * rotation table the engine's loader builds. usage: capture MODEL TABLE IDS OUTDIR THREADS
 * SCORES=file FROM=n in the environment: also the scores from position n on, as llama_scores writes them. PLAIN=1: the unpacked kernels.
 * TOP_K=n: how many rows attention may read (4 x the pool count: all). */
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static std::string out; static FILE * fx[64], * fs[64]; static int nx[64], ns[64];
static FILE * layer_file(FILE ** tab, const char * stem, int l) { if (!tab[l]) tab[l] = fopen((out + "/" + stem + std::to_string(l) + ".bin").c_str(), "wb"); if (!tab[l]) exit(3); return tab[l]; }
static bool cb(struct ggml_tensor * t, bool ask, void *) {
    const bool raw = !strncmp(t->name, "indexer_k_raw-", 14), sel = !strncmp(t->name, "indexer_sel-", 12);
    if (ask) return raw || sel;
    const int l = atoi(strrchr(t->name, '-') + 1); if (l < 0 || l > 63) exit(3);
    if (raw) { const ggml_tensor * x = t->src[1]; if (x->ne[0] != 2048 || ggml_nelements(x) != 2048 || x->type != GGML_TYPE_F32) { fprintf(stderr, "unexpected input shape\n"); exit(3); }
        float v[2048]; ggml_backend_tensor_get(x, v, 0, sizeof v); fwrite(v, 4, 2048, layer_file(fx, "x-", l)); nx[l]++; }
    else { const int64_t n = t->ne[0]; if (ggml_nelements(t) != n) exit(3); std::vector<uint8_t> d(ggml_nbytes(t)); ggml_backend_tensor_get(t, d.data(), 0, d.size()); std::vector<uint32_t> r;
        for (int64_t i = 0; i < n; i++) { const float m = t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((ggml_fp16_t *) d.data())[i]) : ((float *) d.data())[i]; if (m == 0.0f) r.push_back((uint32_t) i); }
        const uint32_t c = (uint32_t) r.size(); FILE * f = layer_file(fs, "sel-", l); fwrite(&c, 4, 1, f); fwrite(r.data(), 4, c, f); ns[l]++; }
    return true;
}
static void rope(int count) {
    ggml_context * c = ggml_init({ (size_t) 64 << 20, nullptr, false }); ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 1, count), * p = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * count);
    for (int j = 0; j < count; j++) { float * r = (float *) x->data + j * 256; memset(r, 0, 1024); for (int i = 0; i < 32; i++) r[i] = 1; for (int k = 0; k < 4; k++) ((int32_t *) p->data)[k * count + j] = j; }
    int sections[GGML_MROPE_SECTIONS] = { 11, 11, 10, 0 }; ggml_tensor * y = ggml_rope_multi(c, x, p, nullptr, 64, sections, GGML_ROPE_TYPE_IMROPE, 32768, 1e7f, 1, 0, 1, 32, 1);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, y); if (ggml_graph_compute_with_ctx(c, g, 1) != GGML_STATUS_SUCCESS) exit(3);
    FILE * f = fopen((out + "/rope.bin").c_str(), "wb"); for (int j = 0; j < count; j++) fwrite((float *) y->data + j * 256, 4, 64, f); fclose(f); ggml_free(c);
}
int main(int c, char ** a) {
    if (c != 6) return 2;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); llama_backend_init(); out = a[4];
    ggml_backend_dev_t none[1] = { nullptr }; auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.devices = none; if (getenv("PLAIN")) mp.use_extra_bufts = false; /* the unpacked kernels */
    llama_model_kv_override kv[2] = {}; if (getenv("TOP_K")) { snprintf(kv[0].key, sizeof kv[0].key, "qwen4exp.attention.indexer.top_k"); kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT; kv[0].val_i64 = atoi(getenv("TOP_K")); mp.kv_overrides = kv; }
    const char * two[2] = { a[1], a[2] }; llama_model * m = llama_model_load_from_splits(two, 2, mp); if (!m) return 1;
    std::vector<llama_token> ids; for (char * p = a[3]; *p;) { ids.push_back((llama_token) strtol(p, &p, 10)); if (*p == ',') p++; }
    const int n = (int) ids.size(), th = atoi(a[5]);
    auto cp = llama_context_default_params(); cp.n_ctx = (uint32_t) (n > 1024 ? n : 1024); cp.n_batch = cp.n_ubatch = 32; cp.n_threads = cp.n_threads_batch = th; cp.offload_kqv = false; cp.op_offload = false; cp.cb_eval = cb;
    llama_context * x = llama_init_from_model(m, cp); if (!x) return 1;
    rope(n + 64); const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m)), from = getenv("FROM") ? atoi(getenv("FROM")) : n; FILE * sf = nullptr;
    if (getenv("SCORES")) { sf = fopen(getenv("SCORES"), "wb"); if (!sf || from >= n) return 3; const unsigned h[4] = { 0x52435351u, (unsigned) (n - from), (unsigned) nv, 0 }; fwrite(h, 4, 4, sf); fwrite(ids.data() + from, 4, (size_t) (n - from), sf); }
    for (int i = 0; i < n; i++) { llama_batch q = llama_batch_init(1, 0, 1); q.n_tokens = 1; q.token[0] = ids[(size_t) i]; q.pos[0] = i; q.n_seq_id[0] = 1; q.seq_id[0][0] = 0; q.logits[0] = i + 1 == n || (sf && i >= from);
        if (llama_decode(x, q)) return 1;
        if (sf && i >= from && fwrite(llama_get_logits_ith(x, 0), 4, (size_t) nv, sf) != (size_t) nv) return 3;
        llama_batch_free(q); }
    for (int l = 0; l < 64; l++) if (nx[l] || ns[l]) { printf("layer %d: %d inputs, %d selections\n", l, nx[l], ns[l]); if (nx[l] != n || ns[l] != n) return 1; fclose(fx[l]); fclose(fs[l]); }
    return sf && fclose(sf) ? 3 : 0;
}
