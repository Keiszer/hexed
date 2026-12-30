/* llama.cpp's scores after every token, on the CPU only: MODEL TABLE IDS OUT BATCH THREADS; TABLE -: the model is one file. Same file format as quasar_gen --scores.
 * TOP_K=n in the environment: how many rows llama.cpp's sparse attention may read (the file's indexer.top_k); 4 x the pool count reads them all.
 * FROM=n in the environment: write only the scores from position n on, as QUASAR_SCORES_FROM does. */
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int c, char ** a) {
    if (c != 7) return 2;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); if (getenv("BACKENDS")) ggml_backend_load_all_from_path(getenv("BACKENDS")); /* the folder of an official package */ llama_backend_init();
    ggml_backend_dev_t none[1] = { nullptr }; auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.devices = none; if (getenv("PLAIN")) mp.use_extra_bufts = false; /* the unpacked kernels */
    llama_model_kv_override kv[2] = {}; if (getenv("TOP_K")) { snprintf(kv[0].key, sizeof kv[0].key, "qwen4exp.attention.indexer.top_k"); kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT; kv[0].val_i64 = atoi(getenv("TOP_K")); mp.kv_overrides = kv; }
    const char * two[2] = { a[1], a[2] }; llama_model * m = llama_model_load_from_splits(two, strcmp(a[2], "-") ? 2 : 1, mp); if (!m) return 1;
    std::vector<llama_token> ids; for (char * p = a[3]; *p;) { ids.push_back((llama_token) strtol(p, &p, 10)); if (*p == ',') p++; }
    const int n = (int) ids.size(), b = atoi(a[5]), th = atoi(a[6]), nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    auto cp = llama_context_default_params(); cp.n_ctx = (uint32_t) std::max(n, 1024); cp.n_batch = cp.n_ubatch = (uint32_t) std::max(b, 32); cp.n_threads = cp.n_threads_batch = th; cp.offload_kqv = false; cp.op_offload = false; for (int i = 0; i < 2; i++) if (const char * k = getenv(i ? "KV_V" : "KV_K")) { int t = 0; while (t < GGML_TYPE_COUNT && (!ggml_type_name((ggml_type) t) || strcmp(ggml_type_name((ggml_type) t), k))) t++; if (t == GGML_TYPE_COUNT) return 2; (i ? cp.type_v : cp.type_k) = (ggml_type) t; if (ggml_is_quantized((ggml_type) t)) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; } /* keys and values by ggml name, such as q8_0; default f16 */ llama_context * x = llama_init_from_model(m, cp); if (!x) return 1;
    FILE * f = fopen(a[4], "wbx"); if (!f) return 1; const int from = getenv("FROM") ? atoi(getenv("FROM")) : 0; if (from < 0 || from >= n) return 2; const unsigned h[4] = { 0x52435351u, (unsigned) (n - from), (unsigned) nv, 0 }; fwrite(h, 4, 4, f); fwrite(ids.data() + from, 4, (size_t) (n - from), f); const auto t0 = ggml_time_us();
    for (int i = 0; i < n; i += b) { const int k = std::min(b, n - i); llama_batch q = llama_batch_init(k, 0, 1); q.n_tokens = k; for (int j = 0; j < k; j++) { q.token[j] = ids[(size_t) (i + j)]; q.pos[j] = i + j; q.n_seq_id[j] = 1; q.seq_id[j][0] = 0; q.logits[j] = i + j >= from; }
        if (llama_decode(x, q)) return 1;
        for (int j = 0; j < k; j++) if (i + j >= from && fwrite(llama_get_logits_ith(x, j), 4, (size_t) nv, f) != (size_t) nv) return 1;
        llama_batch_free(q); }
    printf("llama.cpp CPU: %d tokens, batch %d, %d threads, %.1f ms per token\n", n, b, th, (double) (ggml_time_us() - t0) / 1e3 / n); return fclose(f);
}
