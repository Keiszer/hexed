/* gdp_cmp MODEL.gguf LAYER TOKENS: a DeltaProduct layer with a dense part behind it, by gdp_ref.h and by ggml (the operations of llama.cpp's nemochonk.cpp, b13805), from the model's own weights and embeddings.
 * In two calls, so that the history of the convolution and the state have to be carried over. Says how far the two are apart. */
#include <stdio.h>
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "gdp_ref.h"
static struct gguf_context *G; static struct ggml_context *names, *W; static FILE *f; static uint32_t L;
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
static struct ggml_tensor *get(const char *n) { /* a tensor of the file, as stored */
    const struct ggml_tensor *t = ggml_get_tensor(names, n); if (!t) DIE("no %s", n); struct ggml_tensor *x = ggml_dup_tensor(W, t); const size_t b = ggml_nbytes(x);
    if (fseeko(f, (off_t)(gguf_get_data_offset(G) + gguf_get_tensor_offset(G, gguf_find_tensor(G, n))), SEEK_SET) || fread(x->data, 1, b, f) != b) DIE("cannot read %s", n); return x; }
static struct ggml_tensor *in(const char *n) { char s[96]; snprintf(s, sizeof s, "blk.%u.%s", L, n); return get(s); }
static float *fl(struct ggml_tensor *t) { if (t->type == GGML_TYPE_F32) return t->data; const size_t n = (size_t)ggml_nelements(t); float *p = malloc(n * 4u); ggml_get_type_traits(t->type)->to_float(t->data, p, (int64_t)n); return p; }
static void far(const char *what, const float *a, const float *b, size_t n) { double e = 0, s = 0, w = 0; for (size_t i = 0; i < n; i++) { const double d = (double)a[i] - b[i]; e += d * d; s += (double)b[i] * b[i]; if (fabs(d) > w) w = fabs(d); } printf("%-34s error %.2e of its size, largest %.2e\n", what, sqrt(e / (s > 0 ? s : 1)), w); if (!(sqrt(e / (s > 0 ? s : 1)) < 2e-5)) { puts("TOO FAR"); exit(1); } }
static struct ggml_tensor *run(struct ggml_context *c, struct ggml_tensor *t) { struct ggml_cgraph *g = ggml_new_graph(c); ggml_build_forward_expand(g, t); if (ggml_graph_compute_with_ctx(c, g, 4) != GGML_STATUS_SUCCESS) DIE("ggml refuses"); return t; }
int main(int c_, char **v) {
    if (c_ < 4) return 2; L = (uint32_t)atoi(v[2]); const uint32_t T = (uint32_t)atoi(v[3]); struct gguf_init_params p = { true, &names }; G = gguf_init_from_file(v[1], p); f = fopen(v[1], "rb"); if (!G || !f) DIE("cannot open %s", v[1]);
    W = ggml_init((struct ggml_init_params){ 1200u << 20, NULL, false }); const float eps = 1e-5f; const int64_t D = 128, H = 24, V = 64, r = 3, E = 3072, S = 3;
    struct ggml_tensor *q = in("attn_q.weight"), *k = in("attn_k.weight"), *va = in("attn_v.weight"), *ga = in("attn_gate.weight"), *o = in("attn_output.weight"), *al = in("ssm_alpha.weight"), *be = in("ssm_beta.weight"), *cw = in("ssm_conv1d.weight"), *dt = in("ssm_dt.bias"), *a = in("ssm_a.weight"), *no = in("ssm_norm.weight"), *an = in("attn_norm.weight"),
        *rd = in("hc_attn_read.weight"), *wr = in("hc_attn_write.weight"), *mx = in("hc_attn_mix.weight"), *fn = in("ffn_norm.weight"), *up = in("ffn_up.weight"), *dn = in("ffn_down.weight"), *fr = in("hc_ffn_read.weight"), *fw = in("hc_ffn_write.weight"), *fm = in("hc_ffn_mix.weight");
    const struct ggml_tensor *et = ggml_get_tensor(names, "token_embd.weight"); const size_t row = ggml_row_size(et->type, E); const int64_t C = H * (D + r * (D + V));
    float *taps = malloc((size_t)C * 16u); for (int64_t i = 0; i < C; i++) for (int j = 0; j < 4; j++) taps[j * C + i] = ((float *)cw->data)[4 * i + j];
    const struct gdp g = { (uint32_t)H, (uint32_t)D, (uint32_t)V, (uint32_t)r, taps, a->data, dt->data, no->data, eps, 0 }; if (gdp_c(&g) != C) DIE("channels");
    float *ring = calloc((size_t)C * 3u, 4), *st = calloc((size_t)(H * V * D), 4), *ring_g = calloc((size_t)C * 3u, 4), *st_g = calloc((size_t)(H * D * D), 4);
    for (uint32_t at = 0, M; at < T; at += M) { M = at ? T - at : T * 3u / 5u; struct ggml_context *c = ggml_init((struct ggml_init_params){ 900u << 20, NULL, false }); const size_t n = (size_t)M * E;
        /* the streams before layer L: three times the embedding, as before layer 0 */
        float *s = malloc(n * 12u), *x = malloc(n * 4u), *y = malloc(n * 4u); char *raw = malloc(row); for (uint32_t t = 0; t < M; t++) { const uint32_t id = (at + t) * 7919u % 50000u + 1000u; if (fseeko(f, (off_t)(gguf_get_data_offset(G) + gguf_get_tensor_offset(G, gguf_find_tensor(G, "token_embd.weight")) + id * row), SEEK_SET) || fread(raw, 1, row, f) != row) DIE("embedding"); ggml_get_type_traits(et->type)->to_float(raw, s + (size_t)t * 3u * E, E); for (int j = 1; j < 3; j++) memcpy(s + ((size_t)t * 3u + j) * E, s + (size_t)t * 3u * E, E * 4u); }
        /* ggml keeps a place's three streams together */
        struct ggml_tensor *sg = ggml_new_tensor_2d(c, GGML_TYPE_F32, S, E * M); for (uint32_t t = 0; t < M; t++) for (int64_t i = 0; i < E; i++) for (int j = 0; j < 3; j++) ((float *)sg->data)[(t * E + i) * 3 + j] = s[((size_t)t * 3u + j) * E + i];
#define READ(w, nrm) ggml_mul(c, ggml_rms_norm(c, ggml_reshape_2d(c, ggml_mul_mat(c, w, sg), E, M), eps), nrm)
#define WRITE(m, w, u) sg = ggml_add(c, ggml_mul_mat(c, m, sg), ggml_mul_mat(c, ggml_reshape_2d(c, w, 1, S), ggml_reshape_2d(c, u, 1, E * M)))
        struct ggml_tensor *xg = run(c, READ(rd, an)); hc3_read(M, 3, E, s, rd->data, an->data, eps, x); far("read and norm", x, xg->data, n);
        struct ggml_tensor *qkv = ggml_concat(c, ggml_concat(c, ggml_mul_mat(c, q, xg), ggml_mul_mat(c, k, xg), 0), ggml_mul_mat(c, va, xg), 0), *B = ggml_mul_mat(c, be, xg), *A = ggml_mul_mat(c, al, xg), *Z = ggml_mul_mat(c, ga, xg); run(c, qkv); run(c, B); run(c, A); run(c, Z);
        /* by ggml */
        struct ggml_tensor *R = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3, C); for (int64_t i = 0; i < C; i++) for (int j = 0; j < 3; j++) ((float *)R->data)[3 * i + j] = ring_g[j * C + i];
        struct ggml_tensor *cv = ggml_concat(c, R, ggml_cont(c, ggml_transpose(c, qkv)), 0), *m = ggml_silu(c, ggml_ssm_conv(c, ggml_reshape_3d(c, cv, 3 + M, C, 1), cw));
#define PART(off, w, n_) ggml_view_4d(c, m, w, H, n_, M, (w) * m->nb[0], (w) * H * m->nb[0], m->nb[1], (off) * m->nb[0])
#define L2(t) ggml_scale(c, ggml_rms_norm(c, t, GDP_EPS / 128.0f), 1.0f / sqrtf(128.0f))
        struct ggml_tensor *Q = ggml_pad_ext(c, L2(PART(0, D, 1)), 0, 0, 0, 0, r - 1, 0, 0, 0), *K = L2(PART(H * D, D, r)), *U = ggml_pad(c, PART(H * D * (1 + r), V, r), D - V, 0, 0, 0), *b = ggml_sigmoid(c, B), *d = ggml_mul(c, ggml_softplus(c, ggml_add(c, A, dt)), a); d = ggml_pad(c, ggml_reshape_3d(c, d, H, 1, M), 0, r - 1, 0, 0);
        struct ggml_tensor *S0 = ggml_new_tensor_4d(c, GGML_TYPE_F32, D, D, H, 1); memcpy(S0->data, st_g, ggml_nbytes(S0));
        struct ggml_tensor *z = ggml_gated_delta_net_ext(c, ggml_reshape_4d(c, ggml_cont(c, Q), D, H, M * r, 1), ggml_reshape_4d(c, ggml_cont(c, K), D, H, M * r, 1), ggml_reshape_4d(c, ggml_cont(c, U), D, H, M * r, 1), ggml_reshape_4d(c, ggml_cont(c, d), 1, H, M * r, 1), ggml_reshape_4d(c, b, 1, H, M * r, 1), S0, NULL, NULL, NULL, NULL, false); run(c, z);
        memcpy(st_g, (float *)z->data + D * H * M * r, (size_t)(D * D * H) * 4u); for (int64_t i = 0; i < C; i++) for (int j = 0; j < 3; j++) ring_g[j * C + i] = ((float *)cv->data)[(3 + M) * i + M + j];
        struct ggml_tensor *w = ggml_cont_2d(c, ggml_view_3d(c, z, V, H, M, D * 4, D * H * 4 * r, (r - 1) * D * H * 4), V * H, M); w = ggml_mul(c, w, ggml_silu(c, Z)); w = ggml_mul(c, ggml_reshape_2d(c, ggml_rms_norm(c, ggml_reshape_3d(c, w, V, H, M), eps), V * H, M), no); run(c, w);
        /* by hand, from the same matrices' results */
        float *out = malloc((size_t)(M * V * H) * 4u); gdp_run(&g, M, qkv->data, B->data, A->data, Z->data, ring, st, out); far("DeltaProduct", out, w->data, (size_t)(M * V * H)); far("history of the convolution", ring, ring_g, (size_t)C * 3u);
        { float *half = malloc((size_t)(H * V * D) * 4u); double rest = 0; for (int64_t h = 0; h < H; h++) { memcpy(half + h * V * D, st_g + h * D * D, (size_t)(V * D) * 4u); for (int64_t i = V * D; i < D * D; i++) rest += fabs(st_g[h * D * D + i]); } far("state", st, half, (size_t)(H * V * D)); if (rest != 0) DIE("the padded half of the state is not empty"); free(half); }
        struct ggml_tensor *u = run(c, ggml_mul_mat(c, o, w)); WRITE(mx, wr, u); hc3_write(M, 3, E, s, mx->data, wr->data, u->data);
        struct ggml_tensor *e = run(c, READ(fr, fn)); hc3_read(M, 3, E, s, fr->data, fn->data, eps, y); far("streams after the mixer", y, e->data, n);
        struct ggml_tensor *i = run(c, ggml_mul_mat(c, up, e)), *j = ggml_relu(c, ggml_scale(c, ggml_tanh(c, ggml_scale(c, i, 1.0f / 16.0f)), 16.0f)); j = run(c, ggml_sqr(c, j)); const size_t nf = (size_t)ggml_nelements(i); float *act = malloc(nf * 4u); for (size_t t = 0; t < nf; t++) act[t] = relu2(((float *)i->data)[t]); far("squared ReLU", act, j->data, nf);
        u = run(c, ggml_mul_mat(c, dn, j)); WRITE(fm, fw, u); run(c, sg); hc3_write(M, 3, E, s, fm->data, fw->data, u->data); float *sr = malloc(n * 12u); for (uint32_t t = 0; t < M; t++) for (int64_t h = 0; h < E; h++) for (int l = 0; l < 3; l++) sr[((size_t)t * 3u + l) * E + h] = ((float *)sg->data)[(t * E + h) * 3 + l]; far("streams after the layer", s, sr, n * 3u);
        printf("tokens %u to %u: the same\n", at, at + M - 1u); free(s); free(x); free(y); free(raw); free(out); free(act); free(sr); ggml_free(c); }
    (void)fl; puts("GDP REF PASS"); return 0;
}
