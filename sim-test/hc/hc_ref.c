/* hc_ref SHARD1 SHARD6 OUT_DIR: real blk.0 (attn, ffn) and output-head hyper-connections.
 * Writes site<k>.bin (weights) and case<k>_<n>.bin (inputs, fp64 results,
 * llama.cpp-CPU results) and prints how far each approximation is from fp64. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "sc3_hc_pack.h"
#include "sc3_repack.h"
#include "up8_pack.h" /* mode 753, from the loader */
#define N 2048
#define HC 4
#define W 8192
static struct ggml_context *mcs[2]; static struct gguf_context *gfs[2]; static FILE *fs[2];
static struct ggml_tensor *T(const char *n) {
    int k = ggml_get_tensor(mcs[0], n) ? 0 : 1; struct ggml_tensor *t = ggml_get_tensor(mcs[k], n); if (!t) { printf("missing %s\n", n); exit(1); }
    struct gguf_context *gf = gfs[k]; FILE *f = fs[k];
    size_t off = gguf_get_data_offset(gf) + gguf_get_tensor_offset(gf, gguf_find_tensor(gf, n));
    t->data = aligned_alloc(4096, (ggml_nbytes(t) + 4095) & ~4095ull);
    if (fseeko(f, (off_t)off, SEEK_SET) || fread(t->data, 1, ggml_nbytes(t), f) != ggml_nbytes(t)) exit(1);
    return t;
}
static double sig(double x) { return 1 / (1 + exp(-x)); }
static double rel(const float *a, const float *r, int n) { double d = 0, s = 0; for (int i = 0; i < n; i++) { d += ((double)a[i] - r[i]) * ((double)a[i] - r[i]); s += (double)r[i] * r[i]; } return sqrt(d / (s + 1e-300)); }
static uint32_t rs; static float rn(void) { rs = rs * 1664525u + 1013904223u; double a = ((rs >> 8) + .5) / 16777216.; rs = rs * 1664525u + 1013904223u; return (float)(sqrt(-2 * log(a)) * cos(6.283185307179586 * (rs >> 8) / 16777216.)); }
/* deq: full weight rows as float */
static float *deq(struct ggml_tensor *t) { size_t n = ggml_nelements(t); float *p = malloc(n * 4); ggml_get_type_traits(t->type)->to_float(t->data, p, (int64_t)n); return p; }
static void gemv(const float *w, int R, int K, const double *x, double *y) { for (int r = 0; r < R; r++) { double s = 0; for (int k = 0; k < K; k++) s += (double)w[(size_t)r * K + k] * x[k]; y[r] = s; } }

int main(int c, char **v) {
    if (c != 4) return 2;
    for (int i = 0; i < 2; i++) { gfs[i] = gguf_init_from_file(v[1 + i], (struct gguf_init_params){ .no_alloc = true, .ctx = &mcs[i] }); fs[i] = fopen(v[1 + i], "rb"); if (!gfs[i] || !fs[i]) return 1; }
    const char *nm[3][3] = { { "blk.0.hc_attn_norm.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight" },
                             { "blk.0.hc_ffn_norm.weight", "blk.0.hc_ffn_down_inject.weight", "blk.0.hc_ffn_up.weight" },
                             { "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight" } };
    struct ggml_tensor *emb = T("token_embd.weight"); char p[600];
    for (int k = 0; k < 3; k++) {
        struct ggml_tensor *tn = T(nm[k][0]), *td = T(nm[k][1]), *tu = T(nm[k][2]); const int R = (int)td->ne[1], hasi = R == 260;
        if (td->ne[0] != W || tu->ne[0] != 256 || tu->ne[1] != W || td->type != GGML_TYPE_Q8_0 || (tu->type != GGML_TYPE_Q6_K && tu->type != GGML_TYPE_Q8_0) || tn->type != GGML_TYPE_F32) { printf("shape\n"); return 1; }
        const float *gam = tn->data; float *wd = deq(td), *wu = deq(tu);
        uint64_t eu = 2228224, a, b; const int up8 = tu->type == GGML_TYPE_Q8_0; if (!up8) sc3_blob_bytes_checked(W, 256, 670u, 8, &eu, &a, &b); const uint64_t ed = sc3_hc_down_bytes((uint32_t)R);
        uint8_t *pd = calloc(1, ed), *pu = calloc(1, eu); if (sc3_hc_pack_down(pd, td->data, (uint32_t)R)) return 1; if (up8) up8_pack(pu, tu->data); else sc3_write_blob_670(pu, tu->data, W, 256, 8);
        snprintf(p, sizeof p, "%s/site%d.bin", v[3], k); FILE *o = fopen(p, "wb"); uint32_t h[8] = { (uint32_t)R, (uint32_t)ed, (uint32_t)eu, up8 ? 753u : 0u }; fwrite(h, 1, 32, o); fwrite(gam, 4, W, o); fwrite(pd, 1, ed, o); fwrite(pu, 1, eu, o); fclose(o);
        for (int n = 0; n < 6; n++) {
            float res[W], y[N], lo[256], inj[4] = { 0 }, gate[W], x[N], ro[W]; double xn[W], l[260], z[W], ss;
            float e[N]; rs = 1000u * (uint32_t)k + 17u * (uint32_t)n + 5u;
            ggml_get_type_traits(emb->type)->to_float((char *)emb->data + emb->nb[1] * (size_t)(1000 + 7919 * n), e, N);
            double er = 0; for (int i = 0; i < N; i++) er += e[i] * e[i]; er = sqrt(er / N);
            for (int s = 0; s < HC; s++) for (int i = 0; i < N; i++) { /* 0 embedding copies, 1-2 drifted streams, 3 tiny, 4 huge, 5 massive outliers */
                float r = e[i]; if (n) r += (float)(er * (n == 2 ? 4 : .7) * rn()); if (n == 3) r *= 1e-5f; if (n == 4) r *= 3e4f; if (n == 5 && (i == 7 || i == 1290 + s)) r = (float)(er * 400); res[s * N + i] = r; }
            for (int i = 0; i < N; i++) y[i] = (float)(er * rn()) * (n == 3 ? 1e-5f : n == 4 ? 3e4f : 1.f);
            for (int s = 0; s < HC; s++) { ss = 0; for (int i = 0; i < N; i++) ss += (double)res[s * N + i] * res[s * N + i]; double q = 1 / sqrt(ss / N + (double)1e-6f); for (int i = 0; i < N; i++) xn[s * N + i] = res[s * N + i] * q * gam[s * N + i]; }
            gemv(wd, R, W, xn, l); double dl[256]; for (int i = 0; i < 256; i++) { l[i] /= 4; dl[i] = l[i] * sig(l[i]); lo[i] = (float)dl[i]; }
            for (int s = 0; s < HC && hasi; s++) inj[s] = (float)(2 * sig(l[256 + s] / 4));
            gemv(wu, W, 256, dl, z); for (int i = 0; i < W; i++) gate[i] = (float)z[i];
            for (int i = 0; i < N; i++) { double m = 0; for (int s = 0; s < HC; s++) m += xn[s * N + i] * sig(z[s * N + i]); x[i] = (float)(m / 4); }
            for (int s = 0; s < HC; s++) for (int i = 0; i < N; i++) ro[s * N + i] = (float)(res[s * N + i] + (hasi ? 2 * sig(l[256 + s] / 4) : 0) * y[i]);
            /* the same ops as build_hc_mix, llama.cpp CPU backend */
            struct ggml_context *g = ggml_init((struct ggml_init_params){ .mem_size = 64u << 20 });
            struct ggml_tensor *gr = ggml_new_tensor_2d(g, GGML_TYPE_F32, N, HC), *gn = ggml_new_tensor_2d(g, GGML_TYPE_F32, N, HC); memcpy(gr->data, res, sizeof res); memcpy(gn->data, gam, sizeof res);
            struct ggml_tensor *q = ggml_reshape_1d(g, ggml_mul(g, ggml_rms_norm(g, gr, 1e-6f), gn), W), *li = ggml_scale(g, ggml_mul_mat(g, td, q), .25f), *lt = ggml_silu(g, ggml_view_1d(g, li, 256, 0));
            struct ggml_tensor *gt = ggml_mul_mat(g, tu, lt), *gd = ggml_reshape_2d(g, ggml_mul(g, q, ggml_sigmoid(g, gt)), N, HC), *mx = ggml_cont(g, ggml_view_1d(g, gd, N, 0));
            for (int s = 1; s < HC; s++) mx = ggml_add(g, mx, ggml_view_1d(g, gd, N, (size_t)s * N * 4)); mx = ggml_scale(g, mx, .25f);
            struct ggml_cgraph *cg = ggml_new_graph(g); ggml_build_forward_expand(cg, mx); ggml_graph_compute_with_ctx(g, cg, 4); float *gx = mx->data;
            double dm = 0; for (int i = 0; i < N; i++) dm = fmax(dm, fabs((double)gx[i] - x[i]));
            printf("site%d case%d  llama.cpp vs fp64: lo %.2e gate %.2e x %.2e (max %.1e)  inj_w %.3f %.3f %.3f %.3f |x|rms %.3g\n", k, n, rel(lt->data, lo, 256), rel(gt->data, gate, W), rel(gx, x, N), dm, inj[0], inj[1], inj[2], inj[3], sqrt(({ double q2 = 0; for (int i = 0; i < N; i++) q2 += x[i] * x[i]; q2 / N; })));
            { /* the up multiply with 8-bit inputs, one scale per 256 (engine class 8) or per 32 (class 6); all else exact */
                double ex[2]; for (int m = 0; m < 2; m++) { const int B = m ? 32 : 256; double ql[256], qz[W]; float qx[N];
                    for (int b = 0; b < 256; b += B) { double mx2 = 0; for (int i = 0; i < B; i++) mx2 = fmax(mx2, fabs(dl[b + i])); for (int i = 0; i < B; i++) ql[b + i] = mx2 ? rint(dl[b + i] / mx2 * 127) * mx2 / 127 : 0; }
                    gemv(wu, W, 256, ql, qz); for (int i = 0; i < N; i++) { double t = 0; for (int s = 0; s < HC; s++) t += xn[s * N + i] * sig(qz[s * N + i]); qx[i] = (float)(t / 4); } ex[m] = rel(qx, x, N); }
                double mxg = 0; for (int i = 0; i < W; i++) mxg = fmax(mxg, fabs(z[i]));
                printf("        8-bit up input: one scale %.2e, scale per 32 %.2e   |gate| max %.0f\n", ex[0], ex[1], mxg); }
            snprintf(p, sizeof p, "%s/case%d_%d.bin", v[3], k, n); o = fopen(p, "wb");
            fwrite(res, 4, W, o); fwrite(y, 4, N, o); fwrite(lo, 4, 256, o); fwrite(inj, 4, 4, o); fwrite(gate, 4, W, o); fwrite(x, 4, N, o); fwrite(ro, 4, W, o); fwrite(gx, 4, N, o); fclose(o); ggml_free(g);
        }
    }
    return 0;
}
