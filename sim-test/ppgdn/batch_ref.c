/* Inputs and exact results for GDN layers in batches, on consecutive layers of a real file, from empty history and state. Each input is a random mix of two real ones (from a reference of the layer tests) with 10% noise.
 * usage: batch_ref FILE.gguf BLOCK LAYERS M REF OUT: u32 {block, layers, M, N1 = min(M, 128)}, then per GDN layer x fp16[M][2048], exact f32[M][2048], and after N1 and after M tokens: history f32[3][8192], state f32[32][128][128] */
#include "ref_body.c"
#define RECF 20484 /* as in sc3_quasar_dev_main.c */
static const sc3_tensor_t *TF(const char *n) { char b[96]; snprintf(b, 96, "blk.%d.%s", blk, n); for (uint64_t i = 0; i < F[0].g.n_tensors; i++) if (!strcmp(F[0].g.tensors[i].name, b)) return F[0].g.tensors + i; return NULL; }
static const float *V(const char *n) { const sc3_tensor_t *t = TF(n); if (!t || t->type_id) { printf("missing %s\n", n); exit(5); } return (const float *)(F[0].map + t->file_offset); }
/* Y[M][R] = X[M][K] W', all in double */
static void mulm(const char *n, uint32_t K, uint32_t R, const double *X, int M, double *Y) {
    const sc3_tensor_t *t = T(n); if (!t || t->dims[0] != K || t->dims[1] != R) { printf("missing %s\n", n); exit(5); } const place p = place_of(t);
    #pragma omp parallel for schedule(dynamic, 16)
    for (uint32_t r = 0; r < R; r++) { float w[8192]; ggml_row(t->type_id, F[0].map + t->file_offset + (size_t)r * (p.native / R), w, K); for (int m = 0; m < M; m++) { const double *x = X + (size_t)m * K; double s[8] = {0}, z = 0; for (uint32_t i = 0; i < K; i += 8) for (int j = 0; j < 8; j++) s[j] += w[i + j] * x[i + j]; for (int j = 0; j < 8; j++) z += s[j]; Y[(size_t)m * R + r] = z; } } }
int main(int ac, char **av) {
    if (ac != 7) return 2; const int b0 = atoi(av[2]), NL = atoi(av[3]), M = atoi(av[4]), N1 = M < 128 ? M : 128; S = 12345u; g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2;
    FILE *r = fopen(av[5], "rb"), *f = fopen(av[6], "wb"); uint32_t h[4]; if (!r || !f || fread(h, 4, 4, r) != 4 || (int)h[0] != b0 || (int)h[1] != NL) return 3; const uint32_t NT = h[2]; const uint32_t o[4] = { (uint32_t)b0, (uint32_t)NL, (uint32_t)M, (uint32_t)N1 }; fwrite(o, 4, 4, f);
    const size_t m_ = (size_t)M; float *real = malloc(NT * 8192u), *y = malloc(m_ * 8192); __fp16 *x = malloc(m_ * 4096); double *xd = malloc(m_ * 16384), *q = malloc(m_ * 98304), *ba = malloc(m_ * 512), *g = malloc(m_ * 32768), *yd = malloc(m_ * 16384), *hist = malloc((m_ + 3) * 65536), *St = malloc(32 * 16384 * 8); float *s1 = malloc(2097152), *s2 = malloc(2097152), *hf_ = malloc(98304);
    for (int l = 0; l < NL; l++) { blk = b0 + l; if (!TF("attn_qkv_gate.weight")) continue;
        for (uint32_t t = 0; t < NT; t++) { fseeko(r, 16 + ((off_t)t * (2 * NL) + 2 * l) * RECF * 4 + 32768, SEEK_SET); if (fread(real + t * 2048u, 4, 2048, r) != 2048) return 4; }
        for (int t = 0; t < M; t++) { const float *p = real + rnd() % NT * 2048u, *p2 = real + rnd() % NT * 2048u; const float a = rnd() / 4294967296.f; double e = 0; for (int i = 0; i < 2048; i++) e += p[i] * p[i]; const float n = 0.1f * (float)sqrt(e / 2048); for (int i = 0; i < 2048; i++) xd[(size_t)t * 2048 + i] = x[(size_t)t * 2048 + i] = (__fp16)(a * p[i] + (1 - a) * p2[i] + n * gauss()); }
        mulm("attn_qkv_gate", 2048, 12288, xd, M, q); mulm("ssm_beta_alpha", 2048, 64, xd, M, ba);
        const float *cv = V("ssm_conv1d.weight"), *dt = V("ssm_dt.bias"), *a = V("ssm_a"), *nr = V("ssm_norm.weight");
        memset(hist, 0, 3 * 65536); for (int t = 0; t < M; t++) memcpy(hist + (size_t)(t + 3) * 8192, q + (size_t)t * 12288, 65536);
        #pragma omp parallel for schedule(dynamic)
        for (int u = 0; u < 32; u++) { double *st = St + u * 16384; memset(st, 0, 131072);
            for (int t = 0; t < M; t++) { double c[3][128]; const int at[3] = { u % 16 * 128, 2048 + u % 16 * 128, 4096 + u * 128 };
                for (int w = 0; w < 3; w++) { double n = 0; for (int i = 0; i < 128; i++) { double v = 0; for (int k = 0; k < 4; k++) v += hist[(size_t)(t + k) * 8192 + at[w] + i] * cv[(at[w] + i) * 4 + k]; c[w][i] = v * sig(v); n += c[w][i] * c[w][i]; } if (w < 2) { n = 1 / sqrt(n + 1e-6); for (int i = 0; i < 128; i++) c[w][i] *= n; } }
                const double z = ba[t * 64 + 32 + u] + dt[u], dec = exp((z > 20 ? z : log1p(exp(z))) * a[u]), be = sig(ba[t * 64 + u]); double out[128], s = 0;
                for (int j = 0; j < 128; j++) { double *w = st + j * 128, dk = 0, dq = 0; for (int i = 0; i < 128; i++) { w[i] *= dec; dk += w[i] * c[1][i]; } const double de = (c[2][j] - dk) * be; for (int i = 0; i < 128; i++) { w[i] += de * c[1][i]; dq += w[i] * c[0][i]; } out[j] = dq / sqrt(128.0); s += out[j] * out[j]; }
                s = 1 / sqrt(s / 128 + 1e-6); for (int i = 0; i < 128; i++) g[(size_t)t * 4096 + u * 128 + i] = out[i] * s * nr[i] * sig(q[(size_t)t * 12288 + 8192 + u * 128 + i]);
                if (t == N1 - 1) for (int i = 0; i < 16384; i++) s1[u * 16384 + i] = (float)st[i]; }
            for (int i = 0; i < 16384; i++) s2[u * 16384 + i] = (float)st[i]; }
        mulm("ssm_out", 4096, 2048, g, M, yd); for (size_t i = 0; i < m_ * 2048; i++) y[i] = (float)yd[i];
        fwrite(x, 4096, m_, f); fwrite(y, 8192, m_, f); for (int k = 0; k < 2; k++) { for (int i = 0; i < 3 * 8192; i++) hf_[i] = (float)hist[(size_t)(k ? M : N1) * 8192 + i]; fwrite(hf_, 1, 98304, f); fwrite(k ? s2 : s1, 1, 2097152, f); }
        printf("blk %d: %d tokens\n", blk, M); }
    return fclose(f) != 0; }
