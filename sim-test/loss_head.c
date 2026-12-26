/* Output layer in double, from the residual that ends a quasar_ref file: the final mix, then every token's score.
 * The multiply's input is rounded as the kernel rounds it (8 bits per 256). usage: loss_head FILE.gguf REF OUT IDS (score file for score_cmp; RND as in loss_ref)
 * OUT: u32 {'HEAD', tokens, vocab, 0}, then per token f32 x[2048], f32 score[vocab]. */
#define main loader_main
#include "sc3_quasar_main.c"
#undef main
enum { REC = 8192 + 2048 + 4 + 2048 + 8192, V = 248320, TM = 300 };
static double sig(double x) { return 1 / (1 + exp(-x)); }
static shard F[1];
static const sc3_tensor_t *T(const char *n) { for (uint64_t i = 0; i < F[0].g.n_tensors; i++) if (!strcmp(F[0].g.tensors[i].name, n)) return F[0].g.tensors + i; printf("missing %s\n", n); exit(1); }
static void row(const sc3_tensor_t *t, uint64_t r, float *w) { ggml_row(t->type_id, F[0].map + t->file_offset + r * (t->nbytes / t->dims[1]), w, (int64_t)t->dims[0]); }
int main(int ac, char **av) {
    const int G = getenv("RND") ? atoi(getenv("RND")) : 256; if (ac != 5 || open_shards(1, av + 1, F, 0)) return 2;
    uint32_t h[4]; FILE *f = fopen(av[2], "rb"); if (!f || fread(h, 4, 4, f) != 4 || h[2] > TM) return 2;
    const uint32_t nt = h[2]; static float res[TM][8192]; static double x[TM][2048], xq[TM][2048]; float *y = malloc((size_t)nt * V * 4); double *exact = malloc((size_t)nt * V * 8);
    for (uint32_t t = 0; t < nt; t++) { if (fseek(f, 16 + 4l * REC * ((long)(t + 1) * 2 * h[1]) - 32768, SEEK_SET) || fread(res[t], 4, 8192, f) != 8192) return 2; }
    const sc3_tensor_t *tn = T("output_hc_norm.weight"), *td = T("output_hc_down.weight"), *tu = T("output_hc_up.weight"), *to = T("output.weight");
    if (tn->type_id || td->dims[1] != 256 || tu->dims[1] != 8192 || to->dims[1] != V || to->dims[0] != 2048) return 3;
    const float *g = (const float *)(F[0].map + tn->file_offset);
    for (uint32_t t = 0; t < nt; t++) { static double xn[8192]; double lo[256]; float w[8192], xf[2048]; memset(x[t], 0, sizeof x[t]);
        for (int s = 0; s < 4; s++) { double q = 0; for (int i = 0; i < 2048; i++) q += (double)res[t][s*2048+i] * res[t][s*2048+i]; q = 1 / sqrt(q / 2048 + (double)1e-6f); for (int i = 0; i < 2048; i++) xn[s*2048+i] = res[t][s*2048+i] * q * g[s*2048+i]; }
        for (int r = 0; r < 256; r++) { double s = 0; row(td, (uint64_t)r, w); for (int i = 0; i < 8192; i++) s += w[i] * xn[i]; s /= 4; lo[r] = s * sig(s); }
        for (int r = 0; r < 8192; r++) { double s = 0; row(tu, (uint64_t)r, w); for (int i = 0; i < 256; i++) s += w[i] * lo[i]; x[t][r % 2048] += xn[r] * sig(s) / 4; }
        for (int i = 0; i < 2048; i++) xf[i] = (float)x[t][i];
        if (!G) for (int i = 0; i < 2048; i++) xq[t][i] = x[t][i]; else for (int i = 0; i < 2048; i += G) { double a = 0; for (int j = 0; j < G; j++) a = fmax(a, fabs(xf[i+j])); for (int j = 0; j < G; j++) xq[t][i+j] = a < 1e-30 ? 0 : round(xf[i+j] / a * 127) * a / 127; } }
    #pragma omp parallel for num_threads(4) schedule(static)
    for (uint64_t r = 0; r < V; r++) { float w[2048]; row(to, r, w); for (uint32_t t = 0; t < nt; t++) { double a = 0, b = 0; for (int i = 0; i < 2048; i++) { a += w[i] * xq[t][i]; b += w[i] * x[t][i]; } y[(size_t)t * V + r] = (float)a; exact[(size_t)t * V + r] = b; } }
    f = fopen(av[3], "wb"); if (!f) return 2; const uint32_t o[4] = { 0x52435351u, nt, V, 0 }; fwrite(o, 4, 4, f); { char *q = av[4]; for (uint32_t t = 0; t < nt; t++) { const uint32_t id = (uint32_t)strtoul(q, &q, 10); fwrite(&id, 4, 1, f); q++; } }
    for (uint32_t t = 0; t < nt; t++) { float xf[2048]; for (int i = 0; i < 2048; i++) xf[i] = (float)x[t][i]; fwrite(y + (size_t)t * V, 4, V, f);
        uint32_t a = 0, b = 0; double d = 0, s = 0, z = -1e300; for (uint32_t r = 0; r < V; r++) { const float p = y[(size_t)t*V+r]; const double e = exact[(size_t)t*V+r]; if (p > y[(size_t)t*V+a]) a = r; if (e > exact[(size_t)t*V+b]) b = r; d += (p-e)*(p-e); s += e*e; }
        for (uint32_t r = 0; r < V; r++) if (r != a && y[(size_t)t*V+r] > z) z = y[(size_t)t*V+r];
        printf("token %u top %u score %.4f lead %.4f | without 8-bit input rounding: top %u, scores differ %.1e\n", t, a, y[(size_t)t*V+a], y[(size_t)t*V+a] - z, b, sqrt(d / s)); }
    return fclose(f); }
