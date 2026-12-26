/* Inputs and exact results for the batched MoE block on consecutive layers of a real file. Each input is a random mix of two real ones (from a reference of the layer tests) with 10% noise.
 * usage: batch_ref FILE.gguf BLOCK LAYERS M REF OUT: u32 {block, layers, M, 0}, then per layer x fp16[M][2048], exact f32[M][2048], experts u32[M][8], weights f32[M][8], margin f32[M] (logit of the 8th minus the 9th) */
#include "ref_body.c"
#define RECF 20484 /* as in sc3_quasar_dev_main.c */
static void dec(const sc3_tensor_t *t, uint64_t e, float *w) { const place p = place_of(t); const uint8_t *q = F[0].map + t->file_offset + e * p.native; for (uint64_t r = 0; r < p.R; r++) ggml_row(t->type_id, q + r * (p.native / p.R), w + r * p.K, (int64_t)p.K); }
static double dotd(const float *a, const double *b, int n) { double s[8] = {0}; for (int i = 0; i < n; i += 8) for (int j = 0; j < 8; j++) s[j] += a[i + j] * b[i + j]; double t = 0; for (int j = 0; j < 8; j++) t += s[j]; return t; }
int main(int ac, char **av) {
    if (ac != 7) return 2; const int b0 = atoi(av[2]), NL = atoi(av[3]), M = atoi(av[4]); S = 12345u; g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2;
    FILE *r = fopen(av[5], "rb"), *f = fopen(av[6], "wb"); uint32_t h[4]; if (!r || !f || fread(h, 4, 4, r) != 4 || (int)h[0] != b0 || (int)h[1] != NL) return 3; const uint32_t NT = h[2]; const uint32_t o[4] = { (uint32_t)b0, (uint32_t)NL, (uint32_t)M, 0 }; fwrite(o, 4, 4, f);
    float *real = malloc(NT * 8192u), *lg = malloc((size_t)M * 1024), *y = malloc((size_t)M * 8192), *w = malloc((size_t)M * 32), *mg = malloc((size_t)M * 4); __fp16 *x = malloc((size_t)M * 4096); double *xd = malloc((size_t)M * 16384); uint32_t *id = malloc((size_t)M * 32);
    for (int l = 0; l < NL; l++) { blk = b0 + l;
        const sc3_tensor_t *ex[3] = { T("ffn_gate_exps"), T("ffn_up_exps"), T("ffn_down_exps") }, *sh[3] = { T("ffn_gate_shexp"), T("ffn_up_shexp"), T("ffn_down_shexp") }, *ro = T("ffn_gate_inp"), *gv = T("ffn_gate_inp_shexp");
        for (uint32_t t = 0; t < NT; t++) { fseeko(r, 16 + ((off_t)t * (2 * NL) + 2 * l + 1) * RECF * 4 + 32768, SEEK_SET); if (fread(real + t * 2048u, 4, 2048, r) != 2048) return 4; }
        for (int t = 0; t < M; t++) { const float *p = real + rnd() % NT * 2048u, *q = real + rnd() % NT * 2048u; const float a = (t < (int)NT) ? 1.f : rnd() / 4294967296.f; if (t < (int)NT) p = real + t * 2048; double e = 0; for (int i = 0; i < 2048; i++) e += p[i] * p[i]; const float n = t < (int)NT ? 0.f : 0.1f * (float)sqrt(e / 2048); for (int i = 0; i < 2048; i++) { x[t * 2048 + i] = (__fp16)(a * p[i] + (1 - a) * q[i] + n * gauss()); xd[t * 2048 + i] = x[t * 2048 + i]; } }
        float *W = malloc(256 * 8192); static float g[2048]; dec(ro, 0, W); ggml_row(gv->type_id, F[0].map + gv->file_offset, g, 2048); memset(y, 0, (size_t)M * 8192); double *yd = calloc((size_t)M * 2048, 8);
        #pragma omp parallel for
        for (int t = 0; t < M; t++) { double lo[256], mx = -1e300, sel = 0; for (int i = 0; i < 256; i++) { lo[i] = dotd(W + i * 2048, xd + t * 2048, 2048); mx = fmax(mx, lo[i]); } double v[9]; int u[9]; for (int k = 0; k < 9; k++) { int b = -1; for (int i = 0; i < 256; i++) { int s = 0; for (int q = 0; q < k; q++) s |= u[q] == i; if (!s && (b < 0 || lo[i] > lo[b])) b = i; } u[k] = b; v[k] = lo[b]; } mg[t] = (float)(v[7] - v[8]); for (int k = 0; k < 8; k++) sel += exp(v[k] - mx); for (int k = 0; k < 8; k++) { id[t * 8 + k] = (uint32_t)u[k]; w[t * 8 + k] = (float)(exp(v[k] - mx) / sel); } }
        free(W);
        #pragma omp parallel
        { float *G = malloc(512 * 8192), *U = malloc(512 * 8192), *D = malloc(2048 * 2048), *DT = malloc(2048 * 2048);
          #pragma omp for schedule(dynamic)
          for (int e = 0; e < 257 * 8; e++) { const int en = e / 8, part = e % 8; if (en < 256 && part) continue; const sc3_tensor_t **q = en < 256 ? ex : sh; int any = en == 256; if (!any) for (int i = 0; i < M * 8; i++) if (id[i] == (uint32_t)en) { any = 1; break; } if (!any) continue; const uint64_t E = en < 256 ? (uint64_t)en : 0; dec(q[0], E, G); dec(q[1], E, U); dec(q[2], E, D); for (int i = 0; i < 2048; i++) for (int j = 0; j < 512; j++) DT[j * 2048 + i] = D[i * 512 + j];
            for (int t = en < 256 ? 0 : M * part / 8; t < (en < 256 ? M : M * (part + 1) / 8); t++) { double wt = 0; if (en == 256) wt = sig(dotd(g, xd + t * 2048, 2048)); else for (int k = 0; k < 8; k++) if (id[t * 8 + k] == (uint32_t)en) wt = w[t * 8 + k]; if (wt == 0) continue; double acc[2048] = {0}; for (int j = 0; j < 512; j++) { const double a = dotd(G + j * 2048, xd + t * 2048, 2048), b = dotd(U + j * 2048, xd + t * 2048, 2048), c = a * sig(a) * b; const float *d = DT + j * 2048; for (int i = 0; i < 2048; i++) acc[i] += c * d[i]; }
                for (int i = 0; i < 2048; i++) { const double z = wt * acc[i]; 
                    #pragma omp atomic
                    yd[t * 2048 + i] += z; } } }
          free(G); free(U); free(D); free(DT); }
        for (size_t i = 0; i < (size_t)M * 2048; i++) y[i] = (float)yd[i]; free(yd);
        fwrite(x, 4096, M, f); fwrite(y, 8192, M, f); fwrite(id, 32, M, f); fwrite(w, 32, M, f); fwrite(mg, 4, M, f); uint32_t c[256] = {0}, n = 0, mx = 0; for (int i = 0; i < M * 8; i++) c[id[i]]++; for (int i = 0; i < 256; i++) { n += c[i] > 0; if (c[i] > mx) mx = c[i]; } printf("blk %d: %u experts used, the most popular by %u of %d tokens\n", blk, n, mx, M); }
    return fclose(f) != 0; }
