/* A few tokens for one MoE layer of a real mixed-format GGUF: inputs, both choices of experts (from exact math), and every distinct expert packed by the loader.
 * usage: few_ref FILE.gguf BLOCK SEED MIX OUT TOKENS: every further input is MIX * the first + (1 - MIX) * noise */
/* run.sh makes ref_body.c from moeq_ref.c with its main renamed */
#include "ref_body.c"
static void choose(const sc3_tensor_t *ro, const float *x, uint32_t *id) { double xd[2048], lg[256]; for (int i = 0; i < 2048; i++) xd[i] = x[i]; mul(ro, 0, 0, xd, lg);
    for (int k = 0; k < 8; k++) { int b = -1; for (int i = 0; i < 256; i++) { int u = 0; for (int q = 0; q < k; q++) u |= id[q] == (uint32_t)i; if (!u && (b < 0 || lg[i] > lg[b])) b = i; } id[k] = (uint32_t)b; } }
int main(int ac, char **av) {
    if (ac < 6) return 2; blk = atoi(av[2]); S = (uint32_t)atoi(av[3]) * 2654435761u | 1u; const float mix = (float)atof(av[4]); const int M = ac > 6 ? atoi(av[6]) : 6; if (M < 1 || M > 8) return 2; g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2;
    const sc3_tensor_t *all[7] = { T("ffn_gate_inp"), T("ffn_gate_exps"), T("ffn_up_exps"), T("ffn_down_exps"), T("ffn_gate_shexp"), T("ffn_up_shexp"), T("ffn_down_shexp") }, *gv = T("ffn_gate_inp_shexp");
    static float x[8][2048], g[2048]; for (int i = 0; i < 2048; i++) x[0][i] = gauss() * 0.4f; for (int t = 1; t < M; t++) for (int i = 0; i < 2048; i++) x[t][i] = mix * x[0][i] + (1 - mix) * gauss() * 0.4f; if (atoi(av[3]) & 1) for (int t = 1; t < M; t++) for (int i = 0; i < 2048; i++) x[t][i] *= t % 3 == 1 ? 5.0f : t % 3 == 2 ? 0.3f : 1.0f; /* odd seeds: sizes that differ, and with them the tokens' factors */ ggml_row(gv->type_id, F[0].map + gv->file_offset, g, 2048);
    uint32_t h[128] = {0}, id[8][8], u[64], n = 0; for (int t = 0; t < M; t++) { choose(all[0], x[t], id[t]); for (int k = 0; k < 8; k++) { uint32_t i = 0; while (i < n && u[i] != id[t][k]) i++; if (i == n) u[n++] = id[t][k]; } }
    for (int k = 0; k < 7; k++) { place p = place_of(all[k]); h[k] = (uint32_t)p.layout; h[8+k] = (uint32_t)p.bytes; } h[7] = n; h[16] = (uint32_t)M; memcpy(h + 32, u, 4 * n);
    FILE *f = fopen(av[5], "wb"); fwrite(h, 4, 128, f); fwrite(x, 4, 16384, f); fwrite(g, 4, 2048, f);
    for (int k = 0; k < 7; k++) { place p = place_of(all[k]); uint8_t *b = malloc(p.bytes); const int ex = k >= 1 && k <= 3; for (uint32_t e = 0; e < (ex ? n : 1); e++) { if (pack_slice(&p, F[0].map + all[k]->file_offset + (ex ? u[e] : 0) * p.native, b)) return 3; while (ftell(f) % 128) fputc(0, f); fwrite(b, 1, p.bytes, f); } free(b); }
    /* the exact results, in double from ggml's weights and inputs that are not rounded; the choice and its weights from the exact logits */
    while (ftell(f) % 128) fputc(0, f); const sc3_tensor_t *ex[3] = { all[1], all[2], all[3] }, *sh[3] = { all[4], all[5], all[6] };
    #pragma omp parallel for ordered
    for (int t = 0; t < M; t++) { double xd[2048], lg[256], o[2048] = {0}, dn[2048], mx = -1e300, sum = 0, dot = 0; for (int i = 0; i < 2048; i++) { xd[i] = (float)(__fp16)x[t][i]; dot += xd[i] * g[i]; } mul(all[0], 0, 0, xd, lg); for (int k = 0; k < 8; k++) mx = fmax(mx, lg[id[t][k]]); for (int k = 0; k < 8; k++) sum += exp(lg[id[t][k]] - mx);
        for (int k = 0; k < 9; k++) { ffn(k < 8 ? ex : sh, k < 8 ? id[t][k] : 0, 0, xd, dn); const double w = k < 8 ? exp(lg[id[t][k]] - mx) / sum : sig(dot); for (int i = 0; i < 2048; i++) o[i] += w * dn[i]; }
        float of[2048]; for (int i = 0; i < 2048; i++) of[i] = (float)o[i];
        #pragma omp ordered
        fwrite(of, 4, 2048, f); }
    fclose(f); printf("modes"); for (int k = 0; k < 7; k++) printf(" %u", h[k]); printf(" distinct experts %u", n); return 0; }
