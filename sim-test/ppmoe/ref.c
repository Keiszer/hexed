/* M tokens for one MoE layer of a real mixed-format GGUF: inputs, choices, weights and results in double from ggml's decoded weights, and every distinct expert packed by the loader.
 * usage: ref FILE.gguf BLOCK SEED MIX M OUT: inputs are MIX * one common vector + (1 - MIX) * noise. run.sh makes ref_body.c from moeq_ref.c with its main renamed */
#include "ref_body.c"
int main(int ac, char **av) {
    if (ac != 7) return 2; if (getenv("REF_DSP")) { g_dsp = atoi(getenv("REF_DSP")); g_compact = 1; } blk = atoi(av[2]); S = (uint32_t)atoi(av[3]) * 2654435761u | 1u; const float mix = (float)atof(av[4]); const int M = atoi(av[5]); g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2;
    const sc3_tensor_t *all[7] = { T("ffn_gate_inp"), T("ffn_gate_exps"), T("ffn_up_exps"), T("ffn_down_exps"), T("ffn_gate_shexp"), T("ffn_up_shexp"), T("ffn_down_shexp") }, *gv = T("ffn_gate_inp_shexp");
    static float g[2048], cm[2048]; float *x = malloc((size_t)M * 8192), *y = malloc((size_t)M * 8192), *w = malloc((size_t)M * 32); uint32_t *id = malloc((size_t)M * 32), h[320] = {0}, n = 0; ggml_row(gv->type_id, F[0].map + gv->file_offset, g, 2048);
    for (int i = 0; i < 2048; i++) cm[i] = gauss() * 0.4f; for (int t = 0; t < M; t++) for (int i = 0; i < 2048; i++) x[t * 2048 + i] = (float)(__fp16)(mix * cm[i] + (1 - mix) * gauss() * 0.4f);
    #pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < M; t++) { double xd[2048], lg[256], dn[2048], o[2048] = {0}, mx = -1e300, sum = 0, sel = 0, dot = 0; for (int i = 0; i < 2048; i++) { xd[i] = x[t * 2048 + i]; dot += xd[i] * g[i]; }
        mul(all[0], 0, 0, xd, lg); for (int i = 0; i < 256; i++) mx = fmax(mx, lg[i]); for (int i = 0; i < 256; i++) sum += lg[i] = exp(lg[i] - mx);
        for (int k = 0; k < 8; k++) { int b = -1; for (int i = 0; i < 256; i++) { int u = 0; for (int q = 0; q < k; q++) u |= id[t * 8 + q] == (uint32_t)i; if (!u && (b < 0 || lg[i] > lg[b])) b = i; } id[t * 8 + k] = (uint32_t)b; sel += lg[b]; }
        for (int k = 0; k < 9; k++) { ffn(all + (k < 8 ? 1 : 4), k < 8 ? id[t * 8 + k] : 0, 0, xd, dn); const double f = k < 8 ? lg[id[t * 8 + k]] / sel : sig(dot); if (k < 8) w[t * 8 + k] = (float)f; for (int i = 0; i < 2048; i++) o[i] += dn[i] * f; }
        for (int i = 0; i < 2048; i++) y[t * 2048 + i] = (float)o[i]; }
    uint32_t *e = h + 32; for (int i = 0; i < M * 8; i++) { uint32_t k = 0; while (k < n && e[k] != id[i]) k++; if (k == n) e[n++] = id[i]; }
    for (int k = 0; k < 7; k++) { place p = place_of(all[k]); h[k] = (uint32_t)p.layout; h[8 + k] = (uint32_t)p.bytes; } h[7] = n; h[15] = (uint32_t)M;
    FILE *f = fopen(av[6], "wb"); fwrite(h, 4, 320, f); fwrite(g, 4, 2048, f); fwrite(x, 8192, M, f); fwrite(y, 8192, M, f); fwrite(id, 32, M, f); fwrite(w, 32, M, f);
    for (int k = 0; k < 7; k++) { place p = place_of(all[k]); uint8_t *b = malloc(p.bytes); const int ex = k >= 1 && k <= 3; for (uint32_t i = 0; i < (ex ? n : 1); i++) { if (pack_slice(&p, F[0].map + all[k]->file_offset + (ex ? e[i] : 0) * p.native, b)) return 3; while (ftell(f) % 128) fputc(0, f); fwrite(b, 1, p.bytes, f); } free(b); }
    fclose(f); printf("modes"); for (int k = 0; k < 7; k++) printf(" %u", h[k]); printf(", %d tokens, %u experts", M, n); return 0; }
