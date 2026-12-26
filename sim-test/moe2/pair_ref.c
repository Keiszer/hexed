/* Two tokens for one MoE layer of a real mixed-format GGUF: inputs, both choices of experts (from exact math), and every distinct expert packed by the loader.
 * usage: pair_ref FILE.gguf BLOCK SEED MIX OUT [compact]: token 1's input is MIX * token 0's + (1 - MIX) * noise; 1 = the same input twice */
/* run.sh makes ref_body.c from moeq_ref.c with its main renamed */
#include "ref_body.c"
static void choose(const sc3_tensor_t *ro, const float *x, uint32_t *id) { double xd[2048], lg[256]; for (int i = 0; i < 2048; i++) xd[i] = x[i]; mul(ro, 0, 0, xd, lg);
    for (int k = 0; k < 8; k++) { int b = -1; for (int i = 0; i < 256; i++) { int u = 0; for (int q = 0; q < k; q++) u |= id[q] == (uint32_t)i; if (!u && (b < 0 || lg[i] > lg[b])) b = i; } id[k] = (uint32_t)b; } }
int main(int ac, char **av) {
    if (ac < 6) return 2; blk = atoi(av[2]); S = (uint32_t)atoi(av[3]) * 2654435761u | 1u; const float mix = (float)atof(av[4]); g_compact = ac > 6 && !strcmp(av[6], "compact"); g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2;
    const sc3_tensor_t *all[7] = { T("ffn_gate_inp"), T("ffn_gate_exps"), T("ffn_up_exps"), T("ffn_down_exps"), T("ffn_gate_shexp"), T("ffn_up_shexp"), T("ffn_down_shexp") }, *gv = T("ffn_gate_inp_shexp");
    static float x[2][2048], g[2048]; for (int i = 0; i < 2048; i++) x[0][i] = gauss() * 0.4f; for (int i = 0; i < 2048; i++) x[1][i] = mix * x[0][i] + (1 - mix) * gauss() * 0.4f; ggml_row(gv->type_id, F[0].map + gv->file_offset, g, 2048);
    uint32_t h[64] = {0}, id[2][8], u[16], n = 0; for (int t = 0; t < 2; t++) { choose(all[0], x[t], id[t]); for (int k = 0; k < 8; k++) { uint32_t i = 0; while (i < n && u[i] != id[t][k]) i++; if (i == n) u[n++] = id[t][k]; } }
    for (int k = 0; k < 7; k++) { place p = place_of(all[k]); h[k] = (uint32_t)p.layout; h[8+k] = (uint32_t)p.bytes; } h[7] = n; memcpy(h + 16, u, 64); memcpy(h + 32, id, 64);
    FILE *f = fopen(av[5], "wb"); fwrite(h, 4, 64, f); fwrite(x, 4, 4096, f); fwrite(g, 4, 2048, f);
    for (int k = 0; k < 7; k++) { place p = place_of(all[k]); uint8_t *b = malloc(p.bytes); const int ex = k >= 1 && k <= 3; for (uint32_t e = 0; e < (ex ? n : 1); e++) { if (pack_slice(&p, F[0].map + all[k]->file_offset + (ex ? u[e] : 0) * p.native, b)) return 3; while (ftell(f) % 128) fputc(0, f); fwrite(b, 1, p.bytes, f); } free(b); }
    fclose(f); printf("modes"); for (int k = 0; k < 7; k++) printf(" %u", h[k]); printf(" distinct experts %u", n); return 0; }
