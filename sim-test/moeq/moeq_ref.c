/* One MoE layer of a real mixed-format GGUF: weights of the 8 routed experts packed by the loader, and the block computed in
 * double from ggml's decoded weights, with inputs rounded as the kernels round them (ref) and not rounded at all (exact).
 * usage: moeq_ref FILE.gguf BLOCK SEED OUT [compact|757] */
#define main loader_main
#define place_of place_of0
#include "sc3_quasar_main.c"
#undef place_of
#undef main
static int g757; /* store IQ2_S as 757, which no pair uses yet */
static place place_of(const sc3_tensor_t *t) { place p = place_of0(t); if (g757 && p.layout == 745) { p.layout = 757; p.bytes = p.bytes / 424 * 376; } return p; }
static uint32_t S; static uint32_t rnd(void) { S ^= S << 13; S ^= S >> 17; S ^= S << 5; return S; }
static float gauss(void) { double a = 0; for (int i = 0; i < 12; i++) a += rnd() / 4294967296.0; return (float)(a - 6); }
static double sig(double x) { return 1 / (1 + exp(-x)); }
static shard F[1]; static int blk;
static const sc3_tensor_t *T(const char *n) { char b[96]; snprintf(b, 96, "blk.%d.%s.weight", blk, n); for (uint64_t i = 0; i < F[0].g.n_tensors; i++) if (!strcmp(F[0].g.tensors[i].name, b)) return F[0].g.tensors + i; printf("missing %s\n", b); exit(1); }
static void mul(const sc3_tensor_t *t, uint64_t e, int mode, const double *x, double *y) { /* mode 0: no input rounding */
    const place p = place_of(t); const uint8_t *q = F[0].map + t->file_offset + e * p.native; float w[2048]; double xq[2048]; const uint64_t g = 32; /* the rounding of SC3_ALL_FORMATS */
    for (uint64_t i = 0; i < p.K; i += g) { double a = 0; for (uint64_t j = 0; j < g; j++) a = fmax(a, fabs(x[i+j])); for (uint64_t j = 0; j < g; j++) xq[i+j] = !mode ? x[i+j] : a < 1e-30 ? 0 : round(x[i+j] / a * 127) * a / 127; }
    for (uint64_t r = 0; r < p.R; r++) { ggml_row(t->type_id, q + r * (p.native / p.R), w, (int64_t)p.K); double s = 0; for (uint64_t i = 0; i < p.K; i++) s += w[i] * xq[i]; y[r] = s; } }
static void ffn(const sc3_tensor_t **t, uint64_t e, int round_in, const double *x, double *dn) { double g[512], u[512], h[512]; const place a = place_of(t[0]), b = place_of(t[1]), c = place_of(t[2]);
    mul(t[0], e, round_in ? a.layout : 0, x, g); mul(t[1], e, round_in ? b.layout : 0, x, u); for (int i = 0; i < 512; i++) h[i] = (float)(g[i] * sig(g[i]) * u[i]); mul(t[2], e, round_in ? c.layout : 0, h, dn); }
int main(int ac, char **av) {
    blk = atoi(av[2]); S = (uint32_t)atoi(av[3]) * 2654435761u | 1u; g_compact = ac > 5 && !strcmp(av[5], "compact"); g757 = ac > 5 && !strcmp(av[5], "757"); g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2;
    const sc3_tensor_t *ro = T("ffn_gate_inp"), *gv = T("ffn_gate_inp_shexp"), *ex[3] = { T("ffn_gate_exps"), T("ffn_up_exps"), T("ffn_down_exps") }, *sh[3] = { T("ffn_gate_shexp"), T("ffn_up_shexp"), T("ffn_down_shexp") };
    float x[2048]; double xd[2048], lg[256], pr[256], sum = 0, mx = -1e300, ref[2048] = {0}, exact[2048] = {0}, dn[2048]; for (int i = 0; i < 2048; i++) xd[i] = x[i] = gauss() * 0.4f;
    mul(ro, 0, 0, xd, lg); for (int i = 0; i < 256; i++) mx = fmax(mx, lg[i]); for (int i = 0; i < 256; i++) sum += pr[i] = exp(lg[i] - mx); uint32_t id[8]; double w[8], sel = 0;
    for (int k = 0; k < 8; k++) { int b = -1; for (int i = 0; i < 256; i++) { int u = 0; for (int q = 0; q < k; q++) u |= id[q] == (uint32_t)i; if (!u && (b < 0 || pr[i] > pr[b])) b = i; } id[k] = (uint32_t)b; w[k] = pr[b] / sum; sel += w[k]; }
    float g[2048]; if (gv->nbytes != 8192 && gv->nbytes != 4096) { printf("gate vector %llu bytes type %u\n", (unsigned long long)gv->nbytes, gv->type_id); return 1; } ggml_row(gv->type_id, F[0].map + gv->file_offset, g, 2048); double dot = 0; for (int i = 0; i < 2048; i++) dot += (double)g[i] * x[i];
    for (int k = 0; k < 9; k++) for (int r = 0; r < 2; r++) { double *o = r ? ref : exact; ffn(k < 8 ? ex : sh, k < 8 ? id[k] : 0, r, xd, dn); for (int i = 0; i < 2048; i++) o[i] += dn[i] * (k < 8 ? w[k] / sel : sig(dot)); }
    FILE *f = fopen(av[4], "wb"); const sc3_tensor_t *all[7] = { ro, ex[0], ex[1], ex[2], sh[0], sh[1], sh[2] }; uint32_t h[32] = {0}; for (int k = 0; k < 7; k++) { place p = place_of(all[k]); h[k] = (uint32_t)p.layout; h[8+k] = (uint32_t)p.bytes; } memcpy(h + 16, id, 32);
    fwrite(h, 4, 32, f); fwrite(x, 4, 2048, f); fwrite(g, 4, 2048, f); fwrite(ref, 8, 2048, f); fwrite(exact, 8, 2048, f);
    for (int k = 0; k < 7; k++) { place p = place_of(all[k]); uint8_t *b = malloc(p.bytes); for (int e = 0; e < (k >= 1 && k <= 3 ? 8 : 1); e++) { if (pack_slice(&p, F[0].map + all[k]->file_offset + (k >= 1 && k <= 3 ? id[e] : 0) * p.native, b)) return 3; while (ftell(f) % 128) fputc(0, f); fwrite(b, 1, p.bytes, f); } free(b); }
    fclose(f); double n = 0, d = 0; for (int i = 0; i < 2048; i++) { n += (ref[i]-exact[i])*(ref[i]-exact[i]); d += exact[i]*exact[i]; }
    printf("modes"); for (int k = 0; k < 7; k++) printf(" %u", h[k]); printf(" input rounding costs %.1e\n", sqrt(n / d)); return 0; }
