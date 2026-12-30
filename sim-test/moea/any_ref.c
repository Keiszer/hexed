/* A made-up MoE layer of any size: random weights quantized by ggml, packed by the loader, and the block in doubles, with
 * inputs rounded as the kernels round them (ref) and not at all (exact).
 * usage: any_ref OUT SEED EXPERTS USED D FF SH VEC TROUTER TGATE TUP TDOWN TSHARED [compact]    (types as in GGUF; VEC 0/1). OWN=n in the environment: rows of the gates and ups from n on are zeros */
#define main loader_main
#include "sc3_quasar_main.c"
#undef main
static uint32_t S; static uint32_t rnd(void) { S ^= S << 13; S ^= S >> 17; S ^= S << 5; return S; }
static float gauss(void) { double a = 0; for (int i = 0; i < 12; i++) a += rnd() / 4294967296.0; return (float)(a - 6); }
static double sig(double x) { return 1 / (1 + exp(-x)); }
#ifdef BARE /* no gate: (relu(16 tanh(up x / 16)))^2 */
#define HID(g, u) (float)((u) > 0 ? 256 * pow(tanh((u) / 16), 2) : 0)
#else
#define HID(g, u) (float)((g) * ACT(g) * (u))
#endif
#ifdef GELU
#define ACT(x) (.5 * (1 + tanh(sqrt(2 / M_PI) * ((x) + .044715 * (x) * (x) * (x)))))
#else
#define ACT(x) sig(x)
#endif
static uint64_t zero_from = ~0ull;
struct mat { sc3_tensor_t t; uint8_t *q; place p; };
static uint64_t row_bytes(uint32_t ty, uint64_t K) { switch (ty) { case 2: case 20: return K/32*18; case 3: return K/32*20; case 6: return K/32*22; case 10: return K/256*84; case 18: return K/256*98; case 16: return K/256*66; case 17: return K/256*74; case 22: return K/256*82; case 0: return K*4; case 1: case 30: return K*2; case 8: return K/32*34; case 11: return K/256*110; case 12: return K/256*144; case 13: return K/256*176; case 14: return K/256*210; case 21: return K/256*110; case 23: return K/256*136; default: printf("type %u\n", ty); exit(1); } }
static struct mat make(const char *name, uint32_t ty, uint64_t R, uint64_t K, float scale) {
    struct mat m; memset(&m, 0, sizeof m); snprintf(m.t.name, sizeof m.t.name, "blk.0.%s.weight", name); m.t.type_id = ty; m.t.ndims = 2; m.t.dims[0] = K; m.t.dims[1] = R; m.t.nbytes = R * row_bytes(ty, K);
    float *w = malloc(R * K * 4); for (uint64_t i = 0; i < R * K; i++) w[i] = gauss() * scale; if (zero_from < R) memset(w + zero_from * K, 0, (R - zero_from) * K * 4); m.q = calloc(1, m.t.nbytes);
    const uint64_t rb = row_bytes(ty, K); static float ones[8192]; for (int i = 0; i < 8192; i++) ones[i] = 1.f;
    #pragma omp parallel for schedule(dynamic, 16)
    for (uint64_t r = 0; r < R; r++) { const float *s = w + r * K; uint8_t *d = m.q + r * rb;
        switch (ty) { case 0: memcpy(d, s, K*4); break; case 30: for (uint64_t i = 0; i < K; i++) { uint32_t u; memcpy(&u, s + i, 4); d[2*i] = u >> 16; d[2*i+1] = u >> 24; } break; case 1: for (uint64_t i = 0; i < K; i++) { const _Float16 z = (_Float16)s[i]; memcpy(d + 2*i, &z, 2); } break;
            case 8: quantize_q8_0(s, d, 1, K, NULL); break; case 11: quantize_q3_K(s, d, 1, K, NULL); break; case 12: quantize_q4_K(s, d, 1, K, NULL); break; case 13: quantize_q5_K(s, d, 1, K, NULL); break; case 14: quantize_q6_K(s, d, 1, K, NULL); break;
            case 2: quantize_q4_0(s, d, 1, K, NULL); break; case 3: quantize_q4_1(s, d, 1, K, NULL); break; case 6: quantize_q5_0(s, d, 1, K, NULL); break; case 10: quantize_q2_K(s, d, 1, K, NULL); break; case 18: quantize_iq3_xxs(s, d, 1, K, NULL); break; case 20: quantize_iq4_nl(s, d, 1, K, NULL); break; case 22: quantize_iq2_s(s, d, 1, K, NULL); break; case 16: quantize_iq2_xxs(s, d, 1, K, ones); break; case 17: quantize_iq2_xs(s, d, 1, K, ones); break; /* these two want weights */
            case 21: quantize_iq3_s(s, d, 1, K, NULL); break; case 23: quantize_iq4_xs(s, d, 1, K, NULL); break; } }
    free(w); m.p = place_of(&m.t); if (m.p.layout < 500) { printf("%s: layout %d\n", name, m.p.layout); exit(1); } return m; }
static void mul(const struct mat *m, int round_in, const double *x, double *y) { const uint64_t K = m->p.K, g = 32; double xq[8192];
    const uint64_t G = g; const int fl = m->p.layout == 701 || m->p.layout == 702 || m->p.layout == 700 || !round_in; /* the finer rounding of SC3_ALL_FORMATS */
    for (uint64_t i = 0; i < K; i += G) { double a = 0; for (uint64_t j = 0; j < G; j++) a = fmax(a, fabs(x[i+j])); for (uint64_t j = 0; j < G; j++) xq[i+j] = fl ? x[i+j] : a < 1e-30 ? 0 : round(x[i+j] / a * 127) * a / 127; }
    #pragma omp parallel for
    for (uint64_t r = 0; r < m->p.R; r++) { float w[8192]; ggml_row(m->t.type_id, m->q + r * (m->p.native / m->p.R), w, (int64_t)K); double s = 0; for (uint64_t i = 0; i < K; i++) s += w[i] * xq[i]; y[r] = s; } }
static void ffn(const struct mat *t, uint64_t W, int ri, const double *x, double *dn) { double g[8192], u[8192], h[8192]; mul(t, ri, x, g); mul(t + 1, ri, x, u); for (uint64_t i = 0; i < W; i++) h[i] = HID(g[i], u[i]); mul(t + 2, ri, h, dn); }
static void put(FILE *f, const struct mat *m) { uint8_t *b = malloc(m->p.bytes); if (pack_slice(&m->p, m->q, b)) { printf("pack\n"); exit(1); } while (ftell(f) % 128) fputc(0, f); fwrite(b, 1, m->p.bytes, f); free(b); }
int main(int ac, char **av) {
    if (ac < 14) return 2; const uint32_t v[12] = { atoi(av[2]), atoi(av[3]), atoi(av[4]), atoi(av[5]), atoi(av[6]), atoi(av[7]), atoi(av[8]), atoi(av[9]), atoi(av[10]), atoi(av[11]), atoi(av[12]), atoi(av[13]) };
    const uint32_t N = v[1], T = v[2], D = v[3], FF = v[4], SH = v[5], VEC = v[6]; S = v[0] * 2654435761u | 1u; g_compact = ac > 14 && !strcmp(av[14], "compact"); g_with = 753; g_wtype = 8; iq3xs_init_impl(512); iq3xs_init_impl(256); iq2xs_init_impl(GGML_TYPE_IQ2_S); iq2xs_init_impl(GGML_TYPE_IQ2_XS); iq2xs_init_impl(GGML_TYPE_IQ2_XXS);
    const char *oe = getenv("OWN"); const uint32_t own = oe ? (uint32_t)atoi(oe) : 0u;
    static struct mat e[33][3]; struct mat ro = make("ffn_gate_inp", v[7], N, D, 0.05f); const float sc = 0.03f;
    float *x = calloc(D, 4), *gv = calloc(D, 4); double xd[8192], lg[512], pr[512], mx = -1e300, sum = 0, sel = 0, w[32]; uint32_t id[32]; for (uint32_t i = 0; i < D; i++) { xd[i] = x[i] = gauss() * 0.4f; gv[i] = gauss() * 0.05f; }
    mul(&ro, 0, xd, lg); for (uint32_t i = 0; i < N; i++) mx = fmax(mx, lg[i]); for (uint32_t i = 0; i < N; i++) sum += pr[i] = exp(lg[i] - mx);
    for (uint32_t k = 0; k < T; k++) { int b = -1; for (uint32_t i = 0; i < N; i++) { int u = 0; for (uint32_t q = 0; q < k; q++) u |= id[q] == i; if (!u && (b < 0 || pr[i] > pr[b])) b = (int)i; } id[k] = (uint32_t)b; w[k] = pr[b] / sum; sel += w[k]; }
    for (uint32_t k = 0; k < T; k++) { if (own) zero_from = own; e[k][0] = make("ffn_gate_exps", v[8], FF, D, sc); e[k][1] = make("ffn_up_exps", v[9], FF, D, sc); zero_from = ~0ull; e[k][2] = make("ffn_down_exps", v[10], D, FF, sc); }
    if (SH) { e[T][0] = make("ffn_gate_shexp", v[11], SH, D, sc); e[T][1] = make("ffn_up_shexp", v[11], SH, D, sc); e[T][2] = make("ffn_down_shexp", v[11], D, SH, sc); }
    double *ref = calloc(D, 8), *ex = calloc(D, 8), *dn = calloc(D, 8), dot = 0; for (uint32_t i = 0; i < D; i++) dot += (double)gv[i] * xd[i];
    for (uint32_t k = 0; k < T + !!SH; k++) for (int r = 0; r < 2; r++) { double *o = r ? ref : ex; ffn(e[k], k < T ? FF : SH, r, xd, dn); for (uint32_t i = 0; i < D; i++) o[i] += dn[i] * (k < T ? w[k] / sel : VEC ? sig(dot) : 1.0); }
    FILE *f = fopen(av[1], "wb"); uint32_t h[64] = { N, T, D, FF, SH, VEC }; h[6] = ro.p.layout; h[13] = ro.p.bytes; for (int k = 0; k < 3; k++) { h[7+k] = e[0][k].p.layout; h[14+k] = e[0][k].p.bytes; if (SH) { h[10+k] = e[T][k].p.layout; h[17+k] = e[T][k].p.bytes; } } memcpy(h + 24, id, 4 * T); h[56] = own;
    fwrite(h, 4, 64, f); fwrite(x, 4, D, f); fwrite(gv, 4, D, f); fwrite(ref, 8, D, f); fwrite(ex, 8, D, f); put(f, &ro); for (uint32_t k = 0; k < T + !!SH; k++) for (int q = 0; q < 3; q++) put(f, &e[k][q]);
    fclose(f); double n = 0, d = 0; for (uint32_t i = 0; i < D; i++) { n += (ref[i]-ex[i])*(ref[i]-ex[i]); d += ex[i]*ex[i]; }
    printf("modes"); for (int k = 6; k < 13; k++) printf(" %u", h[k]); printf(", input rounding costs %.1e\n", sqrt(n / d)); return 0; }
