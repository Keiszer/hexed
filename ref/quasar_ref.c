/* Consecutive real layers of a mixed-format GGUF in double: per token, every stage from the float result of the stage before.
 * With an embedding file (float[TOKENS][2048], from ple_test) the engram step runs before its layer; PLE_DUMP=file also keeps its inputs.
 * LOCK=file: every stage starts from that reference's input instead, to compare stages one by one (its inputs already include the engram step).
 * START=file: begin from the residual that ends another reference file.
 * Inputs of integer kernels are rounded as the kernels round them. usage: quasar_ref FILE.gguf FIRST N TOKENS OUT [EMB]
 * IDS=1,2,3: real tokens, four plain copies of their embedding rows. NUDGE=n: start 1e-7 away, to see how much the exact result itself moves. */
#define main loader_main
#include "sc3_quasar_main.c"
#undef main
static uint32_t S; static uint32_t rnd(void) { S ^= S << 13; S ^= S >> 17; S ^= S << 5; return S; }
static float gauss(void) { double a = 0; for (int i = 0; i < 12; i++) a += rnd() / 4294967296.0; return (float)(a - 6); }
static double sig(double x) { return 1 / (1 + exp(-x)); }
static shard F[1];
static const sc3_tensor_t *T(int b, const char *n) { char s[96]; snprintf(s, 96, "blk.%d.%s", b, n); for (uint64_t i = 0; i < F[0].g.n_tensors; i++) if (!strcmp(F[0].g.tensors[i].name, s)) return F[0].g.tensors + i; return NULL; }
static const float *V(int b, const char *n) { const sc3_tensor_t *t = T(b, n); if (!t || t->type_id) { printf("missing %s\n", n); exit(1); } return (const float *)(F[0].map + t->file_offset); }
static int gr = 32; /* ROUND=256: the K and IQ formats as before; ROUND=1: no input rounding */
static void mul(int b, const char *n, uint64_t e, int exact, const double *x, double *y) {
    const sc3_tensor_t *t = T(b, n); if (!t) { printf("missing %s\n", n); exit(1); } const place p = place_of(t); const uint8_t *q = F[0].map + t->file_offset + e * p.native; const int m = p.layout; const uint64_t g = exact || m == L_RAW || m == 701 || m == 702 ? 0 : gr == 1 ? 0 : m == 753 || (gr == 32 && (m == 646 || m == 649 || m == 733 || m == 740 || m == 748 || m == 750 || m == 751 || m == 752 || m == 756 || (m >= 741 && m <= 747) || m == 757 || m == 758 || m == 761 || m == 762)) ? 32 : 256;
    double *xq = malloc(p.K * 8); memcpy(xq, x, p.K * 8);
    for (uint64_t i = 0; g && i < p.K; i += g) { double a = 0; for (uint64_t j = 0; j < g; j++) a = fmax(a, fabs(x[i+j])); for (uint64_t j = 0; j < g; j++) xq[i+j] = a < 1e-30 ? 0 : round(x[i+j] / a * 127) * a / 127; }
    #pragma omp parallel for num_threads(3) schedule(static)
    for (uint64_t r = 0; r < p.R; r++) { float w[8192]; ggml_row(t->type_id, q + r * (p.native / p.R), w, (int64_t)p.K); double s = 0; for (uint64_t i = 0; i < p.K; i++) s += w[i] * xq[i]; y[r] = s; }
    free(xq); }
static void mix(int b, const char *k, const float *res, float *x, float *inj) {
    char n[64]; static double xn[8192], l[260], z[8192]; snprintf(n, 64, "hc_%s_norm.weight", k); const float *g = V(b, n);
    for (int s = 0; s < 4; s++) { double q = 0; for (int i = 0; i < 2048; i++) q += (double)res[s*2048+i] * res[s*2048+i]; q = 1 / sqrt(q / 2048 + (double)1e-6f); for (int i = 0; i < 2048; i++) xn[s*2048+i] = res[s*2048+i] * q * g[s*2048+i]; }
    snprintf(n, 64, "hc_%s_down_inject.weight", k); mul(b, n, 0, 1, xn, l); for (int i = 0; i < 260; i++) l[i] /= 4; for (int s = 0; s < 4; s++) inj[s] = (float)(2 * sig(l[256+s])); for (int i = 0; i < 256; i++) l[i] *= sig(l[i]);
    snprintf(n, 64, "hc_%s_up.weight", k); mul(b, n, 0, 1, l, z); for (int i = 0; i < 2048; i++) { double m = 0; for (int s = 0; s < 4; s++) m += xn[s*2048+i] * sig(z[s*2048+i]); x[i] = (float)(m / 4); } }
static void moe(int b, const float *xf, float *y) {
    double x[2048], lg[256], g[512], u[512], h[512], d[2048], o[2048] = {0}, w[8], sel = 0, sum = 0, mx = -1e300; int id[8]; for (int i = 0; i < 2048; i++) x[i] = xf[i];
    mul(b, "ffn_gate_inp.weight", 0, 1, x, lg); for (int i = 0; i < 256; i++) mx = fmax(mx, lg[i]); for (int i = 0; i < 256; i++) sum += lg[i] = exp(lg[i] - mx);
    for (int k = 0; k < 8; k++) { id[k] = -1; for (int i = 0; i < 256; i++) { int q = 0; for (int j = 0; j < k; j++) q |= id[j] == i; if (!q && (id[k] < 0 || lg[i] > lg[id[k]])) id[k] = i; } sel += w[k] = lg[id[k]] / sum; }
    const float *gv = V(b, "ffn_gate_inp_shexp.weight"); double dot = 0; for (int i = 0; i < 2048; i++) dot += gv[i] * x[i];
    static const char *nm[2][3] = { {"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"}, {"ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight"} };
    for (int k = 0; k < 9; k++) { const char **m = nm[k == 8]; const uint64_t e = k < 8 ? (uint64_t)id[k] : 0; mul(b, m[0], e, 0, x, g); mul(b, m[1], e, 0, x, u); for (int i = 0; i < 512; i++) h[i] = g[i] * sig(g[i]) * u[i]; mul(b, m[2], e, 0, h, d); for (int i = 0; i < 2048; i++) o[i] += d[i] * (k < 8 ? w[k] / sel : sig(dot)); }
    for (int i = 0; i < 2048; i++) y[i] = (float)o[i]; }
typedef struct { double ring[3*8192], S[32*128*128]; } gst;
static void gdn(int b, gst *st, const float *xf, float *y) { /* as oracle_gdn_step in sc3_q3_3_tl_main.c */
    static double x[2048], q[12288], ba[64], c[8192], o[4096], g[4096], yy[2048]; for (int i = 0; i < 2048; i++) x[i] = xf[i]; mul(b, "attn_qkv_gate.weight", 0, 0, x, q); mul(b, "ssm_beta_alpha.weight", 0, 0, x, ba);
    const float *cv = V(b, "ssm_conv1d.weight"), *dt = V(b, "ssm_dt.bias"), *a = V(b, "ssm_a"), *nr = V(b, "ssm_norm.weight");
    for (int i = 0; i < 8192; i++) { double *r = st->ring + i, s = r[0]*cv[i*4] + r[8192]*cv[i*4+1] + r[16384]*cv[i*4+2] + q[i]*cv[i*4+3]; c[i] = s * sig(s); r[0] = r[8192]; r[8192] = r[16384]; r[16384] = q[i]; }
    for (int h = 0; h < 32; h++) { double s = 0; for (int i = 0; i < 128; i++) s += c[h*128+i]*c[h*128+i]; s = 1 / sqrt(s + 1e-6); for (int i = 0; i < 128; i++) c[h*128+i] *= s; }
    for (int h = 0; h < 32; h++) { const double z = ba[32+h] + dt[h], dec = exp((z > 20 ? z : log1p(exp(z))) * a[h]), be = sig(ba[h]), *qh = c + h%16*128, *kh = c + 2048 + h%16*128, *vh = c + 4096 + h*128;
        for (int j = 0; j < 128; j++) { double *r = st->S + h*16384 + j*128, dk = 0, dq = 0; for (int i = 0; i < 128; i++) { r[i] *= dec; dk += r[i]*kh[i]; } const double de = (vh[j] - dk) * be; for (int i = 0; i < 128; i++) { r[i] += de*kh[i]; dq += r[i]*qh[i]; } o[h*128+j] = dq / sqrt(128.0); }
        double s = 0; for (int i = 0; i < 128; i++) s += o[h*128+i]*o[h*128+i]; s = 1 / sqrt(s / 128 + 1e-6); for (int i = 0; i < 128; i++) g[h*128+i] = o[h*128+i] * s * nr[i] * sig(q[8192+h*128+i]); }
    mul(b, "ssm_out.weight", 0, 0, g, yy); for (int i = 0; i < 2048; i++) y[i] = (float)yy[i]; }
static void nr(const double *x, const float *w, double *y, int pos) { double s = 0; for (int i = 0; i < 256; i++) s += x[i]*x[i]; s = 1 / sqrt(s / 256 + 1e-6); for (int i = 0; i < 256; i++) y[i] = x[i]*s*w[i];
    for (int i = 0; i < 32; i++) { const double t = pos * pow(1e7, -2.0*i/64), c = cos(t), n = sin(t), a = y[i], b = y[i+32]; y[i] = a*c - b*n; y[i+32] = a*n + b*c; } }
static void kvq(double *v) { for (int i = 0; i < 256; i += 32) { float a = 0; for (int j = 0; j < 32; j++) a = fmaxf(a, fabsf((float)v[i+j])); const float d = a / 127; for (int j = 0; j < 32; j++) v[i+j] = d > 0 ? (double)roundf((float)v[i+j] / d) * d : 0; } } /* the engine's 8-bit attention cache: one scale per 32 */
static void fa(int b, double (*K)[2][256], double (*Vv)[2][256], int t, const float *xf, float *y) {
    static double x[2048], q[8192], k[512], v[512], qn[256], g[4096], yy[2048]; for (int i = 0; i < 2048; i++) x[i] = xf[i]; mul(b, "attn_q.weight", 0, 0, x, q); mul(b, "attn_k.weight", 0, 0, x, k); mul(b, "attn_v.weight", 0, 0, x, v);
    for (int h = 0; h < 2; h++) { nr(k + h*256, V(b, "attn_k_norm.weight"), K[t][h], t); memcpy(Vv[t][h], v + h*256, 2048); kvq(K[t][h]); kvq(Vv[t][h]); }
    for (int h = 0; h < 16; h++) { double sc[64], m = -1e30, l = 0; nr(q + h*512, V(b, "attn_q_norm.weight"), qn, t); for (int s = 0; s <= t; s++) { double d = 0; for (int i = 0; i < 256; i++) d += qn[i]*K[s][h/8][i]; sc[s] = d / 16; m = fmax(m, sc[s]); } for (int s = 0; s <= t; s++) l += sc[s] = exp(sc[s] - m);
        for (int i = 0; i < 256; i++) { double a = 0; for (int s = 0; s <= t; s++) a += sc[s]*Vv[s][h/8][i]; g[h*256+i] = a / l * sig(q[h*512+256+i]); } }
    mul(b, "attn_output.weight", 0, 0, g, yy); for (int i = 0; i < 2048; i++) y[i] = (float)yy[i]; }
static double pring[12][8192]; /* the last 12 tokens */
static void ple(int b, int t, const float *ef, float *r, FILE *dump) {
    static double e[2048], key[8192], val[2048], xk[8192], xq[8192], xn[8192]; static float fk[8192], fv[2048], h[32768]; const float *nk = V(b, "ple_norm_key.weight"), *nq = V(b, "ple_norm_query.weight"), *nc = V(b, "ple_norm_conv.weight"); const sc3_tensor_t *cv = T(b, "ple_conv1d.weight");
    ggml_row(cv->type_id, F[0].map + cv->file_offset, h, 32768); for (int i = 0; i < 2048; i++) e[i] = ef[i]; mul(b, "ple_key.weight", 0, 0, e, key); mul(b, "ple_value.weight", 0, 0, e, val);
    if (dump) { for (int i = 0; i < 8192; i++) fk[i] = (float)key[i]; for (int i = 0; i < 2048; i++) fv[i] = (float)val[i]; fwrite(fk, 4, 8192, dump); fwrite(fv, 4, 2048, dump); fwrite(r, 4, 8192, dump); }
    for (int s = 0; s < 4; s++) { double a = 0, q = 0, d = 0, v = 0; const int o = s * 2048; for (int i = 0; i < 2048; i++) { a += key[o+i]*key[o+i]; q += (double)r[o+i]*r[o+i]; } a = 1 / sqrt(a/2048 + (double)1e-6f); q = 1 / sqrt(q/2048 + (double)1e-6f);
        for (int i = 0; i < 2048; i++) { xk[o+i] = key[o+i]*a*nk[o+i]; xq[o+i] = r[o+i]*q*nq[o+i]; d += xk[o+i]*xq[o+i]; } d /= sqrt(2048.0); const double g = sig((d > 0) - (d < 0) ? copysign(sqrt(fmax(fabs(d), 1e-6)), d) : 0);
        for (int i = 0; i < 2048; i++) v += val[i]*g*val[i]*g; v = 1 / sqrt(v/2048 + (double)1e-6f); for (int i = 0; i < 2048; i++) { xn[o+i] = val[i]*g; pring[t%12][o+i] = xn[o+i]*v*nc[o+i]; } if (t < 2 && s == 0) printf("engram token %d gate %.4f |val| %.3g\n", t, g, sqrt(1/v/v)); }
    for (int i = 0; i < 8192; i++) { double y = 0; for (int k = 0; k < 4; k++) { const int p = t - (3 - k) * 3; if (p >= 0) y += pring[p%12][i] * h[i*4+k]; } r[i] = (float)(r[i] + xn[i] + y * sig(y)); }
    if (dump) fwrite(r, 4, 8192, dump); }
int main(int ac, char **av) { if (getenv("ROUND")) gr = atoi(getenv("ROUND")); const int first = atoi(av[2]), n = atoi(av[3]), nt = atoi(av[4]); g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2; FILE *f = fopen(av[5], "wb"); const uint32_t h[4] = { (uint32_t)first, (uint32_t)n, (uint32_t)nt, 0 }; fwrite(h, 4, 4, f);
    gst *st = calloc((size_t)n, sizeof *st); double (*K)[64][2][256] = calloc((size_t)n, sizeof *K), (*Vv)[64][2][256] = calloc((size_t)n, sizeof *Vv);
    const sc3_tensor_t *em = NULL; for (uint64_t i = 0; i < F[0].g.n_tensors; i++) if (!strcmp(F[0].g.tensors[i].name, "token_embd.weight")) em = F[0].g.tensors + i;
    float *emb = NULL; FILE *dump = NULL; if (ac > 6) { FILE *g = fopen(av[6], "rb"); emb = malloc((size_t)nt * 8192); if (!g || fread(emb, 8192, (size_t)nt, g) != (size_t)nt) { printf("short embedding file\n"); return 2; } fclose(g); if (getenv("PLE_DUMP")) dump = fopen(getenv("PLE_DUMP"), "wb"); }
    int *ids = NULL; if (getenv("IDS")) { const char *q = getenv("IDS"); ids = malloc((size_t)nt * 4); for (int t = 0; t < nt; t++) { char *z; ids[t] = (int)strtol(q, &z, 10); if (z == q || (t + 1 < nt && *z != ',') || ids[t] < 0 || (uint64_t)ids[t] >= em->dims[1]) { printf("bad IDS\n"); return 2; } q = z + 1; } }
    for (int t = 0; t < nt; t++) { static float r[8192], x[2048], y[2048], e[2048]; float inj[4]; S = 77u + 13u * (uint32_t)t; ggml_row(em->type_id, F[0].map + em->file_offset + em->nbytes / em->dims[1] * (uint64_t)(ids ? ids[t] : 1000 + 7919*t), e, 2048); double er = 0; for (int i = 0; i < 2048; i++) er += e[i]*e[i]; er = sqrt(er / 2048);
        for (int s = 0; s < 4; s++) for (int i = 0; i < 2048; i++) r[s*2048+i] = ids ? e[i] : e[i] + (float)(er * .7 * gauss());
        if (getenv("NUDGE")) for (int i = 0; i < 8192; i++) r[i] *= (float)(1 + 1e-7 * atof(getenv("NUDGE")) * gauss()); /* how much the exact result itself moves */
        if (getenv("START")) { FILE *g = fopen(getenv("START"), "rb"); uint32_t q[4]; const long R = 4l * (8192 + 2048 + 4 + 2048 + 8192); if (!g || fread(q, 4, 4, g) != 4 || (uint32_t)t >= q[2] || fseek(g, 16 + R * 2 * q[1] * (t + 1) - 32768, SEEK_SET) || fread(r, 4, 8192, g) != 8192) { printf("bad START file\n"); return 2; } fclose(g); }
        for (int l = 0; l < n; l++) for (int half = 0; half < 2; half++) { /* record: res, x, inj, y, res after */
            const int b = first + l; if (getenv("LOCK")) { static FILE *k; const long R = 4l * (8192 + 2048 + 4 + 2048 + 8192); if (!k) k = fopen(getenv("LOCK"), "rb"); if (!k || fseek(k, 16 + R * (2l * n * t + 2 * l + half), SEEK_SET) || fread(r, 4, 8192, k) != 8192) { printf("bad LOCK file\n"); return 2; } }
            if (!half && !getenv("LOCK") && emb && T(b, "ple_key.weight")) ple(b, t, emb + t * 2048, r, dump); fwrite(r, 4, 8192, f); mix(b, half ? "ffn" : "attn", r, x, inj); if (half) moe(b, x, y); else if (T(b, "ssm_a")) gdn(b, st + l, x, y); else fa(b, K[l], Vv[l], t, x, y);
            fwrite(x, 4, 2048, f); fwrite(inj, 4, 4, f); fwrite(y, 4, 2048, f); for (int i = 0; i < 8192; i++) r[i] = (float)(r[i] + (double)inj[i/2048] * y[i%2048]); fwrite(r, 4, 8192, f); double a = 0, c = 0; for (int i = 0; i < 2048; i++) { a += x[i]*x[i]; c += y[i]*y[i]; } if (t == 0) printf("blk %d %s |x| %.3g |y| %.3g\n", b, half ? "moe" : "attn", sqrt(a/2048), sqrt(c/2048)); } }
    if (dump) fclose(dump);
    return fclose(f); }
