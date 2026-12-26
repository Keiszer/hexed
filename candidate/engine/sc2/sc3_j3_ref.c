/* sc3_j3_ref.c - S-C3 J3 rope pin host tool (host gcc only, no DSP).
 *
 * Contract: the sc3-rope design note (J3 minimal
 * controls). Formula (EXT 1579b02545274244eb159d204218d8dfab37baf0):
 *   per-head RMSNorm-128 (attn_q_norm/attn_k_norm (per-head RMSNorm, HD128),
 *   eps f32 bits 0x358637bd widened) -> NEOX half-split RoPE (i,i+64),
 *   theta=1e6, full 128/128 -> GQA kv=q_head/2, scale 1/sqrt(128) softmax.
 * Two arms: (a) double truth (gate reference), (b) ggml-float arm
 * (double sequential ss -> f32 mean -> 1/sqrtf, ((x*inv)*gamma) f32,
 * theta_scale=powf iterated f32, cosf/sinf). Plus a labelled
 * selftrig_non_golden reported stub (never in PASS conjunction).
 * Gates: G-J3-2 tol 1e-5*max|ref| cos>=0.999999 (normed/postrope/scores),
 *        G-J3-3 tol 1e-4*max|ref| cos>=0.99999 (attn_out G1/G2),
 *        margin<1.5 carries MARGINAL (still PASS only if obs<=tol).
 * Negatives JN-R1..R13: each gated mutant must exceed its gate
 * tol by >=10x on its designated vector, else STOP (vacuous design).
 * Python third implementation (G-J3-1) is sc3_j3_sample.py, separate.
 *
 * Inputs (read-only): blobs.bin blk.0 gamma slices ONLY at pack_offset
 *   attn_k_norm 273678336 (512B), attn_q_norm 278405632 (512B).
 *   Arena offsets (+131072) are never used against blobs.bin.
 * Outputs (new files only, pre-existing target in outdir => refuse):
 *   meta.txt, gamma f32 files, qraw/kraw/vraw f32 inputs,
 *   per vector/position stage dumps *_d.f64 (double) / *_f.f32 (float),
 *   grouped g1/g2 scores+attn_out dumps. Machine lines: SC3J3 ...
 *
 * Rounding notes: no fast-math (runner uses -ffp-contract=off); eps in
 * both arms from f32 bits 0x358637bd (never decimal 1e-6 double, never
 * the synth eps/theta constants named in the contract traps).
 */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <ctype.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>

#define HD 128
#define HQ 16
#define HK 8
#define NT 6
#define NP 5
#define OFF_K 273678336ULL
#define OFF_Q 278405632ULL
#define ARENA_DIFF 131072ULL
#define EPS_BITS 0x358637bdu
#define THETA_BITS 0x49742400u
#define LCG_SEED 0x9e3779b97f4a7c15ULL
#define SLICE_BYTES 512u
#define OFF_K_ARENA_1GIB 273809408ULL
#define OFF_Q_ARENA_1GIB 278536704ULL
#define K_FNV_PIN 0xf600dca147618747ULL
#define Q_FNV_PIN 0x83b4d85f727a5d8aULL
#define MANIFEST_SHA256_PIN "2d67fc181ac44b59dbf987aed987f54b115a700a474e214b955a9410ba308806"
#define CENSUS_SHA256_PIN "50babebf82326366b960a98711c3ea9236252f75de967343d0aff153a2f3de1e"
#define SLICE_K_SHA256_PIN "6a0e64a9cd26faa356d28b661941b7c0bb0a46bc8aa1461a63fa44a4ef1874aa"
#define SLICE_Q_SHA256_PIN "5e3f6cd4df249359fd7a51a4f62ce381f2bd79aa28737235532e123039294308"

static const int TPOS[NT] = {0, 1, 2, 3, 16, 127};
static const int PPOS[NP] = {0, 1, 3, 16, 127};
static const char *VNAMES[3] = {"va", "vt", "vz"};

static float f32_of_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t bits_of_f32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static int stop2(const char *where, const char *detail) {
    printf("SC3J3_STOP where=%s detail=%s\n", where, detail);
    fprintf(stderr, "SC3J3_STOP where=%s detail=%s\n", where, detail);
    return 3;
}
static uint64_t lcg_state;
static float lcg_next_f32(void) {
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    double u = (double)(lcg_state >> 11) * (1.0 / 9007199254740992.0);
    double x = -1.5 + 3.0 * u;
    return (float)x;
}
static uint64_t fnv1a64(const unsigned char *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h;
}
/* Minimal SHA-256 for pinned manifest/census/slice integrity (no crypto deps). */
typedef struct { uint32_t h[8]; uint64_t nbytes; unsigned char buf[64]; size_t fill; } sha256_ctx;
static uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }
static void sha256_compress(sha256_ctx *c, const unsigned char blk[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)blk[4*i] << 24) | ((uint32_t)blk[4*i+1] << 16) |
               ((uint32_t)blk[4*i+2] << 8) | (uint32_t)blk[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c->h[0], b=c->h[1], cc=c->h[2], d=c->h[3], e=c->h[4], f=c->h[5], g=c->h[6], h=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=cc; cc=b; b=a; a=t1+t2;
    }
    c->h[0]+=a; c->h[1]+=b; c->h[2]+=cc; c->h[3]+=d;
    c->h[4]+=e; c->h[5]+=f; c->h[6]+=g; c->h[7]+=h;
}
static void sha256_init(sha256_ctx *c) {
    static const uint32_t I[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                                  0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    memcpy(c->h, I, sizeof I); c->nbytes = 0; c->fill = 0;
}
static void sha256_update(sha256_ctx *c, const unsigned char *p, size_t n) {
    c->nbytes += (uint64_t)n;
    while (n) {
        size_t take = 64 - c->fill; if (take > n) take = n;
        memcpy(c->buf + c->fill, p, take); c->fill += take; p += take; n -= take;
        if (c->fill == 64) { sha256_compress(c, c->buf); c->fill = 0; }
    }
}
static void sha256_final(sha256_ctx *c, unsigned char out[32]) {
    uint64_t bits = c->nbytes * 8ULL;
    unsigned char pad = 0x80; sha256_update(c, &pad, 1);
    unsigned char z = 0; while (c->fill != 56) sha256_update(c, &z, 1);
    unsigned char lenb[8]; for (int i = 0; i < 8; i++) lenb[7-i] = (unsigned char)(bits >> (8*i));
    c->nbytes -= 8; sha256_update(c, lenb, 8);
    for (int i = 0; i < 8; i++) {
        out[4*i] = (unsigned char)(c->h[i] >> 24); out[4*i+1] = (unsigned char)(c->h[i] >> 16);
        out[4*i+2] = (unsigned char)(c->h[i] >> 8); out[4*i+3] = (unsigned char)c->h[i];
    }
}
static void sha256_buf(const unsigned char *p, size_t n, unsigned char out[32]) {
    sha256_ctx c; sha256_init(&c); sha256_update(&c, p, n); sha256_final(&c, out);
}
static void hex_digest(const unsigned char d[32], char out[65]) {
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { out[2*i] = hx[d[i] >> 4]; out[2*i+1] = hx[d[i] & 15]; }
    out[64] = 0;
}
static unsigned char *read_file_all(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || sz > 4 * 1024 * 1024) { fclose(f); return NULL; }
    rewind(f);
    unsigned char *buf = (unsigned char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    if (rd != (size_t)sz || fclose(f) != 0) { free(buf); return NULL; }
    buf[sz] = 0; *len_out = (size_t)sz; return buf;
}
static int find_obj_range(const char *buf, const char *name_token, const char **os, const char **oe) {
    const char *p = strstr(buf, name_token); if (!p) return 0;
    const char *s = p; while (s > buf && *s != '{') s--;
    if (*s != '{') return 0;
    const char *e = strchr(p, '}'); if (!e) return 0;
    *os = s; *oe = e + 1; return 1;
}
static int range_has(const char *s, const char *e, const char *needle) {
    const char *p = strstr(s, needle); return p != NULL && p < e;
}
static int census_value_token(const char *buf, const char *key, char *out, size_t n) {
    char pat[160]; int m = snprintf(pat, sizeof pat, "\"%s\"", key);
    if (m <= 0 || (size_t)m >= sizeof pat) return 0;
    const char *p = strstr(buf, pat); if (!p) return 0;
    p = strstr(p, "\"value\""); if (!p) return 0;
    p = strchr(p, ':'); if (!p) return 0; p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    const char *e = p;
    while (*e && *e != ',' && *e != '\n' && *e != '\r' && *e != ' ' && *e != '\t' && *e != '}') e++;
    size_t len = (size_t)(e - p);
    if (len == 0 || len >= n) return 0;
    memcpy(out, p, len); out[len] = 0; return 1;
}
static int census_int_eq(const char *buf, const char *key, long long want) {
    char tok[128]; if (!census_value_token(buf, key, tok, sizeof tok)) return 0;
    char *end = NULL; errno = 0; long long v = strtoll(tok, &end, 10);
    return errno == 0 && end && *end == 0 && v == want;
}
static int census_double_eq(const char *buf, const char *key, double want) {
    char tok[128]; if (!census_value_token(buf, key, tok, sizeof tok)) return 0;
    char *end = NULL; errno = 0; double v = strtod(tok, &end);
    return errno == 0 && end && *end == 0 && v == want;
}
static int all_finite_f(const float *x, size_t n) {
    for (size_t i = 0; i < n; i++) if (!isfinite(x[i])) return 0;
    return 1;
}
static double maxabs_d(const double *x, size_t n) {
    double m = 0; for (size_t i = 0; i < n; i++) { double a = fabs(x[i]); if (a > m) m = a; } return m;
}
static double maxabs_f(const float *x, size_t n) {
    double m = 0; for (size_t i = 0; i < n; i++) { double a = fabs((double)x[i]); if (a > m) m = a; } return m;
}
static double diff_d_d(const double *a, const double *b, size_t n) {
    double m = 0; for (size_t i = 0; i < n; i++) { double d = fabs(a[i] - b[i]); if (!isfinite(d)) return d; if (d > m) m = d; } return m;
}
static double diff_f_d(const float *a, const double *b, size_t n) {
    double m = 0; for (size_t i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]); if (!isfinite(d)) return d; if (d > m) m = d; } return m;
}
static double diff_f_f(const float *a, const float *b, size_t n) {
    double m = 0; for (size_t i = 0; i < n; i++) { double d = fabs((double)a[i] - (double)b[i]); if (!isfinite(d)) return d; if (d > m) m = d; } return m;
}
static size_t byte_diff_count(const void *a, const void *b, size_t n) {
    const unsigned char *x = (const unsigned char *)a, *y = (const unsigned char *)b;
    size_t c = 0; for (size_t i = 0; i < n; i++) if (x[i] != y[i]) c++; return c;
}
static size_t signed_zero_mismatch_d(const double *a, const double *b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; i++)
        if (a[i] == 0.0 && b[i] == 0.0 && signbit(a[i]) != signbit(b[i])) c++;
    return c;
}
static size_t signed_zero_mismatch_f(const float *a, const float *b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; i++)
        if (a[i] == 0.0f && b[i] == 0.0f && signbit(a[i]) != signbit(b[i])) c++;
    return c;
}
static double cosine_fd(const float *a, const double *b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; i++) { double x = (double)a[i], y = b[i]; dot += x * y; na += x * x; nb += y * y; }
    if (na == 0 || nb == 0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}
static int write_file(const char *dir, const char *name, const void *buf, size_t bytes) {
    char path[1024]; snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wx");
    if (!f) { stop2("write_refuse", path); return -1; }
    if (bytes && fwrite(buf, 1, bytes, f) != bytes) { fclose(f); return stop2("write_short", path); }
    if (fclose(f) != 0) return stop2("write_close", path);
    return 0;
}
static int target_exists(const char *dir, const char *name) {
    char path[1024]; snprintf(path, sizeof path, "%s/%s", dir, name);
    struct stat st; return stat(path, &st) == 0;
}
/* ---- core row ops (truth params) + parametric variants for mutants ---- */
static double ss_seq_d(const float *x) {
    double s = 0; for (int i = 0; i < HD; i++) { double v = (double)x[i]; s += v * v; } return s;
}
static void norm_row_d(const float *x, const float *g, double eps, double *y) {
    double ss = ss_seq_d(x); double inv = 1.0 / sqrt(ss / (double)HD + eps);
    for (int i = 0; i < HD; i++) y[i] = ((double)x[i] * inv) * (double)g[i];
}
static void norm_row_d_raw(const double *x, const float *g, double eps, double *y) {
    double ss = 0; for (int i = 0; i < HD; i++) ss += x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)HD + eps);
    for (int i = 0; i < HD; i++) y[i] = ((x[i] * inv) * (double)g[i]);
}
static void rope_row_d(const double *x, int pos, double theta, int interleaved, double *y) {
    double in[HD]; memcpy(in, x, sizeof in);
    for (int i = 0; i < HD; i++) y[i] = in[i];
    for (int i = 0; i < HD / 2; i++) {
        double freq = pow(theta, (-2.0 * (double)i) / (double)HD);
        double ang = (double)pos * freq; double c = cos(ang), s = sin(ang);
        int aidx = interleaved ? (2 * i) : i;
        int bidx = interleaved ? (2 * i + 1) : (i + HD / 2);
        double a = in[aidx], b = in[bidx];
        y[aidx] = a * c - b * s; y[bidx] = a * s + b * c;
    }
}
/* ggml-float arm. NB: squares here are evaluated in double ((double)x)^2
 * and accumulated in double; EXT ggml-CPU ops.cpp:4263 evaluates the
 * product x[i]*x[i] in f32 then widens to ggml_float(double) to accumulate.
 * This is the recorded "double squares vs reference float product" delta
 * (see REPORT addendum); this tool is not a bit-faithful ggml CPU port. */
static float inv_f(const float *x, float epsf) {
    double s = 0; for (int i = 0; i < HD; i++) { double v = (double)x[i]; s += v * v; }
    float mean = (float)(s / (double)HD);
    return 1.0f / sqrtf(mean + epsf);
}
static void norm_row_f(const float *x, const float *g, float epsf, float *y) {
    float inv = inv_f(x, epsf);
    for (int i = 0; i < HD; i++) y[i] = (x[i] * inv) * g[i];
}
static void rope_row_f(const float *x, int pos, float *y) {
    float in[HD]; memcpy(in, x, sizeof in); memcpy(y, in, sizeof in);
    float theta_scale = powf(1000000.0f, -2.0f / (float)HD);
    float th = (float)pos;
    for (int i = 0; i < HD / 2; i++) {
        float c = cosf(th), s = sinf(th);
        float a = in[i], b = in[i + HD / 2];
        y[i] = a * c - b * s; y[i + HD / 2] = a * s + b * c;
        th *= theta_scale;
    }
}
static void rope_row_selftrig_stub(const float *x, int pos, float *y) {
    /* Reported-only stub: f32 freq per i + f32 angle + cosf/sinf.
       Approximates the labelled selftrig venue; never gated. */
    float in[HD]; memcpy(in, x, sizeof in); memcpy(y, in, sizeof in);
    for (int i = 0; i < HD / 2; i++) {
        float freq = powf(1000000.0f, (-2.0f * (float)i) / (float)HD);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float a = in[i], b = in[i + HD / 2];
        y[i] = a * c - b * s; y[i + HD / 2] = a * s + b * c;
    }
}
static int validate_rows_finite(const float *x, size_t n) { return all_finite_f(x, n); }

/* globals for stages (static storage, small) */
static float gamma_q[HD], gamma_k[HD];
static float qraw[3][HQ * HD];
static float kraw[3][NT * HK * HD];
static float vraw[NT * HK * HD];
static double qnorm_d[3][NP][HQ * HD], qpost_d[3][NP][HQ * HD];
static double knorm_d[3][NP][HK * HD], kpost_d[3][NP][HK * HD];
static float qnorm_f[3][NP][HQ * HD], qpost_f[3][NP][HQ * HD];
static float knorm_f[3][NP][HK * HD], kpost_f[3][NP][HK * HD];
static double eps_d_glob;
static float eps_f_glob;
static int gate_fail = 0, neg_fail = 0, marginal_count = 0;

static void report_gate(const char *gate, const char *stage, double obs, double maxref, double frac, double cosv, double cosmin) {
    double tol = frac * maxref;
    double margin = (obs == 0.0) ? INFINITY : tol / obs;
    int pass = (obs <= tol) && (cosv >= cosmin);
    const char *marg = (margin < 1.5) ? " MARGINAL" : "";
    if (margin < 1.5 && pass) marginal_count++;
    if (!pass) gate_fail = 1;
    printf("SC3J3 %s stage=%s maxabs=%.12g tol=%.12g maxref=%.12g margin=%.6g cos=%.12g %s%s\n",
           gate, stage, obs, tol, maxref, margin, cosv, pass ? "PASS" : "FAIL", marg);
}
static void report_neg(const char *id, const char *what, double obs, double tol) {
    double sep = (tol == 0) ? INFINITY : obs / tol;
    int ok = (obs > tol) && (sep >= 10.0);
    if (!ok) neg_fail = 1;
    printf("SC3J3_NEG id=%s what=%s maxabs=%.12g tol=%.12g sep=%.6g %s expected=FAIL_LOUDLY\n",
           id, what, obs, tol, sep, ok ? "SEPARATED" : "VACUOUS_OR_NOT_SEPARATED");
}
static int t_index_of_pos(int p) { for (int i = 0; i < NT; i++) if (TPOS[i] == p) return i; return -1; }

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <blobs.bin> <manifest.json> <census.json> <outdir>\n", argv[0]);
        return 2;
    }
    const char *blobs_path = argv[1];
    const char *manifest_path = argv[2];
    const char *census_path = argv[3];
    const char *outdir = argv[4];
    struct stat st;
    if (stat(outdir, &st) != 0 || !S_ISDIR(st.st_mode)) return stop2("outdir", outdir);
    /* pre-existing target refusal (fresh outputs only) */
    {
        char nm[128];
        const char *fixed[] = {"meta.txt", "gamma_q.f32", "gamma_k.f32", "va_qraw.f32", "va_kraw.f32", "va_vraw.f32",
                               "vt_qraw.f32", "vt_kraw.f32", "vz_qraw.f32", "vz_kraw.f32",
                               "g1_scores_d.f64", "g1_out_d.f64", "g1_scores_f.f32", "g1_out_f.f32",
                               "g2_scores_d.f64", "g2_out_d.f64", "g2_scores_f.f32", "g2_out_f.f32"};
        for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++)
            if (target_exists(outdir, fixed[i])) return stop2("preexisting_output", fixed[i]);
        for (int v = 0; v < 3; v++) for (int pi = 0; pi < NP; pi++) {
            const char *suf[] = {"qnorm_d.f64", "qpost_d.f64", "knorm_d.f64", "kpost_d.f64",
                                 "qnorm_f.f32", "qpost_f.f32", "knorm_f.f32", "kpost_f.f32"};
            for (size_t s = 0; s < 8; s++) {
                snprintf(nm, sizeof nm, "%s_p%d_%s", VNAMES[v], PPOS[pi], suf[s]);
                if (target_exists(outdir, nm)) return stop2("preexisting_output", nm);
            }
        }
    }
    printf("SC3J3 start blobs=%s manifest=%s census=%s outdir=%s\n",
           blobs_path, manifest_path, census_path, outdir);
    /* ---- bit pins ---- */
    eps_f_glob = f32_of_bits(EPS_BITS);
    eps_d_glob = (double)eps_f_glob;
    float theta_f = f32_of_bits(THETA_BITS);
    double census_eps = 9.999999974752427e-07;
    if (bits_of_f32((float)census_eps) != EPS_BITS) return stop2("pin_eps_bits", "census_eps_roundtrip");
    if (bits_of_f32(theta_f) != THETA_BITS || theta_f != 1000000.0f) return stop2("pin_theta_bits", "theta");
    if (bits_of_f32(1000000.0f) != THETA_BITS) return stop2("pin_theta_bits", "1e6f");
    printf("SC3J3_PIN eps_bits=0x%08x eps_f=%.17g eps_d=%.17g census_eps=%.17g theta_bits=0x%08x theta_f=%.17g\n",
           EPS_BITS, (double)eps_f_glob, eps_d_glob, census_eps, THETA_BITS, (double)theta_f);
    printf("SC3J3_PIN geometry heads=16 kv=8 hd=128 group=2 blocks=28 D=2048 theta=1000000.0 neox=1 ext=0 mscale=1 factors=NULL n_rot=128\n");
    unsigned char rawq[SLICE_BYTES], rawk[SLICE_BYTES];
    /* ---- executable preflight: manifest/census pins + eps/geometry (before any output/dump) ---- */
    {
        size_t mlen = 0, clen = 0;
        unsigned char *mbuf = read_file_all(manifest_path, &mlen);
        if (!mbuf) return stop2("manifest_open", manifest_path);
        unsigned char *cbuf = read_file_all(census_path, &clen);
        if (!cbuf) { free(cbuf); return stop2("census_open", census_path); }
        unsigned char mdig[32], cdig[32]; char mhex[65], chex[65];
        sha256_buf(mbuf, mlen, mdig); hex_digest(mdig, mhex);
        sha256_buf(cbuf, clen, cdig); hex_digest(cdig, chex);
        int ok = 1, field_ok = 1;
        if (strcmp(mhex, MANIFEST_SHA256_PIN) != 0) { ok = 0; field_ok = 0; }
        if (strcmp(chex, CENSUS_SHA256_PIN) != 0) { ok = 0; field_ok = 0; }
        if (!ok) {
            printf("SC3J3_PREFLIGHT manifest_sha256=%s census_sha256=%s match=0\n", mhex, chex);
            free(mbuf); free(cbuf);
            return stop2("preflight_pin", "manifest_or_census_sha256_mismatch");
        }
        const char *mk_s = NULL, *mk_e = NULL, *mq_s = NULL, *mq_e = NULL;
        if (!find_obj_range((const char *)mbuf, "\"name\": \"blk.0.attn_k_norm.weight\"", &mk_s, &mk_e) ||
            !find_obj_range((const char *)mbuf, "\"name\": \"blk.0.attn_q_norm.weight\"", &mq_s, &mq_e)) {
            free(mbuf); free(cbuf); return stop2("preflight_pin", "manifest_blk0_norm_object_missing");
        }
        const char *mkhits[] = {
            "\"name\": \"blk.0.attn_k_norm.weight\"", "\"type\": \"F32\"", "\"mode_pack\": \"RAW_1D\"",
            "\"K\": 128", "\"ndims\": 1", "\"layer\": 0", "\"pack_offset\": 273678336",
            "\"pack_nbytes\": 512", "\"off_in_arena_1gib\": 273809408",
            "\"role_flags\": \"RAW_1D,ATTN_K_NORM\""
        };
        for (size_t i = 0; i < sizeof mkhits / sizeof mkhits[0]; i++)
            if (!range_has(mk_s, mk_e, mkhits[i])) field_ok = 0;
        const char *mqhits[] = {
            "\"name\": \"blk.0.attn_q_norm.weight\"", "\"type\": \"F32\"", "\"mode_pack\": \"RAW_1D\"",
            "\"K\": 128", "\"ndims\": 1", "\"layer\": 0", "\"pack_offset\": 278405632",
            "\"pack_nbytes\": 512", "\"off_in_arena_1gib\": 278536704",
            "\"role_flags\": \"RAW_1D,ATTN_Q_NORM\""
        };
        for (size_t i = 0; i < sizeof mqhits / sizeof mqhits[0]; i++)
            if (!range_has(mq_s, mq_e, mqhits[i])) field_ok = 0;
        if (!strstr((const char *)mbuf, "\"header_reserve_bytes\": 131072") ||
            !strstr((const char *)mbuf, "\"format\": \"sc3-repack-phase1/v1\"")) field_ok = 0;
        /* census pins: eps f32 bits, theta bits, geometry */
        double census_eps_val = 0.0; char eps_tok[128];
        int census_ok = 1;
        if (!census_value_token((const char *)cbuf, "attention.layer_norm_rms_epsilon", eps_tok, sizeof eps_tok)) census_ok = 0;
        else {
            char *e = NULL; errno = 0; census_eps_val = strtod(eps_tok, &e);
            if (errno != 0 || !e || *e != 0 || bits_of_f32((float)census_eps_val) != EPS_BITS) census_ok = 0;
        }
        if (!census_double_eq((const char *)cbuf, "rope.freq_base", 1000000.0)) census_ok = 0;
        if (!census_int_eq((const char *)cbuf, "attention.head_count", 16)) census_ok = 0;
        if (!census_int_eq((const char *)cbuf, "attention.head_count_kv", 8)) census_ok = 0;
        if (!census_int_eq((const char *)cbuf, "attention.key_length", 128)) census_ok = 0;
        if (!census_int_eq((const char *)cbuf, "attention.value_length", 128)) census_ok = 0;
        if (!census_int_eq((const char *)cbuf, "block_count", 28)) census_ok = 0;
        if (!census_int_eq((const char *)cbuf, "embedding_length", 2048)) census_ok = 0;
        if (!census_int_eq((const char *)cbuf, "head_dim", 128)) census_ok = 0;
        if (!census_int_eq((const char *)cbuf, "rope.dimension_count", 128)) census_ok = 0;
        printf("SC3J3_PREFLIGHT manifest_sha256=%s manifest_pin=%s census_sha256=%s census_pin=%s header_reserve=131072\n",
               mhex, field_ok ? "PASS" : "FAIL", chex, census_ok ? "PASS" : "FAIL");
        printf("SC3J3_PREFLIGHT manifest_k pack_offset=273678336 nbytes=512 arena_1gib=273809408 arena_diff=131072 role=RAW_1D,ATTN_K_NORM; manifest_q pack_offset=278405632 nbytes=512 arena_1gib=278536704 arena_diff=131072 role=RAW_1D,ATTN_Q_NORM\n");
        printf("SC3J3_PREFLIGHT census eps=%.17g eps_bits=0x%08x theta=%.17g theta_bits=0x%08x heads=16 kv=8 hd=128 group=2 blocks=28 D=2048\n",
               census_eps_val, bits_of_f32((float)census_eps_val), 1000000.0, THETA_BITS);
        if (!field_ok) { free(mbuf); free(cbuf); return stop2("preflight_pin", "manifest_field_mismatch"); }
        if (!census_ok) { free(mbuf); free(cbuf); return stop2("preflight_pin", "census_field_mismatch"); }
        /* gamma slice reads + explicit FNV/SHA/size pins (pack offsets only, never arena) */
        FILE *bf = fopen(blobs_path, "rb");
        if (!bf) { free(mbuf); free(cbuf); return stop2("blobs_open", blobs_path); }
        if (fseeko(bf, (off_t)OFF_K, SEEK_SET) != 0 || fread(rawk, 1, SLICE_BYTES, bf) != SLICE_BYTES) {
            fclose(bf); free(mbuf); free(cbuf); return stop2("input_slice_read", "k_pack_offset_273678336_short_read");
        }
        if (fseeko(bf, (off_t)OFF_Q, SEEK_SET) != 0 || fread(rawq, 1, SLICE_BYTES, bf) != SLICE_BYTES) {
            fclose(bf); free(mbuf); free(cbuf); return stop2("input_slice_read", "q_pack_offset_278405632_short_read");
        }
        fclose(bf);
        uint64_t fnvk = fnv1a64(rawk, SLICE_BYTES), fnvq = fnv1a64(rawq, SLICE_BYTES);
        unsigned char skdig[32], sqdig[32]; char skhex[65], sqhex[65];
        sha256_buf(rawk, SLICE_BYTES, skdig); hex_digest(skdig, skhex);
        sha256_buf(rawq, SLICE_BYTES, sqdig); hex_digest(sqdig, sqhex);
        if (fnvk != K_FNV_PIN) { free(mbuf); free(cbuf); return stop2("input_slice_pin", "k_fnv_mismatch"); }
        if (fnvq != Q_FNV_PIN) { free(mbuf); free(cbuf); return stop2("input_slice_pin", "q_fnv_mismatch"); }
        if (strcmp(skhex, SLICE_K_SHA256_PIN) != 0) { free(mbuf); free(cbuf); return stop2("input_slice_pin", "k_sha256_mismatch"); }
        if (strcmp(sqhex, SLICE_Q_SHA256_PIN) != 0) { free(mbuf); free(cbuf); return stop2("input_slice_pin", "q_sha256_mismatch"); }
        printf("SC3J3_PREFLIGHT slice_k pack_offset=%llu nbytes=%u fnv=%016llx fnv_pin=%016llx sha256=%s sha256_pin=%s match=1\n",
               (unsigned long long)OFF_K, SLICE_BYTES, (unsigned long long)fnvk, (unsigned long long)K_FNV_PIN,
               skhex, SLICE_K_SHA256_PIN);
        printf("SC3J3_PREFLIGHT slice_q pack_offset=%llu nbytes=%u fnv=%016llx fnv_pin=%016llx sha256=%s sha256_pin=%s match=1\n",
               (unsigned long long)OFF_Q, SLICE_BYTES, (unsigned long long)fnvq, (unsigned long long)Q_FNV_PIN,
               sqhex, SLICE_Q_SHA256_PIN);
        memcpy(gamma_k, rawk, SLICE_BYTES); memcpy(gamma_q, rawq, SLICE_BYTES);
        free(mbuf); free(cbuf);
    }
    if (!all_finite_f(gamma_q, HD) || !all_finite_f(gamma_k, HD)) return stop2("gamma_finite", "nonfinite");
    if (maxabs_f(gamma_q, HD) == 0 || maxabs_f(gamma_k, HD) == 0) return stop2("gamma_amax", "zero");
    if (memcmp(gamma_q, gamma_k, SLICE_BYTES) == 0) return stop2("gamma_distinct", "q_k_identical_swap_would_be_vacuous");
    printf("SC3J3_PIN pack_offset_k=%llu pack_offset_q=%llu arena_diff=%llu fnv_k=%016llx fnv_q=%016llx amax_q=%.9g amax_k=%.9g\n",
           (unsigned long long)OFF_K, (unsigned long long)OFF_Q, (unsigned long long)ARENA_DIFF,
           (unsigned long long)fnv1a64(rawk, SLICE_BYTES), (unsigned long long)fnv1a64(rawq, SLICE_BYTES),
           maxabs_f(gamma_q, HD), maxabs_f(gamma_k, HD));
    /* ---- generate vectors VA (LCG), then derive VT, VZ ---- */
    lcg_state = LCG_SEED;
    printf("SC3J3_GEN seed=0x%016llx lcg=6364136223846793005,1442695040888963407 range=[-1.5,1.5] amax_lanes_forced=1.5_at_lane0_-1.5_at_lane127\n",
           (unsigned long long)LCG_SEED);
    for (int i = 0; i < HQ * HD; i++) qraw[0][i] = lcg_next_f32();
    for (int i = 0; i < NT * HK * HD; i++) kraw[0][i] = lcg_next_f32();
    for (int i = 0; i < NT * HK * HD; i++) vraw[i] = lcg_next_f32();
    /* force amax lanes at edges on every VA row */
    for (int h = 0; h < HQ; h++) { qraw[0][h * HD + 0] = 1.5f; qraw[0][h * HD + 127] = -1.5f; }
    for (int t = 0; t < NT; t++) for (int h = 0; h < HK; h++) {
        kraw[0][(t * HK + h) * HD + 0] = 1.5f; kraw[0][(t * HK + h) * HD + 127] = -1.5f;
        vraw[(t * HK + h) * HD + 0] = 1.5f; vraw[(t * HK + h) * HD + 127] = -1.5f;
    }
    memcpy(qraw[1], qraw[0], sizeof qraw[0]); memcpy(kraw[1], kraw[0], sizeof kraw[0]);
    memcpy(qraw[2], qraw[0], sizeof qraw[0]); memcpy(kraw[2], kraw[0], sizeof kraw[0]);
    for (int i = 0; i < HD; i++) { qraw[1][0 * HD + i] *= 0.001f; qraw[1][15 * HD + i] *= 0.001f; }
    for (int t = 0; t < NT; t++) for (int i = 0; i < HD; i++) { kraw[1][(t * HK + 0) * HD + i] *= 0.001f; kraw[1][(t * HK + 7) * HD + i] *= 0.001f; }
    memset(&qraw[2][1 * HD], 0, HD * sizeof(float));
    for (int t = 0; t < NT; t++) memset(&kraw[2][(t * HK + 1) * HD], 0, HD * sizeof(float));
    for (int v = 0; v < 3; v++) {
        if (!all_finite_f(qraw[v], HQ * HD) || !all_finite_f(kraw[v], NT * HK * HD)) return stop2("generated_finite", VNAMES[v]);
    }
    if (!all_finite_f(vraw, NT * HK * HD)) return stop2("generated_finite", "vraw");
    printf("SC3J3_GEN finite=1 va_amax_q=%.9g vt_q0_amax=%.9g vz_q1_ss=%.17g\n",
           maxabs_f(qraw[0], HQ * HD), maxabs_f(&qraw[1][0], HD), ss_seq_d(&qraw[2][HD]));
    /* JN-R13: non-finite input refusal (builder generation gate) */
    {
        float badrow[HD]; memcpy(badrow, qraw[0], sizeof badrow); badrow[0] = NAN;
        float nanrow[HD]; for (int i = 0; i < HD; i++) nanrow[i] = NAN;
        int r1 = validate_rows_finite(badrow, HD), r2 = validate_rows_finite(nanrow, HD);
        int ok = (r1 == 0 && r2 == 0); if (!ok) neg_fail = 1;
        printf("SC3J3_NEG id=JN-R13 what=nonfinite_nan_lane_and_all_nan_row_refused nan_lane_refused=%d all_nan_refused=%d %s\n",
               r1 == 0, r2 == 0, ok ? "SEPARATED" : "FAIL");
    }
    /* ---- meta.txt ---- */
    char metapath[1024]; snprintf(metapath, sizeof metapath, "%s/meta.txt", outdir);
    FILE *mf = fopen(metapath, "wx");
    if (!mf) return stop2("meta_open", metapath);
    fprintf(mf, "pin_eps_bits=0x%08x\npin_theta_bits=0x%08x\ncensus_eps=%.17g\n", EPS_BITS, THETA_BITS, census_eps);
    fprintf(mf, "pack_offset_k=%llu\npack_offset_q=%llu\narena_diff=%llu\n", (unsigned long long)OFF_K, (unsigned long long)OFF_Q, (unsigned long long)ARENA_DIFF);
    fprintf(mf, "fnv_k=%016llx\nfnv_q=%016llx\n", (unsigned long long)fnv1a64(rawk, 512), (unsigned long long)fnv1a64(rawq, 512));
    fprintf(mf, "seed=0x%016llx\nheads=16 kv=8 hd=128\n", (unsigned long long)LCG_SEED);
    fprintf(mf, "tpos=%d,%d,%d,%d,%d,%d\nppos=%d,%d,%d,%d,%d\n", TPOS[0], TPOS[1], TPOS[2], TPOS[3], TPOS[4], TPOS[5], PPOS[0], PPOS[1], PPOS[2], PPOS[3], PPOS[4]);
    /* ---- stages: double truth + float arm, dumps, G-J3-2 gates ---- */
    for (int v = 0; v < 3; v++) {
        for (int pi = 0; pi < NP; pi++) {
            int p = PPOS[pi]; int ti = t_index_of_pos(p);
            char stage[160], nm[160];
            for (int h = 0; h < HQ; h++) {
                const float *x = &qraw[v][h * HD];
                norm_row_d(x, gamma_q, eps_d_glob, &qnorm_d[v][pi][h * HD]);
                rope_row_d(&qnorm_d[v][pi][h * HD], p, 1000000.0, 0, &qpost_d[v][pi][h * HD]);
                norm_row_f(x, gamma_q, eps_f_glob, &qnorm_f[v][pi][h * HD]);
                rope_row_f(&qnorm_f[v][pi][h * HD], p, &qpost_f[v][pi][h * HD]);
                double ss = ss_seq_d(x);
                fprintf(mf, "ss vec=%s pos=%d kind=q head=%d ss=%.17g inv_d=%.17g inv_f=%.17g\n", VNAMES[v], p, h, ss, 1.0 / sqrt(ss / (double)HD + eps_d_glob), (double)inv_f(x, eps_f_glob));
            }
            for (int h = 0; h < HK; h++) {
                const float *x = &kraw[v][(ti * HK + h) * HD];
                norm_row_d(x, gamma_k, eps_d_glob, &knorm_d[v][pi][h * HD]);
                rope_row_d(&knorm_d[v][pi][h * HD], p, 1000000.0, 0, &kpost_d[v][pi][h * HD]);
                norm_row_f(x, gamma_k, eps_f_glob, &knorm_f[v][pi][h * HD]);
                rope_row_f(&knorm_f[v][pi][h * HD], p, &kpost_f[v][pi][h * HD]);
                double ss = ss_seq_d(x);
                fprintf(mf, "ss vec=%s pos=%d kind=k head=%d ss=%.17g inv_d=%.17g inv_f=%.17g\n", VNAMES[v], p, h, ss, 1.0 / sqrt(ss / (double)HD + eps_d_glob), (double)inv_f(x, eps_f_glob));
            }
            snprintf(nm, sizeof nm, "%s_p%d_qnorm_d.f64", VNAMES[v], p); if (write_file(outdir, nm, qnorm_d[v][pi], HQ * HD * sizeof(double))) { fclose(mf); return 3; }
            snprintf(nm, sizeof nm, "%s_p%d_qpost_d.f64", VNAMES[v], p); if (write_file(outdir, nm, qpost_d[v][pi], HQ * HD * sizeof(double))) { fclose(mf); return 3; }
            snprintf(nm, sizeof nm, "%s_p%d_knorm_d.f64", VNAMES[v], p); if (write_file(outdir, nm, knorm_d[v][pi], HK * HD * sizeof(double))) { fclose(mf); return 3; }
            snprintf(nm, sizeof nm, "%s_p%d_kpost_d.f64", VNAMES[v], p); if (write_file(outdir, nm, kpost_d[v][pi], HK * HD * sizeof(double))) { fclose(mf); return 3; }
            snprintf(nm, sizeof nm, "%s_p%d_qnorm_f.f32", VNAMES[v], p); if (write_file(outdir, nm, qnorm_f[v][pi], HQ * HD * sizeof(float))) { fclose(mf); return 3; }
            snprintf(nm, sizeof nm, "%s_p%d_qpost_f.f32", VNAMES[v], p); if (write_file(outdir, nm, qpost_f[v][pi], HQ * HD * sizeof(float))) { fclose(mf); return 3; }
            snprintf(nm, sizeof nm, "%s_p%d_knorm_f.f32", VNAMES[v], p); if (write_file(outdir, nm, knorm_f[v][pi], HK * HD * sizeof(float))) { fclose(mf); return 3; }
            snprintf(nm, sizeof nm, "%s_p%d_kpost_f.f32", VNAMES[v], p); if (write_file(outdir, nm, kpost_f[v][pi], HK * HD * sizeof(float))) { fclose(mf); return 3; }
            snprintf(stage, sizeof stage, "%s_p%d_qnorm", VNAMES[v], p);
            report_gate("G-J3-2", stage, diff_f_d(qnorm_f[v][pi], qnorm_d[v][pi], HQ * HD), maxabs_d(qnorm_d[v][pi], HQ * HD), 1e-5, cosine_fd(qnorm_f[v][pi], qnorm_d[v][pi], HQ * HD), 0.999999);
            snprintf(stage, sizeof stage, "%s_p%d_qpost", VNAMES[v], p);
            report_gate("G-J3-2", stage, diff_f_d(qpost_f[v][pi], qpost_d[v][pi], HQ * HD), maxabs_d(qpost_d[v][pi], HQ * HD), 1e-5, cosine_fd(qpost_f[v][pi], qpost_d[v][pi], HQ * HD), 0.999999);
            snprintf(stage, sizeof stage, "%s_p%d_knorm", VNAMES[v], p);
            report_gate("G-J3-2", stage, diff_f_d(knorm_f[v][pi], knorm_d[v][pi], HK * HD), maxabs_d(knorm_d[v][pi], HK * HD), 1e-5, cosine_fd(knorm_f[v][pi], knorm_d[v][pi], HK * HD), 0.999999);
            snprintf(stage, sizeof stage, "%s_p%d_kpost", VNAMES[v], p);
            report_gate("G-J3-2", stage, diff_f_d(kpost_f[v][pi], kpost_d[v][pi], HK * HD), maxabs_d(kpost_d[v][pi], HK * HD), 1e-5, cosine_fd(kpost_f[v][pi], kpost_d[v][pi], HK * HD), 0.999999);
            /* pos0 exactness: ACTUAL memcmp gates for q/k x double/f32 normed vs postrope,
               all three vectors; numeric diff AND bit equality AND signed-zero mismatch
               (a signed-zero-only difference is a FAIL, not numeric equality). */
            if (p == 0) {
                size_t nq = HQ * HD, nk = HK * HD;
                double obsq = diff_d_d(qnorm_d[v][pi], qpost_d[v][pi], nq);
                double obsk = diff_d_d(knorm_d[v][pi], kpost_d[v][pi], nk);
                double obsqf = diff_f_f(qnorm_f[v][pi], qpost_f[v][pi], nq);
                double obskf = diff_f_f(knorm_f[v][pi], kpost_f[v][pi], nk);
                int bit_qd = memcmp(qnorm_d[v][pi], qpost_d[v][pi], nq * sizeof(double)) == 0;
                int bit_kd = memcmp(knorm_d[v][pi], kpost_d[v][pi], nk * sizeof(double)) == 0;
                int bit_qf = memcmp(qnorm_f[v][pi], qpost_f[v][pi], nq * sizeof(float)) == 0;
                int bit_kf = memcmp(knorm_f[v][pi], kpost_f[v][pi], nk * sizeof(float)) == 0;
                size_t sz_qd = signed_zero_mismatch_d(qnorm_d[v][pi], qpost_d[v][pi], nq);
                size_t sz_kd = signed_zero_mismatch_d(knorm_d[v][pi], kpost_d[v][pi], nk);
                size_t sz_qf = signed_zero_mismatch_f(qnorm_f[v][pi], qpost_f[v][pi], nq);
                size_t sz_kf = signed_zero_mismatch_f(knorm_f[v][pi], kpost_f[v][pi], nk);
                size_t bd_qd = byte_diff_count(qnorm_d[v][pi], qpost_d[v][pi], nq * sizeof(double));
                size_t bd_kd = byte_diff_count(knorm_d[v][pi], kpost_d[v][pi], nk * sizeof(double));
                size_t bd_qf = byte_diff_count(qnorm_f[v][pi], qpost_f[v][pi], nq * sizeof(float));
                size_t bd_kf = byte_diff_count(knorm_f[v][pi], kpost_f[v][pi], nk * sizeof(float));
                int ok = bit_qd && bit_kd && bit_qf && bit_kf &&
                         obsq == 0.0 && obsk == 0.0 && obsqf == 0.0 && obskf == 0.0 &&
                         sz_qd == 0 && sz_kd == 0 && sz_qf == 0 && sz_kf == 0;
                if (!ok) gate_fail = 1;
                printf("SC3J3_PIN pos0_exact vec=%s q_maxabs_d=%.17g k_maxabs_d=%.17g q_maxabs_f=%.17g k_maxabs_f=%.17g q_memcmp_d=%d k_memcmp_d=%d q_memcmp_f=%d k_memcmp_f=%d q_signed_zero_d=%zu k_signed_zero_d=%zu q_signed_zero_f=%zu k_signed_zero_f=%zu q_bytes_diff_d=%zu k_bytes_diff_d=%zu q_bytes_diff_f=%zu k_bytes_diff_f=%zu %s\n",
                       VNAMES[v], obsq, obsk, obsqf, obskf, bit_qd, bit_kd, bit_qf, bit_kf,
                       sz_qd, sz_kd, sz_qf, sz_kf, bd_qd, bd_kd, bd_qf, bd_kf, ok ? "PASS" : "FAIL");
                /* JN-R14: exercise signed-zero-only mismatch negative on VZ zero heads
                   q1/k1 lane 0. Numeric diff stays 0 but memcmp MUST detect and gate FAIL. */
                if (v == 2) {
                    static double qbad_d[HQ * HD], kbad_d[HK * HD];
                    static float qbad_f[HQ * HD], kbad_f[HK * HD];
                    memcpy(qbad_d, qpost_d[2][0], sizeof qbad_d);
                    memcpy(kbad_d, kpost_d[2][0], sizeof kbad_d);
                    memcpy(qbad_f, qpost_f[2][0], sizeof qbad_f);
                    memcpy(kbad_f, kpost_f[2][0], sizeof kbad_f);
                    uint64_t negz_d = 0x8000000000000000ULL;
                    uint32_t negz_f = 0x80000000u;
                    memcpy(&qbad_d[1 * HD + 0], &negz_d, 8);
                    memcpy(&kbad_d[1 * HD + 0], &negz_d, 8);
                    memcpy(&qbad_f[1 * HD + 0], &negz_f, 4);
                    memcpy(&kbad_f[1 * HD + 0], &negz_f, 4);
                    int det_qd = memcmp(qbad_d, qnorm_d[2][0], nq * sizeof(double)) != 0 &&
                                 signed_zero_mismatch_d(qbad_d, qnorm_d[2][0], nq) == 1 &&
                                 diff_d_d(qbad_d, qnorm_d[2][0], nq) == 0.0;
                    int det_kd = memcmp(kbad_d, knorm_d[2][0], nk * sizeof(double)) != 0 &&
                                 signed_zero_mismatch_d(kbad_d, knorm_d[2][0], nk) == 1 &&
                                 diff_d_d(kbad_d, knorm_d[2][0], nk) == 0.0;
                    int det_qf = memcmp(qbad_f, qnorm_f[2][0], nq * sizeof(float)) != 0 &&
                                 signed_zero_mismatch_f(qbad_f, qnorm_f[2][0], nq) == 1 &&
                                 diff_f_f(qbad_f, qnorm_f[2][0], nq) == 0.0;
                    int det_kf = memcmp(kbad_f, knorm_f[2][0], nk * sizeof(float)) != 0 &&
                                 signed_zero_mismatch_f(kbad_f, knorm_f[2][0], nk) == 1 &&
                                 diff_f_f(kbad_f, knorm_f[2][0], nk) == 0.0;
                    int det_ok = det_qd && det_kd && det_qf && det_kf;
                    if (!det_ok) neg_fail = 1;
                    printf("SC3J3_NEG id=JN-R14_pos0_memcmp_selftest what=signed_zero_only_lane_vz_q1_k1_q_double_k_double_q_f32_k_f32 q_memcmp_detected=%d k_memcmp_detected=%d q_memcmp_detected_f=%d k_memcmp_detected_f=%d numeric_diff_all_zero=1 gate_would_fail=1 %s expected=FAIL_LOUDLY\n",
                           det_qd, det_kd, det_qf, det_kf, det_ok ? "SEPARATED" : "VACUOUS_OR_NOT_DETECTED");
                }
            }
            /* named evidence lines (heads/lanes) */
            if (v == 0) {
                static const int lanes[6] = {0, 1, 63, 64, 65, 127};
                static const int qh[4] = {0, 1, 2, 15};
                for (int hi = 0; hi < 4; hi++) for (int li = 0; li < 6; li++) {
                    int h = qh[hi], l = lanes[li];
                    printf("SC3J3_NAMED vec=va pos=%d head=q%d lane=%d qnorm_d=%.17g qpost_d=%.17g\n", p, h, l, qnorm_d[v][pi][h * HD + l], qpost_d[v][pi][h * HD + l]);
                }
                static const int kh[2] = {0, 7};
                for (int hi = 0; hi < 2; hi++) for (int li = 0; li < 6; li++) {
                    int h = kh[hi], l = lanes[li];
                    printf("SC3J3_NAMED vec=va pos=%d head=k%d lane=%d knorm_d=%.17g kpost_d=%.17g\n", p, h, l, knorm_d[v][pi][h * HD + l], kpost_d[v][pi][h * HD + l]);
                }
            }
        }
        char nm[128];
        snprintf(nm, sizeof nm, "%s_qraw.f32", VNAMES[v]); if (write_file(outdir, nm, qraw[v], HQ * HD * sizeof(float))) { fclose(mf); return 3; }
        snprintf(nm, sizeof nm, "%s_kraw.f32", VNAMES[v]); if (write_file(outdir, nm, kraw[v], NT * HK * HD * sizeof(float))) { fclose(mf); return 3; }
    }
    fclose(mf);
    if (write_file(outdir, "gamma_q.f32", gamma_q, 512)) return 3;
    if (write_file(outdir, "gamma_k.f32", gamma_k, 512)) return 3;
    if (write_file(outdir, "va_vraw.f32", vraw, NT * HK * HD * sizeof(float))) return 3;
    /* ---- grouped attention G1 (t0..3,qp3) G2 (t0,16,127,qp127) VA ---- */
    double scale_d = 1.0 / sqrt((double)HD);
    float scale_f = 1.0f / sqrtf((float)HD);
    struct { int qp; int tlist[4]; int nt; const char *name; } groups[2] = {{3, {0,1,2,3}, 4, "g1"}, {127, {0,16,127,0}, 3, "g2"}};
    static double gscores_d[2][HQ * 4], gout_d[2][HQ * HD];
    static float gscores_f[2][HQ * 4], gout_f[2][HQ * HD];
    static double spack_d[2][HQ * 4]; static float spack_f[2][HQ * 4];
    for (int gi = 0; gi < 2; gi++) {
        int qp = groups[gi].qp; int qpi = -1; for (int i = 0; i < NP; i++) if (PPOS[i] == qp) qpi = i;
        int nt = groups[gi].nt;
        /* K postrope own-t, VA double+float (recompute from kraw rows) */
        static double kp_d[4][HK * HD]; static float kp_f[4][HK * HD];
        for (int t = 0; t < nt; t++) {
            int tpos = groups[gi].tlist[t]; int ti = t_index_of_pos(tpos);
            for (int h = 0; h < HK; h++) {
                const float *x = &kraw[0][(ti * HK + h) * HD];
                double nd[HD], fdummy[HD]; (void)fdummy;
                norm_row_d(x, gamma_k, eps_d_glob, nd); rope_row_d(nd, tpos, 1000000.0, 0, &kp_d[t][h * HD]);
                float nf[HD]; norm_row_f(x, gamma_k, eps_f_glob, nf); rope_row_f(nf, tpos, &kp_f[t][h * HD]);
            }
        }
        for (int h = 0; h < HQ; h++) {
            int kv = h / 2;
            for (int t = 0; t < nt; t++) {
                double dot = 0; for (int i = 0; i < HD; i++) dot += qpost_d[0][qpi][h * HD + i] * kp_d[t][kv * HD + i];
                gscores_d[gi][h * 4 + t] = dot * scale_d;
                float dotf = 0.0f; for (int i = 0; i < HD; i++) dotf += qpost_f[0][qpi][h * HD + i] * kp_f[t][kv * HD + i];
                gscores_f[gi][h * 4 + t] = dotf * scale_f;
            }
            /* double softmax */
            double m = gscores_d[gi][h * 4]; for (int t = 1; t < nt; t++) if (gscores_d[gi][h * 4 + t] > m) m = gscores_d[gi][h * 4 + t];
            double w[4], den = 0; for (int t = 0; t < nt; t++) { w[t] = exp(gscores_d[gi][h * 4 + t] - m); den += w[t]; }
            for (int t = 0; t < nt; t++) w[t] = w[t] / den;
            for (int i = 0; i < HD; i++) { double o = 0; for (int t = 0; t < nt; t++) { int ti = t_index_of_pos(groups[gi].tlist[t]); o += w[t] * (double)vraw[(ti * HK + kv) * HD + i]; } gout_d[gi][h * HD + i] = o; }
            /* float softmax (straightforward form) */
            float mf = gscores_f[gi][h * 4]; for (int t = 1; t < nt; t++) if (gscores_f[gi][h * 4 + t] > mf) mf = gscores_f[gi][h * 4 + t];
            float wf[4], denf = 0.0f; for (int t = 0; t < nt; t++) { wf[t] = expf(gscores_f[gi][h * 4 + t] - mf); denf += wf[t]; }
            for (int t = 0; t < nt; t++) wf[t] = wf[t] / denf;
            for (int i = 0; i < HD; i++) { float o = 0.0f; for (int t = 0; t < nt; t++) { int ti = t_index_of_pos(groups[gi].tlist[t]); o += wf[t] * vraw[(ti * HK + kv) * HD + i]; } gout_f[gi][h * HD + i] = o; }
            printf("SC3J3_NAMED group=%s head=q%d kv=%d score_t0_d=%.17g out_lane0_d=%.17g out_lane127_d=%.17g\n",
                   groups[gi].name, h, kv, gscores_d[gi][h * 4 + 0], gout_d[gi][h * HD + 0], gout_d[gi][h * HD + 127]);
        }
        /* internal scores arrays use stride 4/head; pack contiguous nt/head for dump+gate */
        for (int h = 0; h < HQ; h++) for (int t = 0; t < nt; t++) { spack_d[gi][h * nt + t] = gscores_d[gi][h * 4 + t]; spack_f[gi][h * nt + t] = gscores_f[gi][h * 4 + t]; }
        char nm[128];
        snprintf(nm, sizeof nm, "%s_scores_d.f64", groups[gi].name); if (write_file(outdir, nm, spack_d[gi], HQ * nt * sizeof(double))) return 3;
        snprintf(nm, sizeof nm, "%s_out_d.f64", groups[gi].name); if (write_file(outdir, nm, gout_d[gi], HQ * HD * sizeof(double))) return 3;
        snprintf(nm, sizeof nm, "%s_scores_f.f32", groups[gi].name); if (write_file(outdir, nm, spack_f[gi], HQ * nt * sizeof(float))) return 3;
        snprintf(nm, sizeof nm, "%s_out_f.f32", groups[gi].name); if (write_file(outdir, nm, gout_f[gi], HQ * HD * sizeof(float))) return 3;
        char stage[128];
        snprintf(stage, sizeof stage, "%s_scores", groups[gi].name);
        report_gate("G-J3-2", stage, diff_f_d(spack_f[gi], spack_d[gi], HQ * nt), maxabs_d(spack_d[gi], HQ * nt), 1e-5, cosine_fd(spack_f[gi], spack_d[gi], HQ * nt), 0.999999);
        /* audit: packed max source for scores */
        int smax_i = 0; double smax = 0;
        for (int i = 0; i < HQ * nt; i++) { double a = fabs(spack_d[gi][i]); if (a > smax) { smax = a; smax_i = i; } }
        printf("SC3J3_AUDIT group=%s scores packed_n=%d packed_maxabs=%.12g argmax_packed_idx=%d argmax_head=%d argmax_t=%d argmax_score=%.17g tol=%.12g\n",
               groups[gi].name, HQ * nt, smax, smax_i, smax_i / nt, smax_i % nt, spack_d[gi][smax_i], 1e-5 * smax);
        snprintf(stage, sizeof stage, "%s_attn_out", groups[gi].name);
        report_gate("G-J3-3", stage, diff_f_d(gout_f[gi], gout_d[gi], HQ * HD), maxabs_d(gout_d[gi], HQ * HD), 1e-4, cosine_fd(gout_f[gi], gout_d[gi], HQ * HD), 0.99999);
        int omax_i = 0; double omax = 0;
        for (int i = 0; i < HQ * HD; i++) { double a = fabs(gout_d[gi][i]); if (a > omax) { omax = a; omax_i = i; } }
        printf("SC3J3_AUDIT group=%s attn_out n=%d maxabs_ref=%.17g argmax_head=%d argmax_lane=%d argmax_val=%.17g tol=%.17g\n",
               groups[gi].name, HQ * HD, omax, omax_i / HD, omax_i % HD, gout_d[gi][omax_i], 1e-4 * omax);
    }
    /* ---- negatives JN-R1..R12 (R13 above) ---- */
    double eps_wrong_d = (double)f32_of_bits(bits_of_f32(1e-5f));
    printf("SC3J3_NEGPIN eps_wrong_mutant_bits=0x%08x eps_wrong_d=%.17g\n", bits_of_f32(1e-5f), eps_wrong_d);
    static double mutd[HQ * HD];
    /* R1 interleaved, R2 theta=1e4, R3 rope-before-norm : max over p>=1 VA q+k postrope */
    for (int mode = 0; mode < 3; mode++) {
        double worst_q = 0, worst_k = 0;
        for (int pi = 0; pi < NP; pi++) {
            int p = PPOS[pi]; if (p == 0) continue;
            for (int h = 0; h < HQ; h++) {
                double out[HD];
                if (mode == 0) rope_row_d(&qnorm_d[0][pi][h * HD], p, 1000000.0, 1, out);
                else if (mode == 1) rope_row_d(&qnorm_d[0][pi][h * HD], p, 10000.0, 0, out);
                else { double rd[HD], raw_d[HD]; for (int i = 0; i < HD; i++) raw_d[i] = (double)qraw[0][h * HD + i]; rope_row_d(raw_d, p, 1000000.0, 0, rd); norm_row_d_raw(rd, gamma_q, eps_d_glob, out); }
                for (int i = 0; i < HD; i++) { double dd = fabs(out[i] - qpost_d[0][pi][h * HD + i]); if (dd > worst_q) worst_q = dd; }
            }
            for (int h = 0; h < HK; h++) {
                double out[HD];
                if (mode == 0) rope_row_d(&knorm_d[0][pi][h * HD], p, 1000000.0, 1, out);
                else if (mode == 1) rope_row_d(&knorm_d[0][pi][h * HD], p, 10000.0, 0, out);
                else { double rd[HD], raw_d[HD]; for (int i = 0; i < HD; i++) raw_d[i] = (double)kraw[0][(t_index_of_pos(p) * HK + h) * HD + i]; rope_row_d(raw_d, p, 1000000.0, 0, rd); norm_row_d_raw(rd, gamma_k, eps_d_glob, out); }
                for (int i = 0; i < HD; i++) { double dd = fabs(out[i] - kpost_d[0][pi][h * HD + i]); if (dd > worst_k) worst_k = dd; }
            }
        }
        /* tol: use smallest tol among p>=1 (most stringent) for honest sep */
        double tolq = 1e300, tolk = 1e300;
        for (int pi = 0; pi < NP; pi++) { int p = PPOS[pi]; if (!p) continue; double a = 1e-5 * maxabs_d(qpost_d[0][pi], HQ * HD), b = 1e-5 * maxabs_d(kpost_d[0][pi], HK * HD); if (a < tolq) tolq = a; if (b < tolk) tolk = b; }
        const char *id = mode == 0 ? "JN-R1" : mode == 1 ? "JN-R2" : "JN-R3";
        const char *what = mode == 0 ? "interleaved_NORMAL_pairing_va_pge1" : mode == 1 ? "theta_1e4_va_pge1" : "rope_before_norm_va_pge1";
        printf("SC3J3_NEGDETAIL id=%s p0_is_identity_non_evidence=1\n", id);
        report_neg(id, what, worst_q, tolq);
        char wk[160]; snprintf(wk, sizeof wk, "%s_k", what); report_neg(id, wk, worst_k, tolk);
    }
    /* R4 full-2048 RMSNorm for Q */
    {
        double ss = 0; for (int i = 0; i < HQ * HD; i++) { double v = (double)qraw[0][i]; ss += v * v; }
        double invg = 1.0 / sqrt(ss / 2048.0 + eps_d_glob);
        for (int h = 0; h < HQ; h++) for (int i = 0; i < HD; i++) mutd[h * HD + i] = ((double)qraw[0][h * HD + i] * invg) * (double)gamma_q[i];
        double obs = diff_d_d(mutd, qnorm_d[0][1], HQ * HD);
        report_neg("JN-R4", "full2048_rmsnorm_q_va", obs, 1e-5 * maxabs_d(qnorm_d[0][1], HQ * HD));
    }
    /* R5 eps mutant on VT tiny heads; recorded sub-tol on VA */
    {
        int idxq[256], nik = 0; double obs = 0;
        for (int h = 0; h < 2; h++) { int head = h == 0 ? 0 : 15; double out[HD]; norm_row_d(&qraw[1][head * HD], gamma_q, eps_wrong_d, out); for (int i = 0; i < HD; i++) { double dd = fabs(out[i] - qnorm_d[1][1][head * HD + i]); if (dd > obs) obs = dd; } }
        (void)idxq; (void)nik;
        double tol = 1e-5 * maxabs_d(qnorm_d[1][1], HQ * HD);
        report_neg("JN-R5", "eps_1e-5f_vt_tiny_q0_q15", obs, tol);
        double obsva = 0; double out2[HD];
        for (int h = 0; h < HQ; h++) { norm_row_d(&qraw[0][h * HD], gamma_q, eps_wrong_d, out2); for (int i = 0; i < HD; i++) { double dd = fabs(out2[i] - qnorm_d[0][1][h * HD + i]); if (dd > obsva) obsva = dd; } }
        double tolva = 1e-5 * maxabs_d(qnorm_d[0][1], HQ * HD);
        printf("SC3J3_NEGDETAIL id=JN-R5 what=eps_1e-5f_on_va_recorded_not_gated maxabs=%.12g tol=%.12g sub_tol=%d\n", obsva, tolva, obsva <= tolva);
    }
    /* R6 gamma swap + gamma shift-by-one */
    {
        double obs = 0;
        for (int h = 0; h < HQ; h++) { norm_row_d(&qraw[0][h * HD], gamma_k, eps_d_glob, &mutd[h * HD]); }
        obs = diff_d_d(mutd, qnorm_d[0][1], HQ * HD);
        report_neg("JN-R6", "gamma_q_times_k_swap_qnorm_va", obs, 1e-5 * maxabs_d(qnorm_d[0][1], HQ * HD));
        float gshift[HD]; for (int i = 0; i < HD; i++) gshift[i] = gamma_q[(i + 1) % HD];
        for (int h = 0; h < HQ; h++) norm_row_d(&qraw[0][h * HD], gshift, eps_d_glob, &mutd[h * HD]);
        obs = diff_d_d(mutd, qnorm_d[0][1], HQ * HD);
        report_neg("JN-R6", "gamma_shift_by_one_lane_qnorm_va", obs, 1e-5 * maxabs_d(qnorm_d[0][1], HQ * HD));
    }
    /* grouped mutant scores helper input: recompute G1 Kpost own-t into local arrays */
    static double kp1_d[4][HK * HD];
    for (int t = 0; t < 4; t++) for (int h = 0; h < HK; h++) { double nd[HD]; norm_row_d(&kraw[0][(t * HK + h) * HD], gamma_k, eps_d_glob, nd); rope_row_d(nd, t, 1000000.0, 0, &kp1_d[t][h * HD]); }
    int qpi3 = 2; /* PPOS[2]=3 */
    double g1tol = 1e-5 * maxabs_d(gscores_d[0], HQ * 4);
    /* R7 grouping mutants (two contract formulas; note identity) */
    {
        double obs1 = 0, obs2 = 0;
        for (int h = 0; h < HQ; h++) {
            int kv1 = h % 8; int kv2 = ((h - 8) % 8 + 8) % 8;
            for (int t = 0; t < 4; t++) {
                double d1 = 0, d2 = 0;
                for (int i = 0; i < HD; i++) { d1 += qpost_d[0][qpi3][h * HD + i] * kp1_d[t][kv1 * HD + i]; d2 += qpost_d[0][qpi3][h * HD + i] * kp1_d[t][kv2 * HD + i]; }
                double dd1 = fabs(d1 * scale_d - gscores_d[0][h * 4 + t]); if (dd1 > obs1) obs1 = dd1;
                double dd2 = fabs(d2 * scale_d - gscores_d[0][h * 4 + t]); if (dd2 > obs2) obs2 = dd2;
            }
        }
        report_neg("JN-R7", "grouping_kv_eq_q_mod8_g1", obs1, g1tol);
        report_neg("JN-R7", "grouping_kv_eq_qminus8_mod8_g1_identical_formula", obs2, g1tol);
        printf("SC3J3_NEGDETAIL id=JN-R7 note=q_mod8_and_qminus8_mod8_are_mathematically_identical_for_q_in_0_15\n");
    }
    /* R8 scale omitted / doubled */
    {
        double obso = 0, obsd = 0;
        for (int h = 0; h < HQ; h++) { int kv = h / 2; for (int t = 0; t < 4; t++) { double dot = 0; for (int i = 0; i < HD; i++) dot += qpost_d[0][qpi3][h * HD + i] * kp1_d[t][kv * HD + i]; double a = fabs(dot - gscores_d[0][h * 4 + t]); if (a > obso) obso = a; double b = fabs(dot * scale_d * scale_d - gscores_d[0][h * 4 + t]); if (b > obsd) obsd = b; } }
        report_neg("JN-R8", "scale_omitted_g1_scores", obso, g1tol);
        report_neg("JN-R8", "scale_doubled_g1_scores", obsd, g1tol);
    }
    /* R9 V mutated (roped only; normed+roped) */
    {
        double obsr = 0, obsnr = 0;
        double outtol = 1e-4 * maxabs_d(gout_d[0], HQ * HD);
        for (int h = 0; h < HQ; h++) {
            int kv = h / 2; double m = gscores_d[0][h * 4]; for (int t = 1; t < 4; t++) if (gscores_d[0][h * 4 + t] > m) m = gscores_d[0][h * 4 + t];
            double w[4], den = 0; for (int t = 0; t < 4; t++) { w[t] = exp(gscores_d[0][h * 4 + t] - m); den += w[t]; } for (int t = 0; t < 4; t++) w[t] /= den;
            for (int i = 0; i < HD; i++) {
                double orr = 0, onr = 0;
                for (int t = 0; t < 4; t++) {
                    double vraw_d[HD]; for (int j = 0; j < HD; j++) vraw_d[j] = (double)vraw[(t * HK + kv) * HD + j];
                    double vr[HD]; rope_row_d(vraw_d, t, 1000000.0, 0, vr);
                    double nd[HD], vnr[HD]; norm_row_d(&vraw[(t * HK + kv) * HD], gamma_k, eps_d_glob, nd); rope_row_d(nd, t, 1000000.0, 0, vnr);
                    orr += w[t] * vr[i]; onr += w[t] * vnr[i];
                }
                double a = fabs(orr - gout_d[0][h * HD + i]); if (a > obsr) obsr = a;
                double b = fabs(onr - gout_d[0][h * HD + i]); if (b > obsnr) obsnr = b;
            }
        }
        report_neg("JN-R9", "v_roped_g1_attn_out", obsr, outtol);
        report_neg("JN-R9", "v_normed_and_roped_g1_attn_out", obsnr, outtol);
    }
    /* R10 K roped at query p */
    {
        double obs1 = 0;
        for (int h = 0; h < HQ; h++) { int kv = h / 2; for (int t = 0; t < 4; t++) { double nd[HD], km[HD]; norm_row_d(&kraw[0][(t * HK + kv) * HD], gamma_k, eps_d_glob, nd); rope_row_d(nd, 3, 1000000.0, 0, km); double dot = 0; for (int i = 0; i < HD; i++) dot += qpost_d[0][qpi3][h * HD + i] * km[i]; double dd = fabs(dot * scale_d - gscores_d[0][h * 4 + t]); if (dd > obs1) obs1 = dd; } }
        report_neg("JN-R10", "k_roped_at_query_p3_g1_scores", obs1, g1tol);
        /* G2 query 127 */
        int qpi127 = 4; static double kp2_d[3][HK * HD]; int t2[3] = {0, 16, 127};
        for (int t = 0; t < 3; t++) { int ti = t_index_of_pos(t2[t]); for (int h = 0; h < HK; h++) { double nd[HD]; norm_row_d(&kraw[0][(ti * HK + h) * HD], gamma_k, eps_d_glob, nd); rope_row_d(nd, t2[t], 1000000.0, 0, &kp2_d[t][h * HD]); } }
        double obs2 = 0; double g2max = 0; for (int i = 0; i < HQ * 3; i++) { double a = fabs(spack_d[1][i]); if (a > g2max) g2max = a; } double g2tol = 1e-5 * g2max;
        for (int h = 0; h < HQ; h++) { int kv = h / 2; for (int t = 0; t < 3; t++) { int ti = t_index_of_pos(t2[t]); double nd[HD], km[HD]; norm_row_d(&kraw[0][(ti * HK + kv) * HD], gamma_k, eps_d_glob, nd); rope_row_d(nd, 127, 1000000.0, 0, km); double dot = 0; for (int i = 0; i < HD; i++) dot += qpost_d[0][qpi127][h * HD + i] * km[i]; double dd = fabs(dot * scale_d - gscores_d[1][h * 4 + t]); if (dd > obs2) obs2 = dd; } }
        report_neg("JN-R10", "k_roped_at_query_p127_g2_scores", obs2, g2tol);
        (void)kp2_d;
    }
    /* R11 selftrig reported only */
    {
        int poss[2] = {16, 127}; int pis[2] = {3, 4};
        for (int j = 0; j < 2; j++) {
            static float sp[HQ * HD];
            for (int h = 0; h < HQ; h++) rope_row_selftrig_stub(&qnorm_f[0][pis[j]][h * HD], poss[j], &sp[h * HD]);
            double obs = diff_f_d(sp, qpost_d[0][pis[j]], HQ * HD);
            double cs = cosine_fd(sp, qpost_d[0][pis[j]], HQ * HD);
            printf("SC3J3_NEG id=JN-R11 what=selftrig_substituted_for_table_p%d arm=selftrig_non_golden maxabs=%.12g cos=%.12g reported_only=1 never_in_pass_conjunction=1\n", poss[j], obs, cs);
        }
    }
    /* R12 zero heads through float arm */
    {
        float *x = &qraw[2][1 * HD];
        float invf = inv_f(x, eps_f_glob);
        double invd = 1.0 / sqrt(ss_seq_d(x) / (double)HD + eps_d_glob);
        int zq_d = 1, zq_f = 1, zk_d = 1, zk_f = 1;
        for (int i = 0; i < HD; i++) { if (qnorm_d[2][1][1 * HD + i] != 0.0 || qpost_d[2][1][1 * HD + i] != 0.0) zq_d = 0; if (qnorm_f[2][1][1 * HD + i] != 0.0f || qpost_f[2][1][1 * HD + i] != 0.0f) zq_f = 0; }
        for (int i = 0; i < HD; i++) { if (knorm_d[2][1][1 * HD + i] != 0.0 || kpost_d[2][1][1 * HD + i] != 0.0) zk_d = 0; if (knorm_f[2][1][1 * HD + i] != 0.0f || kpost_f[2][1][1 * HD + i] != 0.0f) zk_f = 0; }
        int finite = isfinite(invf) && isfinite(invd);
        int ok = zq_d && zq_f && zk_d && zk_f && finite;
        if (!ok) neg_fail = 1;
        printf("SC3J3_NEG id=JN-R12 what=zero_heads_vz_q1_k1 inv_f=%.17g inv_d=%.17g finite=%d q_out_exact_zero_d=%d_f=%d k_out_exact_zero_d=%d_f=%d %s\n",
               (double)invf, invd, finite, zq_d, zq_f, zk_d, zk_f, ok ? "SEPARATED" : "FAIL");
    }
    printf("SC3J3 summary gates=%s negatives=%s marginal_lines=%d\n", gate_fail ? "FAIL" : "PASS", neg_fail ? "FAIL_OR_VACUOUS" : "PASS", marginal_count);
    if (gate_fail) { printf("SC3J3 verdict=FAIL_GJ2_GJ3 (G-J3-1 python pending separately)\n"); return 1; }
    if (neg_fail) { printf("SC3J3 verdict=STOP negatives_vacuous_or_failed\n"); return 4; }
    printf("SC3J3 verdict=PASS_GJ2_GJ3_NEG (G-J3-1 python pending separately; NOT overall J3 PASS until python)\n");
    return 0;
}
