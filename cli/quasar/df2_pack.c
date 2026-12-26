/* df2_pack DRAFTER.safetensors SHORT OUT [RANK]: the DFlash2 drafter's weights as sc3_dflash2_file.h describes them. SHORT: the short output matrix from df2_short, of which the first RANK numbers are used (512).
 * df2_pack --check DRAFTER.safetensors SHORT OUT [RANK]: reads OUT back, number by number, against the sources, with code of its own for the places. Sources are only read.
 * gcc -O2 -fopenmp -Icandidate/engine/sc2/sc3_session_dsp -o df2_pack cli/quasar/df2_pack.c -lm */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "sc3_dflash2_file.h"
static const char *J; static const uint8_t *W; static uint64_t wn; static const float *sh_p, *sh_a; static uint32_t rank_, full_;
enum { VOCAB = 248320 };
static void die(const char *a, const char *b) { fprintf(stderr, "df2_pack: %s %s\n", a, b); exit(1); }
static const uint8_t *map(const char *p, uint64_t *n) { const int f = open(p, O_RDONLY); struct stat s; if (f < 0 || fstat(f, &s)) die("cannot read", p); void *m = mmap(NULL, (size_t)s.st_size, PROT_READ, MAP_PRIVATE, f, 0); close(f); if (m == MAP_FAILED) die("cannot map", p); *n = (uint64_t)s.st_size; return m; }
/* a BF16 tensor of that shape; every one may be asked for only once a run, so that nothing is mixed up or left over */
static char asked[128][64]; static int n_asked;
static const uint16_t *tensor(const char *name, const char *shape, uint64_t n) {
    char k[96], want[160]; snprintf(k, sizeof k, "\"%s\":", name); const char *q = strstr(J, k); if (!q) die("no tensor", name);
    const char *e = strchr(q, '}'); unsigned long long a, b; snprintf(want, sizeof want, "\"shape\":%s", shape); const char *s = strstr(q, want), *d = strstr(q, "\"dtype\":\"BF16\""), *o = strstr(q, "\"data_offsets\":[");
    if (!e || !s || s > e || !d || d > e || !o || o > e || sscanf(o + 16, "%llu,%llu", &a, &b) != 2) die("another shape or type than expected:", name);
    if (b - a != 2 * n || b > wn) die("wrong size:", name);
    int i = 0; while (i < n_asked && strcmp(asked[i], name)) i++; if (i == n_asked) { if (n_asked == 128) die("too many", ""); snprintf(asked[n_asked++], 64, "%s", name); }
    return (const uint16_t *)(W + a);
}
static float bf(uint16_t v) { const uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t half(float f) { const __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
/* output r of matrix i as floats */
static void row(uint32_t i, const struct sc3_df2_mat *m, uint32_t r, float *x) {
    static const char *const nm[SC3_DF2_PER] = { "attention_conv.kernel_projection", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp_conv.kernel_projection", "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj" };
    if (i == SC3_DF2_P) { for (uint32_t k = 0; k < 2048u; k++) x[k] = sh_p[(size_t)k * full_ + r]; return; }
    if (i == SC3_DF2_A) { memcpy(x, sh_a + (size_t)r * full_, 4u * rank_); return; }
    static const uint16_t *at[SC3_DF2_NM]; const uint16_t *b;
    #pragma omp critical
    { if (!at[i]) { char n[64], s[32]; snprintf(s, sizeof s, "[%u,%u]", m->R, m->K); if (i == SC3_DF2_FC) snprintf(n, sizeof n, "fc.weight"); else if (i == SC3_DF2_SEL) snprintf(n, sizeof n, "candidate_selector.hidden_projection.weight"); else snprintf(n, sizeof n, "layers.%u.%s.weight", (i - 1u) / SC3_DF2_PER, nm[(i - 1u) % SC3_DF2_PER]); at[i] = tensor(n, s, (uint64_t)m->R * m->K); }
      b = at[i]; }
    b += (size_t)r * m->K; for (uint32_t k = 0; k < m->K; k++) x[k] = bf(b[k]);
}
static void floats(const char *name, const char *shape, uint32_t n, float *to) { const uint16_t *b = tensor(name, shape, n); for (uint32_t k = 0; k < n; k++) { to[k] = bf(b[k]); if (!isfinite(to[k])) die("not finite:", name); } }
static void layer_floats(uint32_t l, struct sc3_df2_floats *f) {
    char n[64]; const struct { const char *n, *s; uint32_t k; float *to; } t[6] = { { "input_layernorm.weight", "[2048]", 2048, f->in }, { "post_attention_layernorm.weight", "[2048]", 2048, f->post }, { "attention_conv.base_kernel", "[2,2,2048]", 8192, &f->ab[0][0][0] }, { "mlp_conv.base_kernel", "[2,2,2048]", 8192, &f->mb[0][0][0] }, { "self_attn.q_norm.weight", "[128]", 128, f->qn }, { "self_attn.k_norm.weight", "[128]", 128, f->kn } };
    for (int i = 0; i < 6; i++) { snprintf(n, sizeof n, "layers.%u.%s", l, t[i].n); floats(n, t[i].s, t[i].k, t[i].to); }
}
static int exponent(int64_t sq) { const float f = (float)sq * (32.0f * 1.01f); uint32_t u; memcpy(&u, &f, 4); int sh = ((int)(u >> 23) - 125) >> 1; return sh < 10 ? 10 : sh > 16 ? 16 : sh; } /* int_bank_fit */
static uint8_t *place(uint8_t *o, const struct sc3_df2_file *f, uint32_t i, uint32_t strip, uint8_t **bank, uint8_t **scale) { /* of a strip's weights: tiles 2,048 bytes apart */
    const struct sc3_df2_mat *m = &f->m[i]; const uint64_t pair = (uint64_t)m->K / 32u * 2048u, in = strip / 2u * pair; uint64_t blk = in / SC3_DF2_BLK;
    if (i == SC3_DF2_A) { const uint32_t g = (uint32_t)(blk / (SC3_DF2_GROUP - 1u)), n = strip - g * (SC3_DF2_GROUP - 1u) * (uint32_t)(SC3_DF2_BLK / pair) * 2u; uint8_t *b = o + f->stream + (uint64_t)(m->blk + g * SC3_DF2_GROUP) * SC3_DF2_BLK; *bank = b + n * 256u; *scale = b + SC3_DF2_BLK / 2u + n * 128u + 0u; blk += g + 1u; }
    else { uint8_t *b = o + f->sec[sc3_df2_sec(i)]; *bank = b + m->bank + strip * 256u; *scale = b + m->scale + strip * 128u; }
    return o + f->stream + (m->blk + blk) * SC3_DF2_BLK + in % SC3_DF2_BLK + strip % 2u * 1024u;
}
static void strip(uint8_t *o, const struct sc3_df2_file *f, uint32_t i, uint32_t s) {
    const struct sc3_df2_mat *m = &f->m[i]; float x[10240]; uint8_t *bank, *scale, *t = place(o, f, i, s, &bank, &scale); int32_t *b = (int32_t *)bank; uint16_t *sc = (uint16_t *)scale;
    for (uint32_t j = 0; j < 32u; j++) {
        row(i, m, s * 32u + j, x); float top = 1e-30f; for (uint32_t k = 0; k < m->K; k++) { if (!isfinite(x[k])) die("a weight is not finite", ""); top = fmaxf(top, fabsf(x[k])); }
        const float d = top / 127.0f; int32_t sum = 0; int64_t sq = 0;
        for (uint32_t k = 0; k < m->K; k++) { const int v = (int)lrintf(x[k] / d); sum += v; sq += v * v; ((int8_t *)t)[(size_t)(k / 32u) * 2048u + k % 32u / 4u * 128u + 4u * j + k % 4u] = (int8_t)v; }
        const int sh = exponent(sq); b[j] = (24 - sh) << 10; b[32 + j] = (1 << (sh + 7)) + (1 << (sh - 9)) - sum * 128; const float g = d * ldexpf(1.0f, sh - 6); if (g > 60000.0f || g < 1e-4f) die("an output's scale is outside half precision", ""); sc[2 * j] = sc[2 * j + 1] = half(g);
    }
}
/* the way back: every weight from its place by the description of the file, not with place() */
static double check(const uint8_t *o, const struct sc3_df2_file *f, uint32_t i, uint32_t r) {
    const struct sc3_df2_mat *m = &f->m[i]; float x[10240]; row(i, m, r, x); const uint32_t kt = m->K / 32u, st = r / 32u, j = r % 32u, a = i == SC3_DF2_A, per = 31u * 65536u / (kt * 2048u) * 2u; const uint8_t *w0 = o + f->stream + 65536ull * m->blk, *sec = o + f->sec[sc3_df2_sec(i)], *gr = w0 + 2097152ull * (st / per);
    const uint8_t *bk = a ? gr + st % per * 256u : sec + m->bank + st * 256u, *sl = a ? gr + 32768 + st % per * 128u : sec + m->scale + st * 128u, *w = a ? gr + 65536 + (uint64_t)(st % per / 2u) * kt * 2048u : w0 + (uint64_t)(st / 2u) * kt * 2048u; w += st % 2u * 1024u;
    uint32_t e, zp; memcpy(&e, bk + 4u * j, 4); memcpy(&zp, bk + 128u + 4u * j, 4); __fp16 g[2]; memcpy(g, sl + 4u * j, 4); const int sh = 24 - (int)(e >> 10); if (g[0] != g[1] || (e & 1023u) || sh < 10 || sh > 16) return 1e9;
    const double s = (double)g[0] / ldexp(1.0, sh - 6); int64_t sum = 0, sq = 0; double worst = 0; int top = 0;
    for (uint32_t k = 0; k < m->K; k++) { const int v = (int8_t)w[(uint64_t)(k >> 5) * 2048u + (k >> 2 & 7u) * 128u + j * 4u + (k & 3u)]; sum += v; sq += v * v; if (abs(v) > top) top = abs(v); const double q = fabs(v * s - x[k]) / s; if (q > worst) worst = q; }
    if (top != 127 && sq) return 1e9; if ((int64_t)(int32_t)zp + 128 * sum != (1ll << (sh + 7)) + (1ll << (sh - 9))) return 1e9;
    if (sqrt(32.0 * (double)sq) > ldexp(1.0, sh)) return 1e9; /* could leave 16 bits */
    return worst; /* in steps: 0.5 by rounding, and what the scale's half precision adds: at most 127 / 2048 */
}
int main(int c, char **v) {
    const int chk = c > 1 && !strcmp(v[1], "--check"); if (chk) { v++; c--; } if (c != 4 && c != 5) { fprintf(stderr, "df2_pack [--check] DRAFTER.safetensors SHORT OUT [RANK]\n"); return 2; }
    uint64_t n, hn, sn; const uint8_t *d = map(v[1], &n); memcpy(&hn, d, 8); if (n < 8 || hn > n - 8) die("not a safetensors file:", v[1]); char *js = malloc(hn + 1); size_t q = 0; for (size_t i = 0; i < hn; i++) if (d[8 + i] != ' ') js[q++] = (char)d[8 + i]; js[q] = 0; J = js; W = d + 8 + hn; wn = n - 8 - hn;
    const uint8_t *s = map(v[2], &sn); const int32_t *sh = (const int32_t *)s; rank_ = c == 5 ? (uint32_t)atoi(v[4]) : 512u; full_ = (uint32_t)sh[0]; if (sh[1] != 2048 || rank_ > full_ || sn != 8 + 4ull * full_ * (2048 + VOCAB)) die("not a short matrix for this model:", v[2]); sh_p = (const float *)(s + 8); sh_a = sh_p + 2048ull * full_;
    struct sc3_df2_file f; memset(&f, 0, sizeof f); f.magic = SC3_DF2_MAGIC; f.version = SC3_DF2_VERSION; if (!sc3_df2_layout(&f, VOCAB, rank_)) die("no layout for this rank", "");
    uint8_t *o; int fd = -1;
    if (chk) { uint64_t on; o = (uint8_t *)map(v[3], &on); if (on != f.bytes || memcmp(o, &f, sizeof f)) die("another size or header:", v[3]); }
    else { fd = open(v[3], O_RDWR | O_CREAT | O_EXCL, 0644); if (fd < 0 || ftruncate(fd, (off_t)f.bytes)) die("cannot create (it must not exist yet)", v[3]); o = mmap(NULL, f.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); if (o == MAP_FAILED) die("cannot map", v[3]); memcpy(o, &f, sizeof f); }
    float a[2048]; struct sc3_df2_floats *t = malloc(sizeof *t); int bad = 0;
    for (uint32_t l = 0; l < SC3_DF2_NL; l++) { layer_floats(l, t); if (chk) bad += memcmp(o + f.sec[1 + l], t, sizeof *t) != 0; else memcpy(o + f.sec[1 + l], t, sizeof *t); }
    floats("hidden_norm.weight", "[2048]", 2048, a); if (chk) bad += memcmp(o + f.sec[0], a, 8192) != 0; else memcpy(o + f.sec[0], a, 8192);
    floats("norm.weight", "[2048]", 2048, a); if (chk) bad += memcmp(o + f.sec[6], a, 8192) != 0; else memcpy(o + f.sec[6], a, 8192);
    if (bad) { printf("FAIL %d sections of norms and kernels differ\n", bad); return 1; }
    double all = 0;
    for (uint32_t i = 0; i < SC3_DF2_NM; i++) { double w = 0; const uint32_t R = f.m[i].R;
        #pragma omp parallel for schedule(dynamic, 8) reduction(max : w)
        for (uint32_t r = 0; r < R / 32u; r++) if (!chk) strip(o, &f, i, r); else for (uint32_t j = 0; j < 32u; j++) { const double z = check(o, &f, i, r * 32u + j); if (z > w) w = z; }
        if (chk) { const int ok = w < 0.57; bad += !ok; all = fmax(all, w); printf("%s matrix %2u: %6u x %5u, worst %.3f steps\n", ok ? "PASS" : "FAIL", i, R, f.m[i].K, w); } }
    /* every tensor of the drafter is used, but for the selector's codebooks, which stay with the processor */
    int have = 0; for (const char *p = js; (p = strstr(p, "\"dtype\"")); p++) have++; if (have != n_asked + 2) { printf("FAIL %d tensors in the file, %d used\n", have, n_asked); return 1; }
    if (chk) { printf("%s: %d of %d tensors, worst %.3f steps of an output's scale, %.1f MB, %u blocks\n", bad ? "FAIL" : "PASS", n_asked, have, all, (double)f.bytes / 1e6, f.nblk); return bad != 0; }
    if (msync(o, f.bytes, MS_SYNC) || close(fd)) die("cannot write", v[3]); printf("%s: %.1f MB, %u blocks, rank %u\n", v[3], (double)f.bytes / 1e6, f.nblk, rank_); return 0;
}
