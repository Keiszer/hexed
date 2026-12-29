/* df2_four IN.df2 OUT.df2: a drafter's file with 8 bits a weight as one with 4 (sc3_dflash2_file.h), half as large. The small matrices keep 8 bits (small(), as in cli/hexed/df2_file.h): in 4 bits they cost as much acceptance as all others together.
 * Every output gets the scale with the least squared error for whole numbers from -7 to 7. Then OUT is read back with code of its own for the places. The file IN.books goes with both: copy it or link to it as OUT.books.
 * NUMBERS: from quant4, instead of plain rounding; matrices that it leaves out keep 8 bits.
 * gcc -O3 -fopenmp -Icandidate/engine/sc2/sc3_session_dsp -o df2_four cli/quasar/df2_four.c -lm
 * Acceptance on the 8 Elite with IQ2_XXS, 2026-12-28, 24 answers, always 7 drafted: 1,886 steps with 4 bits, 1,806 with 8 for as many tokens; tokens a step with drafts of 2: 2.11 and 2.15, of 3: 2.39 and
 * 2.44, of 7: 2.87 and 2.99 (chance is about as large). A scale for 32 inputs, or one for every input as well, lost nothing in a simulation; the engine cannot run those forms yet. */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "df2_head.h"
static int small(uint32_t i) { const uint32_t k = (i - 1u) % SC3_DF2_PER; return i == SC3_DF2_SEL || i == SC3_DF2_P || (i != SC3_DF2_A && i != SC3_DF2_FC && (k == SC3_DF2_AP || k == SC3_DF2_MP || k == SC3_DF2_K || k == SC3_DF2_V)); }
static void die(const char *a, const char *b) { fprintf(stderr, "df2_four: %s %s\n", a, b); exit(1); }
static int exponent(int64_t sq) { const float f = (float)sq * (32.0f * 1.01f); uint32_t u; memcpy(&u, &f, 4); const int sh = ((int)(u >> 23) - 125) >> 1; return sh < 10 ? 10 : sh > 16 ? 16 : sh; } /* int_bank_fit, df2_pack.c */
static void bank(int32_t *b, uint32_t j, int64_t sq, int32_t sum) { const int sh = exponent(sq); b[j] = (24 - sh) << 10; b[32 + j] = (1 << (sh + 7)) + (1 << (sh - 9)) - sum * 128; }
/* a strip's weights (tiles `step` bytes apart), bank and scales */
static uint8_t *place(uint8_t *o, const struct sc3_df2_file *f, uint32_t i, uint32_t strip, uint8_t **bk, uint8_t **sc) {
    const struct sc3_df2_mat *m = &f->m[i]; const uint32_t four = sc3_df2_four(f, i), tile = 2048u >> four; const uint64_t pair = (uint64_t)m->K / 32u * tile, in = strip / 2u * pair; uint64_t blk = in / SC3_DF2_BLK;
    if (i == SC3_DF2_A) { const uint32_t gr = sc3_df2_group(f), g = (uint32_t)(blk / (gr - 1u)), n = strip - g * (gr - 1u) * (uint32_t)(SC3_DF2_BLK / pair) * 2u; uint8_t *b = o + f->stream + (uint64_t)(m->blk + g * gr) * SC3_DF2_BLK; *bk = b + n * 256u; *sc = b + SC3_DF2_BLK / 2u + n * 128u; blk += g + 1u; }
    else { uint8_t *b = o + f->sec[sc3_df2_sec(i)]; *bk = b + m->bank + strip * 256u; *sc = b + m->scale + strip * 128u; }
    return o + f->stream + (m->blk + blk) * SC3_DF2_BLK + in % SC3_DF2_BLK + strip % 2u * (tile / 2u);
}
static int get8(const uint8_t *t, uint32_t j, uint32_t k) { return ((const int8_t *)t)[(size_t)(k / 32u) * 2048u + k % 32u / 4u * 128u + 4u * j + k % 4u]; }
static uint8_t *at4(uint8_t *t, uint32_t j, uint32_t k) { return t + (size_t)(k / 32u) * 1024u + k % 32u / 8u * 128u + 4u * j + k % 4u; }
static int get4(const uint8_t *t, uint32_t j, uint32_t k) { const int v = *at4((uint8_t *)t, j, k) >> (k & 4u) & 15; return v < 8 ? v : v - 16; }
static float best(const float *x, uint32_t n, int8_t *q) {
    float top = 0, bs = 1, be = INFINITY; for (uint32_t i = 0; i < n; i++) top = fmaxf(top, fabsf(x[i])); if (top == 0) { memset(q, 0, n); return 1; }
    float s = top / 4.3f; for (int c = 0; c < 126; c++, s *= .97f) { /* from above a seventh, which few inputs may need, down to a thirtieth: single large weights must not make all others coarse */ float e = 0; for (uint32_t i = 0; i < n; i++) { const float l = fmaxf(-7.f, fminf(7.f, rintf(x[i] / s))), d = x[i] - l * s; e += d * d; } if (e < be) { be = e; bs = s; } }
    for (uint32_t i = 0; i < n; i++) q[i] = (int8_t)fmaxf(-7.f, fminf(7.f, rintf(x[i] / bs)));
    return bs; }
static float scale_of(const uint8_t *sc, uint32_t j, int64_t sq) { __fp16 h; memcpy(&h, sc + 4u * j, 2); return (float)h / ldexpf(1.f, exponent(sq) - 6); }
/* the numbers of sim-test/df2/quant4.cpp, chosen for small errors in the outputs on real inputs */
static struct { float *s; int8_t *q; } gv[SC3_DF2_NM];
static void given(const char *p, const struct sc3_df2_file *in) {
    static const char *const nm[SC3_DF2_PER] = { "attention_conv.kernel_projection", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp_conv.kernel_projection", "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj" }; FILE *f = fopen(p, "rb"); uint32_t l, z[2]; char n[128]; if (!f) die("cannot read", p);
    while (fread(&l, 4, 1, f) == 1) { if (l >= sizeof n || fread(n, 1, l, f) != l || fread(z, 4, 2, f) != 2) die("ends early:", p); n[l] = 0; uint32_t i = SC3_DF2_NM; if (!strcmp(n, "fc.weight")) i = SC3_DF2_FC; else for (uint32_t k = 0; k < SC3_DF2_NL * SC3_DF2_PER; k++) { char m[128]; snprintf(m, sizeof m, "layers.%u.%s.weight", k / SC3_DF2_PER, nm[k % SC3_DF2_PER]); if (!strcmp(m, n)) i = 1u + k; }
        if (i == SC3_DF2_NM || z[0] != in->m[i].R || z[1] != in->m[i].K || gv[i].s) die("no matrix of this drafter, or of another size:", n);
        gv[i].s = malloc(4u * z[0]); gv[i].q = malloc((size_t)z[0] * z[1]); if (!gv[i].s || !gv[i].q || fread(gv[i].s, 4, z[0], f) != z[0] || fread(gv[i].q, z[1], z[0], f) != z[0]) die("ends early:", p); }
    fclose(f); }
int main(int c, char **v) {
    if (c < 3 || c > 4 || !strcmp(v[1], v[2])) { fprintf(stderr, "df2_four IN.df2 OUT.df2 [NUMBERS]\n"); return 2; }
    FILE *f = fopen(v[1], "rb"); if (!f) die("cannot read", v[1]); fseek(f, 0, SEEK_END); const uint64_t n = (uint64_t)ftell(f); rewind(f); uint8_t *a = malloc(n + 4096u); if (!a || n < 4096u || fread(a, 1, n, f) != n) die("cannot read", v[1]); fclose(f);
    struct df2_head h; memcpy(&h, a, sizeof h); struct sc3_df2_file in, out; char why[200]; uint32_t mask = 0; { uint32_t voc; memcpy(&in, a, sizeof in); voc = h.version == SC3_DF2_VERSION ? in.vocab : h.vocab; if (!df2_fit(a, n, voc, 248077u, &mask, why, sizeof why)) die("cannot use this file:", why); }
    memcpy(&in, a, sizeof in); if (in.four[0] | in.four[1]) die("has 4 bits already:", v[1]);
    if (h.version == SC3_DF2_VERSION) { memset(&h, 0, sizeof h); h.layers = SC3_DF2_NL; h.width = SC3_DF2_D; h.heads = SC3_DF2_QH; h.kv_heads = SC3_DF2_KH; h.head = SC3_DF2_H; h.ff = SC3_DF2_FF; h.window = SC3_DF2_WIN; h.block = 8; h.conv_group = 16; h.sel_rank = SC3_DF2_RANK; h.top_k = SC3_DF2_TOPK; h.causal = 1; h.mask = mask; h.vocab = in.vocab;
        h.rank = in.rank; h.n_taps = SC3_DF2_TAPS; h.theta = 1e7f; h.eps = 1e-6f; h.embd_scale = h.logit_scale = 1; h.mixed = 1; for (uint32_t i = 0; i < SC3_DF2_TAPS; i++) h.taps[i] = 19u + 4u * i; } /* version 1 was only made for one drafter: df2_head.h */
    if (c == 4) given(v[3], &in);
    memset(&out, 0, sizeof out); out.magic = SC3_DF2_MAGIC; out.version = SC3_DF2_VERSION; for (uint32_t i = 0; i < SC3_DF2_NM; i++) if (c == 3 ? !small(i) : i != SC3_DF2_SEL && i != SC3_DF2_P && (i == SC3_DF2_A || gv[i].s)) out.four[i / 32u] |= 1u << i % 32u;
    if (!sc3_df2_layout(&out, in.vocab, in.rank)) die("no layout for this file", ""); uint8_t *b = calloc(1, out.bytes); if (!b) die("out of memory", "");
    for (uint32_t s = 0; s < SC3_DF2_NSEC; s++) { if (in.sec_b[s] != out.sec_b[s]) die("sections differ", ""); memcpy(b + out.sec[s], a + in.sec[s], in.sec_b[s]); }
    double err = 0, all = 0, worst = 0; uint32_t bad = 0, coarse = 0;
    for (uint32_t i = 0; i < SC3_DF2_NM; i++) { const uint32_t K = in.m[i].K, four = sc3_df2_four(&out, i);
        #pragma omp parallel for reduction(+ : err, all, bad) schedule(dynamic, 1)
        for (uint32_t s = 0; s < in.m[i].R / 32u; s++) { uint8_t *b0, *s0, *b1, *s1, *t0 = place(a, &in, i, s, &b0, &s0), *t1 = place(b, &out, i, s, &b1, &s1); if (!four) { for (uint32_t k = 0; k < K / 32u; k++) memcpy(t1 + k * 2048u, t0 + k * 2048u, 1024u); continue; }
            for (uint32_t j = 0; j < 32u; j++) { float x[10240]; int8_t q[10240]; int32_t want[64] = { 0 }, sum = 0; int64_t sq = 0; for (uint32_t k = 0; k < K; k++) { const int y = get8(t0, j, k); x[k] = (float)y; sum += y; sq += y * y; }
                bank(want, j, sq, sum); if (((int32_t *)b0)[j] != want[j] || ((int32_t *)b0)[32 + j] != want[32 + j]) bad++; /* the source is what it seems */
                const float d = scale_of(s0, j, sq); float z; if (gv[i].s) { memcpy(q, gv[i].q + (size_t)(s * 32u + j) * K, K); z = gv[i].s[s * 32u + j] / d; } else z = best(x, K, q); sum = 0; sq = 0; for (uint32_t k = 0; k < K; k++) { *at4(t1, j, k) |= (uint8_t)((q[k] & 15) << (k & 4u)); sum += q[k]; sq += q[k] * q[k]; }
                bank((int32_t *)b1, j, sq, sum); const float g = d * z * ldexpf(1.f, exponent(sq) - 6); if (!(g < 60000.f && g > 1e-4f)) bad++; const __fp16 hh = (__fp16)g; memcpy(s1 + 4u * j, &hh, 2); memcpy(s1 + 4u * j + 2u, &hh, 2); } } }
    if (bad) die("the source does not read back, or a scale is outside half precision", v[1]);
    struct df2_mat m[SC3_DF2_NM]; struct df2_sec e[SC3_DF2_NSEC]; for (uint32_t i = 0; i < SC3_DF2_NM; i++) { const struct sc3_df2_mat *q = &out.m[i]; m[i] = (struct df2_mat){ q->R, q->K, q->blk, q->nblk, q->bank, q->scale, q->R, q->K }; } for (uint32_t s = 0; s < SC3_DF2_NSEC; s++) e[s] = (struct df2_sec){ out.sec[s], out.sec_b[s], 0 };
    h.magic = SC3_DF2_MAGIC; h.version = DF2_VERSION_FOUR; h.header = 4096u; h.n_mat = SC3_DF2_NM; h.n_sec = SC3_DF2_NSEC; h.mat_at = (uint32_t)sizeof h; h.sec_at = h.mat_at + (uint32_t)sizeof m; h.nblk = out.nblk; h.bytes = out.bytes; h.stream = out.stream; h.four[0] = out.four[0]; h.four[1] = out.four[1];
    if (h.sec_at + sizeof e > 4096u) die("the header is too long", ""); memcpy(b, &h, sizeof h); memcpy(b + h.mat_at, m, sizeof m); memcpy(b + h.sec_at, e, sizeof e);
    f = fopen(v[2], "wb"); if (!f || fwrite(b, 1, out.bytes, f) != out.bytes || fclose(f)) die("cannot write", v[2]);
    memset(b, 0, out.bytes); f = fopen(v[2], "rb"); if (!f || fread(b, 1, out.bytes, f) != out.bytes || fgetc(f) != EOF) die("cannot read back", v[2]); fclose(f); uint8_t page[4096]; memcpy(page, b, 4096); uint32_t m2 = 0; if (!df2_fit(page, out.bytes, in.vocab, 0, &m2, why, sizeof why) || m2 != mask || memcmp(page, &out, sizeof out)) die("the engine would refuse it:", why);
    for (uint32_t i = 0; i < SC3_DF2_NM; i++) { if (!sc3_df2_four(&out, i)) continue; const uint32_t K = in.m[i].K;
        #pragma omp parallel for reduction(+ : err, all, bad, coarse) reduction(max : worst) schedule(dynamic, 1)
        for (uint32_t s = 0; s < in.m[i].R / 32u; s++) { uint8_t *b0, *s0, *b1, *s1, *t0 = place(a, &in, i, s, &b0, &s0), *t1 = place(b, &out, i, s, &b1, &s1); for (uint32_t j = 0; j < 32u; j++) { int64_t s8 = 0, s4 = 0; int32_t su = 0, want[64] = { 0 }; for (uint32_t k = 0; k < K; k++) { const int x = get8(t0, j, k), y = get4(t1, j, k); s8 += x * x; s4 += y * y; su += y; }
            bank(want, j, s4, su); if (((int32_t *)b1)[j] != want[j] || ((int32_t *)b1)[32 + j] != want[32 + j]) bad++; const double d8 = scale_of(s0, j, s8), r = scale_of(s1, j, s4) / d8; double e1 = 0; for (uint32_t k = 0; k < K; k++) { const double x = get8(t0, j, k), y = get4(t1, j, k) * r; e1 += (x - y) * (x - y); } if (s8) { const double e = sqrt(e1 / (double)s8); worst = fmax(worst, e); if (e > .45) { coarse++; if (e > .8) bad++; printf("matrix %u, output %u: relative error %.2f\n", i, s * 32u + j, e); } } err += e1; all += (double)s8; } } }
    if (bad) { printf("%u outputs are WRONG\n", bad); return 1; } printf("%s: %.1f MB instead of %.1f, relative error of a weight %.3f, the worst output %.2f, %u coarse ones, read back\n", v[2], (double)out.bytes / 1e6, (double)n / 1e6, sqrt(err / all), worst, coarse); return 0;
}
