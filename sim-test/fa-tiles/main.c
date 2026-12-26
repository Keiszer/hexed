/* The matrix-unit attention's arithmetic against the plain formula: rows of an 8-bit cache in shuffled places, 8 queries, one head. NROWS rows, SEED. */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_fa_tiles.h"
#define A __attribute__((aligned(16384)))
#define T 2048u
/* the simulator has no half-precision matrix unit: plain loops, the sums in double, a result rounded to a half */
static float hf(uint16_t h) { __fp16 f; memcpy(&f, &h, 2); return (float)f; }
static double at(const uint8_t *t, uint32_t r, uint32_t c) { return hf(((const uint16_t *)(t + r / 2u * 128u))[2u * c + (r & 1u)]); }
static double scl_of(const uint8_t *s) { return hf(*(const uint16_t *)s); }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) {
    for (uint32_t m = 0; m < mt; m++) for (uint32_t n = 0; n < nt; n++) for (uint32_t r = 0; r < 32u; r++) for (uint32_t c = 0; c < 8u; c++) { double s = 0; for (uint32_t k = 0; k < kt * 32u; k++) s += at(act + (m * kt + k / 32u) * T, r, k % 32u) * at(w + (n * kt + k / 32u) * T, k % 32u, c); /* outputs 8 to 31 are nobody's */
        const __fp16 h = (__fp16)(s * scl_of(scl)); memcpy((uint16_t *)(out + (m * nt + n) * T + r / 2u * 128u) + 2u * c + (r & 1u), &h, 2); }
}
void sc3_fat_soft_sums(uint8_t *o, const uint8_t *const *w, const uint8_t *const *v, const uint8_t *scl, uint32_t nb) {
    for (uint32_t d = 0; d < 8u; d++) for (uint32_t r = 0; r < 8u; r++) for (uint32_t c = 0; c < 32u; c++) { double s = 0; for (uint32_t b = 0; b < nb; b++) for (uint32_t k = 0; k < 32u; k++) s += at(w[b], r, k) * at(v[b] + d * T, k, c);
        const __fp16 h = (__fp16)(s * scl_of(scl)); memcpy((uint16_t *)(o + d * T + r / 2u * 128u) + 2u * c + (r & 1u), &h, 2); }
}
static uint8_t K[SC3_FAT_TAB + SC3_FAT_BLOCK] A, V[SC3_FAT_TAB + SC3_FAT_BLOCK] A, Q[SC3_FAT_BLOCK] A, S[(SC3_FAT_BLOCKS + 1u) * T] A, O[8 * SC3_FAT_BLOCK] A, Z[SC3_FAT_BLOCK] A, scl[256] A;
static uint8_t kc[NROWS + 4][288] __attribute__((aligned(128))), vc[NROWS + 4][288] __attribute__((aligned(128)));
static float q[8][256] A, gate[256] A, pre[256] A, gated[256] A;
static uint32_t rs = SEED; static uint32_t rn(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; } static float rf(void) { return ((rn() >> 8) / 16777216.f - .5f) * 2; }
static float val(uint8_t (*c)[288], uint32_t r, uint32_t i) { float s; memcpy(&s, &c[r][256u + i / 32u * 4u], 4); return (float)(int8_t)c[r][i] * s; }
#define PART 3u
static uint32_t le32(uint32_t n) { return n < 32u ? n : 32u; }
int main(void) {
    int fails = 0; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; const uint32_t m = NROWS / 4u, open = NROWS % 4u, nb = (NROWS + 31u) / 32u; static uint32_t row[NROWS + 4];
    for (uint32_t r = 0; r < NROWS; r++) for (uint32_t t = 0; t < 2u; t++) { uint8_t *p = t ? vc[r] : kc[r]; for (uint32_t i = 0; i < 256u; i++) p[i] = (uint8_t)rn(); for (uint32_t i = 0; i < 8u; i++) { const float s = .011f * (1 + rf() * .5f); memcpy(p + 256 + 4 * i, &s, 4); } }
    for (uint32_t i = 0; i < 8u; i++) for (uint32_t j = 0; j < 256u; j++) q[i][j] = i < 4u ? rf() * (.1f + .9f * i) : rf() * i + .3f * (i - 3u) * val(kc, i * 5u % NROWS, j); /* 0 to 3 look at all rows, 4 to 7 mostly at one */
    for (uint32_t j = 0; j < 256u; j++) gate[j] = 4 * rf(); memset(K, 0x7E, sizeof K); memset(V, 0x7E, sizeof V);
    static uint32_t g[NROWS / 4u + 1u]; for (uint32_t i = 0; i < m; i++) g[i] = i; for (uint32_t i = m; i > 1u; i--) { const uint32_t j = rn() % i, x = g[i - 1u]; g[i - 1u] = g[j]; g[j] = x; } g[m] = m;
    for (uint32_t s = 0; s < m + (open != 0u); s++) { const uint32_t n = s < m ? 4u : open; for (uint32_t i = 0; i < n; i++) row[4u * s + i] = 4u * g[s] + i;
        sc3_fat_arrange(kc[4u * g[s]], n, s % 8u, K + s / 8u * SC3_FAT_BLOCK); sc3_fat_arrange(vc[4u * g[s]], n, s % 8u, V + s / 8u * SC3_FAT_BLOCK); }
    for (uint32_t s = m + (open != 0u); s < nb * 8u; s++) { sc3_fat_arrange(NULL, 0u, s % 8u, K + s / 8u * SC3_FAT_BLOCK); sc3_fat_arrange(NULL, 0u, s % 8u, V + s / 8u * SC3_FAT_BLOCK); }
    { uint32_t bad = 0; for (uint32_t r = 0; r < NROWS; r++) for (uint32_t j = 0; j < 256u; j++) for (uint32_t t = 0; t < 2u; t++) { const float x = val(t ? vc : kc, row[r], j), y = (float)at((t ? V : K) + r / 32u * SC3_FAT_BLOCK + j / 32u * T, r % 32u, j % 32u); bad += !(fabsf(y - x) <= 4.9e-4f * fabsf(x) + 1e-7f); }
      if (bad) { fails++; printf("FAIL %lu values are not where they belong, or not rounded to a half\n", (unsigned long)bad); } }
    const float scale = .0625f; for (uint32_t j = 0; j < 4u; j++) if (!sc3_fat_query(q[0], scale, j, Q)) { fails++; printf("FAIL finite query refused\n"); }
    { const float was = q[5][130]; q[5][130] = INFINITY; static uint8_t z[SC3_FAT_BLOCK] A; if (sc3_fat_query(q[0], scale, 2u, z)) { fails++; printf("FAIL infinite query taken\n"); } q[5][130] = was; }
    static uint8_t *sp[65]; static const uint8_t *kp[65], *vp[65]; for (uint32_t b = 0; b < nb; b++) { sp[b] = S + b * T; kp[b] = K + b * SC3_FAT_BLOCK; vp[b] = V + b * SC3_FAT_BLOCK; }
    sc3_fat_scl(scl, 0); sc3_fat_scores(sp, kp, Q, scl, nb); static HVX_Vector top[8], sum[8]; HVX_Vector t; for (uint32_t i = 0; i < 8u; i++) { top[i] = Q6_V_vsplat_R(SC3_FAT_NONE); sum[i] = Q6_V_vzero(); }
    uint64_t c0 = hexagon_sim_read_pcycles(); for (uint32_t b = 0; b < nb; b++) sc3_fat_top(sp[b], le32(NROWS - 32u * b), &top[b % 8u]);
    uint64_t c1 = hexagon_sim_read_pcycles(); t = sc3_fat_best(top, 8u); for (uint32_t b = 0; b < nb; b++) sc3_fat_soft(sp[b], t, &sum[b % 8u]);
    uint64_t c2 = hexagon_sim_read_pcycles(); static float s[8][32] A; for (uint32_t i = 0; i < 8u; i++) *(HVX_Vector *)s[i] = sum[i];
    float tot[8], most = 0; for (uint32_t p = 0; p < 8u; p++) { tot[p] = 0; for (uint32_t i = 0; i < 8u; i++) for (uint32_t k = 0; k < 4u; k++) tot[p] += s[i][8u * k + p]; if (tot[p] > most) most = tot[p]; }
    uint32_t e = 0; while (e < 7u && most > (float)(32u << e)) e++; sc3_fat_scl(scl, e); uint32_t parts = 0; for (uint32_t b = 0; b < nb; b += PART, parts++) sc3_fat_sums(O + parts * SC3_FAT_BLOCK, (const uint8_t *const *)sp + b, vp + b, scl, nb - b < PART ? nb - b : PART); /* in parts, as the engine does it */
    uint64_t c3 = hexagon_sim_read_pcycles(); for (uint32_t i = 0; i < 8u; i++) sc3_fat_arrange(kc[0], 4u, i, Z); uint64_t c4 = hexagon_sim_read_pcycles();
    double worst = 0, wt = 0; for (uint32_t p = 0; p < 8u; p++) { static double w[NROWS]; double hi = -1e30, z = 0, num = 0, den = 0, ng = 0, dg = 0;
        for (uint32_t r = 0; r < NROWS; r++) { double x = 0; for (uint32_t j = 0; j < 256u; j++) x += (double)q[p][j] * scale * val(kc, r, j); w[r] = x; if (x > hi) hi = x; }
        for (uint32_t r = 0; r < NROWS; r++) z += w[r] = exp(w[r] - hi); wt = fmax(wt, fabs(tot[p] / z - 1)); if (!sc3_fat_out(O, parts, p, (float)(1u << e) / tot[p], gate, pre, gated)) { fails++; printf("FAIL finite sums refused\n"); }
        for (uint32_t j = 0; j < 256u; j++) { double x = 0; for (uint32_t r = 0; r < NROWS; r++) x += w[r] / z * val(vc, r, j); num += (pre[j] - x) * (pre[j] - x); den += x * x; const double y = x / (1 + exp(-gate[j])); ng += (gated[j] - y) * (gated[j] - y); dg += y * y; }
        const double r1 = sqrt(num / den), r2 = sqrt(ng / dg); worst = fmax(worst, fmax(r1, r2)); if (!(r1 < LIMIT) || !(r2 < LIMIT) || !(fabs(tot[p] / z - 1) < 1.5e-3)) { fails++; printf("FAIL query %lu: off by %.2e, gated %.2e (top score %.1f, sum of weights %.2f, off %.2e)\n", (unsigned long)p, r1, r2, hi, z, tot[p] / z - 1); } }
    printf("%s %u rows: worst query %.2e, sums of weights within %.2e; cycles: top %llu, weights %llu, a group arranged %llu\n", fails ? "FAIL" : "PASS", (unsigned)NROWS, worst, wt, (unsigned long long)(c1 - c0), (unsigned long long)(c2 - c1), (unsigned long long)((c4 - c3) / 8u)); return fails != 0;
}
