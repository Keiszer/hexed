/* The packers by tables (sc3_table_pack.h, pk_745_tile) against the ordinary ones, all bytes of every matrix. Arguments: files MODE:ROWS:COLUMNS:PATH with blocks of a real tensor; none: random blocks that use every table entry.
 * Then one changed entry in each kind of table, which must show. Processor only; gcc as ref in run.sh, with this file instead of qk_ref.c */
#define main loader_main
#include "sc3_quasar_main.c"
#undef main
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6; }
static uint64_t bb_of(int m) { return m == 761 ? 98 : m == 762 ? 110 : m == 765 || m == 768 ? 66 : m == 766 ? 74 : 82; }
static void slow(int m, const uint8_t *q, uint8_t *d, uint64_t R, uint64_t K) { const uint64_t nb = K / 256, st = nb * 8 * strip_tile(m); /* pack_slice as it was */
    for (uint64_t r = 0; r < R; r++) for (uint64_t b = 0; b < nb; b++) if (m != 745) (m < 765 ? iq3_pack : iq2_pack)((uint32_t)m, q, r * nb + b, d + r / 32 * st, nb, b, (uint32_t)(r % 32)); }
static int one(int m, const uint8_t *q, uint64_t R, uint64_t K, const char *what) {
    const uint64_t n = (R + 31) / 32 * (K / 32) * strip_tile(m), nq = R * K / 256; uint8_t *a = calloc(1, n), *b = malloc(n); place p = { m, K, R, 1, nq * bb_of(m), n }; if (!a || !b) return 1;
    const double t0 = now(); slow(m, q, a, R, K); const double t1 = now(); if (pack_slice(&p, q, b)) return 1; const double t2 = now(); uint64_t bad = 0; for (uint64_t i = 0; i < n; i++) bad += a[i] != b[i];
    printf("%s %d: %llu of %llu bytes differ, %.1f -> %.1f ms\n", what, m, (unsigned long long)bad, (unsigned long long)n, t1 - t0, t2 - t1); free(a); free(b); return bad != 0; }
int main(int c, char **v) {
    static const int M[] = { 761, 762, 765, 766, 767, 768, 769 }; int rc = 0; uint32_t s = 4711;
    for (int i = 1; i < c; i++) { int m; unsigned long long R, K; char f[512]; if (sscanf(v[i], "%d:%llu:%llu:%511s", &m, &R, &K, f) != 4) return 2; const uint64_t z = R * K / 256 * bb_of(m); uint8_t *q = malloc(z); FILE *h = fopen(f, "rb"); if (!q || !h || fread(q, 1, z, h) != z) { printf("cannot read %s\n", f); return 2; } fclose(h); rc |= one(m, q, R, K, "real"); free(q); }
    if (c > 1) return printf(rc ? "FAIL\n" : "PASS\n"), rc;
    for (unsigned i = 0; i < 7; i++) { const int m = M[i]; const uint64_t R = 2048 + 5, K = 2048, z = R * K / 256 * bb_of(m); uint8_t *q = malloc(z); for (uint64_t k = 0; k < z; k++) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; q[k] = (uint8_t)(s >> 11); }
        rc |= one(m, q, R, K, "random"); struct tp_tab *T = tp_of[TP_KIND(m)]; if (!T) return 3; const int ni = m == 767 || m == 769 ? 1023 : m == 762 || m == 766 ? 511 : 255;
        T->idx[3][ni].a ^= 1u << 9; rc |= !one(m, q, R, K, "  planted, grid:"); T->idx[3][ni].a ^= 1u << 9; T->sign[2][77].a ^= 1ull << 40; rc |= !one(m, q, R, K, "  planted, sign:"); T->sign[2][77].a ^= 1ull << 40;
        if (m == 762 || m == 767 || m == 769) { T->idx[1][ni].b ^= 1ull << 32; rc |= !one(m, q, R, K, "  planted, shared bits:"); T->idx[1][ni].b ^= 1ull << 32; }
        if (m == 768) { T->scale[5].a ^= 1ull << 39; rc |= !one(m, q, R, K, "  planted, scale:"); T->scale[5].a ^= 1ull << 39; }
        free(q); }
    { const uint64_t R = 2048, K = 2048, z = R * K / 256 * 82; uint8_t *q = malloc(z), *a, *b; for (uint64_t k = 0; k < z; k++) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; q[k] = (uint8_t)(s >> 11); } /* 745: through its own switch */
        const uint64_t st = K / 32 * strip_tile(745), n = R / 32 * st; a = calloc(1, n); b = calloc(1, n); for (int w = 0; w < 2; w++) { pthread_once(&pk_745_once, pk_745_make); void *t = pk_745; if (!w) pk_745 = NULL; const double t0 = now(); for (uint64_t r = 0; r < R; r++) for (uint64_t k = 0; k < K / 256; k++) pk_pack_host(745, q, r * (K / 256) + k, (w ? b : a) + r / 32 * st, K / 256, k, (uint32_t)(r % 32)); printf("745 %s: %.1f ms\n", w ? "by tables" : "as before", now() - t0); pk_745 = t; }
        const int bad = memcmp(a, b, n) != 0; printf("745: %s\n", bad ? "DIFFERENT" : "the same bytes"); rc |= bad; }
    printf(rc ? "FAIL\n" : "PASS\n"); return rc;
}
