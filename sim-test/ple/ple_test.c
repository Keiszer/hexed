/* Host side of the engram step.
 *   ple_test make SPARSE_TABLE REAL_BF16 : fill the rows the tests need in a sparse IQ4_NL table with quantized real rows
 *   ple_test rows TABLE < windows        : "a b c" per line -> 16 row numbers, for the comparison with ple_rows.py
 *   ple_test emb TABLE OUT N             : the test sequence's embeddings; decoded values checked against ggml
 *   ple_test bench TABLE N               : time per lookup of random tokens */
#define _GNU_SOURCE 1
#include "sc3_ple_host.h"
#include "ggml.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static int32_t tok(int t) { return t < 0 ? -1 : t == 4 ? 248044 : t == 9 ? 248056 : 1000 + 7919 * t; } /* an end of text and an image inside */
static double now(void) { struct timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec * 1e6 + s.tv_nsec / 1e3; }
static int cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void need(int ok, const char *m) { if (!ok) { printf("PLE_FAIL %s\n", m); exit(1); } }
int main(int c, char **v) {
    struct sc3_ple_table t; char err[200]; uint32_t r[16]; static float o[2048], w[2048]; need(c > 2, "usage"); if (sc3_ple_open(&t, v[2], NULL, err)) { printf("PLE_FAIL %s\n", err); return 1; }
    if (!strcmp(v[1], "rows")) { int a, b, d; while (scanf("%d %d %d", &a, &b, &d) == 3) { need(!sc3_ple_rows(&t.k, (int32_t[3]){ a, b, d }, r), "rows"); for (int h = 0; h < 16; h++) printf("%u%c", r[h], h == 15 ? '\n' : ' '); } return 0; }
    if (!strcmp(v[1], "make")) { struct sc3_ple_table q; need(!sc3_ple_open(&q, v[3], NULL, err), "real table"); need(!memcmp(&q.k, &t.k, sizeof t.k), "settings differ"); const int f = open(v[2], O_WRONLY); struct ggml_init_params ip = { 1 << 20, NULL, false }; ggml_init(ip);
        for (int i = 0; i < 64; i++) { sc3_ple_rows(&t.k, (int32_t[3]){ tok(i), tok(i-1), tok(i-2) }, r); need(!sc3_ple_gather(&q, r, o), "real rows"); for (int h = 0; h < 16; h++) { uint8_t b[72]; ggml_quantize_chunk(GGML_TYPE_IQ4_NL, o + h * 128, b, 0, 1, 128, NULL); need(pwrite(f, b, 72, (off_t)(t.data + r[h] * 72ull)) == 72, "write"); } } return close(f); }
    if (!strcmp(v[1], "emb")) { FILE *f = fopen(v[3], "wb"); const int n = atoi(v[4]); const enum ggml_type ty = (enum ggml_type)t.type; struct ggml_init_params ip = { 1 << 20, NULL, false }; ggml_init(ip);
        for (int i = 0; i < n; i++) { need(!sc3_ple_rows(&t.k, (int32_t[3]){ tok(i), tok(i-1), tok(i-2) }, r) && !sc3_ple_gather(&t, r, o), "gather"); double e = 0; for (int h = 0; h < 16; h++) { uint8_t b[256]; need(pread(t.fd, b, t.row_bytes, (off_t)(t.data + r[h] * t.row_bytes)) == (ssize_t)t.row_bytes, "read"); ggml_get_type_traits(ty)->to_float(b, w + h * 128, 128); } for (int k = 0; k < 2048; k++) e += o[k] * (double)o[k]; need(!memcmp(o, w, 8192), "decoded values differ from ggml"); if (i < 2) printf("token %d rms %.3g\n", i, sqrt(e / 2048)); fwrite(o, 4, 2048, f); }
        printf("PLE_EMB %d tokens, %s rows equal to ggml's\n", n, ggml_type_name(ty)); return fclose(f); }
    if (!strcmp(v[1], "bench")) { const int n = atoi(v[3]); double *a = malloc(n * 8); unsigned s = 12345u + (unsigned)getpid(); int32_t x[3] = { 1, 2, 3 }; for (int i = 0; i < n; i++) { x[2] = x[1]; x[1] = x[0]; x[0] = (int32_t)(rand_r(&s) % 248000); const double b = now(); need(!sc3_ple_rows(&t.k, x, r) && !sc3_ple_gather(&t, r, o), "gather"); a[i] = now() - b; } qsort(a, n, 8, cmp); printf("PLE_BENCH %s n=%d med %.0f p95 %.0f max %.0f us\n", ggml_type_name((enum ggml_type)t.type), n, a[n/2], a[n*95/100], a[n-1]); return 0; }
    return 2;
}
