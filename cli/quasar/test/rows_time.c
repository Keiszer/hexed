/* rows_time.c TABLE MODEL_VOCAB STEPS: how long the table entries (engram rows and embedding) of a check of 2, 4, 6 and 8 tokens take from the SSD, every step new random tokens, 40 ms apart, as while writing.
 * a: one token after the other (as before 2026-12-27); b: all asked for first; c: the known token asked for 4.5 ms earlier (while the drafter works), the drafts as they are chosen, 80 us apart. Embedding rows: any 2 KB of the same file, at other places */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include "../../../candidate/engine/sc2/sc3_ple_host.h"
static double us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static void until(double t) { while (us() < t) if (t - us() > 200) usleep(100); }
static int cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static struct sc3_ple_table T;
static void ask(const uint32_t *r, off_t e) { (void)posix_fadvise(T.fd, e, 2048, POSIX_FADV_WILLNEED); for (int h = 0; h < SC3_PLE_HEADS; h++) (void)posix_fadvise(T.fd, (off_t)(T.data + r[h] * T.row_bytes), (off_t)T.row_bytes, POSIX_FADV_WILLNEED); }
int main(int c, char **a) {
    char err[200]; if (c < 4 || sc3_ple_open(&T, a[1], NULL, err)) { printf("cannot open: %s\n", c < 4 ? "arguments" : err); return 1; }
    const uint32_t nv = (uint32_t)atoi(a[2]), steps = (uint32_t)atoi(a[3]); srand48(time(NULL)); static float out[2048]; uint8_t raw[2048]; int bad = 0;
    for (uint32_t m = 2; m <= 8; m += 2) { double *t[3], use[3] = { 0 }; for (int k = 0; k < 3; k++) t[k] = calloc(steps, 8);
        for (uint32_t s = 0; s < steps * 3u; s++) { const int k = (int)(s % 3u); int32_t w[3] = { (int32_t)(lrand48() % nv), (int32_t)(lrand48() % nv), (int32_t)(lrand48() % nv) }; uint32_t r[8][SC3_PLE_HEADS]; off_t e[8];
            for (uint32_t i = 0; i < m; i++) { w[2] = w[1]; w[1] = w[0]; w[0] = (int32_t)(lrand48() % nv); bad |= sc3_ple_rows(&T.k, w, r[i]); e[i] = (off_t)(T.data + (uint64_t)(lrand48() % (long)T.n_rows) * T.row_bytes); }
            usleep(40000); double t0 = us();
            if (k == 2) { ask(r[0], e[0]); until(t0 + 4500); for (uint32_t i = 1; i < m; i++) { const double x = us(); ask(r[i], e[i]); until(x + 80); } t0 = us(); }
            if (k == 1) for (uint32_t i = 0; i < m; i++) ask(r[i], e[i]);
            for (uint32_t i = 0; i < m; i++) { if (!k) (void)posix_fadvise(T.fd, e[i], 2048, POSIX_FADV_WILLNEED); bad |= sc3_ple_gather(&T, r[i], out); bad |= pread(T.fd, raw, 2048, e[i]) != 2048; }
            t[k][s / 3u] = us() - t0; use[k] += t[k][s / 3u]; }
        printf("%u tokens:", m); for (int k = 0; k < 3; k++) { qsort(t[k], steps, 8, cmp); printf("  %s median %4.0f, nine of ten below %4.0f, mean %4.0f us", k == 0 ? "one by one" : k == 1 ? "| all asked first" : "| asked while drafting", t[k][steps / 2u], t[k][steps * 9u / 10u], use[k] / steps); } puts(""); fflush(stdout); }
    sc3_ple_close(&T); return bad;
}
