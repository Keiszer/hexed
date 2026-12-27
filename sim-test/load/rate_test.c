/* rate.sh: sc3_ql_rate, the limit for reading the model's file. A layer packed with a rate must be the same bytes as without, and may not come faster than the rate allows.
 * rate_test MODEL LAYER MB_PER_S THREADS */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "sc3_quasar_load.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int c, char **v) {
    static struct sc3_ql_ent q[1024]; static const char *name[1024]; static uint8_t *dst[1024]; char e[600]; if (c < 5) return 2; const int l = atoi(v[2]), nt = atoi(v[4]); const double rate = atof(v[3]) * 1e6; uint8_t *b[2]; double took[2], in[2], s;
    if (sc3_ql_open(v[1], 1, e, sizeof e)) { puts(e); return 2; } const int n = sc3_ql_list(l, l, q, 1024, e, sizeof e); if (n < 1) { puts(e); return 2; } const size_t z = q[n - 1].off + q[n - 1].n * q[n - 1].bytes;
    for (int k = 0; k < 2; k++) { b[k] = malloc(z); memset(b[k], 0xEE, z); for (int i = 0; i < n; i++) { name[i] = q[i].name; dst[i] = b[k] + q[i].off; } sc3_ql_times(&s, in); sc3_ql_rate(k ? rate : 0); const double t = now(); if (sc3_ql_fill(n, name, dst, nt, e, sizeof e)) { puts(e); return 2; } took[k] = now() - t; const double was = in[0]; sc3_ql_times(&s, in); in[0] -= was; }
    const double least = in[0] / rate; const int same = !memcmp(b[0], b[1], z), slow = took[1] >= .97 * least - .01, soon = took[1] <= 1.15 * least + took[0] + .2;
    printf("%s: %.0f MB of the file, %.2f s without, %.2f s at %.0f MB/s (%.2f calculated)%s%s%s\n", same && slow && soon ? "PASS" : "FAIL", in[0] / 1e6, took[0], took[1], rate / 1e6, least, same ? "" : ", other bytes", slow ? "" : ", too fast", soon ? "" : ", too slow"); return !(same && slow && soon);
}
