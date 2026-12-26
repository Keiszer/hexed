/* ql_cmp MODEL PACKDIR LO HI THREADS [compact]: the weights packed in memory against a pack made by `sc3_quasar pack`: list and every byte */
#define _GNU_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include "sc3_quasar_load.h"
static struct sc3_ql_ent q[1024];
int main(int ac, char **av) {
    char e[600], p[2000], ln[400]; const int lo = atoi(av[3]), hi = atoi(av[4]), nt = atoi(av[5]); if (sc3_ql_open(av[1], ac > 6, e, sizeof e)) { puts(e); return 2; }
    const int n = sc3_ql_list(lo, hi, q, 1024, e, sizeof e); if (n < 1) { puts(e); return 2; }
    snprintf(p, sizeof p, "%s/manifest.tsv", av[2]); FILE *f = fopen(p, "r"); if (!f || !fgets(ln, sizeof ln, f)) return 2; int i = 0, bad = 0;
    for (; fgets(ln, sizeof ln, f); i++) { char nm[80], fm[32], ly[32]; unsigned long long v[5]; sscanf(ln, "%79s %31s %31s %llu %llu %llu %llu %llu", nm, fm, ly, v, v+1, v+2, v+3, v+4); const int m = !strcmp(ly, "raw") ? 0 : !strcmp(ly, "hc") ? 900 : atoi(ly);
        if (i >= n || strcmp(nm, q[i].name) || m != q[i].mode || v[0] != q[i].K || v[1] != q[i].R || v[2] != q[i].n || v[3] != q[i].off || v[4] != q[i].bytes) { printf("LIST differs at %s\n", nm); bad = 1; break; } }
    if (i != n) { printf("LIST: %d lines against %d\n", i, n); bad = 1; } if (bad) return 1;
    snprintf(p, sizeof p, "%s/weights.bin", av[2]); const int w = open(p, O_RDONLY); unsigned long long tot = 0, diff = 0;
    for (int a = 0; a < n;) { int b = a; unsigned long long sz = 0; int ba = -1, bb; sscanf(q[a].name, "blk.%d.", &ba); for (; b < n; b++) { bb = -1; sscanf(q[b].name, "blk.%d.", &bb); if (bb != ba) break; } sz = q[b-1].off + q[b-1].n * q[b-1].bytes - q[a].off;
        uint8_t *mem = mmap(0, sz, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0), *ref = malloc(16u << 20); const char *nm[1024]; uint8_t *dst[1024]; for (int k = a; k < b; k++) { nm[k-a] = q[k].name; dst[k-a] = mem + q[k].off - q[a].off; }
        if (sc3_ql_fill(b - a, nm, dst, nt, e, sizeof e)) { printf("FILL %s\n", e); return 1; }
        for (unsigned long long o = 0; o < sz;) { size_t k = sz - o < (16u << 20) ? sz - o : 16u << 20; const ssize_t g = pread(w, ref, k, (off_t)(q[a].off + o)); if (g <= 0) { puts("pack cut short"); return 1; } if (memcmp(ref, mem + o, (size_t)g)) for (ssize_t x = 0; x < g; x++) diff += ref[x] != mem[o + x]; o += (size_t)g; }
        posix_fadvise(w, (off_t)q[a].off, (off_t)sz, POSIX_FADV_DONTNEED); tot += sz; munmap(mem, sz); free(ref); a = b; }
    double s, in; sc3_ql_times(&s, &in); printf("blocks %d-%d: %d tensors, %.2f GB compared, %llu bytes differ; read and packed %.2f GB in %.1f s (%.2f GB/s, %d threads) %s\n", lo, hi, n, (double)tot/1e9, diff, in/1e9, s, in/1e9/s, nt, diff ? "FAIL" : "PASS"); sc3_ql_close(); return diff != 0;
}
