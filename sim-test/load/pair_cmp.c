/* pair_cmp WHOLE SPLIT LAYERS [compact]: Qwen4's weights packed from one file and from a split set: the whole list, and every byte of the layers LO-HI,... (-1: the output layer) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sc3_quasar_load.h"
static struct sc3_ql_ent q[2][1024]; static uint8_t *buf[2];
int main(int c, char **v) {
    char e[700]; unsigned long long tot = 0, n0[2] = {0}, diff = 0; static char all[2][4 << 20]; if (c < 4) return 2;
    for (int f = 0; f < 2; f++) { if (sc3_ql_open(v[1 + f], c > 4, e, sizeof e)) { puts(e); return 2; } size_t at = 0; for (int b = -1; b < 40; b++) { const int n = sc3_ql_list(b, b, q[f], 1024, e, sizeof e); if (n < 0) { puts(e); return 2; } n0[f] += (unsigned)n; for (int i = 0; i < n; i++) at += (size_t)sprintf(all[f] + at, "%s %d %llu %llu %llu %llu %llu\n", q[f][i].name, q[f][i].mode, (unsigned long long)q[f][i].K, (unsigned long long)q[f][i].R, (unsigned long long)q[f][i].n, (unsigned long long)q[f][i].off, (unsigned long long)q[f][i].bytes); } }
    { /* some formats are chosen by what the bytes are: layers that are only holes in a test file may be listed differently, those compared below may not */
        int other = 0; char *a = all[0], *b = all[1]; while (*a && *b) { char *x = strchr(a, '\n'), *y = strchr(b, '\n'); *x = *y = 0; if (strcmp(a, b)) { int l = -1; sscanf(a, "blk.%d.", &l); int in = 0; for (char *p = v[3]; *p;) { int lo, hi, k = 0; if (sscanf(p, "%d:%d%n", &lo, &hi, &k) != 2) return 2; p += k + (p[k] == ','); in |= l >= lo && l <= hi; }
            if (in || !other++) printf("%s: %s | %s\n", in ? "LIST DIFFERS" : "first difference outside", a, b); if (in) return 1; } a = x + 1; b = y + 1; } if (*a || *b) { puts("LIST DIFFERS in length"); return 1; } printf("%d lines differ outside of the layers compared\n", other); }
    for (char *p = v[3]; *p;) { int lo, hi, k = 0; if (sscanf(p, "%d:%d%n", &lo, &hi, &k) != 2) return 2; p += k + (p[k] == ','); 
        for (int b = lo; b <= hi; b++) { uint64_t sz = 0; for (int f = 0; f < 2; f++) { if (sc3_ql_open(v[1 + f], c > 4, e, sizeof e)) return 2; const int n = sc3_ql_list(b, b, q[f], 1024, e, sizeof e); const char *nm[1024]; uint8_t *d[1024]; sz = q[f][n-1].off + q[f][n-1].n * q[f][n-1].bytes; buf[f] = calloc(1, sz + 128); for (int i = 0; i < n; i++) { nm[i] = q[f][i].name; d[i] = buf[f] + q[f][i].off; } if (sc3_ql_fill(n, nm, d, 6, e, sizeof e)) { puts(e); return 1; } }
            for (uint64_t i = 0; i < sz; i++) diff += buf[0][i] != buf[1][i];
            tot += sz; free(buf[0]); free(buf[1]); } }
    printf("PAIR %llu tensors listed alike, %.2f GB packed, %llu bytes differ %s\n", n0[0], (double)tot / 1e9, diff, diff ? "FAIL" : "PASS"); return diff != 0;
}
