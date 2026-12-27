/* df2_head_test FILE.df2 TOKENS [OLD.df2]: what the engine says to a drafter's file. With OLD, a version 1 file of the same size: the header the engine's NPU program gets has to be the same.
 * gcc -std=gnu11 -O1 -Wall -Wextra -o df2_head_test cli/quasar/test/df2_head_test.c */
#include "../df2_head.h"
#include <stddef.h>
#include <stdlib.h>
#include <sys/stat.h>
static uint64_t page_of(const char *p, uint8_t *to) { struct stat s; FILE *f = fopen(p, "rb"); if (!f || stat(p, &s) || fread(to, 1, 4096, f) < 1) { perror(p); exit(2); } fclose(f); return (uint64_t)s.st_size; }
int main(int c, char **v) {
    uint8_t a[4096] = { 0 }, b[4096] = { 0 }; char why[200] = ""; uint32_t mask = 0; if (c < 3) return 2; const uint32_t n = (uint32_t)atoi(v[2]); const uint64_t size = page_of(v[1], a);
    if (!df2_fit(a, size, n, 248077u, &mask, why, sizeof why)) { printf("no: %s\n", why); return 1; } printf("yes: mask token %u\n", mask);
    uint8_t d[4096]; uint32_t m; memcpy(d, a, 4096); if (!df2_fit(d, size, n, 5u, &m, why, sizeof why) || memcmp(a, d, 4096)) { puts("FAIL not stable"); return 3; } page_of(v[1], d); if (df2_fit(d, size - 1, n, 5u, &m, why, sizeof why)) { puts("FAIL takes a cut file"); return 3; } page_of(v[1], d); if (df2_fit(d, size, n + 64u, 5u, &m, why, sizeof why)) { puts("FAIL takes another model's"); return 3; }
    page_of(v[1], d); struct df2_head h; memcpy(&h, d, sizeof h); if (h.version == DF2_VERSION) for (size_t at = 8; at <= offsetof(struct df2_head, mixed); at += at == 124 + 4 * h.n_taps ? offsetof(struct df2_head, mixed) - at : 4) { page_of(v[1], d); if (at == offsetof(struct df2_head, rank) || at == offsetof(struct df2_head, mask)) continue; d[at] ^= 1; if (df2_fit(d, size, n, 5u, &m, why, sizeof why)) { printf("FAIL byte %zu of the header may be wrong\n", at); return 3; } }
    if (c > 3) { page_of(v[3], b); if (memcmp(a, b, 4096)) { puts("FAIL the NPU program would get another header"); return 3; } puts("the same header as version 1"); } return 0; }
