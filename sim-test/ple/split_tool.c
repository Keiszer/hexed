/* split_tool open TABLE MODEL|- : opens a table and prints a checksum of some rows; split_tool find MODEL : what hexed-engine takes by itself (hx_table) */
#define _GNU_SOURCE 1
#include "sc3_ple_host.h"
#include <dirent.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
static int refuse(const char *f, ...) { va_list a; va_start(a, f); printf("REFUSED "); vprintf(f, a); printf("\n"); va_end(a); return 2; }
#include "hx_table.inc"
int main(int c, char **v) {
    if (c == 3 && !strcmp(v[1], "find")) { const char *p = hx_table(v[2]); if (p) printf("FOUND %s\n", p); return p ? 0 : 1; }
    if (c != 4) return 2;
    struct sc3_ple_table t; char err[200] = ""; const int rc = sc3_ple_open(&t, v[2], strcmp(v[3], "-") ? v[3] : NULL, err); if (rc) { printf("%d %s\n", rc, err); return 1; }
    uint64_t h = 1469598103934665603ull; for (int i = 0; i < 40; i++) { uint32_t r[16]; float o[2048]; if (sc3_ple_rows(&t.k, (int32_t[3]){ i * 7 + 1, i ? i * 7 - 6 : -1, i > 1 ? i * 7 - 13 : -1 }, r) || sc3_ple_gather(&t, r, o)) { printf("rows unreadable\n"); return 1; } const uint8_t *b = (const uint8_t *)o; for (size_t j = 0; j < sizeof o; j++) h = (h ^ b[j]) * 1099511628211ull; }
    printf("OK %016llx\n", (unsigned long long)h); sc3_ple_close(&t); return 0;
}
