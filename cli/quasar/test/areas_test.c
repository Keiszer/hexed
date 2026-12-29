/* areas_test: sc3_quasar_areas.h against what the kernel did on the AYN Odin 3, 2026-12-28 (map_try), and against its own rules with random sizes. gcc -O2 -Icandidate/engine/sc2 -o areas_test cli/quasar/test/areas_test.c */
#include <stdio.h>
#include <stdlib.h>
#include "sc3_quasar_areas.h"
static int bad; static void is(const char *w, int got, int want) { if (got != want) { printf("WRONG %s: %d, not %d\n", w, got, want); bad++; } }
static int fit(const double *mb, int n) { uint64_t a[QA_MOST]; for (int i = 0; i < n; i++) a[i] = ((uint64_t)(mb[i] * 1e6) + 4095u) & ~4095ull; return qa_fits(a, n, 0, NULL); }
#define FIT(want, ...) do { const double v[] = { __VA_ARGS__ }; is(#__VA_ARGS__, fit(v, (int)(sizeof v / sizeof *v)), want); } while (0)
int main(void) {
#define M 536.870912
    FIT(1, M, M, M, M, M, M); FIT(0, M, M, M, M, M, M, M); FIT(1, M, M, M, M, M, M, 500, 250, 100, 50); FIT(1, M, M, M, M, M, M, 520, 230, 60, 30);
    FIT(1, M, M, M, M, M, M, 200, 120, 50, 34, 1); FIT(1, M, M, M, M, M, M, 268.435456, 134.217728, 67.108864, 33.554432, 16.777216, 8.388608); FIT(1, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456); FIT(0, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456, 268.435456);
    FIT(1, 536.8, 532.7, 471.9, 446, 402.7, 401.9, 337.6, 260, 34, 1); FIT(0, 536.8, 532.7, 471.9, 446, 402.7, 401.9, 337.6, 260, 165.7);
    FIT(1, M, M, M, M, M, M, 268.435456, 268.435456, 134.217728, 67.108864, 67.108864, 33.554432, 33.554432, 16.777216, 16.777216); FIT(0, M, M, M, M, M, M, 268.435456, 268.435456, 134.217728, 134.217728);
    srand(1); for (int r = 0; r < 20000; r++) { uint64_t z[120], off[120], ar[32], sum = 0, big = 0, all = 0; uint8_t at[120]; const int n = 1 + rand() % 60; for (int i = 0; i < n; i++) { z[i] = (uint64_t)(1 + rand() % 900) * 131072u; sum += z[i]; if (z[i] > big) big = z[i]; }
        const int k = qa_pack(z, n, 512u * QA_MIB, 32, at, off, ar); if (k < 1) { bad++; continue; } for (int a = 0; a < k; a++) { all += ar[a]; if (ar[a] > 512u * QA_MIB) bad++; } if (all != sum) bad++;
        for (int i = 0; i < n; i++) { if (at[i] >= k || off[i] + z[i] > ar[at[i]]) bad++; for (int j = 0; j < i; j++) if (at[i] == at[j] && off[i] < off[j] + z[j] && off[j] < off[i] + z[i]) bad++; }
        for (int a = 0; a + 1 < k; a++) if (ar[a] + big <= 512u * QA_MIB) bad++; } /* no area but the last has room for the largest tensor */
    printf("areas_test %s\n", bad ? "FAIL" : "PASS"); return bad != 0; }
