/* row_test.c: he_row.h against the plain way, for every length up to 200 and a whole vocabulary, with an infinite number, a NaN and negative zeros at every place of a block; then the time of a row.
 * gcc -O2 -march=armv8.2-a+fp16 -o t cli/quasar/test/row_test.c -lm && ./t. FAULT=1..4 (-DFAULT=): planted errors, which must FAIL */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../he_row.h"
#ifndef FAULT
#define FAULT 0
#endif
static __fp16 h[262144]; static float f[262144], v[262144 + 1], g[262144 + 1], a[4097], b[4097];
static int one(uint32_t n) {
    memset(v, 0x55, sizeof v); memset(g, 0x55, sizeof g); for (int i = 0; i < 4097; i++) a[i] = b[i] = 77; he_row_half(v, h, n, a); he_row_full(g, f, n, b); int bad = 0; const uint32_t k = HE_BLOCKS(n);
    if (FAULT == 1) a[k - 1] = nextafterf(a[k - 1], 1e9f); if (FAULT == 2) v[n - 1] += 1; if (FAULT == 3 && a[0] != a[0]) a[0] = 1; if (FAULT == 4) b[k] = 0;
    for (uint32_t i = 0; i < n; i++) { const float x = h[i]; bad |= memcmp(&x, v + i, 4) && x == x; bad |= memcmp(f + i, g + i, 4) != 0; }
    for (uint32_t c = 0; c < k; c++) { float m = -INFINITY; int odd = 0; for (uint32_t i = c * 64u; i < n && i < c * 64u + 64u; i++) { m = fmaxf(m, (float)h[i]); odd |= !isfinite((float)h[i]); } bad |= odd ? a[c] == a[c] || b[c] == b[c] : a[c] != m || b[c] != m; }
    return bad || a[k] != 77 || b[k] != 77 || memcmp(v + n, "\x55\x55\x55\x55", 4) || memcmp(g + n, "\x55\x55\x55\x55", 4); }
static void set(uint32_t i, float x) { h[i] = (__fp16)x; f[i] = h[i]; }
int main(void) {
    int bad = 0; srand(3); for (uint32_t i = 0; i < 262144; i++) set(i, (float)(rand() % 4000 - 3000) / 97);
    for (uint32_t n = 1; n <= 200; n++) bad += one(n); bad += one(248320); bad += one(262144);
    const float odd[] = { INFINITY, -INFINITY, NAN, -0.f, 65504.f, -65504.f }; for (int o = 0; o < 6; o++) for (uint32_t i = 0; i < 150; i++) { const float was = f[i]; set(i, odd[o]); bad += one(150); bad += one(128); set(i, was); }
    struct timespec s, e; volatile float z = 0; clock_gettime(CLOCK_MONOTONIC, &s); for (int i = 0; i < 200; i++) { he_row_half(v, h, 248320, a); z += a[5]; } clock_gettime(CLOCK_MONOTONIC, &e);
    printf("%s, %.0f us a row\n", bad ? "FAIL" : "PASS", ((double)(e.tv_sec - s.tv_sec) * 1e9 + (double)(e.tv_nsec - s.tv_nsec)) / 2e5); return bad != 0; }
