/* packed.sh: rows of the engram table read as they are and made into floats later (sc3_ple_read, sc3_ple_floats) against sc3_ple_gather of an earlier version, on random tables in BF16 and IQ4_NL; rows with
 * a value that is not finite are refused by both. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "sc3_ple_host.h"
int old_gather(const struct sc3_ple_table *t, const uint32_t rows[SC3_PLE_HEADS], float out[SC3_PLE_EMB]);
int main(void) {
    int bad = 0, no = 0; srand(5); for (int k = 0; k < 2; k++) {
        const uint32_t rb = k ? 72 : 256, n = 3000; uint8_t *b = malloc((size_t)rb * n); for (size_t i = 0; i < (size_t)rb * n; i++) b[i] = (uint8_t)rand();
        if (k) for (uint32_t i = 0; i < n * 4; i++) b[i * 18 + 1] = (uint8_t)((b[i * 18 + 1] & 0xBF) | (i % 997 ? 0 : 0x7C)); else for (uint32_t i = 0; i < n * 128; i++) if (i % 9973) b[2 * i + 1] &= 0xBF;
        char p[] = "/dev/shm/pleXXXXXX"; const int fd = mkstemp(p); unlink(p); if (fd < 0 || write(fd, b, (size_t)rb * n) != (ssize_t)((size_t)rb * n)) return 2;
        struct sc3_ple_table t = { .fd = fd, .type = k ? 20 : 30, .data = 0, .n_rows = n, .row_bytes = rb };
        for (int r = 0; r < 4000; r++) { uint32_t id[16]; for (int h = 0; h < 16; h++) id[h] = (uint32_t)rand() % (n + (r % 50 == 0)); static float x[2048], y[2048], z[2048]; uint8_t raw[4096]; memset(x, 1, sizeof x); memset(y, 1, sizeof y); memset(z, 1, sizeof z);
            const int a = old_gather(&t, id, x), c = sc3_ple_read(&t, id, raw) || sc3_ple_floats(&t, raw, y) ? -1 : 0, d = sc3_ple_gather(&t, id, z); no += a != 0; if (a != c || a != d || memcmp(x, y, sizeof x) || memcmp(x, z, sizeof x)) bad++; }
        close(fd); free(b); }
    printf("%s: %d of 8000 differ, %d refused by the earlier version\n", bad || no < 20 || no > 6000 ? "FAIL" : "PASS", bad, no); return bad != 0;
}
