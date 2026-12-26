/* speed.c: cycles of one thread's attention decode with the simulator's cache timing: all rows against the indexer's list (rows.bin: u32 count, rows). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <stdint.h>
int new_decode(const float *, const float *, const uint8_t *, const uint8_t *, uint32_t, uint32_t, float, float *, float *, const uint32_t *, uint32_t, uint32_t);
int old_decode(const float *, const float *, const uint8_t *, const uint8_t *, uint32_t, uint32_t, float, float *, float *, uint32_t, uint32_t);
#define CAP 4096u
#define SZ (2u * CAP * 288u)
static float q[4096] __attribute__((aligned(4096))), gate[8192] __attribute__((aligned(4096))), a[4096] __attribute__((aligned(4096))), b[4096] __attribute__((aligned(4096)));
static uint32_t sel[2112], all[4096];
int main(int ac, char **av) { const int only = ac > 1 ? atoi(av[1]) : -1; int at = 0; /* one case per process, so they can run side by side */
    uint8_t *k = memalign(4096, SZ), *v = memalign(4096, SZ), *junk = memalign(4096, 2u << 20); if (!k || !v || !junk) return 2;
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    uint32_t s = 1, n; for (int i = 0; i < 4096; i++) { s = s * 1664525u + 1013904223u; q[i] = (float)(int32_t)s * 2e-10f; all[i] = i; }
    memset(k, 0x11, 1400u * 288u); memset(v, 0x22, 1400u * 288u); /* the rows that are read: the first 1024 of the list end below 1400 */ for (int i = 0; i < 8192; i++) gate[i] = 0.1f;
    FILE *f = fopen("rows.bin", "rb"); if (!f || fread(&n, 4, 1, f) != 1 || n > 2051 || fread(sel, 4, n, f) != n) return 3; fclose(f);
    uint32_t runs = 1; for (uint32_t i = 1; i < n; i++) runs += sel[i] != sel[i - 1] + 1u; const uint32_t last = sel[n - 1] + 1u;
#define T(name, call) do { if (only >= 0 && at++ != only) break; memset(junk, 1, 2u << 20); unsigned long long t0 = hexagon_sim_read_pcycles(); int r = call; unsigned long long t1 = hexagon_sim_read_pcycles(); printf("CYC %-34s rc=%d %llu\n", name, r, t1 - t0); } while (0)
    if (sel[1023] >= 1400u) return 4;
    const uint32_t m = 1024; (void)last;
    uint32_t together = 0; for (uint32_t i = 0; i < m; i += 16) together += sel[i + 15] - sel[i] == 15u;
    printf("%u rows in %u runs; of the first %u, %u of %u blocks in a row\n", (unsigned)n, (unsigned)runs, (unsigned)m, (unsigned)together, (unsigned)m / 16u);
    T("0 switch off", old_decode(q, gate, k, v, m, CAP, 0.0625f, a, b, 0, 8));
    T("1 switch on, no list", new_decode(q, gate, k, v, m, CAP, 0.0625f, a, b, NULL, 0, 8));
    T("2 switch on, list in a row", new_decode(q, gate, k, v, m, CAP, 0.0625f, a, b, all, 0, 8));
    T("3 switch on, the indexer's list", new_decode(q, gate, k, v, m, CAP, 0.0625f, a, b, sel, 0, 8));
    return 0;
}
