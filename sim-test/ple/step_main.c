/* sc3_ple_step from the library build's own object against quasar_ref (double) on real layer 1 weights. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_ple.h"
#define A __attribute__((aligned(128)))
#define INC(n, f) asm(".section .rodata\n.p2align 12\n.globl " #n "\n" #n ":\n.incbin \"" f "\"\n.previous\n"); extern const float n[];
INC(wts, WTS) INC(cases, CASES)
static float nk[8192] A, nq[8192] A, nc[8192] A, cv[32768] A, key[8192] A, val[2048] A, res[8192] A, hist[73728] A, res0[8192] A, hist0[73728] A; static int fails;
#define CK(c, ...) do { if (!(c)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
static void load(const float *k) { memcpy(key, k, 32768); memcpy(val, k + 8192, 8192); memcpy(res, k + 10240, 32768); }
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; memcpy(nk, wts, 32768); memcpy(nq, wts + 8192, 32768); memcpy(nc, wts + 16384, 32768); memcpy(cv, wts + 24576, 131072);
    struct sc3_ple_job j = { key, val, nk, nq, nc, cv, hist, res, 1e-6f, 0 }; double worst = 0; unsigned long long cyc = 0; enum { REC = 8192 * 3 + 2048 };
    for (int t = 0; t < 12; t++) { const float *k = cases + t * REC; load(k); j.slot = t % 9; memcpy(hist0, hist, sizeof hist);
        if (t == 5) { /* refused inputs change nothing; clean straight after */
            for (int b = 0; b < 7; b++) { load(k); float *w = b < 3 ? key + 2048 * b + 7 : b < 5 ? val + 2047 * (b - 3) : res + 8191 * (b - 5); *w = b == 0 ? NAN : b == 1 ? INFINITY : b == 2 ? 1e30f : b == 3 ? NAN : b == 4 ? -INFINITY : b == 5 ? NAN : 1e25f; memcpy(res0, res, 32768); CK(sc3_ple_step(&j) == -55, "bad input %d accepted", b); CK(!memcmp(res0, res, 32768) && !memcmp(hist0, hist, sizeof hist), "bad input %d changed state", b); }
            load(k); }
        uint64_t c = hexagon_sim_read_pcycles(); int rc = sc3_ple_step(&j); c = hexagon_sim_read_pcycles() - c; if (c > cyc) cyc = c; memcpy(res0, res, 32768);
        double d = 0, s = 0; for (int i = 0; i < 8192; i++) { double w = (double)k[18432 + i] - k[10240 + i], e = (double)res[i] - k[18432 + i]; d += e * e; s += w * w; } d = sqrt(d / s); if (!(d <= worst)) worst = d; CK(!rc && d < 1e-5, "token %d rc %d error %.2e", t, rc, d);
        load(k); memcpy(hist, hist0, sizeof hist); CK(!sc3_ple_step(&j) && !memcmp(res0, res, 32768), "repeat differs");
        for (int r = 0; r < 9; r++) if (r != (int)j.slot) CK(!memcmp(hist + r * 8192, hist0 + r * 8192, 32768), "token %d touched history row %d", t, r); }
    memset(key, 0, sizeof key); memset(val, 0, sizeof val); memset(res, 0, sizeof res); memset(hist, 0, sizeof hist); j.slot = 0; CK(!sc3_ple_step(&j), "zero input refused"); for (int i = 0; i < 8192; i++) if (res[i] != 0) { CK(0, "zero input gives %g", res[i]); break; }
    printf("%s engram step: 12 tokens, worst error %.1e of what it adds, %llu cycles\n", fails ? "FAIL" : "PASS", worst, cyc); return fails != 0; }
