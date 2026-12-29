/* sc3_qk_bytes against ggml's weights: every weight within a step, a guard on both sides, both orders. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
#define LIMIT (m == 752 ? 0.0125 : m == 756 || m == 740 ? 0.0119 : 0.0108) /* in 1 / 126.5 of the largest: half a step for the weight and half for the factor, which has 7 bits; 756 and 740 make it from two rounded numbers, up to half a step more; 752: a number to add, too */
static int8_t o[1024 * 1024 + 256] __attribute__((aligned(4096))); static float sc[2048] __attribute__((aligned(128))); static int32_t su[2048] __attribute__((aligned(128)));
int main(void) {
    const uint64_t *h = (const uint64_t *)kase; const uint32_t m = h[0], R = h[1], K = h[2]; const uint8_t *w = kase + 128; const float *ref = (const float *)(w + h[3]); int fails = 0, nbad = 0; double cyc[2];
#ifdef SC3_STEPS
    sc3_qk_more = 1; /* DEFS with -DSC3_STEPS=1: also Q4_0 (628) and Q4_K (733), as for models that are a list of steps */
#endif
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; if (!sc3_qk_bytes_ok(m, K, 1) && !sc3_qk_bytes_ok(m, K, 0)) { printf("FAIL refused\n"); return 1; }
    for (uint32_t ord = !sc3_qk_bytes_ok(m, K, 0); ord < 2u && sc3_qk_bytes_ok(m, K, ord); ord++) { memset(o, 0x55, sizeof o); int8_t *d = o + 128; unsigned long long c = 0;
        for (uint32_t q = 0; q < R / 32u;) { uint32_t e = q + 1 + q % 3; if (e > R / 32u) e = R / 32u; const unsigned long long t = hexagon_sim_read_pcycles(); sc3_qk_bytes(m, w, K, ord, q, e, d, sc, su); c += hexagon_sim_read_pcycles() - t; q = e; }
        cyc[ord] = (double)c / (R / 32u * (K / 32u)); double worst = 0, ss = 0, sn = 0; int low = 127;
        for (unsigned r = 0; r < R; r++) { int32_t big = 0, s1 = 0; double mx = 1e-30; for (unsigned k = 0; k < K; k++) mx = fmax(mx, fabs(ref[r * K + k]));
            for (unsigned k = 0; k < K; k++) { const unsigned l = k % 32, p = ord ? l / 16 * 16 + l % 4 * 4 + l % 16 / 4 : l; const int v = d[((size_t)(r / 64) * (K / 16) + 2 * (k / 32) + r / 32 % 2) * 1024 + p / 4 * 128 + r % 32 * 4 + p % 4]; const double y = ref[r * K + k], e = v * (double)sc[r] - y;
                worst = fmax(worst, fabs(e) / mx); if (fabs(e) / mx > LIMIT && nbad++ < 24) printf("BAD order %u row %u col %u: %d x %.3e for %.3e\n", ord, r, k, v, sc[r], y); if (e != e) worst = 9; ss += y * y; sn += e * e; s1 += v; if (abs(v) > big) big = abs(v); }
            if (big < low) low = big; if (s1 != su[r] && !fails++) printf("FAIL sum of row %u\n", r); }
        for (int i = 0; i < 128; i++) if (o[i] != 0x55 || d[R * K + i] != 0x55) { fails++; printf("FAIL wrote outside\n"); break; }
        if (!(worst < LIMIT)) { fails++; printf("FAIL accuracy\n"); }
        printf("order %u: worst %.2e of the row's largest weight, rms %.2e, smallest largest code %d, cycles per tile %.0f\n", ord, worst, sqrt(sn / ss), low, cyc[ord]); }
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
