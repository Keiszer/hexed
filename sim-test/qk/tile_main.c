/* sc3_qk_tiles_f16 against ggml's weights: every tile, in uneven shares, with a guard on both sides. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static __fp16 o[256 * 1024 + 256] __attribute__((aligned(4096))); static float mul[512] __attribute__((aligned(128)));
int main(void) {
    const uint64_t *h = (const uint64_t *)kase; const uint32_t m = h[0], R = h[1], K = h[2], nq = R / 32 * (K / 256); const uint8_t *w = kase + 128; const float *ref = (const float *)(w + h[3]); int fails = 0;
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; if (!sc3_qk_tiles_ok(m, K)) { printf("FAIL refused\n"); return 1; }
    for (unsigned i = 0; i < sizeof o / 2; i++) o[i] = -7.5f;
    const int s = SC3_QK_ROW_SCALED(m); for (unsigned r = 0; r < R; r++) mul[r] = s ? (m == 719 ? 0.001f : 0.5f) + 0.0001f * (float)(r % 53) : 1.0f;
    __fp16 *d = o + 128; unsigned long long c = 0;
    for (uint32_t q = 0; q < nq;) { uint32_t e = q + 1 + q % 3; if (e > nq) e = nq; unsigned long long t = hexagon_sim_read_pcycles(); sc3_qk_tiles_f16(m, w, K, s ? mul : 0, q, e, d); c += hexagon_sim_read_pcycles() - t; q = e; }
    double worst = 0, sum = 0, ss = 0; unsigned at = 0;
    for (unsigned r = 0; r < R; r++) for (unsigned b = 0; b < K; b += 32) { double mx = 1e-9; for (unsigned i = 0; i < 32; i++) mx = fmax(mx, fabs((double)ref[r * K + b + i] * mul[r]));
        for (unsigned i = 0; i < 32; i++) { const double y = (double)ref[r * K + b + i] * mul[r], g = d[((uint64_t)(r / 32) * (K / 32) + b / 32) * 1024 + i / 2 * 64 + r % 32 * 2 + (i & 1)], ea = fabs(g - y), e = ea <= 127 * 0x1p-25 ? 0 : ea / mx; /* half a step of the smallest fp16, times the largest code */ if (!(e <= worst)) { worst = e; at = r * K + b + i; } sum += (g - y) * (g - y); ss += y * y; } }
    for (int i = 0; i < 128; i++) if (o[i] != (__fp16)-7.5f || d[R * K + i] != (__fp16)-7.5f) { fails++; printf("FAIL wrote outside\n"); break; }
    if (!(worst < 4e-3)) { fails++; printf("FAIL accuracy row %u col %u\n", at / K, at % K); }
    printf("worst %.2e of the tile row's largest weight, rms %.2e, cycles per tile %.0f\n%s\n", worst, sqrt(sum / ss), (double)c / (nq * 8), fails ? "FAIL" : "PASS"); return fails != 0; }
