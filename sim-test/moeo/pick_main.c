/* sc3_moeo_pick against sc3_moe_route_row: random logits, ties, near ties, underflow, infinities and NaN. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include "../../candidate/engine/sc2/sc3_session_dsp/sc3_qwen4_moe_opt.c"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint32_t sd = 9; static uint32_t nx(void) { sd = sd * 1664525u + 1013904223u; return sd ^ sd >> 15; }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; int fails = 0, order = 0; double worst = 0; const int N = 3000;
    for (int k = 0; k < N; k++) { static float l[256] __attribute__((aligned(128))), q[256]; float w[8], v[8]; uint32_t a[8], b[8]; const int kind = k % 7; const float sc = kind == 5 ? 60.f : 1.f + nx() % 12;
        for (int i = 0; i < 256; i++) { l[i] = ((float)(nx() >> 8) / 16777216.f - .5f) * sc; if (kind == 1) l[i] = roundf(l[i] * 2) / 2; if (kind == 2 && i) { uint32_t u; memcpy(&u, &l[nx() % i], 4); u += (nx() & 1) ? 1 : -1; memcpy(&l[i], &u, 4); } if (kind == 3) l[i] = 1.5f; if (kind == 4 && i > 5) l[i] = -200.f - nx() % 3; }
        if (kind == 6) { static const uint32_t z[3] = { 0x7F800000u, 0xFF800000u, 0x7FC00000u }; memcpy(&l[nx() % 256], &z[k / 7 % 3], 4); }
        const int r1 = sc3_moe_route_row(l, 256, 8, a, w, q), r2 = sc3_moeo_pick(l, b, v); if (r1 != r2) { if (fails++ < 5) printf("FAIL case %d: rc %d %d\n", k, r1, r2); continue; } if (r1) continue;
        int same = !memcmp(a, b, 32); if (!same && (kind == 2 || kind == 4 || kind == 5)) { order++; same = 1; } /* logits one step apart can come to the same probability, or to 0 */
        double e = 0; for (int i = 0; i < 8; i++) e = fmax(e, fabs(w[i] - v[i])); worst = fmax(worst, e); if (!same || e > 1e-6) if (fails++ < 5) printf("FAIL case %d kind %d: ids %s, weights off by %.1e\n", k, kind, same ? "same" : "OTHER", e); }
    printf("%s pick: %d rounds, largest difference of a weight %.1e, %d with near ties in another order\n", fails ? "FAIL" : "PASS", N, worst, order); return fails != 0; }
