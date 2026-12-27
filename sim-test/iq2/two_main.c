/* Two inputs at once against the one-input kernel NEW: the same bits for both. BN: file of ../qk/qk_ref. BUG=1: the second input is changed in one place, which must show. */
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
#define A __attribute__((aligned(4096)))
asm(".section .data\n.p2align 12\n.globl kn\nkn:\n.incbin \"" BN "\"\n.space 4096\n.previous\n"); extern uint8_t kn[];
void sc3_qk_strips2(uint32_t mode, const uint8_t *s, const uint8_t *const act[2], uint32_t K, uint32_t n, HVX_Vector *const o[2]); int sc3_qk_two_ok(uint32_t mode);
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static HVX_Vector act[2][33 * 80] A, r1[2][130] A, r2[2][130] A; static float x[8192] A;
int main(void) {
    const uint64_t *h = (const uint64_t *)kn; const uint32_t R = h[1], K = h[2], n = R / 32, nb = K / 256; uint8_t *s = (uint8_t *)(((uintptr_t)kn + 128 + K * 4 + R * 16 + 127) & ~127ul); int wrong = 0, bad = 0; uint32_t z = 99; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    if (!sc3_qk_two_ok(NEW)) { printf("FAIL refused\n"); return 1; }
    for (int pass = 0; pass < 4; pass++) { unsigned long long c1 = 0, c2 = 0;
        for (int k = 0; k < 2; k++) { for (uint32_t i = 0; i < K; i++) { z = z * 1664525u + 1013904223u; x[i] = (float)((int32_t)z >> 8) / 8388608.0f * (pass == 2 ? (float)(1 << (i / 32 % 16)) : 1.0f) * (pass == 3 && k == 0 ? 0.0f : 1.0f); } if (sc3_qk_act(NEW, x, (uint8_t *)act[k], 0, nb)) bad = 1; }
        for (int k = 0; k < 2; k++) for (uint32_t i = 0; i < n + 2; i++) r1[k][i] = r2[k][i] = Q6_V_vsplat_R(0x55AA55AA);
        const uint8_t *a[2] = { (uint8_t *)act[0], (uint8_t *)act[1] }; HVX_Vector *o[2] = { r2[0], r2[1] };
        for (int again = 0; again < 2; again++) { c1 = hexagon_sim_read_pcycles(); for (int k = 0; k < 2; k++) sc3_qk_strips(NEW, s, a[k], K, n, r1[k]); c2 = hexagon_sim_read_pcycles();
#ifdef BUG
            ((int8_t *)act[1])[(K / 256 - 1) * 72 * 128 + 5 * 128 + 17] ^= 1;
#endif
            sc3_qk_strips2(NEW, s, a, K, n, o); c1 = c2 - c1; c2 = hexagon_sim_read_pcycles() - c2; }
        if (pass == 1) printf("CYCLES a tile for two inputs: one by one %.1f, together %.1f\n", (double)c1 / (n * nb * 8), (double)c2 / (n * nb * 8));
        for (int k = 0; k < 2; k++) { wrong += memcmp(r1[k], r2[k], (n + 2) * 128) != 0; } if (!memcmp(r1[0], r1[1], R * 4)) bad = 1; }
    printf("%d of 8 result vectors differ\n%s\n", wrong, wrong || bad ? "FAIL" : "PASS"); return wrong || bad; }
