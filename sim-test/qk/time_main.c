/* cycles a tile of both weight decoders of the prompt path, for hexagon-sim --timing; second pass, data near */
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static __fp16 o[256 * 1024] __attribute__((aligned(4096))); static float sc[512] __attribute__((aligned(128))); static int32_t su[512] __attribute__((aligned(128)));
int main(void) {
    const uint64_t *h = (const uint64_t *)kase; const uint32_t m = h[0], R = 64, K = h[2]; const uint8_t *w = kase + 128; unsigned long long t[3]; const double n = 2.0 * (K / 32);
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    for (int i = 0; i < 3; i++) { t[i] = hexagon_sim_read_pcycles(); sc3_qk_tiles_f16(m, w, K, 0, 0, R / 32 * (K / 256), o); t[i] = hexagon_sim_read_pcycles() - t[i]; } printf("%u: floats %.1f", m, t[2] / n);
    for (uint32_t d = !sc3_qk_bytes_ok(m, K, 0); d < 2; d++) { for (int i = 0; i < 3; i++) { t[i] = hexagon_sim_read_pcycles(); sc3_qk_bytes(m, w, K, d, 0, R / 32, o, sc, su); t[i] = hexagon_sim_read_pcycles() - t[i]; } printf(", bytes order %u %.1f", d, t[2] / n); }
    printf(" cycles a tile\n"); return 0; }
