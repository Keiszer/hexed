/* Cycles of what a thread does in the experts of a few tokens, piece by piece as the engine calls it (a share of two strips of 2,048 inputs, or eight of 512), cycle-accurate simulator, one thread, data near.
 * docs/kernel-audit.md has the kernels at 2,048 inputs only. The weights are random bits: only the time counts. Also: clearing the steps' structures. */
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t w[65536] __attribute__((aligned(4096))), a0[65536] __attribute__((aligned(4096))), a1[65536] __attribute__((aligned(4096))), big[49152] __attribute__((aligned(4096)));
static float x[2048] __attribute__((aligned(128))), o0[512] __attribute__((aligned(128))), o1[512] __attribute__((aligned(128)));
#define T(n, ...) ({ unsigned long long t_ = 0; for (int i_ = 0; i_ < 3; i_++) { t_ = hexagon_sim_read_pcycles(); __VA_ARGS__; t_ = hexagon_sim_read_pcycles() - t_; } (double)t_ / (n); })
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; uint32_t s = 1; for (uint32_t i = 0; i < 2048u; i++) { s = s * 1664525u + 1013904223u; x[i] = (float)(int)(s >> 20) - 2048.0f; }
    static const uint32_t m[5] = { 740, 761, 762, 646, 753 };
    for (int k = 0; k < 5; k++) { const uint32_t tb = sc3_qk_tile_bytes(m[k]); for (uint32_t i = 0; i < sizeof w; i++) { s = s * 1664525u + 1013904223u; w[i] = (uint8_t)(s >> 24) & 0x3Fu; } printf("%u:", m[k]);
        for (uint32_t d = 0; d < 2; d++) { const uint32_t K = d ? 512u : 2048u, n = d ? 8u : 2u; const double act = T(K / 256u, sc3_qk_act(m[k], x, a0, 0, K / 256u)); sc3_qk_act(m[k], x, a1, 0, K / 256u);
            printf(" K %u: one %.1f", K, T(128, sc3_qk_strips(m[k], w, a0, K, n, (HVX_Vector *)o0)));
            if (sc3_qk_two_ok(m[k])) { const uint8_t *a[2] = { a0, a1 }; HVX_Vector *o[2] = { (HVX_Vector *)o0, (HVX_Vector *)o1 }; printf(" two %.1f", T(128, sc3_qk_strips2(m[k], w, a, K, n, o))); }
            printf(" act a block %.0f;", act); } printf(" (%u bytes a tile)\n", tb); }
    __asm__ volatile("" :: "r"(big) : "memory"); printf("clearing 30,592 bytes %.0f, 42,112 bytes %.0f cycles\n", T(1, ({ memset(big, 0, 30592); __asm__ volatile("" :: "r"(big) : "memory"); })), T(1, ({ memset(big, 0, 42112); __asm__ volatile("" :: "r"(big) : "memory"); }))); return 0; }
