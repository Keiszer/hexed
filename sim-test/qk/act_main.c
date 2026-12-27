/* sc3_qk_act with SC3_QK_ACT_FAST against the ordinary one (old_*): every mode it takes, many inputs, same bytes and return codes, nothing past the end; then cycles a block of 256. */
#include <stdio.h>
#include <stdlib.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <string.h>
#include "sc3_quasar_kern.h"
#include "act_list.h" /* M: by act_list.py, all kernels of the pick tables and of the engine */
int old_sc3_qk_act(uint32_t, const float *, uint8_t *, uint32_t, uint32_t);
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static float x[512] __attribute__((aligned(128))); static uint8_t a[2][80u << 10] __attribute__((aligned(128)));
static uint32_t r = 7; static uint32_t rnd(void) { r = r * 1664525u + 1013904223u; return r >> 8; }
static void fill(uint32_t c) { for (uint32_t i = 0; i < 512u; i++) { const float u = (float)((int)(rnd() % 2000001u) - 1000000) * 1e-6f; const uint32_t k = c % 9u;
        x[i] = k == 0 ? u : k == 1 ? u * u * u * 40.0f : k == 2 ? (i / 32u % 3u ? u : 0.0f) : k == 3 ? u * 1e-31f : k == 4 ? (float)((int)(rnd() % 255u) - 127) * 0.5f : k == 5 ? u * 1e30f : k == 6 ? (i % 32u == c % 32u ? 100.0f * u : u * 1e-3f) : k == 7 ? 0.0f : u * 1e-12f; }
    if (c % 23u == 22u) { const uint32_t bad[3] = { 0x7F800000u, 0xFF800000u, 0x7FC00000u }; memcpy(&x[rnd() % 512u], &bad[c % 3u], 4); } }
#define TM(e) ({ unsigned long long t = 0; for (int i = 0; i < 4; i++) { t = hexagon_sim_read_pcycles(); e; t = hexagon_sim_read_pcycles() - t; } (double)t / 2; })
int main(int ac, char **av) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;  int bad = 0; const uint32_t n = ac > 1 ? (uint32_t)atoi(av[1]) : 400u, only = ac > 2 ? (uint32_t)atoi(av[2]) : 0u;
    for (uint32_t i = 0; i < sizeof M / 4; i++) { if (only && M[i] != only) continue; const uint32_t m = M[i], bytes = sc3_qk_act_bytes(m, 512u); uint32_t diff = 0, refused = 0, at = 0;
#ifdef SC3_QK_SWITCH
        sc3_qk_off = SC3_QK_P_SCALAR;
#endif
        for (uint32_t c = 0; c < n; c++) { fill(c); memset(a, 0x5A, sizeof a); const int e0 = old_sc3_qk_act(m, x, a[0], 0, 2), e1 = sc3_qk_act(m, x, a[1], 0, 2); refused += e0 != 0; if (e0 != e1 || (!e0 && memcmp(a[0], a[1], bytes)) || memcmp(a[0] + bytes, a[1] + bytes, 256)) { if (!diff) at = c; diff++; } }
        fill(0); printf("%u: %u cases, %u refused, %u differ (first %u); cycles a block %.0f -> %.0f\n", (unsigned)m, (unsigned)n, (unsigned)refused, (unsigned)diff, (unsigned)at, TM(old_sc3_qk_act(m, x, a[0], 0, 2)), TM(sc3_qk_act(m, x, a[1], 0, 2))); bad |= diff != 0; }
    printf("%u kernels, %u of them picks\n", (unsigned)(sizeof M / 4), (unsigned)N_PICKS); printf("%s\n", bad ? "FAIL" : "PASS"); return bad; }
