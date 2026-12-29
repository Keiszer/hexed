/* sc3_qk_bytes_few against sc3_qk_bytes for the experts' formats (761, 762, 740, 756; WHICH 0 to 3): the same bytes, scales and sums, and cycles a strip. sim-test/qk/setup.sh runs all four */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.c"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t raw[1 << 18] __attribute__((aligned(4096))), out[1 << 18], o2[1 << 18] __attribute__((aligned(4096))); static HVX_Vector sc[32], su[32], sd[32], sv[32], S[64], f[16];
#define T(x) ({ unsigned long long a = hexagon_sim_read_pcycles(); x; hexagon_sim_read_pcycles() - a; })
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; static const uint32_t M[4] = { 761, 762, 740, 756 }; int bad = 0; uint32_t x = SEED;
    for (int c = 2 * WHICH; c < 2 * WHICH + 2; c++) { const uint32_t m = M[c / 2], K = c & 1 ? 512 : 2048, n = K == 512 ? 16 : 4, nb = K / 256, sb = K / 32 * sc3_qk_tile_bytes(m), fac = m == 761 ? 25 : m == 762 ? 29 : m == 740 ? 28 : 52;
        for (uint32_t i = 0; i < n * sb / 2 && i < 40000; i++) { x = x * 1103515245u + 12345u; ((uint16_t *)raw)[i] = (uint16_t)(x >> 15); }
        for (uint32_t r = 0; r < n; r++) { __fp16 *d = (__fp16 *)(raw + r * sb + nb * fac * 128); for (uint32_t i = 0; i < 32 * nb; i++) { x = x * 1103515245u + 12345u; d[i] = (__fp16)(((int)(x >> 20) - 2048) * ((x >> 8 & 15) == 0 ? 0.0f : (x >> 8 & 15) == 1 ? 1e-7f : 1e-5f)); } if (r == 1) memset(d, 0, 64 * nb); }
        for (uint32_t ord = !sc3_qk_bytes_ok(m, K, 0); ord < 2; ord++) { unsigned long long a = 0, b = 0;
            for (int i = 0; i < PASSES; i++) { a = b = 0; memset(out, 0x55, sizeof out); memset(o2, 0x55, sizeof o2); for (uint32_t r = 0; r < n; r++) { a += T(sc3_qk_bytes(m, raw, K, ord, r, r + 1, out, (float *)sc, (int32_t *)su)); b += T(sc3_qk_bytes_few(m, raw, K, ord, r, o2, (float *)sd, (int32_t *)sv)); } }
            const int same = !memcmp(out, o2, sizeof out) && !memcmp(sc, sd, 128 * n) && !memcmp(su, sv, 128 * n); bad |= !same;
            printf("%u K %u order %u: %s, %llu -> %llu cycles a strip (%.1f %%)\n", m, K, ord, same ? "same bytes" : "DIFFERENT", a / n, b / n, 100.0 * ((double)b / a - 1)); } }
    printf("%s\n", bad ? "FAIL" : "PASS"); return bad; }
