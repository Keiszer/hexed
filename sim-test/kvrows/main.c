/* sc3_kv_rows.c against ggml's formulas for Q5_0 and Q4_0 written out, one number at a time; every row is stored on its own, in any order. FAULT=n plants a fault. */
#include "sc3_kv_rows.h"
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned seed = 1; static float rnd(void) { seed = seed * 1103515245u + 12345u; return ((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f; }
static uint16_t half(float f) { /* nearest, ties to even; normal range */ uint32_t u; memcpy(&u, &f, 4); const uint32_t s = u >> 16 & 0x8000u; u &= 0x7FFFFFFFu; if (!u) return (uint16_t)s; const uint32_t r = u - 0x38000000u, k = r >> 13, x = r & 0x1FFFu; return (uint16_t)(s | (k + (x > 0x1000u || (x == 0x1000u && (k & 1u))))); }
static float full(uint16_t h) { const uint32_t e = h & 0x7FFFu; uint32_t u = (uint32_t)(h & 0x8000u) << 16 | (e ? (e << 13) + 0x38000000u : 0u); float f; memcpy(&f, &u, 4); return f; }
enum { ROWS = 16 };
int main(void) {
    static float x[ROWS][256] __attribute__((aligned(128))); static uint8_t plane[ROWS / 4 * 704 + 256] __attribute__((aligned(128))), got[ROWS / 4 * 1152 + 128] __attribute__((aligned(128))); int bad = 0;
    for (int i = 0; i < ROWS; i++) for (int j = 0; j < 256; j++) { const int b = j / 32; static const float p10[5] = { 0.01f, 0.1f, 1.0f, 10.0f, 100.0f }; const float s = i % 7 == 3 && b == 2 ? 0.0f : p10[(i * 3 + b) % 5]; x[i][j] = rnd() * s; }
    for (uint32_t t = SC3_KV_Q5; t < SC3_KV_N; t++) {
        const float most = t == SC3_KV_Q5 ? 16.0f : 8.0f; const int last = t == SC3_KV_Q5 ? 31 : 15; const uint32_t size = sc3_kv_group(t); memset(plane, 0xA5, sizeof plane); long codes = 0, scales = 0; double err = 0, all = 0;
        for (int i = 0; i < ROWS; i++) sc3_kv_store(t, x[(i * 5) % ROWS], plane, (uint32_t)(i * 5 % ROWS));
        for (uint32_t i = ROWS / 4 * size; i < sizeof plane; i++) if (plane[i] != 0xA5) { bad++; printf("FAIL %u written past the end\n", (unsigned)t); break; }
#if FAULT == 1
        plane[size + 130] ^= 0x10;
#elif FAULT == 2
        plane[2 * size - 3] ^= 4;
#endif
        memset(got, 0xA5, sizeof got); const unsigned long long c0 = hexagon_sim_read_pcycles(); sc3_kv_full(t, plane, got, ROWS / 4); const unsigned long long c1 = hexagon_sim_read_pcycles();
        for (int i = 0; i < 128; i++) if (got[ROWS / 4 * 1152 + i] != 0xA5) { bad++; printf("FAIL %u unpacked past the end\n", (unsigned)t); break; }
        for (int i = 0; i < ROWS; i++) for (int b = 0; b < 8; b++) {
            float m = 0, am = 0; for (int j = 0; j < 32; j++) { const float v = x[i][b * 32 + j]; if (fabsf(v) > am) { am = fabsf(v); m = v; } }
            const float d = m / -most, id = d != 0.0f ? 1.0f / d : 0.0f, w = fabsf(full(half(d))) * (t == SC3_KV_Q5 ? 1.0f / 7.0f : 1.0f / 15.0f); const int times = (d < 0 ? -1 : 1) * (t == SC3_KV_Q5 ? 7 : 15); float z; memcpy(&z, got + i * 288 + 256 + b * 4, 4); if (memcmp(&z, &w, 4) && !(z == 0 && w == 0)) scales++;
            for (int j = 0; j < 32; j++) { volatile float p = x[i][b * 32 + j] * id; volatile float q = p + (most + 0.5f); int c = (int)q; if (c > last) c = last; const int g = (int8_t)got[i * 288 + b * 32 + j]; codes += g != (c - (int)most) * times; const double e = g * z - x[i][b * 32 + j]; err += e * e / (am * am + 1e-30); all++; }
        }
        bad += codes || scales; printf("%s Q%d: codes wrong %ld, scales wrong %ld, error %.4f of the largest, %.0f cycles a group\n", codes || scales ? "FAIL" : "PASS", t == SC3_KV_Q5 ? 5 : 4, codes, scales, sqrt(err / all), (double)(c1 - c0) / (ROWS / 4));
    }
    printf("%s kv rows\n", bad ? "FAIL" : "PASS"); return bad != 0;
}
