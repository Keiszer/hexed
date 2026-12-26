/* beta and alpha of a few tokens without the matrix unit (sc3_ppl_ba_few) against exact sums; ba.sh */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <qurt.h>
#include "sc3_pp_gdn_layer.h"
#define A __attribute__((aligned(4096)))
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t b, qurt_mem_cache_op_t c, qurt_mem_cache_type_t d) { return 0; }
static uint16_t ba[64 * 2048] A; static __fp16 x[8 * 2048] A, y[8 * 64 + 64] A; static uint8_t near_[7 * SC3_PPG_NEAR_B] A; static struct sc3_ppl o; static uint32_t s = 1u; static float rnd(void) { s = s * 1664525u + 1013904223u; return (float)(int32_t)s / 2147483648.0f; }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; int fails = 0; for (int i = 0; i < 64 * 2048; i++) { const float f = rnd() * rnd() * 0.2f; uint32_t u; memcpy(&u, &f, 4); ba[i] = (uint16_t)(u >> 16); } for (int i = 0; i < 8 * 2048; i++) x[i] = (__fp16)(rnd() * 3.0f);
    for (uint32_t M = 1; M <= 8; M++) { memset(y, 0x7E, sizeof y); o.M = M; o.x = x; o.ba = ba; o.bav = y; o.near = near_; const unsigned long long c = hexagon_sim_read_pcycles(); for (int k = 0; k < 7; k++) sc3_ppl_ba_few(&o, k); const unsigned long long n = hexagon_sim_read_pcycles() - c; double worst = 0;
        for (uint32_t t = 0; t < M; t++) for (int r = 0; r < 64; r++) { double e = 0, l = 0; for (int k = 0; k < 2048; k++) { const uint32_t u = (uint32_t)ba[r * 2048 + k] << 16; float f; memcpy(&f, &u, 4); const double p = (double)f * (double)x[t * 2048 + k]; e += p; l += p * p; } e = fabs(e - (double)y[t * 64 + r]) / sqrt(l); if (e > worst) worst = e; }
        for (int i = 0; i < 64; i++) if (((uint16_t *)y)[M * 64 + i] != 0x7E7E) { printf("FAIL wrote past the result\n"); fails++; break; } if (worst > 2e-3) fails++; printf("%u tokens: worst %.1e, %llu cycles\n", (unsigned)M, worst, n); }
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
