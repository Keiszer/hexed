/* The router's strip (2048 inputs, 32 outputs) for one and for two tokens: cycles and equal bits. router_time.sh */
#include <stdio.h>
#include <string.h>
#include <hexagon_types.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_bf16_strip.h"
static uint8_t w[131072] __attribute__((aligned(4096))), a[2][262144] __attribute__((aligned(4096))); static HVX_Vector o[4];
static __attribute__((noinline)) void one(int t) { o[t] = sc3_bf16_strip_fast(w, a[t], 2048); }
static __attribute__((noinline)) void two(void) { sc3_bf16_strip_two(w, a[0], a[1], 2048, o + 2, o + 3); }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; uint32_t s = 1; for (int i = 0; i < 65536; i++) { s = s * 1103515245u + 12345u; float f = ((float)(s >> 8 & 0xFFFF) - 32768.f) / 1e6f; uint32_t u; memcpy(&u, &f, 4); ((uint16_t *)w)[i] = u >> 16; }
    for (int t = 0; t < 2; t++) for (int i = 0; i < 2048; i++) { s = s * 1103515245u + 12345u; float f = ((float)(s >> 8 & 0xFFFF) - 32768.f) / 2e4f; uint32_t u; memcpy(&u, &f, 4); ((HVX_Vector *)a[t])[i] = Q6_V_vsplat_R(u); }
    unsigned long long c1 = 0, c2 = 0; for (int k = 0; k < 3; k++) { unsigned long long t0 = hexagon_sim_read_pcycles(); one(0); one(1); c1 = hexagon_sim_read_pcycles() - t0; t0 = hexagon_sim_read_pcycles(); two(); c2 = hexagon_sim_read_pcycles() - t0; }
    const int bad = memcmp(o, o + 2, 256) != 0; printf("PART two tokens one by one %llu cycles, together %llu\n%s\n", c1, c2, bad ? "FAIL other bits" : "PASS"); return bad; }
