/* Cycles of the parts of the batched GDN state step, one thread, a full chunk of 32 tokens of one head: for hexagon-sim --timing. */
#include <stdio.h>
#include <stdlib.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_gdn.c"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
#define QS 12288u /* as in the engine */
static uint8_t w[SC3_PPG_VTCM] __attribute__((aligned(2048))); static __fp16 qkvz[1][32 * QS] __attribute__((aligned(128))), out[32 * QS] __attribute__((aligned(128)));
static float state[16384] __attribute__((aligned(128))), beta[32 * 32] __attribute__((aligned(128))), d[32 * 32] __attribute__((aligned(128))), norm[128] __attribute__((aligned(128))); static struct sc3_ppg o;
#define TIME(name, call) do { unsigned long long t[2]; for (int i = 0; i < 2; i++) { t[i] = hexagon_sim_read_pcycles(); call; t[i] = hexagon_sim_read_pcycles() - t[i]; } printf("PART %-9s first time %6llu, in the cache %6llu\n", name, t[0], t[1]); } while (0)
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; static uint8_t near_[7 * SC3_PPG_NEAR_B] __attribute__((aligned(128))); static int32_t fac_[32 * 1024] __attribute__((aligned(128))); o.near = near_;
    for (int i = 0; i < 1024; i++) { beta[i] = 0.01f; d[i] = 0.9f; } for (int i = 0; i < 128; i++) norm[i] = 1.0f;
    o.M = 32; o.heads = 1; o.state = state; o.q = qkvz[0]; o.k = o.q + 2048; o.v = o.q + 4096; o.z = o.q + 8192; o.qs = QS; o.os = 4096; o.beta = beta; o.d = d; o.norm = norm; o.eps = 1e-6f; o.out = out; o.vtcm = w; gate_table(w + SC3_PPG_SCL + 256u);
    TIME("prep", prep(&o, w, 0, 0, 32)); TIME("solve", solve(&o, w, 0, 0, 32)); TIME("outputs", outputs(&o, w, 0, 0, 32, near_)); TIME("update", update(&o, w, 0)); TIME("state_in", state_in(state, w)); TIME("state_out", state_out(state, w)); printf("DONE\n"); return 0;
}
