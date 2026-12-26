/* top_of against a plain loop: random, all equal, ties across lanes and vectors, all negative, zeros of both signs, non-finite values. */
#include "sc3_quasar_kern.c"
#include <stdio.h>
#include <math.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; }
unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static float y[31040] __attribute__((aligned(128)));
static uint32_t s = 9; static uint32_t rnd(void) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; int bad = 0, n = 0; static const uint32_t nv[4] = { 1, 2, 7, 970 };
    for (int c = 0; c < 4; c++) for (int k = 0; k < (c == 3 ? 14 : 60); k++) { const uint32_t N = nv[c] * 32; const int kind = k % 7; struct sc3_qk_top t = { 0, 0 };
        for (uint32_t i = 0; i < N; i++) { const float u = (float)(int32_t)rnd() * 4.6e-9f; y[i] = kind == 1 ? -3.f : kind == 2 ? (float)(int)(u * .5f) : kind == 3 ? -1.f - fabsf(u) : kind == 4 ? (rnd() & 1 ? 0.f : -0.f) : u; }
        if (kind == 5) y[rnd() % N] = rnd() & 1 ? NAN : -NAN; if (kind == 6) y[rnd() % N] = rnd() & 1 ? INFINITY : -INFINITY;
        uint64_t c0 = hexagon_sim_read_pcycles(); top_of(y, nv[c], 5000, &t); c0 = hexagon_sim_read_pcycles() - c0; n++;
        if (c == 3 && k == 0) printf("970 vectors: %llu cycles\n", (unsigned long long)c0);
        if (kind >= 5) { if (!isinf(t.v)) { bad++; printf("FAIL kind %d n %u not refused\n", kind, (unsigned)N); } continue; }
        uint32_t b = 0; for (uint32_t i = 1; i < N; i++) if (y[i] > y[b]) b = i;
        if (t.row != 5000 + b || t.v != y[b]) { bad++; printf("FAIL kind %d n %u row %u want %u\n", kind, (unsigned)N, (unsigned)t.row - 5000, (unsigned)b); } }
    printf("%d cases %s\n", n, bad ? "FAIL" : "PASS"); return bad != 0; }
