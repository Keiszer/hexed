/* Two inputs through sc3_qk_start2/finish2 on 8 simulated shares: each result and each share's highest row must be the one-token kernel's, bit for bit; the first is also checked against qk_ref's doubles. */
#define main one_main
#include "qk_main.c"
#undef main
static float x2[16384] A, o1[2][16384 + 96] A, o2[2][16384 + 96] A;
static struct sc3_qk_top t1[2][8], t2[2][8];
int main(void) {
    const uint64_t *h = (const uint64_t *)kase; const uint32_t m = h[0], RR = h[1], K = h[2], RP = (RR + 31) & ~31u; int fails = 0; unsigned long long c1 = 0, c2 = 0;
    const double *ref = (const double *)(kase + 128 + K * 4), *mag = ref + RR; const uint8_t *blob = (const uint8_t *)((uintptr_t)(kase + 128 + K * 4 + RR * 16 + 127) & ~127ul);
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); thread_create(dma_thread, stk + 1020, 1, 0);
    memcpy(x, kase + 128, K * 4); for (unsigned i = 0; i < K; i++) x2[i] = x[(i * 7u + 5u) % K] * (0.3f + 0.01f * (float)(i % 50)) - 0.02f;
    { volatile uint64_t sum = 0; for (uint64_t i = 0; i < h[3]; i += 64) sum += *(const volatile uint64_t *)(blob + i); }
    for (int k = 0; k < 2; k++) for (unsigned i = 0; i < RP + 64; i++) o1[k][i] = o2[k][i] = -7.5f;
    if (!sc3_qk_two_ok(m) || !sc3_qk_map2_of(m, K).need) { printf("FAIL not supported\n"); return 1; }
    for (int k = 0; k < 2; k++) { struct sc3_qk_job j = { .vtcm = vt, .w = (uintptr_t)blob, .x = k ? x2 : x, .out = o1[k], .mode = m, .R = RR, .K = K, .top = t1[k] };
        for (int t = 0; t < 8; t++) if (sc3_qk_start(&j, R[t], t)) fails++;
        for (int t = 0; t < 8; t++) { uint64_t c = hexagon_sim_read_pcycles(); if (sc3_qk_finish(&j, R[t], t)) fails++; c = hexagon_sim_read_pcycles() - c; if (c > c1) c1 = c; } }
    struct sc3_qk_job2 q = { .j = { .vtcm = vt, .w = (uintptr_t)blob, .x = x, .out = o2[0], .mode = m, .R = RR, .K = K, .top = t2[0] }, .x2 = x2, .out2 = o2[1], .top2 = t2[1] };
    { struct sc3_qk_job2 half = q; half.top2 = NULL; if (sc3_qk_start2(&half, R[0], 0) != -40) { fails++; printf("FAIL a top for one input accepted\n"); } half = q; half.j.top = NULL; if (sc3_qk_start2(&half, R[0], 0) != -40) { fails++; printf("FAIL a top for one input accepted\n"); } }
    for (int pass = 0; pass < 2; pass++) { q.j.reuse = pass; memset(t2, 0x5A, sizeof t2); for (int k = 0; k < 2; k++) for (unsigned i = 0; i < RP; i++) o2[k][i] = 9e9f;
        for (int t = 7; t >= 0; t--) if (sc3_qk_start2(&q, R[t], t)) { fails++; printf("FAIL start2\n"); }
        for (int t = 7; t >= 0; t--) { uint64_t c = hexagon_sim_read_pcycles(); if (sc3_qk_finish2(&q, R[t], t)) { fails++; printf("FAIL finish2\n"); } c = hexagon_sim_read_pcycles() - c; if (c > c2) c2 = c; if (R[t]->push_idx != R[t]->pop_idx) { fails++; printf("FAIL dma left\n"); } }
        for (int k = 0; k < 2; k++) for (unsigned i = 0; i < RP + 64; i++) if (memcmp(&o1[k][i], &o2[k][i], 4)) { fails++; printf("FAIL token %d pass %d row %u: %.8g, one-token %.8g\n", k, pass, i, o2[k][i], o1[k][i]); break; }
        for (int k = 0; k < 2; k++) if (memcmp(t1[k], t2[k], sizeof t1[k])) { fails++; printf("FAIL token %d pass %d: highest rows differ\n", k, pass); } }
    double w = 0; for (unsigned r = 0; r < RR; r++) { double e = fabs(o2[0][r] - ref[r]) / (mag[r] + 1e-300); if (!(e <= w)) w = e; } if (!(w < 5e-7)) { fails++; printf("FAIL accuracy\n"); }
    int same = 0; for (unsigned r = 0; r < RR; r++) same += o2[0][r] == o2[1][r]; if (same > (int)RR / 10) { fails++; printf("FAIL inputs not different\n"); }
    x2[K - 3] = NAN; q.j.reuse = 0; int bad = 0; for (int t = 0; t < 8; t++) { int e = sc3_qk_start2(&q, R[t], t); if (e == -55) bad++; else if (!e) sc3_qk_cancel(&q.j, R[t]); if (R[t]->push_idx != R[t]->pop_idx) { fails++; printf("FAIL dma left after NaN\n"); } } if (bad != 1) { fails++; printf("FAIL NaN seen by %d\n", bad); }
    printf("mode %u %ux%u worst %.2e cycles per tile: one %.1f two %.1f\n%s\n", (unsigned)m, (unsigned)RR, (unsigned)K, w, (double)c1 / (RR / 256.0 * K / 32), (double)c2 / (RR / 256.0 * K / 32), fails ? "FAIL" : "PASS"); stop = 1; return fails != 0; }
